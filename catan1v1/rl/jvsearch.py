"""Our network driving jvstokes's C++ search (PUCT with dice chance nodes and sampled opponent dev cards).

python -m catan1v1.rl.jvsearch match --a "search:sims=256" --b plain --games 400
python -m catan1v1.rl.jvsearch match --a "search:sims=256" --b jv --games 400
"""

from __future__ import annotations

import argparse
import copy
import os
import time

import numpy as np
import torch

from ..core import engine as E
from . import hexzero as H
from .gpu import DEV, wilson

# isort: split
from ..core import search as S


class TorchEvaluator:
    """(obs, mask, n) -> (logits, values) for jvstokes's SearchPool, from a torch net with the same interface.

    On CUDA it runs a half-precision copy of the net through ``torch.compile``: a 512-sim search over 512 games
    takes 4.6 s instead of 7.7 s on a T4, and plays even with the eager path (50.6%, 1,200 games at 64 sims).
    The first calls compile (~15-45 s per new batch shape).
    ``CATAN_EVAL_COMPILE=0`` keeps the eager fp16-autocast path."""

    obs_version = 2

    def __init__(self, net, fast: bool | None = None, ptemp: float = 1.0):
        self.net, self.ptemp = net.eval(), float(ptemp)
        if fast is None:
            fast = DEV.type == "cuda" and os.environ.get("CATAN_EVAL_COMPILE", "1") != "0"
        self.fn = None
        if fast:
            half = copy.deepcopy(self.net).to(DEV).half().eval()
            try:
                self.fn = torch.compile(half, dynamic=True)
            except Exception as e:  # noqa: BLE001
                print(f"torch.compile unavailable ({e!r}); using eager half precision", flush=True)
                self.fn = half

    @torch.no_grad()
    def __call__(self, obs, mask, n):
        o = torch.from_numpy(np.ascontiguousarray(obs[:n])).to(DEV)
        if self.fn is not None:
            lg, v = self.fn(o.half())[:2]
        else:
            with torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
                lg, v = self.net(o)[:2]
        return (lg.float() / self.ptemp).cpu().numpy(), v.float().cpu().numpy()


def search_config(spec: str = "", **base) -> S.SearchConfig:
    cfg = {"threads": 8, **base}
    for kv in filter(None, spec.split(",")):
        k, v = kv.split("=")
        cfg[k] = float(v) if "." in v else int(v)
    return S.SearchConfig(**cfg)


def _offset(name: str) -> int:
    o = 0
    for n, k in E.STATE_FIELDS:
        if n == name:
            return o
        o += k
    raise KeyError(name)


PHASE, STEP = _offset("phase"), _offset("setup_step")


def second_settle(env: E.VecEnv, idx: np.ndarray) -> np.ndarray:
    """Envs at a second settlement (setup steps 2 and 3): search picks worse ones than the net's top move there."""
    st = env.get_flat_states(idx)
    return (st[:, PHASE] == E.PHASES.index("setup_settle")) & (st[:, STEP] >= 2)


def plain_player(net):
    def f(env, obs, mask, idx):
        return H.act(net, obs[idx], mask[idx], greedy=True)[0]

    return f


# (lowest top-move confidence, share of the sims budget): unsure moves get double, near-certain ones an eighth
ADAPT = ((0.0, 2.0), (0.5, 1.0), (0.99, 0.25), (0.999, 0.125))


def search_player(net, n: int, spec: str = "", threads: int = 8):
    """``belief=1`` in ``spec`` feeds the net's hand guess (hidden VP cards) to the search's hand sampling;
    ``belief=dev`` samples the opponent's whole dev hand from card timing (``bots.devbelief``, needs ``observe``).
    ``adapt=1`` spends sims by the net's confidence in its top move: see ``ADAPT``.
    ``ptemp=T`` divides the net's move logits by T in the search (T > 1: flatter priors, more alternatives tried).
    Root noise is off (``gumbel_scale=0.0``, as in the advisor) unless the spec sets it.
    ``finish=1`` plays the first move of a sure win this turn when one exists (``bots.finish``).
    ``robber=dom`` swaps a robber tile that another legal tile beats on every count for that tile (``rl.robber``).
    ``settle2=plain`` takes the net's top move for the second settlement instead of searching (setupmatch: 54.0%
    per board pair against searching it, 300 pairs, sunXL at 256 sims)."""
    kv = dict(x.split("=") for x in filter(None, spec.split(",")))
    kv.setdefault("gumbel_scale", "0.0")
    bel = kv.pop("belief", "0")
    dev = bel == "dev"
    belief = not dev and int(bel) and getattr(net, "has_aux", False)
    adapt = int(kv.pop("adapt", 0))
    ptemp = float(kv.pop("ptemp", 1.0))
    settle2 = kv.pop("settle2", "search")
    robber = kv.pop("robber", "") == "dom"
    finish = int(kv.pop("finish", 0))
    sims = int(kv.get("sims", search_config("", threads=threads).sims))
    ev = TorchEvaluator(net, ptemp=ptemp)
    tiers = [1.0] if not adapt else [m for _, m in ADAPT]
    spec_of = lambda m: ",".join(f"{k}={v}" for k, v in {**kv, "sims": max(8, int(sims * m))}.items())  # noqa: E731
    sps = [S.SearchPlayer(ev, search_config(spec_of(m), threads=threads), max_searches=n) for m in tiers]
    timer = None

    def f(env, obs, mask, idx):
        if finish:
            from ..bots.finish import first_moves

            win = first_moves(env, idx)
            rest = win < 0
            out = win.copy()
            if rest.any():
                out[rest] = g(env, obs, mask, idx[rest])
        else:
            out = g(env, obs, mask, idx)
        if robber:
            from .robber import upgrade

            out = upgrade(env, idx, out, mask, f.player)
        return out

    def g(env, obs, mask, idx):
        sel = second_settle(env, idx) if settle2 == "plain" else np.zeros(len(idx), bool)
        if not sel.any():
            return pick(env, obs, mask, idx)
        out = np.zeros(len(idx), np.int32)
        out[sel] = H.act(net, obs[idx[sel]], mask[idx[sel]], greedy=True)[0]
        if (~sel).any():
            out[~sel] = pick(env, obs, mask, idx[~sel])
        return out

    def pick(env, obs, mask, idx):
        if not adapt:
            return run(sps[0], env, obs, mask, idx)
        o = torch.from_numpy(np.ascontiguousarray(obs[idx])).to(DEV)
        with torch.no_grad(), torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
            lg = net(o)[0].float()
        lg = lg.masked_fill(torch.from_numpy(mask[idx] == 0).to(DEV), -1e9)
        pmax = torch.softmax(lg, -1).max(-1).values.cpu().numpy()
        tier = np.searchsorted([c for c, _ in ADAPT][1:], pmax, side="right")
        out = np.zeros(len(idx), np.int32)
        for t, sp in enumerate(sps):
            k = np.flatnonzero(tier == t)
            if len(k):
                out[k] = run(sp, env, obs, mask, idx[k])
        f.tiers = np.bincount(tier, minlength=len(sps)) + getattr(f, "tiers", 0)
        return out

    def run(sp, env, obs, mask, idx):
        if dev:
            from ..bots import devbelief as DB

            for j, i in enumerate(idx):
                DB.set_dev_belief(sp.pool, j, timer.belief(i, int(f.player[i]), obs[i]) if timer else None)
        if belief:
            from .hexplus import vp_belief

            o = torch.from_numpy(np.ascontiguousarray(obs[idx])).to(DEV)
            with torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
                probs = vp_belief(net, o)
            for j, p in enumerate(probs):
                sp.pool.set_vp_belief(j, p)
        return sp(env, obs, mask, idx)

    def observe(player, acts, live):
        nonlocal timer
        if dev:
            from ..bots.devbelief import VecDevTimer

            timer = timer or VecDevTimer(len(acts))
            timer.observe(player, acts, np.flatnonzero(live))

    f.sp, f.sps = sps[0], sps
    f.observe = observe
    return f


def make_player(kind: str, net, n: int, threads: int = 8):
    """'plain', 'search[:k=v,...]', 'jv', 'jvsearch[:k=v,...]' (jv = jvstokes's released net)."""
    name, _, spec = kind.partition(":")
    if name == "plan":
        from .turnplan import plan_player

        return plan_player(net, n, spec, threads)
    if name.startswith("jv"):
        net = H._JVNet().eval()
        name = name[2:] or "plain"
    return plain_player(net) if name == "plain" else search_player(net, n, spec, threads)


def match(a, b, games: int, seed: int = 0, log=None, threads: int = 8) -> dict:
    """Play ``a`` vs ``b`` with seats alternating by game; returns a's score."""
    env = E.VecEnv(games, seed=seed, threads=threads)
    obs, mask, player = env.reset()
    seat = (np.arange(games) % 2).astype(np.int32)
    res = np.full(games, -9)
    t0 = last = time.time()
    while (res == -9).any():
        live = res == -9
        free = live & (mask.sum(1) >= 2)
        acts = mask.argmax(1).astype(np.int32)
        for side, mine in ((a, player == seat), (b, player != seat)):
            side.player = player
            idx = np.flatnonzero(free & mine)
            if len(idx):
                acts[idx] = side(env, obs, mask, idx)
        for side in (a, b):
            if hasattr(side, "observe"):
                side.observe(player, acts, live)
        obs, mask, player, done, info = env.step(acts)
        new = (done > 0) & live
        res[new] = info[new, 0]
        if log and time.time() - last > 300:
            last = time.time()
            log(f"  {int((res != -9).sum())}/{games} games [{last - t0:.0f}s]")
    win = (res == seat) + 0.5 * ((res != 0) & (res != 1))
    lo, hi = wilson(float(win.sum()), games)
    return {
        "rate": float(win.mean()),
        "lo": lo,
        "hi": hi,
        "n": games,
        "first": float(win[seat == 0].mean()),
        "second": float(win[seat == 1].mean()),
        "secs": round(time.time() - t0),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m catan1v1.rl.jvsearch")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("match")
    m.add_argument("--model", default="models/hex2_u425.pt")
    m.add_argument("--model-b", help="checkpoint for side b (default: --model)")
    m.add_argument("--a", default="search")
    m.add_argument("--b", default="plain")
    m.add_argument("--games", type=int, default=200)
    m.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    net = H.load(a.model).eval()
    net_b = H.load(a.model_b).eval() if a.model_b else net
    pa, pb = make_player(a.a, net, a.games), make_player(a.b, net_b, a.games)
    r = match(pa, pb, a.games, a.seed, log=lambda s: print(s, flush=True))
    print(f"{a.a} vs {a.b}:", H.fmt(r), f"{r['secs']}s", flush=True)
    for name, p in ((a.a, pa), (a.b, pb)):
        sps = getattr(p, "sps", [])
        if sps:
            print(f"  {name}: {sum(x.sims for x in sps) / max(1, sum(x.moves for x in sps)):.0f} sims/move", flush=True)


if __name__ == "__main__":
    main()
