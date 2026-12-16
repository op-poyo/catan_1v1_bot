"""Our network driving jvstokes's C++ search (PUCT with dice chance nodes and sampled opponent dev cards).

python -m catan1v1.rl.jvsearch match --a "search:sims=256" --b plain --games 400
python -m catan1v1.rl.jvsearch match --a "search:sims=256" --b jv --games 400
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from ..external.jvstokes import E
from . import hexzero as H
from .gpu import DEV, wilson

# isort: split
from catan import search as S  # jvstokes is on sys.path via ..external.jvstokes


class TorchEvaluator:
    """(obs, mask, n) -> (logits, values) for jvstokes's SearchPool, from a torch net with the same interface."""

    obs_version = 2

    def __init__(self, net):
        self.net = net.eval()

    @torch.no_grad()
    def __call__(self, obs, mask, n):
        o = torch.from_numpy(np.ascontiguousarray(obs[:n])).to(DEV)
        with torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
            lg, v = self.net(o)
        return lg.float().cpu().numpy(), v.float().cpu().numpy()


def search_config(spec: str = "", **base) -> S.SearchConfig:
    cfg = {"threads": 8, **base}
    for kv in filter(None, spec.split(",")):
        k, v = kv.split("=")
        cfg[k] = float(v) if "." in v else int(v)
    return S.SearchConfig(**cfg)


def plain_player(net):
    def f(env, obs, mask, idx):
        return H.act(net, obs[idx], mask[idx], greedy=True)[0]

    return f


def search_player(net, n: int, spec: str = ""):
    """``belief=1`` in ``spec`` feeds the net's hand guess (hidden VP cards) to the search's hand sampling."""
    kv = dict(x.split("=") for x in filter(None, spec.split(",")))
    belief = int(kv.pop("belief", 0)) and getattr(net, "has_aux", False)
    sp = S.SearchPlayer(TorchEvaluator(net), search_config(",".join(f"{k}={v}" for k, v in kv.items())), max_searches=n)

    def f(env, obs, mask, idx):
        if belief:
            from .hexplus import vp_belief

            o = torch.from_numpy(np.ascontiguousarray(obs[idx])).to(DEV)
            with torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
                probs = vp_belief(net, o)
            for j, p in enumerate(probs):
                sp.pool.set_vp_belief(j, p)
        return sp(env, obs, mask, idx)

    f.sp = sp
    return f


def make_player(kind: str, net, n: int):
    """'plain', 'search[:k=v,...]', 'jv', 'jvsearch[:k=v,...]' (jv = jvstokes's released net)."""
    name, _, spec = kind.partition(":")
    if name.startswith("jv"):
        net = H._JVNet().eval()
        name = name[2:] or "plain"
    return plain_player(net) if name == "plain" else search_player(net, n, spec)


def match(a, b, games: int, seed: int = 0, log=None) -> dict:
    """Play ``a`` vs ``b`` with seats alternating by game; returns a's score."""
    env = E.VecEnv(games, seed=seed, threads=8)
    obs, mask, player = env.reset()
    seat = (np.arange(games) % 2).astype(np.int32)
    res = np.full(games, -9)
    t0 = last = time.time()
    while (res == -9).any():
        live = res == -9
        free = live & (mask.sum(1) >= 2)
        acts = mask.argmax(1).astype(np.int32)
        for side, mine in ((a, player == seat), (b, player != seat)):
            idx = np.flatnonzero(free & mine)
            if len(idx):
                acts[idx] = side(env, obs, mask, idx)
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


if __name__ == "__main__":
    main()
