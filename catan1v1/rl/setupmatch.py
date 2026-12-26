"""Setup and robber tests: two versions of the same bot that differ only in how they pick some moves (``--moves``:
``settle2``, the second settlement; ``setup``, all setup settlements and roads; ``robber``, robber tiles).

Boards are paired: games 2k and 2k+1 share the board and dice seed with seats swapped. Each pair scores 0, 0.5 or 1
for side a, and the interval comes from the pair scores.

``--a-settle2`` / ``--b-settle2`` override the side's ``--moves``: ``plain`` (net's top move),
``search:sims=N`` or ``rollout:k=8,rollouts=256`` (the net's top k moves, each scored by paired playouts of the
plain net, best one kept). Empty means the side's own player.

  python -m catan1v1.rl.setupmatch --model runs/sunXL/best.pt --a search:sims=256 --a-settle2 plain \
      --b search:sims=256 --pairs 300 --out runs/setup2/plain.json
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from ..core import engine as E
from . import hexzero as H
from . import jvsearch as J
from .gpu import DEV
from .jvsearch import second_settle

# isort: split
from ..core.tools import mover_values


def rollout_player(net, spec: str = "", threads: int = 8, seed: int = 0):
    kv = {k: int(v) for k, v in (x.split("=") for x in filter(None, spec.split(",")))}
    k, rollouts, envs = kv.get("k", 8), kv.get("rollouts", 256), kv.get("envs", 4096)
    ev = J.TorchEvaluator(net)
    calls = [0]

    def f(env, obs, mask, idx):
        o = torch.from_numpy(np.ascontiguousarray(obs[idx])).to(DEV)
        m = torch.from_numpy(np.ascontiguousarray(mask[idx])).to(DEV).bool()
        with torch.no_grad():
            logits = H.forward(net, o, m)[0].float().cpu().numpy()
        cands = [np.argsort(-lg)[: min(k, int(mk.sum()))] for lg, mk in zip(logits, mask[idx])]
        states = env.get_flat_states(idx)
        reps = np.repeat(states, [len(c) for c in cands], 0)
        v = mover_values(ev, reps, np.concatenate(cands).astype(np.int32), rollouts, seed=seed * 1_000_003 + calls[0],
                         num_envs=envs, threads=threads)  # fmt: skip
        calls[0] += 1
        off = np.cumsum([0] + [len(c) for c in cands])
        return np.array([c[int(np.argmax(v[off[j] : off[j + 1]]))] for j, c in enumerate(cands)], np.int32)

    return f


def make(kind: str, net, n: int, threads: int):
    name, _, spec = kind.partition(":")
    if name == "reply":
        from .opening import reply_player

        return reply_player(net, spec)
    return rollout_player(net, spec, threads) if name == "rollout" else J.make_player(kind, net, n, threads)


def setup_moves(env: E.VecEnv, idx: np.ndarray) -> np.ndarray:
    st = env.get_flat_states(idx)[:, J.PHASE]
    return (st == E.PHASES.index("setup_settle")) | (st == E.PHASES.index("setup_road"))


def robber_moves(env: E.VecEnv, idx: np.ndarray) -> np.ndarray:
    return env.get_flat_states(idx)[:, J.PHASE] == E.PHASES.index("robber")


MOVES = {"settle2": second_settle, "setup": setup_moves, "robber": robber_moves}


class Settle2:
    """``main`` everywhere except the moves ``which`` selects (default the second settlement), which ``alt`` picks."""

    def __init__(self, main, alt=None, which=second_settle):
        self.main, self.alt, self.which = main, alt, which
        self.player = None

    def __call__(self, env, obs, mask, idx):
        self.main.player = self.player
        if self.alt is None:
            return self.main(env, obs, mask, idx)
        self.alt.player = self.player
        sel = self.which(env, idx)
        out = np.zeros(len(idx), np.int32)
        for s, p in ((sel, self.alt), (~sel, self.main)):
            if s.any():
                out[s] = p(env, obs, mask, idx[s])
        return out

    def observe(self, player, acts, live):
        for p in (self.main, self.alt):
            if hasattr(p, "observe"):
                p.observe(player, acts, live)


def paired_match(a, b, pairs: int, seed: int = 0, threads: int = 8, log=None) -> dict:
    games = 2 * pairs
    env = E.VecEnv(games, seed=seed, threads=threads)
    env.reset()
    st = env.get_flat_states(np.arange(0, games, 2))
    seeds = np.random.default_rng(seed).integers(1, 2**63, pairs, dtype=np.uint64)
    env.set_states(np.arange(games), np.repeat(st, 2, 0), np.repeat(seeds, 2))
    obs, mask, player = env.obs, env.mask, env.player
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
            side.observe(player, acts, live)
        obs, mask, player, done, info = env.step(acts)
        new = (done > 0) & live
        res[new] = info[new, 0]
        if log and time.time() - last > 300:
            last = time.time()
            log(f"  {int((res != -9).sum())}/{games} games [{last - t0:.0f}s]")
    win = (res == seat) + 0.5 * ((res != 0) & (res != 1))
    pair = win.reshape(pairs, 2).mean(1)
    se = pair.std(ddof=1) / np.sqrt(pairs) if pairs > 1 else 0.0
    return {
        "rate": float(pair.mean()),
        "lo": float(pair.mean() - 1.96 * se),
        "hi": float(pair.mean() + 1.96 * se),
        "pairs": pairs,
        "pair_scores": {s: int((pair == s).sum()) for s in (0.0, 0.5, 1.0)},
        "first": float(win[seat == 0].mean()),
        "second": float(win[seat == 1].mean()),
        "secs": round(time.time() - t0),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m catan1v1.rl.setupmatch")
    ap.add_argument("--model", required=True)
    ap.add_argument("--a", default="search:sims=256")
    ap.add_argument("--a-settle2", default="")
    ap.add_argument("--b", default="search:sims=256")
    ap.add_argument("--b-settle2", default="")
    ap.add_argument("--moves", choices=sorted(MOVES), default="settle2")
    ap.add_argument("--pairs", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    net = H.load(a.model).eval()
    n = 2 * a.pairs
    sides = [Settle2(make(m, net, n, a.threads), make(s, net, n, a.threads) if s else None, MOVES[a.moves])
             for m, s in ((a.a, a.a_settle2), (a.b, a.b_settle2))]  # fmt: skip
    r = paired_match(*sides, a.pairs, a.seed, a.threads, log=lambda s: print(s, flush=True))
    name = lambda m, s: m + (f" [{a.moves}: {s}]" if s else "")  # noqa: E731
    r.update(a=name(a.a, a.a_settle2), b=name(a.b, a.b_settle2), model=a.model)
    print(f"{r['a']} vs {r['b']}: {100 * r['rate']:.1f}% per pair ({100 * r['lo']:.1f}-{100 * r['hi']:.1f}, "
          f"{a.pairs} pairs) {r['pair_scores']} {r['secs']}s", flush=True)  # fmt: skip
    if a.out:
        json.dump(r, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
