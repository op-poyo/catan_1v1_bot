"""Paired-board match against QATAN (github.com/vkumud-q/Qatan), with the jvstokes engine as referee.

Games 2k and 2k+1 share the board and dice seed with seats swapped; each pair scores 0, 0.5 or 1 for side a.
Each game is mirrored in QATAN's simulator (see ``catan1v1.external.qatan``); the mirror counts any move
or hand that fails to carry over, and those counts are printed with the result.

Sides: anything ``setupmatch`` takes (``plain``, ``search:sims=256,settle2=plain``, ``jv``, ``jvsearch:...``)
or ``qatan[:preset=v53|v53_fast|bare,device=cuda,chunk=16,opening=0,search=0,cut=playouts+plan2]``.
Needs the QATAN checkout at ``../qatan`` (or $QATAN_DIR).

  python -m catan1v1.rl.qatanmatch --model runs/sunXL/best.pt --a search:sims=256,settle2=plain \
      --b qatan:preset=v53_fast --pairs 100 --out runs/qatan/fast.json
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter

import numpy as np

from ..core import engine as E
from ..external import qatan as Q
from . import hexzero as H
from .setupmatch import MOVES, Settle2, make


def side(kind: str, net, n: int, threads: int, seed: int = 0):
    name, _, spec = kind.partition(":")
    if name != "qatan":
        return make(kind, net, n, threads)
    kv = dict(x.split("=", 1) for x in spec.split(",") if x)
    return Q.QatanSide(
        kv.get("preset", "v53_fast"),
        kv.get("device", "auto"),
        seed,
        int(kv.get("chunk", 16)),
        opening=kv.get("opening", "1") != "0",
        search=kv.get("search", "1") != "0",
        cut=kv.get("cut", ""),
    )


def paired_match(a, b, pairs: int, seed: int = 0, threads: int = 8, log=None, log_every: float = 300) -> dict:
    games = 2 * pairs
    env = E.VecEnv(games, seed=seed, threads=threads, config=E.Config(auto_forced=0))
    env.reset()
    boards = [Q.layout(E.decode_state(s)) for s in env.get_flat_states(np.arange(0, games, 2))]
    seeds = np.random.default_rng(seed).integers(1, 2**63, pairs, dtype=np.uint64)
    st = np.stack([E.encode_state(d) for d, _, _ in boards])
    env.set_states(np.arange(games), np.repeat(st, 2, 0), np.repeat(seeds, 2))
    qs = [
        p for s in (a, b) for p in (s, getattr(s, "main", None), getattr(s, "alt", None)) if isinstance(p, Q.QatanSide)
    ]
    mirrors = [Q.Mirror(*boards[i // 2][1:], seed=seed + i) for i in range(games)] if qs else []
    for s in qs:
        s.mirrors = mirrors
    obs, mask, player = env.obs, env.mask, env.player
    seat = (np.arange(games) % 2).astype(np.int32)
    res = np.full(games, -9)
    secs, moves = [0.0, 0.0], [0, 0]
    t0 = last = time.time()
    while (res == -9).any():
        live = res == -9
        free = live & (mask.sum(1) >= 2)
        acts = mask.argmax(1).astype(np.int32)
        for k, (s, mine) in enumerate(((a, player == seat), (b, player != seat))):
            s.player = player
            idx = np.flatnonzero(free & mine)
            if len(idx):
                t = time.time()
                acts[idx] = s(env, obs, mask, idx)
                secs[k] += time.time() - t
                moves[k] += len(idx)
        for s in (a, b):
            if hasattr(s, "observe"):
                s.observe(player, acts, live)
        for s in qs:
            for i in s.capped:
                if res[i] == -9:
                    res[i] = -1  # past QATAN's turn limit: a draw under its rules
        live = res == -9
        mover = player.copy()
        chance = live & (acts >= E.A_ROBBER) & (acts <= E.A_BUYDEV) if qs else np.zeros(games, bool)
        pre = {int(i): env.get_state(int(i)) for i in np.flatnonzero(chance)}
        obs, mask, player, done, info = env.step(acts)
        new = (done > 0) & live
        res[new] = info[new, 0]
        for i in np.flatnonzero(live & ~new) if qs else ():
            mirrors[i].apply(int(acts[i]), int(mover[i]), pre.get(int(i)), env.get_state(int(i)))
        if log and time.time() - last > log_every:
            last = time.time()
            log(f"  {int((res != -9).sum())}/{games} games [{last - t0:.0f}s] moves a {moves[0]} ({secs[0]:.0f}s) "
                f"b {moves[1]} ({secs[1]:.0f}s)")  # fmt: skip
    win = (res == seat) + 0.5 * ((res != 0) & (res != 1))
    pair = win.reshape(pairs, 2).mean(1)
    se = pair.std(ddof=1) / np.sqrt(pairs) if pairs > 1 else 0.0
    stats: Counter = Counter()
    detail: Counter = Counter()  # the mirrors' reasons: missing:<move>, turn_desync:<phase>:<prompt>
    for m in mirrors:
        stats.update({k: v for k, v in m.stats.items() if ":" not in k})
        detail.update({k: v for k, v in m.stats.items() if ":" in k})
    for s in qs:
        stats.update(s.stats)
    return {
        "rate": float(pair.mean()),
        "lo": float(pair.mean() - 1.96 * se),
        "hi": float(pair.mean() + 1.96 * se),
        "pairs": pairs,
        "pair_scores": {str(s): int((pair == s).sum()) for s in (0.0, 0.5, 1.0)},
        "first": float(win[seat == 0].mean()),
        "second": float(win[seat == 1].mean()),
        "draws": int(((res != 0) & (res != 1)).sum()),
        "bridge": dict(stats),
        "mirror": dict(detail.most_common(12)),
        "secs_per_move": [round(t / max(1, m), 3) for t, m in zip(secs, moves)],
        "secs": round(time.time() - t0),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m catan1v1.rl.qatanmatch")
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-b", default="", help="side b's net, when it differs from --model")
    ap.add_argument("--a", default="search:sims=256,settle2=plain")
    ap.add_argument("--a-settle2", default="", help="who plays side a's --moves (any side kind, qatan included)")
    ap.add_argument("--b", default="qatan:preset=v53_fast")
    ap.add_argument("--b-settle2", default="")
    ap.add_argument("--moves", choices=sorted(MOVES), default="settle2")
    ap.add_argument("--pairs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--log-every", type=float, default=300, help="seconds between progress lines")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    net = H.load(a.model).eval()
    nets = net, (H.load(a.model_b).eval() if a.model_b else net)
    n = 2 * a.pairs
    sa, sb = (
        Settle2(
            side(m, nets[k], n, a.threads, a.seed + k), side(s, nets[k], n, a.threads, a.seed + 2 + k), MOVES[a.moves]
        )
        if s
        else side(m, nets[k], n, a.threads, a.seed + k)
        for k, (m, s) in enumerate(((a.a, a.a_settle2), (a.b, a.b_settle2)))
    )
    r = paired_match(sa, sb, a.pairs, a.seed, a.threads, log=lambda s: print(s, flush=True), log_every=a.log_every)
    name = lambda m, s: m + (f" [{a.moves}: {s}]" if s else "")  # noqa: E731
    r.update(a=name(a.a, a.a_settle2), b=name(a.b, a.b_settle2), model=a.model, model_b=a.model_b)
    print(f"{r['a']} vs {r['b']}: {100 * r['rate']:.1f}% per pair ({100 * r['lo']:.1f}-{100 * r['hi']:.1f}, "
          f"{a.pairs} pairs) {r['pair_scores']} {r['secs']}s", flush=True)  # fmt: skip
    print(f"  seconds per move (a, b): {r['secs_per_move']}; bridge: {r['bridge']}", flush=True)
    print(f"  draws (action cap or QATAN's 400-turn limit): {r['draws']}; mirror: {r['mirror']}", flush=True)
    if a.out:
        json.dump(r, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
