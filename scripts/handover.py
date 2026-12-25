"""Phase test: jvstokes's net plays both seats until a handover turn, then our net takes one seat.

Each game is played twice from the same seed with our seat swapped; both runs are identical up to the
handover (greedy play, same dice), so the score isolates play after that point.

python scripts/handover.py --games 2000 --at 0,20,40,60
"""

from __future__ import annotations

import argparse
import math

import numpy as np

from catan1v1.core import engine as E
from catan1v1.rl import hexzero as H

# isort: split
from catan1v1.core import tools as A


def run(ours, jv, n: int, at: int, our_seat: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    env = E.VecEnv(n, seed=seed, threads=8)
    obs, mask, player = env.reset()
    result = np.full(n, -1.0)
    handed = np.zeros(n, bool)
    while (result < 0).any():
        m = mask.astype(bool)
        handed |= ((A.phases_from_masks(m) != 0) & (env.turn >= at)) | (at < 0)
        mine = handed & (player == our_seat)
        acts = np.zeros(n, np.int32)
        for net, sel in ((ours, mine), (jv, ~mine)):
            idx = np.flatnonzero(sel)
            if len(idx):
                acts[idx] = H.act(net, obs[idx], m[idx], greedy=True)[0]
        obs, mask, player, done, info = env.step(acts)
        fin = np.flatnonzero((done > 0) & (result < 0))
        if len(fin):
            w = info[fin, 0]
            # a game that ended before the handover has no say on play after it
            result[fin] = np.where(
                handed[fin], np.where(w == our_seat, 1.0, np.where(w == 1 - our_seat, 0.0, 0.5)), 2.0
            )
    env.close()
    return result, handed


def wilson(w: float, n: int) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p, z = w / n, 1.96
    c = (p + z * z / 2 / n) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return c - h, c + h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/hex2_u425.pt")
    ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--at", default="-1,0,20,40,60", help="handover turns; -1 = ours from the start")
    ap.add_argument("--seed", type=int, default=12345)
    a = ap.parse_args()
    ours, jv = H.load(a.model).eval(), H._JVNet().eval()
    for at in (int(x) for x in a.at.split(",")):
        r0, _ = run(ours, jv, a.games, at, 0, a.seed + at)
        r1, _ = run(ours, jv, a.games, at, 1, a.seed + at)
        both = (r0 <= 1) & (r1 <= 1)
        w, n = float(r0[both].sum() + r1[both].sum()), int(2 * both.sum())
        lo, hi = wilson(w, n)
        early = a.games - int(both.sum())
        print(f"handover at turn {at}: ours {w / max(n, 1):.1%} ({lo:.1%}-{hi:.1%}, n={n}; "
              f"seat0 {r0[both].mean():.1%} seat1 {r1[both].mean():.1%}; {early} games over before handover)",
              flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
