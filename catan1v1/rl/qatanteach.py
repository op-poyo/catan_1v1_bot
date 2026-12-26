"""Label positions with QATAN's moves, to train our net towards them (``catan1v1.rl.teacher train`` reads the shards).

Each game is our side (``setupmatch`` kinds; ``plain`` by default) against QATAN, with the jvstokes engine as
referee and the game mirrored into QATAN's simulator (``catan1v1.external.qatan``). QATAN's move is recorded at
its own turns and, with probability --p-ours, at our side's turns as well (DAgger: labels on the positions our
net reaches, which our side then plays its own move from). A row is the position from the mover's view, the
move as one-hot ``pol``, the game result ``z`` and QATAN's own win estimate ``root`` (its critic, for the mover;
``teacher train --z-mix`` blends the two as the value target).
Each shard logs how often our net's top move already matches QATAN's (``agree``) on QATAN's and our turns.

  python -m catan1v1.rl.qatanteach --model runs/sunXL2/best.pt --out runs/qteach/data --hours 8
  python -m catan1v1.rl.teacher train --model runs/sunXL2/best.pt --data runs/qteach/data \
      --out runs/qteach/net.pt --lr 1e-5
"""

from __future__ import annotations

import argparse
import glob
import os
import time
from collections import Counter

import numpy as np

from ..core import engine as E
from ..external import qatan as Q
from . import hexzero as H
from .setupmatch import make


def gen_shard(student, net, qside, n: int, seed: int, p_ours: float, threads: int = 8) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    env = E.VecEnv(n, seed=seed, threads=threads, config=E.Config(auto_forced=0))
    env.reset()
    boards = [Q.layout(E.decode_state(s)) for s in env.get_flat_states(np.arange(n))]
    seeds = rng.integers(1, 2**63, n, dtype=np.uint64)
    env.set_states(np.arange(n), np.stack([E.encode_state(b[0]) for b in boards]), seeds)
    mirrors = [Q.Mirror(land, ports, seed=seed + i) for i, (_, land, ports) in enumerate(boards)]
    qside.mirrors = mirrors
    obs, mask, player = env.obs, env.mask, env.player
    q_seat = (np.arange(n) + seed) % 2
    res = np.full(n, -9)
    rec = {k: [] for k in ("obs", "mask", "act", "top", "decider", "game", "by", "qv")}
    while (res == -9).any():
        live = res == -9
        m = mask.astype(bool)
        free = live & (m.sum(1) >= 2)
        q_turn = free & (player == q_seat)
        ours = free & ~q_turn
        acts = m.argmax(1).astype(np.int32)
        label = np.flatnonzero(q_turn | (ours & (rng.random(n) < p_ours)))
        if len(label):
            qside.player = player
            lab = qside(env, obs, mask, label)
            acts[label] = lab
            k, ok = label[qside.last_ok], qside.last_ok
            if len(k):
                rec["obs"].append(obs[k].astype(np.float16))
                rec["mask"].append(m[k])
                rec["act"].append(lab[ok].astype(np.int16))
                rec["top"].append(H.act(net, obs[k], m[k], greedy=True)[0].astype(np.int16))
                rec["decider"].append(player[k].astype(np.int8))
                rec["game"].append(k.astype(np.int32))
                rec["by"].append(ours[k].astype(np.int8))
                rec["qv"].append(qside.values(k))
        idx = np.flatnonzero(ours)
        if len(idx):
            student.player = player
            acts[idx] = student(env, obs, mask, idx)
        if hasattr(student, "observe"):
            student.observe(player, acts, live)
        mover = player.copy()
        chance = live & (acts >= E.A_ROBBER) & (acts <= E.A_BUYDEV)
        pre = {int(i): env.get_state(int(i)) for i in np.flatnonzero(chance)}
        obs, mask, player, done, info = env.step(acts)
        new = (done > 0) & live
        res[new] = info[new, 0]
        for i in np.flatnonzero(live & ~new):
            mirrors[i].apply(int(acts[i]), int(mover[i]), pre.get(int(i)), env.get_state(int(i)))
    env.close()
    d = {k: np.concatenate(v) for k, v in rec.items()}
    act, top, by = d.pop("act").astype(np.int64), d.pop("top"), d["by"]
    d["pol"] = np.zeros(d["mask"].shape, np.float16)
    d["pol"][np.arange(len(act)), act] = 1
    w = res[d["game"]]
    d["z"] = np.where(w == d["decider"], 1.0, np.where(w == 1 - d["decider"], -1.0, 0.0)).astype(np.float32)
    qv = d.pop("qv")
    d["root"] = np.where(np.isnan(qv), d["z"], qv).astype(np.float32)
    stats: Counter = Counter(qside.stats)
    for mr in mirrors:
        stats.update({k: v for k, v in mr.stats.items() if ":" not in k})
    hit = top == act
    info_d = {"games": n, "rows": len(act), "qatan_rows": int((by == 0).sum()), "our_rows": int((by == 1).sum()),
              "agree_qatan_turns": round(float(hit[by == 0].mean()), 3) if (by == 0).any() else None,
              "agree_our_turns": round(float(hit[by == 1].mean()), 3) if (by == 1).any() else None,
              "qatan_wins": round(float(np.mean(res == q_seat)), 3), "bridge": dict(stats)}  # fmt: skip
    return d, info_d


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m catan1v1.rl.qatanteach")
    ap.add_argument("--model", required=True, help="our net: plays our side and reports agreement")
    ap.add_argument("--out", required=True)
    ap.add_argument("--side", default="plain", help="our side, as setupmatch takes it")
    ap.add_argument("--preset", default="v53_fast", help="QATAN preset: v53, v53_fast or bare")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--chunk", type=int, default=16, help="most games QATAN searches in one batch (memory)")
    ap.add_argument("--p-ours", type=float, default=0.5, help="share of our side's moves QATAN also labels")
    ap.add_argument("--envs", type=int, default=128, help="games per shard")
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--shards", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=777)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    net = H.load(a.model).eval()
    student = make(a.side, net, a.envs, a.threads)
    qside = Q.QatanSide(a.preset, a.device, a.seed, a.chunk)
    t_end = time.time() + 3600 * a.hours
    k = len(glob.glob(os.path.join(a.out, "shard_*.npz")))
    while time.time() < t_end and k < a.shards:
        t0 = time.time()
        qside.stats.clear()
        d, info = gen_shard(student, net, qside, a.envs, a.seed + 1000 * k, a.p_ours, a.threads)
        p = os.path.join(a.out, f"shard_{k:03d}")
        np.savez_compressed(p + ".tmp.npz", **d)
        os.replace(p + ".tmp.npz", p + ".npz")
        print(f"shard {k}: {info} [{time.time() - t0:.0f}s]", flush=True)
        k += 1


if __name__ == "__main__":
    main()
