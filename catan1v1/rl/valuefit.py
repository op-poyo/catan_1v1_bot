"""Value fine-tune for our net: train the win estimate on low-noise labels, with the policy held near its start.

Two label sources (the idea follows jvstokes's stage-3 value fine-tune; the code and net are ours):
  opening  greedy self-play with explored setup settlements, stopped at turn ``--turn``; the label is the net's
           own value at that point (or the result if the game ended), so opening positions get far less dice
           noise than the final result gives them.
  late     positions from turn ``--turn-min`` on, from games of our net against itself and jvstokes's net,
           each labelled by the mean result of ``--rollouts`` greedy playouts.

  python -m catan1v1.rl.valuefit opening --out runs/vf/open --boards 200000
  python -m catan1v1.rl.valuefit late --out runs/vf/late --positions 90000
  python -m catan1v1.rl.valuefit train --data runs/vf/open,runs/vf/late --out models/hex2_vf.pt
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import time

import numpy as np
import torch

from ..external.jvstokes import JV_DIR, E
from . import hexzero as H
from .gpu import DEV
from .jvsearch import TorchEvaluator

# isort: split
from catan import audit as A  # jvstokes is on sys.path via ..external.jvstokes
from catan.rollout import _rollouts

STAGES = (("setup", -1, 0), ("t0-10", 0, 10), ("t11-24", 11, 24), ("t25-49", 25, 49), ("t50-79", 50, 79),
          ("t80+", 80, 10**6))  # fmt: skip


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def _save(out: str, s: int, rows: dict, stats: dict) -> None:
    path = os.path.join(out, f"shard_{s:05d}.npz")
    np.savez_compressed(path[:-4] + ".tmp.npz", **rows)
    os.replace(path[:-4] + ".tmp.npz", path)
    with open(path[:-4] + ".json", "w") as f:
        json.dump(stats, f, indent=1)


def _done(out: str, s: int) -> bool:
    return os.path.exists(os.path.join(out, f"shard_{s:05d}.npz"))


def cmd_opening(a) -> None:
    spec = importlib.util.spec_from_file_location("jv_opening_value", os.path.join(JV_DIR, "scripts/opening_value.py"))
    ov = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ov)
    ev = TorchEvaluator(H.load(a.model))
    os.makedirs(a.out, exist_ok=True)
    shards = -(-a.boards // a.shard_boards)
    for s in range(shards):
        if _done(a.out, s):
            continue
        k = min(a.shard_boards, a.boards - s * a.shard_boards)
        rows, stats = ov.generate(ev, k, turn=a.turn, explore=a.explore, top_k=a.top_k, keep=a.keep,
                                  num_envs=a.envs, threads=8, seed=a.seed * 100_003 + s)  # fmt: skip
        rows["game"] += s * 10_000_000
        _save(a.out, s, rows, {**stats, "kind": "opening", "shard": s, "model": a.model, "turn": a.turn})
        log(f"opening shard {s + 1}/{shards}: {json.dumps(stats)}")


def sample_states(net, jv, n_pos: int, turn_min: int, keep: float, per_game: int, envs: int, seed: int) -> dict:
    """Positions from greedy games of ``net`` vs itself (even games) and vs ``jv`` (odd games), seats alternating."""
    rng = np.random.default_rng(seed)
    env = E.VecEnv(envs, seed=seed, threads=8)
    obs, mask, player = env.reset()
    gid = np.arange(envs, dtype=np.int64)
    taken = np.zeros(envs, np.int64)
    out: dict[str, list] = {"state": [], "turn": [], "decider": [], "game": []}
    got, nxt = 0, envs
    while got < n_pos:
        m = mask.astype(bool)
        vs_jv = gid % 2 == 1
        jv_turn = vs_jv & (player != (gid // 2) % 2)
        acts = np.zeros(envs, np.int32)
        for who, sel in ((net, ~jv_turn), (jv, jv_turn)):
            idx = np.flatnonzero(sel)
            if len(idx):
                acts[idx] = H.act(who, obs[idx], m[idx], greedy=True)[0]
        ph = A.phases_from_masks(m)
        pick = np.flatnonzero((ph >= 2) & (env.turn >= turn_min) & (m.sum(1) >= 2) & (taken < per_game)
                              & (rng.random(envs) < keep))  # fmt: skip
        if len(pick):
            out["state"].append(env.get_flat_states(pick))
            out["turn"].append(env.turn[pick].copy())
            out["decider"].append(player[pick].copy())
            out["game"].append(gid[pick].copy())
            taken[pick] += 1
            got += len(pick)
        obs, mask, player, done, _ = env.step(acts)
        fin = np.flatnonzero(done > 0)
        if len(fin):
            gid[fin] = np.arange(nxt, nxt + len(fin))
            nxt += len(fin)
            taken[fin] = 0
    env.close()
    res = {k: np.concatenate(v)[:n_pos] for k, v in out.items()}
    return res


def cmd_late(a) -> None:
    net = H.load(a.model).eval()
    ev = TorchEvaluator(net)
    os.makedirs(a.out, exist_ok=True)
    shards = -(-a.positions // a.chunk)
    jv = H._JVNet().eval()
    t0 = time.time()
    for s in range(shards):
        if _done(a.out, s):
            continue
        k = min(a.chunk, a.positions - s * a.chunk)
        pos = sample_states(net, jv, k, a.turn_min, a.keep, a.per_game, a.envs, a.seed * 100_003 + s)
        games = [A.game_from_state(x) for x in pos["state"]]
        obs = np.stack([g.obs(version=2) for g in games]).astype(np.float16)
        mask = np.stack([g.legal() for g in games]).astype(bool)
        logits, value = A.net_forward(ev, obs.astype(np.float32))
        win, _ = _rollouts(ev, pos["state"], a.rollouts, num_envs=a.envs, seed=a.seed * 1000 + s, threads=8)
        mean = (2.0 * win / a.rollouts - 1.0).astype(np.float32)
        rows = {"obs": obs, "mask": mask, "logits0": logits.astype(np.float16), "value0": value.astype(np.float32),
                "target": mean, "setup": np.zeros(k, bool), "turn": pos["turn"].astype(np.int16),
                "decider": pos["decider"].astype(np.int8), "game": pos["game"] + s * 10_000_000,
                "explored": np.zeros(k, bool), "ended": np.ones(k, bool)}  # fmt: skip
        err = value.astype(np.float64) - mean
        stats = {"kind": "late", "shard": s, "rows": k, "model": a.model, "rollouts": a.rollouts,
                 "turn_min": a.turn_min,
                 "net_rmse": float(np.sqrt((err**2).mean())), "net_corr": float(np.corrcoef(value, mean)[0, 1]),
                 "label_noise_sd": float(np.sqrt(np.maximum(0, 1 - mean**2).mean() / a.rollouts))}  # fmt: skip
        _save(a.out, s, rows, stats)
        log(f"late shard {s + 1}/{shards}: net vs playouts rmse {stats['net_rmse']:.3f} corr {stats['net_corr']:.3f} "
            f"(label noise {stats['label_noise_sd']:.3f}) [{time.time() - t0:.0f}s]")  # fmt: skip


KEYS = ("obs", "mask", "logits0", "target", "setup", "turn", "game")


def load_rows(dirs: list[str]) -> dict:
    paths = [p for d in dirs for p in sorted(glob.glob(os.path.join(d, "shard_*.npz"))) if ".tmp" not in p]
    if not paths:
        raise FileNotFoundError(f"no shards in {dirs}")
    sizes = []
    for p in paths:
        with np.load(p) as zf:
            sizes.append(len(zf["target"]))
            if len(sizes) == 1:
                spec = {k: (zf[k].shape[1:], zf[k].dtype) for k in KEYS}
    out = {k: np.empty((sum(sizes), *shp), dt) for k, (shp, dt) in spec.items()}
    at = 0
    for i, (p, n) in enumerate(zip(paths, sizes)):
        with np.load(p) as zf:
            for k in KEYS:
                out[k][at : at + n] = zf[k]
        out["game"][at : at + n] += 1_000_000_000 * i
        at += n
    return out


@torch.no_grad()
def values(net, obs: np.ndarray, batch: int = 4096) -> np.ndarray:
    out = []
    for s in range(0, len(obs), batch):
        o = torch.from_numpy(obs[s : s + batch]).to(DEV).float()
        with torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
            out.append(net(o)[1].float().cpu().numpy())
    return np.concatenate(out)


def stage_scores(net, d: dict, idx: np.ndarray) -> dict:
    v = values(net, d["obs"][idx]).astype(np.float64)
    y = d["target"][idx].astype(np.float64)
    out = {}
    for name, lo, hi in STAGES:
        setup = d["setup"][idx]
        m = setup if name == "setup" else ~setup & (d["turn"][idx] >= lo) & (d["turn"][idx] <= hi)
        if m.sum() > 10:
            out[name] = {"mse": round(float(((y[m] - v[m]) ** 2).mean()), 4),
                         "corr": round(float(np.corrcoef(v[m], y[m])[0, 1]), 4), "n": int(m.sum())}  # fmt: skip
    return out


def cmd_train(a) -> None:
    d = load_rows(a.data.split(","))
    held = (d["game"] * 1_000_003 % 1_000_000_007) % a.holdout == 0
    tr, hv = np.flatnonzero(~held), np.flatnonzero(held)
    log(f"{len(tr)} training rows ({int(d['setup'][tr].sum())} setup), {len(hv)} held out")
    net = H.load(a.model).train()
    log(f"before: {json.dumps(stage_scores(net, d, hv))}")
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    scaler = torch.amp.GradScaler(DEV.type, enabled=DEV.type == "cuda")
    rng = np.random.default_rng(a.seed)
    steps = max(1, int(a.epochs * len(tr) / a.batch))
    obs, mask = torch.from_numpy(d["obs"]), torch.from_numpy(d["mask"])
    lg0, tgt = torch.from_numpy(d["logits0"]), torch.from_numpy(d["target"])
    tot, cnt = np.zeros(2), 0
    t0 = time.time()
    for s in range(steps):
        j = torch.from_numpy(rng.choice(tr, a.batch))
        o, m = obs[j].to(DEV).float(), mask[j].to(DEV)
        l0, z = lg0[j].to(DEV).float(), 0.5 * (tgt[j].to(DEV) + 1)
        lr = a.lr * min(1.0, (s + 1) / 100) * 0.5 * (1 + np.cos(np.pi * s / steps))
        for pg in opt.param_groups:
            pg["lr"] = lr
        logits, v = H.forward(net, o, m)
        p = (0.5 * (v + 1)).clamp(1e-5, 1 - 1e-5)
        bce = -(z * p.log() + (1 - z) * (1 - p).log()).mean()
        logp = torch.log_softmax(logits, -1)
        logp0 = torch.log_softmax(l0.masked_fill(~m, -1e9), -1)
        kl = torch.where(m, logp0.exp() * (logp0 - logp), torch.zeros_like(logp)).sum(-1).mean()
        loss = bce + a.anchor * kl
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        tot += [bce.item(), kl.item()]
        cnt += 1
        if (s + 1) % a.log_every == 0 or s + 1 == steps:
            b, k = tot / cnt
            log(f"step {s + 1}/{steps}: bce {b:.4f} kl {k:.4f} [{time.time() - t0:.0f}s]")
            tot[:], cnt = 0, 0
    net.eval()
    sc = stage_scores(net, d, hv)
    log(f"after: {json.dumps(sc)}")
    H.save(net, a.out, {"valuefit": {"data": a.data, "steps": steps, "lr": a.lr, "anchor": a.anchor, "held": sc}})
    log(f"saved {a.out}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m catan1v1.rl.valuefit")
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("opening")
    o.add_argument("--model", default="models/hex2_u425.pt")
    o.add_argument("--out", required=True)
    o.add_argument("--boards", type=int, default=200_000)
    o.add_argument("--shard-boards", type=int, default=25_000)
    o.add_argument("--turn", type=int, default=24)
    o.add_argument("--explore", type=float, default=0.35)
    o.add_argument("--top-k", type=int, default=8)
    o.add_argument("--keep", type=float, default=0.1)
    o.add_argument("--envs", type=int, default=2048)
    o.add_argument("--seed", type=int, default=0)
    la = sub.add_parser("late")
    la.add_argument("--model", default="models/hex2_u425.pt")
    la.add_argument("--out", required=True)
    la.add_argument("--positions", type=int, default=90_000)
    la.add_argument("--chunk", type=int, default=6_000)
    la.add_argument("--turn-min", type=int, default=25)
    la.add_argument("--keep", type=float, default=0.03)
    la.add_argument("--per-game", type=int, default=6)
    la.add_argument("--rollouts", type=int, default=8)
    la.add_argument("--envs", type=int, default=2048)
    la.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("train")
    t.add_argument("--model", default="models/hex2_u425.pt")
    t.add_argument("--data", required=True, help="comma-separated shard directories")
    t.add_argument("--out", required=True)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--epochs", type=float, default=2.0)
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--anchor", type=float, default=1.0, help="weight of KL(start policy || policy)")
    t.add_argument("--holdout", type=int, default=20)
    t.add_argument("--log-every", type=int, default=1000)
    t.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    {"opening": cmd_opening, "late": cmd_late, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()
