"""Train our net on high-budget search labels at positions from games against jvstokes's net.

gen:   our net (greedy) plays jvstokes's net, plus some jv-vs-jv games; a phase-weighted sample of positions
       is searched with our net at --sims, storing the search policy and root value. Resumable by shard.
train: cross-entropy towards the search policy, value towards a blend of game result and root value.

  python -m catan1v1.rl.teacher gen --out runs/teach/data --hours 3
  python -m catan1v1.rl.teacher train --data runs/teach/data --out models/hex2_teach.pt
"""

from __future__ import annotations

import argparse
import glob
import os
import time

import numpy as np
import torch

from ..core import engine as E
from . import hexzero as H
from .gpu import DEV
from .jvsearch import TorchEvaluator, search_config

# isort: split
from ..core import search as S

PHASE_P = (0.5, 0.35, 0.1, 0.15)  # setup, early 1-20, mid 21-59, late 60+


def gen_shard(ours, jv, pool, ev, n: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    env = E.VecEnv(n, seed=seed, threads=8)
    obs, mask, player = env.reset()
    g_ix = np.arange(n)
    our_seat = np.where(g_ix % 3 == 2, -1, (g_ix // 3) % 2)
    live = np.ones(n, bool)
    winner = np.full(n, -1)
    rec = {k: [] for k in ("obs", "mask", "pol", "logits", "root", "decider", "game", "phase")}
    while live.any():
        m = mask.astype(bool)
        turn = np.asarray(env.turn)
        ph = np.where(turn == 0, 0, np.where(turn <= 20, 1, np.where(turn < 60, 2, 3)))
        free = live & (m.sum(1) >= 2)
        pick = np.flatnonzero(free & (rng.random(n) < np.take(PHASE_P, ph)))
        mine = live & (player == our_seat)
        acts = np.zeros(n, np.int32)
        for net, sel in ((ours, mine), (jv, live & ~mine)):
            idx = np.flatnonzero(sel)
            if len(idx):
                acts[idx] = H.act(net, obs[idx], m[idx], greedy=True)[0]
        if len(pick):
            pool.set_roots_venv(env, pick)
            pool.run(ev)
            res = [pool.result(j) for j in range(len(pick))]
            with torch.no_grad(), torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
                lg, _ = ours(torch.from_numpy(obs[pick]).to(DEV))
            rec["obs"].append(obs[pick].astype(np.float16))
            rec["mask"].append(m[pick])
            rec["pol"].append(np.stack([r["policy"] for r in res]).astype(np.float16))
            rec["logits"].append(lg.float().clamp(-60, 60).cpu().numpy().astype(np.float16))
            rec["root"].append(np.array([r["q"][r["action"]] for r in res], np.float32))
            rec["decider"].append(player[pick].astype(np.int8))
            rec["game"].append(pick.astype(np.int32))
            rec["phase"].append(ph[pick].astype(np.int8))
        obs, mask, player, done, info = env.step(acts)
        fin = np.flatnonzero((done > 0) & live)
        winner[fin] = info[fin, 0]
        live[fin] = False
    env.close()
    out = {k: np.concatenate(v) for k, v in rec.items()}
    w = winner[out["game"]]
    out["z"] = np.where(w == out["decider"], 1.0, np.where(w == 1 - out["decider"], -1.0, 0.0)).astype(np.float32)
    return out


def gen(a) -> None:
    os.makedirs(a.out, exist_ok=True)
    ours, jv = H.load(a.model).eval(), H._JVNet().eval()
    pool = S.SearchPool(a.envs, search_config(f"sims={a.sims}"))
    ev = TorchEvaluator(ours)
    t_end = time.time() + 3600 * a.hours
    k = len(glob.glob(os.path.join(a.out, "shard_*.npz")))
    while time.time() < t_end and k < a.shards:
        t0 = time.time()
        d = gen_shard(ours, jv, pool, ev, a.envs, a.seed + 1000 * k)
        p = os.path.join(a.out, f"shard_{k:03d}.npz")
        np.savez_compressed(p + ".tmp.npz", **d)
        os.replace(p + ".tmp.npz", p)
        cnt = np.bincount(d["phase"], minlength=4)
        print(f"shard {k}: {len(d['z'])} rows (setup/early/mid/late {cnt.tolist()}) [{time.time() - t0:.0f}s]",
              flush=True)  # fmt: skip
        k += 1


def load(paths):
    """Rows from these shards, minus games cut off at the action limit (z = 0): those are stuck loops."""
    parts = [dict(np.load(p)) for p in paths]
    d = {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}
    keep = d["z"] != 0
    return d if keep.all() else {k: v[keep] for k, v in d.items()}


def kinds(mask: np.ndarray, act: np.ndarray) -> np.ndarray:
    """0 = other move, 1 = setup settlement or road (nothing else legal, not even ending the turn), 2 = robber tile."""
    k = np.zeros(len(act), np.int8)
    stuck = (mask[:, E.A_END] == 0) & (mask[:, E.A_ROLL] == 0)
    k[stuck & ((act < E.A_CITY) | ((act >= E.A_ROAD) & (act < E.A_ROBBER)))] = 1
    k[(act >= E.A_ROBBER) & (act < E.A_BUYDEV)] = 2
    return k


def metrics(net, d, batch: int = 2048) -> dict:
    n = len(d["z"])
    hit, ce = np.zeros(n, bool), 0.0
    with torch.no_grad():
        for b in range(0, n, batch):
            o = torch.from_numpy(d["obs"][b : b + batch]).to(DEV).float()
            m = torch.from_numpy(d["mask"][b : b + batch]).to(DEV)
            t = torch.from_numpy(d["pol"][b : b + batch]).to(DEV).float()
            lg, _ = H.forward(net, o, m)
            hit[b : b + batch] = (lg.argmax(-1) == t.argmax(-1)).cpu().numpy()
            ce += -(t * torch.log_softmax(lg, -1).clamp(min=-30)).sum(-1).sum().item()
    k = kinds(d["mask"], d["pol"].argmax(1))
    out = {"agree": round(float(hit.mean()), 4), "ce": round(ce / n, 4)}
    out.update(
        {f"agree_{s}": round(float(hit[k == i].mean()), 4) for i, s in ((1, "setup"), (2, "robber")) if (k == i).any()}
    )
    return out


def rows(p) -> int:
    with np.load(p) as d:
        return int((d["z"] != 0).sum())


def train(a) -> None:
    """Streams the shards in random groups of --group, so the data never has to fit in memory at once."""
    paths = sorted(glob.glob(os.path.join(a.data, "shard_*.npz")))
    hold, paths = load(paths[-1:]), paths[:-1]
    net = H.load(a.model, attn=tuple(int(x) for x in a.attn.split(",") if x))
    n = sum(rows(p) for p in paths)
    print(f"train {n} rows in {len(paths)} shards, holdout {len(hold['z'])}; before {metrics(net.eval(), hold)}",
          flush=True)  # fmt: skip
    ref = None
    if a.keep > 0:
        import copy

        ref = copy.deepcopy(net).eval()
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    scaler = torch.amp.GradScaler(DEV.type, enabled=DEV.type == "cuda")
    rng = np.random.default_rng(0)
    w_kind = np.array([1.0, a.weight_setup, a.weight_robber], np.float32)
    steps, s, tot = int(a.epochs * n / a.batch), 0, np.zeros(2)
    net.train()
    while s < steps:
        order = rng.permutation(len(paths))
        for g0 in range(0, len(order), a.group):
            if s >= steps:
                break
            tr = load([paths[i] for i in order[g0 : g0 + a.group]])
            obs, mask = torch.from_numpy(tr["obs"]), torch.from_numpy(tr["mask"])
            pol = torch.from_numpy(tr["pol"])
            vt = torch.from_numpy(a.z_mix * tr["z"] + (1 - a.z_mix) * tr["root"])
            wt = torch.from_numpy(w_kind[kinds(tr["mask"], tr["pol"].argmax(1))])
            del tr
            perm = torch.from_numpy(rng.permutation(len(vt)))
            for b0 in range(0, len(vt) - a.batch + 1, a.batch):
                if s >= steps:
                    break
                j = perm[b0 : b0 + a.batch]
                o, m = obs[j].to(DEV).float(), mask[j].to(DEV)
                t, z, w = pol[j].to(DEV).float(), vt[j].to(DEV), wt[j].to(DEV)
                if ref is not None:
                    with torch.no_grad():
                        t = (1 - a.keep) * t + a.keep * torch.softmax(H.forward(ref, o, m)[0].float(), -1)
                for pg in opt.param_groups:
                    pg["lr"] = a.lr * min(1.0, (s + 1) / 200)
                lg, v = H.forward(net, o, m)
                pl = (-(t * torch.log_softmax(lg, -1).clamp(min=-30)).sum(-1) * w).sum() / w.sum()
                vl = ((v - z) ** 2).mean()
                loss = pl + a.value_coef * vl
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                tot += [pl.item(), vl.item()]
                s += 1
                if s % 500 == 0 or s == steps:
                    print(f"step {s}/{steps} pol {tot[0] / 500:.4f} val {tot[1] / 500:.4f}", flush=True)
                    tot[:] = 0
    net.eval()
    print(f"after {metrics(net, hold)}", flush=True)
    H.save(net, a.out, {"teacher": vars(a)})


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m catan1v1.rl.teacher")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--model", default="models/hex2_u425.pt")
    g.add_argument("--out", required=True)
    g.add_argument("--envs", type=int, default=512)
    g.add_argument("--sims", type=int, default=2048)
    g.add_argument("--hours", type=float, default=3.0)
    g.add_argument("--shards", type=int, default=1000)
    g.add_argument("--seed", type=int, default=4242)
    t = sub.add_parser("train")
    t.add_argument("--model", default="models/hex2_u425.pt")
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=float, default=2.0)
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--value-coef", type=float, default=0.5)
    t.add_argument("--z-mix", type=float, default=0.5)
    t.add_argument("--weight-setup", type=float, default=1.0, help="loss weight of setup settlement/road rows")
    t.add_argument("--weight-robber", type=float, default=1.0, help="loss weight of robber-tile rows")
    t.add_argument("--attn", default="", help="attention after these blocks, e.g. 3,6,9 (new ones start at zero)")
    t.add_argument("--group", type=int, default=12, help="shards held in memory at once (about 0.2 GB each)")
    t.add_argument("--keep", type=float, default=0.0, help="share of the target taken from the starting net's policy")
    a = ap.parse_args(argv)
    gen(a) if a.cmd == "gen" else train(a)


if __name__ == "__main__":
    main()
