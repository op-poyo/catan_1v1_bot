"""Train the value head on differences between sibling moves.

``gen``: positions from net self-play. At each, the net's top ``--cands`` moves are each played out ``--rolls``
times by the net with common random numbers (as in ``rankcheck``): playout k of every candidate shares its engine
seed and sampling noise, so the luck mostly cancels in the difference between two candidates. A shard row is the
root state, the candidate moves, the K seeds and the K results per candidate (from the root mover's view).
``train``: fine-tune so the net's value difference between each candidate's child and the top move's child
matches the playout difference (``--wd``), plus the child value against the playout mean (``--wa``), with the
policy KL-anchored to the starting net. A child is rebuilt from the root state, a stored seed and the move, so
moves with chance (dice, steals, dev cards) are averaged over ``--copies`` of their outcomes.
Both report, on held-out positions, how well the net's value differences track the playout differences
(correlation, and the same with the playout noise removed) - the ``rankcheck`` measure, without a full run.

  python -m catan1v1.rl.sibling gen --model runs/qteach/net_a4.pt --out runs/sib/data --hours 8
  python -m catan1v1.rl.sibling train --model runs/qteach/net_a4.pt --data runs/sib/data --out runs/sib/net.pt
"""

from __future__ import annotations

import argparse
import glob
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..core import engine as E
from . import hexzero as H
from .rankcheck import playouts, positions


@torch.no_grad()
def gen(a) -> None:
    net = H.load(a.model).to(H.DEV).eval()
    os.makedirs(a.out, exist_ok=True)
    k0 = len(glob.glob(os.path.join(a.out, f"shard_{a.seed}_*.npz")))
    rng = np.random.default_rng(a.seed)
    gen_ = torch.Generator(device=H.DEV)
    gen_.manual_seed(a.seed + 2)
    C, K, B = a.cands, a.rolls, a.batch
    cfg = E.Config(auto_forced=0)
    root = E.VecEnv(B, seed=a.seed, threads=a.threads, config=cfg)
    po = E.VecEnv(B * C * K, seed=a.seed, threads=a.threads, config=cfg)
    t0, shard = time.time(), k0
    while shard - k0 < a.shards and time.time() - t0 < a.hours * 3600:
        ST = positions(net, a.positions, a.envs, a.sample, a.threads, a.seed + 1000 * shard, a.warmup)
        rows = {k: [] for k in ("state", "cand", "real", "seeds", "Q")}
        for s in range(0, len(ST) - B + 1, B):
            st = ST[s : s + B]
            root.set_states(np.arange(B), st, rng.integers(1, 2**63, B, dtype=np.uint64))
            mask, rp = root.mask.copy(), root.player.copy()
            lg = H.forward(net, torch.from_numpy(root.obs).to(H.DEV), torch.from_numpy(mask).to(H.DEV).bool())[0]
            cand = lg.topk(C, -1).indices.cpu().numpy().astype(np.int32)
            real = mask[np.arange(B)[:, None], cand] > 0
            real[:, 0] = True
            cand = np.where(real, cand, cand[:, :1])
            seeds = rng.integers(1, 2**63, (B, K), dtype=np.uint64)
            po.set_states(np.arange(B * C * K), np.repeat(st, C * K, 0), np.repeat(seeds[:, None], C, 1).reshape(-1))
            ended = po.step(np.repeat(cand.reshape(-1), K))[3].reshape(B, C, K) > 0
            res, fin = playouts(net, po, B, C, K, rp, a.max_steps, gen_)
            ok = fin.all((1, 2)) & ~ended.any((1, 2)) & (real.sum(1) > 1)
            rows["state"].append(st[ok]), rows["cand"].append(cand[ok]), rows["real"].append(real[ok])
            rows["seeds"].append(seeds[ok]), rows["Q"].append(res[ok].astype(np.int8))
        d = {k: np.concatenate(v) for k, v in rows.items()}
        np.savez(os.path.join(a.out, f"shard_{a.seed}_{shard:04d}.npz"), **d)
        shard += 1
        print(f"shard {shard - k0}: {len(d['Q'])} positions, {time.time() - t0:.0f}s", flush=True)
        report_q(d["Q"].astype(np.float32), d["real"], None, "  playouts")


def report_q(Q, real, V, tag) -> None:
    """Spread and noise of the playout differences vs the top move; with ``V``, how well V's differences track them."""
    K = Q.shape[2]
    pair = real.copy()
    pair[:, 0] = False
    dq = (Q.mean(2) - Q[:, :1].mean(2))[pair]
    noise2 = ((Q - Q[:, :1]).var(2, ddof=1) / K)[pair].mean()
    true = np.sqrt(max(dq.var() - noise2, 1e-9))
    out = f"{tag}: {pair.sum()} pairs, diff spread {dq.std():.3f}, noise {np.sqrt(noise2):.3f}, true {true:.3f}"
    if V is not None:
        dv = (V - V[:, :1])[pair]
        c = np.corrcoef(dq, dv)[0, 1]
        out += f" | value diff corr {c:.3f} (noise removed {c * dq.std() / true:.3f})"
        out += f", error {np.sqrt(max(((dv - dq) ** 2).mean() - noise2, 0)):.3f}"
    print(out, flush=True)


class Children:
    """Rebuilds candidate children (root state + seed + move) and returns their obs, mask and value sign."""

    def __init__(self, n, threads, seed):
        self.env = E.VecEnv(n, seed=seed, threads=threads, config=E.Config(auto_forced=0))

    def build(self, state, cand, seeds, pick):
        """``pick``: (P, S) indices into each position's seeds. Returns (P*C*S) obs, mask, sign; and root obs, mask."""
        P, C = cand.shape
        S = pick.shape[1]
        n = P * C * S
        sd = np.take_along_axis(seeds, pick, 1)
        idx = np.arange(n)
        self.env.set_states(idx, np.repeat(state, C * S, 0), np.repeat(sd[:, None], C, 1).reshape(-1))
        r = idx[:: C * S]
        robs, rmask, rp = self.env.obs[r].copy(), self.env.mask[r].copy(), self.env.player[r].copy()
        acts = np.zeros(self.env.num_envs, np.int32)
        acts[:n] = np.repeat(cand.reshape(-1), S)
        if n < self.env.num_envs:
            self.env.set_states(np.arange(n, self.env.num_envs), np.repeat(state[:1], self.env.num_envs - n, 0),
                                np.ones(self.env.num_envs - n, np.uint64))  # fmt: skip
            acts[n:] = np.argmax(self.env.mask[n:], 1)
        self.env.step(acts)
        sign = np.where(self.env.player[:n] == np.repeat(rp, C * S), 1.0, -1.0).astype(np.float32)
        return self.env.obs[:n].copy(), self.env.mask[:n].copy(), sign, robs, rmask


def _load(path):
    parts = {}
    for f in sorted(glob.glob(os.path.join(path, "shard_*.npz"))):
        for k, v in np.load(f).items():
            parts.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in parts.items()}


def values(net, ch, d, idx, S, bs=64):
    out = []
    for s in range(0, len(idx), bs):
        b = idx[s : s + bs]
        pick = np.tile(np.arange(S), (len(b), 1))
        o, m, sign, *_ = ch.build(d["state"][b], d["cand"][b], d["seeds"][b], pick)
        v = H.forward(net, torch.from_numpy(o).to(H.DEV), torch.from_numpy(m).to(H.DEV).bool())[1].cpu().numpy()
        out.append((v * sign).reshape(len(b), -1, S).mean(2))
    return np.concatenate(out)


def train(a) -> None:
    d = _load(a.data)
    n, C = d["cand"].shape
    rng = np.random.default_rng(0)
    val = rng.random(n) < a.val
    tr, va = np.flatnonzero(~val), np.flatnonzero(val)
    print(n, "positions,", len(va), "held out", flush=True)
    ch = Children(a.bs * C * a.copies, a.threads, 7)
    chv = Children(64 * C * a.eval_copies, a.threads, 8)
    Qf = d["Q"].astype(np.float32)
    m_all = Qf.mean(2)
    old = H.load(a.model).to(H.DEV).eval()
    net = H.load(a.model).to(H.DEV).eval()
    with torch.no_grad():
        report_q(Qf[va], d["real"][va], values(net, chv, d, va, a.eval_copies), "start")
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    scaler = torch.amp.GradScaler(enabled=H.DEV.type == "cuda")
    K = d["seeds"].shape[1]
    for ep in range(a.epochs):
        net.train()
        rng.shuffle(tr)
        for s in range(0, len(tr) - a.bs + 1, a.bs):
            b = np.sort(tr[s : s + a.bs])
            pick = np.stack([rng.choice(K, a.copies, replace=False) for _ in b])
            o, m, sign, ro, rm = ch.build(d["state"][b], d["cand"][b], d["seeds"][b], pick)
            o = torch.from_numpy(np.concatenate([o, ro])).to(H.DEV)
            mk = torch.from_numpy(np.concatenate([m, rm])).to(H.DEV).bool()
            with torch.autocast(H.DEV.type, dtype=torch.float16, enabled=H.DEV.type == "cuda"):
                lg, v = net(o)[:2]
            nc = len(sign)
            v = (v[:nc].float() * torch.from_numpy(sign).to(H.DEV)).view(len(b), C, a.copies).mean(2)
            lg = lg[nc:].float().masked_fill(~mk[nc:], -1e9)
            tq = torch.from_numpy(m_all[b]).to(H.DEV)
            real = torch.from_numpy(d["real"][b]).to(H.DEV)
            pair = real.clone()
            pair[:, 0] = False
            loss = a.wd * (((v - v[:, :1]) - (tq - tq[:, :1]))[pair] ** 2).mean()
            loss = loss + a.wa * ((v - tq)[real] ** 2).mean()
            with torch.no_grad():
                lo = H.forward(old, o[nc:], mk[nc:])[0]
            kl = (F.softmax(lo, -1) * (F.log_softmax(lo, -1) - F.log_softmax(lg, -1))).sum(-1).mean()
            loss = loss + a.wkl * kl
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        net.eval()
        with torch.no_grad():
            report_q(
                Qf[va], d["real"][va], values(net, chv, d, va, a.eval_copies), f"epoch {ep + 1} (KL {kl.item():.4f})"
            )
        H.save(net, a.out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--model", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--positions", type=int, default=512, help="positions per shard")
    g.add_argument("--envs", type=int, default=256)
    g.add_argument("--sample", type=float, default=0.02)
    g.add_argument("--warmup", type=int, default=1000, help="self-play steps before sampling (spreads game stages)")
    g.add_argument("--cands", type=int, default=6)
    g.add_argument("--rolls", type=int, default=32)
    g.add_argument("--batch", type=int, default=32, help="positions per batch")
    g.add_argument("--max-steps", type=int, default=2000)
    g.add_argument("--hours", type=float, default=8.0)
    g.add_argument("--shards", type=int, default=1000)
    g.add_argument("--threads", type=int, default=8)
    g.add_argument("--seed", type=int, default=1)
    t = sub.add_parser("train")
    t.add_argument("--model", required=True)
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--wd", type=float, default=4.0, help="weight of the sibling-difference loss")
    t.add_argument("--wa", type=float, default=0.5, help="weight of child value vs playout mean")
    t.add_argument("--wkl", type=float, default=1.0)
    t.add_argument("--copies", type=int, default=4, help="outcomes per child averaged in training")
    t.add_argument("--eval-copies", type=int, default=8)
    t.add_argument("--val", type=float, default=0.1, help="share of positions held out")
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--lr", type=float, default=3e-5)
    t.add_argument("--bs", type=int, default=64, help="positions per batch")
    t.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    {"gen": gen, "train": train}[a.cmd](a)


if __name__ == "__main__":
    main()
