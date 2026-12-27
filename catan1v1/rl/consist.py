"""Win-estimate consistency across turn ends.

``gen``: net self-play. Each pre-roll position gets Vbar, the net's value averaged over K dice rolls.
A position where the net ends its turn with p > 0.9 gets target -Vbar of the opponent's next (pre-roll) position.
``rollout``: positions from net self-play, each labelled with the mean result of ``--rolls`` playouts by the net
(target ``z``) and the real game result (``zg``, used for the held-out report).
``train``: fine-tune toward game results plus ``--wc`` x those targets, KL-anchored to the starting policy;
reports on held-out games: result MSE, the value jump across those turn ends, pre-roll vs dice-average gap.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..core import engine as E
from . import hexzero as H


def _values(net, obs, mask, bs=4096):
    out = []
    with torch.no_grad():
        for s in range(0, len(obs), bs):
            o = torch.from_numpy(np.asarray(obs[s : s + bs], np.float32)).to(H.DEV)
            m = torch.from_numpy(np.asarray(mask[s : s + bs]).astype(bool)).to(H.DEV)
            out.append(H.forward(net, o, m)[1].float().cpu().numpy())
    return np.concatenate(out)


def gen(a) -> None:
    net = H.load(a.model).to(H.DEV).eval()
    rng = np.random.default_rng(a.seed)
    cfg = E.Config(auto_forced=0)
    N, K, C = a.envs, a.rolls, 64
    env = E.VecEnv(N, seed=a.seed, threads=a.threads, config=cfg)
    env.reset()
    scr = E.VecEnv(C * K, seed=a.seed + 1, threads=a.threads, config=cfg)
    scr.reset()
    obs, mask, player = env.obs, env.mask, env.player
    OBS, M, Z, G, P, TGT, KIND, NXT = [], [], [], [], [], [], [], []
    rows = [[] for _ in range(N)]
    gid, ng = np.arange(N), N
    last_end = -np.ones(N, int)
    t0 = time.time()

    def vbar(idx):
        res = np.zeros(len(idx), np.float32)
        st = env.get_flat_states(idx)
        for s in range(0, len(idx), C):
            ch, who = st[s : s + C], env.player[idx[s : s + C]]
            n = len(ch)
            ch = np.concatenate([ch, np.repeat(ch[:1], C - n, 0)])
            who = np.concatenate([who, np.repeat(who[:1], C - n)])
            scr.set_states(np.arange(C * K), np.repeat(ch, K, 0), rng.integers(1, 2**63, C * K, dtype=np.uint64))
            scr.step(np.full(C * K, E.A_ROLL, np.int32))
            v = _values(net, scr.obs, scr.mask)
            v = np.where(scr.player == np.repeat(who, K), v, -v).reshape(C, K).mean(1)
            res[s : s + n] = v[:n]
        return res

    for t in range(a.steps):
        act, lp, *_ = H.act(net, obs, mask, greedy=False)
        p = np.exp(lp.cpu().numpy())
        pre = np.flatnonzero(mask[:, E.A_ROLL] > 0)
        tgt = np.full(N, np.nan, np.float32)
        if len(pre):
            tgt[pre] = vbar(pre)
        kind = np.where(mask[:, E.A_ROLL] > 0, 1, np.where((act == E.A_END) & (p > 0.9), 2, 0))
        sel = (kind > 0) | (rng.random(N) < a.keep)
        for i in range(N):
            if not sel[i]:
                last_end[i] = -1
                continue
            r = len(Z)
            OBS.append(obs[i].astype(np.float16))
            M.append(mask[i].astype(bool))
            P.append(player[i])
            G.append(gid[i])
            TGT.append(tgt[i])
            KIND.append(kind[i])
            NXT.append(-1)
            Z.append(0.0)
            rows[i].append(r)
            if kind[i] == 1 and last_end[i] >= 0:
                TGT[last_end[i]], NXT[last_end[i]] = -tgt[i], r
            last_end[i] = r if kind[i] == 2 else -1
        obs, mask, player, done, info = env.step(act)
        for i in np.flatnonzero(done):
            w = info[i, 0]
            for r in rows[i]:
                Z[r] = 0.0 if w < 0 else (1.0 if P[r] == w else -1.0)
            rows[i], gid[i], ng, last_end[i] = [], ng, ng + 1, -1
        if t % 500 == 0:
            print(t, len(Z), "rows", ng - N, "games", f"{time.time() - t0:.0f}s", flush=True)
    keep = np.ones(len(Z), bool)
    for rr in rows:
        keep[rr] = False
    newid = np.cumsum(keep) - 1
    nxt = np.array(NXT)
    nxt = np.where((nxt >= 0) & keep[np.maximum(nxt, 0)], newid[np.maximum(nxt, 0)], -1)
    TGT, KIND = np.array(TGT, np.float32), np.array(KIND, np.int8)
    TGT[(KIND == 2) & (nxt < 0)] = np.nan
    np.savez(a.out, obs=np.array(OBS)[keep], mask=np.array(M)[keep], z=np.array(Z, np.float32)[keep],
             game=(np.array(G) + a.seed * 10_000_000)[keep], tgt=TGT[keep], kind=KIND[keep], nxt=nxt[keep])  # fmt: skip
    print("saved", keep.sum(), "rows", ng - N, "finished games", flush=True)


def rollout(a) -> None:
    net = H.load(a.model).to(H.DEV).eval()
    rng = np.random.default_rng(a.seed)
    cfg = E.Config(auto_forced=0)
    N, K = a.envs, a.rolls
    env = E.VecEnv(N, seed=a.seed, threads=a.threads, config=cfg)
    env.reset()
    obs, mask, player = env.obs, env.mask, env.player
    ST, OBS, M, P, G, ZG = [], [], [], [], [], []
    rows = [[] for _ in range(N)]
    gid, ng, t0 = np.arange(N), N, time.time()
    for _ in range(a.steps):
        act = H.act(net, obs, mask, greedy=False)[0]
        pick = np.flatnonzero((rng.random(N) < a.sample) & (mask.sum(1) > 1))
        if len(pick):
            for i, st in zip(pick, env.get_flat_states(pick)):
                rows[i].append(len(ZG))
                ST.append(st), OBS.append(obs[i].astype(np.float16)), M.append(mask[i].astype(bool))
                P.append(player[i]), G.append(gid[i]), ZG.append(np.nan)
        obs, mask, player, done, info = env.step(act)
        for i in np.flatnonzero(done):
            w = info[i, 0]
            for r in rows[i]:
                ZG[r] = 0.0 if w < 0 else (1.0 if P[r] == w else -1.0)
            rows[i], gid[i], ng = [], ng, ng + 1
    ZG, P, ST = np.array(ZG, np.float32), np.array(P), np.array(ST)
    n = len(ZG)
    print(n, "positions from", ng - N, "finished games", f"{time.time() - t0:.0f}s", flush=True)
    Z = np.full(n, np.nan, np.float32)
    B = max(1, a.batch // K)
    ro = E.VecEnv(B * K, seed=a.seed + 1, threads=a.threads, config=cfg)
    for s in range(0, n, B):
        idx = np.arange(s, min(n, s + B))
        sl = np.concatenate([idx, np.repeat(idx[:1], B - len(idx))])
        ro.set_states(np.arange(B * K), np.repeat(ST[sl], K, 0), rng.integers(1, 2**63, B * K, dtype=np.uint64))
        res, fin = np.zeros(B * K, np.float32), np.zeros(B * K, bool)
        o, m = ro.obs, ro.mask
        for _ in range(a.max_steps):
            o, m, _, done, info = ro.step(H.act(net, o, m, greedy=False)[0])
            new = (done > 0) & ~fin
            if new.any():
                w, me = info[new, 0], np.repeat(P[sl], K)[new]
                res[new] = np.where(w < 0, 0.0, np.where(w == me, 1.0, -1.0))
                fin |= new
            if fin.mean() >= a.finish:
                break
        res, fin = res.reshape(B, K), fin.reshape(B, K)
        Z[idx] = ((res * fin).sum(1) / np.maximum(fin.sum(1), 1))[: len(idx)]
        if (s // B) % 10 == 0:
            print(f"{s + len(idx)}/{n} labelled {time.time() - t0:.0f}s", flush=True)
    keep = ~np.isnan(ZG)
    np.savez(a.out, obs=np.array(OBS)[keep], mask=np.array(M)[keep], z=Z[keep], zg=ZG[keep],
             game=(np.array(G) + a.seed * 10_000_000)[keep], tgt=np.full(keep.sum(), np.nan, np.float32),
             kind=np.zeros(keep.sum(), np.int8), nxt=-np.ones(keep.sum(), int))  # fmt: skip
    ok = keep & (ZG != 0)
    print("saved", keep.sum(), "positions; rollout mean vs game result: MSE", f"{((Z[ok] - ZG[ok]) ** 2).mean():.4f}",
          "corr", f"{np.corrcoef(Z[ok], ZG[ok])[0, 1]:.4f}", flush=True)  # fmt: skip


def _load(files):
    parts, off = {}, 0
    for f in files:
        x = dict(np.load(f))
        x["is_roll"] = np.full(len(x["z"]), "zg" in x)
        x.setdefault("zg", x["z"])
        x["nxt"] = np.where(x["nxt"] >= 0, x["nxt"] + off, -1)
        off += len(x["z"])
        for k, v in x.items():
            parts.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in parts.items()}


def report(net, d, idx, tag) -> None:
    v = np.full(len(d["z"]), np.nan, np.float32)
    v[idx] = _values(net, d["obs"][idx], d["mask"][idx])
    z, k, tg = d["zg"][idx], d["kind"][idx], d["tgt"][idx]
    ok = z != 0
    e = idx[(k == 2) & (d["nxt"][idx] >= 0)]
    g = v[e] + v[d["nxt"][e]]
    g = g[~np.isnan(g)]
    pr = (k == 1) & ~np.isnan(tg)
    out = f"{tag}: result MSE {((v[idx][ok] - z[ok]) ** 2).mean():.4f} corr {np.corrcoef(v[idx][ok], z[ok])[0, 1]:.4f}"
    if len(g):
        out += f" | turn-end jump n={len(g)} mean {g.mean():+.4f} std {g.std():.4f} |mean| {np.abs(g).mean():.4f}"
    if pr.any():
        out += f" | pre-roll vs dice avg {np.abs(v[idx][pr] - tg[pr]).mean():.4f}"
    print(out, flush=True)


def train(a) -> None:
    d = _load(a.data)
    rng = np.random.default_rng(0)
    games = np.unique(d["game"])
    val = np.isin(d["game"], rng.choice(games, max(1, len(games) // 10), replace=False))
    tr, va = np.flatnonzero(~val), np.flatnonzero(val)
    old = H.load(a.model).to(H.DEV).eval()
    net = H.load(a.model).to(H.DEV).train()
    report(old, d, va, "start")
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    scaler = torch.amp.GradScaler(enabled=H.DEV.type == "cuda")
    frac = (~np.isnan(d["tgt"][tr])).mean()
    for ep in range(a.epochs):
        rng.shuffle(tr)
        for s in range(0, len(tr) - a.bs + 1, a.bs):
            b = np.sort(tr[s : s + a.bs])
            o = torch.from_numpy(d["obs"][b].astype(np.float32)).to(H.DEV)
            m = torch.from_numpy(d["mask"][b]).to(H.DEV)
            z, tg = torch.from_numpy(d["z"][b]).to(H.DEV), torch.from_numpy(d["tgt"][b]).to(H.DEV)
            roll_t = torch.from_numpy(d["is_roll"][b]).to(H.DEV)
            with torch.no_grad():
                lo = H.forward(old, o, m)[0]
            with torch.autocast(H.DEV.type, dtype=torch.float16, enabled=H.DEV.type == "cuda"):
                lg, v = net(o)[:2]
            lg, v = lg.float().masked_fill(~m, -1e9), v.float()
            zm, cm = (z != 0) | roll_t, ~torch.isnan(tg)
            loss = ((v - z)[zm] ** 2).mean()
            if a.wc and cm.any():
                loss = loss + a.wc * ((v - torch.nan_to_num(tg))[cm] ** 2).mean() * cm.float().mean() / frac
            kl = (F.softmax(lo, -1) * (F.log_softmax(lo, -1) - F.log_softmax(lg, -1))).sum(-1).mean()
            loss = loss + a.wkl * kl
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        net.eval()
        report(net, d, va, f"epoch {ep + 1} (policy KL {kl.item():.4f})")
        H.save(net, a.out)
        net.train()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--model", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--envs", type=int, default=256)
    g.add_argument("--steps", type=int, default=4000)
    g.add_argument("--rolls", type=int, default=16)
    g.add_argument("--keep", type=float, default=0.3, help="fraction of other positions kept for the result loss")
    g.add_argument("--threads", type=int, default=8)
    g.add_argument("--seed", type=int, default=1)
    r = sub.add_parser("rollout")
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--envs", type=int, default=256)
    r.add_argument("--steps", type=int, default=4000)
    r.add_argument("--sample", type=float, default=0.02, help="chance a position is labelled, per env step")
    r.add_argument("--rolls", type=int, default=16)
    r.add_argument("--batch", type=int, default=4096, help="playouts stepped together")
    r.add_argument("--max-steps", type=int, default=1500)
    r.add_argument("--finish", type=float, default=0.97, help="stop a batch once this fraction of playouts ended")
    r.add_argument("--threads", type=int, default=8)
    r.add_argument("--seed", type=int, default=1)
    t = sub.add_parser("train")
    t.add_argument("--model", required=True)
    t.add_argument("--data", nargs="+", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--wc", type=float, default=1.0)
    t.add_argument("--wkl", type=float, default=1.0)
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--lr", type=float, default=3e-5)
    t.add_argument("--bs", type=int, default=512)
    a = ap.parse_args(argv)
    {"gen": gen, "rollout": rollout, "train": train}[a.cmd](a)


if __name__ == "__main__":
    main()
