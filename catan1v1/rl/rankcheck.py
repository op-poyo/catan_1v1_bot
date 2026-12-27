"""Does the net (and search) rank sibling moves right?

Positions come from net self-play. At each, the candidates are the net's top ``--cands`` moves plus each search
pick. Every candidate is played out ``--rolls`` times by the net with common random numbers: playout r of every
candidate shares its engine seed (dice, steals, dev cards) and the Gumbel noise used to sample the net's moves, so
the luck mostly cancels in the difference between two candidates.

Reported, in win-percentage points relative to the net's top move (plus 95% ranges):
gain of each picker (net value of the child, each search setting) and of the playout oracle (best by half the
playouts, scored on the other half); how well the net's and search's Q differences track the playout differences;
and how much the shared luck cut the noise of a difference.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from ..core import engine as E
from . import hexzero as H
from .jvsearch import search_player


def positions(net, n, envs, sample, threads, seed, warmup):
    rng = np.random.default_rng(seed)
    env = E.VecEnv(envs, seed=seed, threads=threads, config=E.Config(auto_forced=0))
    obs, mask, _ = env.reset()
    ST, t = [], 0
    while len(ST) < n:
        t += 1
        act = H.act(net, obs, mask, greedy=False)[0]
        pick = np.flatnonzero((rng.random(envs) < sample) & (mask.sum(1) > 1))
        if len(pick) and t > warmup:
            ST += list(env.get_flat_states(pick))
        obs, mask, *_ = env.step(act)
    return np.array(ST[:n])


def child_values(net, env, B, C, K, root_player):
    v = H.forward(net, torch.from_numpy(env.obs).to(H.DEV), torch.from_numpy(env.mask).to(H.DEV).bool())[1]
    v = v.cpu().numpy().reshape(B, C, K)
    same = env.player.reshape(B, C, K) == root_player[:, None, None]
    return np.where(same, v, -v).mean(2)


def playouts(net, env, B, C, K, root_player, max_steps, gen):
    res = np.zeros(B * C * K, np.float32)
    fin = np.zeros(B * C * K, bool)
    me = np.repeat(root_player, C * K)
    o, m = env.obs, env.mask
    for _ in range(max_steps):
        g = -torch.log(-torch.log(torch.rand((B, 1, K, E.NUM_ACTIONS), generator=gen, device=H.DEV) + 1e-20) + 1e-20)
        lg = H.forward(net, torch.from_numpy(o).to(H.DEV), torch.from_numpy(m).to(H.DEV).bool())[0]
        a = (lg.view(B, C, K, -1) + g).argmax(-1).view(-1).int().cpu().numpy()
        o, m, _, done, info = env.step(a)
        new = (done > 0) & ~fin
        if new.any():
            w = info[new, 0]
            res[new] = np.where(w < 0, 0.0, np.where(w == me[new], 1.0, -1.0))
            fin |= new
        if fin.all():
            break
    return res.reshape(B, C, K), fin.reshape(B, C, K)


def ci(x):
    x = np.asarray(x, np.float64)
    se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    return f"{50 * x.mean():+.2f} ({50 * (x.mean() - 1.96 * se):+.2f} to {50 * (x.mean() + 1.96 * se):+.2f})"


@torch.no_grad()
def run(a) -> None:
    net = H.load(a.model).to(H.DEV).eval()
    sims = [int(s) for s in a.sims.split(",") if s]
    t0 = time.time()
    ST = positions(net, a.positions, a.envs, a.sample, a.threads, a.seed, a.warmup)
    print(len(ST), "positions", f"{time.time() - t0:.0f}s", flush=True)
    rng = np.random.default_rng(a.seed + 1)
    gen = torch.Generator(device=H.DEV)
    gen.manual_seed(a.seed + 2)
    k, C, K, B = a.cands, a.cands + len(sims), a.rolls, a.batch
    root = E.VecEnv(B, seed=a.seed, threads=a.threads, config=E.Config(auto_forced=0))
    po = E.VecEnv(B * C * K, seed=a.seed, threads=a.threads, config=E.Config(auto_forced=0))
    players = {n: search_player(net, B, f"sims={n}", a.threads).sp for n in sims}
    rows = {key: [] for key in ("Q", "V", "ok", "main", "nc", *[f"s{n}" for n in sims], *[f"q{n}" for n in sims])}
    for s in range(0, len(ST), B):
        st = ST[s : s + B]
        st = np.concatenate([st, np.repeat(st[:1], B - len(st), 0)])
        root.set_states(np.arange(B), st, rng.integers(1, 2**63, B, dtype=np.uint64))
        obs, mask, rp = root.obs.copy(), root.mask.copy(), root.player.copy()
        lg = H.forward(net, torch.from_numpy(obs).to(H.DEV), torch.from_numpy(mask).to(H.DEV).bool())[0]
        cand = lg.topk(k, -1).indices.cpu().numpy().astype(np.int32)
        cand[mask[np.arange(B)[:, None], cand] == 0] = cand[:, :1].repeat(k, 1)[mask[np.arange(B)[:, None], cand] == 0]
        picks, sq = {}, {}
        for n, sp in players.items():
            picks[n] = sp(root, obs, mask, np.arange(B))
            r = [sp.pool.result(j) for j in range(B)]
            sq[n] = np.where(np.array([x["visits"] for x in r]) > 0, np.array([x["q"] for x in r]), np.nan)
        cand = np.concatenate([cand, np.stack([picks[n] for n in sims], 1)], 1)
        dup = np.zeros((B, C), bool)
        for c in range(1, C):
            dup[:, c] = (cand[:, :c] == cand[:, c : c + 1]).any(1)
        seeds = rng.integers(1, 2**63, (B, 1, K), dtype=np.uint64).repeat(C, 1).reshape(-1)
        po.set_states(np.arange(B * C * K), np.repeat(st, C * K, 0), seeds)
        po.step(np.repeat(cand.reshape(-1), K).astype(np.int32))
        V = child_values(net, po, B, C, K, rp)
        res, fin = playouts(net, po, B, C, K, rp, a.max_steps, gen)
        nb = min(B, len(ST) - s)
        rows["Q"].append(res[:nb]), rows["ok"].append(fin[:nb].all((1, 2)) & ~np.isnan(res[:nb]).any((1, 2)))
        rows["V"].append(V[:nb]), rows["main"].append(mask[:nb, E.A_END] > 0)
        rows["nc"].append(np.where(dup[:nb], -1, cand[:nb]))
        for i, n in enumerate(sims):
            rows[f"s{n}"].append(np.full(nb, k + i))
            rows[f"q{n}"].append(np.take_along_axis(sq[n][:nb], cand[:nb], 1))
        print(f"{s + nb}/{len(ST)} {time.time() - t0:.0f}s", flush=True)
    d = {key: np.concatenate(v) for key, v in rows.items()}
    if a.out:
        np.savez(a.out, **d)
    report(d, k, sims)


def report(d, k, sims):
    ok = d["ok"]
    Q, V, cand, main = d["Q"][ok], d["V"][ok], d["nc"][ok], d["main"][ok]
    n, C, K = Q.shape
    print(f"{n} positions with every playout finished ({main.sum()} with end-turn legal), {C} candidates, {K} playouts")
    real = cand >= 0
    m = Q.mean(2)
    gain = lambda j: m[np.arange(n), j] - m[:, 0]  # noqa: E731
    pv = np.where(real, V, -9).argmax(1)
    print("  gain over net's top move, win-% points, mean (95% range):")
    print("    net value of child:", ci(gain(pv)))
    for i, s in enumerate(sims):
        print(f"    search {s} sims:", ci(gain(np.full(n, k + i))))
    h1, h2 = Q[:, :, ::2].mean(2), Q[:, :, 1::2].mean(2)
    best = np.where(real, h1, -9).argmax(1)
    oracle = h2[np.arange(n), best] - h2[:, 0]
    print("    playout oracle (best by half, scored on the other half):", ci(oracle))
    for name, sel in (("all", np.ones(n, bool)), ("end-turn legal", main), ("other", ~main)):
        if sel.sum() > 1:
            print(f"    oracle, {name} ({sel.sum()}):", ci(oracle[sel]))
    pair = real.copy()
    pair[:, 0] = False
    dq, dv = (m - m[:, :1])[pair], (V - V[:, :1])[pair]
    paired = (Q - Q[:, :1]).std(2)[pair] / np.sqrt(K)
    indep = np.sqrt(Q.var(2) + Q[:, :1].var(2))[pair] / np.sqrt(K)
    noise = np.sqrt((paired**2).mean())
    print(f"  {pair.sum()} sibling pairs vs the top move: playout diff spread {dq.std():.3f}, its noise {noise:.3f}"
          f" (without shared luck {np.sqrt((indep**2).mean()):.3f})")  # fmt: skip
    sig = np.sqrt(max(dq.var() - (paired**2).mean(), 1e-9))
    print(f"    true diff spread (noise removed) {sig:.3f}; corr with net value diff {np.corrcoef(dq, dv)[0, 1]:.3f}"
          f", net diff error {np.sqrt(max(((dv - dq) ** 2).mean() - (paired**2).mean(), 0)):.3f}")  # fmt: skip
    for s in sims:
        q = d[f"q{s}"][ok]
        dsq = (q - q[:, :1])[pair]
        good = np.isfinite(dsq)
        if good.sum() > 2:
            print(f"    search {s} Q diff: corr {np.corrcoef(dq[good], dsq[good])[0, 1]:.3f} on {good.sum()} pairs")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--positions", type=int, default=1000)
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--sample", type=float, default=0.02)
    ap.add_argument("--warmup", type=int, default=1000, help="self-play steps before sampling (spreads game stages)")
    ap.add_argument("--cands", type=int, default=4)
    ap.add_argument("--sims", default="256,1024")
    ap.add_argument("--rolls", type=int, default=64)
    ap.add_argument("--batch", type=int, default=32, help="positions per batch")
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
