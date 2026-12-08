"""GPU self-play training over the batched C engine (``catan1v1.fast.vec``).

Stage 1 copies the champion heuristic (behaviour cloning, value head fitted to game results).
Stage 2 is PPO: the net plays itself, older copies of itself and heuristics, under jvstokes's rules
with no player trades so training matches the head-to-head benchmark.

  python -m catan1v1.rl.gpu bc --out models/ppo_bc.pt
  python -m catan1v1.rl.gpu ppo --init models/ppo_bc.pt --out models/ppo.pt --hours 8
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import os
import time

import numpy as np
import torch
from torch import nn

from .. import strategies
from ..fast import vec
from ..rules import COLONIST_1V1

RULES = dataclasses.replace(COLONIST_1V1, player_trades=False)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRAIN_BASE, EVAL_BASE = 0, 1 << 16


def champion_params() -> np.ndarray:
    return np.asarray(strategies.to_params({**strategies.champion(), "allow_trades": 0.0}), np.float64)


def baseline_params() -> np.ndarray:
    return np.asarray(strategies.to_params({**strategies.baseline(), "allow_trades": 0.0}), np.float64)


# ------------------------------------------------------------------ network
class PVNet(nn.Module):
    def __init__(self, hidden: int = 512, blocks: int = 3) -> None:
        super().__init__()
        self.hidden, self.blocks = hidden, blocks
        self.register_buffer("mean", torch.zeros(vec.OBS_SIZE))
        self.register_buffer("std", torch.ones(vec.OBS_SIZE))
        self.inp = nn.Linear(vec.OBS_SIZE, hidden)
        self.res = nn.ModuleList(
            nn.ModuleList([nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)]) for _ in range(blocks)
        )
        self.pi = nn.Linear(hidden, vec.NUM_ACTIONS)
        self.v = nn.Linear(hidden, 1)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor):
        h = torch.relu(self.inp((obs.float() - self.mean) / self.std))
        for a, b in self.res:
            h = torch.relu(h + b(torch.relu(a(h))))
        logits = self.pi(h).float().masked_fill(~mask, -1e9)
        return logits, torch.tanh(self.v(h).float()).squeeze(-1)


def save(net: PVNet, path: str, extra: dict | None = None) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"hidden": net.hidden, "blocks": net.blocks, "state_dict": net.state_dict(), **(extra or {})}, path)
    export_npz(net, os.path.splitext(path)[0] + ".npz")


def load(path: str) -> PVNet:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = PVNet(ck["hidden"], ck["blocks"])
    net.load_state_dict(ck["state_dict"])
    return net.to(DEV)


def export_npz(net: PVNet, path: str) -> None:
    def t(x):
        return x.detach().float().cpu().numpy()

    d = {"blocks": np.int64(net.blocks), "mean": t(net.mean), "std": t(net.std)}
    d["inp.w"], d["inp.b"] = t(net.inp.weight).T, t(net.inp.bias)
    for i, (a, b) in enumerate(net.res):
        d[f"b{i}.0.w"], d[f"b{i}.0.b"] = t(a.weight).T, t(a.bias)
        d[f"b{i}.1.w"], d[f"b{i}.1.b"] = t(b.weight).T, t(b.bias)
    d["pi.w"], d["pi.b"] = t(net.pi.weight).T, t(net.pi.bias)
    d["v.w"], d["v.b"] = t(net.v.weight).T, t(net.v.bias)
    np.savez(path, **d)


@torch.no_grad()
def act(net: PVNet, obs: np.ndarray, mask: np.ndarray, greedy: bool = False):
    o = torch.from_numpy(obs).to(DEV, non_blocking=True)
    m = torch.from_numpy(mask).to(DEV, non_blocking=True)
    with torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
        logits, v = net(o, m)
    if greedy:
        a = logits.argmax(-1)
    else:
        a = torch.distributions.Categorical(logits=logits).sample()
    logp = torch.log_softmax(logits, -1).gather(1, a[:, None])[:, 0]
    return a.int().cpu().numpy(), logp, v, o, m, a


# ---------------------------------------------------------------- matches
def _decide(controller, ids, obs, mask, env):
    """controller: ('net', PVNet, greedy) or ('heur', params)."""
    if controller[0] == "heur":
        return env.heuristic(ids, controller[1])
    return act(controller[1], obs, mask, greedy=controller[2])[0]


def match(ctrl_a, ctrl_b, games: int, seed: int = 0, n_env: int = 2048) -> dict:
    """Seat-alternating games between two controllers in the eval env pool."""
    n_env = min(n_env, games)
    env = vec.VecEnv(n_env, rules=RULES, jv=True, seed=seed, base=EVAL_BASE)
    env.reset()
    a_seat = np.arange(n_env) % 2
    started, wins, draws, done_games = n_env, 0, 0, 0
    active = np.ones(n_env, bool)
    while active.any():
        ids = env.all[active]
        obs, mask, dec = env.observe(ids)
        use_a = dec == a_seat[active]
        acts = np.empty(len(ids), np.int32)
        for sel, ctrl in ((use_a, ctrl_a), (~use_a, ctrl_b)):
            if sel.any():
                acts[sel] = _decide(ctrl, ids[sel], obs[sel], mask[sel], env)
        out = env.step(ids, acts)
        assert (out != -2).all(), "illegal action"
        for j in np.flatnonzero(out >= 0):
            k = ids[j] - EVAL_BASE
            done_games += 1
            if out[j] == 2:
                draws += 1
            elif out[j] == a_seat[k]:
                wins += 1
            if started < games:
                started += 1
                a_seat[k] ^= 1
                env.reset(np.array([ids[j]], np.int32))
            else:
                active[k] = False
    lo, hi = wilson(wins, done_games)
    return {"games": done_games, "wins": wins, "draws": draws, "rate": wins / done_games, "ci": (lo, hi)}


def wilson(k: int, n: int, z: float = 1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def fmt(r: dict) -> str:
    return f"{100 * r['rate']:.1f}% ({100 * r['ci'][0]:.1f}-{100 * r['ci'][1]:.1f}, n={r['games']})"


# ---------------------------------------------------------- behaviour cloning
def collect_bc(samples: int, n_env: int = 4096, eps: float = 0.05, seed: int = 0):
    """Champion-vs-champion positions labelled with the champion's move and the eventual result."""
    env = vec.VecEnv(n_env, rules=RULES, jv=True, seed=seed, base=TRAIN_BASE)
    env.reset()
    rng = np.random.default_rng(seed)
    champ = champion_params()
    obs_l, mask_l, act_l, key_l, dec_l = [], [], [], [], []
    episode = np.zeros(n_env, np.int64)
    result = {}
    total = 0
    while total < samples:
        obs, mask, dec = env.observe()
        label = env.heuristic(env.all, champ)
        acts = label.copy()
        explore = rng.random(n_env) < eps
        for j in np.flatnonzero(explore):
            acts[j] = rng.choice(np.flatnonzero(mask[j]))
        obs_l.append(obs.astype(np.float16))
        mask_l.append(mask)
        act_l.append(label)
        key_l.append(env.all.astype(np.int64) * 1_000_000 + episode)
        dec_l.append(dec)
        total += n_env
        out = env.step(env.all, acts)
        for j in np.flatnonzero(out >= 0):
            result[int(env.all[j]) * 1_000_000 + int(episode[j])] = int(out[j])
            episode[j] += 1
        fin = env.all[out >= 0]
        if len(fin):
            env.reset(fin)
    keys, dec = np.concatenate(key_l), np.concatenate(dec_l)
    win = np.array([result.get(int(k), -1) for k in keys])
    z = np.where(win < 0, np.nan, np.where(win == 2, 0.0, np.where(win == dec, 1.0, -1.0))).astype(np.float32)
    return np.concatenate(obs_l), np.concatenate(mask_l), np.concatenate(act_l), z


def train_bc(args) -> None:
    t0 = time.time()
    obs, mask, acts, z = collect_bc(args.samples, seed=args.seed)
    print(f"collected {len(obs)} positions in {time.time() - t0:.0f}s, finished-game share {np.mean(~np.isnan(z)):.2f}")
    net = PVNet(args.hidden, args.blocks).to(DEV)
    sub = obs[:: max(1, len(obs) // 200000)].astype(np.float32)
    net.mean.copy_(torch.from_numpy(sub.mean(0)))
    net.std.copy_(torch.from_numpy(sub.std(0) + 0.05))
    n = len(obs)
    perm = np.random.default_rng(1).permutation(n)
    val_idx, tr_idx = perm[:50000], perm[50000:]
    OB = torch.from_numpy(obs).to(DEV)
    M = torch.from_numpy(mask).to(DEV)
    A = torch.from_numpy(acts.astype(np.int64)).to(DEV)
    Z = torch.from_numpy(np.nan_to_num(z, nan=0.0)).to(DEV)
    W = torch.from_numpy((~np.isnan(z)).astype(np.float32)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * len(tr_idx) // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps)
    tr = torch.from_numpy(tr_idx).to(DEV)
    va = torch.from_numpy(val_idx).to(DEV)
    step = 0
    for ep in range(args.epochs):
        net.train()
        order = tr[torch.randperm(len(tr), device=DEV)]
        for i in range(0, len(order) - args.batch + 1, args.batch):
            b = order[i : i + args.batch]
            with torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
                logits, v = net(OB[b], M[b])
            lp = nn.functional.cross_entropy(logits, A[b])
            lv = (W[b] * (v - Z[b]) ** 2).sum() / W[b].sum().clamp(min=1)
            loss = lp + args.value_coef * lv
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
        net.eval()
        with torch.no_grad():
            logits, v = net(OB[va], M[va])
            accu = (logits.argmax(-1) == A[va]).float().mean().item()
            mse = ((W[va] * (v - Z[va]) ** 2).sum() / W[va].sum()).item()
        el = time.time() - t0
        print(f"epoch {ep + 1}/{args.epochs}: held-out agreement {accu:.3f}, value mse {mse:.3f} ({el:.0f}s)")
    save(net, args.out)
    r = match(("net", net, True), ("heur", champion_params()), args.eval_games, seed=99)
    print(f"bc net vs champion: {fmt(r)}, draws {r['draws']}")


# --------------------------------------------------------------------- PPO
OPP_SELF, OPP_POOL, OPP_CHAMP, OPP_BASE = 0, 1, 2, 3


def ppo(args) -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    net = load(args.init) if args.init else PVNet(args.hidden, args.blocks).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    rng = np.random.default_rng(args.seed)
    N, T = args.envs, args.steps
    env = vec.VecEnv(N, rules=RULES, jv=True, seed=args.seed, base=TRAIN_BASE)
    env.reset()
    champ, base = champion_params(), baseline_params()
    probs = np.array([args.p_self, args.p_pool, args.p_champ, args.p_base])
    probs /= probs.sum()
    pool = [copy.deepcopy(net).eval()]
    opp = rng.choice(4, size=N, p=probs)
    seat = rng.integers(0, 2, size=N)

    OB = torch.zeros((T, N, vec.OBS_SIZE), dtype=torch.float16, device=DEV)
    M = torch.zeros((T, N, vec.NUM_ACTIONS), dtype=torch.bool, device=DEV)
    Aa = torch.zeros((T, N), dtype=torch.long, device=DEV)
    LP = torch.zeros((T, N), device=DEV)
    V = np.zeros((T, N), np.float32)
    L = np.zeros((T, N), bool)
    D = np.zeros((T, N), np.int8)
    DONE = np.full((T, N), -1, np.int8)
    obs_buf = np.empty((N, vec.OBS_SIZE), np.float32)
    mask_buf = np.empty((N, vec.NUM_ACTIONS), np.bool_)
    if DEV.type == "cuda":
        obs_buf = torch.from_numpy(obs_buf).pin_memory().numpy()
        mask_buf = torch.from_numpy(mask_buf).pin_memory().numpy()
    log = open(args.log, "a") if args.log else None
    t_start, decisions, games = time.time(), 0, 0
    recent = {k: [] for k in range(4)}
    update = 0
    best = -1.0
    while time.time() - t_start < args.hours * 3600:
        update += 1
        pool_net = pool[rng.integers(len(pool))]
        net.eval()
        for t in range(T):
            obs, mask, dec = env.observe(obs=obs_buf, mask=mask_buf)
            learner = (opp == OPP_SELF) | (dec == seat)
            acts = np.empty(N, np.int32)
            li = np.flatnonzero(learner)
            a, lp, v, o, m, at = act(net, obs[li], mask[li])
            acts[li] = a
            idx = torch.from_numpy(li).to(DEV)
            OB[t].zero_()
            OB[t, idx] = o.half()
            M[t, idx] = m
            Aa[t, idx] = at
            LP[t, idx] = lp
            V[t, li] = v.float().cpu().numpy()
            L[t] = learner
            D[t] = dec
            for kind in (OPP_POOL, OPP_CHAMP, OPP_BASE):
                sel = np.flatnonzero(~learner & (opp == kind))
                if not len(sel):
                    continue
                if kind == OPP_POOL:
                    acts[sel] = act(pool_net, obs[sel], mask[sel])[0]
                else:
                    acts[sel] = env.heuristic(env.all[sel], champ if kind == OPP_CHAMP else base)
            out = env.step(env.all, acts)
            assert (out != -2).all(), "illegal action"
            DONE[t] = np.where(out >= 0, out, -1)
            decisions += N
            fin = np.flatnonzero(out >= 0)
            if len(fin):
                games += len(fin)
                for j in fin:
                    if opp[j] != OPP_SELF:
                        recent[opp[j]].append(1.0 if out[j] == seat[j] else (0.5 if out[j] == 2 else 0.0))
                env.reset(env.all[fin])
                opp[fin] = rng.choice(4, size=len(fin), p=probs)
                seat[fin] = rng.integers(0, 2, size=len(fin))
        # bootstrap values for both seats of the final positions
        with torch.no_grad():
            boot = np.zeros((N, 2), np.float32)
            ones = torch.ones((N, vec.NUM_ACTIONS), dtype=torch.bool, device=DEV)
            for p in (0, 1):
                ob = env.observe_as(env.all, np.full(N, p, np.int32))
                with torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
                    _, vb = net(torch.from_numpy(ob).to(DEV), ones)
                boot[:, p] = vb.float().cpu().numpy()
        adv = np.zeros((T, N), np.float32)
        nv, ng = boot.copy(), np.zeros((N, 2), np.float32)
        ar = np.arange(N)
        g, lam = args.gamma, args.lam
        for t in range(T - 1, -1, -1):
            dn = DONE[t] >= 0
            if dn.any():
                w = DONE[t][dn]
                r0 = np.where(w == 0, 1.0, np.where(w == 1, -1.0, 0.0))
                nv[dn, 0], nv[dn, 1] = r0, -r0
                ng[dn] = 0.0
                term = dn
            else:
                term = np.zeros(N, bool)
            d = D[t].astype(np.int64)
            gam = np.where(term, 1.0, g)
            delta = gam * nv[ar, d] - V[t]
            a_t = delta + gam * lam * ng[ar, d]
            lm = L[t]
            adv[t, lm] = a_t[lm]
            nv[ar[lm], d[lm]] = V[t, lm]
            ng[ar[lm], d[lm]] = a_t[lm]
        ret = adv + V
        flat = torch.from_numpy(np.flatnonzero(L.reshape(-1))).to(DEV)
        ADV = torch.from_numpy(adv.reshape(-1)).to(DEV)[flat]
        RET = torch.from_numpy(ret.reshape(-1)).to(DEV)[flat]
        Of, Mf = OB.view(T * N, -1)[flat], M.view(T * N, -1)[flat]
        Af, LPf = Aa.view(-1)[flat], LP.view(-1)[flat]
        nonforced = Mf.sum(-1) > 1
        net.train()
        stats = []
        for _ in range(args.epochs):
            order = torch.randperm(len(flat), device=DEV)
            for i in range(0, len(order), args.batch):
                b = order[i : i + args.batch]
                with torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
                    logits, v = net(Of[b], Mf[b])
                logp_all = torch.log_softmax(logits, -1)
                lp = logp_all.gather(1, Af[b][:, None])[:, 0]
                ratio = torch.exp(lp - LPf[b])
                ad = ADV[b]
                ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                pl = -torch.min(ratio * ad, ratio.clamp(1 - args.clip, 1 + args.clip) * ad).mean()
                vl = ((v - RET[b]) ** 2).mean()
                p = logp_all.exp()
                ent = -(p * logp_all.clamp(min=-30)).sum(-1)
                ent = (ent * nonforced[b]).sum() / nonforced[b].sum().clamp(min=1)
                warm = update <= args.value_warmup
                loss = (0.0 if warm else 1.0) * (pl - args.ent * ent) + args.vf * vl
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    kl = (LPf[b] - lp).mean().item()
                stats.append((pl.item(), vl.item(), ent.item(), kl))
            if np.mean([s[3] for s in stats[-8:]]) > args.target_kl:
                break
        s = np.mean(stats, 0)
        el = time.time() - t_start
        rates = {k: (np.mean(v[-2000:]) if v else float("nan")) for k, v in recent.items()}
        line = (
            f"upd {update} {el / 60:.0f}m dec {decisions / 1e6:.1f}M ({decisions / el:.0f}/s) games {games} "
            f"pl {s[0]:.3f} vl {s[1]:.3f} ent {s[2]:.2f} kl {s[3]:.4f} | train win vs pool {rates[1]:.3f} "
            f"champ {rates[2]:.3f} base {rates[3]:.3f}"
        )
        print(line, flush=True)
        if log:
            log.write(line + "\n")
            log.flush()
        if update % args.snapshot_every == 0:
            pool.append(copy.deepcopy(net).eval())
            pool = pool[-args.pool_size :]
        if update % args.eval_every == 0:
            net.eval()
            r = match(("net", net, True), ("heur", champ), args.eval_games, seed=1000 + update)
            msg = f"eval upd {update}: greedy net vs champion {fmt(r)}"
            print(msg, flush=True)
            if log:
                log.write(msg + "\n")
                log.flush()
            save(net, args.out, {"update": update, "vs_champion": r["rate"]})
            ck = os.path.splitext(args.out)[0] + f"_u{update}.pt"
            save(net, ck, {"update": update, "vs_champion": r["rate"]})
            if r["rate"] > best:
                best = r["rate"]
                save(net, os.path.splitext(args.out)[0] + "_best.pt", {"update": update, "vs_champion": r["rate"]})
    save(net, args.out, {"update": update})


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m catan1v1.rl.gpu")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bc")
    b.add_argument("--out", default="models/ppo_bc.pt")
    b.add_argument("--samples", type=int, default=3_000_000)
    b.add_argument("--hidden", type=int, default=512)
    b.add_argument("--blocks", type=int, default=3)
    b.add_argument("--epochs", type=int, default=6)
    b.add_argument("--batch", type=int, default=4096)
    b.add_argument("--lr", type=float, default=2e-3)
    b.add_argument("--value-coef", type=float, default=0.5)
    b.add_argument("--eval-games", type=int, default=2000)
    b.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("ppo")
    p.add_argument("--init", default=None)
    p.add_argument("--out", default="models/ppo.pt")
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--hours", type=float, default=8.0)
    p.add_argument("--envs", type=int, default=2048)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=8192)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--vf", type=float, default=0.5)
    p.add_argument("--ent", type=float, default=0.003)
    p.add_argument("--gamma", type=float, default=0.999)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--value-warmup", type=int, default=5, help="updates that train only the value head")
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--p-self", type=float, default=0.5)
    p.add_argument("--p-pool", type=float, default=0.3)
    p.add_argument("--p-champ", type=float, default=0.15)
    p.add_argument("--p-base", type=float, default=0.05)
    p.add_argument("--snapshot-every", type=int, default=10)
    p.add_argument("--pool-size", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--eval-games", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log", default=None)
    a = ap.parse_args(argv)
    print(json.dumps(vars(a)), flush=True)
    (train_bc if a.cmd == "bc" else ppo)(a)


if __name__ == "__main__":
    main()
