"""Our own board-graph network, trained in jvstokes's engine (fresh weights).

The net has the same graph design as jvstokes's released model (nodes, edges and tiles with message passing)
but starts from scratch: it first copies our champion heuristic, then trains by PPO against itself, older
copies, the champion and (for a share of games) jvstokes's released net.

  python -m catan1v1.rl.hexzero bc --out models/hex_bc.pt --minutes 60
  python -m catan1v1.rl.hexzero ppo --init models/hex_bc.pt --out models/hex.pt --hours 20
  python -m catan1v1.rl.hexzero eval --model models/hex.pt --games 1000
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time

import numpy as np
import torch
from torch import nn

from ..external import jv_arena, jv_torch
from ..external.jv_torch import HexNet
from .gpu import DEV, _gae, champion_params, wilson

E = jv_torch.E
OBS = jv_torch.D.glob_offset + jv_torch.D.f_glob
NA = E.NUM_ACTIONS
SELF, POOL, CHAMP, JV = range(4)
NAMES = ("self", "pool", "champ", "jv")
EVAL_ARENA_BASE = jv_arena.ARENA_BASE + 8192


def make(**cfg) -> HexNet:
    net = HexNet(**cfg)
    for m in (net.o_node, net.o_edge, net.o_tile, net.heads["o_glob"], net.heads["o_value"]):
        nn.init.zeros_(m.weight)
        nn.init.zeros_(m.bias)
    for b in net.blocks:
        for m in (b.out_n, b.out_t) + ((b.up_g,) if b.update_global else ()):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
    net.cfg = cfg
    return net.to(DEV)


def save(net, path: str, extra: dict | None = None) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"cfg": net.cfg, "state_dict": net.state_dict(), **(extra or {})}, path)


def load(path: str) -> HexNet:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = make(**ck["cfg"])
    net.load_state_dict(ck["state_dict"])
    return net.to(DEV)


def forward(net, o, m):
    with torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
        logits, v = net(o)
    return logits.float().masked_fill(~m, -1e9), v.float()


@torch.no_grad()
def act(net, obs: np.ndarray, mask: np.ndarray, greedy: bool = False):
    o = torch.from_numpy(obs).to(DEV, non_blocking=True)
    m = torch.from_numpy(mask).to(DEV, non_blocking=True).bool()
    logits, v = forward(net, o, m)
    a = logits.argmax(-1) if greedy else torch.distributions.Categorical(logits=logits).sample()
    lp = torch.log_softmax(logits, -1).gather(1, a[:, None])[:, 0]
    return a.int().cpu().numpy(), lp, v, o, m, a


def evaluate(net, opp: str, games: int, seed: int = 0, jv_net=None) -> dict:
    """Greedy ``net`` vs ``opp`` ('champ' or 'jv'); one game per env, seats alternate by env."""
    ar = jv_arena.Arena(games, seed=10_000 + seed, threads=8, base=EVAL_ARENA_BASE)
    seat = np.arange(games) % 2
    res = np.full(games, -1)
    champ = champion_params()
    net.eval()
    while (res < 0).any():
        dec = ar.player.astype(np.int64)
        mine = dec == seat
        acts = np.zeros(games, np.int32)
        i = np.flatnonzero(mine)
        if len(i):
            acts[i] = act(net, ar.jv_obs[i], ar.jv_mask[i], greedy=True)[0]
        o = np.flatnonzero(~mine)
        if len(o):
            if opp == "champ":
                acts[o] = ar.heuristic(o, champ)
            else:
                acts[o] = act(jv_net, ar.jv_obs[o], ar.jv_mask[o], greedy=True)[0]
        out = ar.step(acts)
        new = (out >= 0) & (res < 0)
        res[new] = out[new]
    win = (res == seat).astype(float) + 0.5 * (res == 2)
    lo, hi = wilson(int(win.sum()), games)
    return {"rate": win.mean(), "lo": lo, "hi": hi, "n": games, "first": win[seat == 0].mean(),
            "second": win[seat == 1].mean(), "draws": int((res == 2).sum())}  # fmt: skip


def fmt(r: dict) -> str:
    return (f"{100 * r['rate']:.1f}% ({100 * r['lo']:.1f}-{100 * r['hi']:.1f}, n={r['n']}; "
            f"first {100 * r['first']:.0f}% second {100 * r['second']:.0f}%)")  # fmt: skip


class _JVNet(nn.Module):
    """jvstokes's released net behind our (obs) -> (logits, value) interface."""

    def __init__(self):
        super().__init__()
        self.net = jv_torch.load(device=DEV)

    def forward(self, o):
        return self.net(o)


def train(args) -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    teacher = args.cmd == "bc"
    net = load(args.init) if args.init else make(d=args.d, dg=2 * args.d, hid=args.d, blocks=args.blocks)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    scaler = torch.amp.GradScaler(DEV.type, enabled=DEV.type == "cuda")
    rng = np.random.default_rng(args.seed)
    N, T = args.envs, args.steps
    ar = jv_arena.Arena(N, seed=args.seed, threads=8)
    champ = champion_params()
    jv_net = _JVNet().eval()
    probs = np.array([args.p_self, args.p_pool, args.p_champ, args.p_jv])
    probs /= probs.sum()
    pool = [copy.deepcopy(net).eval()]
    fast = torch.compile(net) if args.compile else net
    opp = rng.choice(4, size=N, p=probs)
    seat = rng.integers(0, 2, size=N)
    OB = torch.zeros((T, N, OBS), dtype=torch.float16, device=DEV)
    M = torch.zeros((T, N, NA), dtype=torch.bool, device=DEV)
    Aa = torch.zeros((T, N), dtype=torch.long, device=DEV)
    LP = torch.zeros((T, N), device=DEV)
    V = np.zeros((T, N), np.float32)
    L = np.zeros((T, N), bool)
    D = np.zeros((T, N), np.int8)
    DONE = np.full((T, N), -1, np.int8)
    log = open(args.log, "a") if args.log else None
    t0, decisions, games, update, best = time.time(), 0, 0, 0, -1.0
    recent = {k: [] for k in range(4)}

    def emit(line: str) -> None:
        print(line, flush=True)
        if log:
            log.write(line + "\n")
            log.flush()

    emit(json.dumps(vars(args)))
    while time.time() - t0 < args.hours * 3600:
        update += 1
        pool_net = pool[rng.integers(len(pool))]
        net.eval()
        acc = []
        for t in range(T):
            obs, mask, dec = ar.jv_obs, ar.jv_mask, ar.player.astype(np.int64)
            learner = np.ones(N, bool) if teacher else (opp == SELF) | (dec == seat)
            acts = np.zeros(N, np.int32)
            li = np.flatnonzero(learner)
            idx = torch.from_numpy(li).to(DEV)
            a, lp, v, o, m, at = act(fast, obs, mask)  # full fixed-size batch keeps the compiled graph static
            a, lp, v, o, m, at = a[li], lp[idx], v[idx], o[idx], m[idx], at[idx]
            if teacher:
                ta = ar.heuristic(li, champ)
                rnd = rng.random(len(li)) < args.eps
                acc.append((a == ta).mean())
                a = ta.copy()
                if rnd.any():
                    mk = mask[li][rnd].astype(float)
                    a[rnd] = (mk * rng.random(mk.shape)).argmax(1)
                at = torch.from_numpy(ta).to(DEV).long()
            acts[li] = a
            OB[t].zero_()
            OB[t, idx] = o.half()
            M[t, idx] = m
            Aa[t, idx] = at
            LP[t, idx] = lp
            V[t, li] = v.cpu().numpy()
            L[t], D[t] = learner, dec
            for kind in (POOL, CHAMP, JV):
                sel = np.flatnonzero(~learner & (opp == kind))
                if not len(sel):
                    continue
                if kind == CHAMP:
                    acts[sel] = ar.heuristic(sel, champ)
                else:
                    acts[sel] = act(pool_net if kind == POOL else jv_net, obs[sel], mask[sel], greedy=kind == JV)[0]
            out = ar.step(acts)
            DONE[t] = out
            decisions += len(li)
            fin = np.flatnonzero(out >= 0)
            games += len(fin)
            for j in fin:
                if opp[j] != SELF and not teacher:
                    recent[opp[j]].append(1.0 if out[j] == seat[j] else (0.5 if out[j] == 2 else 0.0))
            opp[fin] = rng.choice(4, size=len(fin), p=probs)
            seat[fin] = rng.integers(0, 2, size=len(fin))
        # bootstrap: zero-sum, so the non-deciding seat's value is minus the decider's
        with torch.no_grad():
            m = torch.from_numpy(ar.jv_mask).to(DEV).bool()
            _, vb = forward(fast, torch.from_numpy(ar.jv_obs).to(DEV), m)
        vb = vb.cpu().numpy()
        dec = ar.player.astype(np.int64)
        boot = np.zeros((N, 2), np.float32)
        boot[np.arange(N), dec], boot[np.arange(N), 1 - dec] = vb, -vb
        adv = _gae(V, L, D, DONE, boot, args.gamma, args.lam)
        ret = adv + V
        flat = torch.from_numpy(np.flatnonzero(L.reshape(-1))).to(DEV)
        ADV = torch.from_numpy(adv.reshape(-1)).to(DEV)[flat]
        RET = torch.from_numpy(ret.reshape(-1)).to(DEV)[flat]
        Of, Mf = OB.view(T * N, -1)[flat], M.view(T * N, -1)[flat]
        Af, LPf = Aa.view(-1)[flat], LP.view(-1)[flat]
        net.train()
        stats = []
        for _ in range(args.epochs):
            order = torch.randperm(len(flat), device=DEV)
            for i in range(max(1, len(order) // args.batch)):
                b = order[i * args.batch : (i + 1) * args.batch]
                logits, v = forward(fast, Of[b], Mf[b])
                logp = torch.log_softmax(logits, -1)
                lp = logp.gather(1, Af[b][:, None])[:, 0]
                vl = ((v - RET[b]) ** 2).mean()
                ent = -(logp.exp() * logp.clamp(min=-30)).sum(-1).mean()
                if teacher:
                    pl = -lp.mean()
                    kl = 0.0
                else:
                    ratio = torch.exp(lp - LPf[b])
                    ad = (ADV[b] - ADV[b].mean()) / (ADV[b].std() + 1e-8)
                    pl = -torch.min(ratio * ad, ratio.clamp(1 - args.clip, 1 + args.clip) * ad).mean()
                    pl = pl - args.ent * ent
                    with torch.no_grad():
                        kl = (LPf[b] - lp).mean().item()
                loss = pl + args.vf * vl
                if not torch.isfinite(loss):
                    continue
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                scaler.step(opt)  # skips the step on fp16 overflow
                scaler.update()
                stats.append((pl.item(), vl.item(), ent.item(), kl))
            if not teacher and np.mean([s[3] for s in stats[-8:]]) > args.target_kl:
                break
        s = np.mean(stats, 0) if stats else np.full(4, np.nan)
        el = time.time() - t0
        rates = {NAMES[k]: (np.mean(v[-2000:]) if v else float("nan")) for k, v in recent.items() if k != SELF}
        extra = f"acc vs champion {np.mean(acc):.3f}" if teacher else " ".join(f"{k} {v:.3f}" for k, v in rates.items())
        emit(f"upd {update} {el / 60:.0f}m dec {decisions / 1e6:.1f}M ({decisions / el:.0f}/s) games {games} "
             f"pl {s[0]:.3f} vl {s[1]:.3f} ent {s[2]:.2f} kl {s[3]:.4f} | {extra}")  # fmt: skip
        if update % args.snapshot_every == 0:
            pool.append(copy.deepcopy(net).eval())
            pool = pool[-args.pool_size :]
        if update % args.eval_every == 0:
            rc = evaluate(net, "champ", args.eval_games, seed=update)
            rj = evaluate(net, "jv", args.eval_games, seed=update, jv_net=jv_net)
            emit(f"eval upd {update}: vs champion {fmt(rc)} | vs jvstokes {fmt(rj)}")
            meta = {"update": update, "vs_champion": rc["rate"], "vs_jv": rj["rate"]}
            save(net, args.out, meta)
            save(net, os.path.splitext(args.out)[0] + f"_u{update}.pt", meta)
            if rj["rate"] + 0.1 * rc["rate"] > best:
                best = rj["rate"] + 0.1 * rc["rate"]
                save(net, os.path.splitext(args.out)[0] + "_best.pt", meta)
    save(net, args.out, {"update": update})


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m catan1v1.rl.hexzero")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("bc", "ppo"):
        p = sub.add_parser(name)
        p.add_argument("--init")
        p.add_argument("--out", required=True)
        p.add_argument("--d", type=int, default=64)
        p.add_argument("--blocks", type=int, default=6)
        p.add_argument("--hours", type=float, default=1.0)
        p.add_argument("--envs", type=int, default=1024)
        p.add_argument("--steps", type=int, default=64)
        p.add_argument("--epochs", type=int, default=2)
        p.add_argument("--batch", type=int, default=4096)
        p.add_argument("--lr", type=float, default=1e-3 if name == "bc" else 2e-4)
        p.add_argument("--eps", type=float, default=0.03, help="random moves mixed into the teacher's games")
        p.add_argument("--clip", type=float, default=0.2)
        p.add_argument("--vf", type=float, default=0.5)
        p.add_argument("--ent", type=float, default=0.003)
        p.add_argument("--gamma", type=float, default=0.999)
        p.add_argument("--lam", type=float, default=0.95)
        p.add_argument("--target-kl", type=float, default=0.03)
        p.add_argument("--p-self", type=float, default=0.45)
        p.add_argument("--p-pool", type=float, default=0.3)
        p.add_argument("--p-champ", type=float, default=0.1)
        p.add_argument("--p-jv", type=float, default=0.15)
        p.add_argument("--snapshot-every", type=int, default=20)
        p.add_argument("--pool-size", type=int, default=30)
        p.add_argument("--eval-every", type=int, default=50)
        p.add_argument("--eval-games", type=int, default=1000)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--log")
        p.add_argument("--compile", type=int, default=0)
    e = sub.add_parser("eval")
    e.add_argument("--model", required=True)
    e.add_argument("--games", type=int, default=1000)
    e.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "eval":
        net = load(a.model)
        print("vs champion", fmt(evaluate(net, "champ", a.games, a.seed)))
        print("vs jvstokes", fmt(evaluate(net, "jv", a.games, a.seed, _JVNet().eval())))
        return
    train(a)


if __name__ == "__main__":
    main()
