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
from torch.nn import functional as F

from ..external import jv_arena, jv_torch
from ..external.jv_torch import HexNet
from . import hexplus as HP
from .gpu import DEV, _gae, champion_params, wilson

E = jv_torch.E
OBS = jv_torch.D.glob_offset + jv_torch.D.f_glob
NA = E.NUM_ACTIONS
SELF, POOL, CHAMP, JV = range(4)
NAMES = ("self", "pool", "champ", "jv")
EVAL_ARENA_BASE = jv_arena.ARENA_BASE + 8192


def make(**cfg) -> HexNet:
    net = HP.HexPlus(**cfg)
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
    torch.save({"cfg": net.cfg, "state_dict": net.state_dict(), **(extra or {})}, path + ".tmp")
    os.replace(path + ".tmp", path)


def load(path: str, **extra) -> HexNet:
    """``extra`` (e.g. ``attn=(3, 6), aux=True``) upgrades an older checkpoint; new parts start at zero."""
    ck = torch.load(path, map_location="cpu", weights_only=False)  # our own checkpoints (meta has numpy scalars)
    cfg = {**ck["cfg"], **{k: v for k, v in extra.items() if v}}
    net = make(**cfg)
    missing, unexpected = net.load_state_dict(ck["state_dict"], strict=not extra)
    assert not unexpected, unexpected
    assert all(k.startswith(("attn.", "o_aux", "o_node_aux", "o_edge_aux")) for k in missing), missing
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


class Search:
    """Rollout search in jvstokes's engine: try the net's top ``k`` moves, each over ``c`` determinized
    continuations of ``depth`` sampled net moves (common random numbers across candidates), then score
    with game results or the value head, from the root player's view."""

    def __init__(self, net, roots: int, k: int = 3, c: int = 16, depth: int = 10, seed: int = 0):
        self.net, self.R, self.k, self.c, self.depth = net, roots, k, c, depth
        self.env = E.VecEnv(roots * k * c, seed=seed, threads=8)
        self.calls = 0

    @torch.no_grad()
    def __call__(self, src, idx: np.ndarray) -> np.ndarray:
        R = self.R
        idx = np.asarray(idx)
        out = np.zeros(len(idx), np.int32)
        for s0 in range(0, len(idx), R):
            out[s0 : s0 + R] = self._batch(src, idx[s0 : s0 + R])
        return out

    def _batch(self, src, idx):
        k, c, R = self.k, self.c, self.R
        B = len(idx)
        mask = src.mask[idx].astype(bool)
        o = torch.from_numpy(src.obs[idx]).to(DEV)
        lg, _ = forward(self.net, o, torch.from_numpy(mask).to(DEV))
        cand = lg.topk(k, -1).indices.cpu().numpy()
        valid = np.arange(k)[None, :] < mask.sum(1)[:, None]
        cand = np.where(valid, cand, cand[:, :1])
        pad = np.concatenate([np.arange(B), np.zeros(R - B, np.int64)])
        S = src.get_flat_states(idx[pad])
        root = src.player[idx[pad]].astype(np.int64)
        n = R * k * c
        self.calls += 1
        rb = np.repeat(np.arange(R), k * c)
        rc = np.tile(np.arange(c), R * k)
        seeds = (self.calls * 1_000_003 + rb * 977 + rc).astype(np.uint64)
        self.env.set_states(np.arange(n, dtype=np.int32), np.repeat(S, k * c, 0), seeds, np.repeat(root, k * c))
        a0 = np.repeat(cand[pad], c, axis=1).reshape(-1)
        rp = np.repeat(root, k * c)
        val = np.full(n, np.nan, np.float32)

        def finish(done, info):
            new = (done > 0) & np.isnan(val)
            w = info[:, 0]
            val[new] = np.where(w[new] == rp[new], 1.0, np.where((w[new] == 0) | (w[new] == 1), -1.0, 0.0))

        _, _, _, done, info = self.env.step(a0)
        finish(done, info)
        for _ in range(self.depth):
            a = act(self.net, self.env.obs, self.env.mask)[0]
            _, _, _, done, info = self.env.step(a)
            finish(done, info)
        left = np.isnan(val)
        if left.any():
            m = torch.from_numpy(self.env.mask).to(DEV).bool()
            _, v = forward(self.net, torch.from_numpy(self.env.obs).to(DEV), m)
            v = v.cpu().numpy()
            val[left] = np.where(self.env.player[left] == rp[left], v[left], -v[left])
        q = val.reshape(R, k, c).mean(2)[:B]
        q = np.where(valid, q, -np.inf)
        return cand[np.arange(B), q.argmax(1)]


def evaluate(
    net, opp: str, games: int, seed: int = 0, jv_net=None, search: Search | None = None, threads: int = 8
) -> dict:
    """Greedy ``net`` vs ``opp`` ('champ' or 'jv'); one game per env, seats alternate by env."""
    ar = jv_arena.Arena(games, seed=10_000 + seed, threads=threads, base=EVAL_ARENA_BASE)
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
            acts[i] = search(ar.env, i) if search else act(net, ar.jv_obs[i], ar.jv_mask[i], greedy=True)[0]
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
    attn = tuple(int(x) for x in args.attn.split(",") if x)
    if args.init:
        net = load(args.init, attn=attn, aux=args.aux > 0)
    else:
        net = make(d=args.d, dg=2 * args.d, hid=args.d, blocks=args.blocks, attn=attn, aux=args.aux > 0)
    use_aux = net.has_aux and args.aux > 0 and not teacher
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    scaler = torch.amp.GradScaler(DEV.type, enabled=DEV.type == "cuda")
    rng = np.random.default_rng(args.seed)
    N, T = args.envs, args.steps
    ar = jv_arena.Arena(N, seed=args.seed, threads=args.threads, priv=use_aux)
    champ = champion_params()
    tnet = load(args.teacher).to(DEV).eval() if teacher and args.teacher else None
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
    DEVC = np.zeros((T, N, HP.N_DEV), np.int64)
    TURN = np.zeros((T, N), np.int64)
    log = open(args.log, "a") if args.log else None
    t0, decisions, games, update, best = time.time(), 0, 0, 0, -1.0
    recent = {k: [] for k in range(4)}

    def emit(line: str) -> None:
        print(line, flush=True)
        if log:
            log.write(line + "\n")
            log.flush()

    emit(json.dumps(vars(args)))
    while time.time() - t0 < args.hours * 3600 and not (args.updates and update >= args.updates):
        update += 1
        if use_aux:
            net.aux_detach = update <= args.aux_warmup
        pool_net = pool[rng.integers(len(pool))]
        net.eval()
        acc = []
        finals = {}
        for t in range(T):
            if use_aux:
                DEVC[t], TURN[t] = HP.opp_dev_class(ar.env.priv), ar.env.turn
            obs, mask, dec = ar.jv_obs, ar.jv_mask, ar.player.astype(np.int64)
            learner = np.ones(N, bool) if teacher else (opp == SELF) | (dec == seat)
            acts = np.zeros(N, np.int32)
            li = np.flatnonzero(learner)
            idx = torch.from_numpy(li).to(DEV)
            a, lp, v, o, m, at = act(fast, obs, mask)  # full fixed-size batch keeps the compiled graph static
            a, lp, v, o, m, at = a[li], lp[idx], v[idx], o[idx], m[idx], at[idx]
            if teacher:
                ta = ar.heuristic(li, champ) if tnet is None else act(tnet, obs[li], mask[li])[0]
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
            if use_aux:
                for j in np.flatnonzero(out >= 0):
                    finals[(t, int(j))] = ar.env.final[j].copy()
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
        if use_aux:
            tg = HP.end_targets(DONE, D.astype(np.int64), TURN, finals)
            tg["dev"] = DEVC
            TG = {k: torch.from_numpy(v.reshape(T * N, *v.shape[2:])).to(DEV)[flat] for k, v in tg.items()}
        net.train()
        stats = []
        for _ in range(args.epochs):
            order = torch.randperm(len(flat), device=DEV)
            for i in range(max(1, len(order) // args.batch)):
                b = order[i * args.batch : (i + 1) * args.batch]
                if use_aux:
                    with torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
                        logits, v, aux = fast(Of[b], aux=True)
                    logits, v = logits.float().masked_fill(~Mf[b], -1e9), v.float()
                    al = HP.aux_loss(aux, {k: x[b] for k, x in TG.items()})
                else:
                    logits, v = forward(fast, Of[b], Mf[b])
                    al = torch.zeros((), device=DEV)
                logp = torch.log_softmax(logits, -1)
                lp = logp.gather(1, Af[b][:, None])[:, 0]
                if args.vloss == "bce":  # log-loss on P(win) = (v + 1) / 2, as jvstokes trains it
                    pw = ((v + 1) / 2).clamp(1e-4, 1 - 1e-4)
                    vl = F.binary_cross_entropy(pw, ((RET[b] + 1) / 2).clamp(0, 1))
                else:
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
                loss = pl + args.vf * vl + args.aux * al
                if not torch.isfinite(loss):
                    continue
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                scaler.step(opt)  # skips the step on fp16 overflow
                scaler.update()
                stats.append((pl.item(), vl.item(), ent.item(), kl, al.item()))
            if not teacher and np.mean([s[3] for s in stats[-8:]]) > args.target_kl:
                break
        s = np.mean(stats, 0) if stats else np.full(5, np.nan)
        el = time.time() - t0
        rates = {NAMES[k]: (np.mean(v[-2000:]) if v else float("nan")) for k, v in recent.items() if k != SELF}
        extra = f"acc vs champion {np.mean(acc):.3f}" if teacher else " ".join(f"{k} {v:.3f}" for k, v in rates.items())
        emit(f"upd {update} {el / 60:.0f}m dec {decisions / 1e6:.1f}M ({decisions / el:.0f}/s) games {games} "
             f"pl {s[0]:.3f} vl {s[1]:.3f} ent {s[2]:.2f} kl {s[3]:.4f} aux {s[4]:.3f} | {extra}")  # fmt: skip
        if update % args.snapshot_every == 0:
            pool.append(copy.deepcopy(net).eval())
            pool = pool[-args.pool_size :]
        if update % args.eval_every == 0:
            rc = evaluate(net, "champ", args.eval_games, seed=update, threads=args.threads)
            rj = evaluate(net, "jv", args.eval_games, seed=update, jv_net=jv_net, threads=args.threads)
            emit(f"eval upd {update}: vs champion {fmt(rc)} | vs jvstokes {fmt(rj)}")
            meta = {"update": update, "vs_champion": float(rc["rate"]), "vs_jv": float(rj["rate"])}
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
        p.add_argument("--updates", type=int, default=0, help="stop after this many updates (0: no limit)")
        p.add_argument("--envs", type=int, default=1024)
        p.add_argument("--steps", type=int, default=64)
        p.add_argument("--epochs", type=int, default=2)
        p.add_argument("--batch", type=int, default=4096)
        p.add_argument("--lr", type=float, default=1e-3 if name == "bc" else 2e-4)
        p.add_argument("--eps", type=float, default=0.03, help="random moves mixed into the teacher's games")
        p.add_argument("--teacher", help="bc: imitate this hexzero net (sampled moves) instead of the champion")
        p.add_argument("--clip", type=float, default=0.2)
        p.add_argument("--vf", type=float, default=0.5)
        p.add_argument("--vloss", choices=("se", "bce"), default="se", help="value loss: squared error or log-loss")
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
        p.add_argument("--threads", type=int, default=8, help="game-engine threads")
        p.add_argument("--attn", default="", help="add global attention after these blocks, e.g. 3,6")
        p.add_argument("--aux", type=float, default=0.0, help="weight of the extra prediction heads (jvstokes: 0.25)")
        p.add_argument("--aux-warmup", type=int, default=0, help="first N updates train only the extra heads")
    e = sub.add_parser("eval")
    e.add_argument("--model", required=True)
    e.add_argument("--games", type=int, default=1000)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--search", help="k,c,depth for rollout search (default: plain greedy net)")
    e.add_argument("--opp", default="champ,jv")
    e.add_argument("--threads", type=int, default=8, help="game-engine threads")
    a = ap.parse_args(argv)
    if a.cmd == "eval":
        net = load(a.model).eval()
        sr = None
        if a.search:
            k, c, depth = map(int, a.search.split(","))
            sr = Search(net, min(a.games, 256), k, c, depth, seed=a.seed)
        for o in a.opp.split(","):
            t = time.time()
            r = evaluate(net, o, a.games, a.seed, _JVNet().eval() if o == "jv" else None, sr, threads=a.threads)
            print(f"vs {o}", fmt(r), f"{time.time() - t:.0f}s", flush=True)
        return
    train(a)


if __name__ == "__main__":
    main()
