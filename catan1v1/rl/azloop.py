"""Search-guided fine-tuning: our net + jvstokes's search plays games, the net learns what the search concluded.

Each iteration: generate games with search choosing every move (``catan.azero.generate``), train the net
towards softmax(prior logits + completed Q / tau) and the game result, save, evaluate. Resumes from the last
finished iteration, so it can be killed and restarted at any point.

  python -m catan1v1.rl.azloop --init models/hex2_u425.pt --dir runs/az1 --iters 30
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import time

import numpy as np
import torch

from . import hexzero as H
from . import jvsearch as J
from .gpu import DEV

# isort: split
from catan import azero as AZ  # jvstokes is on sys.path via .jvsearch
from catan import distill as DI
from catan import tournament as TN


class _JVContestant:
    """jvstokes's released net (our torch port) as the opponent for ``azero.generate``'s ``opponent="jv"``."""

    def policy(self, num_envs: int, seed: int):
        return J.plain_player(H._JVNet().eval())


_load_contestant = TN.load_contestant
TN.load_contestant = lambda spec: _JVContestant() if spec == "jv" else _load_contestant(spec)


def ckpt(d: str, it: int) -> str:
    return os.path.join(d, f"net_{it:03d}.pt")


def last_iter(d: str) -> int:
    its = [int(os.path.basename(p)[4:7]) for p in glob.glob(os.path.join(d, "net_*.pt"))]
    return max(its, default=0)


def load_window(d: str, it: int, window: int, lam: float):
    """Training tensors for the last ``window`` iterations, built shard by shard into preallocated arrays.

    Only the arrays training needs are read, and targets are computed per shard, so peak RAM stays near
    the size of the result (~7.5 KB/row) instead of several times it.
    """
    dirs = [os.path.join(d, f"games_{k:03d}") for k in range(max(1, it - window + 1), it + 1)]
    shards = [p for x in dirs for p in AZ.shard_files(x)]
    if not shards:
        raise FileNotFoundError(f"no game shards in {', '.join(dirs)}")
    sizes = []
    for p in shards:
        with np.load(p) as zf:
            sizes.append(len(zf["action"]))
    n = sum(sizes)
    with np.load(shards[0]) as zf:
        n_obs, n_act = zf["obs"].shape[1], zf["mask"].shape[1]
    obs = np.empty((n, n_obs), np.float16)
    mask = np.empty((n, n_act), bool)
    tgt = np.empty((n, n_act), np.float32)
    g = np.empty(n, np.float32)
    i = 0
    for p, k in zip(shards, sizes):
        with np.load(p) as zf:
            a = {key: zf[key] for key in ("obs", "mask", "logits", "q", "action", "decider", "game", "ply", "z")}
        m = a["mask"].astype(bool)
        b = AZ.played_q(a["q"], a["action"])
        g[i : i + k] = AZ.td_targets(b, a["z"], a["decider"], a["game"], a["ply"], lam)
        q = np.where(m, np.nan_to_num(a["q"]), 0).astype(np.float16)
        tgt[i : i + k] = DI.soft_targets(a["logits"].astype(np.float32), q.astype(np.float64), m, TAU)
        obs[i : i + k] = a["obs"]
        mask[i : i + k] = m
        i += k
        del a, m, b, q
    return torch.from_numpy(obs), torch.from_numpy(mask), torch.from_numpy(tgt), torch.from_numpy(g)


TAU = 0.04


def train(net, data, epochs: float, batch: int, lr: float, value_coef: float, seed: int) -> dict:
    obs, mask, tgt, g = data
    n = len(g)
    opt = torch.optim.Adam(net.parameters(), lr=lr, eps=1e-5)
    scaler = torch.amp.GradScaler(DEV.type, enabled=DEV.type == "cuda")
    rng = np.random.default_rng(seed)
    steps = max(1, int(epochs * n / batch))
    net.train()
    tot = np.zeros(3)
    s = 0
    while s < steps:
        perm = torch.from_numpy(rng.permutation(n))
        for b0 in range(0, n - batch + 1, batch):
            if s >= steps:
                break
            j = perm[b0 : b0 + batch]
            o, m = obs[j].to(DEV, non_blocking=True).float(), mask[j].to(DEV, non_blocking=True)
            t, z = tgt[j].to(DEV, non_blocking=True), g[j].to(DEV, non_blocking=True)
            lr_now = lr * min(1.0, (s + 1) / 200)
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            logits, v = H.forward(net, o, m)
            logp = torch.log_softmax(logits, -1)
            pol = -(t * logp.clamp(min=-30)).sum(-1).mean()
            val = ((v - z) ** 2).mean()
            loss = pol + value_coef * val
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tot += [loss.item(), pol.item(), val.item()]
            s += 1
    net.eval()
    return {"rows": n, "steps": steps, "loss": tot[0] / steps, "pol": tot[1] / steps, "val": tot[2] / steps}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m catan1v1.rl.azloop")
    ap.add_argument("--init", default="models/hex2_u425.pt")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--games", type=int, default=512, help="search games per iteration")
    ap.add_argument("--sims", type=int, default=256)
    ap.add_argument("--dets", type=int, default=4)
    ap.add_argument("--window", type=int, default=3, help="iterations of games kept for training")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--value-coef", type=float, default=1.0)
    ap.add_argument("--opponent", default="", help="'jv' or a jvstokes contestant spec, for some games")
    ap.add_argument("--opponent-frac", type=float, default=0.0)
    ap.add_argument("--eval-games", type=int, default=1000)
    ap.add_argument("--revert-margin", type=float, default=0.03, help="drop iterations this much below the best")
    ap.add_argument("--search-eval-every", type=int, default=5)
    ap.add_argument("--search-eval-games", type=int, default=200)
    ap.add_argument("--prune-games", action="store_true", help="delete game shards older than the window")
    a = ap.parse_args(argv)
    os.makedirs(a.dir, exist_ok=True)
    logf = open(os.path.join(a.dir, "log.txt"), "a")

    def log(s: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {s}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    start = last_iter(a.dir)
    net = H.load(ckpt(a.dir, start) if start else a.init).eval()
    log(f"start at iter {start + 1} ({'resumed' if start else 'init ' + a.init}), args {vars(a)}")
    jv = H._JVNet().eval()
    best_path = os.path.join(a.dir, "best.json")
    if os.path.exists(best_path):
        best = json.load(open(best_path))
    else:
        r = H.evaluate(net, "jv", a.eval_games, seed=1000, jv_net=jv)
        best = {"iter": 0, "rate": float(r["rate"]), "lo": float(r["lo"]), "hi": float(r["hi"])}
        H.save(net, os.path.join(a.dir, "best.pt"), {"iter": 0})
        json.dump(best, open(best_path, "w"))
        log(f"iter 0: plain vs jv {H.fmt(r)}")
    for it in range(start + 1, a.iters + 1):
        t0 = time.time()
        gcfg = AZ.GenConfig(
            sims=a.sims,
            dets=a.dets,
            num_envs=min(a.games, 512),
            search_threads=os.cpu_count() or 8,
            shard_games=min(a.games, 256),
            opponent=a.opponent,
            opponent_frac=a.opponent_frac,
        )
        gen = AZ.generate(
            J.TorchEvaluator(net), a.games, os.path.join(a.dir, f"games_{it:03d}"), gcfg, seed=it, log=log
        )
        t1 = time.time()
        if a.prune_games:
            for old in glob.glob(os.path.join(a.dir, f"games_{it - a.window:03d}")):
                shutil.rmtree(old)
        tr = train(net, load_window(a.dir, it, a.window, a.lam), a.epochs, a.batch, a.lr, a.value_coef, it)
        t2 = time.time()
        r = H.evaluate(net, "jv", a.eval_games, seed=1000, jv_net=jv)
        msg = (
            f"iter {it}: gen {gen['games']} games {gen['rows']} rows {gen['sims_per_s']} sims/s [{t1 - t0:.0f}s] | "
            f"train {tr['rows']} rows loss {tr['loss']:.4f} pol {tr['pol']:.4f} val {tr['val']:.4f} [{t2 - t1:.0f}s] | "
            f"plain vs jv {H.fmt(r)}"
        )
        if it % a.search_eval_every == 0:
            n = a.search_eval_games
            rs = J.match(J.search_player(net, n, f"sims={a.sims}"), J.make_player("jv", None, n), n, seed=2000 + it)
            msg += f" | search{a.sims} vs jv {H.fmt(rs)}"
        if r["rate"] > best["rate"]:
            best = {"iter": it, "rate": float(r["rate"]), "lo": float(r["lo"]), "hi": float(r["hi"])}
            H.save(net, os.path.join(a.dir, "best.pt"), {"iter": it})
            json.dump(best, open(os.path.join(a.dir, "best.json"), "w"))
        elif r["rate"] < best["rate"] - a.revert_margin:
            net = H.load(os.path.join(a.dir, "best.pt")).eval()
            msg += f" | reverted to iter {best['iter']}"
        H.save(net, ckpt(a.dir, it), {"iter": it})
        log(msg + f" [{time.time() - t0:.0f}s total]")
    log(f"DONE best {best}")


if __name__ == "__main__":
    main()
