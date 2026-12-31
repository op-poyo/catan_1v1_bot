"""Training for 4 players: expert iteration with max-n search, as in the 1v1 loop.

gen    self-play with search (some seats can be outside opponents); saves (obs, mask, search policy, result)
fit    trains the net on the last few rounds' data
arena  one seat against three opponents, every seat in turn on the same boards (25% is even)
loop   gen -> fit -> arena, keeping the new net only if it beats the old one

  python -m catan1v1.four.train loop --dir runs/four --rounds 20 --games 400 --sims 200 --workers 24
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from . import bots as B
from . import engine as E
from . import features as F
from . import selfplay as SP
from .net import Net4
from .search import Search, net_evaluator, policy_target

OPPONENTS = {"random": B.RandomBot, "heuristic": B.HeuristicBot}


def opponent(spec: str, seed: int):
    """``random``, ``heuristic`` or ``net:path``; outside bots (TurtleLions, TSVRN9, ...) plug in here once an
    adapter turns their moves into ours."""
    if spec.startswith("net:"):
        return B.NetBot(Net4.load(spec[4:]), spec)
    if spec == "v89w":
        from .teacher import V89W

        return V89W()
    return OPPONENTS[spec](seed)


def gen_game(args: tuple) -> dict:
    path, seed, sims, temp_moves, opp, opp_frac = args
    torch.set_num_threads(1)
    net = Net4.load(path)
    rng = random.Random(seed)
    search = Search(net_evaluator(net), sims=sims, seed=seed)
    outside = {q: opponent(opp, seed + q) for q in range(4) if opp and rng.random() < opp_frac}
    g = E.Game(seed=seed)
    rows: list[tuple] = []
    k = 0
    while not g.over and k < 4000:
        k += 1
        if g.decision in outside:
            g.apply(outside[g.decision].act(g))
            continue
        legal = g.legal_actions()
        if len(legal) == 1:
            g.apply(legal[0])
            continue
        search.seed = rng.randrange(1 << 30)
        r = search.run(g)
        pi = policy_target(r["visits"])
        rows.append((F.observe(g, g.decision), F.mask(g), pi, g.decision))
        a = (
            int(rng.choices(list(r["visits"]), weights=list(r["visits"].values()))[0])
            if g.turn < temp_moves
            else r["best"]
        )
        g.apply(a)
    res = g.result()
    return {
        "obs": np.stack([x[0] for x in rows]) if rows else np.zeros((0, F.OBS_DIM), np.float32),
        "mask": np.stack([x[1] for x in rows]) if rows else np.zeros((0, E.NUM_ACTIONS), bool),
        "pi": np.stack([x[2] for x in rows]) if rows else np.zeros((0, E.NUM_ACTIONS), np.float32),
        "z": np.array([[res[(s + j) % g.n] for j in range(F.N)] for *_, s in rows], np.float32).reshape(-1, F.N),
        "winner": g.winner,
    }


def gen(net_path: str, out: str, games: int, sims: int, workers: int, seed: int, opp: str = "", opp_frac: float = 0.0):
    jobs = [(net_path, seed + i, sims, 30, opp, opp_frac) for i in range(games)]
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(gen_game, jobs))
    np.savez_compressed(out, **{k: np.concatenate([p[k] for p in parts]) for k in ("obs", "mask", "pi", "z")})
    return sum(len(p["pi"]) for p in parts)


def _heuristic_game(seed: int) -> dict:
    g = E.Game(seed=seed)
    bots = [B.HeuristicBot(seed * 4 + q) for q in range(4)]
    rows = []
    while not g.over:
        a = bots[g.decision].act(g)
        if len(g.legal_actions()) > 1:
            pi = np.zeros(E.NUM_ACTIONS, np.float32)
            pi[a] = 1
            rows.append((F.observe(g, g.decision), F.mask(g), pi, g.decision))
        g.apply(a)
    res = g.result()
    return {
        "obs": np.stack([x[0] for x in rows]), "mask": np.stack([x[1] for x in rows]),
        "pi": np.stack([x[2] for x in rows]),
        "z": np.array([[res[(s + j) % g.n] for j in range(F.N)] for *_, s in rows], np.float32),
    }  # fmt: skip


def bootstrap(out: str, games: int, workers: int) -> int:
    """A starting point: the heuristic bots' moves and results, so the first net isn't random."""
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(_heuristic_game, range(10**7, 10**7 + games), chunksize=8))
    np.savez_compressed(out, **{k: np.concatenate([p[k] for p in parts]) for k in ("obs", "mask", "pi", "z")})
    return sum(len(p["pi"]) for p in parts)


def fit(net: Net4, files: list[str], epochs: int = 2, lr: float = 3e-4, batch: int = 512, dev: str = "cpu",
        vcoef: float = 1.0) -> dict:  # fmt: skip
    d = [np.load(f) for f in files]
    obs, msk = np.concatenate([x["obs"] for x in d]), np.concatenate([x["mask"] for x in d])
    pi, z = np.concatenate([x["pi"] for x in d]), np.concatenate([x["z"] for x in d])
    net.to(dev).train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    n, logs = len(pi), []
    for _ in range(epochs):
        idx = np.random.permutation(n)
        for i in range(0, n, batch):
            j = idx[i : i + batch]
            lg, v = net(torch.as_tensor(obs[j], device=dev))
            lg = lg.masked_fill(~torch.as_tensor(msk[j], device=dev), -1e9)
            lp = -(torch.as_tensor(pi[j], device=dev) * lg.log_softmax(-1)).sum(-1).mean()
            lv = -(torch.as_tensor(z[j], device=dev) * v.log_softmax(-1)).sum(-1).mean()
            opt.zero_grad()
            (lp + vcoef * lv).backward()
            opt.step()
            logs.append((lp.item(), lv.item()))
    net.cpu().eval()
    a = np.array(logs)
    return {"rows": n, "policy_loss": float(a[:, 0].mean()), "value_loss": float(a[:, 1].mean())}


@torch.no_grad()
def losses(net: Net4, files: list[str], batch: int = 2048, dev: str = "cpu") -> dict:
    """Held-out policy and value loss, the same terms ``fit`` trains."""
    net.to(dev).eval()
    lp = lv = n = 0.0
    for f in files:
        x = np.load(f)
        for i in range(0, len(x["pi"]), batch):
            lg, v = net(torch.as_tensor(x["obs"][i : i + batch], device=dev))
            lg = lg.masked_fill(~torch.as_tensor(x["mask"][i : i + batch], device=dev), -1e9)
            pi, z = (
                torch.as_tensor(x["pi"][i : i + batch], device=dev),
                torch.as_tensor(x["z"][i : i + batch], device=dev),
            )
            lp += -(pi * lg.log_softmax(-1)).sum().item()
            lv += -(z * v.log_softmax(-1)).sum().item()
            n += len(pi)
    net.cpu()
    return {"policy_loss": round(lp / n, 4), "value_loss": round(lv / n, 4)}


def distill(teach: str, out: str, epochs: int, lr: float, width: int, group: int = 8, tv_mix: float = 0.75) -> dict:
    """Train a fresh net on teacher games (``four.teacher gen``): its moves for the policy, the winner for the value.
    Shards are streamed ``group`` at a time, shuffled within the group, so memory stays a few GB whatever the data.
    The last two shards are held out; the epoch with the lowest held-out policy loss is kept. Winners are one label
    per game, so the value head overfits fast: without the teacher's win estimates (``tv``) it trains at a quarter
    weight; with them its target is ``tv_mix`` of the teacher's estimate plus the rest of the result."""
    files = sorted(glob.glob(os.path.join(teach, "*.npz")))
    train, val = files[:-2], files[-2:]
    net, best, dev = Net4(width), None, SP.device()
    net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * sum(len(np.load(f)["z"]) for f in train) // 1024
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps + 100, pct_start=0.05)
    rng = np.random.default_rng(0)
    for ep in range(epochs):
        net.to(dev).train()
        order = rng.permutation(len(train))
        logs = []
        for g0 in range(0, len(order), group):
            d = [np.load(train[i]) for i in order[g0 : g0 + group]]
            obs, msk = np.concatenate([x["obs"] for x in d]), np.concatenate([x["mask"] for x in d])
            pi, z = np.concatenate([x["pi"] for x in d]), np.concatenate([x["z"] for x in d])
            if all("tv" in x for x in d):  # the teacher's own win estimates: far less noisy than one result per game
                z = tv_mix * np.concatenate([x["tv"] for x in d]) + (1 - tv_mix) * z
            vcoef = 1.0 if all("tv" in x for x in d) else 0.25
            del d
            idx = rng.permutation(len(pi))
            for i in range(0, len(idx) - 1023, 1024):
                j = idx[i : i + 1024]
                lg, v = net(torch.as_tensor(obs[j], device=dev))
                lg = lg.masked_fill(~torch.as_tensor(msk[j], device=dev), -1e9)
                lp = -(torch.as_tensor(pi[j], device=dev) * lg.log_softmax(-1)).sum(-1).mean()
                lv = -(torch.as_tensor(z[j], device=dev) * v.log_softmax(-1)).sum(-1).mean()
                opt.zero_grad()
                (lp + vcoef * lv).backward()
                opt.step()
                if sched.last_epoch < sched.total_steps - 1:
                    sched.step()
                logs.append((lp.item(), lv.item()))
        h = losses(net, val, dev=dev)
        tr = np.array(logs).mean(0)
        print(json.dumps({"epoch": ep, "train": {"policy_loss": round(float(tr[0]), 4),
                          "value_loss": round(float(tr[1]), 4)}, "held_out": h}), flush=True)  # fmt: skip
        if best is None or h["policy_loss"] < best:
            best = h["policy_loss"]
            net.cpu().save(out)
    return {"files": len(train), "held_out": val, "best_policy_loss": round(best, 4)}


def _arena_game(args: tuple) -> float:
    spec, opp, seed, seat, sims = args
    torch.set_num_threads(1)
    me = B.SearchBot(Net4.load(spec), sims=sims, seed=seed) if sims else B.NetBot(Net4.load(spec))
    bots = [me if q == seat else opponent(opp, seed * 4 + q) for q in range(4)]
    try:
        return B.play(bots, seed).result()[seat]
    finally:
        for b in bots:
            if hasattr(b, "close"):
                b.close()


def arena(spec: str, opp: str, boards: int, workers: int, sims: int = 0, seed: int = 10**6) -> dict:
    """Our net in one seat, the opponent in the other three, each board played from every seat."""
    jobs = [(spec, opp, seed + b, s, sims) for b in range(boards) for s in range(4)]
    with ProcessPoolExecutor(workers) as ex:
        r = np.array(list(ex.map(_arena_game, jobs)))
    m = float(r.mean())
    se = float(r.std(ddof=1) / math.sqrt(len(r))) if len(r) > 1 else 0.0
    return {"vs": opp, "games": len(r), "score": round(m, 4), "ci": [round(m - 1.96 * se, 4), round(m + 1.96 * se, 4)]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["init", "loop", "arena", "distill"])
    ap.add_argument("--teach", default="", help="teacher games (four.teacher gen) for distill")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dir", default="runs/four")
    ap.add_argument("--net", default="")
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4, help="only for --python")
    ap.add_argument("--envs", type=int, default=256, help="games played at once (C++ engine, net on the GPU)")
    ap.add_argument("--python", action="store_true", help="the slow reference engine instead of C++")
    ap.add_argument("--window", type=int, default=4)
    ap.add_argument("--opp", default="heuristic", help="outside opponent mixed into self-play seats")
    ap.add_argument("--opp-frac", type=float, default=0.25)
    ap.add_argument("--eval-boards", type=int, default=100)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--bootstrap", type=int, default=2000, help="heuristic games the first net learns from")
    ap.add_argument("--warmup", type=int, default=3, help="rounds kept whatever they score")
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    best = a.net or os.path.join(a.dir, "best.pt")
    if a.cmd == "distill":
        print(json.dumps(distill(a.teach or os.path.join(a.dir, "teach"), best, a.epochs, a.lr, a.width)), flush=True)
        print(json.dumps({"vs_heuristic": SP.arena(best, "heuristic", a.eval_boards, 0)}), flush=True)
        return
    if a.cmd == "init" or not os.path.exists(best):
        net = Net4(a.width)
        if a.bootstrap:
            boot = os.path.join(a.dir, "boot.npz")
            if not os.path.exists(boot):
                print(json.dumps({"bootstrap_rows": bootstrap(boot, a.bootstrap, a.workers)}), flush=True)
            print(json.dumps({"bootstrap": fit(net, [boot], epochs=4, dev=SP.device())}), flush=True)
            print(json.dumps({"bootstrap_vs_heuristic": SP.arena_net(net, "heuristic", a.eval_boards)}), flush=True)
        net.save(best)
    if a.cmd == "arena":
        r = (
            arena(best, a.opp, a.eval_boards, a.workers, a.sims)
            if a.python
            else SP.arena(best, a.opp, a.eval_boards, a.sims)
        )
        print(json.dumps(r))
        return
    for r in range(a.rounds):
        out = os.path.join(a.dir, f"data_{r:03d}.npz")
        if a.python:
            rows = gen(best, out, a.games, a.sims, a.workers, 1000 * r, a.opp, a.opp_frac)
        else:
            d = SP.gen(best, a.games, a.sims, a.envs, 1000 * r + 1, a.opp, a.opp_frac, log=print)
            np.savez_compressed(out, **d)
            rows = len(d["pi"])
        files = sorted(glob.glob(os.path.join(a.dir, "data_*.npz")))[-a.window :]
        net = Net4.load(best)
        log = fit(net, files, dev=SP.device())
        cand = os.path.join(a.dir, f"net_{r:03d}.pt")
        net.save(cand)
        if a.python:
            head = arena(cand, "net:" + best, a.eval_boards, a.workers)
            base = arena(cand, "heuristic", a.eval_boards, a.workers)
        else:
            head = SP.arena(cand, "net:" + best, a.eval_boards, seed=10**6 + r)
            base = SP.arena(cand, "heuristic", a.eval_boards, seed=2 * 10**6 + r)
        keep = r < a.warmup or head["ci"][0] > 0.25
        if keep:
            Net4.load(cand).save(best)
        print(json.dumps({"round": r, "rows": rows, **log, "vs_best": head, "vs_heuristic": base, "kept": keep}),
              flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
