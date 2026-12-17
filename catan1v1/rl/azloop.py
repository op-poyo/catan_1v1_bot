"""Search self-play with playout-cap randomisation (KataGo-style), iterated in rounds.

gen:   every move is chosen by jvstokes's Gumbel search with our net. Most moves use a cheap search (--fast sims);
       with probability --p-full a move gets a full search (--sims) and becomes a training row (q, visits, prior).
       A fraction of games (--opp-frac) has jvstokes's raw net in one seat, for opponent variety.
train: policy towards the prior sharpened by the completed search Q (pi' ~ exp(log p + Q / tau), as jvstokes),
       value towards TD(lambda) over the full searches' root values, ending at the result.
loop:  gen -> train -> --eval-games check vs jvstokes's raw net, repeated; each round trains on the last --window
       rounds. Keeps the best net (best.pt); a round scoring more than --rollback below the best is discarded and the
       next round starts again from the best. Safe to rerun after a crash: it resumes from state.json, keeping
       finished shards, checkpoints and scores. --student D,BLOCKS first distils --init into a bigger net (hexL: 96,8).

  python -m catan1v1.rl.azloop loop --init models/plus_u4200.pt --dir runs/azk --rounds 6 --games 3072
  python -m catan1v1.rl.azloop loop --init models/plus_u4200.pt --dir runs/azL --student 96,8 --threads 24
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from ..external.jvstokes import E
from . import hexzero as H
from .gpu import DEV
from .jvsearch import TorchEvaluator, search_config

# isort: split
from catan import azero as AZ
from catan import distill as DI
from catan import search as S

KEYS = ("obs", "mask", "logits", "q", "visits", "root", "decider", "game", "ply", "turn")


def gen_shard(
    net, jv, fast, full, ev, n: int, seed: int, p_full: float, opp_frac: float, threads: int = 8
) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    env = E.VecEnv(n, seed=seed, threads=threads)
    obs, mask, player = env.reset()
    jv_seat = np.where(rng.random(n) < opp_frac, rng.integers(0, 2, n), -1)
    live, winner, ply = np.ones(n, bool), np.full(n, -1), np.zeros(n, np.int32)
    rec = {k: [] for k in KEYS}
    n_moves = n_full = 0
    while live.any():
        m = mask.astype(bool)
        acts = m.argmax(1).astype(np.int32)
        by_jv = live & (player == jv_seat)
        if by_jv.any():
            idx = np.flatnonzero(by_jv)
            acts[idx] = H.act(jv, obs[idx], m[idx], greedy=True)[0]
        free = live & ~by_jv & (m.sum(1) >= 2)
        is_full = free & (rng.random(n) < p_full)
        for pool, sel in ((full, is_full), (fast, free & ~is_full)):
            idx = np.flatnonzero(sel)
            if not len(idx):
                continue
            pool.set_roots_venv(env, idx)
            pool.run(ev)
            res = [pool.result(j) for j in range(len(idx))]
            acts[idx] = [r["action"] for r in res]
            if pool is full:
                with torch.no_grad(), torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
                    lg = net(torch.from_numpy(obs[idx]).to(DEV))[0]
                rec["obs"].append(obs[idx].astype(np.float16))
                rec["mask"].append(m[idx])
                rec["logits"].append(lg.float().clamp(-60, 60).cpu().numpy().astype(np.float16))
                rec["q"].append(np.stack([r["q"] for r in res]).astype(np.float16))
                rec["visits"].append(np.stack([r["visits"] for r in res]).astype(np.int32))
                rec["root"].append(np.array([pool.stats(j)["root_search_value"] for j in range(len(idx))], np.float32))
                rec["decider"].append(player[idx].astype(np.int8))
                rec["game"].append(idx.astype(np.int32))
                rec["ply"].append(ply[idx].copy())
                rec["turn"].append(np.asarray(env.turn)[idx].astype(np.int16))
        n_moves += int(free.sum())
        n_full += int(is_full.sum())
        obs, mask, player, done, info = env.step(acts)
        ply[live] += 1
        fin = np.flatnonzero((done > 0) & live)
        winner[fin] = info[fin, 0]
        live[fin] = False
    env.close()
    out = {k: np.concatenate(v) for k, v in rec.items()}
    w = winner[out["game"]]
    out["z"] = np.where(w == out["decider"], 1.0, np.where(w == 1 - out["decider"], -1.0, 0.0)).astype(np.float32)
    js = jv_seat[out["game"]]
    out["vs_jv"] = (js >= 0).astype(np.int8)
    ours_won = [(winner[g] != jv_seat[g]) for g in range(n) if jv_seat[g] >= 0 and winner[g] >= 0]
    info_d = {
        "games": n,
        "moves": n_moves,
        "full": n_full,
        "rows": len(out["z"]),
        "vs_jv_games": len(ours_won),
        "vs_jv_rate": float(np.mean(ours_won)) if ours_won else None,
    }
    return out, info_d


def gen(a) -> None:
    os.makedirs(a.out, exist_ok=True)
    net, jv = H.load(a.model).eval(), H._JVNet().eval()
    ev = TorchEvaluator(net)
    fast = S.SearchPool(a.envs, search_config(f"sims={a.fast}", threads=a.threads))
    full = S.SearchPool(a.envs, search_config(f"sims={a.sims}", threads=a.threads))
    k = len(glob.glob(os.path.join(a.out, "shard_*.npz")))
    while k * a.envs < a.games:
        t0 = time.time()
        d, info = gen_shard(net, jv, fast, full, ev, a.envs, a.seed + 1000 * k, a.p_full, a.opp_frac, a.threads)
        p = os.path.join(a.out, f"shard_{k:03d}")
        np.savez_compressed(p + ".tmp.npz", **d)
        os.replace(p + ".tmp.npz", p + ".npz")
        info["secs"] = round(time.time() - t0)
        with open(p + ".json", "w") as f:
            json.dump(info, f)
        print(f"shard {k}: {info}", flush=True)
        k += 1


def load_rows(dirs: list[str], lam: float, tau: float) -> dict:
    parts = []
    for dr in dirs:
        for p in sorted(glob.glob(os.path.join(dr, "shard_*.npz"))):
            d = dict(np.load(p))
            d["game"] = d["game"].astype(np.int64) + (len(parts) + 1) * 1_000_000
            parts.append(d)
    d = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
    m = d["mask"]
    qc = DI.completed_q(d["q"].astype(np.float64), d["visits"], d["logits"].astype(np.float32), m, d["root"])
    d["pi"] = DI.soft_targets(d["logits"].astype(np.float32), qc, m, tau).astype(np.float16)
    d["g"] = AZ.td_targets(d["root"], (d["z"] + 1) / 2, d["decider"], d["game"], d["ply"], lam).astype(np.float32)
    return d


def train(a) -> None:
    d = load_rows(a.data, a.lam, a.tau)
    gk = d["game"]
    hold = (gk % 20) == 0
    net = H.load(a.model)
    obs, mask = torch.from_numpy(d["obs"]), torch.from_numpy(d["mask"])
    pi, g = torch.from_numpy(d["pi"]), torch.from_numpy(d["g"])
    tr, ho = np.flatnonzero(~hold), np.flatnonzero(hold)

    def holdout() -> str:
        net.eval()
        agree = ce = vl = 0.0
        with torch.no_grad():
            for b in range(0, len(ho), 4096):
                j = torch.from_numpy(ho[b : b + 4096])
                lg, v = H.forward(net, obs[j].to(DEV).float(), mask[j].to(DEV))
                t = pi[j].to(DEV).float()
                agree += (lg.argmax(-1) == t.argmax(-1)).float().sum().item()
                ce += -(t * torch.log_softmax(lg, -1).clamp(min=-30)).sum().item()
                vl += ((v - g[j].to(DEV)) ** 2).sum().item()
        net.train()
        return f"agree {agree / len(ho):.3f} ce {ce / len(ho):.4f} vse {vl / len(ho):.4f}"

    print(f"train {len(tr)} rows, holdout {len(ho)}; before {holdout()}", flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    scaler = torch.amp.GradScaler(DEV.type, enabled=DEV.type == "cuda")
    rng = np.random.default_rng(a.seed)
    steps, s, tot = int(a.epochs * len(tr) / a.batch), 0, np.zeros(2)
    net.train()
    while s < steps:
        perm = rng.permutation(tr)
        for b0 in range(0, len(perm) - a.batch + 1, a.batch):
            if s >= steps:
                break
            j = torch.from_numpy(perm[b0 : b0 + a.batch])
            o, m, t, z = obs[j].to(DEV).float(), mask[j].to(DEV), pi[j].to(DEV).float(), g[j].to(DEV)
            for pg in opt.param_groups:
                pg["lr"] = a.lr * min(1.0, (s + 1) / 200)
            lg, v = H.forward(net, o, m)
            pl = -(t * torch.log_softmax(lg, -1).clamp(min=-30)).sum(-1).mean()
            vl = ((v - z) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(pl + a.value_coef * vl).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tot += [pl.item(), vl.item()]
            s += 1
            if s % 1000 == 0 or s == steps:
                print(f"step {s}/{steps} pol {tot[0] / 1000:.4f} val {tot[1] / 1000:.4f}", flush=True)
                tot[:] = 0
    print(f"after {holdout()}", flush=True)
    net.eval()
    H.save(net, a.out, {"azloop": {k: v for k, v in vars(a).items() if k != "func"}})


def run(cmd: list[str], log: str) -> None:
    with open(log, "a") as f:
        f.write(f"$ {' '.join(cmd)}\n")
        f.flush()
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)


def evaluate(a) -> None:
    net = H.load(a.model).eval().to(DEV)
    r = H.evaluate(net, "jv", a.games, a.seed, H._JVNet().eval(), threads=a.threads)
    r = {k: int(v) if k in ("n", "draws") else float(v) for k, v in r.items()}
    print(a.model, "vs jv", H.fmt(r), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(r, f)


def loop(a) -> None:
    os.makedirs(a.dir, exist_ok=True)
    py = [sys.executable, "-m", "catan1v1.rl.azloop"]
    log = os.path.join(a.dir, "loop.log")
    sp = os.path.join(a.dir, "state.json")
    st = json.load(open(sp)) if os.path.exists(sp) else {"rounds": {}}

    def save_state():
        with open(sp + ".tmp", "w") as f:
            json.dump(st, f, indent=1)
        os.replace(sp + ".tmp", sp)

    def score(model: str, tag: str) -> float:
        out = os.path.join(a.dir, f"eval_{tag}.json")
        if not os.path.exists(out):
            run(py + ["eval", "--model", model, "--games", str(a.eval_games), "--threads", str(a.threads),
                      "--out", out], log)  # fmt: skip
        return json.load(open(out))["rate"]

    init = a.init
    if a.student:
        d, blocks = map(int, a.student.split(","))
        init = os.path.join(a.dir, "student.pt")
        if not os.path.exists(init):
            ck = torch.load(a.init, map_location="cpu", weights_only=False)["cfg"]
            attn = ",".join(map(str, ck.get("attn") or ()))
            run([sys.executable, "-m", "catan1v1.rl.hexzero", "bc", "--teacher", a.init, "--d", str(d),
                 "--blocks", str(blocks), "--attn", attn, "--out", os.path.join(a.dir, "student_bc.pt"),
                 "--hours", "100", "--updates", str(a.distill_updates), "--eval-every", "1000000",
                 "--threads", str(a.threads), "--log", os.path.join(a.dir, "student_bc.log")], log)  # fmt: skip
            os.replace(os.path.join(a.dir, "student_bc.pt"), init)
    if "best" not in st:
        st.update(best=init, best_rate=score(init, "r0"), cur=init)
        save_state()
        print(f"start {init}: {100 * st['best_rate']:.1f}% vs jv", flush=True)
    for r in range(1, a.rounds + 1):
        key = str(r)
        if key in st["rounds"]:
            continue
        cur, out = st["cur"], os.path.join(a.dir, f"r{r}.pt")
        data = os.path.join(a.dir, f"r{r}")
        run(py + ["gen", "--model", cur, "--out", data, "--games", str(a.games), "--envs", str(a.envs),
                  "--sims", str(a.sims), "--fast", str(a.fast), "--p-full", str(a.p_full),
                  "--opp-frac", str(a.opp_frac), "--seed", str(1000003 * r),
                  "--threads", str(a.threads)], log)  # fmt: skip
        if not os.path.exists(out):
            dirs = [os.path.join(a.dir, f"r{i}") for i in range(max(1, r - a.window + 1), r + 1)]
            run(py + ["train", "--model", cur, "--out", out + ".part", "--lr", str(a.lr), "--epochs", str(a.epochs),
                      "--data", *dirs], log)  # fmt: skip
            os.replace(out + ".part", out)
        rate = score(out, f"r{r}")
        kept = rate >= st["best_rate"] - a.rollback
        if rate > st["best_rate"]:
            shutil.copyfile(out, os.path.join(a.dir, "best.pt"))
            st.update(best=os.path.join(a.dir, "best.pt"), best_rate=rate, best_round=r)
        st["cur"] = out if kept else st["best"]
        st["rounds"][key] = {"rate": rate, "kept": kept, "trained_from": cur}
        save_state()
        print(f"round {r}: {100 * rate:.1f}% vs jv, best {100 * st['best_rate']:.1f}%"
              f"{'' if kept else ' (rolled back)'}", flush=True)  # fmt: skip


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m catan1v1.rl.azloop")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def gen_args(p, model=True):
        if model:
            p.add_argument("--model", required=True)
        p.add_argument("--games", type=int, default=3072)
        p.add_argument("--envs", type=int, default=512)
        p.add_argument("--sims", type=int, default=512, help="full search")
        p.add_argument("--fast", type=int, default=64, help="cheap search for unrecorded moves")
        p.add_argument("--p-full", type=float, default=0.25)
        p.add_argument("--opp-frac", type=float, default=0.25, help="games with jvstokes's raw net in one seat")
        p.add_argument("--threads", type=int, default=8, help="game-engine and search threads")

    g = sub.add_parser("gen")
    gen_args(g)
    g.add_argument("--out", required=True)
    g.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("train")
    t.add_argument("--model", required=True)
    t.add_argument("--data", nargs="+", required=True)
    t.add_argument("--out", required=True)
    l_ = sub.add_parser("loop")
    l_.add_argument("--init", required=True)
    l_.add_argument("--dir", required=True)
    l_.add_argument("--rounds", type=int, default=6)
    l_.add_argument("--window", type=int, default=2)
    gen_args(l_, model=False)
    l_.add_argument("--eval-games", type=int, default=2000)
    l_.add_argument("--rollback", type=float, default=0.03, help="discard a round scoring this far below the best")
    l_.add_argument("--student", default="", help="D,BLOCKS: first distil --init into a bigger net (hexL: 96,8)")
    l_.add_argument("--distill-updates", type=int, default=150, help="distillation updates (~65k positions each)")
    v = sub.add_parser("eval")
    v.add_argument("--model", required=True)
    v.add_argument("--games", type=int, default=2000)
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--threads", type=int, default=8)
    v.add_argument("--out", default="")
    for p in (t, l_):
        p.add_argument("--epochs", type=float, default=2.0)
        p.add_argument("--lr", type=float, default=3e-5)
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--tau", type=float, default=0.04)
    t.add_argument("--lam", type=float, default=0.97)
    t.add_argument("--value-coef", type=float, default=0.5)
    t.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    {"gen": gen, "train": train, "loop": loop, "eval": evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
