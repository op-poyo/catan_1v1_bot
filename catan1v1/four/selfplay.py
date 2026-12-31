"""Fast self-play and arenas on the C++ engine: many games at once, the net called in GPU batches.

Same records as ``train.gen_game`` (features, mask, search policy, each seat's result with the mover first).
"""

from __future__ import annotations

import math
import random

import numpy as np
import torch

from . import bots as B
from . import fast as X
from .net import Net4


def _v89w(seed: int):
    from .teacher import V89W

    return V89W()


OUTSIDE = {"random": B.RandomBot, "heuristic": B.HeuristicBot, "v89w": _v89w}


def evaluator(net: Net4, device: str):
    net = net.to(device).eval()

    @torch.no_grad()
    def ev(obs: np.ndarray, masks: np.ndarray):
        lg, v = net(torch.from_numpy(obs).to(device))
        lg = lg.masked_fill(~torch.from_numpy(masks).to(device), -1e9)
        return lg.softmax(-1).float().cpu().numpy(), v.softmax(-1).float().cpu().numpy()

    return ev


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _outside(spec: str, seed: int, dev: str):
    if spec.startswith("net:"):
        return ("net", evaluator(Net4.load(spec[4:]), dev))
    return ("bot", OUTSIDE[spec](seed))


def _pick(visits: np.ndarray, explore: bool, rng: np.random.Generator) -> int:
    if explore:
        return int(rng.choice(len(visits), p=visits / visits.sum()))
    return int(np.argmax(visits))


def gen(net_path: str, games: int, sims: int, envs: int = 256, seed: int = 0, opp: str = "", opp_frac: float = 0.0,
        temp_turns: int = 30, dev: str | None = None, log=None) -> dict:  # fmt: skip
    dev = dev or device()
    ev = evaluator(Net4.load(net_path), dev)
    rng, prng = np.random.default_rng(seed), random.Random(seed)
    envs = min(envs, games)
    env = X.Envs(X.new_states(envs, seed), seed)
    pool = X.Pool(envs)
    out_bots = [None] * envs

    def deal(i: int) -> None:
        bots = {}
        if opp and prng.random() < opp_frac:
            bots[prng.randrange(4)] = _outside(opp, prng.randrange(1 << 30), dev)
        out_bots[i] = bots

    for i in range(envs):
        deal(i)
    traj: list[list] = [[] for _ in range(envs)]
    rows: dict[str, list] = {"obs": [], "mask": [], "pi": [], "z": []}
    done = started = envs
    finished = 0
    k = 0
    while finished < games:
        k += 1
        acts = env.masks.argmax(1).astype(np.int32)
        dec, nleg, turn = env.decision, env.info[:, 4], env.info[:, 3]
        live = ~env.over
        search = []
        for i in np.flatnonzero(live & (nleg > 1)):
            who = out_bots[i].get(int(dec[i]))
            if who is None:
                search.append(int(i))
            elif who[0] == "net":
                p, _ = who[1](env.obs[i : i + 1], env.masks[i : i + 1].astype(bool))
                acts[i] = int(np.argmax(p[0]))
            else:
                acts[i] = who[1].act(X.unpack(env.st[i], seed=int(rng.integers(1 << 30))))
        if search:
            res = pool.run(env.st, search, sims, ev, seed=int(rng.integers(1 << 40)))
            for i, r in zip(search, res):
                vis = r["visits"].astype(np.float64)
                traj[i].append((env.obs[i].copy(), env.masks[i].astype(bool), (vis / vis.sum()).astype(np.float32),
                                int(dec[i])))  # fmt: skip
                acts[i] = _pick(vis, turn[i] < temp_turns, rng)
        for i in np.flatnonzero(env.over):
            res4 = env.result[i]
            n = int(X.fields(env.st[i])["n"][0])
            for obs, m, pi, s in traj[i]:
                rows["obs"].append(obs)
                rows["mask"].append(m)
                rows["pi"].append(pi)
                rows["z"].append(np.array([res4[(s + j) % n] if j < n else 0 for j in range(4)], np.float32))
            traj[i] = []
            finished += 1
            if started < games:
                env.st[i] = X.new_states(1, seed * 7919 + started)[0]
                deal(i)
                started += 1
            else:
                env.st[i] = env.st[i]  # stays over; ignored from now on
        env.refresh()
        live = ~env.over
        if not live.any():
            break
        acts[~live] = 0
        stepping = live.copy()
        if stepping.any():
            st = env.st.copy()
            env.step(acts)
            env.st[~stepping] = st[~stepping]
            env.refresh()
        if log and k % 200 == 0:
            log(f"  {finished}/{games} games, {len(rows['pi'])} rows")
    del done
    return {k_: np.stack(v) if v else np.zeros((0,)) for k_, v in rows.items()}


def arena(spec: str, opp: str, boards: int, sims: int = 0, seed: int = 10**6, dev: str | None = None) -> dict:
    """Our net in one seat and ``opp`` in the other three, each board played once from every seat."""
    return arena_net(Net4.load(spec), opp, boards, sims, seed, dev)


def arena_net(net: Net4, opp: str, boards: int, sims: int = 0, seed: int = 10**6, dev: str | None = None) -> dict:
    dev = dev or device()
    me_ev = evaluator(net, dev)
    kind = _outside(opp, seed, dev)
    states = np.repeat(X.new_states(boards, seed), 4, 0)
    env = X.Envs(states, seed)
    seat = np.tile(np.arange(4), boards)
    pool = X.Pool(len(states)) if sims else None
    for _ in range(20000):
        live = ~env.over
        if not live.any():
            break
        acts = env.masks.argmax(1).astype(np.int32)
        dec, nleg = env.decision, env.info[:, 4]
        mine = np.flatnonzero(live & (nleg > 1) & (dec == seat))
        theirs = np.flatnonzero(live & (nleg > 1) & (dec != seat))
        if len(mine):
            if sims:
                for i, r in zip(mine, pool.run(env.st, mine, sims, me_ev, seed=int(env.rng.integers(1 << 40)))):
                    acts[i] = int(np.argmax(r["visits"]))
            else:
                p, _ = me_ev(env.obs[mine], env.masks[mine].astype(bool))
                acts[mine] = p.argmax(1)
        if len(theirs):
            if kind[0] == "net":
                p, _ = kind[1](env.obs[theirs], env.masks[theirs].astype(bool))
                acts[theirs] = p.argmax(1)
            else:
                for i in theirs:
                    acts[i] = kind[1].act(X.unpack(env.st[i], seed=int(i)))
        st = env.st.copy()
        env.step(acts)
        env.st[~live] = st[~live]
        env.refresh()
    r = env.result[np.arange(len(seat)), seat].astype(np.float64)
    m, se = float(r.mean()), float(r.std(ddof=1) / math.sqrt(len(r)))
    return {"vs": opp, "games": len(r), "score": round(m, 4), "ci": [round(m - 1.96 * se, 4), round(m + 1.96 * se, 4)],
            "unfinished": int((env.info[:, 2] < 0).sum())}  # fmt: skip
