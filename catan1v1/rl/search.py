"""Batched rollout search on top of a trained policy/value net, over the C engine.

For each root position: take the policy's top ``k`` moves, and for each play ``c`` determinized
continuations (opponent dev cards, deck and dice bag resampled) of ``depth`` decisions with the policy,
then score by the final result or the value net. The move with the best mean score is played.

  python -m catan1v1.rl.search --model models/ppo3b_best.pt --games 400
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from ..fast import vec
from . import gpu

SCRATCH_BASE = 1 << 18


@torch.no_grad()
def _value(net, env, ids, players):
    obs = env.observe_as(ids, players)
    ones = torch.ones((len(ids), vec.NUM_ACTIONS), dtype=torch.bool, device=gpu.DEV)
    with torch.autocast(gpu.DEV.type, dtype=torch.float16, enabled=gpu.DEV.type == "cuda"):
        _, v = net(torch.from_numpy(obs).to(gpu.DEV), ones)
    return v.float().cpu().numpy()


@torch.no_grad()
def search(net, env, roots: np.ndarray, k: int = 8, c: int = 16, depth: int = 40, temp: float = 0.0):
    """Return the chosen action for each root game id (all must be at a decision)."""
    obs, mask, dec = env.observe(roots)
    o = torch.from_numpy(obs).to(gpu.DEV)
    m = torch.from_numpy(mask).to(gpu.DEV)
    with torch.autocast(gpu.DEV.type, dtype=torch.float16, enabled=gpu.DEV.type == "cuda"):
        logits, _ = net(o, m)
    kk = min(k, int(mask.sum(1).max()))
    top = torch.topk(logits, kk, -1)
    cand = top.indices.int().cpu().numpy()  # (B, kk)
    valid = top.values.cpu().numpy() > -1e8
    B = len(roots)
    n = B * kk * c
    nb = B * c
    vec.lib().cv_setup(SCRATCH_BASE + nb + n, int(vec.lib_jv()))
    bases = np.arange(SCRATCH_BASE, SCRATCH_BASE + nb, dtype=np.int32)
    scratch = np.arange(SCRATCH_BASE + nb, SCRATCH_BASE + nb + n, dtype=np.int32)
    # c determinizations per root, each shared by all kk candidates with the same dice (common random numbers)
    env.clone(np.repeat(roots, c), bases, np.repeat(dec, c).astype(np.int32))
    base_of = (np.arange(B)[:, None, None] * c + np.arange(c)[None, None, :]).repeat(kk, 1).reshape(-1)
    seeds = env.rng.integers(0, 2**63, size=nb, dtype=np.uint64)[base_of]
    env.clone(bases[base_of], scratch, None, seeds)
    me = np.repeat(dec, kk * c).astype(np.int32)
    first = np.repeat(cand.reshape(-1), c).astype(np.int32)
    ok = np.repeat(valid.reshape(-1), c)
    score = np.zeros(n, np.float32)
    out = env.step(scratch[ok], first[ok])
    alive = np.zeros(n, bool)
    idx_ok = np.flatnonzero(ok)
    alive[idx_ok] = out == -1
    fin = idx_ok[out >= 0]
    score[fin] = np.where(out[out >= 0] == 2, 0.0, np.where(out[out >= 0] == me[fin], 1.0, -1.0))
    for _ in range(depth):
        live = np.flatnonzero(alive)
        if not len(live):
            break
        ob, mk, _ = env.observe(scratch[live])
        to = torch.from_numpy(ob).to(gpu.DEV)
        tm = torch.from_numpy(mk).to(gpu.DEV)
        with torch.autocast(gpu.DEV.type, dtype=torch.float16, enabled=gpu.DEV.type == "cuda"):
            lg, _ = net(to, tm)
        if temp <= 0:
            a = lg.argmax(-1).int().cpu().numpy()
        else:
            a = torch.distributions.Categorical(logits=lg / temp).sample().int().cpu().numpy()
        r = env.step(scratch[live], a)
        done = live[r >= 0]
        rr = r[r >= 0]
        score[done] = np.where(rr == 2, 0.0, np.where(rr == me[done], 1.0, -1.0))
        alive[done] = False
    live = np.flatnonzero(alive)
    if len(live):
        score[live] = _value(net, env, scratch[live], me[live])
    q = score.reshape(B, kk, c).mean(-1)
    q[~valid] = -9.0
    return cand[np.arange(B), q.argmax(1)]


def search_match(
    net, opp, games: int, k: int, c: int, depth: int, n_env: int = 256, seed: int = 0, temp: float = 0.0
) -> dict:
    """Search player (seat-alternating) against ``opp`` (a ``gpu._decide`` controller)."""
    n_env = min(n_env, games)
    env = vec.VecEnv(n_env, rules=gpu.RULES, jv=True, seed=seed, base=gpu.EVAL_BASE)
    env.reset()
    seat = np.arange(n_env) % 2
    started, wins, draws, done = n_env, 0, 0, 0
    active = np.ones(n_env, bool)
    while active.any():
        ids = env.all[active]
        obs, mask, dec = env.observe(ids)
        mine = dec == seat[active]
        acts = np.empty(len(ids), np.int32)
        if mine.any():
            acts[mine] = search(net, env, ids[mine], k, c, depth, temp)
        if (~mine).any():
            acts[~mine] = gpu._decide(opp, ids[~mine], obs[~mine], mask[~mine], env)
        out = env.step(ids, acts)
        assert (out != -2).all(), "illegal action"
        for j in np.flatnonzero(out >= 0):
            i = ids[j] - gpu.EVAL_BASE
            done += 1
            wins += int(out[j] == seat[i])
            draws += int(out[j] == 2)
            if started < games:
                started += 1
                seat[i] ^= 1
                env.reset(np.array([ids[j]], np.int32))
            else:
                active[i] = False
    lo, hi = gpu.wilson(wins, done)
    return {"games": done, "wins": wins, "draws": draws, "rate": wins / done, "ci": (lo, hi)}


class SearchBot:
    """Single-game ``Bot`` wrapper around :func:`search` (used by the jvstokes bridge)."""

    name = "search"

    def __init__(self, path: str, k: int = 3, c: int = 32, depth: int = 10, slot: int = gpu.EVAL_BASE) -> None:
        self.path, self.k, self.c, self.depth, self.slot = path, k, c, depth, slot
        self.net = self.env = None
        self.mismatches = 0

    def new_game(self, state, seat: int) -> None:
        pass

    def decide(self, state):
        from ..fast import pack_state
        from .action_space import ACTION_INDEX, index_to_action

        acts = state.legal_actions()
        idx = [ACTION_INDEX[a] for a in acts if a in ACTION_INDEX]
        if len(idx) <= 1:
            return index_to_action(idx[0]) if idx else acts[0]
        if self.net is None:
            self.net = gpu.load(self.path).eval()
            self.env = vec.VecEnv(1, rules=gpu.RULES, jv=True, threads=1, base=self.slot)
        traded = getattr(state, "jv_traded_for", None)
        self.env.set_flat(self.slot, pack_state(state), None if traded is None else [int(t) for t in traded])
        _, mask, _ = self.env.observe(self.env.all)
        if sorted(np.flatnonzero(mask[0])) != sorted(idx):
            self.mismatches += 1
        a = int(search(self.net, self.env, self.env.all, self.k, self.c, self.depth)[0])
        return index_to_action(a if a in idx else idx[0])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m catan1v1.rl.search")
    ap.add_argument("--model", required=True)
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--c", type=int, default=16)
    ap.add_argument("--depth", type=int, default=40)
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--temp", type=float, default=0.0, help="rollout temperature (0 = greedy)")
    ap.add_argument("--opp", default="champion", help="champion | net:<path.pt>")
    a = ap.parse_args(argv)
    net = gpu.load(a.model).eval()
    opp = ("heur", gpu.champion_params()) if a.opp == "champion" else ("net", gpu.load(a.opp[4:]).eval(), True)
    r = search_match(net, opp, a.games, a.k, a.c, a.depth, a.envs, temp=a.temp)
    print(f"search(k={a.k}, c={a.c}, depth={a.depth}, temp={a.temp}) {a.model} vs {a.opp}: {gpu.fmt(r)}", flush=True)


if __name__ == "__main__":
    main()
