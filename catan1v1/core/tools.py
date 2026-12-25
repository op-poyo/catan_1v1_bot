"""Training and analysis helpers on our engine: completed-Q targets, lambda returns, chance-luck tracking,
net-only rollouts and small state utilities."""

from __future__ import annotations

import math
import time

import numpy as np

from . import engine as E
from .search import bucket

_OFF = {}
_o = 0
for _name, _n in E.STATE_FIELDS:
    _OFF[_name] = _o
    _o += _n
DECISION, TURN = _OFF["decision"], _OFF["turn"]
LUCK_KINDS = ("roll", "dev", "steal")


def deciders(states: np.ndarray) -> np.ndarray:
    return np.asarray(states, np.int32)[:, DECISION].copy()


def game_from_state(state, config: E.Config | None = None) -> E.Game:
    g = E.Game(seed=0, config=config)
    g.set_flat(np.asarray(state, np.int32)) if not isinstance(state, dict) else g.set_state(state)
    return g


def phases_from_masks(masks: np.ndarray) -> np.ndarray:
    """Decision phase read off legal masks: 0 placement, 2 roll, 3 main turn, 4 discard, 5 robber, -1 other."""
    m = np.asarray(masks).astype(bool)
    out = np.full(len(m), -1, np.int8)
    for phase, cols in ((0, slice(E.A_SETTLE, E.A_CITY)), (5, slice(E.A_ROBBER, E.A_BUYDEV)),
                        (4, slice(E.A_DISCARD, None)), (3, E.A_END), (2, E.A_ROLL)):  # fmt: skip
        hit = m[:, cols]
        out[hit.any(1) if hit.ndim == 2 else hit] = phase
    return out


def net_forward(evaluator, obs: np.ndarray, chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    obs = np.asarray(obs, np.float32)
    logits, values = np.empty((len(obs), E.NUM_ACTIONS), np.float32), np.empty(len(obs), np.float32)
    for s in range(0, len(obs), chunk):
        part = obs[s : s + chunk]
        buf = np.zeros((bucket(len(part)), obs.shape[1]), np.float32)
        buf[: len(part)] = part
        lg, v = evaluator(buf, None, len(part))
        logits[s : s + len(part)], values[s : s + len(part)] = lg[: len(part)], v[: len(part)]
    return logits, values


def _masked_softmax(logits: np.ndarray, m: np.ndarray) -> np.ndarray:
    z = np.where(m, np.asarray(logits, np.float64), -np.inf)
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def completed_q(q, visits, prior_logits, mask, root_value) -> np.ndarray:
    """Search Q for visited moves; unvisited legal moves get the prior-weighted mix of the root value and the
    visited Qs (Gumbel MuZero's v_mix). NaN on illegal moves."""
    m = np.asarray(mask).astype(bool)
    n = np.where(m, np.asarray(visits), 0)
    seen = n > 0
    qv = np.where(seen, np.asarray(q, np.float64), 0.0)
    prior = _masked_softmax(prior_logits, m)
    seen_p = (prior * seen).sum(1)
    v = np.asarray(root_value, np.float64)
    weighted = np.divide((prior * qv * seen).sum(1), seen_p, out=np.zeros_like(v), where=seen_p > 0)
    v_mix = np.where(seen_p > 0, (v + n.sum(1) * weighted) / (n.sum(1) + 1), v)
    out = np.where(seen, qv, v_mix[:, None])
    out[~m] = np.nan
    return out


def soft_targets(logits, qc, mask, tau: float) -> np.ndarray:
    """Policy target softmax(logits + Q / tau) over legal moves (tau 0: uniform over the best Q; inf: the prior)."""
    if tau < 0:
        raise ValueError("tau must be >= 0")
    m = np.asarray(mask).astype(bool)
    q = np.where(m, np.asarray(qc, np.float64), 0.0)
    if not np.isfinite(q).all():
        raise ValueError("completed Q must be finite on legal moves")
    if tau == 0:
        best = m & (q >= np.where(m, q, -np.inf).max(1, keepdims=True) - 1e-12)
        return best / best.sum(1, keepdims=True)
    z = np.asarray(logits, np.float64) + (0.0 if math.isinf(tau) else q / tau)
    return _masked_softmax(z, m)


def lambda_returns(values, z, decider, game, ply, lam: float, luck=None) -> np.ndarray:
    """TD(lambda) value targets per row, each from its decider's view: rows of one game are walked back from its
    end, blending the search value ``values`` with the later return; ``z`` is the final result (decider's view).
    ``luck`` (seat 0's view, until the game's next row) is taken off the later return."""
    values, z, dec = np.asarray(values, np.float64), np.asarray(z, np.float64), np.asarray(decider)
    lk = np.zeros(len(values)) if luck is None else np.asarray(luck, np.float64)
    out = np.empty(len(values))
    order = np.lexsort((np.asarray(ply), np.asarray(game)))
    gs = np.asarray(game)[order]
    for rows in np.split(order, np.flatnonzero(gs[1:] != gs[:-1]) + 1) if len(order) else []:
        ret, weight, seat = 0.0, 1.0, dec[rows[-1]]
        for i in rows[::-1]:
            if dec[i] != seat:
                ret, seat = -ret, dec[i]
            ret = (1 - lam) * values[i] + lam * (ret - (lk[i] if seat == 0 else -lk[i]))
            weight *= lam
            out[i] = ret + weight * z[i]
    return out


def rollouts(evaluator, states: np.ndarray, n: int, *, num_envs: int = 2048, seed: int = 0, threads: int = 8,
             config: E.Config | None = None, observers=None, horizon: int | None = None, first=None,
             log=None) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Plays each state ``n`` times with the raw net (greedy) for both seats. Returns per state the sum of wins
    and of squared values, from the state's decider's view; games cut at ``horizon`` turns score the net's value.
    ``first``: a move to play first in each state's rollouts."""
    states = np.ascontiguousarray(states, np.int32)
    dec = deciders(states)
    seen_by = dec if observers is None else np.asarray(observers, np.int32)
    stop = states[:, TURN].astype(np.int64) + (horizon if horizon is not None else 1 << 40)
    total = len(states) * n
    wins, sq, count = np.zeros(len(states)), np.zeros(len(states)), np.zeros(len(states), np.int64)
    m = max(1, min(num_envs, total))
    env = E.VecEnv(m, seed=seed, threads=threads, config=config or E.Config())
    env.reset()
    job = np.full(m, -1, np.int64)
    opening = np.full(m, -1, np.int64)

    def start(envs, jobs):
        job[envs] = jobs
        k = jobs // n
        env.set_states(envs, states[k], (np.uint64(seed) << np.uint64(32)) + jobs.astype(np.uint64), seen_by[k])
        if first is not None:
            opening[envs] = np.asarray(first, np.int64)[k]

    start(np.arange(m), np.arange(m))
    nxt, live = m, np.ones(m, bool)
    t0 = last = time.perf_counter()
    while live.any():
        acts = env.mask.argmax(1).astype(np.int32)
        forced = live & (opening >= 0)
        idx = np.flatnonzero(live & ~forced)
        if len(idx):
            logits, _ = net_forward(evaluator, env.obs[idx])
            acts[idx] = np.where(env.mask[idx].astype(bool), logits, -np.inf).argmax(1)
        if forced.any():
            f = np.flatnonzero(forced)
            assert env.mask[f, opening[f]].all(), "a rollout's first move is illegal"
            acts[f], opening[f] = opening[f], -1
        _, _, _, done, info = env.step(acts)
        fin = np.flatnonzero(done.astype(bool) & live)
        if len(fin):
            k = job[fin] // n
            np.add.at(wins, k, (info[fin, 0] == dec[k]).astype(float))
            np.add.at(sq, k, 1.0)
            np.add.at(count, k, 1)
        cut = np.flatnonzero(live & ~done.astype(bool) & (env.turn >= stop[job // n]))
        if len(cut):
            k = job[cut] // n
            _, v = net_forward(evaluator, env.obs[cut])
            v = np.where(env.player[cut] == dec[k], v, -v).astype(float)
            np.add.at(wins, k, (v + 1) / 2)
            np.add.at(sq, k, v * v)
            np.add.at(count, k, 1)
            fin = np.concatenate([fin, cut])
        if len(fin):
            take = min(len(fin), total - nxt)
            if take:
                start(fin[:take], np.arange(nxt, nxt + take))
                nxt += take
            live[fin[take:]] = False
        if log and time.perf_counter() - last > 30:
            last = time.perf_counter()
            log(f"  rollouts: {int(count.sum())}/{total} [{last - t0:.0f}s]")
    env.close()
    assert (count == n).all()
    return wins, sq


def after_states(states, actions, config: E.Config | None = None) -> tuple[np.ndarray, np.ndarray]:
    out = np.zeros((len(states), E.STATE_SIZE), np.int32)
    for j, (s, a) in enumerate(zip(states, actions)):
        g = game_from_state(s, config)
        g.apply(int(a))
        g.auto_forced()
        out[j] = g.flat()
    return out, deciders(states)


def mover_values(evaluator, states, actions, n: int, *, seed: int, num_envs: int = 2048, threads: int = 8,
                 config: E.Config | None = None, horizon: int | None = None) -> np.ndarray:  # fmt: skip
    """Value in [-1, 1] of playing ``actions[j]`` in ``states[j]``, for the player making it, from ``n`` rollouts."""
    nxt, movers = after_states(states, actions, config)
    wins, _ = rollouts(evaluator, nxt, n, num_envs=num_envs, seed=seed, threads=threads, config=config,
                       observers=movers, horizon=horizon)  # fmt: skip
    v = 2 * wins / n - 1
    return np.where(deciders(nxt) == movers, v, -v)


def chance_kind(a: int) -> int:
    if a == E.A_ROLL:
        return 0
    if a == E.A_BUYDEV:
        return 1
    return 2 if E.A_ROBBER <= a < E.A_BUYDEV else -1


class LuckTracker:
    """Luck of each dice roll, dev-card draw and robber steal in a ``VecEnv``: the net's value (seat ``ref``'s view)
    of the outcome that happened minus the probability-weighted mean over all outcomes.

    Call ``before(actions, idx)`` just before ``env.step(actions)`` and ``after(done)`` right after it. The env
    needs ``Config(auto_forced=0)`` so forced rolls are steps of their own."""

    def __init__(self, evaluator, env: E.VecEnv, ref: int = 0):
        assert env.config.auto_forced == 0, "LuckTracker needs Config(auto_forced=0)"
        self.ev, self.env, self.ref = evaluator, env, int(ref)
        self.pending: dict[int, dict] = {}
        self.stats = {k: {"n": 0, "sum": 0.0, "sq": 0.0, "var": 0.0} for k in LUCK_KINDS}
        self.unmatched = self.rows = 0

    def before(self, actions: np.ndarray, idx=None) -> None:
        actions = np.asarray(actions)
        envs = np.arange(len(actions)) if idx is None else np.asarray(idx)
        events, obs = [], []
        for e in envs:
            kind = chance_kind(int(actions[e]))
            if kind < 0:
                continue
            g = game_from_state(self.env.get_flat_states([e])[0], self.env.config)
            codes, probs = g.chance_outcomes(int(actions[e]))
            if len(codes) < 2:
                continue
            ev = {"env": int(e), "kind": kind, "p": np.asarray(probs, np.float64), "states": [], "f": [], "net": []}
            for c in codes:
                h = g.clone()
                h.apply_outcome(int(actions[e]), int(c))
                ev["states"].append(h.flat())
                if h.over:
                    w = h.winner
                    ev["f"].append(0.0 if w < 0 else (1.0 if w == self.ref else -1.0))
                    ev["net"].append(0.0)
                else:
                    ev["f"].append(1.0 if h.decision == self.ref else -1.0)  # sign, times the net's value below
                    ev["net"].append(1.0)
                    obs.append(h.obs(h.decision))
            events.append(ev)
        if not events:
            return
        v = iter(net_forward(self.ev, np.stack(obs))[1].astype(np.float64)) if obs else iter(())
        self.rows += len(obs)
        for ev in events:
            f = np.array([s * next(v) if net else s for s, net in zip(ev["f"], ev["net"])])
            mean = float(ev["p"] @ f)
            ev.update(f=f, mean=mean, var=float(ev["p"] @ (f - mean) ** 2), states=np.stack(ev["states"]),
                      over=~np.array(ev["net"], bool))  # fmt: skip
            self.pending[ev["env"]] = ev

    def after(self, done: np.ndarray) -> np.ndarray:
        luck = np.zeros(self.env.num_envs)
        for e, ev in self.pending.items():
            if done[e]:
                if ev["over"].all():
                    continue
                hit = np.flatnonzero(ev["over"])
            else:
                hit = np.flatnonzero(~ev["over"] & (ev["states"] == self.env.get_flat_states([e])[0]).all(1))
            if len(hit) != 1:
                self.unmatched += 1
                continue
            x = float(ev["f"][hit[0]] - ev["mean"])
            luck[e] = x
            st = self.stats[LUCK_KINDS[ev["kind"]]]
            st["n"] += 1
            st["sum"] += x
            st["sq"] += x * x
            st["var"] += ev["var"]
        self.pending = {}
        return luck

    def summary(self) -> dict:
        total = sum(s["var"] for s in self.stats.values())
        out = {}
        for k, s in self.stats.items():
            z = s["sum"] / math.sqrt(s["var"]) if s["var"] > 0 else 0.0
            share = s["var"] / total if total else 0.0
            out[k] = {"n": s["n"], "mean": s["sum"] / max(s["n"], 1), "z": z, "share": share}
        out["unmatched"] = self.unmatched
        return out
