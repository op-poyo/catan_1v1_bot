"""Whole-turn planning: after the roll, search the mover's own build/trade sequences to the end of the turn.

Every move in the plan is deterministic (settlement, city, road, bank trade, end turn), so the tree is a plain
max over lines, and every line ends the turn: it is worth minus the net's value for the opponent at their roll,
or 1 if it wins. All lines are scored at the same kind of position, because the net's value moves by about
0.11 on average across a single certain end-turn move (net_a4, 46k positions), more than most moves differ by.
The first move of the best line is played. When the net's own top move has a random or hidden outcome (dev
cards, knight) it is played as is, and moves outside the main phase come from ``base``.

  plan[:depth=6,k=6,beam=24,pmin=0.01,prior=0.0,margin=0.0,rolls=0,playouts=0,turns=4,po_margin=0.0,base=plain]
"""

from __future__ import annotations

import numpy as np
import torch

from ..core import engine as E
from . import hexzero as H

DEV = H.DEV
MAIN = E.PHASES.index("main")


def _fixed(a: np.ndarray) -> np.ndarray:
    """Moves whose result is known in advance."""
    return (a < E.A_ROBBER) | ((a >= E.A_TRADE) & (a < E.A_KNIGHT)) | (a == E.A_END)


class TurnPlanner:
    def __init__(self, net, depth: int = 6, k: int = 6, beam: int = 24, pmin: float = 0.01, prior: float = 0.0,
                 margin: float = 0.0, rolls: int = 0, playouts: int = 0, turns: int = 4, po_margin: float = 0.0,
                 po_steps: int = 120, slots: int = 8192):  # fmt: skip
        self.net, self.depth, self.k, self.beam, self.pmin = net.eval(), depth, k, beam, pmin
        self.prior, self.margin, self.rolls, self.slots = prior, margin, rolls, slots
        self.playouts, self.turns, self.po_margin, self.po_steps = playouts, turns, po_margin, po_steps
        self.env = None
        self.stats = {"roots": 0, "nodes": 0, "changed": 0}

    @torch.no_grad()
    def _eval(self, obs, mask):
        o = torch.from_numpy(np.ascontiguousarray(obs)).to(DEV)
        m = torch.from_numpy(np.ascontiguousarray(mask)).to(DEV).bool()
        lg, v = H.forward(self.net, o, m)
        return torch.log_softmax(lg, -1).cpu().numpy(), v.cpu().numpy()

    def _load(self, states):
        n = len(states)
        self.env.set_states(np.arange(n), states, np.arange(1, n + 1, dtype=np.uint64))
        return self.env.obs[:n], self.env.mask[:n], self.env.player[:n].copy()

    def _rolled(self, leaves, best, me):
        """Score each finished line by the net's value after the opponent's roll, averaged over ``rolls`` dice
        seeds shared by all lines."""
        n, k = len(leaves), self.rolls
        lr = np.array([r for r, _, _ in leaves])
        la = np.array([a for _, a, _ in leaves])
        st = np.repeat(np.stack([s for *_, s in leaves]), k, 0)
        tot = np.zeros(n * k, np.float32)
        for s0 in range(0, n * k, self.slots):
            part = st[s0 : s0 + self.slots]
            m = len(part)
            seeds = (np.arange(s0, s0 + m) % k + 1).astype(np.uint64) * np.uint64(7919)
            self.env.set_states(np.arange(m), part, seeds)
            full = self.env.mask.argmax(1).astype(np.int32)
            full[:m] = np.where(self.env.mask[:m, E.A_ROLL] > 0, E.A_ROLL, full[:m])
            obs, mask, player, done, info = self.env.step(full)
            _, v = self._eval(obs[:m], mask[:m])
            mine = me[lr[np.arange(s0, s0 + m) // k]]
            val = np.where(player[:m] == mine, v, -v)
            over = done[:m] > 0
            val[over] = np.where(info[:m, 0][over] == mine[over], 1.0, -1.0)
            tot[s0 : s0 + m] = val
            self.stats["nodes"] += m
        np.maximum.at(best, (lr, la), tot.reshape(n, k).mean(1))

    def __call__(self, env: E.VecEnv, idx: np.ndarray) -> np.ndarray:
        """Best first move for each game in ``idx`` (all in the main phase)."""
        if self.env is None:
            self.env = E.VecEnv(self.slots, seed=7, threads=8, config=env.config)
            self.env.reset()
        out = np.zeros(len(idx), np.int32)
        step = max(1, self.slots // max(self.beam * self.k, 2 * self.playouts))
        for s in range(0, len(idx), step):
            out[s : s + step] = self._plan(env.get_flat_states(idx[s : s + step]))
        return out

    def _plan(self, states: np.ndarray) -> np.ndarray:
        R = len(states)
        states0 = states
        best = np.full((R, E.NUM_ACTIONS), -np.inf, np.float32)  # value of the best line found under each first move
        root = np.arange(R)
        first = np.full(R, -1)
        score = np.zeros(R, np.float32)  # log-probability of the line so far
        ended = np.zeros(R, bool)  # the line's last move ended the turn
        me = None
        root_lp = None
        leaves: list = []
        for d in range(self.depth + 1):
            obs, mask, player = self._load(states)
            lp, v = self._eval(obs, mask)
            self.stats["nodes"] += len(states)
            if d == 0:
                me, root_lp = player.copy(), lp.copy()
            # lines that ended the turn: the opponent's value at their roll, from our side
            for i in np.flatnonzero(ended):
                r, a = root[i], first[i]
                if self.rolls:
                    leaves.append((r, a, states[i]))
                else:
                    best[r, a] = max(best[r, a], -v[i] if player[i] != me[r] else v[i])
            open_ = np.flatnonzero(~ended)
            pr, pa, ps, pstate = [], [], [], []
            for i in open_:
                r = root[i]
                order = np.argsort(-lp[i])[: self.k]
                order = order[(mask[i, order] > 0) & (lp[i, order] >= np.log(self.pmin))]
                if mask[i, E.A_END] and E.A_END not in order:
                    order = np.append(order, E.A_END)
                if d >= self.depth - 1:
                    order = order[order == E.A_END]  # out of depth: the line ends the turn here
                for a in order[_fixed(order)]:
                    pr.append(r)
                    pa.append(first[i] if d else a)
                    ps.append(score[i] + lp[i, a])
                    pstate.append((i, a))
            if not pstate:
                break
            par = np.array([i for i, _ in pstate])
            acts = np.array([a for _, a in pstate], np.int32)
            n = len(par)
            self.env.set_states(np.arange(n), states[par], np.arange(1, n + 1, dtype=np.uint64))
            full = np.zeros(self.slots, np.int32)
            full[:n] = acts
            full[n:] = self.env.mask[n:].argmax(1)
            *_, done, info = self.env.step(full)
            pr, pa, ps = np.array(pr), np.array(pa), np.array(ps, np.float32)
            won = done[:n] > 0
            for j in np.flatnonzero(won):
                best[pr[j], pa[j]] = max(best[pr[j], pa[j]], 1.0 if info[j, 0] == me[pr[j]] else -1.0)
            keep = np.flatnonzero(~won)
            nxt = self.env.get_flat_states(keep)
            # one copy of each position per root, then the ``beam`` likeliest lines per root
            seen, sel = set(), []
            for j in keep[np.argsort(-ps[keep], kind="stable")]:
                key = (pr[j], nxt[np.searchsorted(keep, j)].tobytes())
                if key not in seen:
                    seen.add(key)
                    sel.append(j)
            sel = np.array(sel, int)
            if len(sel):
                cnt: dict = {}
                ok = []
                for j in sel:
                    c = cnt.get(pr[j], 0)
                    is_end = acts[j] == E.A_END
                    if is_end or c < self.beam:
                        ok.append(j)
                        cnt[pr[j]] = c + (not is_end)
                sel = np.array(ok, int)
            if not len(sel):
                break
            states = nxt[np.searchsorted(keep, sel)]
            root, first, score, ended = pr[sel], pa[sel], ps[sel], acts[sel] == E.A_END
        if leaves:
            self._rolled(leaves, best, me)
        self.stats["roots"] += R
        self.last_best = best
        net_pick = root_lp.argmax(1)
        val = best + self.prior * np.where(np.isfinite(best), root_lp, 0.0)
        pick = val.argmax(1)
        # keep the net's move unless the plan beats it by ``margin``
        rows = np.arange(R)
        stay = np.isfinite(best[rows, net_pick]) & (val[rows, pick] < val[rows, net_pick] + self.margin)
        stay |= ~np.isfinite(val[rows, pick]) | ~_fixed(net_pick)
        pick = np.where(stay, net_pick, pick)
        if self.playouts:
            ask = np.flatnonzero(pick != net_pick)
            if len(ask):
                cand = np.stack([net_pick[ask], pick[ask]], 1)
                po = self._playouts(states0[ask], me[ask], cand)
                keep = po[:, 1] > po[:, 0] + self.po_margin
                self.stats["asked"] = self.stats.get("asked", 0) + len(ask)
                pick[ask[~keep]] = net_pick[ask[~keep]]
        self.stats["changed"] += int((pick != net_pick).sum())
        return pick.astype(np.int32)

    @torch.no_grad()
    def _playouts(self, states, me, cand):
        """Mean result of ``playouts`` sampled continuations after each candidate first move: both sides follow
        the net for ``turns`` ended turns, then the net's value (or the game's result) counts. The opponent's
        hidden cards are dealt at random per continuation; dice and deals are shared between candidates."""
        R, C = cand.shape
        k = self.playouts
        m = R * C * k
        assert m <= self.slots
        rr = np.repeat(np.arange(R), C * k)
        kk = np.tile(np.arange(k), R * C)
        seeds = ((rr.astype(np.uint64) + np.uint64(1)) * np.uint64(1000003) + kk.astype(np.uint64)) * np.uint64(7919)
        self.env.set_states(np.arange(m), states[rr], seeds, observers=me[rr])
        mine = me[rr]
        obs, mask, player = self.env.obs, self.env.mask, self.env.player
        act = np.repeat(cand.reshape(-1), k).astype(np.int32)
        ok = mask[np.arange(m), act] > 0
        ends = np.zeros(m, int)
        val = np.zeros(m, np.float32)
        live = np.ones(m, bool)
        for t in range(self.po_steps):
            full = self.env.mask.argmax(1).astype(np.int32)
            if t == 0:
                full[:m] = np.where(ok, act, full[:m])
            else:
                o = torch.from_numpy(np.ascontiguousarray(obs[:m])).to(DEV)
                mk = torch.from_numpy(np.ascontiguousarray(mask[:m])).to(DEV).bool()
                lg, v = H.forward(self.net, o, mk)
                v = v.cpu().numpy()
                stop = live & (ends >= self.turns)
                val[stop] = np.where(player[:m][stop] == mine[stop], v[stop], -v[stop])
                live &= ~stop
                if not live.any():
                    break
                full[:m] = torch.distributions.Categorical(logits=lg).sample().int().cpu().numpy()
                self.stats["nodes"] += int(live.sum())
            ends += full[:m] == E.A_END
            obs, mask, player, done, info = self.env.step(full)
            over = live & (done[:m] > 0)
            val[over] = np.where(info[:m, 0][over] == mine[over], 1.0, -1.0)
            live &= ~over
        if live.any():  # out of steps: the value where it stands
            o = torch.from_numpy(np.ascontiguousarray(obs[:m])).to(DEV)
            mk = torch.from_numpy(np.ascontiguousarray(mask[:m])).to(DEV).bool()
            v = H.forward(self.net, o, mk)[1].cpu().numpy()
            val[live] = np.where(player[:m][live] == mine[live], v[live], -v[live])
        return val.reshape(R, C, k).mean(2)


def plan_player(net, n: int, spec: str = "", threads: int = 8):
    from . import jvsearch as J

    kv = dict(x.split("=", 1) for x in spec.split(";" if ";" in spec else ",") if x)
    base_kind = kv.pop("base", "plain").replace("/", ",").replace("@", ":")
    base = J.make_player(base_kind, net, n, threads)
    num = lambda key, d, kind=float: kind(kv.pop(key, d))  # noqa: E731
    tp = TurnPlanner(net, num("depth", 6, int), num("k", 6, int), num("beam", 24, int), num("pmin", 0.01),
                     num("prior", 0.0), num("margin", 0.0), num("rolls", 0, int), num("playouts", 0, int),
                     num("turns", 4, int), num("po_margin", 0.0))  # fmt: skip
    assert not kv, f"unknown plan settings {sorted(kv)}"

    def f(env, obs, mask, idx):
        base.player = f.player
        main = (env.get_flat_states(idx)[:, J.PHASE] == MAIN) & (mask[idx, E.A_END] > 0)
        out = np.zeros(len(idx), np.int32)
        if main.any():
            out[main] = tp(env, idx[main])
        if (~main).any():
            out[~main] = base(env, obs, mask, idx[~main])
        return out

    if hasattr(base, "observe"):
        f.observe = base.observe
    f.tp = tp
    return f
