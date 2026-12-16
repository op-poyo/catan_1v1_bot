"""Batched games refereed by jvstokes's C++ engine, with our nets seeing them through our encoding.

Each game's jvstokes state is converted (vectorised) into our packed C state, so our net gets the same
906-float observation it was trained on; actions are mapped between the 311- and 249-action spaces.
"""

from __future__ import annotations

import numpy as np

from ..fast import vec
from ..rl.action_space import ACTIONS
from . import jvstokes as J
from .jvstokes import E

ARENA_BASE = 1 << 15

_OFF, _o = {}, 0
for _name, _n in E.STATE_FIELDS:
    _OFF[_name] = slice(_o, _o + _n)
    _o += _n

_OURS = [("hex_res", 19), ("hex_num", 19), ("port_edge", 9), ("port_type", 9)]
for _p in range(2):
    _OURS += [(f"p{_p}_{k}", n) for k, n in (("hand", 5), ("dev", 5), ("dev_new", 5), ("knights", 1),
                                              ("roads_left", 1), ("settlements_left", 1), ("cities_left", 1),
                                              ("road_length", 1))]  # fmt: skip
_OURS += [("bank", 5), ("vo", 54), ("vl", 54), ("eo", 72), ("robber", 1), ("ndev", 1), ("deck", 64), ("ndice", 1),
          ("dice", 72), ("phase", 1), ("setup_index", 1), ("current", 1), ("turn", 1), ("dev_played", 1),
          ("trades_proposed", 1), ("has_pending", 1), ("give", 5), ("get", 5), ("free_roads", 1),
          ("return_phase", 1), ("discard_pending", 2), ("lr", 1), ("la", 1), ("winner", 1),
          ("last_setup", 1)]  # fmt: skip
OUR, _o = {}, 0
for _name, _n in _OURS:
    OUR[_name] = slice(_o, _o + _n)
    _o += _n
OUR_FLAT_LEN = _o

RES = np.array(J.RES)
NODE, TILE, EDGE = np.array(J.NODE), np.array(J.TILE), np.array(J.EDGE)
PHASE = np.array([int(J.PHASE[k]) for k in range(8)])
DISCARD = int(J.Phase.DISCARD)


def _action_tables():
    ours_to_jv = np.full(vec.NUM_ACTIONS, -1, np.int64)
    for i, a in enumerate(ACTIONS):
        try:
            ours_to_jv[i] = J.to_jv(a)
        except (ValueError, KeyError):
            pass
    jv_to_ours = np.full(E.NUM_ACTIONS, -1, np.int64)
    ok = ours_to_jv >= 0
    jv_to_ours[ours_to_jv[ok]] = np.flatnonzero(ok)
    return ours_to_jv, jv_to_ours


OURS_TO_JV, JV_TO_OURS = _action_tables()


def convert(S: np.ndarray, ports: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """jvstokes flat states (B, STATE_SIZE) -> (our packed flats (B, FLAT_SIZE), current player's traded_for)."""
    B = len(S)
    f = np.zeros((B, vec.FLAT_SIZE), np.int32)
    g = lambda k: S[:, _OFF[k]]  # noqa: E731
    tr = g("tile_res")
    res = np.where(tr == J.JV_DESERT, -1, RES[np.minimum(tr, 4)])
    hr = np.empty_like(res)
    hr[:, TILE] = res
    f[:, OUR["hex_res"]] = hr
    hn = np.empty_like(res)
    hn[:, TILE] = g("tile_num")
    f[:, OUR["hex_num"]] = hn
    f[:, OUR["port_edge"]] = ports[:, :9]
    f[:, OUR["port_type"]] = ports[:, 9:]
    for p in range(2):
        pre = f"p{p}_"
        f[:, OUR[pre + "hand"]] = g(pre + "res")[:, RES]
        dn = g(pre + "dev_new")
        f[:, OUR[pre + "dev"]] = g(pre + "dev") + dn
        f[:, OUR[pre + "dev_new"]] = dn
        f[:, OUR[pre + "knights"]] = g(pre + "played")[:, :1]
        f[:, OUR[pre + "roads_left"]] = g(pre + "roads_left")
        f[:, OUR[pre + "settlements_left"]] = g(pre + "settlements_left")
        f[:, OUR[pre + "cities_left"]] = g(pre + "cities_left")
        f[:, OUR[pre + "road_length"]] = g(pre + "road_len")
    f[:, OUR["bank"]] = g("bank")[:, RES]
    vo, vl, eo = np.empty((B, 54), np.int32), np.empty((B, 54), np.int32), np.empty((B, 72), np.int32)
    vo[:, NODE], vl[:, NODE], eo[:, EDGE] = g("node_owner"), g("node_level"), g("edge_owner")
    f[:, OUR["vo"]], f[:, OUR["vl"]], f[:, OUR["eo"]] = vo, vl, eo
    f[:, OUR["robber"]] = TILE[g("robber")]
    dn = g("deck_n")[:, 0]
    f[:, OUR["ndev"]] = dn[:, None]
    deck = g("deck").copy()
    deck[np.arange(25)[None, :] >= dn[:, None]] = 0
    f[:, OUR["deck"].start : OUR["deck"].start + 25] = deck
    phase = PHASE[g("phase")[:, 0]]
    f[:, OUR["phase"]] = phase[:, None]
    f[:, OUR["setup_index"]] = g("setup_step")
    cur = g("cur")[:, 0]
    f[:, OUR["current"]] = cur[:, None]
    f[:, OUR["turn"]] = g("turn")
    f[:, OUR["dev_played"]] = g("dev_played")
    f[:, OUR["free_roads"]] = g("free_roads")
    f[:, OUR["return_phase"]] = PHASE[g("ret_phase")[:, 0]][:, None]
    disc = g("discard_left").copy()
    dec = g("decision")[:, 0]
    in_disc = phase == DISCARD
    disc[in_disc] *= np.arange(2)[None, :] == dec[in_disc, None]
    f[:, OUR["discard_pending"]] = disc
    f[:, OUR["lr"]] = g("lr_holder")
    f[:, OUR["la"]] = g("la_holder")
    f[:, OUR["winner"]] = -1
    ls = g("last_settle")[:, 0]
    f[:, OUR["last_setup"]] = np.where(ls >= 0, NODE[np.maximum(ls, 0)], -1)[:, None]
    traded = np.where(cur[:, None] == 0, g("p0_traded_for"), g("p1_traded_for"))[:, RES]
    return f, traded.astype(np.int32)


def ports_of(node_port: np.ndarray) -> np.ndarray:
    pe = J._ports(node_port)
    return np.array([e for e, _ in pe] + [t for _, t in pe], np.int32)


class Arena:
    """``n`` jvstokes-refereed games; our side observes them through slots ``base..base+n-1`` of our C pool."""

    def __init__(self, n: int, seed: int = 0, threads: int = 4, base: int = ARENA_BASE, rules=None,
                 priv: bool = False):
        from ..rl import gpu

        self.n = n
        self.env = E.VecEnv(n, seed=seed, threads=threads, priv=priv)
        self.jv_obs, self.jv_mask, self.player = self.env.reset()
        self.ours = vec.VecEnv(n, rules=rules or gpu.RULES, jv=True, threads=threads, base=base)
        self.ports = np.zeros((n, 18), np.int32)
        self._refresh_ports(np.arange(n))

    def _states(self, idx) -> np.ndarray:
        return self.env.get_flat_states(idx)

    def _refresh_ports(self, idx) -> None:
        S = self._states(idx)
        for k, i in enumerate(idx):
            self.ports[i] = ports_of(S[k, _OFF["node_port"]])

    def observe(self, idx: np.ndarray | None = None):
        """Our (obs, mask) for games ``idx`` from the deciding player's view; mask comes from jvstokes."""
        idx = np.arange(self.n) if idx is None else np.asarray(idx)
        flats, traded = convert(self._states(idx), self.ports[idx])
        ids = self.ours.all[idx]
        for k in range(len(idx)):
            self.ours.set_flat(int(ids[k]), flats[k], traded[k])
        obs, _, _ = self.ours.observe(ids)
        jm = self.jv_mask[idx].astype(bool)
        mask = np.zeros((len(idx), vec.NUM_ACTIONS), bool)
        ok = OURS_TO_JV >= 0
        mask[:, ok] = jm[:, OURS_TO_JV[ok]]
        return obs, mask

    def heuristic(self, idx: np.ndarray, params: np.ndarray) -> np.ndarray:
        """Our C heuristic's move (as a jvstokes action) for games ``idx``."""
        idx = np.asarray(idx)
        flats, traded = convert(self._states(idx), self.ports[idx])
        ids = self.ours.all[idx]
        for k in range(len(idx)):
            self.ours.set_flat(int(ids[k]), flats[k], traded[k])
        j = OURS_TO_JV[self.ours.heuristic(ids, params)]
        jm = self.jv_mask[idx].astype(bool)
        bad = (j < 0) | ~jm[np.arange(len(idx)), np.maximum(j, 0)]
        if bad.any():
            j[bad] = jm[bad].argmax(1)
        return j.astype(np.int32)

    def observe_as(self, idx: np.ndarray, players: np.ndarray) -> np.ndarray:
        self.observe(idx)
        return self.ours.observe_as(self.ours.all[idx], players)

    def step(self, jv_actions: np.ndarray) -> np.ndarray:
        """Step all games; returns per game -1 (running) or the winner seat (2 = draw/truncated)."""
        self.jv_obs, self.jv_mask, self.player, done, info = self.env.step(np.asarray(jv_actions, np.int32))
        out = np.full(self.n, -1, np.int32)
        d = np.flatnonzero(done)
        self.vp = info[:, 1:3].copy()
        if len(d):
            w = info[d, 0]
            out[d] = np.where((w == 0) | (w == 1), w, 2)
            self._refresh_ports(d)
        return out
