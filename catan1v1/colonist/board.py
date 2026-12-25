"""Colonist board <-> engine board, plus the small engine-side helpers the Colonist reader needs.

The engine's board is fixed (``core.engine.topology``); a Colonist board is the same hex grid, so it maps onto it by
one of the grid's 12 symmetries. We pick the one closest to the identity, so the board keeps its on-screen
orientation.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np

from ..core import engine as E

DESERT = ANY_PORT = 5
KNIGHT, VPCARD, ROADB, YOP, MONO = range(5)
DEV_DECK = np.array([14, 5, 2, 2, 2])
P_SETUP_SETTLE, P_SETUP_ROAD, P_PRE_ROLL, P_MAIN, P_DISCARD, P_ROBBER, P_FREE_ROAD, P_OVER = range(8)
WAYS = (1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1)
DEFAULT_RULES = {"victory_points": 15, "discard_limit": 9, "friendly_robber": True, "friendly_robber_min_public_vp": 3}


class BoardError(RuntimeError):
    pass


@dataclass(frozen=True)
class Topology:
    tile_nodes: np.ndarray
    edge_nodes: np.ndarray
    tile_xy: np.ndarray
    node_xy: np.ndarray
    node_edges: tuple
    edge_of: dict


@functools.lru_cache(maxsize=1)
def topology() -> Topology:
    t = E.topology()
    node_edges = [[] for _ in range(E.NUM_NODES)]
    for e, (a, b) in enumerate(t["edge_nodes"]):
        node_edges[a].append(e)
        node_edges[b].append(e)
    edge_of = {frozenset((int(a), int(b))): e for e, (a, b) in enumerate(t["edge_nodes"])}
    return Topology(
        t["tile_nodes"], t["edge_nodes"], t["tile_xy"], t["node_xy"], tuple(map(tuple, node_edges)), edge_of
    )


@dataclass(frozen=True)
class BoardMap:
    """Colonist index -> engine index for tiles, corners (nodes) and edges, and back (``*_inv``)."""

    tile: np.ndarray
    node: np.ndarray
    edge: np.ndarray

    @property
    def tile_inv(self):
        return np.argsort(self.tile)

    @property
    def node_inv(self):
        return np.argsort(self.node)

    @property
    def edge_inv(self):
        return np.argsort(self.edge)

    def tiles(self, board: dict) -> tuple[np.ndarray, np.ndarray]:
        res, num = np.zeros(E.NUM_TILES, np.int32), np.zeros(E.NUM_TILES, np.int32)
        for i, (r, n) in enumerate(zip(board["resources"], board["numbers"])):
            res[self.tile[i]], num[self.tile[i]] = (DESERT, 0) if r is None else (int(r), int(n))
        return res, num

    def node_ports(self, board: dict) -> np.ndarray:
        out = np.full(E.NUM_NODES, -1, np.int32)
        for port in board.get("ports") or []:
            kind = ANY_PORT if port["resource"] is None else int(port["resource"])
            for n in port["nodes"]:
                out[self.node[int(n)]] = kind
        return out

    def pieces(self, board: dict, seat) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        owner, level = np.full(E.NUM_NODES, -1, np.int32), np.zeros(E.NUM_NODES, np.int32)
        roads = np.full(E.NUM_EDGES, -1, np.int32)
        for i, (o, lv) in enumerate(zip(board["buildings"], board["levels"])):
            if o is not None and int(o) >= 0:
                if int(lv) not in (1, 2):
                    raise BoardError(f"corner {i}: building level {lv!r}")
                owner[self.node[i]], level[self.node[i]] = seat(int(o)), int(lv)
        for j, o in enumerate(board["roads"]):
            if o is not None and int(o) >= 0:
                roads[self.edge[j]] = seat(int(o))
        return owner, level, roads


def _match(src: np.ndarray, dst: np.ndarray, tol: float = 0.1) -> np.ndarray | None:
    d = np.linalg.norm(src[:, None] - dst[None], axis=2)
    near = d.argmin(1)
    ok = d[np.arange(len(src)), near].max() < tol and len(set(near.tolist())) == len(src)
    return near if ok else None


def map_board(board: dict) -> BoardMap:
    """Fit a Colonist board (``hex_positions``, ``node_positions`` in hex-radius units, ``edge_nodes``) to the engine's."""  # noqa: E501
    T = topology()
    hxy, nxy = np.asarray(board["hex_positions"], float), np.asarray(board["node_positions"], float)
    if hxy.shape != (E.NUM_TILES, 2) or nxy.shape != (E.NUM_NODES, 2):
        raise BoardError("not the 19-hex base board")
    center = hxy.mean(0)
    scale = np.linalg.norm(T.tile_xy, axis=1).mean() / max(np.linalg.norm(hxy - center, axis=1).mean(), 1e-9)
    best = None
    for flip in (1, -1):
        for k in range(6):
            c, s = math.cos(k * math.pi / 3), math.sin(k * math.pi / 3)
            lin = scale * np.array([[c, -s], [s, c]]) @ np.diag([1.0, flip])
            score = (abs(lin[0, 1]) + abs(lin[1, 0])) / (abs(lin[0, 0]) + abs(lin[1, 1]) + 1e-12)
            score += float(lin[0, 0] <= 1e-9) + float(lin[1, 1] <= 1e-9)
            tile = _match((hxy - center) @ lin.T, T.tile_xy)
            node = _match((nxy - center) @ lin.T, T.node_xy)
            if tile is None or node is None:
                continue
            edge = [T.edge_of.get(frozenset((int(node[a]), int(node[b])))) for a, b in board["edge_nodes"]]
            if None in edge or len(set(edge)) != E.NUM_EDGES:
                continue
            if best is None or score < best[0] - 1e-9:
                best = (score, BoardMap(tile, node, np.asarray(edge)))
    if best is None:
        raise BoardError("the board doesn't fit the standard 19-hex layout")
    return best[1]


def template() -> dict:
    return {name: (np.zeros(n, np.int32) if n > 1 else 0) for name, n in E.STATE_FIELDS}


def ratios(node_port: np.ndarray, owner: np.ndarray, p: int) -> np.ndarray:
    ratio = np.full(5, 4, np.int32)
    for n in np.flatnonzero(owner == p):
        if node_port[n] == ANY_PORT:
            ratio = np.minimum(ratio, 3)
        elif node_port[n] >= 0:
            ratio[node_port[n]] = 2
    return ratio


_SCRATCH: dict = {}


def scratch_game() -> E.Game:
    if "g" not in _SCRATCH:
        _SCRATCH["g"] = E.Game(seed=0, config=E.Config(auto_forced=0))
    return _SCRATCH["g"]


def engine_config(rules: dict | None, balanced: bool = True) -> E.Config:
    r = dict(DEFAULT_RULES)
    r.update({k: v for k, v in (rules or {}).items() if v is not None})
    return E.Config(vp_to_win=int(r["victory_points"]), discard_limit=int(r["discard_limit"]),
                    friendly_robber=int(bool(r["friendly_robber"])), friendly_min_vp=int(r["friendly_robber_min_public_vp"]),  # noqa: E501
                    dice_mode=1 if balanced else 0, auto_forced=0)  # fmt: skip


class BalancedDice:
    """Colonist's balanced dice, replayed from the rolls so far (the engine's ``dice_*`` state fields)."""

    def __init__(self):
        self.left, self.cards = list(WAYS), 36
        self.recent, self.nrecent, self.recent_n = [0] * 6, 0, [0] * 11
        self.streak_who, self.streak, self.sevens, self.rolled = -1, 0, [0, 0], [0, 0]

    def weights(self, p: int) -> np.ndarray:
        """Unnormalised odds of totals 2..12 for player ``p``'s next roll (same rule as the engine's)."""
        fresh = self.cards < 13
        left = np.array(WAYS if fresh else self.left, float) / (36 if fresh else self.cards)
        w = np.maximum(0.0, left * (1 - 0.34 * np.array(self.recent_n)))
        players = int(self.rolled[0] or p == 0) + int(self.rolled[1] or p == 1)
        sevens = sum(self.sevens)
        f = 2.0 - self.sevens[p] / sevens * players if sevens >= players else 1.0
        f += 0.4 * self.streak * (-1.0 if self.streak_who == p else 1.0)
        w[5] *= min(2.0, max(0.0, f))
        return w

    def distribution(self, p: int) -> np.ndarray:
        w = self.weights(p)
        return w / w.sum() if w.sum() > 0 else np.array(WAYS) / 36.0

    def update(self, p: int, total: int) -> None:
        self.rolled[p] = 1
        if self.cards < 13:
            self.left, self.cards = list(WAYS), 36
        i = int(total) - 2
        self.left[i] -= 1
        self.cards -= 1
        self.recent[self.nrecent] = i
        self.nrecent += 1
        self.recent_n[i] += 1
        if self.nrecent > 5:
            self.recent_n[self.recent[0]] -= 1
            self.recent[: self.nrecent - 1] = self.recent[1 : self.nrecent]
            self.nrecent -= 1
        if i == 5:
            self.sevens[p] += 1
            self.streak = self.streak + 1 if self.streak_who == p else 1
            self.streak_who = p

    def fields(self) -> dict:
        a = lambda x: np.array(x, np.int32)  # noqa: E731
        return {"dice_pairs_left": a(self.left), "dice_cards_left": self.cards, "dice_recent": a(self.recent),
                "dice_nrecent": self.nrecent, "dice_recent_count": a(self.recent_n), "dice_streak_player": self.streak_who,  # noqa: E501
                "dice_streak_count": self.streak, "dice_sevens": a(self.sevens), "dice_rolled": a(self.rolled)}  # noqa: E501  # fmt: skip


class ActionCodec:
    """Engine action -> Colonist-indexed description (``kind`` and ``args``)."""

    def __init__(self, bmap: BoardMap):
        self.bmap = bmap

    def encode(self, a: int) -> dict:
        a, bm = int(a), self.bmap
        if a < E.A_CITY:
            return {"kind": "build_settlement", "args": [int(bm.node_inv[a - E.A_SETTLE])]}
        if a < E.A_ROAD:
            return {"kind": "build_city", "args": [int(bm.node_inv[a - E.A_CITY])]}
        if a < E.A_ROBBER:
            return {"kind": "build_road", "args": [int(bm.edge_inv[a - E.A_ROAD])]}
        if a < E.A_BUYDEV:
            return {"kind": "move_robber", "args": [int(bm.tile_inv[a - E.A_ROBBER])]}
        if a == E.A_BUYDEV:
            return {"kind": "buy_dev", "args": []}
        if a < E.A_KNIGHT:
            return {"kind": "bank_trade", "args": [int(x) for x in E.TRADE_PAIRS[a - E.A_TRADE]]}
        if a in (E.A_KNIGHT, E.A_ROADB, E.A_ROLL, E.A_END):
            kind = {E.A_KNIGHT: "play_knight", E.A_ROADB: "play_road_building", E.A_ROLL: "roll", E.A_END: "end_turn"}[
                a
            ]
            return {"kind": kind, "args": []}
        if a < E.A_MONO:
            return {"kind": "play_year_of_plenty", "args": [int(x) for x in E.YOP_PAIRS[a - E.A_YOP]]}
        if a < E.A_ROLL:
            return {"kind": "play_monopoly", "args": [int(a - E.A_MONO)]}
        raise ValueError("discards are given as one count per resource")
