"""Bridge to jvstokes/catan (https://github.com/jvstokes/catan) for head-to-head benchmarks.

Games run in jvstokes's C++ engine (its rules, dice and robber are the referee). On our bot's turn the
engine state is converted to one of our ``GameState`` objects, with the opponent's hidden development
cards and the deck order resampled, and our bot's action is mapped back to jvstokes's 249-action space.
"""

from __future__ import annotations

import math
import os
import random
import sys
from dataclasses import replace

from ..board import TOPOLOGY as T
from ..board import Board
from ..constants import DESERT, GENERIC_PORT
from ..game import Action, ActionType, GameState, Phase
from ..rules import COLONIST_1V1

JV_DIR = os.environ.get("JVSTOKES_DIR", os.path.join(os.path.dirname(__file__), "..", "..", "..", "jvstokes-catan"))

import numpy as np  # noqa: E402

from ..core import engine as E  # noqa: E402

BOT_NAMES = ("random", "greedy", "devrush", "city", "road")


def jv_engine():
    """jvstokes's own engine module, from his separate checkout (``JVSTOKES_DIR``); used only as an opponent."""
    if os.path.abspath(JV_DIR) not in sys.path:
        sys.path.insert(0, os.path.abspath(JV_DIR))
    from catan import engine

    return engine


class ScriptedBots:
    """jvstokes's scripted bots (part of his engine) choosing moves in positions from our engine."""

    def __init__(self):
        self.J = jv_engine()
        self.game = self.J.Game(seed=0, config=self.J.Config(auto_forced=0))

    def actions(self, states: np.ndarray, bot: str) -> np.ndarray:
        out = np.empty(len(states), np.int32)
        for k, s in enumerate(states):
            self.game.set_state(self.J.decode_state(np.asarray(s, np.int32)))
            out[k] = self.game.bot_action(self.J.BOTS[bot])
        return out


# jvstokes rules: 15 VP, discard above 9, friendly robber below 3 VP, balanced dice, no player trades.
JV_RULES = replace(COLONIST_1V1, name="jvstokes_1v1", player_trades=False, friendly_robber_max_vp=2)

JV_DESERT = JV_GENERIC_PORT = 5
RES = (1, 0, 2, 3, 4)  # jvstokes brick,wood,... <-> ours wood,brick,... (an involution)
PHASE = {
    0: Phase.SETUP_SETTLEMENT,
    1: Phase.SETUP_ROAD,
    2: Phase.PRE_ROLL,
    3: Phase.MAIN,
    4: Phase.DISCARD,
    5: Phase.MOVE_ROBBER,
    6: Phase.ROAD_BUILDING,
    7: Phase.GAME_OVER,
}


def _key(x: float, y: float) -> tuple:
    return (round(x, 3), round(y, 3))


def _build_maps():
    t = E.topology()
    ours_v = {_key(x * math.sqrt(3) / 2, y / 2): v for v, (x, y) in enumerate(T.vertex_coords)}
    ours_h = {_key(x * math.sqrt(3) / 2, y / 2): h for h, (x, y) in enumerate(T.hex_centers)}
    node = [ours_v[_key(*xy)] for xy in t["node_xy"]]  # jv node -> our vertex
    tile = [ours_h[_key(*xy)] for xy in t["tile_xy"]]
    our_edge = {frozenset(ev): e for e, ev in enumerate(T.edge_vertices)}
    edge = [our_edge[frozenset((node[a], node[b]))] for a, b in t["edge_nodes"]]
    inv = lambda m: [m.index(i) for i in range(len(m))]  # noqa: E731
    return node, tile, edge, inv(node), inv(tile), inv(edge)


NODE, TILE, EDGE, V2N, H2T, E2E = _build_maps()
YOP_INDEX = {pair: i for i, pair in enumerate(E.YOP_PAIRS)}


def _ports(node_port) -> tuple:
    out = []
    for e, (a, b) in enumerate(T.edge_vertices):
        if len(T.edge_hexes[e]) != 1:
            continue
        pa, pb = node_port[V2N[a]], node_port[V2N[b]]
        if pa >= 0 and pa == pb:
            out.append((e, GENERIC_PORT if pa == JV_GENERIC_PORT else RES[pa]))
    if len(out) != 9:  # two same-type ports one coastal edge apart: keep edges whose ends are not shared
        used: dict = {}
        for e, _ in out:
            for v in T.edge_vertices[e]:
                used[v] = used.get(v, 0) + 1
        out = [(e, p) for e, p in out if all(used[v] == 1 for v in T.edge_vertices[e])]
    return tuple(out)


def to_state(d: dict, perspective: int, rng: random.Random) -> GameState:
    """Our GameState for jvstokes state dict ``d``, as seen by ``perspective`` (opponent dev cards hidden)."""
    res = [DESERT] * 19
    num = [0] * 19
    for t in range(19):
        r = int(d["tile_res"][t])
        res[TILE[t]] = DESERT if r == JV_DESERT else RES[r]
        num[TILE[t]] = int(d["tile_num"][t])
    s = GameState(JV_RULES, seed=rng.randrange(1 << 30), board=Board(tuple(res), tuple(num), _ports(d["node_port"])))
    for n in range(54):
        v = NODE[n]
        s.vertex_owner[v] = int(d["node_owner"][n])
        s.vertex_level[v] = int(d["node_level"][n])
    for i in range(72):
        s.edge_owner[EDGE[i]] = int(d["edge_owner"][i])
    for p in range(2):
        pl, pre = s.players[p], f"p{p}_"
        pl.hand = [int(d[pre + "res"][RES[r]]) for r in range(5)]
        pl.dev_new = [int(x) for x in d[pre + "dev_new"]]
        pl.dev = [int(a) + b for a, b in zip(d[pre + "dev"], pl.dev_new)]
        pl.knights = int(d[pre + "played"][0])
        pl.settlements_left = int(d[pre + "settlements_left"])
        pl.cities_left = int(d[pre + "cities_left"])
        pl.roads_left = int(d[pre + "roads_left"])
        pl.road_length = int(d[pre + "road_len"])
    s.bank = [int(d["bank"][RES[r]]) for r in range(5)]
    s.dev_deck = [int(c) for c in d["deck"][: int(d["deck_n"])]]
    s.robber = TILE[int(d["robber"])]
    s.phase = PHASE[int(d["phase"])]
    s.return_phase = PHASE[int(d["ret_phase"])]
    s.setup_index = int(d["setup_step"])
    s.current = int(d["cur"])
    s.turn = int(d["turn"])
    s.dev_played = bool(d["dev_played"])
    s.free_roads = int(d["free_roads"])
    s.discard_pending = [int(x) for x in d["discard_left"]]
    if s.phase == Phase.DISCARD:  # jvstokes decides who discards first
        s.discard_pending = [x if p == int(d["decision"]) else 0 for p, x in enumerate(s.discard_pending)]
    s.longest_road_holder = int(d["lr_holder"])
    s.largest_army_holder = int(d["la_holder"])
    ls = int(d["last_settle"])
    s.last_setup_vertex = NODE[ls] if ls >= 0 else -1
    s = s.determinize(perspective, rng)
    s.__class__ = JVState  # copies made by search revert to plain GameState
    s.jv_traded_for = [bool(d[f"p{s.current}_traded_for"][RES[r]]) for r in range(5)]
    return s


class JVState(GameState):
    """Root state that also enforces jvstokes's extra restrictions on our bot's choices.

    jvstokes forbids giving a resource you received from the bank this turn, and its friendly robber
    also protects the mover's own hexes.
    """

    def legal_actions(self) -> list:
        acts = super().legal_actions()
        if self.phase == Phase.MAIN:
            acts = [a for a in acts if a.kind != ActionType.BANK_TRADE or not self.jv_traded_for[a.value[0]]]
        return acts

    def trade_ratios(self, p: int) -> list:
        r = super().trade_ratios(p)
        if p == self.current and self.phase == Phase.MAIN:
            r = [99 if banned else x for x, banned in zip(r, self.jv_traded_for)]
        return r

    def robber_hexes(self) -> list:
        free = [h for h in range(19) if h != self.robber]
        if not self.rules.friendly_robber:
            return free
        prot = [o for o in range(2) if self.visible_vp(o) <= self.rules.friendly_robber_max_vp]
        ok = [h for h in free if not any(self.vertex_owner[v] in prot for v in T.hex_vertices[h])]
        return ok or free


def to_jv(a: Action) -> int:
    k, v = a.kind, a.value
    if k == ActionType.PLACE_SETTLEMENT:
        return E.A_SETTLE + V2N[v]
    if k == ActionType.BUILD_CITY:
        return E.A_CITY + V2N[v]
    if k == ActionType.PLACE_ROAD:
        return E.A_ROAD + E2E[v]
    if k == ActionType.MOVE_ROBBER:
        return E.A_ROBBER + H2T[v]
    if k == ActionType.BUY_DEV:
        return E.A_BUYDEV
    if k == ActionType.BANK_TRADE:
        return E.A_TRADE + E.TRADE_PAIRS.index((RES[v[0]], RES[v[1]]))
    if k == ActionType.PLAY_KNIGHT:
        return E.A_KNIGHT
    if k == ActionType.PLAY_ROAD_BUILDING:
        return E.A_ROADB
    if k == ActionType.PLAY_YEAR_OF_PLENTY:
        return E.A_YOP + YOP_INDEX[tuple(sorted((RES[v[0]], RES[v[1]])))]
    if k == ActionType.PLAY_MONOPOLY:
        return E.A_MONO + RES[v]
    if k == ActionType.ROLL:
        return E.A_ROLL
    if k == ActionType.DISCARD:
        return E.A_DISCARD + RES[v]
    if k == ActionType.END_TURN:
        return E.A_END
    raise ValueError(f"no jvstokes equivalent for {a}")


class OurPlayer:
    """Wraps one of our bots as a jvstokes ``Player``."""

    def __init__(self, bot, name: str) -> None:
        self.bot, self.name, self.spec = bot, name, name
        self.fallbacks = 0
        self.decisions = 0

    def reset(self, seat: int, seed: int) -> None:
        self.seat = seat
        self.rng = random.Random(seed)
        self._started = False

    def act(self, game) -> tuple:
        s = to_state(game.state(), self.seat, self.rng)
        if not self._started:
            self.bot.new_game(s, self.seat)
            self._started = True
        legal = game.legal()
        self.decisions += 1
        try:
            a = to_jv(self.bot.decide(s))
        except ValueError:
            a = -1
        if a < 0 or not legal[a]:
            self.fallbacks += 1
            a = E.A_END if legal[E.A_END] else int(np.flatnonzero(legal)[0])
        return a, None
