"""Position features shared by the heuristic bot and the MCTS evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

from ..board import NUM_HEXES, NUM_VERTICES
from ..board import TOPOLOGY as T
from ..constants import (
    CITY_COST,
    DESERT,
    DEV_COST,
    GENERIC_PORT,
    ROAD_COST,
    SETTLEMENT_COST,
    DevCard,
    missing_cards,
    pips,
)
from ..game import GameState, Phase

RES_WEIGHT = (1.0, 1.0, 0.8, 1.1, 1.1)  # wood, brick, sheep, wheat, ore


@dataclass(frozen=True)
class Weights:
    """Tunable constants behind the heuristic's placement, build and trade choices."""

    res: tuple = RES_WEIGHT
    new_resource_bonus: float = 1.4
    generic_port: float = 1.5
    specific_port: float = 0.35
    port_scarcity: float = 5.0  # pips-equivalent value of a 2:1 port when you produce none of its resource
    settlement_priority: float = 1.3
    city_priority: float = 1.25
    road_priority: float = 0.9
    dev_priority: float = 0.7
    spot_value_scale: float = 30.0
    missing_penalty: float = 0.5
    road_decay: float = 0.5
    robber_self_penalty: float = 1.5
    hand_card_value: float = 0.3
    overflow_penalty: float = 0.6
    robber_steal_bonus: float = 0.5
    monopoly_min: float = 3.0
    extra_road_priority: float = 0.0  # >0: also consider roads while settlement spots are open
    knight_eager: float = 0.0  # >0: play knights before rolling even when not robbed
    pair_planning: float = 0.0  # >0: joint pair eval of first setup pick (measured weaker than greedy)

    def as_vector(self) -> list:
        out = []
        for f in fields(self):
            v = getattr(self, f.name)
            out.extend(v if isinstance(v, tuple) else [v])
        return out

    @classmethod
    def from_vector(cls, vec) -> Weights:
        vec = list(vec)
        kw = {}
        for f in fields(cls):
            if f.name == "res":
                kw["res"], vec = tuple(vec[:5]), vec[5:]
            else:
                kw[f.name], vec = vec[0], vec[1:]
        return cls(**kw)


DEFAULT_WEIGHTS = Weights()


def island_pips(state: GameState) -> list:
    """Total pip count per resource over the whole island."""
    out = [0] * 5
    b = state.board
    for h in range(NUM_HEXES):
        r = b.hex_resource[h]
        if r != DESERT:
            out[r] += pips(b.hex_number[h])
    return out


def island_scarcity(state: GameState, resource: int) -> float:
    """How scarce ``resource`` is on this island: 1 at average, >1 in a drought, <1 when abundant."""
    ip = island_pips(state)
    mean = sum(ip) / 5.0
    return min(2.0, max(0.5, mean / max(1.0, float(ip[resource]))))


def production(state: GameState, p: int, ignore_robber: bool = False) -> list:
    """Expected pips per resource (out of 36) for player ``p``."""
    prod = [0.0] * 5
    b = state.board
    vo, vl = state.vertex_owner, state.vertex_level
    for h in range(NUM_HEXES):
        r = b.hex_resource[h]
        if r == DESERT or (h == state.robber and not ignore_robber):
            continue
        pp = pips(b.hex_number[h])
        for v in T.hex_vertices[h]:
            if vo[v] == p:
                prod[r] += pp * vl[v]
    return prod


def vertex_value(state: GameState, v: int, prod, w: Weights = DEFAULT_WEIGHTS) -> float:
    """How good a settlement on ``v`` is for a player that already produces ``prod``."""
    vp = state.board.vertex_pips[v]
    score = 0.0
    for r in range(5):
        if vp[r]:
            bonus = w.new_resource_bonus if prod[r] == 0 else 1.0
            score += vp[r] * w.res[r] * bonus
    port = state.board.vertex_port[v]
    if port == GENERIC_PORT:
        score += w.generic_port
    elif port >= 0:
        # A 2:1 port both dumps surplus production and insures against a drought
        # of its resource. The insurance scales with how rare the resource is on
        # this island and how little of it the player already produces.
        total = sum(prod)
        insurance = w.port_scarcity * island_scarcity(state, port) * total / ((1.0 + prod[port]) * 20.0)
        score += w.specific_port * (prod[port] + vp[port] + insurance)
    return score


def city_value(state: GameState, v: int, w: Weights = DEFAULT_WEIGHTS) -> float:
    vp = state.board.vertex_pips[v]
    return sum(vp[r] * w.res[r] for r in range(5))


def open_vertices(state: GameState) -> list:
    return [v for v in range(NUM_VERTICES) if state._vertex_free(v)]


def network_vertices(state: GameState, p: int) -> set:
    out = {v for v in range(NUM_VERTICES) if state.vertex_owner[v] == p}
    for e, o in enumerate(state.edge_owner):
        if o == p:
            out.update(T.edge_vertices[e])
    return out


def best_road(state: GameState, p: int, edges: list, prod=None, w: Weights = DEFAULT_WEIGHTS):
    """Pick the road that best extends toward valuable open settlement spots."""
    if not edges:
        return None
    if prod is None:
        prod = production(state, p, ignore_robber=True)
    targets = [(v, vertex_value(state, v, prod, w)) for v in open_vertices(state)]
    if not targets:
        return edges[0]
    net = network_vertices(state, p)
    dist = T.vertex_distance
    best, best_score = edges[0], -1.0
    for e in edges:
        a, b = T.edge_vertices[e]
        tip = b if a in net else a
        score = max(val * (w.road_decay ** dist[tip][t]) for t, val in targets)
        if score > best_score:
            best, best_score = e, score
    return best


def build_options(state: GameState, p: int, w: Weights = DEFAULT_WEIGHTS) -> list:
    """Candidate build goals: (priority, name, cost, target)."""
    pl = state.players[p]
    opts = []
    prod = production(state, p, ignore_robber=True)
    spots = state.settlement_spots(p) if pl.settlements_left > 0 else []
    if spots:
        val = {x: vertex_value(state, x, prod, w) for x in spots}
        v = max(spots, key=val.__getitem__)
        opts.append((w.settlement_priority + val[v] / w.spot_value_scale, "settlement", SETTLEMENT_COST, v))
    if pl.cities_left > 0:
        cities = state.city_spots(p)
        if cities:
            val = {x: city_value(state, x, w) for x in cities}
            v = max(cities, key=val.__getitem__)
            opts.append((w.city_priority + val[v] / w.spot_value_scale, "city", CITY_COST, v))
    needs_road = not spots and pl.settlements_left > 0
    if pl.roads_left > 0 and (needs_road or w.extra_road_priority > 0):
        e = best_road(state, p, state.road_spots(p), prod, w)
        if e is not None:
            opts.append((w.road_priority if needs_road else w.extra_road_priority, "road", ROAD_COST, e))
    if state.dev_deck:
        opts.append((w.dev_priority, "dev", DEV_COST, None))
    return opts


def choose_target(state: GameState, p: int, hand=None, w: Weights = DEFAULT_WEIGHTS):
    hand = state.players[p].hand if hand is None else hand
    opts = build_options(state, p, w)
    if not opts:
        return None
    return max(opts, key=lambda o: o[0] / (1 + w.missing_penalty * missing_cards(hand, o[2])))


def hand_utility(state: GameState, p: int, hand, w: Weights = DEFAULT_WEIGHTS, opts=None) -> float:
    """Value of a hand of cards for player ``p`` given what they can build."""
    if opts is None:
        opts = build_options(state, p, w)
    best = 0.0
    for prio, _, cost, _ in opts:
        best = max(best, prio * 4 / (1 + missing_cards(hand, cost)))
    n = sum(hand)
    return best + w.hand_card_value * n - w.overflow_penalty * max(0, n - state.rules.discard_limit)


def score(state: GameState, p: int) -> float:
    """Heuristic position strength for player ``p`` (roughly 10 points per VP)."""
    pl = state.players[p]
    prod = production(state, p)
    prod_score = sum(prod[r] * RES_WEIGHT[r] for r in range(5))
    diversity = sum(1 for x in prod if x > 0)
    ratios = state.trade_ratios(p)
    port_score = sum(4 - x for x in ratios) * 0.4
    n = sum(pl.hand)
    over = max(0, n - state.rules.discard_limit)
    unplayed = sum(pl.dev) - pl.dev[DevCard.VICTORY_POINT]
    spots = len(state.settlement_spots(p)) if pl.settlements_left > 0 else 0
    s = 10.0 * state.victory_points(p)
    s += 0.9 * prod_score + 1.5 * diversity + port_score
    s += 0.35 * n - 0.8 * over + 2.0 * unplayed + 1.2 * pl.knights + 0.4 * pl.road_length
    s += 1.5 * min(spots, 2)
    if pl.settlements_left > 0 and spots == 0:
        s += 0.12 * expansion_potential(state, p)
    return s


def expansion_potential(state: GameState, p: int) -> float:
    """Value of the best open settlement spot, discounted by road distance."""
    net = network_vertices(state, p)
    if not net:
        return 0.0
    dist = T.vertex_distance
    best = 0.0
    for v in open_vertices(state):
        d = min(dist[v][u] for u in net)
        if d <= 3:
            best = max(best, sum(state.board.vertex_pips[v]) * (0.6**d))
    return best


def win_probability(state: GameState, p: int, scale: float = 12.0) -> float:
    """Squash the score difference into an estimated win probability for ``p``."""
    if state.phase == Phase.GAME_OVER:
        if state.winner is None:
            return 0.5
        return 1.0 if state.winner == p else 0.0
    diff = score(state, p) - score(state, 1 - p)
    # Being close to the target VP makes a lead more decisive.
    lead_vp = max(state.victory_points(p), state.victory_points(1 - p))
    urgency = 1.0 + max(0, lead_vp - state.rules.vp_to_win + 5) * 0.25
    return 1.0 / (1.0 + math.exp(-diff * urgency / scale))
