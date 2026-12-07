"""Position features shared by the heuristic bot and the MCTS evaluation."""

from __future__ import annotations

import math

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


def vertex_value(state: GameState, v: int, prod) -> float:
    """How good a settlement on ``v`` is for a player that already produces ``prod``."""
    vp = state.board.vertex_pips[v]
    score = 0.0
    for r in range(5):
        if vp[r]:
            bonus = 1.4 if prod[r] == 0 else 1.0
            score += vp[r] * RES_WEIGHT[r] * bonus
    port = state.board.vertex_port[v]
    if port == GENERIC_PORT:
        score += 1.5
    elif port >= 0:
        score += 0.35 * (prod[port] + vp[port])
    return score


def city_value(state: GameState, v: int) -> float:
    vp = state.board.vertex_pips[v]
    return sum(vp[r] * RES_WEIGHT[r] for r in range(5))


def open_vertices(state: GameState) -> list:
    return [v for v in range(NUM_VERTICES) if state._vertex_free(v)]


def network_vertices(state: GameState, p: int) -> set:
    out = {v for v in range(NUM_VERTICES) if state.vertex_owner[v] == p}
    for e, o in enumerate(state.edge_owner):
        if o == p:
            out.update(T.edge_vertices[e])
    return out


def best_road(state: GameState, p: int, edges: list, prod=None):
    """Pick the road that best extends toward valuable open settlement spots."""
    if not edges:
        return None
    if prod is None:
        prod = production(state, p, ignore_robber=True)
    targets = [(v, vertex_value(state, v, prod)) for v in open_vertices(state)]
    if not targets:
        return edges[0]
    net = network_vertices(state, p)
    dist = T.vertex_distance
    best, best_score = edges[0], -1.0
    for e in edges:
        a, b = T.edge_vertices[e]
        tip = b if a in net else a
        score = max(val * (0.5 ** dist[tip][t]) for t, val in targets)
        if score > best_score:
            best, best_score = e, score
    return best


def build_options(state: GameState, p: int) -> list:
    """Candidate build goals: (priority, name, cost, target)."""
    pl = state.players[p]
    opts = []
    prod = production(state, p, ignore_robber=True)
    spots = state.settlement_spots(p) if pl.settlements_left > 0 else []
    if spots:
        v = max(spots, key=lambda x: vertex_value(state, x, prod))
        opts.append((1.3 + vertex_value(state, v, prod) / 30, "settlement", SETTLEMENT_COST, v))
    if pl.cities_left > 0:
        cities = state.city_spots(p)
        if cities:
            v = max(cities, key=lambda x: city_value(state, x))
            opts.append((1.25 + city_value(state, v) / 30, "city", CITY_COST, v))
    if not spots and pl.roads_left > 0 and pl.settlements_left > 0:
        e = best_road(state, p, state.road_spots(p), prod)
        if e is not None:
            opts.append((0.9, "road", ROAD_COST, e))
    if state.dev_deck:
        opts.append((0.7, "dev", DEV_COST, None))
    return opts


def choose_target(state: GameState, p: int, hand=None):
    hand = state.players[p].hand if hand is None else hand
    opts = build_options(state, p)
    if not opts:
        return None
    return max(opts, key=lambda o: o[0] / (1 + 0.5 * missing_cards(hand, o[2])))


def hand_utility(state: GameState, p: int, hand) -> float:
    """Value of a hand of cards for player ``p`` given what they can build."""
    opts = build_options(state, p)
    best = 0.0
    for prio, _, cost, _ in opts:
        best = max(best, prio * 4 / (1 + missing_cards(hand, cost)))
    n = sum(hand)
    return best + 0.3 * n - 0.6 * max(0, n - state.rules.discard_limit)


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
