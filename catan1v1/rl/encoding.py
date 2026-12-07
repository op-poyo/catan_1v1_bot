"""Encode a state as a flat float vector from one player's point of view.

Hidden information (opponent dev card types) is excluded, so the vector is a
valid observation for a learned policy.
"""

from __future__ import annotations

from ..board import NUM_EDGES, NUM_HEXES, NUM_VERTICES
from ..constants import DESERT, pips
from ..game import GameState, Phase

_PLAYER_FEATURES = 5 + 1 + 5 + 4 + 4 + 2  # hand, hand total, devs, counts, pieces, awards
OBS_SIZE = (
    NUM_HEXES * 8  # resource one-hot (6), pips, robber
    + NUM_VERTICES * (4 + 6)  # building ownership, port type one-hot
    + NUM_EDGES * 2  # road ownership
    + 2 * _PLAYER_FEATURES
    + 5  # bank
    + len(Phase)
    + 4  # dev deck size, turn, trades proposed, is my decision
    + 10  # pending trade (give, get)
)


def encode(state: GameState, player: int) -> list:
    """Return a list of ``OBS_SIZE`` floats. Wrap with ``numpy.asarray`` if desired."""
    me, op = player, 1 - player
    b = state.board
    x: list = []
    for h in range(NUM_HEXES):
        one = [0.0] * 6
        r = b.hex_resource[h]
        one[5 if r == DESERT else r] = 1.0
        x += one
        x.append(pips(b.hex_number[h]) / 5.0)
        x.append(1.0 if state.robber == h else 0.0)
    for v in range(NUM_VERTICES):
        o, lvl = state.vertex_owner[v], state.vertex_level[v]
        x += [
            float(o == me and lvl == 1),
            float(o == me and lvl == 2),
            float(o == op and lvl == 1),
            float(o == op and lvl == 2),
        ]
        port = [0.0] * 6
        if b.vertex_port[v] >= 0:
            port[b.vertex_port[v]] = 1.0
        x += port
    for e in range(NUM_EDGES):
        o = state.edge_owner[e]
        x += [float(o == me), float(o == op)]
    for p in (me, op):
        pl = state.players[p]
        x += [c / 10.0 for c in pl.hand]
        x.append(sum(pl.hand) / 20.0)
        if p == me:
            x += [c / 5.0 for c in pl.dev]
        else:
            x += [sum(pl.dev) / 5.0, 0.0, 0.0, 0.0, 0.0]
        x += [
            pl.knights / 5.0,
            pl.road_length / 15.0,
            state.visible_vp(p) / state.rules.vp_to_win,
            (state.victory_points(p) if p == me else state.visible_vp(p)) / state.rules.vp_to_win,
        ]
        x += [pl.roads_left / 15.0, pl.settlements_left / 5.0, pl.cities_left / 4.0, float(state.current == p)]
        x += [float(state.longest_road_holder == p), float(state.largest_army_holder == p)]
    x += [c / state.rules.bank_size for c in state.bank]
    x += [float(state.phase == ph) for ph in Phase]
    x += [
        len(state.dev_deck) / 25.0,
        min(state.turn, 200) / 200.0,
        state.trades_proposed / 3.0,
        float(state.decider() == me),
    ]
    if state.pending_trade:
        give, get = state.pending_trade
        x += [g / 4.0 for g in give] + [g / 4.0 for g in get]
    else:
        x += [0.0] * 10
    return x
