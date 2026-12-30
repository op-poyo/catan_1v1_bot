"""What the net sees: the position from one seat's view, with seats rotated so that seat is first.

Only public information plus that seat's own cards: other players' hands appear as card counts.
"""

from __future__ import annotations

import numpy as np

from ..board import NUM_EDGES, NUM_HEXES, NUM_VERTICES
from ..board import TOPOLOGY as T
from ..constants import GENERIC_PORT, NO_PORT, pips
from . import engine as E

N = 4  # features are laid out for 4 seats; fewer players leave their slots empty
F_NODE = 2 * N + 6 + 5
F_EDGE = N
F_TILE = 6 + 1 + 1
F_SEAT = 12
F_GLOB = N * F_SEAT + 5 + 10 + 5 + 1 + len(E.PHASES) + 6 + 10 + N + N + 1
OBS_DIM = NUM_VERTICES * F_NODE + NUM_EDGES * F_EDGE + NUM_HEXES * F_TILE + F_GLOB


def rel(g: E.Game, me: int, q: int) -> int:
    return (q - me) % g.n


def observe(g: E.Game, me: int) -> np.ndarray:
    b = g.board
    node = np.zeros((NUM_VERTICES, F_NODE), np.float32)
    for v in range(NUM_VERTICES):
        o = g.node_owner[v]
        if o >= 0:
            node[v, 2 * rel(g, me, o) + g.node_level[v] - 1] = 1
        pt = b.vertex_port[v]
        if pt != NO_PORT:
            node[v, 2 * N + (5 if pt == GENERIC_PORT else pt)] = 1
        for h in T.vertex_hexes[v]:
            if b.hex_resource[h] >= 0 and h != g.robber:
                node[v, 2 * N + 6 + b.hex_resource[h]] += pips(b.hex_number[h]) / 5
    edge = np.zeros((NUM_EDGES, F_EDGE), np.float32)
    for e in range(NUM_EDGES):
        if g.edge_owner[e] >= 0:
            edge[e, rel(g, me, g.edge_owner[e])] = 1
    tile = np.zeros((NUM_HEXES, F_TILE), np.float32)
    for h in range(NUM_HEXES):
        r = b.hex_resource[h]
        tile[h, 5 if r < 0 else r] = 1
        tile[h, 6] = pips(b.hex_number[h]) / 5
        tile[h, 7] = h == g.robber
    glob: list[float] = []
    for k in range(N):
        if k >= g.n:
            glob += [0.0] * F_SEAT
            continue
        q = (me + k) % g.n
        glob += [
            g.public_vp(q) / 10, sum(g.hand[q]) / 10, (sum(g.dev[q])) / 5, g.played[q][E.KNIGHT] / 5,
            g.road_len[q] / 15, g.lr == q, g.la == q, g.left[q][0] / 15, g.left[q][1] / 5, g.left[q][2] / 4,
            g.discard_left[q] / 5, 1.0,
        ]  # fmt: skip
    glob += [x / 5 for x in g.hand[me]]
    glob += [x / 3 for x in g.dev[me]] + [x / 3 for x in g.dev_new[me]]
    glob += [x / 19 for x in g.bank]
    glob += [len(g.deck) / 25]
    ph = [0.0] * len(E.PHASES)
    ph[g.phase] = 1
    glob += ph
    glob += [g.decision == me, g.cur == me, g.dev_played, g.free_roads / 2, g.offers / 2, g.turn / 200]
    give, get = [0.0] * 5, [0.0] * 5
    if g.offer:
        n, a, t = g.offer
        give[a], get[t] = n / 2, 1.0
    glob += give + get
    who = [0.0] * N
    who[rel(g, me, g.cur)] = 1
    acc = [0.0] * N
    for q, yes in g.answers.items():
        acc[rel(g, me, q)] = float(yes)
    glob += who + acc + [g.rules.vp_to_win / 10]
    out = np.concatenate([node.ravel(), edge.ravel(), tile.ravel(), np.asarray(glob, np.float32)])
    assert out.size == OBS_DIM
    return out


def mask(g: E.Game) -> np.ndarray:
    m = np.zeros(E.NUM_ACTIONS, bool)
    m[g.legal_actions()] = True
    return m


def to_seats(v_rel: np.ndarray, g: E.Game, me: int) -> np.ndarray:
    """A value vector in rotated order (me first) back to seat order."""
    return np.array([v_rel[rel(g, me, q)] for q in range(g.n)])
