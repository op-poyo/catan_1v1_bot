"""Headless C engine + heuristic for mass simulation (``catan_fast.c``).

The shared library is compiled on first use with the system C compiler and
cached next to the source. ``ctypes`` releases the GIL, so matches run in
parallel threads.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

from ..board import TOPOLOGY
from ..bots.analysis import DEFAULT_WEIGHTS, Weights
from ..game import Action, ActionType, GameState
from ..rules import COLONIST_1V1, Rules

_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_DIR, "catan_fast.c")
_LIB = os.path.join(_DIR, "_catan_fast.so")
ACTION_INTS = 13
_lib = None
_rules_loaded = None


def _build() -> None:
    cc = os.environ.get("CC", "cc")
    tmp = f"{_LIB}.{os.getpid()}"
    subprocess.check_call([cc, "-O3", "-march=native", "-ffp-contract=off", "-shared", "-fPIC", "-o", tmp, _SRC, "-lm"])
    os.replace(tmp, _LIB)


def _topology() -> list:
    t = TOPOLOGY
    out = [v for hv in t.hex_vertices for v in hv]
    for table in (t.vertex_hexes, t.vertex_neighbors, t.vertex_edges):
        for row in table:
            out += list(row) + [-1] * (3 - len(row))
    out += [v for ev in t.edge_vertices for v in ev]
    for row in t.hex_neighbors:
        out += list(row) + [-1] * (6 - len(row))
    out += list(t.port_slots)
    out += [d for row in t.vertex_distance for d in row]
    return out


def _rules_vec(r: Rules) -> list:
    return [
        r.vp_to_win, r.discard_limit, int(r.balanced_dice), r.balanced_dice_reshuffle_at, int(r.friendly_robber),
        r.friendly_robber_max_vp, int(r.player_trades), r.max_trade_proposals_per_turn, int(r.separate_red_numbers),
        r.bank_size, *r.dev_deck, r.max_settlements, r.max_cities, r.max_roads, r.longest_road_min,
        r.largest_army_min, r.max_turns,
    ]  # fmt: skip


def lib(rules: Rules = COLONIST_1V1):
    """Load (building if needed) the library and configure it for ``rules``."""
    global _lib, _rules_loaded
    if _lib is None:
        if not os.path.exists(_LIB) or os.path.getmtime(_LIB) < os.path.getmtime(_SRC):
            _build()
        _lib = ctypes.CDLL(_LIB)
        _lib.cf_play_match.argtypes = [
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int,
            ctypes.c_uint64, ctypes.POINTER(ctypes.c_longlong),
        ]  # fmt: skip
        _lib.cf_play_game.argtypes = [
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int),
        ]  # fmt: skip
        _lib.cf_apply.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_uint64]
    if _rules_loaded != rules:
        rv = _rules_vec(rules)
        assert len(rv) == _lib.cf_rules_count()
        topo = _topology()
        _lib.cf_init((ctypes.c_int * len(topo))(*topo), (ctypes.c_int * len(rv))(*rv))
        _rules_loaded = rules
    return _lib


def params(weights: Weights = DEFAULT_WEIGHTS, accept_margin=0.3, max_proposals=2, allow_trades=True) -> list:
    """The C parameter vector: the heuristic's weights followed by its trade settings."""
    return [float(x) for x in weights.as_vector()] + [float(accept_margin), float(max_proposals), float(allow_trades)]


def bot_params(bot) -> list:
    return params(bot.w, bot.accept_margin, bot.max_proposals, bot.allow_trades)


def _dbl(vec):
    n = lib().cf_param_count()
    if len(vec) != n:
        raise ValueError(f"expected {n} parameters, got {len(vec)}")
    return (ctypes.c_double * n)(*vec)


# ------------------------------------------------------------ state transfer
def pack_state(s: GameState) -> list:
    b = s.board
    f = [-1 if r < 0 else r for r in b.hex_resource] + list(b.hex_number)
    f += [e for e, _ in b.port_edges] + [t for _, t in b.port_edges]
    for pl in s.players:
        f += pl.hand + pl.dev + pl.dev_new
        f += [pl.knights, pl.roads_left, pl.settlements_left, pl.cities_left, pl.road_length]
    f += s.bank + s.vertex_owner + s.vertex_level + s.edge_owner + [s.robber]
    f += [len(s.dev_deck)] + s.dev_deck + [0] * (64 - len(s.dev_deck))
    f += [len(s.dice_deck)] + [x for d in s.dice_deck for x in d] + [0] * (72 - 2 * len(s.dice_deck))
    give, get = s.pending_trade if s.pending_trade else ((0,) * 5, (0,) * 5)
    f += [int(s.phase), s.setup_index, s.current, s.turn, int(s.dev_played), s.trades_proposed]
    f += [int(s.pending_trade is not None), *give, *get]
    f += [s.free_roads, int(s.return_phase), *s.discard_pending, s.longest_road_holder, s.largest_army_holder]
    f += [-1 if s.winner is None else s.winner, s.last_setup_vertex]
    return f


def _action_from(out) -> Action:
    k = ActionType(out[0])
    a, b = out[1], out[2]
    if k in (ActionType.PLACE_SETTLEMENT, ActionType.PLACE_ROAD, ActionType.BUILD_CITY, ActionType.DISCARD,
             ActionType.MOVE_ROBBER, ActionType.PLAY_MONOPOLY):  # fmt: skip
        return Action(k, a)
    if k in (ActionType.PLAY_YEAR_OF_PLENTY, ActionType.BANK_TRADE):
        return Action(k, (a, b))
    if k == ActionType.PROPOSE_TRADE:
        return Action(k, (tuple(out[3:8]), tuple(out[8:13])))
    return Action(k)


def decide(state: GameState, param_vec=None) -> Action:
    """The C heuristic's move in ``state`` (for parity checks against HeuristicBot)."""
    L = lib(state.rules)
    f = pack_state(state)
    out = (ctypes.c_int * ACTION_INTS)()
    L.cf_decide((ctypes.c_int * len(f))(*f), _dbl(param_vec or params()), out)
    return _action_from(list(out))


# ------------------------------------------------------------------ matches
def play_game(pa, pb, seed: int, rules: Rules = COLONIST_1V1) -> tuple:
    """One C game, ``pa`` in seat 0. Returns (winner or None, turns, vp0, vp1)."""
    L = lib(rules)
    out = (ctypes.c_int * 4)()
    L.cf_play_game(_dbl(pa), _dbl(pb), seed, out)
    return (None if out[0] < 0 else out[0], out[1], out[2], out[3])


def match(pa, pb, games: int, seed: int = 0, workers: int | None = None, rules: Rules = COLONIST_1V1) -> dict:
    """Play ``games`` games, seats alternating; game ``g`` uses board seed ``seed + g``."""
    L = lib(rules)
    workers = workers or os.cpu_count() or 1
    a, b = _dbl(pa), _dbl(pb)
    chunk = max(1, -(-games // (workers * 4)))
    starts = list(range(0, games, chunk))

    def run(start):
        out = (ctypes.c_longlong * 6)()
        L.cf_play_match(a, b, start, min(chunk, games - start), seed, out)
        return list(out)

    tot = [0] * 6
    with ThreadPoolExecutor(workers) as ex:
        for r in ex.map(run, starts):
            tot = [x + y for x, y in zip(tot, r, strict=True)]
    return {
        "games": games,
        "wins_a": tot[0],
        "wins_b": tot[1],
        "draws": tot[2],
        "avg_turns": tot[3] / games,
        "avg_vp_a": tot[4] / games,
        "avg_vp_b": tot[5] / games,
        "score_a": (tot[0] + tot[2] / 2) / games,
    }


__all__ = ["decide", "lib", "match", "pack_state", "params", "play_game", "bot_params"]
