"""ctypes side of ``core4.cpp``: packed states, batched stepping and the batched max-n search.

A packed state is one int32 row (layout from ``four_layout``); ``pack``/``unpack`` convert to and from
``engine.Game``, which stays the reference the C++ is checked against.
"""

from __future__ import annotations

import ctypes
import os
import random
import subprocess

import numpy as np

from ..board import TOPOLOGY as T
from ..board import Board
from . import engine as E

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "_core4.dll" if os.name == "nt" else "_core4.so")
SRC = os.path.join(HERE, "core4.cpp")


def build() -> None:
    flags = ["-O3", "-std=c++17", "-shared", "-fvisibility=hidden"] + (["-static"] if os.name == "nt" else ["-fPIC"])
    subprocess.run([os.environ.get("CXX", "c++"), *flags, "-march=native", "-o", LIB, SRC], check=True)


if not os.path.exists(LIB) or os.path.getmtime(SRC) > os.path.getmtime(LIB):
    build()
lib = ctypes.CDLL(LIB)
_p = ctypes.c_void_p
for name, res, args in (
    ("four_init", None, [_p] * 6), ("four_layout", ctypes.c_char_p, []), ("four_state_size", ctypes.c_int, []),
    ("four_obs_dim", ctypes.c_int, []), ("four_legal", ctypes.c_int, [_p, _p]),
    ("four_apply", None, [_p, ctypes.c_int, ctypes.c_uint64]), ("four_observe", None, [_p, ctypes.c_int, _p]),
    ("four_longest", ctypes.c_int, [_p, ctypes.c_int]), ("four_env_apply", None, [_p, ctypes.c_int, _p, _p]),
    ("four_env_info", None, [_p, ctypes.c_int, _p, _p, _p, _p]), ("four_pool_new", _p, [ctypes.c_int, ctypes.c_float]),
    ("four_pool_free", None, [_p]), ("four_pool_root", None, [_p, ctypes.c_int, _p, ctypes.c_int, ctypes.c_uint64]),
    ("four_pool_select", ctypes.c_int, [_p, _p, _p, _p]), ("four_pool_backup", None, [_p, _p, _p, _p]),
    ("four_pool_result", None, [_p, ctypes.c_int, _p, _p, _p]), ("four_set_threads", None, [ctypes.c_int]),
):  # fmt: skip
    getattr(lib, name).restype, getattr(lib, name).argtypes = res, args


def _ptr(a: np.ndarray):
    return a.ctypes.data_as(ctypes.c_void_p)


def _three(rows) -> np.ndarray:
    out = np.full((len(rows), 3), -1, np.int32)
    for i, r in enumerate(rows):
        out[i, : len(r)] = r
    return out


_keep = [
    np.asarray(T.hex_vertices, np.int32), np.asarray(T.edge_vertices, np.int32), _three(T.vertex_hexes),
    _three(T.vertex_edges), _three(T.vertex_neighbors),
    np.asarray([x for p in E.YOP_PAIRS for x in p] + [x for o in E.OFFERS for x in o] + [x for b in E.BANKS for x in b],
               np.int32),
]  # fmt: skip
lib.four_init(*(_ptr(a) for a in _keep))
LAYOUT = [(k, int(n)) for k, n in (x.split(":") for x in lib.four_layout().decode().split(",") if x)]
STATE = lib.four_state_size()
OBS_DIM = lib.four_obs_dim()
NA = E.NUM_ACTIONS
lib.four_set_threads(int(os.environ.get("CATAN_FOUR_THREADS", os.cpu_count() or 1)))


def pack(g: E.Game) -> np.ndarray:
    r = g.rules
    pad = lambda xs, k, fill=0: list(xs) + [fill] * (k - len(xs))  # noqa: E731
    flat = lambda rows: [x for row in rows for x in row]  # noqa: E731
    v = {
        "n": [g.n], "vp_to_win": [r.vp_to_win], "discard_limit": [r.discard_limit],
        "friendly": [int(r.friendly_robber)], "friendly_max": [r.friendly_robber_max_vp],
        "balanced": [int(r.balanced_dice)], "max_offers": [r.max_offers],
        "max_turns": [r.max_turns], "hex_res": g.board.hex_resource, "hex_num": g.board.hex_number,
        "vport": g.board.vertex_port, "hand": pad(flat(g.hand), 20), "dev": pad(flat(g.dev), 20),
        "dev_new": pad(flat(g.dev_new), 20), "played": pad(flat(g.played), 20), "left": pad(flat(g.left), 12),
        "discard_left": pad(g.discard_left, 4), "road_len": pad(g.road_len, 4),
        "answers": [int(g.answers[q]) if q in g.answers else -1 for q in range(4)], "bank": g.bank,
        "deck_n": [len(g.deck)], "deck": pad(g.deck, 25), "dice_n": [len(g.dice_deck)], "dice": pad(g.dice_deck, 36),
        "node_owner": g.node_owner, "node_level": g.node_level, "edge_owner": g.edge_owner, "robber": [g.robber],
        "setup_i": [g.setup_i], "phase": [g.phase], "cur": [g.cur], "decision": [g.decision], "turn": [g.turn],
        "dev_played": [int(g.dev_played)], "rolled": [int(g.rolled)], "free_roads": [g.free_roads], "ret": [g.ret],
        "last_settle": [g.last_settle], "lr": [g.lr], "la": [g.la], "winner": [g.winner], "last_roll": [g.last_roll],
        "offers": [g.offers], "offer_n": [g.offer[0] if g.offer else 0], "offer_g": [g.offer[1] if g.offer else 0],
        "offer_t": [g.offer[2] if g.offer else 0],
    }  # fmt: skip
    return np.concatenate([np.asarray(v[k], np.int32).reshape(n) for k, n in LAYOUT])


def fields(st: np.ndarray) -> dict:
    out, o = {}, 0
    for k, n in LAYOUT:
        out[k] = st[o : o + n]
        o += n
    return out


def unpack(st: np.ndarray, seed: int = 0) -> E.Game:
    f = fields(st)
    n = int(f["n"][0])
    rules = E.Rules(players=n, vp_to_win=int(f["vp_to_win"][0]), discard_limit=int(f["discard_limit"][0]),
                    friendly_robber=bool(f["friendly"][0]), friendly_robber_max_vp=int(f["friendly_max"][0]),
                    balanced_dice=bool(f["balanced"][0]), max_offers=int(f["max_offers"][0]),
                    max_turns=int(f["max_turns"][0]))  # fmt: skip
    ports = [(e, int(f["vport"][T.edge_vertices[e][0]])) for e in T.port_slots]
    board = Board(tuple(int(x) for x in f["hex_res"]), tuple(int(x) for x in f["hex_num"]), tuple(ports))
    g = E.Game(rules, seed=seed, board=board)
    rows = lambda k, w: [list(map(int, f[k][q * w : q * w + w])) for q in range(n)]  # noqa: E731
    g.hand, g.dev, g.dev_new, g.played = (rows(k, 5) for k in ("hand", "dev", "dev_new", "played"))
    g.left = rows("left", 3)
    g.discard_left, g.road_len = list(map(int, f["discard_left"][:n])), list(map(int, f["road_len"][:n]))
    g.answers = {q: bool(f["answers"][q]) for q in range(n) if f["answers"][q] >= 0}
    g.bank = list(map(int, f["bank"]))
    g.deck = list(map(int, f["deck"][: f["deck_n"][0]]))
    g.dice_deck = list(map(int, f["dice"][: f["dice_n"][0]]))
    g.node_owner, g.node_level = list(map(int, f["node_owner"])), list(map(int, f["node_level"]))
    g.edge_owner = list(map(int, f["edge_owner"]))
    for k in ("robber", "setup_i", "phase", "cur", "decision", "turn", "free_roads", "ret", "last_settle", "lr",
              "la", "winner", "last_roll", "offers"):  # fmt: skip
        setattr(g, k, int(f[k][0]))
    g.dev_played, g.rolled = bool(f["dev_played"][0]), bool(f["rolled"][0])
    g.offer = (int(f["offer_n"][0]), int(f["offer_g"][0]), int(f["offer_t"][0])) if f["offer_n"][0] else None
    return g


def legal(st: np.ndarray) -> np.ndarray:
    m = np.zeros(NA, np.uint8)
    lib.four_legal(_ptr(st), _ptr(m))
    return m.astype(bool)


def apply(st: np.ndarray, a: int, seed: int = 0) -> np.ndarray:
    out = np.ascontiguousarray(st, np.int32).copy()
    lib.four_apply(_ptr(out), int(a), seed)
    return out


def observe(st: np.ndarray, me: int) -> np.ndarray:
    out = np.zeros(OBS_DIM, np.float32)
    lib.four_observe(_ptr(st), int(me), _ptr(out))
    return out


def new_states(n: int, seed: int, rules: E.Rules = E.COLONIST_4P) -> np.ndarray:
    rng = random.Random(seed)
    return np.stack([pack(E.Game(rules, seed=rng.randrange(1 << 62))) for _ in range(n)])


class Envs:
    """Many games as rows of packed states, stepped together."""

    def __init__(self, states: np.ndarray, seed: int = 0):
        self.st = np.ascontiguousarray(states, np.int32)
        self.n = len(self.st)
        self.rng = np.random.default_rng(seed)
        self.masks = np.zeros((self.n, NA), np.uint8)
        self.obs = np.zeros((self.n, OBS_DIM), np.float32)
        self.info = np.zeros((self.n, 5), np.int32)
        self.result = np.zeros((self.n, 4), np.float32)
        self.refresh()

    def refresh(self) -> None:
        lib.four_env_info(_ptr(self.st), self.n, _ptr(self.masks), _ptr(self.obs), _ptr(self.info), _ptr(self.result))

    def step(self, acts: np.ndarray) -> None:
        seeds = self.rng.integers(0, 2**63, self.n, dtype=np.uint64)
        lib.four_env_apply(_ptr(self.st), self.n, _ptr(np.ascontiguousarray(acts, np.int32)), _ptr(seeds))
        self.refresh()

    @property
    def decision(self):
        return self.info[:, 0]

    @property
    def over(self):
        return self.info[:, 1] == E.OVER


class Pool:
    """Max-n searches for many positions at once; the net is called on all waiting leaves in one batch.
    ``evaluate(obs, masks) -> (priors, values with the mover first)``."""

    def __init__(self, n: int, c_puct: float = 1.5):
        self.n = n
        self.h = lib.four_pool_new(n, c_puct)
        self.obs = np.zeros((n, OBS_DIM), np.float32)
        self.masks = np.zeros((n, NA), np.uint8)
        self.need = np.zeros(n, np.uint8)

    def __del__(self):
        if getattr(self, "h", None):
            lib.four_pool_free(self.h)

    def run(self, states: np.ndarray, rows, sims: int, evaluate, seed: int = 0) -> list[dict]:
        rows = list(rows)
        for k, i in enumerate(rows):
            lib.four_pool_root(self.h, k, _ptr(np.ascontiguousarray(states[i], np.int32)), sims, seed + 7919 * k)
        for k in range(len(rows), self.n):
            lib.four_pool_root(self.h, k, _ptr(np.ascontiguousarray(states[rows[0]], np.int32)), 0, 0)
        while lib.four_pool_select(self.h, _ptr(self.obs), _ptr(self.masks), _ptr(self.need)):
            idx = np.flatnonzero(self.need)
            pri, val = evaluate(self.obs[idx], self.masks[idx].astype(bool))
            P = np.zeros((self.n, NA), np.float32)
            V = np.zeros((self.n, 4), np.float32)
            P[idx], V[idx, : val.shape[1]] = pri, val
            lib.four_pool_backup(self.h, _ptr(P), _ptr(V), _ptr(self.need))
        out = []
        for k in range(len(rows)):
            vis, q, v = np.zeros(NA, np.int32), np.zeros(NA, np.float32), np.zeros(4, np.float32)
            lib.four_pool_result(self.h, k, _ptr(vis), _ptr(q), _ptr(v))
            out.append({"visits": vis, "q": q, "value": v})
        return out
