"""Python side of ``core.cpp``: single games (``Game``), batches of games (``VecEnv``) and the fixed layouts."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from dataclasses import dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LIB_NAME = "_core.dll" if os.name == "nt" else "_core.so"


def build(out: str | None = None) -> str:
    """Compile ``core.cpp`` into a shared library (g++/clang++ with C++17)."""
    out = out or os.path.join(HERE, LIB_NAME)
    cxx = os.environ.get("CXX", "c++")
    flags = ["-O3", "-std=c++17", "-shared", "-fvisibility=hidden"]
    flags += ["-static", "-D_USE_MATH_DEFINES", "-march=x86-64-v2"] if os.name == "nt" else ["-fPIC", "-march=native"]
    subprocess.run([cxx, *flags, "-o", out, os.path.join(HERE, "core.cpp"), "-lpthread"], check=True)
    return out


def _load() -> ctypes.CDLL:
    path = os.environ.get("CATAN_CORE_LIB") or os.path.join(HERE, LIB_NAME)
    src = os.path.join(HERE, "core.cpp")
    stale = os.path.exists(src) and os.path.exists(path) and os.path.getmtime(src) > os.path.getmtime(path)
    if (not os.path.exists(path) or stale) and not getattr(sys, "frozen", False) and "CATAN_CORE_LIB" not in os.environ:
        build(path)
    return ctypes.CDLL(os.path.abspath(path))


lib = _load()
_vp = ctypes.c_void_p
_i8p = ctypes.POINTER(ctypes.c_int8)
_i32p = ctypes.POINTER(ctypes.c_int32)
_f32p = ctypes.POINTER(ctypes.c_float)
_u8p = ctypes.POINTER(ctypes.c_uint8)
_f64p = ctypes.POINTER(ctypes.c_double)
_u64 = ctypes.c_uint64
_int = ctypes.c_int


def _sig(name, res, *args):
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = res, list(args)


for _name, _res, _args in (
    ("catan_obs_dim", _int, ()), ("catan_priv_dim", _int, ()), ("catan_final_dim", _int, ()),
    ("catan_num_actions", _int, ()), ("catan_info_dim", _int, ()), ("catan_cfg_dim", _int, ()),
    ("catan_state_size", _int, ()), ("catan_state_layout", ctypes.c_char_p, ()),
    ("catan_feature_layout", ctypes.c_char_p, ()), ("catan_feature_dims", None, (_i32p,)),
    ("catan_topology", None, (_i32p, _i32p, _f64p, _f64p, _i32p)),
    ("game_new", _vp, (_u64, _i32p)), ("game_free", None, (_vp,)), ("game_clone", _vp, (_vp,)),
    ("game_copy", None, (_vp, _vp)), ("game_reset", None, (_vp,)), ("game_seed", None, (_vp, _u64)),
    ("game_legal", _int, (_vp, _u8p)), ("game_apply", None, (_vp, _int)), ("game_auto_forced", None, (_vp,)),
    ("game_obs", None, (_vp, _int, _f32p)), ("game_priv", None, (_vp, _int, _f32p)),
    ("game_info", None, (_vp, _i32p)), ("game_final", None, (_vp, _i32p)), ("game_decision", _int, (_vp,)),
    ("game_phase", _int, (_vp,)), ("game_winner", _int, (_vp,)), ("game_public_vp", _int, (_vp, _int)),
    ("game_total_vp", _int, (_vp, _int)), ("game_longest_road", _int, (_vp, _int)),
    ("game_next_roll_dist", None, (_vp, _int, _f64p)), ("game_get_state", None, (_vp, _i32p)),
    ("game_set_state", None, (_vp, _i32p)), ("game_set_config", None, (_vp, _i32p)),
    ("game_determinize", None, (_vp, _int, _u64)), ("game_chance_outcomes", _int, (_vp, _int, _i32p, _f64p)),
    ("game_apply_outcome", _int, (_vp, _int, _int)),
    ("venv_create", _vp, (_int, _u64, _i32p, _int)), ("venv_free", None, (_vp,)),
    ("venv_reset_ex", None, (_vp, _f32p, _u8p, _i32p, _f32p, _i32p)),
    ("venv_step_ex", None, (_vp, _i32p, _f32p, _u8p, _i32p, _i32p, _i32p, _f32p, _i32p, _i32p)),
    ("venv_obs", None, (_vp, _f32p)), ("venv_get_state", None, (_vp, _int, _i32p)),
    ("venv_set_states", None, (_vp, _i32p, _int, _i32p, ctypes.POINTER(_u64), _i32p, _f32p, _u8p, _i32p, _i32p)),
    ("venv_set_vp_belief", None, (_vp, _f64p, _int)),
):  # fmt: skip
    _sig(_name, _res, *_args)

NUM_ACTIONS = lib.catan_num_actions()
INFO_DIM = lib.catan_info_dim()
STATE_SIZE = lib.catan_state_size()
F_PRIV = lib.catan_priv_dim()
FINAL_DIM = lib.catan_final_dim()


@dataclass(frozen=True)
class ObsDims:
    version: int
    num_nodes: int
    f_node: int
    num_edges: int
    f_edge: int
    num_tiles: int
    f_tile: int
    f_glob: int

    @property
    def node_size(self) -> int:
        return self.num_nodes * self.f_node

    @property
    def edge_size(self) -> int:
        return self.num_edges * self.f_edge

    @property
    def tile_size(self) -> int:
        return self.num_tiles * self.f_tile

    @property
    def glob_offset(self) -> int:
        return self.node_size + self.edge_size + self.tile_size

    @property
    def obs_dim(self) -> int:
        return self.glob_offset + self.f_glob


_d = np.zeros(7, np.int32)
lib.catan_feature_dims(_d.ctypes.data_as(_i32p))
OBS_V2 = ObsDims(2, *(int(x) for x in _d))
OBS_DIMS = {2: OBS_V2}
OBS_DIM = OBS_V2.obs_dim
assert OBS_DIM == lib.catan_obs_dim()
NUM_NODES, F_NODE, NUM_EDGES, F_EDGE = OBS_V2.num_nodes, OBS_V2.f_node, OBS_V2.num_edges, OBS_V2.f_edge
NUM_TILES, F_TILE, F_GLOB = OBS_V2.num_tiles, OBS_V2.f_tile, OBS_V2.f_glob
GLOB_OFFSET = OBS_V2.glob_offset


def _blocks(text: str) -> dict[str, dict[str, slice]]:
    out = {}
    for block in text.split(";"):
        name, items = block.split("=")
        out[name], at = {}, 0
        for item in items.split(","):
            key, n = item.split(":")
            out[name][key] = slice(at, at + int(n))
            at += int(n)
    return out


LAYOUT = _blocks(lib.catan_feature_layout().decode())
STATE_FIELDS = [(k, int(n)) for k, n in (x.split(":") for x in lib.catan_state_layout().decode().split(","))]
assert sum(n for _, n in STATE_FIELDS) == STATE_SIZE


def glob_index(name: str) -> int:
    s = LAYOUT["glob"][name]
    assert s.stop - s.start == 1, name
    return GLOB_OFFSET + s.start


A_SETTLE, A_CITY, A_ROAD, A_ROBBER = 0, 54, 108, 180
A_BUYDEV, A_TRADE, A_KNIGHT, A_ROADB, A_YOP, A_MONO = 199, 200, 220, 221, 222, 237
A_ROLL, A_END, A_DISCARD = 242, 243, 244
PHASES = ["setup_settle", "setup_road", "pre_roll", "main", "discard", "robber", "free_road", "over"]
RESOURCES = ["brick", "wood", "sheep", "wheat", "ore"]
DEV_CARDS = ["knight", "vp", "road_building", "year_of_plenty", "monopoly"]
YOP_PAIRS = [(a, b) for a in range(5) for b in range(a, 5)]
TRADE_PAIRS = [(g, t) for g in range(5) for t in range(5) if g != t]


@dataclass
class Config:
    vp_to_win: int = 15
    discard_limit: int = 9
    friendly_robber: int = 1
    friendly_min_vp: int = 3
    dice_mode: int = 1  # 0 fair dice, 1 Colonist's balanced dice, 2 either per game
    max_actions: int = 3000
    port_offset_random: int = 1
    auto_forced: int = 1

    def array(self) -> np.ndarray:
        return np.array([getattr(self, k) for k in self.__dataclass_fields__], np.int32)


def topology() -> dict[str, np.ndarray]:
    out = dict(
        tile_nodes=np.zeros((NUM_TILES, 6), np.int32), edge_nodes=np.zeros((NUM_EDGES, 2), np.int32),
        node_xy=np.zeros((NUM_NODES, 2)), tile_xy=np.zeros((NUM_TILES, 2)), coast=np.zeros(30, np.int32),
    )  # fmt: skip
    lib.catan_topology(*(out[k].ctypes.data_as(_f64p if k.endswith("xy") else _i32p) for k in out))
    return out


def decode_state(arr: np.ndarray) -> dict:
    out, i = {}, 0
    for name, n in STATE_FIELDS:
        out[name] = int(arr[i]) if n == 1 else arr[i : i + n].copy()
        i += n
    return out


def encode_state(d: dict) -> np.ndarray:
    parts = []
    for name, n in STATE_FIELDS:
        v = np.asarray(d[name], np.int32).reshape(-1)
        assert v.size == n, (name, v.size, n)
        parts.append(v)
    return np.concatenate(parts)


def final_targets(final: np.ndarray, player: np.ndarray, turn: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Training targets from ``final`` rows (game result, final buildings) relative to ``player``."""
    final = np.asarray(final)
    p = np.asarray(player).astype(np.int64)[:, None]
    vp = final[:, 1:3]
    node = final[:, INFO_DIM : INFO_DIM + NUM_NODES]
    seat, level = (node - 1) // 2, (node - 1) % 2
    edge = final[:, INFO_DIM + NUM_NODES :]
    out = {
        "vp_margin": np.clip(np.take_along_axis(vp, p, 1)[:, 0] - np.take_along_axis(vp, 1 - p, 1)[:, 0], -15, 15),
        "node": np.where(node == 0, 0, np.where(seat == p, 1 + level, 3 + level)),
        "edge": np.where(edge == 0, 0, np.where(edge - 1 == p, 1, 2)),
        "win": (final[:, 0] == p[:, 0]).astype(np.float32),
    }
    if turn is not None:
        out["turns_left"] = final[:, 3] - np.asarray(turn)
    return out


def action_name(a: int) -> str:
    a = int(a)
    for lo, hi, name in ((A_SETTLE, A_CITY, "settle"), (A_CITY, A_ROAD, "city"), (A_ROAD, A_ROBBER, "road"),
                         (A_ROBBER, A_BUYDEV, "robber")):  # fmt: skip
        if lo <= a < hi:
            return f"{name}({a - lo})"
    if a == A_BUYDEV:
        return "buy_dev"
    if a < A_KNIGHT:
        g, t = TRADE_PAIRS[a - A_TRADE]
        return f"trade({RESOURCES[g]}->{RESOURCES[t]})"
    if a in (A_KNIGHT, A_ROADB, A_ROLL, A_END):
        return {A_KNIGHT: "knight", A_ROADB: "road_building", A_ROLL: "roll", A_END: "end_turn"}[a]
    if a < A_MONO:
        x, y = YOP_PAIRS[a - A_YOP]
        return f"yop({RESOURCES[x]},{RESOURCES[y]})"
    if a < A_ROLL:
        return f"monopoly({RESOURCES[a - A_MONO]})"
    return f"discard({RESOURCES[a - A_DISCARD]})"


def _ptr(a, kind):
    return None if a is None else a.ctypes.data_as(kind)


class VecEnv:
    """``num_envs`` games stepped together; finished games restart automatically."""

    def __init__(self, num_envs: int, seed: int = 0, threads: int = 8, config: Config | None = None,
                 obs_version: int = 2, priv: bool = False):  # fmt: skip
        assert obs_version == 2, "only observation version 2 is supported"
        self.num_envs, self.config, self.dims = num_envs, config or Config(), OBS_V2
        self._h = lib.venv_create(num_envs, seed, self.config.array().ctypes.data_as(_i32p), threads)
        self.obs = np.zeros((num_envs, OBS_DIM), np.float32)
        self.mask = np.zeros((num_envs, NUM_ACTIONS), np.uint8)
        self.player = np.zeros(num_envs, np.int32)
        self.done = np.zeros(num_envs, np.int32)
        self.info = np.zeros((num_envs, INFO_DIM), np.int32)
        self.final = np.zeros((num_envs, FINAL_DIM), np.int32)
        self.turn = np.zeros(num_envs, np.int32)
        self.priv = np.zeros((num_envs, F_PRIV), np.float32) if priv else None
        self._actions = np.zeros(num_envs, np.int32)

    obs_version = 2

    def reset(self):
        lib.venv_reset_ex(self._h, _ptr(self.obs, _f32p), _ptr(self.mask, _u8p), _ptr(self.player, _i32p),
                          _ptr(self.priv, _f32p), _ptr(self.turn, _i32p))  # fmt: skip
        return self.obs, self.mask, self.player

    def step(self, actions: np.ndarray):
        self._actions[:] = actions
        lib.venv_step_ex(
            self._h, _ptr(self._actions, _i32p), _ptr(self.obs, _f32p), _ptr(self.mask, _u8p),
            _ptr(self.player, _i32p), _ptr(self.done, _i32p), _ptr(self.info, _i32p), _ptr(self.priv, _f32p),
            _ptr(self.final, _i32p), _ptr(self.turn, _i32p),
        )  # fmt: skip
        return self.obs, self.mask, self.player, self.done, self.info

    def obs_for(self, version: int) -> np.ndarray:
        assert version == 2
        return self.obs.copy()

    def get_state(self, i: int) -> dict:
        return decode_state(self.get_flat_states([i])[0])

    def get_flat_states(self, idx) -> np.ndarray:
        out = np.zeros((len(idx), STATE_SIZE), np.int32)
        for k, i in enumerate(idx):
            lib.venv_get_state(self._h, int(i), out[k].ctypes.data_as(_i32p))
        return out

    def set_vp_belief(self, probs) -> bool:
        p = np.ascontiguousarray([] if probs is None else probs, np.float64)
        lib.venv_set_vp_belief(self._h, p.ctypes.data_as(_f64p), len(p))
        return True

    def set_states(self, idx, states, seeds, observers=None):
        idx = np.ascontiguousarray(idx, np.int32)
        states = np.ascontiguousarray(states, np.int32)
        seeds = np.ascontiguousarray(seeds, np.uint64)
        assert states.shape == (len(idx), STATE_SIZE) and seeds.shape == (len(idx),)
        if observers is not None:
            observers = np.ascontiguousarray(observers, np.int32)
        if len(idx):
            lib.venv_set_states(
                self._h, idx.ctypes.data_as(_i32p), len(idx), states.ctypes.data_as(_i32p),
                seeds.ctypes.data_as(ctypes.POINTER(_u64)), _ptr(observers, _i32p), _ptr(self.obs, _f32p),
                _ptr(self.mask, _u8p), _ptr(self.player, _i32p), _ptr(self.turn, _i32p),
            )  # fmt: skip

    def close(self):
        if getattr(self, "_h", None):
            lib.venv_free(self._h)
            self._h = None

    def __del__(self):
        self.close()


class Game:
    """One game. ``decision`` is the seat to move; actions are ids in ``range(NUM_ACTIONS)``."""

    def __init__(self, seed: int = 0, config: Config | None = None, _handle=None):
        self.config = config or Config()
        self._h = _handle if _handle is not None else lib.game_new(seed, self.config.array().ctypes.data_as(_i32p))
        self._mask = np.zeros(NUM_ACTIONS, np.uint8)

    def clone(self) -> Game:
        return Game(config=self.config, _handle=lib.game_clone(self._h))

    def copy_from(self, other: Game):
        lib.game_copy(self._h, other._h)

    def reset(self):
        lib.game_reset(self._h)

    def seed(self, s: int):
        lib.game_seed(self._h, s)

    def legal(self) -> np.ndarray:
        lib.game_legal(self._h, self._mask.ctypes.data_as(_u8p))
        return self._mask.copy()

    def legal_actions(self) -> np.ndarray:
        return np.flatnonzero(self.legal())

    def apply(self, a: int):
        lib.game_apply(self._h, int(a))

    def auto_forced(self):
        lib.game_auto_forced(self._h)

    def obs(self, player: int | None = None, version: int = 2) -> np.ndarray:
        assert version == 2
        out = np.zeros(OBS_DIM, np.float32)
        lib.game_obs(self._h, self.decision if player is None else player, out.ctypes.data_as(_f32p))
        return out

    def priv(self, player: int | None = None) -> np.ndarray:
        out = np.zeros(F_PRIV, np.float32)
        lib.game_priv(self._h, self.decision if player is None else player, out.ctypes.data_as(_f32p))
        return out

    def info(self) -> np.ndarray:
        out = np.zeros(INFO_DIM, np.int32)
        lib.game_info(self._h, out.ctypes.data_as(_i32p))
        return out

    def final(self) -> np.ndarray:
        out = np.zeros(FINAL_DIM, np.int32)
        lib.game_final(self._h, out.ctypes.data_as(_i32p))
        return out

    @property
    def decision(self) -> int:
        return lib.game_decision(self._h)

    @property
    def phase(self) -> int:
        return lib.game_phase(self._h)

    @property
    def winner(self) -> int:
        return lib.game_winner(self._h)

    @property
    def over(self) -> bool:
        return self.phase == 7

    def public_vp(self, p: int) -> int:
        return lib.game_public_vp(self._h, p)

    def total_vp(self, p: int) -> int:
        return lib.game_total_vp(self._h, p)

    def longest_road(self, p: int) -> int:
        return lib.game_longest_road(self._h, p)

    def next_roll_dist(self, roller: int) -> np.ndarray:
        out = np.zeros(11)
        lib.game_next_roll_dist(self._h, roller, out.ctypes.data_as(_f64p))
        return out

    def determinize(self, observer: int, seed: int):
        lib.game_determinize(self._h, observer, seed)

    def chance_outcomes(self, a: int) -> tuple[np.ndarray, np.ndarray]:
        codes, probs = np.zeros(11, np.int32), np.zeros(11)
        n = lib.game_chance_outcomes(self._h, int(a), codes.ctypes.data_as(_i32p), probs.ctypes.data_as(_f64p))
        return codes[:n].copy(), probs[:n].copy()

    def apply_outcome(self, a: int, outcome: int) -> bool:
        return lib.game_apply_outcome(self._h, int(a), int(outcome)) == 0

    def flat(self) -> np.ndarray:
        arr = np.zeros(STATE_SIZE, np.int32)
        lib.game_get_state(self._h, arr.ctypes.data_as(_i32p))
        return arr

    def set_flat(self, arr: np.ndarray):
        lib.game_set_state(self._h, np.ascontiguousarray(arr, np.int32).ctypes.data_as(_i32p))

    def state(self) -> dict:
        return decode_state(self.flat())

    def set_state(self, d: dict):
        self.set_flat(encode_state(d))

    def __del__(self):
        if getattr(self, "_h", None):
            lib.game_free(self._h)
            self._h = None
