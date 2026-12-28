"""Python side of the batched Gumbel search in ``core.cpp``.

A ``SearchPool`` holds ``n`` searches. ``collect`` returns the positions the network must evaluate (observation
rows and legal masks), ``apply`` feeds back its logits and values; ``run(evaluator)`` loops until all are done.
"""

from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass, fields

import numpy as np

from . import engine as E

lib = E.lib
_vp, _int, _dbl = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
_i8p, _i32p, _f32p, _u8p, _f64p = E._i8p, E._i32p, E._f32p, E._u8p, E._f64p

for _name, _res, _args in (
    ("search_cfg_layout", ctypes.c_char_p, ()), ("search_cfg_dim", _int, ()), ("search_cfg_defaults", None, (_f64p,)),
    ("search_create", _vp, (_int, _f64p)), ("search_free", None, (_vp,)), ("search_max_rows", _int, (_vp,)),
    ("search_configure", None, (_vp, _f64p)), ("search_set_root", _int, (_vp, _int, _vp, _int)),
    ("search_set_roots_venv", None, (_vp, _vp, _i32p, _int)),
    ("search_set_vp_belief", None, (_vp, _int, _f64p, _int)),
    ("search_set_dev_belief", None, (_vp, _int, _i8p, _f64p, _int)),
    ("search_set_opp_puct", None, (_vp, _int, _dbl)), ("search_deactivate", None, (_vp, _int)),
    ("search_collect", _int, (_vp, _f32p, _u8p, _i32p)), ("search_apply", None, (_vp, _f32p, _f32p)),
    ("search_done", _int, (_vp, _int)), ("search_num_running", _int, (_vp,)),
    ("search_result", _int, (_vp, _int, _i32p, _f32p, _f32p)), ("search_stats", None, (_vp, _int, _f64p)),
    ("search_check", _int, (_vp, _int)), ("search_world_state", _int, (_vp, _int, _int, _i32p)),
    ("search_root", _int, (_vp, _int, _i32p, _f64p, _f64p, _f64p)),
    ("search_tree", _int, (_vp, _int, _int, _i32p, _i32p, _i8p, _i8p, _i32p, _f32p)),
):  # fmt: skip
    E._sig(_name, _res, *_args)

CFG_FIELDS = lib.search_cfg_layout().decode().split(",")
_DEFAULTS = np.zeros(len(CFG_FIELDS))
lib.search_cfg_defaults(_DEFAULTS.ctypes.data_as(_f64p))
_D = dict(zip(CFG_FIELDS, _DEFAULTS))
STAT_FIELDS = [
    "sims", "net_rows", "nodes", "chance_nodes", "worlds", "max_depth", "mean_depth", "collisions",
    "halving_waits", "root_value", "root_search_value", "tree_bytes",
]  # fmt: skip


@dataclass
class SearchConfig:
    sims: int = int(_D["sims"])
    c_puct: float = _D["c_puct"]
    gumbel: int = int(_D["gumbel"])  # Gumbel root with sequential halving; 0: PUCT root
    gumbel_m: int = int(_D["gumbel_m"])  # root moves considered at first
    gumbel_scale: float = _D["gumbel_scale"]  # 0: no root noise (play the best move)
    c_visit: float = _D["c_visit"]
    c_scale: float = _D["c_scale"]
    dets: int = int(_D["dets"])  # deals of the opponent's hidden dev cards
    pending: int = int(_D["pending"])  # leaves per search per network batch
    seed: int = int(_D["seed"])
    threads: int = int(_D["threads"])
    dirichlet_alpha: float = _D["dirichlet_alpha"]
    dirichlet_frac: float = _D["dirichlet_frac"]
    fpu_reduction: float = _D["fpu_reduction"]
    chance_sampled: int = int(_D["chance_sampled"])
    obs_version: int = 2
    q_span: float = _D["q_span"]  # > 0: fixed Q range in the root's sigma (2 for values in [-1, 1]); 0: min-max

    def array(self) -> np.ndarray:
        assert {f.name for f in fields(self)} == set(CFG_FIELDS)
        return np.array([float(getattr(self, k)) for k in CFG_FIELDS])


def bucket(n: int, lo: int = 64) -> int:
    return max(lo, 1 << max(0, n - 1).bit_length())


class SearchPool:
    def __init__(self, n: int, config: SearchConfig | None = None):
        self.n, self.config = n, config or SearchConfig()
        assert self.config.obs_version == 2
        self._h = lib.search_create(n, self.config.array().ctypes.data_as(_f64p))
        self.max_rows = lib.search_max_rows(self._h)
        self._max_pending = self.config.pending
        rows = bucket(self.max_rows)
        self.obs = np.zeros((rows, E.OBS_DIM), np.float32)
        self.mask = np.zeros((rows, E.NUM_ACTIONS), np.uint8)
        self.row_search = np.zeros(rows, np.int32)
        self.rows = 0
        self._visits = np.zeros(E.NUM_ACTIONS, np.int32)
        self._q = np.zeros(E.NUM_ACTIONS, np.float32)
        self._policy = np.zeros(E.NUM_ACTIONS, np.float32)
        self._stats = np.zeros(len(STAT_FIELDS))

    def configure(self, config: SearchConfig):
        assert config.pending <= self._max_pending, "pending cannot grow past the buffer size"
        self.config = config
        lib.search_configure(self._h, config.array().ctypes.data_as(_f64p))

    def set_root(self, i: int, game: E.Game, observer: int | None = None) -> int:
        return lib.search_set_root(self._h, i, game._h, game.decision if observer is None else observer)

    def set_roots_venv(self, env: E.VecEnv, env_idx: np.ndarray):
        idx = np.ascontiguousarray(env_idx, np.int32)
        assert len(idx) <= self.n
        lib.search_set_roots_venv(self._h, env._h, idx.ctypes.data_as(_i32p), len(idx))

    def set_vp_belief(self, i: int, probs) -> bool:
        p = np.ascontiguousarray([] if probs is None else probs, np.float64)
        lib.search_set_vp_belief(self._h, i, p.ctypes.data_as(_f64p), len(p))
        return True

    def set_dev_belief(self, i: int, belief) -> bool:
        """Deal the opponent's hidden dev cards from ``(hands[k, 5], probs[k])`` (None: uniformly)."""
        if belief is None:
            lib.search_set_dev_belief(self._h, i, None, None, 0)
            return True
        h = np.ascontiguousarray(belief[0], np.int8)
        p = np.ascontiguousarray(belief[1], np.float64)
        lib.search_set_dev_belief(self._h, i, h.ctypes.data_as(_i8p), p.ctypes.data_as(_f64p), len(p))
        return True

    def set_opp_puct(self, scale: float, i: int | None = None) -> bool:
        for j in range(self.n) if i is None else (i,):
            lib.search_set_opp_puct(self._h, j, float(scale))
        return True

    def deactivate(self, i: int):
        lib.search_deactivate(self._h, i)

    def collect(self) -> int:
        self.rows = lib.search_collect(self._h, self.obs.ctypes.data_as(_f32p), self.mask.ctypes.data_as(_u8p),
                                       self.row_search.ctypes.data_as(_i32p))  # fmt: skip
        return self.rows

    def apply(self, logits: np.ndarray, values: np.ndarray):
        lg = np.ascontiguousarray(logits[: self.rows], np.float32)
        v = np.ascontiguousarray(values[: self.rows], np.float32)
        assert lg.shape == (self.rows, E.NUM_ACTIONS) and v.shape == (self.rows,)
        lib.search_apply(self._h, lg.ctypes.data_as(_f32p), v.ctypes.data_as(_f32p))
        self.rows = 0

    def run(self, evaluator, on_batch=None) -> dict:
        """Search to the end. ``on_batch(rows so far)`` is called after each net batch; an exception raised there
        abandons the search (the next ``set_root`` starts afresh)."""
        t_eval = t_tree = 0.0
        batches = total = 0
        while True:
            t0 = time.perf_counter()
            n = self.collect()
            t1 = time.perf_counter()
            t_tree += t1 - t0
            if n == 0:
                break
            logits, values = evaluator(self.obs, self.mask, n)
            t2 = time.perf_counter()
            self.apply(logits, values)
            t_eval += t2 - t1
            t_tree += time.perf_counter() - t2
            batches, total = batches + 1, total + n
            if on_batch is not None:
                on_batch(total)
        return {"eval_s": t_eval, "tree_s": t_tree, "batches": batches, "rows": total}

    def running(self) -> int:
        return lib.search_num_running(self._h)

    def done(self, i: int) -> bool:
        return bool(lib.search_done(self._h, i))

    def action(self, i: int) -> int:
        return lib.search_result(self._h, i, None, None, None)

    def result(self, i: int) -> dict:
        a = lib.search_result(self._h, i, self._visits.ctypes.data_as(_i32p), self._q.ctypes.data_as(_f32p),
                              self._policy.ctypes.data_as(_f32p))  # fmt: skip
        return {"action": a, "visits": self._visits.copy(), "q": self._q.copy(), "policy": self._policy.copy()}

    def stats(self, i: int) -> dict:
        lib.search_stats(self._h, i, self._stats.ctypes.data_as(_f64p))
        return {k: float(v) for k, v in zip(STAT_FIELDS, self._stats)}

    def check(self, i: int) -> int:
        return lib.search_check(self._h, i)

    def world_state(self, i: int, world: int) -> dict | None:
        arr = np.zeros(E.STATE_SIZE, np.int32)
        return None if lib.search_world_state(self._h, i, world, arr.ctypes.data_as(_i32p)) else E.decode_state(arr)

    def root(self, i: int) -> dict:
        n = lib.search_root(self._h, i, None, None, None, None)
        action, prior, noise, info = np.zeros(n, np.int32), np.zeros(n), np.zeros(n), np.zeros(2)
        lib.search_root(self._h, i, action.ctypes.data_as(_i32p), prior.ctypes.data_as(_f64p),
                        noise.ctypes.data_as(_f64p), info.ctypes.data_as(_f64p))  # fmt: skip
        return {"action": action, "prior": prior, "gumbel": noise, "player": int(info[0]), "value": float(info[1])}

    def tree(self, i: int, world: int) -> dict | None:
        n = lib.search_tree(self._h, i, world, None, None, None, None, None, None)
        if n < 0:
            return None
        out = {"parent": np.zeros(n, np.int32), "action": np.zeros(n, np.int32), "kind": np.zeros(n, np.int8),
               "player": np.zeros(n, np.int8), "visits": np.zeros(n, np.int32), "w0": np.zeros(n, np.float32)}  # noqa: E501  # fmt: skip
        lib.search_tree(
            self._h, i, world, out["parent"].ctypes.data_as(_i32p), out["action"].ctypes.data_as(_i32p),
            out["kind"].ctypes.data_as(_i8p), out["player"].ctypes.data_as(_i8p),
            out["visits"].ctypes.data_as(_i32p), out["w0"].ctypes.data_as(_f32p),
        )  # fmt: skip
        return out

    def close(self):
        if getattr(self, "_h", None):
            lib.search_free(self._h)
            self._h = None

    def __del__(self):
        self.close()


class UniformEvaluator:
    def __init__(self, value: float = 0.0):
        self.value = value

    def __call__(self, obs, mask, n):
        return np.zeros((n, E.NUM_ACTIONS), np.float32), np.full(n, self.value, np.float32)


class SearchPlayer:
    """Moves by search for a batch of ``VecEnv`` games (``__call__``) or a single ``Game`` (``act``)."""

    def __init__(self, evaluator, config: SearchConfig | None = None, max_searches: int = 256):
        self.evaluator, self.config = evaluator, config or SearchConfig()
        self.pool = SearchPool(max_searches, self.config)
        self._single: SearchPool | None = None
        self.use_belief = False
        self.moves = self.sims = 0
        self.wall = 0.0

    def __call__(self, env: E.VecEnv, obs: np.ndarray, mask: np.ndarray, idx: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        self.pool.set_roots_venv(env, idx)
        self.pool.run(self.evaluator)
        acts = np.array([self.pool.action(j) for j in range(len(idx))], np.int32)
        self.sims += sum(int(self.pool.stats(j)["sims"]) for j in range(len(idx)))
        self.moves += len(idx)
        self.wall += time.perf_counter() - t0
        assert mask[idx, acts].all(), "search returned an illegal move"
        return acts

    def act(self, game: E.Game, return_result: bool = False):
        if self._single is None:
            self._single = SearchPool(1, self.config)
        self._single.set_vp_belief(0, getattr(game, "vp_belief", None) if self.use_belief else None)
        self._single.set_root(0, game)
        self._single.run(self.evaluator)
        if return_result:
            return {**self._single.result(0), **self._single.stats(0)}
        return self._single.action(0)

    def summary(self) -> dict:
        return {"moves": self.moves, "mean_sims_per_move": self.sims / max(1, self.moves),
                "moves_per_s": self.moves / max(self.wall, 1e-9)}  # fmt: skip
