"""Batched C environment (``catan_vec.c``) for GPU self-play: many games stepped in parallel.

Observations and the 311-action space are the same as ``catan1v1.rl.encoding`` and
``catan1v1.rl.action_space``; single-choice moves are applied automatically.
"""

from __future__ import annotations

import ctypes
import os
import subprocess

import numpy as np

from ..rules import COLONIST_1V1, Rules
from . import _DIR, _rules_vec, _topology
from . import params as heuristic_params

_SRC = os.path.join(_DIR, "catan_vec.c")
_LIB = os.path.join(_DIR, "_catan_vec.so")
NUM_ACTIONS = 311
OBS_SIZE = 906
FLAT_SIZE = 512
_lib = None
_I = ctypes.POINTER(ctypes.c_int)


def _build() -> None:
    cc = os.environ.get("CC", "cc")
    tmp = f"{_LIB}.{os.getpid()}"
    cmd = [cc, "-O3", "-march=native", "-ffp-contract=off", "-fopenmp", "-shared", "-fPIC", "-o", tmp, _SRC, "-lm"]
    subprocess.check_call(cmd)
    os.replace(tmp, _LIB)


def lib():
    global _lib
    if _lib is None:
        srcs = (_SRC, os.path.join(_DIR, "catan_fast.c"))
        if not os.path.exists(_LIB) or any(os.path.getmtime(_LIB) < os.path.getmtime(f) for f in srcs):
            _build()
        _lib = ctypes.CDLL(_LIB)
        _lib.cv_reset.argtypes = [ctypes.c_int, _I, ctypes.POINTER(ctypes.c_uint64)]
        _lib.cv_clone.argtypes = [ctypes.c_int, _I, _I, ctypes.POINTER(ctypes.c_uint64), _I]
    return _lib


def lib_jv() -> bool:
    """Whether the shared pool currently uses jvstokes's rules."""
    return bool(lib().cv_jv())


def _p(a: np.ndarray):
    return a.ctypes.data_as(ctypes.c_void_p)


def configure(rules: Rules) -> None:
    rv = _rules_vec(rules)
    topo = _topology()
    lib().cf_init((ctypes.c_int * len(topo))(*topo), (ctypes.c_int * len(rv))(*rv))


class VecEnv:
    """Games ``base .. base+n-1`` of the shared C pool; ids passed to methods are pool ids.

    ``jv`` (one setting for the whole pool) enables jvstokes's robber and bank-trade rules.
    """

    def __init__(
        self, n: int, rules: Rules = COLONIST_1V1, jv: bool = False, threads: int | None = None, seed: int = 0,
        base: int = 0,
    ):  # fmt: skip
        L = lib()
        configure(rules)
        L.cv_setup(base + n, int(jv))
        L.cv_threads(threads or os.cpu_count() or 1)
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.all = np.arange(base, base + n, dtype=np.int32)

    def reset(self, ids: np.ndarray | None = None) -> None:
        ids = self.all if ids is None else np.ascontiguousarray(ids, dtype=np.int32)
        seeds = self.rng.integers(0, 2**63, size=len(ids), dtype=np.uint64)
        lib().cv_reset(len(ids), ids.ctypes.data_as(_I), seeds.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)))

    def observe(self, ids: np.ndarray | None = None, obs=None, mask=None):
        ids = self.all if ids is None else np.ascontiguousarray(ids, dtype=np.int32)
        k = len(ids)
        obs = np.empty((k, OBS_SIZE), np.float32) if obs is None else obs
        mask = np.empty((k, NUM_ACTIONS), np.bool_) if mask is None else mask
        dec = np.empty(k, np.int32)
        lib().cv_observe(k, _p(ids), _p(obs), _p(mask), _p(dec))
        return obs, mask, dec

    def observe_as(self, ids: np.ndarray, players: np.ndarray) -> np.ndarray:
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        players = np.ascontiguousarray(players, dtype=np.int32)
        obs = np.empty((len(ids), OBS_SIZE), np.float32)
        lib().cv_observe_as(len(ids), _p(ids), _p(players), _p(obs))
        return obs

    def step(self, ids: np.ndarray, acts: np.ndarray) -> np.ndarray:
        """Returns per env: -2 illegal (not applied), -1 ongoing, 0/1 winner, 2 draw."""
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        acts = np.ascontiguousarray(acts, dtype=np.int32)
        out = np.empty(len(ids), np.int32)
        lib().cv_step(len(ids), _p(ids), _p(acts), _p(out))
        return out

    def heuristic(self, ids: np.ndarray, params) -> np.ndarray:
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        pv = np.ascontiguousarray(params, dtype=np.float64)
        acts = np.empty(len(ids), np.int32)
        lib().cv_heuristic(len(ids), _p(ids), _p(pv), _p(acts))
        return acts

    def set_flat(self, id: int, flat, traded_for=None) -> None:
        """Load a ``pack_state`` vector (and same-turn bank receipts) into pool game ``id``."""
        f = np.zeros(FLAT_SIZE, np.int32)
        f[: len(flat)] = flat
        t = None if traded_for is None else np.ascontiguousarray(traded_for, dtype=np.int32)
        lib().cv_set_flat(int(id), f.ctypes.data_as(_I), None if t is None else t.ctypes.data_as(_I))

    def clone(self, src: np.ndarray, dst: np.ndarray, viewer: np.ndarray | None = None, seeds=None) -> None:
        """Copy games ``src`` into ``dst``; ``viewer >= 0`` resamples what that player cannot see.

        Equal ``seeds`` give equal dice/steal outcomes (common random numbers across copies).
        """
        src = np.ascontiguousarray(src, dtype=np.int32)
        dst = np.ascontiguousarray(dst, dtype=np.int32)
        v = np.full(len(src), -1, np.int32) if viewer is None else np.ascontiguousarray(viewer, dtype=np.int32)
        if seeds is None:
            seeds = self.rng.integers(0, 2**63, size=len(src), dtype=np.uint64)
        seeds = np.ascontiguousarray(seeds, dtype=np.uint64)
        lib().cv_clone(
            len(src), src.ctypes.data_as(_I), dst.ctypes.data_as(_I),
            seeds.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), v.ctypes.data_as(_I),
        )  # fmt: skip

    def info(self, ids: np.ndarray | None = None) -> np.ndarray:
        """Rows of (turn, vp0, vp1, phase)."""
        ids = self.all if ids is None else np.ascontiguousarray(ids, dtype=np.int32)
        out = np.empty((len(ids), 4), np.int32)
        lib().cv_info(len(ids), _p(ids), _p(out))
        return out


def flat_mask(flat: list) -> np.ndarray:
    f = np.asarray(flat + [0] * (FLAT_SIZE - len(flat)), np.int32)
    m = np.empty(NUM_ACTIONS, np.bool_)
    lib().cv_flat_mask(_p(f), _p(m))
    return m


def flat_encode(flat: list, player: int) -> np.ndarray:
    f = np.asarray(flat + [0] * (FLAT_SIZE - len(flat)), np.int32)
    x = np.empty(OBS_SIZE, np.float32)
    lib().cv_flat_encode(_p(f), player, _p(x))
    return x


__all__ = ["VecEnv", "configure", "flat_encode", "flat_mask", "heuristic_params", "NUM_ACTIONS", "OBS_SIZE"]
