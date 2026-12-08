import random

import numpy as np
import pytest

from catan1v1.fast import pack_state, vec
from catan1v1.game import GameState
from catan1v1.rl.action_space import legal_mask
from catan1v1.rl.encoding import encode
from catan1v1.rules import COLONIST_1V1


def _random_states(games: int, seed: int):
    rng = random.Random(seed)
    for g in range(games):
        s = GameState(COLONIST_1V1, seed=seed * 1000 + g)
        while not s.is_over and s.turn < 120:
            yield s
            s.apply(rng.choice(s.legal_actions()))


def test_mask_and_encoding_match_python():
    vec.configure(COLONIST_1V1)
    n = 0
    for s in _random_states(6, 3):
        flat = pack_state(s)
        assert np.array_equal(vec.flat_mask(flat), np.asarray(legal_mask(s), bool)), s.phase
        for p in (0, 1):
            np.testing.assert_allclose(vec.flat_encode(flat, p), np.asarray(encode(s, p), np.float32), atol=1e-6)
        n += 1
    assert n > 1000


@pytest.mark.parametrize("jv", [False, True])
def test_vec_env_plays_full_games(jv):
    env = vec.VecEnv(64, jv=jv, seed=1)
    env.reset()
    finished = 0
    rng = np.random.default_rng(0)
    for _ in range(4000):
        obs, mask, dec = env.observe()
        live = mask.any(1)
        acts = np.array([rng.choice(np.flatnonzero(m)) if m.any() else 0 for m in mask], np.int32)
        ids = np.flatnonzero(live).astype(np.int32)
        out = env.step(ids, acts[live])
        assert (out != -2).all()
        done = ids[out >= 0]
        finished += len(done)
        if len(done):
            env.reset(done)
    assert finished > 0
    assert obs.shape == (64, vec.OBS_SIZE)


def test_heuristic_vs_heuristic_is_legal():
    env = vec.VecEnv(32, jv=True, seed=2)
    env.reset()
    p = vec.heuristic_params(allow_trades=False)
    wins = [0, 0]
    for _ in range(3000):
        _, mask, _ = env.observe()
        ids = np.flatnonzero(mask.any(1)).astype(np.int32)
        out = env.step(ids, env.heuristic(ids, p))
        assert (out != -2).all()
        for w in out[out >= 0]:
            if w < 2:
                wins[w] += 1
        if (out >= 0).any():
            env.reset(ids[out >= 0])
    assert sum(wins) > 20
