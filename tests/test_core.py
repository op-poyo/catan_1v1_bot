import os

import numpy as np
import pytest

from catan1v1.core import belief as CB
from catan1v1.core import engine as C
from catan1v1.core import search as CS


def _random_game(seed: int, steps: int, rng) -> C.Game:
    g = C.Game(seed=seed, config=C.Config(auto_forced=0))
    for _ in range(steps):
        if g.over:
            break
        a = int(rng.choice(g.legal_actions()))
        codes, probs = g.chance_outcomes(a)
        if len(codes):
            g.apply_outcome(a, int(rng.choice(codes, p=probs / probs.sum())))
        else:
            g.apply(a)
    return g


def test_games_finish_and_states_round_trip():
    env = C.VecEnv(16, seed=1, threads=2)
    obs, mask, player = env.reset()
    rng = np.random.default_rng(0)
    finished = 0
    for _ in range(6000):
        acts = np.array([rng.choice(np.flatnonzero(m)) for m in mask])
        obs, mask, player, done, info = env.step(acts)
        finished += int(done.sum())
        assert np.isfinite(obs).all() and (mask.sum(1) > 0).all()
    assert finished > 0
    st = env.get_flat_states(range(4))
    g = C.Game()
    g.set_flat(st[2])
    assert (g.flat() == st[2]).all() and (C.encode_state(C.decode_state(st[2])) == st[2]).all()


def test_search_runs_and_keeps_its_tree_consistent():
    rng = np.random.default_rng(1)
    pool = CS.SearchPool(2, CS.SearchConfig(sims=64, threads=1))
    for i in range(2):
        pool.set_root(i, _random_game(i, 80, rng))
    pool.run(CS.UniformEvaluator())
    for i in range(2):
        r = pool.result(i)
        assert pool.check(i) == 0 and r["action"] >= 0 and abs(r["policy"].sum() - 1) < 1e-4


def test_vp_belief_sums_to_one():
    p = CB.vp_distribution([3, 0, 1], [10, 4, 2, 1, 2], public_vp=8)
    assert p is not None and abs(p.sum() - 1) < 1e-9


def test_matches_jvstokes_engine_move_by_move():
    jv = pytest.importorskip("catan1v1.external.jvstokes")
    if not os.path.exists(os.path.join(jv.JV_DIR, "engine")):
        pytest.skip("no jvstokes checkout")
    J = jv.jv_engine()
    from catan import search as JS

    rng = np.random.default_rng(2)
    for seed in range(3):
        j = J.Game(seed=seed, config=J.Config(auto_forced=0))
        c = C.Game(config=C.Config(auto_forced=0))
        c.set_flat(np.asarray(J.encode_state(j.state())))
        while not j.over:
            assert (np.asarray(J.encode_state(j.state())) == c.flat()).all()
            assert (j.legal() == c.legal()).all()
            for p in (0, 1):
                assert np.allclose(j.obs(p), c.obs(p), atol=1e-5)
            a = int(rng.choice(j.legal_actions()))
            codes, probs = JS.chance_outcomes(j, a)
            if len(codes):
                o = int(rng.choice(codes, p=probs / probs.sum()))
                JS.apply_outcome(j, a, o)
                c.apply_outcome(a, o)
            else:
                j.apply(a)
                c.apply(a)
