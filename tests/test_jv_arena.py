import os
import random

import numpy as np
import pytest

JV_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "jvstokes-catan")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(JV_DIR, "engine", "libcatan.so")),
                                reason="jvstokes/catan not checked out next to this repo")  # fmt: skip
pytest.importorskip("torch")


def test_arena_matches_python_bridge():
    from catan1v1.external import jv_arena as A
    from catan1v1.external import jvstokes as J
    from catan1v1.rl.encoding import encode

    ar = A.Arena(16, seed=5, threads=2)
    rng = np.random.default_rng(0)
    for t in range(200):
        obs, mask = ar.observe()
        _, cmask, _ = ar.ours.observe(ar.ours.all)
        assert np.array_equal(cmask.astype(bool), mask)
        if t % 25 == 0:
            for i in range(0, 16, 5):
                s = J.to_state(ar.env.get_state(i), int(ar.player[i]), random.Random(0))
                assert np.allclose(np.array(encode(s, int(ar.player[i])), np.float32), obs[i], atol=1e-5)
        ar.step(np.array([rng.choice(np.flatnonzero(r)) for r in ar.jv_mask], np.int32))
