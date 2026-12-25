import os
import random

import pytest

JV = os.environ.get("JVSTOKES_DIR", os.path.join(os.path.dirname(__file__), "..", "..", "jvstokes-catan"))
if not os.path.exists(os.path.join(JV, "engine", "libcatan.so")):
    pytest.skip("jvstokes/catan engine not built", allow_module_level=True)

import numpy as np  # noqa: E402

from catan1v1.external import jvstokes as J  # noqa: E402


def test_legal_actions_match_jvstokes():
    E, rng = J.jv_engine(), random.Random(0)
    for seed in range(5):
        g = E.Game(seed=seed)
        g.auto_forced()
        while not g.over:
            s = J.to_state(g.state(), g.decision, rng)
            assert s.decider() == g.decision
            ours = {J.to_jv(a) for a in s.legal_actions()}
            assert ours == set(np.flatnonzero(g.legal()).tolist())
            g.apply(g.bot_action(E.BOT_GREEDY if rng.random() < 0.7 else E.BOT_RANDOM))
            g.auto_forced()
