"""The C simulator must make exactly the same decisions as the Python HeuristicBot."""

import random
import shutil

import pytest

from catan1v1 import strategies as S
from catan1v1.bots import HeuristicBot
from catan1v1.game import GameState

pytestmark = pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")


def _bots(seed: int):
    rng = random.Random(seed)
    name = rng.choice(list(S.ARCHETYPES))
    d = S.jitter(S.lean(name, rng.choice([0.5, 1.0])), rng, 0.2)
    return [S.to_bot(d), HeuristicBot()]


def test_c_heuristic_matches_python():
    from catan1v1 import fast

    decisions = 0
    for g in range(12):
        bots = _bots(g)
        pv = [fast.bot_params(b) for b in bots]
        s = GameState(seed=g)
        while not s.is_over:
            p = s.decider()
            a = bots[p].decide(s)
            assert fast.decide(s, pv[p]) == a, (g, s.phase, a)
            s.apply(a)
            decisions += 1
    assert decisions > 2000


def test_c_match_is_fair_and_deterministic():
    from catan1v1 import fast

    p = fast.params()
    r1 = fast.match(p, p, 2000, seed=11, workers=2)
    r2 = fast.match(p, p, 2000, seed=11, workers=3)
    assert r1 == r2
    assert 0.45 < r1["score_a"] < 0.55
    assert 60 < r1["avg_turns"] < 85


def test_strategy_round_trip():
    assert S.to_params(S.baseline()) == __import__("catan1v1.fast", fromlist=["params"]).params()
    for name in S.ARCHETYPES:
        bot = S.to_bot(S.archetype(name))
        assert isinstance(bot, HeuristicBot)
