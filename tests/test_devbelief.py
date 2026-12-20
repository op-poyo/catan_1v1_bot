import numpy as np
import pytest

pytest.importorskip("catan1v1.external.jv_torch")
from catan import vp_belief as B  # noqa: E402

from catan1v1.bots import devbelief as D  # noqa: E402


def test_matches_jvstokes_vp_model_with_one_rate():
    ages, pool = [5, 3, 0], [10, 4, 2, 1, 2]
    h, p = D.hand_posterior(ages, pool, 10, 15, rates=[0.4, 0, 0.4, 0.4, 0.4])
    vp = np.bincount(h[:, D.VP], weights=p, minlength=4)
    assert np.allclose(vp, B.vp_distribution(ages, pool, 10))


def test_long_held_cards_lean_vp_and_slow_types():
    pool = [10, 4, 2, 2, 2]
    fresh = D.hand_posterior([0], pool, 5)
    old = D.hand_posterior([6], pool, 5)
    mean = lambda b, t: float((b[0][:, t] * b[1]).sum())  # noqa: E731
    assert mean(old, D.VP) > mean(fresh, D.VP)
    assert mean(old, 4) / mean(old, 2) > mean(fresh, 4) / mean(fresh, 2)  # monopoly outlasts road building


def test_hands_that_would_have_won_are_excluded():
    h, p = D.hand_posterior([0, 0], [10, 4, 2, 2, 2], public_vp=14, vp_to_win=15)
    assert h[:, D.VP].max() == 0 and np.isclose(p.sum(), 1)
    assert D.hand_posterior([0], [0, 1, 0, 0, 0], public_vp=14) is None


def test_timer_ages_and_search_runs():
    from catan import search as S

    from catan1v1.rl import hexzero as H
    from catan1v1.rl.jvsearch import match, search_player

    if not D.HAS_DEV_BELIEF:
        pytest.skip("jvstokes engine without patches/jvstokes_dev_belief.patch")
    t = D.VecDevTimer(1)
    E = D.E
    for seat, a in [(1, E.A_BUYDEV), (1, E.A_END), (0, E.A_END), (1, E.A_END), (0, E.A_END)]:
        t.observe(np.array([seat]), np.array([a]))
    assert B.card_ages(t.events[0][1]) == [1]
    net = H.make(d=16, dg=32, hid=16, blocks=2).to(H.DEV).eval()
    a = search_player(net, 4, "sims=8,belief=dev", threads=1)
    b = search_player(net, 4, "sims=8", threads=1)
    r = match(a, b, 4, threads=1)
    assert r["n"] == 4 and isinstance(a.sp.pool, S.SearchPool)
