import numpy as np

from catan1v1.bots import finish as F  # noqa: E402
from catan1v1.core import engine as E  # noqa: E402


def test_win_lines_win_and_never_roll_or_buy():
    found = 0
    for seed in range(12):
        g, rng = E.Game(seed=seed), np.random.default_rng(seed)
        while not g.over:
            line = F.win_line(g) if g.phase in (F.PRE_ROLL, F.MAIN) else None
            if line:
                found += 1
                assert not any(a in (E.A_ROLL, E.A_BUYDEV, E.A_END) for a in line)
                h = g.clone()
                for a in line:
                    h.apply(a)
                assert h.over and h.winner == g.decision
            g.apply(int(rng.choice(g.legal_actions())))
    assert found > 0


def test_no_line_early_or_for_the_waiting_player():
    g, rng = E.Game(seed=0), np.random.default_rng(0)
    for _ in range(40):
        g.apply(int(rng.choice(g.legal_actions())))
    assert F.win_line(g) is None


def test_year_of_plenty_into_a_winning_build():
    """With a Year of Plenty in hand (or its picks open), lines take the cards a winning build still needs."""
    import dataclasses

    found = 0
    yop = range(E.A_YOP, E.A_MONO)
    for seed in range(10):
        g, rng = E.Game(seed=seed), np.random.default_rng(seed)
        while not g.over and found < 6:
            if g.phase == F.MAIN and not g.legal()[E.A_SETTLE : E.A_ROAD].any():
                me, st = g.decision, g.state()
                st[f"p{me}_dev"] = np.array(st[f"p{me}_dev"]).copy()
                st[f"p{me}_dev"][3] += 1
                st["dev_played"] = 0
                h = E.Game(config=dataclasses.replace(g.config, vp_to_win=g.total_vp(me) + 1))
                h.set_state(st)
                line = F.win_line(h, first=yop) if h.decision == me else None
                if line:
                    found += 1
                    assert line[0] in yop and F.win_line(h) is not None
                    for a in line:
                        h.apply(a)
                    assert h.over and h.winner == me
            g.apply(int(rng.choice(g.legal_actions())))
    assert found > 0
