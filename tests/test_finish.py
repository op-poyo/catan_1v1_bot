import pytest

pytest.importorskip("catan1v1.external.jvstokes")
from catan1v1.bots import finish as F  # noqa: E402
from catan1v1.external.jvstokes import E  # noqa: E402


def test_win_lines_win_and_never_roll_or_buy():
    found = 0
    for seed in range(12):
        g = E.Game(seed=seed)
        while not g.over:
            line = F.win_line(g) if g.phase in (F.PRE_ROLL, F.MAIN) else None
            if line:
                found += 1
                assert not any(a in (E.A_ROLL, E.A_BUYDEV, E.A_END) for a in line)
                h = g.clone()
                for a in line:
                    h.apply(a)
                assert h.over and h.winner == g.decision
            g.apply(g.bot_action(g.decision))
    assert found > 0


def test_no_line_early_or_for_the_waiting_player():
    g = E.Game(seed=0)
    for _ in range(40):
        g.apply(g.bot_action(g.decision))
    assert F.win_line(g) is None
