import pytest

from catan1v1.colonist import advisor as A
from catan1v1.rl import hexzero as H


@pytest.fixture
def adv(tmp_path):
    net = H.make(d=16, dg=32, hid=16, blocks=2, attn=(1,))
    path = str(tmp_path / "n.pt")
    H.save(net.cpu(), path)
    return A.Advisor(path, sims=64)


def test_loads_attention_net_and_searches_with_adaptive_budget(adv):
    if A.ADAPTIVE:
        assert [adv.budget(x) for x in (0.3, 0.7, 0.995, 0.9999)] == [128, 64, 16, 8]
    g = A.E.Game(seed=1)
    for _ in range(80):
        g.apply(g.bot_action(1))
    r = adv._search(g, g.decision, None, 16)
    assert r["sims"] == 16 and adv._search(g, g.decision)["sims"] == 64
