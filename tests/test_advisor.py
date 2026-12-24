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


def test_helper_reports_advice_errors_instead_of_going_blank(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from catan1v1.colonist import server

    net = H.make(d=16, dg=32, hid=16, blocks=2, attn=(1,))
    path = str(tmp_path / "n.pt")
    H.save(net.cpu(), path)

    def boom(self, game):
        raise ValueError("bad hand")

    monkeypatch.setattr(A.Advisor, "advise", boom)
    client = TestClient(server.create_app(path))
    r = client.post("/frames", json={"frames": [], "refresh": True}).json()
    assert not r["ok"] and "ValueError: bad hand" in r["error"]
    assert client.post("/frames", json={"frames": []}).json() == r
    r = client.post("/frames", json={"frames": ["not base64!"]}).json()
    assert not r["ok"] and "reading a game message" in r["error"]


def test_second_settlement_uses_the_net_not_search():
    st = {"phase": A.D.P_SETUP_SETTLE, "setup_step": 2}
    assert A.plain_settle2(st) == (A.SETTLE2 == "plain")
    assert not A.plain_settle2({**st, "setup_step": 1}) and not A.plain_settle2({**st, "phase": A.D.P_SETUP_ROAD})


def test_opponent_dev_odds_add_up_and_follow_the_vp_belief():
    from catan1v1.colonist.state import D, dev_odds

    odds = dev_odds(D.DEV_DECK, 2)
    assert abs(sum(m for m, _ in odds.values()) - 2) < 1e-9
    assert abs(odds[D.KNIGHT][0] - 2 * 14 / 25) < 1e-9
    sure = dev_odds(D.DEV_DECK, 2, [0.0, 0.0, 1.0])  # both hidden cards are VP cards
    assert sure[D.VPCARD] == (2.0, 1.0) and sure[D.KNIGHT] == (0.0, 0.0)
    assert dev_odds(D.DEV_DECK, 0) == {}
