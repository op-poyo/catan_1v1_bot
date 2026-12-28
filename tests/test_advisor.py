import time

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("catan1v1.external.jvstokes")
from catan1v1.colonist import advisor as A  # noqa: E402
from catan1v1.rl import hexzero as H  # noqa: E402


@pytest.fixture
def adv(tmp_path):
    net = H.make(d=16, dg=32, hid=16, blocks=2, attn=(1,))
    path = str(tmp_path / "n.pt")
    H.save(net.cpu(), path)
    return A.Advisor(path, sims=64)


def test_loads_attention_net_and_searches_with_adaptive_budget(adv):
    if A.ADAPTIVE:
        assert [adv.budget(x) for x in (0.3, 0.7, 0.995, 0.9999)] == [128, 64, 16, 8]
    assert adv.budget(0.9999, key=True) == 64 * A.KEY_SIMS
    g = A.E.Game(seed=1)
    rng = np.random.default_rng(1)
    for k in range(400):
        if k >= 80 and len(g.legal_actions()) > 1:
            break
        g.apply(int(rng.choice(g.legal_actions())))
    assert not g.over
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
    assert not r["ok"] and "ValueError: bad hand" in r["error"]  # the instant answer
    for _ in range(100):  # then the searched one
        if not r.get("pending"):
            break
        time.sleep(0.05)
        r = client.post("/frames", json={"frames": []}).json()
    assert not r["ok"] and not r["pending"] and "ValueError: bad hand" in r["error"]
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


def test_robber_never_suggests_a_tile_that_also_blocks_us_when_an_equal_one_blocks_only_them():
    tn = A.E.topology()["tile_nodes"]
    t1, t2 = next((a, b) for a in range(19) for b in range(a + 1, 19) if not set(tn[a]) & set(tn[b]))
    st = {
        "tile_res": [0] * 19,
        "tile_num": [0] * 19,
        "node_owner": [-1] * 54,
        "node_level": [0] * 54,
        "p0_res": [1, 0, 0, 0, 0],
        "p1_res": [1, 0, 0, 0, 0],
        "dice_pairs_left": [1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1],
    }
    for t in (t1, t2):
        st["tile_res"][t], st["tile_num"][t] = 4, 9
        st["node_owner"][tn[t][0]], st["node_level"][tn[t][0]] = 1, 1
    st["node_owner"][tn[t1][3]], st["node_level"][tn[t1][3]] = 0, 1
    p = A.np.zeros(A.E.NUM_ACTIONS)
    p[A.E.A_ROBBER + t1], p[A.E.A_ROBBER + t2] = 0.7, 0.3
    q = A.drop_dominated_robber(p, st, 0)
    assert q[A.E.A_ROBBER + t1] == 0 and abs(q[A.E.A_ROBBER + t2] - 1) < 1e-9
    st["node_level"][tn[t1][0]] = 2  # a city on the shared tile: blocking it is no longer strictly worse
    assert (A.drop_dominated_robber(p, st, 0) == p).all()


def test_main_line_through_a_seven_skips_the_discards(adv):
    class Codec:
        def encode(self, a):
            if a >= A.E.A_DISCARD:
                raise ValueError("discards are submitted as one 5-count vector")
            return {"kind": "build_city", "args": [0]}

    adv._tiles_of_corner = lambda game, c: "x"
    line = adv._line(None, Codec(), [A.E.A_ROLL, A.E.A_DISCARD, A.E.A_DISCARD + 4, A.E.A_CITY])
    assert [d["action"] for d in line] == [A.E.A_ROLL, A.E.A_CITY]


def test_roll_values_cover_every_total(adv):
    g = A.E.Game(seed=3, config=A.E.Config(auto_forced=0))
    rng = np.random.default_rng(3)
    while not g.legal()[A.E.A_ROLL]:
        g.apply(int(rng.choice(g.legal_actions())))
    r = adv._roll_values(g, g.decision)
    assert set(r["v"]) == set(r["p"]) == {str(t) for t in range(2, 13)}
    assert abs(sum(r["p"].values()) - 1) < 1e-9 and all(-1 <= v <= 1 for v in r["v"].values())


def test_follow_ups_collects_the_road_under_each_settlement():
    # root -> settle 3 (player 0 to move again) -> roads 110 (5) and 111 (2); root -> settle 7 (opponent's node)
    tree = {
        "parent": np.array([0, 0, 1, 1, 0], np.int32),
        "action": np.array([0, 3, 110, 111, 7], np.int32),
        "kind": np.array([1, 1, 1, 1, 1], np.int8),
        "player": np.array([0, 0, 0, 0, 1], np.int8),
        "visits": np.array([10, 8, 5, 2, 2], np.int32),
    }
    out = A.follow_ups([tree, tree], 0, 249)
    assert list(out) == [3]
    assert out[3][110] == 10 and out[3][111] == 4 and out[3].sum() == 14


def test_useful_road_skips_a_road_into_the_opponents_settlement():
    E = A.E
    en = [tuple(int(v) for v in x) for x in E.topology()["edge_nodes"]]
    edge = {frozenset(x): e for e, x in enumerate(en)}
    nbr = lambda n: [y if x == n else x for x, y in en if n in (x, y)]  # noqa: E731
    st = E.Game(seed=0).state()
    a, b = next((n, m) for n in range(E.NUM_NODES) for m in nbr(n) if len(nbr(n)) == 3 and len(nbr(m)) == 3)
    c, d = [n for n in nbr(b) if n != a][:2]
    owner, road = st["node_owner"].copy(), st["edge_owner"].copy()
    owner[a], owner[c] = 0, 1  # our settlement at a with a road to b; theirs at c, next to b
    road[edge[frozenset((a, b))]] = 0
    st.update(node_owner=owner, edge_owner=road, p0_road_len=1)
    into = {**st, "edge_owner": road.copy()}
    into["edge_owner"][edge[frozenset((b, c))]] = 0
    assert not A.useful_road(st, into, 0)
    on = {**st, "edge_owner": road.copy()}
    on["edge_owner"][edge[frozenset((b, d))]] = 0
    assert A.useful_road(st, on, 0)


def test_a_forced_move_gets_the_nets_value_not_an_empty_searchs_zero(adv):
    g = A.E.Game(seed=5, config=A.E.Config(auto_forced=0))
    rng = np.random.default_rng(5)
    for k in range(2000):
        if k >= 40 and len(g.legal_actions()) == 1 and not g.over:
            break
        g.apply(int(rng.choice(g.legal_actions())))
    assert len(g.legal_actions()) == 1 and not g.over
    v = adv._scores(g, g.decision)[1]
    assert adv._search(g, g.decision, None, 16)["v"] == pytest.approx(v)
    assert adv._search_values([g], 16) == [pytest.approx(v)]
