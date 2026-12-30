import gzip
import json
import os
import random

import numpy as np

from catan1v1.four import bots as B
from catan1v1.four import engine as E
from catan1v1.four import features as F
from catan1v1.four.net import Net4
from catan1v1.four.search import Search, net_evaluator, uniform_evaluator


def _random_game(seed, until=None):
    g, r = E.Game(seed=seed), random.Random(seed)
    k = 0
    while not g.over and (until is None or k < until):
        la = g.legal_actions()
        builds = [a for a in la if E.kind(a)[0] in ("settle", "city", "road", "buy_dev")]
        g.apply(r.choice(builds) if builds and r.random() < 0.9 else r.choice(la))
        k += 1
        assert sum(g.bank) + sum(map(sum, g.hand)) == 95 and min(min(h) for h in g.hand) >= 0
    return g


def test_random_games_finish_and_conserve_cards():
    for s in range(20):
        g = _random_game(s)
        assert g.over and (g.winner < 0 or g.total_vp(g.winner) >= 10)


def test_setup_snakes_and_second_settlement_pays():
    g = E.Game(seed=1)
    order = []
    while g.phase in (E.SETUP_SETTLE, E.SETUP_ROAD):
        if g.phase == E.SETUP_SETTLE:
            order.append(g.cur)
        g.apply(g.legal_actions()[0])
    assert order == [0, 1, 2, 3, 3, 2, 1, 0] and g.cur == 0 and g.phase == E.PRE_ROLL


def test_trade_offer_replies_and_confirm():
    g = _random_game(3, until=60)
    while not g.over:
        offers = [a for a in g.legal_actions() if E.kind(a)[0] == "offer"]
        if offers:
            break
        g.apply(g.legal_actions()[-1])
    a = offers[0]
    n, give, get = E.OFFERS[E.kind(a)[1]]
    p = g.cur
    g.hand[(p + 1) % 4][get] += 1
    g.bank[get] -= 1
    before = [h[:] for h in g.hand]
    g.apply(a)
    assert g.phase == E.RESPOND and g.decision == (p + 1) % 4
    g.apply(E.BASE["accept"])
    for _ in range(2):
        g.apply(E.BASE["decline"])
    assert g.phase == E.CONFIRM and g.decision == p
    q = (p + 1) % 4
    g.apply(E.BASE["confirm"] + q)
    assert g.hand[p][give] == before[p][give] - n and g.hand[q][give] == before[q][give] + n
    assert g.hand[p][get] == before[p][get] + 1 and g.phase == E.MAIN


def test_determinize_keeps_what_the_seat_sees():
    g = _random_game(5, until=400)
    h = g.determinize(0, random.Random(1))
    assert h.hand[0] == g.hand[0] and h.dev[0] == g.dev[0]
    assert [sum(d) for d in h.dev] == [sum(d) for d in g.dev] and len(h.deck) == len(g.deck)


def test_features_net_and_search():
    g = _random_game(7, until=200)
    assert F.observe(g, g.decision).shape == (F.OBS_DIM,)
    net = Net4(64, 1)
    p, v = net.evaluate(F.observe(g, 0)[None], F.mask(g)[None])
    assert abs(v.sum() - 1) < 1e-5 and p[0][~F.mask(g)].max() < 1e-6
    for ev in (net_evaluator(net), uniform_evaluator()):
        r = Search(ev, sims=30).run(g)
        assert r["best"] in g.legal_actions()


def test_heuristic_beats_random():
    wins = sum(B.play([B.HeuristicBot(s)] + [B.RandomBot(s + k) for k in range(3)], s).winner == 0 for s in range(20))
    assert wins >= 10


def test_colonist_position_matches_the_1v1_tracker():
    from catan1v1.colonist import four as C4
    from catan1v1.colonist.state import ColonistGame

    path = os.path.join(os.path.dirname(__file__), "data", "colonist_hidden_bank.json.gz")
    with gzip.open(path, "rt") as f:
        msgs = json.load(f)
    g, n = ColonistGame(), 0
    adv = C4.Advisor4(None, sims=8)
    for m in msgs:
        if g.feed(m) and g.ready:
            e, _ = C4.build(g)
            assert e.legal_actions() and sum(e.bank) + sum(map(sum, e.hand)) == 95
            n += 1
    out = adv.advise(g)
    json.dumps(out)
    assert n > 50 and len(out["seats"]) == 2 and out["moves"]
    assert np.isclose(sum(s["win"] for s in out["seats"]), 100, atol=2)
