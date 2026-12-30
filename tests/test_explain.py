import numpy as np

from catan1v1.colonist.explain import explain
from catan1v1.core import engine as E


def _positions(n=40, seed=0):
    rng = np.random.default_rng(seed)
    g = E.Game(seed=seed)
    out = []
    while len(out) < n:
        if g.over:
            g = E.Game(seed=int(rng.integers(1 << 30)))
        legal = np.flatnonzero(g.legal())
        if len(legal) > 1 and rng.random() < 0.3:
            out.append(g.clone())
        g.apply(int(rng.choice(legal)))
    return out


def test_every_pair_of_moves_gets_a_reason():
    for g in _positions():
        legal = [int(a) for a in np.flatnonzero(g.legal())]
        for best in legal[:6]:
            for alt in [None] + legal[:6]:
                if alt == best:
                    continue
                r = explain(g, best, alt)
                assert r["reasons"] and all(isinstance(x["text"], str) and x["text"] for x in r["reasons"])
                assert len(r["reasons"]) <= 3 and r["best"]


def _wins(g, a):
    h = g.clone()
    h.apply(a)
    return h.over and h.winner == g.decision


def test_a_winning_move_says_so():
    for g in _positions(200, seed=3):
        for a in np.flatnonzero(g.legal()):
            h = g.clone()
            h.apply(int(a))
            if h.over and h.winner == g.decision:
                others = [int(b) for b in np.flatnonzero(g.legal()) if not _wins(g, int(b))]
                if not others:
                    continue
                other = others[0]
                assert explain(g, int(a), other)["reasons"][0]["tag"] == "win"
                return
