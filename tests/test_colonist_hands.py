import gzip
import json
import os

import numpy as np
import pytest

pytest.importorskip("catan1v1.external.jvstokes")
from catan1v1.colonist.state import C2J, ColonistGame  # noqa: E402

FIXTURE = os.path.join(os.path.dirname(__file__), "data", "colonist_hidden_bank.json.gz")


def _messages():
    with gzip.open(FIXTURE, "rt") as f:
        return json.load(f)


def _replay(hide=False):
    g = ColonistGame()
    for m in _messages():
        if hide:
            m = json.loads(json.dumps(m))
            p = m["data"].get("payload") or {}
            bank = (p.get("gameState") or (p.get("diff") or {})).get("bankState")
            if bank and "resourceCards" in bank:
                bank["resourceCards"] = {str(k): 0 for k in range(1, 6)}
        if g.feed(m) and g.ready:
            yield g


def test_log_ledger_matches_bank_counts_in_a_hidden_bank_room():
    n = 0
    for g in _replay():
        assert g.gs["bankState"]["hideBankCards"]
        h, led = g.hands(), g.ledger()
        assert g.hand_source == "bank"
        assert all((h[c] == led[c]).all() for c in g.order)
        n += 1
    assert n > 50 and int(h[g.opp].sum()) > 0


def test_hands_come_from_the_log_when_bank_counts_are_withheld():
    full = [{c: v.copy() for c, v in g.hands().items()} for g in _replay()]
    for g, want in zip(_replay(hide=True), full):
        h = g.hands()
        assert g.hand_source == "log"
        assert all((h[c] == want[c]).all() for c in g.order)
        assert "source" in g.opp_info() and "guess" not in g.opp_info()


def _vec(*cards):
    v = np.zeros(5, np.int64)
    for c in cards:
        v[C2J[c]] += 1
    return v


@pytest.mark.parametrize(
    "entry, me, opp",
    [
        ({"type": 14, "cardEnums": [5]}, _vec(5), -_vec(5)),  # we stole ore
        ({"type": 15, "cardEnums": [2]}, -_vec(2), _vec(2)),  # they stole our brick
        ({"type": 21, "OPP": "playerColor", "cardEnums": [4, 4]}, 0, _vec(4, 4)),  # their year of plenty
        ({"type": 86, "OPP": "playerColor", "amountStolen": 3, "cardEnum": 3}, -3 * _vec(3), 3 * _vec(3)),
        ({"type": 1, "OPP": "playerColor"}, 0, -_vec(3, 4, 5)),  # they bought a dev card
        ({"type": 5, "OPP": "playerColor", "pieceEnum": 3}, 0, -_vec(4, 4, 5, 5, 5)),  # their city
        (
            {
                "type": 115,
                "ME": "playerColor",
                "OPP": "acceptingPlayerColor",
                "givenCardEnums": [1],
                "receivedCardEnums": [5, 5],
            },
            _vec(5, 5) - _vec(1),
            _vec(1) - _vec(5, 5),
        ),
    ],
)
def test_ledger_entry_effects(entry, me, opp):
    g = list(_replay())[-1]
    before = g.ledger()
    t = {k: v for k, v in entry.items() if k not in ("ME", "OPP")}
    for who, col in (("ME", g.me), ("OPP", g.opp)):
        if who in entry:
            t[entry[who]] = col
    log = g.gs["gameLogState"]
    log[str(max(map(int, log)) + 1)] = {"text": t}
    after = g.ledger()
    assert (after[g.me] - before[g.me] == me).all()
    assert (after[g.opp] - before[g.opp] == opp).all()


def test_luck_report_counts_the_log():
    from catan1v1.colonist.luck import Luck
    from catan1v1.colonist.state import LOG_DISCARD, LOG_ROLL, _seq

    luck, r, g = Luck(), None, None
    for g in _replay():
        r = luck.update(g, {})
    log = [e.get("text") or {} for e in _seq(g.gs["gameLogState"])]
    you, them = r["you"], r["them"]
    assert you["rolls"] + them["rolls"] == sum(t.get("type") == LOG_ROLL for t in log)
    discarded = sum(len(t["cardEnums"]) for t in log if t.get("type") == LOG_DISCARD)
    assert sum(s["discard_own7"] + s["discard_their7"] for s in (you, them)) == discarded
    assert you["expected"] > 0 and them["expected"] > 0 and r["dice_win"] == 0 and not r["partial"]
    for s in (you, them):
        assert s["tiles"] and abs(sum(t["got"] for t in s["tiles"]) - s["got"]) < 0.5
        assert abs(sum(t["blocked"] for t in s["tiles"]) - s["blocked"]) < 0.5
        assert sum(t["expected"] for t in s["tiles"]) >= s["expected"] - 0.5
        assert abs(s["card_luck"] - sum(t["luck"] for t in s["tiles"])) < 0.5


def test_build_options_on_your_turn():
    from catan1v1.colonist.advisor import Advisor

    adv, seen = Advisor(), 0
    adv.sims = 0
    for g in _replay():
        a = adv.advise(g)
        if not a.get("options"):
            continue
        seen += 1
        assert a["my_turn"] and [o["kind"] for o in a["options"]][:3] == ["Settlement", "City", "Road"]
        assert [o["kind"] for o in a["threats"]] == ["Settlement", "City", "Road"]
        for o in a["options"] + a["threats"]:
            assert "none" in o or (1 <= len(o["best"]) <= 3 and all(0 <= b["win"] <= 100 for b in o["best"]))
        ghosts = [b["i"] for o in a["options"] + a["threats"] for b in o.get("best", []) if "i" in b]
        assert len(ghosts) == len(set(ghosts))
    assert seen > 10
