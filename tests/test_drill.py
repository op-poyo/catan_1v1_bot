import random

import pytest

pytest.importorskip("torch")

from catan1v1.colonist.drill import Drill, deal  # noqa: E402


def test_dealt_boards_follow_the_rules():
    for seed in range(20):
        b = deal(random.Random(seed), seed % 2 == 0).board()
        assert sorted(r is None for r in b["resources"]).count(True) == 1
        nodes = [set(h) for h in b["hex_nodes"]]
        red = [i for i, n in enumerate(b["numbers"]) if n in (6, 8)]
        assert len(red) == 4 and not any(nodes[i] & nodes[j] for i in red for j in red if i < j)


class FakeAdvisor:
    """Always the first legal spot or road, rated by corner number."""

    def advise(self, game):
        from catan1v1.colonist import board as D
        from catan1v1.colonist.advisor import Advisor
        from catan1v1.core import engine as E

        st, _ = game.build()
        g = E.Game(seed=0, config=D.engine_config(game.rules()))
        g.set_state(st)
        a = int(next(i for i, ok in enumerate(g.legal()) if ok))
        return {"moves": [{"p": 100.0, **Advisor.describe(self, game, D.ActionCodec(game.bmap).encode(a), a)}]}

    def _tiles_of_corner(self, game, c):
        return str(c)

    def budget(self, pmax, key=False):
        return 0

    def after_values(self, g, actions, sims=0):
        return [50 - (int(a) % 7) for a in actions]

    def describe(self, game, act, j):
        from catan1v1.colonist.advisor import Advisor

        return Advisor.describe(self, game, act, j)


@pytest.mark.parametrize("first", [True, False])
def test_a_drill_plays_the_draft_in_snake_order(first):
    d = Drill(FakeAdvisor(), 3, first)
    assert d.k == (0 if first else 1)
    picks = []
    while not d.done:
        v = d.view()
        if v["stage"] == "settle":
            picks.append(d.pick(int(v["svg"].split('class="spot" data-c="')[-1].split('"')[0])))
        else:
            picks.append(d.road(int(v["svg"].split('class="espot" data-e="')[-1].split('"')[0])))
    assert [p["kind"] for p in picks] == ["settle", "road"] * 2 and d.k == 4
    owners = [v.get("owner") for v in d.game.gs["mapState"]["tileCornerStates"].values() if v.get("buildingType")]
    assert sorted(owners) == sorted([d.game.me] * 2 + [d.game.opp] * 2)
    assert sum(len(h) for h in d.hand.values()) >= 2
    assert all(p["loss"] >= 0 for p in picks)


def test_history_keeps_last_20_per_kind(tmp_path):
    from catan1v1.colonist.drill import History

    h = History(str(tmp_path / "p.json"))
    for i in range(25):
        h.add({"kind": "drill", "key": str(i), "lost": i})
    h.add({"kind": "puzzle", "key": "x", "solved": True})
    h.add({"kind": "drill", "key": "24", "lost": 0})
    again = History(str(tmp_path / "p.json"))
    drills = [x for x in again.items if x["kind"] == "drill"]
    assert len(drills) == 20 and drills[0]["key"] == "5" and again.get("drill", "24")["lost"] == 0
    assert again.get("puzzle", "x")["solved"]


def test_puzzle_solve_and_fail():
    import pytest

    from catan1v1.colonist.advisor import DEFAULT_MODEL, Advisor
    from catan1v1.colonist.puzzle import Puzzle, find

    adv = Advisor(DEFAULT_MODEL, sims=50)
    data = next(d for s in range(40) if (d := find(adv, s, s % 2 == 0)))
    p = Puzzle(data)
    assert len(p.line) >= 2 and p.view()["status"] == "playing"
    for a in list(p.line):
        v = p.move(int(a))
    assert v["status"] == "solved" and v["line"] == v["played"]
    p.reset()
    end = next(o["a"] for o in p.view()["options"] if o["kind"] == "end_turn")
    v = p.move(end)
    assert v["status"] == "failed" and len(v["line"]) >= 2
    with pytest.raises(ValueError):
        p.move(end)
