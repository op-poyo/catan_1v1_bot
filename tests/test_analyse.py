import gzip
import json
import os

import pytest

pytest.importorskip("fastapi")
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from catan1v1.colonist.advisor import DEFAULT_MODEL, Advisor  # noqa: E402
from catan1v1.colonist.analyse import Library, attach, calibration, summary  # noqa: E402

FIXTURE = os.path.join(os.path.dirname(__file__), "data", "colonist_hidden_bank.json.gz")
pytestmark = pytest.mark.skipif(not os.path.exists(DEFAULT_MODEL), reason="no advisor net")


def test_saved_games_are_analysed_and_served(tmp_path):
    with gzip.open(FIXTURE, "rt") as f:
        msgs = json.load(f)
    with open(tmp_path / "20261227-120000-1.jsonl", "w") as f:
        for m in msgs:
            f.write(json.dumps(m) + "\n")
        f.write(json.dumps({"advice": {"win": 40, "my_turn": True, "turn": 3}}) + "\n")
    lib = Library(str(tmp_path), DEFAULT_MODEL, sims=0, advisor=Advisor(DEFAULT_MODEL, sims=0))
    app = FastAPI()
    attach(app, lib)
    client = TestClient(app)
    assert "Game analysis" in client.get("/analysis").text
    assert client.get("/analysis/game/20261227-120000-1.jsonl").status_code == 404
    lib._run(lib.files())
    a = client.get("/analysis/game/20261227-120000-1.jsonl").json()
    assert a["positions"] and all(0 <= p["win"] <= 100 and p["svg"].startswith("<svg") for p in a["positions"])
    assert {p["roller"] for p in a["positions"] if p["dice"]} == {True, False}
    h = [p["hands"] for p in a["positions"] if p["hands"]]
    names = {"brick", "lumber", "wool", "grain", "ore"}
    assert h and all(set(x["you"]["res"]) == set(x["them"]["res"]) == names for x in h)
    assert all("dev" in x["you"] and "dev_hidden" in x["them"] for x in h)
    assert any(p.get("played") for p in a["positions"] if p["mine"]) and any(
        p.get("played") for p in a["positions"] if not p["mine"]
    )
    assert a["judged"] and all(0 <= m["pos"] < len(a["positions"]) for m in a["judged"])
    assert all(m["svg"].count('class="played"') == 1 for m in a["judged"] if m["loss"] > 0 and "svg" in m)
    assert a["decisions"] == sum(max(0, m["loss"]) for m in a["judged"])
    assert a["shown"] == {"3": 40} and a["result"] is None and a["low"]["win"] == min(p["win"] for p in a["positions"])
    rows = client.get("/analysis/games").json()["games"]
    assert len(rows) == 1 and not rows[0].get("pending") and rows[0]["file"] == "20261227-120000-1.jsonl"
    assert rows[0]["worth"] == [] and lib.todo() == []

    name = "20261227-120000-1.jsonl"  # an analysis from before a change worth a rescan: kept, marked, redone on request
    old = {**a, "version": 1, "positions": [{k: v for k, v in p.items() if k != "hands"} for p in a["positions"]]}
    with open(lib._cached(name), "w") as f:
        json.dump(old, f)
    rows = client.get("/analysis/games").json()["games"]
    assert not rows[0].get("pending") and rows[0]["worth"] == [2, 3] and lib.todo() == []
    assert client.get("/analysis/game/" + name).json()["worth"]
    assert client.post("/analysis/rescan", json={"files": [name, "../x.jsonl"]}).json()["queued"] == [name]
    lib._thread.join()
    a = client.get("/analysis/game/" + name).json()
    assert a["version"] == 6 and a["worth"] == [] and not lib.queued and "hands" in a["positions"][0]


def test_calibration_counts_your_positions_in_finished_games():
    wins = ((5, True), (95, True), (50, False), (100, True))
    a = {"file": "x", "result": 1, "turns": 9, "low": None, "missed": [], "costly": [], "luck": None,
         "positions": [{"win": w, "mine": m} for w, m in wins]}  # fmt: skip
    b = {**a, "result": None}
    rows = calibration([summary(a), summary(b)])
    assert rows[0] == {"band": 0, "positions": 1, "games": 1, "won": 100.0}
    assert rows[9]["positions"] == 2 and sum(r["positions"] for r in rows) == 3
