import gzip
import json
import os

import pytest

pytest.importorskip("fastapi")
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from catan1v1.colonist.advisor import DEFAULT_MODEL, Advisor  # noqa: E402
from catan1v1.colonist.analyse import VERSION, Library, attach, calibration, move_type, summary  # noqa: E402
from catan1v1.colonist.analyse import types as rows_types  # noqa: E402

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
    names = {"brick", "wood", "wool", "grain", "ore"}
    assert h and all(set(x["you"]["res"]) == set(x["them"]["res"]) == names for x in h)
    assert all("dev" in x["you"] and "dev_hidden" in x["them"] for x in h)
    assert any(p.get("played") for p in a["positions"] if p["mine"]) and any(
        p.get("played") for p in a["positions"] if not p["mine"]
    )
    assert a["judged"] and all(0 <= m["pos"] < len(a["positions"]) for m in a["judged"])
    assert all(m["svg"].count('class="played"') == 1 for m in a["judged"] if m["loss"] > 0 and "svg" in m)
    assert a["decisions"] == sum(max(0, m["loss"]) for m in a["judged"])
    assert all(m.get("type") for m in a["judged"]) and rows_types(a)
    assert a["shown"] == {"3": 40} and a["result"] is None and a["low"]["win"] == min(p["win"] for p in a["positions"])
    rows = client.get("/analysis/games").json()["games"]
    assert len(rows) == 1 and not rows[0].get("pending") and rows[0]["file"] == "20261227-120000-1.jsonl"
    assert rows[0]["worth"] == [] and lib.todo() == []

    name = "20261227-120000-1.jsonl"  # an analysis from before a change worth a rescan: kept, marked, redone on request
    old = {**a, "version": 1, "positions": [{k: v for k, v in p.items() if k != "hands"} for p in a["positions"]]}
    with open(lib._cached(name), "w") as f:
        json.dump(old, f)
    rows = client.get("/analysis/games").json()["games"]
    assert not rows[0].get("pending") and rows[0]["worth"] == [2, 3, 7, 8, 9, 13] and lib.todo() == []
    assert client.get("/analysis/game/" + name).json()["worth"]
    assert client.post("/analysis/rescan", json={"files": [name, "../x.jsonl"]}).json()["queued"] == [name]
    lib._thread.join()
    a = client.get("/analysis/game/" + name).json()
    assert a["version"] == VERSION and a["worth"] == [] and not lib.queued and "hands" in a["positions"][0]


def test_calibration_counts_your_positions_in_finished_games():
    wins = ((5, True), (95, True), (50, False), (100, True))
    a = {"file": "x", "result": 1, "turns": 9, "low": None, "missed": [], "costly": [], "luck": None,
         "positions": [{"win": w, "mine": m} for w, m in wins]}  # fmt: skip
    b = {**a, "result": None}
    rows = calibration([summary(a), summary(b)])
    assert rows[0] == {"band": 0, "positions": 1, "games": 1, "won": 100.0}
    assert rows[9]["positions"] == 2 and sum(r["positions"] for r in rows) == 3


def test_move_types():
    assert move_type(0, "build_settlement", "build_settlement") == "Setup"
    assert move_type(3, "end_turn", "build_city") == "Ending the turn"
    assert move_type(2, "roll", "play_knight") == "Dev cards"
    assert move_type(3, "bank_trade", "end_turn") == "Bank trades"


def test_browser_opens_only_once_the_page_answers(monkeypatch):
    import http.server
    import socket
    import threading
    import time

    from catan1v1.colonist import analyse as A

    opened = []
    monkeypatch.setattr(A.webbrowser, "open", lambda url: opened.append((url, time.time())))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    t = A.open_when_ready(f"http://127.0.0.1:{port}/", wait=30)
    time.sleep(2)
    assert not opened
    srv = http.server.HTTPServer(("127.0.0.1", port), http.server.SimpleHTTPRequestHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    t.join(10)
    srv.shutdown()
    assert [u for u, _ in opened] == [f"http://127.0.0.1:{port}/"]


def test_an_analysis_made_with_another_net_is_worth_a_rescan(tmp_path):
    from catan1v1.colonist.analyse import NET_CHANGE, VERSION, net_id, worth

    a, b = tmp_path / "a.pt", tmp_path / "b.pt"
    a.write_bytes(b"one net")
    b.write_bytes(b"a better net")
    old = {"version": VERSION, "net": net_id(str(a))}
    assert net_id(str(a)) != net_id(str(b)) and net_id(str(tmp_path / "none.pt")) == ""
    assert worth(old, net_id(str(a))) == [] and worth(old, net_id(str(b))) == [NET_CHANGE]
    assert worth({"version": VERSION}, net_id(str(b))) == []  # made before nets were recorded
