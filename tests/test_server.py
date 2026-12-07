import time

from fastapi.testclient import TestClient

from catan1v1.server.app import create_app


def wait_for_human(client, gid, timeout=20):
    deadline = time.time() + timeout
    while time.time() < deadline:
        d = client.get(f"/api/games/{gid}").json()
        if d["my_turn"] or d["game_over"]:
            return d
        time.sleep(0.05)
    raise AssertionError("bot never yielded")


def test_play_setup_through_api():
    client = TestClient(create_app())
    assert client.get("/").status_code == 200
    assert "mcts" in client.get("/api/options").json()["bots"]
    d = client.post("/api/games", json={"bot": "heuristic", "seed": 1, "human_seat": 1, "bot_delay": 0}).json()
    gid = d["id"]
    d = wait_for_human(client, gid)
    assert d["phase"] == "SETUP_SETTLEMENT"
    for _ in range(4):
        d = client.post(f"/api/games/{gid}/actions", json=d["legal"][0]).json()
        d = wait_for_human(client, gid)
    assert d["phase"] in ("PRE_ROLL", "SETUP_SETTLEMENT", "SETUP_ROAD", "MAIN")
    assert d["players"][0]["dev"] is None  # bot's dev cards are hidden
    assert len(d["log"]) >= 4


def test_rejects_illegal_and_out_of_turn():
    client = TestClient(create_app())
    d = client.post("/api/games", json={"bot": "heuristic", "seed": 1, "human_seat": 0, "bot_delay": 0}).json()
    gid = d["id"]
    r = client.post(f"/api/games/{gid}/actions", json={"kind": "END_TURN"})
    assert r.status_code == 400
    assert client.get("/api/games/nope").status_code == 404
    assert client.post("/api/games", json={"bot": "nope"}).status_code == 400


def test_rejects_unbounded_settings():
    client = TestClient(create_app())
    assert client.post("/api/games", json={"bot": "mcts", "think_time": 1e9}).status_code == 422
    r = client.post("/api/games", json={"bot": "heuristic", "rule_overrides": {"bank_size": 10**8}})
    assert r.status_code == 400
