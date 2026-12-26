import base64
import gzip
import json
import os

import msgpack
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from catan1v1.colonist.server import create_app, load_game  # noqa: E402

FIXTURE = os.path.join(os.path.dirname(__file__), "data", "colonist_hidden_bank.json.gz")


def test_each_game_is_saved_and_replays(tmp_path, monkeypatch):
    monkeypatch.setenv("CATAN_ADVISOR_GAMES", str(tmp_path))
    with gzip.open(FIXTURE, "rt") as f:
        msgs = json.load(f)[:12]
    client = TestClient(create_app())
    frames = [base64.b64encode(msgpack.packb(m)).decode() for m in msgs]
    client.post("/frames", json={"frames": frames, "sims": 0})
    files = os.listdir(tmp_path)
    assert len(files) == 1
    assert load_game(os.path.join(tmp_path, files[0])) == json.loads(json.dumps(msgs))
