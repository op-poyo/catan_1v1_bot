from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("catan1v1.external.jvstokes")
from catan1v1.colonist.state import D  # noqa: E402

FIXTURE = Path(D.__file__).resolve().parents[1] / "tests" / "fixtures" / "dcog_synthetic_match.json.gz"
MODEL = Path(__file__).resolve().parents[1] / "models" / "hexL.pt"
pytestmark = pytest.mark.skipif(not (FIXTURE.exists() and MODEL.exists()), reason="needs jvstokes fixture and hexL")


def test_advice_follows_a_vinco_match():
    from catan1v1.colonist.advisor import Advisor
    from catan1v1.colonist.vinco import VincoGame

    adv, game = Advisor(str(MODEL), sims=16), VincoGame()
    matches = D.load_matches([FIXTURE])
    mine = 0
    for m in matches[:60]:
        game.feed(m)
        a = adv.advise_vinco(game)
        assert a["ok"], a
        view = game.adapter.view
        if a["my_turn"] and view.get("phase") != "discard" and view.get("winner") is None:
            mine += 1
            offered = [{"kind": x["kind"], "args": list(x.get("args") or [])} for x in view.get("actions") or []]
            enc = game.adapter.codec.encode(a["moves"][0]["action"])
            assert {"kind": enc["kind"], "args": list(enc["args"])} in offered
            assert a["moves"][0]["text"]
    assert mine > 5


def test_vinco_endpoint_is_off_by_default(monkeypatch):
    from fastapi.testclient import TestClient

    from catan1v1.colonist.server import create_app

    monkeypatch.delenv("CATAN_ADVISOR_VINCO", raising=False)
    r = TestClient(create_app(str(MODEL))).post("/vinco", json={"matches": []}).json()
    assert not r["ok"] and "off" in r["error"]
    monkeypatch.setenv("CATAN_ADVISOR_VINCO", "1")
    client = TestClient(create_app(str(MODEL)))
    r = client.post("/vinco", json={"matches": D.load_matches([FIXTURE])[:3], "refresh": True}).json()
    assert r["ok"], r
