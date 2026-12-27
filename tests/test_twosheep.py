import json
from pathlib import Path

import numpy as np
import pytest

from catan1v1.colonist.twosheep import TwoSheepGame

ROOT = Path(__file__).resolve().parents[1]
SETUP = ROOT / "tests" / "data" / "twosheep_setup.json"
MODEL = ROOT / "models" / "net_a4.pt"


def _game(path=SETUP) -> TwoSheepGame:
    g = TwoSheepGame()
    assert g.feed(json.loads(path.read_text()))
    return g


def test_setup_position_maps_onto_the_engine():
    g = _game()
    st = g.state()
    assert sorted(np.bincount(st["tile_res"], minlength=6).tolist()) == sorted([3, 4, 4, 4, 3, 1])
    assert (st["tile_num"] == 0).sum() == 1 and st["tile_num"][st["robber"]] == 0
    assert (st["node_port"] >= 0).sum() == 18 and (st["node_port"] == 5).sum() == 8
    assert (st["node_owner"] >= 0).sum() == 1 and (st["edge_owner"] >= 0).sum() == 1
    assert st["phase"] == 0 and st["decision"] == g.human == 1 and st["setup_step"] == 1


def test_midgame_phases_hands_and_dice():
    mid = json.loads((ROOT / "tests" / "data" / "twosheep_midgame.json").read_text())
    g = TwoSheepGame()
    g.feed(mid["robber"])
    st = g.state()
    assert st["phase"] == 5 and st["decision"] == g.human and st["last_roll"] == 7
    g.feed(mid["bot_turn"])
    st = g.state()
    assert st["phase"] == 3 and st["decision"] == 0 and st["last_roll"] == 8
    assert (st["bank"] + st["p0_res"] + st["p1_res"] == 19).all()
    assert st["p0_dev"].sum() + st["p0_dev_new"].sum() == 1 and st["deck_n"] == 24
    assert st["dice_cards_left"] == 36 - 17 and st["dice_sevens"].tolist() == [0, 1]


def test_same_snapshot_is_not_a_change():
    g = _game()
    assert not g.feed(json.loads(SETUP.read_text()))


@pytest.mark.skipif(not MODEL.exists(), reason="needs net_a4")
def test_advice_and_endpoint():
    from fastapi.testclient import TestClient

    from catan1v1.colonist.advisor import Advisor
    from catan1v1.colonist.server import create_app

    a = Advisor(str(MODEL), sims=0).advise_twosheep(_game())
    assert a["ok"] and a["my_turn"] and a["moves"][0]["kind"] == "build_settlement"
    client = TestClient(create_app(str(MODEL)))
    r = client.post("/twosheep", json={**json.loads(SETUP.read_text()), "sims": 0}).json()
    assert r["ok"], r
