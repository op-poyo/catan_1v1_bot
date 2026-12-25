import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

pytest.importorskip("catan1v1.external.jv_torch")
from catan1v1.rl import hexzero as H  # noqa: E402
from catan1v1.rl import review as R  # noqa: E402


def test_kind_and_tags():
    assert R.kind(R.E.A_END) == "end" and R.kind(R.E.A_ROAD + 3) == "road" and R.kind(R.E.A_TRADE) == "trade"
    g = R.E.Game(seed=0)
    assert R.tags(g.state()) == ["setup_settle", "setup0"]


def test_play_then_audit(tmp_path):
    torch.manual_seed(0)
    model = str(tmp_path / "tiny.pt")
    H.save(H.make(d=16, dg=32, hid=16, blocks=2), model)
    pos = str(tmp_path / "pos.npz")
    R.main(["play", "--model", model, "--games", "2", "--p-sample", "0.2", "--out", pos])
    stats = json.load(open(pos.replace(".npz", "_play.json")))
    assert stats["games"] == 2 and stats["positions"] > 4
    out = str(tmp_path / "audit.json")
    R.main(["audit", "--model", model, "--pos", pos, "--games", "2", "--max-pos", "12", "--players", "sims=8",
            "--oracle", "sims=16", "--rollouts", "2", "--envs", "16", "--threads", "1", "--out", out])  # fmt: skip
    cats = json.load(open(out))["categories"]
    assert cats["all"]["n"] <= 12 and {"plain", "sims=8"} <= set(cats["all"])
    assert np.isfinite(cats["all"]["plain"]["win_lost_per_game"])
