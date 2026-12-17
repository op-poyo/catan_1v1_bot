import pytest

pytest.importorskip("catanatron")
pytest.importorskip("torch")

from catan1v1.rl import catanatron_match as CM  # noqa: E402


@pytest.mark.parametrize("rules", ["colonist", "standard"])
def test_every_catanatron_move_maps_to_a_legal_engine_move(rules):
    CM._init("jv", "plain", rules)
    res = [CM._game((seed, "random")) for seed in range(2)]
    assert sum(r["decisions"] for r in res) > 50
    assert all(r["mismatch"] == 0 and r["fallback"] == 0 for r in res)
    assert all(r["win"] is not None for r in res)
