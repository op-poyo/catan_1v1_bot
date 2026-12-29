import numpy as np
import pytest

torch = pytest.importorskip("torch")

pytest.importorskip("catan1v1.external.jv_torch")
from catan1v1.core import search as S  # noqa: E402
from catan1v1.rl import azloop as A  # noqa: E402
from catan1v1.rl import hexzero as H  # noqa: E402
from catan1v1.rl.jvsearch import TorchEvaluator, search_config  # noqa: E402


def _shard(**kw):
    torch.manual_seed(0)
    net = H.make(d=16, dg=32, hid=16, blocks=2).to(H.DEV).eval()
    pools = [S.SearchPool(8, search_config(f"sims={s}", threads=1)) for s in (4, 8)]
    opps = [("bot:greedy", "greedy")]
    return A.gen_shard(net, opps, np.ones(1), *pools, TorchEvaluator(net), 8, 0, 0.25, 0.0, threads=1, **kw)


def test_adaptive_full_searches():
    base, bi = _shard()
    assert bi["skipped"] == 0 and np.all(base["w"] == 1.0)
    d, info = _shard(sure=0.0, p_sure=0.05, skip_fast=0.0)
    assert info["skipped"] > 0 and info["full"] < bi["full"]
    up = d["upgraded"] == 0
    assert np.allclose(d["w"][up], 5.0) and np.all(d["w"][~up] == 1.0)
    assert len(d["w"]) == len(d["z"]) == info["rows"]


def test_critical_counts_hidden_cards_as_vp():
    from catan1v1.core import engine as E

    o = np.zeros((3, E.OBS_DIM), np.float32)
    for row, (vme, vop, hid) in enumerate([(10, 12, 2), (10, 12, 1), (10, 14, 0)]):
        for k, v, sc in (
            ("vp_me", vme, 15),
            ("vp_pub_op", vop, 15),
            ("vp_to_win", 15 - vme, 15),
            ("dev_hidden_op", hid, 5),
        ):
            o[row, E.glob_index(k)] = v / sc
    assert A.critical(o, 1).tolist() == [True, False, False]
    assert A.critical(o, 2).tolist() == [True, True, False]


def test_value_rows_and_train(tmp_path):
    d, info = _shard(p_value=0.5)
    n = info["value_rows"]
    assert n > 0 and len(d["v_obs"]) == len(d["v_game"]) == n
    assert set(np.unique(d["v_z"])) <= {-1.0, 0.0, 1.0}
    data = tmp_path / "r1"
    data.mkdir()
    np.savez_compressed(data / "shard_000.npz", **d)
    torch.manual_seed(0)
    H.save(H.make(d=16, dg=32, hid=16, blocks=2), str(tmp_path / "m.pt"), {})
    out = tmp_path / "o.pt"
    A.main(["train", "--model", str(tmp_path / "m.pt"), "--data", str(data), "--out", str(out), "--batch", "16",
            "--epochs", "1"])  # fmt: skip
    assert out.exists()


def test_interval_luck():
    cl = np.array([0.0, 0.3, 0.1, 0.5])
    game, ply = np.array([0, 0, 1, 1]), np.array([5, 9, 2, 1])
    total = np.array([1.0, 0.7])
    assert np.allclose(A.interval_luck(cl, total, game, ply), [0.3, 0.7, 0.6, -0.4])


def test_luck_targets(tmp_path):
    from catan1v1.core import tools as T

    d, info = _shard(p_value=0.5, luck=True)
    assert info["luck"]["roll"]["n"] > 0 and info["luck"]["unmatched"] == 0
    assert len(d["luck"]) == len(d["z"]) and len(d["v_luck"]) == len(d["v_z"])
    assert np.abs(d["luck"]).sum() > 0
    data = tmp_path / "r1"
    data.mkdir()
    np.savez_compressed(data / "shard_000.npz", **d)
    off = A.load_rows([str(data)], 0.97, 0.04, luck_coef=0.0)
    plain = T.lambda_returns(off["root"], off["z"], off["decider"], off["game"], off["ply"], 0.97)
    assert np.allclose(off["g"], np.clip(plain, -1, 1), atol=1e-6)
    on = A.load_rows([str(data)], 0.97, 0.04)
    assert not np.allclose(on["g"], off["g"]) and np.all(np.abs(on["g"]) <= 1)
    assert not np.allclose(on["v_z"], off["v_z"])


def test_adapt_tiers_and_dev_belief():
    torch.manual_seed(0)
    net = H.make(d=16, dg=32, hid=16, blocks=2).to(H.DEV).eval()
    fast = S.SearchPool(8, search_config("sims=4", threads=1))
    full = [S.SearchPool(8, search_config(f"sims={max(8, int(16 * m))}", threads=1)) for _, m in A.ADAPT]
    opps = [("bot:greedy", "greedy")]
    d, info = A.gen_shard(net, opps, np.ones(1), fast, full, TorchEvaluator(net), 8, 0, 0.25, 0.0, threads=1,
                          adapt=True, dev_belief=True)  # fmt: skip
    assert info["full"] > 0 and len(d["root"]) == len(d["z"]) == info["rows"]
    assert np.all(np.abs(d["root"]) <= 1.0)
    sims = d["visits"].sum(1)
    assert sims.max() > sims.min()  # unsure and sure moves got different budgets


def test_second_settlements_plain_and_unrecorded():
    d, info = _shard(settle2_plain=True)
    assert info["settle2_plain"] == 16
    assert info["full"] == info["rows"] == len(d["z"])
    assert _shard()[1]["settle2_plain"] == 0


def test_aux_targets_and_train(tmp_path):
    d, info = _shard(p_value=0.5)
    assert d["finals"].shape == (8, A.E.FINAL_DIM) and len(d["dev"]) == len(d["z"]) and len(d["v_dev"]) == len(d["v_z"])
    old = {k: v for k, v in d.items() if k not in ("finals", "dev", "v_dev")}
    for name, shard in (("r1", d), ("r0", old)):
        (tmp_path / name).mkdir()
        np.savez_compressed(tmp_path / name / "shard_000.npz", **shard)
    rows = A.load_rows([str(tmp_path / "r1"), str(tmp_path / "r0")], 0.97, 0.04)
    n_new = len(d["z"])
    assert np.all(rows["a_w"][:n_new] == 1) and np.all(rows["a_w"][n_new:] == 0)
    assert rows["a_vp"].min() >= 0 and rows["a_vp"].max() <= 30 and rows["a_node"].max() <= 4
    assert len(rows["v_a_w"]) == len(rows["v_z"])
    torch.manual_seed(0)
    H.save(H.make(d=16, dg=32, hid=16, blocks=2), str(tmp_path / "m.pt"), {})
    out = tmp_path / "o.pt"
    A.main(["train", "--model", str(tmp_path / "m.pt"), "--data", str(tmp_path / "r1"), str(tmp_path / "r0"),
            "--out", str(out), "--batch", "16", "--epochs", "1", "--aux", "0.25", "--aux-lr", "1e-3"])  # fmt: skip
    net = H.load(str(out))
    assert net.has_aux
    assert len(net(torch.zeros(2, A.E.OBS_DIM, device=H.DEV))) == 2


def test_qatan_opponent():
    pytest.importorskip("cppanatron")
    torch.manual_seed(0)
    net = H.make(d=16, dg=32, hid=16, blocks=2).to(H.DEV).eval()
    pools = [S.SearchPool(4, search_config(f"sims={s}", threads=1)) for s in (4, 8)]
    opps = [("qatan", A.qatan_side("preset=v53_fast,search=0,opening=0"))]
    d, info = A.gen_shard(net, opps, np.ones(1), *pools, TorchEvaluator(net), 4, 0, 0.25, 1.0, threads=1)
    bridge = info["vs"]["qatan_bridge"]
    assert bridge["moves"] > 100 and bridge.get("turn_desync", 0) == 0 and bridge.get("desync", 0) == 0
    assert len(d["z"]) > 0 and (d["opp"] == 0).all()
