import numpy as np
import pytest
import torch

pytest.importorskip("catan1v1.external.jv_torch")
from catan import search as S  # noqa: E402

from catan1v1.rl import azloop as A  # noqa: E402
from catan1v1.rl import hexzero as H  # noqa: E402
from catan1v1.rl.jvsearch import TorchEvaluator, search_config  # noqa: E402


def _shard(**kw):
    torch.manual_seed(0)
    net = H.make(d=16, dg=32, hid=16, blocks=2).to(H.DEV).eval()
    pools = [S.SearchPool(8, search_config(f"sims={s}", threads=1)) for s in (4, 8)]
    opps = [("bot:greedy", A.E.BOTS["greedy"])]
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
    from catan1v1.external.jvstokes import E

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
