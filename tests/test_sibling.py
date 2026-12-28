import glob

import numpy as np

from catan1v1.core import engine as E
from catan1v1.rl import sibling


def test_children_match_shared_seed_playout_envs():
    env = E.VecEnv(4, seed=3, threads=1, config=E.Config(auto_forced=0))
    obs, mask, _ = env.reset()
    rng = np.random.default_rng(0)
    for _ in range(200):
        obs, mask, *_ = env.step(np.array([rng.choice(np.flatnonzero(m)) for m in mask], np.int32))
    st = env.get_flat_states(np.arange(4))
    cand = np.array([np.flatnonzero(m)[:1].repeat(2) for m in mask], np.int32)
    seeds = rng.integers(1, 2**63, (4, 3), dtype=np.uint64)
    o, m, sign, ro, rm = sibling.Children(4 * 2 * 2, 1, 0).build(st, cand, seeds, np.array([[0, 2]] * 4))
    ref = E.VecEnv(1, seed=9, threads=1, config=E.Config(auto_forced=0))
    ref.set_states([0], st[1:2], seeds[1, 2:3])
    assert np.array_equal(ro[1], ref.obs[0])
    ref.step(cand[1, 1:2])
    assert np.array_equal(o.reshape(4, 2, 2, -1)[1, 1, 1], ref.obs[0])
    assert set(np.unique(sign)) <= {-1.0, 1.0}


def test_gen_and_train_smoke(tmp_path, capsys):
    out = str(tmp_path / "data")
    sibling.main(["gen", "--model", "models/net_a4.pt", "--out", out, "--positions", "8", "--batch", "4",
                  "--envs", "16", "--sample", "0.5", "--warmup", "40", "--cands", "3", "--rolls", "2",
                  "--shards", "1", "--threads", "2"])  # fmt: skip
    d = np.load(glob.glob(out + "/shard_*.npz")[0])
    assert d["Q"].shape[1:] == (3, 2) and len(d["state"]) == len(d["seeds"]) == len(d["cand"])
    sibling.main(["train", "--model", "models/net_a4.pt", "--data", out, "--out", str(tmp_path / "net.pt"),
                  "--bs", "2", "--epochs", "1", "--copies", "2", "--eval-copies", "2", "--val", "0.5",
                  "--threads", "2"])  # fmt: skip
    assert "epoch 1" in capsys.readouterr().out and (tmp_path / "net.pt").exists()
