import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

pytest.importorskip("catan1v1.external.jv_torch")
from catan1v1.rl import hexzero as H  # noqa: E402
from catan1v1.rl import setupmatch as M  # noqa: E402


def test_second_settle_flag():
    env = M.E.VecEnv(1, seed=0, threads=1)
    obs, mask, _ = env.reset()
    flags = []
    for _ in range(8):
        flags.append(bool(M.second_settle(env, np.array([0]))[0]))
        obs, mask, *_ = env.step(np.array([int(np.flatnonzero(mask[0])[0])], np.int32))
    assert flags == [False] * 4 + [True, False, True, False]


def test_paired_match(tmp_path):
    torch.manual_seed(0)
    model = str(tmp_path / "tiny.pt")
    H.save(H.make(d=16, dg=32, hid=16, blocks=2), model)
    out = str(tmp_path / "r.json")
    M.main(["--model", model, "--a", "plain", "--a-settle2", "rollout:k=2,rollouts=2,envs=16", "--b", "plain",
            "--pairs", "2", "--threads", "1", "--out", out])  # fmt: skip
    r = json.load(open(out))
    assert r["pairs"] == 2 and 0 <= r["rate"] <= 1 and sum(r["pair_scores"].values()) == 2


def test_pairs_share_board():
    env = M.E.VecEnv(4, seed=3, threads=1)
    env.reset()
    st = env.get_flat_states(np.arange(0, 4, 2))
    env.set_states(np.arange(4), np.repeat(st, 2, 0), np.repeat(np.array([5, 9], np.uint64), 2))
    s = env.get_flat_states(np.arange(4))
    assert (s[0] == s[1]).all() and (s[2] == s[3]).all() and not (s[0] == s[2]).all()


def test_search_player_plain_second_settle(tmp_path):
    torch.manual_seed(0)
    net = H.make(d=16, dg=32, hid=16, blocks=2)
    env = M.E.VecEnv(2, seed=1, threads=1)
    obs, mask, _ = env.reset()
    for _ in range(4):
        obs, mask, *_ = env.step(np.array([int(np.flatnonzero(m)[0]) for m in mask], np.int32))
    idx = np.arange(2)
    assert M.second_settle(env, idx).all()
    f = M.J.search_player(net, 2, "sims=8,settle2=plain", threads=1)
    f.player = env.player
    assert (f(env, obs, mask, idx) == H.act(net, obs[idx], mask[idx], greedy=True)[0]).all()


def test_setup_and_robber_selectors():
    env = M.E.VecEnv(1, seed=0, threads=1)
    obs, mask, _ = env.reset()
    flags = []
    for _ in range(8):
        flags.append(bool(M.setup_moves(env, np.array([0]))[0]))
        obs, mask, *_ = env.step(np.array([int(np.flatnonzero(mask[0])[0])], np.int32))
    assert flags == [True] * 8 and not M.robber_moves(env, np.array([0]))[0]


def test_robber_upgrade_swaps_a_tile_that_also_blocks_us():
    from catan1v1.rl import robber as R

    tn = M.E.topology()["tile_nodes"]
    t1, t2 = next((a, b) for a in range(19) for b in range(a + 1, 19) if not set(tn[a]) & set(tn[b]))
    d = M.E.Game(seed=0).state()
    d.update(phase=R.ROBBER, robber=next(t for t in range(19) if t not in (t1, t2)))
    d["p1_res"][:] = [1, 0, 0, 0, 0]
    for t in (t1, t2):
        d["tile_res"][t], d["tile_num"][t] = 4, 9
        d["node_owner"][tn[t][0]], d["node_level"][tn[t][0]] = 1, 1
    d["node_owner"][tn[t1][3]], d["node_level"][tn[t1][3]] = 0, 1

    class Env:
        def get_flat_states(self, idx):
            return M.E.encode_state(d)[None].repeat(len(idx), 0)

    mask = np.zeros((1, M.E.NUM_ACTIONS), np.uint8)
    mask[0, M.E.A_ROBBER + t1] = mask[0, M.E.A_ROBBER + t2] = 1
    acts = np.array([M.E.A_ROBBER + t1], np.int32)
    assert R.upgrade(Env(), np.array([0]), acts, mask, np.array([0]))[0] == M.E.A_ROBBER + t2
