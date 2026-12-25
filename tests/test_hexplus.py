import numpy as np
import pytest

torch = pytest.importorskip("torch")

pytest.importorskip("catan1v1.external.jv_torch")
from catan1v1.external.jvstokes import E  # noqa: E402
from catan1v1.rl import hexplus as HP  # noqa: E402
from catan1v1.rl import hexzero as H  # noqa: E402


def _obs(n=8, seed=0):
    env = E.VecEnv(n, seed=seed, threads=1, priv=True)
    env.reset()
    rng = np.random.default_rng(seed)
    for _ in range(rng.integers(30, 80)):
        m = env.mask.astype(float)
        env.step((m * rng.random(m.shape)).argmax(1).astype(np.int32))
    return env


def test_upgrade_starts_identical(tmp_path):
    base = H.make(d=32, dg=64, hid=32, blocks=4)
    for p in base.parameters():
        torch.nn.init.normal_(p, std=0.05)
    path = str(tmp_path / "b.pt")
    H.save(base, path)
    up = H.load(path, attn=(2, 4), aux=True)
    o = torch.from_numpy(_obs().obs).to(H.DEV)
    with torch.no_grad():
        l0, v0 = base.eval()(o)
        l1, v1, aux = up.eval()(o, aux=True)
    assert torch.allclose(l0, l1, atol=1e-5) and torch.allclose(v0, v1, atol=1e-5)
    assert aux["opp_dev"].shape == (8, HP.N_DEV, HP.OPP_DEV_CLASSES)
    assert aux["own_node"].shape == (8, E.NUM_NODES, HP.NODE_CLASSES)
    assert aux["own_edge"].shape == (8, E.NUM_EDGES, HP.EDGE_CLASSES)
    assert HP.vp_belief(up, o).shape == (8, HP.OPP_DEV_CLASSES)


def test_opp_dev_target_matches_hidden_hand():
    env = _obs(16, seed=3)
    cls = HP.opp_dev_class(env.priv)
    for i in range(16):
        s = env.get_state(i)
        opp = 1 - int(env.player[i])
        held = np.asarray(s[f"p{opp}_dev"]) + np.asarray(s[f"p{opp}_dev_new"])
        assert (cls[i] == np.minimum(held, 3)).all()


def test_end_targets_backfill():
    T, N = 4, 2
    done = np.full((T, N), -1)
    done[2, 0] = 1
    final = np.zeros(E.FINAL_DIM, np.int32)
    final[0], final[1], final[2], final[3] = 1, 7, 15, 40
    tg = HP.end_targets(done, np.zeros((T, N), np.int64), np.full((T, N), 30), {(2, 0): final})
    assert tg["w"][:, 0].tolist() == [1, 1, 1, 0] and tg["w"][:, 1].sum() == 0
    assert tg["vp"][0, 0] == 7 - 15 + 15
