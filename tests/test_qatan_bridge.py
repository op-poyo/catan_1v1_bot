import json
from collections import Counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")

pytest.importorskip("catan1v1.external.jv_torch")
Q = pytest.importorskip("catan1v1.external.qatan")
from catan1v1.external.jvstokes import E  # noqa: E402
from catan1v1.rl import hexzero as H  # noqa: E402
from catan1v1.rl import qatanmatch as M  # noqa: E402


def test_maps_cover_board():
    assert sorted(Q.N2C) == list(range(54)) and len(set(Q.EDGES)) == 72 and len(set(Q.T2C)) == 19
    d, land, ports = Q.layout(E.Game(seed=4).state())
    assert len(land) == 19 and len(ports) == 9
    assert sorted(Counter(d["node_port"][d["node_port"] >= 0].tolist()).values()) == [2] * 5 + [8]


def test_random_games_mirror_exactly():
    """Random jvstokes games replay into cppanatron with the same legal moves, hands and bank."""
    G = 24
    env = E.VecEnv(G, seed=2, threads=1, config=E.Config(auto_forced=0))
    env.reset()
    boards = [Q.layout(E.decode_state(s)) for s in env.get_flat_states(np.arange(G))]
    env.set_states(np.arange(G), np.stack([E.encode_state(b[0]) for b in boards]), np.arange(1, G + 1, dtype=np.uint64))
    mirrors = [Q.Mirror(land, ports, seed=k) for k, (_, land, ports) in enumerate(boards)]
    mask, player = env.mask.copy(), env.player.copy()
    rng = np.random.default_rng(0)
    res, extra = np.full(G, -9), Counter()
    while (res == -9).any():
        live = res == -9
        acts = np.array([rng.choice(np.flatnonzero(m)) for m in mask], np.int32)
        for i in np.flatnonzero(live):
            m = mirrors[i]
            if not m.pending and m.g.current_player_index == player[i]:
                cpp_legal = {Q.to_jv(x) for x in m.g.playable_actions}
                jv_legal = set(np.flatnonzero(mask[i]).tolist())
                assert jv_legal <= cpp_legal
                extra.update(E.action_name(a).split("(")[0] for a in cpp_legal - jv_legal)
        pre = {i: env.get_state(i) for i in np.flatnonzero(live)}
        mover = player.copy()
        _, mask, player, done, info = env.step(acts)
        mask, player = mask.copy(), player.copy()
        for i in np.flatnonzero(live):
            if done[i] > 0:
                res[i] = info[i, 0]
            else:
                mirrors[i].apply(int(acts[i]), int(mover[i]), pre[i], env.get_state(i))
    stats = Counter()
    for m in mirrors:
        stats.update(m.stats)
    assert not {k for k in stats if not k.startswith("turn_desync")}, stats
    assert set(extra) <= {"trade"}  # only jvstokes's no-trading-back rule is stricter


def test_match_against_bare_qatan(tmp_path):
    torch.manual_seed(0)
    model = str(tmp_path / "tiny.pt")
    H.save(H.make(d=16, dg=32, hid=16, blocks=2), model)
    out = str(tmp_path / "r.json")
    M.main(["--model", model, "--a", "plain", "--b", "qatan:preset=bare,device=cpu", "--pairs", "1",
            "--threads", "1", "--out", out])  # fmt: skip
    r = json.load(open(out))
    assert sum(r["pair_scores"].values()) == 1 and r["bridge"]["moves"] > 0
    assert not {"desync", "fallback", "missing", "hand_fix", "bank_fix"} & set(r["bridge"])


def test_qatan_plays_only_setup_moves(tmp_path):
    torch.manual_seed(0)
    model = str(tmp_path / "tiny.pt")
    H.save(H.make(d=16, dg=32, hid=16, blocks=2), model)
    out = str(tmp_path / "r.json")
    M.main(["--model", model, "--a", "plain", "--a-settle2", "qatan:preset=bare,device=cpu", "--moves", "setup",
            "--b", "plain", "--pairs", "1", "--threads", "1", "--out", out])  # fmt: skip
    r = json.load(open(out))
    assert r["a"] == "plain [setup: qatan:preset=bare,device=cpu]"
    assert 0 < r["bridge"]["moves"] <= 8
    assert not {"desync", "fallback", "missing", "hand_fix", "bank_fix"} & set(r["bridge"])


def test_teacher_shards_train(tmp_path):
    from catan1v1.rl import qatanteach as QT
    from catan1v1.rl import teacher as T

    torch.manual_seed(0)
    model = str(tmp_path / "tiny.pt")
    H.save(H.make(d=16, dg=32, hid=16, blocks=2), model)
    data = str(tmp_path / "data")
    QT.main(["--model", model, "--out", data, "--preset", "bare", "--device", "cpu", "--envs", "2",
             "--shards", "2", "--threads", "1", "--p-ours", "1"])  # fmt: skip
    d = np.load(f"{data}/shard_000.npz")
    assert len(d["z"]) > 50 and set(np.unique(d["by"])) == {0, 1}
    assert (d["pol"].sum(1) == 1).all() and d["mask"][np.arange(len(d["z"])), d["pol"].argmax(1)].all()
    out = str(tmp_path / "taught.pt")
    T.main(["train", "--model", model, "--data", data, "--out", out, "--epochs", "1", "--batch", "16",
             "--keep", "0.3", "--weight-setup", "3", "--weight-robber", "3"])  # fmt: skip
    H.load(out)
