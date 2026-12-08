import random

import pytest

torch = pytest.importorskip("torch")

from catan1v1.game import GameState  # noqa: E402
from catan1v1.rl.alphazero import (  # noqa: E402
    AZBot,
    AZSearch,
    NumpyNet,
    _selfplay_worker,
    _train_steps,
    search_actions,
)
from catan1v1.rl.encoding import OBS_SIZE, encode  # noqa: E402
from catan1v1.rl.model import Net, load_net, save_net  # noqa: E402
from catan1v1.rules import COLONIST_1V1  # noqa: E402
from catan1v1.strategies import champion_bot  # noqa: E402

CFG = dict(sims=8, fast_sims=4, full_frac=0.5, champ_frac=0.0, temp_moves=4)


def _net(seed=0):
    torch.manual_seed(seed)
    return Net(64).eval()


def test_numpy_net_matches_torch():
    net = _net()
    s = GameState(COLONIST_1V1, seed=1)
    obs = encode(s, 0)
    mask = torch.ones(1, len(NumpyNet(net)(obs)[0]), dtype=torch.bool)
    with torch.no_grad():
        logits, v = net(torch.tensor([obs]), mask)
    nl, nv = NumpyNet(net)(obs)
    assert abs(float(v[0]) - nv) < 1e-4
    assert max(abs(a - b) for a, b in zip(logits[0].tolist(), nl)) < 1e-3


def test_search_returns_legal_moves_and_visit_counts():
    s = GameState(COLONIST_1V1, seed=2)
    bot, opp = champion_bot(), champion_bot()
    search = AZSearch(NumpyNet(_net()), heuristic_mix=0.5, rng=random.Random(0))
    checked = 0
    while not s.is_over and checked < 25:
        acts = search_actions(s)
        if len(acts) > 1:
            root, visits, q = search.run(s, 16, noise=True)
            assert root == acts
            assert sum(visits) == 16
            assert -1.0 <= q <= 1.0
            checked += 1
        s.apply((bot if s.decider() == 0 else opp).decide(s))
    assert checked == 25


def test_search_prefers_winning_move():
    """With a value head that knows nothing, search still finds a move that ends the game."""
    s = GameState(COLONIST_1V1, seed=3)
    bot = champion_bot()
    while not s.is_over:
        snap = s.copy()
        s.apply(bot.decide(s))
        if s.is_over:
            break
    winner = s.winner
    for a in snap.legal_actions():
        t = snap.copy()
        t.apply(a)
        if t.is_over and t.winner == winner:
            break
    else:
        pytest.skip("final move was not a single winning action")
    acts, visits, _ = AZSearch(NumpyNet(_net()), rng=random.Random(0)).run(snap, 200)
    best = acts[max(range(len(acts)), key=lambda j: visits[j])]
    from catan1v1.rl.action_space import ACTIONS

    t = snap.copy()
    t.apply(ACTIONS[best])
    assert t.is_over and t.winner == winner


def test_selfplay_and_training_step(tmp_path):
    net = _net()
    sd = net.state_dict()
    obs, legal, pis, zs, qs, _ = _selfplay_worker((sd, 64, 7, 1, CFG))
    assert obs.shape == (len(legal), OBS_SIZE)
    assert len(pis) == len(legal) == len(zs) == len(qs)
    assert all(abs(sum(p) - 1) < 1e-6 and len(p) == len(lg) for p, lg in zip(pis, legal))
    assert set(zs.tolist()) <= {-1.0, 0.0, 1.0}
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    lp, lv = _train_steps(net, opt, [obs, legal, pis, zs, qs], 3, 16, 0.5)
    assert lp > 0 and lv >= 0
    path = str(tmp_path / "az.pt")
    save_net(net, path)
    assert load_net(path).hidden == 64


def test_azbot_plays_full_game(tmp_path):
    path = str(tmp_path / "az.pt")
    save_net(_net(), path)
    bots = [AZBot(path=path, sims=4, seed=0), champion_bot()]
    s = GameState(COLONIST_1V1, seed=4)
    while not s.is_over:
        a = bots[s.decider()].decide(s)
        assert a in s.legal_actions()
        s.apply(a)
    assert s.winner in (0, 1)
