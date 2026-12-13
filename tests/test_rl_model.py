import pytest

torch = pytest.importorskip("torch")

from catan1v1.rl.model import Net, RLBot, load_net, save_net  # noqa: E402
from catan1v1.rl.train import behaviour_clone  # noqa: E402
from catan1v1.simulate import play_game  # noqa: E402


def test_rl_bot_round_trip_and_plays(tmp_path):
    path = str(tmp_path / "net.pt")
    save_net(Net(32), path)
    assert load_net(path).hidden == 32
    res = play_game([RLBot(path=path), RLBot(path=path, sample=True)], seed=1)
    assert res.turns > 0


def test_behaviour_clone_smoke(tmp_path):
    path = str(tmp_path / "bc.pt")
    behaviour_clone(games=2, out=path, workers=1, epochs=1, hidden=16)
    assert load_net(path).hidden == 16
