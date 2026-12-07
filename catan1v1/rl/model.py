"""Policy/value network and the bot that plays it (needs ``torch``)."""

from __future__ import annotations

import os

import torch
from torch import nn

from ..bots.base import Bot
from ..game import Action, GameState
from .action_space import ACTION_INDEX, NUM_ACTIONS, index_to_action
from .encoding import OBS_SIZE, encode

DEFAULT_MODEL = os.path.join(os.path.dirname(__file__), "..", "..", "models", "rl.pt")


class Net(nn.Module):
    def __init__(self, hidden: int = 512) -> None:
        super().__init__()
        self.hidden = hidden
        self.body = nn.Sequential(nn.Linear(OBS_SIZE, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.pi = nn.Linear(hidden, NUM_ACTIONS)
        self.v = nn.Linear(hidden, 1)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor):
        h = self.body(obs)
        logits = self.pi(h).masked_fill(~mask, -1e9)
        return logits, torch.tanh(self.v(h)).squeeze(-1)


def save_net(net: Net, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"hidden": net.hidden, "state_dict": net.state_dict()}, path)


def load_net(path: str) -> Net:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    net = Net(ckpt["hidden"])
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return net


class RLBot(Bot):
    """Plays the trained network: greedy by default, sampling during training."""

    name = "rl"

    def __init__(self, path: str | None = None, net: Net | None = None, sample: bool = False) -> None:
        self.path = path or DEFAULT_MODEL
        self.net = net
        self.sample = sample

    def __getstate__(self):
        d = dict(self.__dict__)
        if self.path and os.path.exists(self.path) and not self.sample:
            d["net"] = None  # reload from disk in worker processes
        return d

    def _ensure(self) -> Net:
        if self.net is None:
            torch.set_num_threads(1)
            self.net = load_net(self.path)
        return self.net

    @torch.no_grad()
    def act(self, state: GameState):
        """Return ``(action, (obs, legal, index, logp, value))``; info is None for forced moves."""
        legal_actions = state.legal_actions()
        legal = [ACTION_INDEX[a] for a in legal_actions if a in ACTION_INDEX]
        if len(legal) <= 1:
            return (index_to_action(legal[0]) if legal else legal_actions[0]), None
        obs = encode(state, state.decider())
        mask = torch.zeros(1, NUM_ACTIONS, dtype=torch.bool)
        mask[0, legal] = True
        logits, v = self._ensure()(torch.tensor([obs]), mask)
        logp = torch.log_softmax(logits[0], -1)
        i = int(torch.multinomial(logp.exp(), 1)) if self.sample else int(logits[0].argmax())
        return index_to_action(i), (obs, legal, i, float(logp[i]), float(v[0]))

    def decide(self, state: GameState) -> Action:
        return self.act(state)[0]
