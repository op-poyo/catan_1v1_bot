"""Residual MLP policy/value net exported to numpy, and the bot that plays it without torch.

``catan1v1.rl.gpu`` trains the net; ``export_npz`` writes the weights so that the bot runs anywhere
numpy is available (e.g. jvstokes's virtualenv for head-to-head matches).
"""

from __future__ import annotations

import os

import numpy as np

from ..bots.base import Bot
from ..game import Action, GameState
from .action_space import ACTION_INDEX, NUM_ACTIONS, index_to_action
from .encoding import encode


class NpzNet:
    """Numpy forward pass of ``gpu.PVNet`` weights saved by ``gpu.export_npz``."""

    def __init__(self, path: str) -> None:
        z = np.load(path)
        self.blocks = int(z["blocks"])
        self.w = {k: z[k].astype(np.float32) for k in z.files if k != "blocks"}

    def __call__(self, obs: np.ndarray):
        w = self.w
        x = (obs - w["mean"]) / w["std"]
        h = np.maximum(x @ w["inp.w"] + w["inp.b"], 0.0)
        for i in range(self.blocks):
            y = np.maximum(h @ w[f"b{i}.0.w"] + w[f"b{i}.0.b"], 0.0)
            h = np.maximum(h + y @ w[f"b{i}.1.w"] + w[f"b{i}.1.b"], 0.0)
        return h @ w["pi.w"] + w["pi.b"], np.tanh(h @ w["v.w"] + w["v.b"])[..., 0]


class NetBot(Bot):
    """Plays the highest-probability legal move of an exported net."""

    name = "net"

    def __init__(self, path: str | None = None) -> None:
        self.path = path or os.path.join(os.path.dirname(__file__), "..", "..", "models", "ppo.npz")
        self.net = None

    def __getstate__(self):
        return {**self.__dict__, "net": None}

    def decide(self, state: GameState) -> Action:
        acts = state.legal_actions()
        idx = [ACTION_INDEX[a] for a in acts if a in ACTION_INDEX]
        if len(idx) <= 1:
            return index_to_action(idx[0]) if idx else acts[0]
        if self.net is None:
            self.net = NpzNet(self.path)
        logits, _ = self.net(np.asarray(encode(state, state.decider()), np.float32))
        masked = np.full(NUM_ACTIONS, -np.inf, np.float32)
        masked[idx] = logits[idx]
        return index_to_action(int(masked.argmax()))
