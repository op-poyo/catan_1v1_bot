"""Policy and value net for 4 players: a policy over all actions and each seat's chance of winning."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from . import engine as E
from . import features as F


class Net4(nn.Module):
    def __init__(self, width: int = 512, blocks: int = 4):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(F.OBS_DIM, width), nn.ReLU())
        self.body = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))
            for _ in range(blocks)
        )
        self.pi = nn.Linear(width, E.NUM_ACTIONS)
        self.v = nn.Linear(width, F.N)  # logits of who wins, me first
        self.cfg = {"width": width, "blocks": blocks}

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.inp(x)
        for b in self.body:
            h = h + b(h)
        return self.pi(h), self.v(h)

    @torch.no_grad()
    def evaluate(self, obs: np.ndarray, masks: np.ndarray, n: int = 4) -> tuple[np.ndarray, np.ndarray]:
        """Priors (masked softmax) and win chances, me first, for a batch."""
        logits, v = self(torch.as_tensor(obs, dtype=torch.float32))
        logits = logits.masked_fill(~torch.as_tensor(masks), -1e9)
        v = v[:, :n].softmax(-1)
        return logits.softmax(-1).numpy(), v.numpy()

    def save(self, path: str) -> None:
        torch.save({"cfg": self.cfg, "state": self.state_dict()}, path)

    @classmethod
    def load(cls, path: str) -> Net4:
        d = torch.load(path, map_location="cpu", weights_only=True)
        net = cls(**d["cfg"])
        net.load_state_dict(d["state"])
        return net.eval()
