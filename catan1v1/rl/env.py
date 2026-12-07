"""Minimal Gymnasium-style environment (no gymnasium dependency).

The agent plays one seat; the opponent bot plays automatically. Rewards are
+1 for a win, -1 for a loss and 0 otherwise.
"""

from __future__ import annotations

import random

from ..bots.base import Bot
from ..bots.heuristic import HeuristicBot
from ..game import GameState
from ..rules import COLONIST_1V1, Rules
from .action_space import NUM_ACTIONS, index_to_action, legal_mask
from .encoding import OBS_SIZE, encode


class CatanEnv:
    observation_size = OBS_SIZE
    action_size = NUM_ACTIONS

    def __init__(self, opponent: Bot | None = None, rules: Rules = COLONIST_1V1, seed: int | None = None):
        self.opponent = opponent or HeuristicBot()
        self.rules = rules
        self.rng = random.Random(seed)
        self.state: GameState | None = None
        self.seat = 0

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng.seed(seed)
        self.seat = self.rng.randrange(2)
        self.state = GameState(self.rules, seed=self.rng.randrange(2**31))
        self._play_opponent()
        return self._obs(), self._info()

    def step(self, action_index: int):
        s = self.state
        s.apply(index_to_action(action_index))
        self._play_opponent()
        terminated = s.is_over and s.winner is not None
        truncated = s.is_over and s.winner is None
        reward = 0.0
        if terminated:
            reward = 1.0 if s.winner == self.seat else -1.0
        return self._obs(), reward, terminated, truncated, self._info()

    def _play_opponent(self) -> None:
        s = self.state
        while not s.is_over and s.decider() != self.seat:
            s.apply(self.opponent.decide(s))

    def _obs(self) -> list:
        return encode(self.state, self.seat)

    def _info(self) -> dict:
        return {"legal_mask": legal_mask(self.state), "seat": self.seat}
