from __future__ import annotations

import random

from ..game import Action, GameState


class Bot:
    """A bot picks an action for ``state.decider()``. It must not mutate ``state``."""

    name = "bot"

    def decide(self, state: GameState) -> Action:  # pragma: no cover - interface
        raise NotImplementedError


class RandomBot(Bot):
    name = "random"

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)

    def decide(self, state: GameState) -> Action:
        return self.rng.choice(state.legal_actions())
