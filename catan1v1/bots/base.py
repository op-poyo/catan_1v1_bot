from __future__ import annotations

import random

from ..game import Action, GameState


class Bot:
    """A bot picks an action for ``state.decider()``. It must not mutate ``state``."""

    name = "bot"

    #: Set to True to receive ``new_game``/``observe`` calls for every action.
    observes = False

    def decide(self, state: GameState) -> Action:  # pragma: no cover - interface
        raise NotImplementedError

    def new_game(self, state: GameState, seat: int) -> None:
        """Called once before the first action of a game."""

    def observe(self, before: GameState, action: Action, after: GameState) -> None:
        """Called after every action (either player's). Use only public information."""


class RandomBot(Bot):
    name = "random"

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)

    def decide(self, state: GameState) -> Action:
        return self.rng.choice(state.legal_actions())
