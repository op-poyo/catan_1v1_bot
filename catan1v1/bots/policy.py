"""Adapter that turns any learned policy into a bot (the RL hook)."""

from __future__ import annotations

from collections.abc import Callable

from ..game import Action, GameState
from .base import Bot
from .heuristic import HeuristicBot

PolicyFn = Callable[[list, list], int]


class PolicyBot(Bot):
    """Wraps ``policy(observation, legal_mask) -> action_index``.

    Falls back to ``fallback`` (heuristic by default) if the policy returns an
    illegal index.
    """

    name = "policy"

    def __init__(self, policy: PolicyFn, fallback: Bot | None = None) -> None:
        self.policy = policy
        self.fallback = fallback or HeuristicBot()

    def decide(self, state: GameState) -> Action:
        from ..rl import encode, index_to_action, legal_mask

        p = state.decider()
        mask = legal_mask(state)
        idx = self.policy(encode(state, p), mask)
        if 0 <= idx < len(mask) and mask[idx]:
            return index_to_action(idx)
        return self.fallback.decide(state)
