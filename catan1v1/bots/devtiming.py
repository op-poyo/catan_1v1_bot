"""Opponent VP-card belief from development-card timing, kept outside the network.

Everything about the opponent's development cards is public except their types: when each was bought and
when one was played. A card held for many turns without being played is more likely a VP card. This follows
jvstokes's model (``catan/vp_belief.py``: each turn a card is held unplayed scales its odds of being a
non-VP card by 0.6), conditioned on the cards still unseen and on the opponent not having already won.
The result feeds the search's hand sampling (``SearchPlayer.use_belief`` / ``game.vp_belief``).
"""

from __future__ import annotations

import numpy as np

from ..external.jvstokes import E

# isort: split
from catan import vp_belief as B

PLAYS = {E.A_KNIGHT, E.A_ROADB, *range(E.A_YOP, E.A_ROLL)}


class DevTimer:
    """Watches every action applied to a jvstokes ``Game`` and tracks the opponent's buy/play/end-turn timing."""

    def __init__(self, observer: int):
        self.observer, self.opp = int(observer), 1 - int(observer)
        self.events: list[tuple[str, int]] = []
        self.turn = 0

    def observe(self, game: E.Game, a: int) -> None:
        """Call before ``game.apply(a)``."""
        seat, a = int(game.decision), int(a)
        if a == E.A_END:
            if seat == self.opp:
                self.events.append(("end", self.turn))
            self.turn += 1
        elif seat == self.opp and a == E.A_BUYDEV:
            self.events.append(("buy", self.turn))
        elif seat == self.opp and a in PLAYS:
            self.events.append(("play", self.turn))

    def belief(self, game: E.Game) -> np.ndarray | None:
        """P(opponent holds k VP cards), k = 0..hidden; None when they hold no hidden cards."""
        return B.game_belief(game, self.observer, B.card_ages(self.events))

    def hand_belief(self, game: E.Game):
        """Whole-hand belief (``devbelief.hand_posterior``): (hands, probs), or None with no hidden cards."""
        from .devbelief import hand_posterior

        st = game.state()
        h = B.hidden_count(st, self.observer)
        if h == 0:
            return None
        ages = sorted(B.card_ages(self.events), reverse=True)[:h]
        ages += [0] * (h - len(ages))
        target = int(getattr(game.config, "vp_to_win", 15))
        return hand_posterior(ages, B.unseen_pool(st, self.observer), int(game.public_vp(self.opp)), target)
