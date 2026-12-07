"""Open-loop information-set MCTS with heuristic rollouts and evaluation.

Each iteration samples the hidden information (opponent dev cards, deck orders)
via ``GameState.determinize``, walks the tree with UCB (using availability
counts, since legal moves differ between samples), plays a short heuristic
rollout and scores the result with ``analysis.win_probability``.
"""

from __future__ import annotations

import math
import random
import time

from ..game import Action, GameState, Phase
from ..game import ActionType as A
from .analysis import win_probability
from .base import Bot
from .heuristic import HeuristicBot

_HEURISTIC_PHASES = (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD, Phase.DISCARD, Phase.DECIDE_TRADE)


class _Node:
    __slots__ = ("children", "visits", "value", "avail", "player", "guess")

    def __init__(self, player: int) -> None:
        self.children: dict = {}
        self.visits = 0
        self.value = 0.0
        self.avail = 1
        self.player = player
        self.guess = None


class MCTSBot(Bot):
    name = "mcts"

    def __init__(
        self,
        time_limit: float | None = 1.0,
        iterations: int | None = None,
        rollout_turns: int = 2,
        max_tree_depth: int = 12,
        exploration: float = 1.0,
        prior_weight: float = 0.5,
        seed: int | None = None,
        search_setup: bool = False,
    ) -> None:
        self.time_limit = time_limit
        self.iterations = iterations
        self.rollout_turns = rollout_turns
        self.max_tree_depth = max_tree_depth
        self.c = exploration
        self.prior_weight = prior_weight
        self.rng = random.Random(seed)
        self.search_setup = search_setup
        self.heuristic = HeuristicBot()
        self.rollout_policy = HeuristicBot(allow_trades=False)
        self.last_stats: dict = {}

    @staticmethod
    def _actions(state: GameState) -> list:
        return [a for a in state.legal_actions() if a.kind != A.PROPOSE_TRADE]

    def decide(self, state: GameState) -> Action:
        if state.phase in _HEURISTIC_PHASES and not (
            self.search_setup and state.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD)
        ):
            return self.heuristic.decide(state)
        actions = self._actions(state)
        if len(actions) == 1:
            best = actions[0]
        else:
            best = self._search(state, actions)
        if best.kind == A.END_TURN:
            # Before ending the turn, try a 1v1 trade toward our build goal.
            prop = self.heuristic.suggest_trade(state, state.current)
            if prop is not None:
                return prop
        return best

    def _search(self, root_state: GameState, root_actions: list) -> Action:
        me = root_state.decider()
        root = _Node(me)
        deadline = time.perf_counter() + self.time_limit if self.time_limit else None
        n = 0
        while True:
            if self.iterations is not None and n >= self.iterations:
                break
            if deadline is not None and time.perf_counter() >= deadline:
                break
            if self.iterations is None and deadline is None:
                break
            self._iterate(root_state, root, me)
            n += 1
        kids = {a: c for (_, a), c in root.children.items()}
        legal = [a for a in root_actions if a in kids]
        if not legal:
            return self.heuristic.decide(root_state)
        best = max(legal, key=lambda a: (kids[a].visits, kids[a].value))
        self.last_stats = {
            "iterations": n,
            "best": best,
            "children": {a: (c.visits, c.value / max(1, c.visits)) for a, c in kids.items()},
        }
        return best

    def prior(self, state: GameState, actions: list, guess: Action | None = None) -> list:
        """Prior over ``actions``: mass ``prior_weight`` on the heuristic's move, rest uniform.

        Override (or pass a learned policy) to plug in an RL prior, AlphaZero-style.
        """
        n = len(actions)
        if n == 1:
            return [1.0]
        if guess is None:
            guess = self.rollout_policy.decide(state)
        if guess not in actions:
            return [1.0 / n] * n
        rest = (1.0 - self.prior_weight) / n
        return [rest + (self.prior_weight if a == guess else 0.0) for a in actions]

    def _iterate(self, root_state: GameState, root: _Node, me: int) -> None:
        s = root_state.determinize(me, self.rng)
        node = root
        path = []
        depth = 0
        while not s.is_over and depth < self.max_tree_depth:
            acts = self._actions(s)
            player = s.decider()
            # The heuristic's pick barely changes between samples, so cache it per node.
            if node.guess is None and len(acts) > 1:
                node.guess = self.rollout_policy.decide(s)
            priors = self.prior(s, acts, node.guess)
            total = 0
            for a in acts:
                child = node.children.get((player, a))
                if child is not None:
                    child.avail += 1
                    total += child.visits
            sqrt_total = math.sqrt(total + 1)
            best_a, best_u = None, -1.0
            for a, pr in zip(acts, priors):
                ch = node.children.get((player, a))
                if ch is None or ch.visits == 0:
                    q, n = 0.5, 0
                else:
                    q, n = ch.value / ch.visits, ch.visits
                u = q + self.c * pr * sqrt_total / (1 + n)
                if u > best_u:
                    best_a, best_u = a, u
            ch = node.children.get((player, best_a))
            s.apply(best_a, validate=False)
            depth += 1
            if ch is None:
                ch = _Node(player)
                node.children[(player, best_a)] = ch
                path.append(ch)
                break
            path.append(ch)
            node = ch
        value = self._rollout(s, me)
        for nd in path:
            nd.visits += 1
            nd.value += value if nd.player == me else 1.0 - value

    def _rollout(self, s: GameState, me: int) -> float:
        start = s.turn
        steps = 0
        while not s.is_over and s.turn - start < self.rollout_turns and steps < 300:
            s.apply(self.rollout_policy.decide(s), validate=False)
            steps += 1
        return win_probability(s, me)
