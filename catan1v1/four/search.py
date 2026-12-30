"""Max-n PUCT search for 2-4 players over sampled hidden information.

Every simulation deals a fresh guess of what the searching seat can't see (other hands' dev cards, and
resource hands from a tracker's belief when given), then walks one shared tree keyed by moves (open loop:
dice and steals are drawn as the walk goes). Each node keeps every seat's average share of the win, and
each player picks the move best for themselves.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from . import engine as E
from . import features as F

# evaluate(game, seat) -> (priors over actions, each seat's win chance in seat order)
Evaluator = Callable[[E.Game, int], tuple[np.ndarray, np.ndarray]]


def net_evaluator(net) -> Evaluator:
    def ev(g: E.Game, seat: int):
        p, v = net.evaluate(F.observe(g, seat)[None], F.mask(g)[None], g.n)
        return p[0], F.to_seats(v[0], g, seat)

    return ev


def uniform_evaluator(rollouts: int = 0, rng: random.Random | None = None) -> Evaluator:
    """No net: uniform priors and a VP-share value (for tests and a net-free baseline)."""

    def ev(g: E.Game, seat: int):
        m = F.mask(g).astype(np.float64)
        vp = np.array([g.total_vp(q) for q in range(g.n)], np.float64) + 1
        return m / m.sum(), vp**3 / (vp**3).sum()

    return ev


@dataclass
class Node:
    prior: np.ndarray | None = None
    n: np.ndarray = field(default_factory=lambda: np.zeros(E.NUM_ACTIONS, np.int32))
    w: np.ndarray | None = None  # [actions, seats] summed values
    kids: dict = field(default_factory=dict)


@dataclass
class Search:
    evaluate: Evaluator
    sims: int = 200
    c_puct: float = 1.5
    seed: int = 0
    sample_hands: Callable[[random.Random], list] | None = None  # belief sampler for other players' hands

    def run(self, g: E.Game, seat: int | None = None) -> dict:
        """Visit counts and each move's average win chance for the player to move."""
        me = g.decision if seat is None else seat
        rng = random.Random(self.seed)
        root = Node()
        legal = g.legal_actions()
        if len(legal) == 1:
            return {"visits": {legal[0]: 1}, "q": {legal[0]: float("nan")}, "value": None, "best": legal[0]}
        for _ in range(self.sims):
            hands = self.sample_hands(rng) if self.sample_hands else None
            h = g.determinize(me, rng, hands)
            self._simulate(h, root)
        dec = g.decision
        q = {a: float(root.w[a, dec] / root.n[a]) for a in legal if root.n[a]}
        visits = {a: int(root.n[a]) for a in legal if root.n[a]}
        best = max(visits, key=lambda a: (visits[a], q[a]))
        value = root.w.sum(0) / max(1, root.n.sum())
        return {"visits": visits, "q": q, "value": value.tolist(), "best": best}

    def _simulate(self, g: E.Game, node: Node) -> np.ndarray:
        if g.over:
            return np.array(g.result())
        if node.prior is None:
            pr, v = self.evaluate(g, g.decision)
            node.prior, node.w = pr, np.zeros((E.NUM_ACTIONS, g.n))
            return v
        legal = g.legal_actions()
        dec = g.decision
        tot = math.sqrt(1 + node.n[legal].sum())
        best, best_s = legal[0], -1e9
        for a in legal:
            na = node.n[a]
            qa = node.w[a, dec] / na if na else 1.0 / g.n
            s = qa + self.c_puct * node.prior[a] * tot / (1 + na)
            if s > best_s:
                best, best_s = a, s
        g.apply(best)
        kid = node.kids.get(best)
        if kid is None:
            kid = node.kids[best] = Node()
        v = self._simulate(g, kid)
        node.n[best] += 1
        node.w[best] += v
        return v


def policy_target(visits: dict, temp: float = 1.0) -> np.ndarray:
    pi = np.zeros(E.NUM_ACTIONS, np.float32)
    for a, n in visits.items():
        pi[a] = n ** (1 / temp)
    return pi / pi.sum()
