"""Players for 4-player games: a common interface for our bots and outside opponents."""

from __future__ import annotations

import random
from typing import Protocol

import numpy as np

from ..board import TOPOLOGY as T
from ..constants import pips
from . import engine as E
from . import features as F
from .search import Search, net_evaluator


class Bot(Protocol):
    name: str

    def act(self, g: E.Game) -> int: ...


class RandomBot:
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def act(self, g: E.Game) -> int:
        return self.rng.choice(g.legal_actions())


def _spot(g: E.Game, v: int) -> float:
    b = g.board
    return sum(pips(b.hex_number[h]) for h in T.vertex_hexes[v] if b.hex_resource[h] >= 0)


class HeuristicBot:
    """Greedy rules: build the biggest thing it can, rob the leader, trade when it completes a build.
    A sanity-check opponent, not a strong one."""

    name = "heuristic"
    ORDER = ("city", "settle", "buy_dev", "road")

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def act(self, g: E.Game) -> int:
        la = g.legal_actions()
        if len(la) == 1:
            return la[0]
        by: dict[str, list[int]] = {}
        for a in la:
            by.setdefault(E.kind(a)[0], []).append(a)
        me = g.decision
        if g.phase in (E.SETUP_SETTLE,):
            return max(la, key=lambda a: _spot(g, E.kind(a)[1]) + self.rng.random())
        if g.phase == E.ROBBER:
            lead = max((q for q in range(g.n) if q != me), key=g.public_vp)

            def hurt(a):
                h = E.kind(a)[1]
                owners = [g.node_owner[v] for v in T.hex_vertices[h]]
                return (lead in owners) * 2 + sum(o not in (-1, me) for o in owners) - 3 * (me in owners)

            return max(la, key=lambda a: hurt(a) + self.rng.random())
        if g.phase == E.STEAL:
            return max(la, key=lambda a: sum(g.hand[E.kind(a)[1]]))
        if g.phase == E.DISCARD:
            return max(la, key=lambda a: g.hand[me][E.kind(a)[1]])
        if g.phase == E.RESPOND:
            n, give, get = g.offer
            lead = g.public_vp(g.cur) >= g.rules.vp_to_win - 2
            useful = g.hand[me][give] == 0 and g.hand[me][get] >= 2
            return by["accept"][0] if "accept" in by and useful and not lead else by["decline"][0]
        if g.phase == E.CONFIRM:
            return (by.get("confirm") or by["cancel"])[0]
        for k in self.ORDER:
            if k in by:
                if k == "settle" or k == "city":
                    return max(by[k], key=lambda a: _spot(g, E.kind(a)[1]))
                if k == "road" and g.phase == E.MAIN and g.settle_spots(me):
                    continue  # a spot is open: save for the settlement
                return self.rng.choice(by[k])
        for k in ("roll", "knight"):
            if k in by:
                return by[k][0]
        return (by.get("end") or la)[0]


class NetBot:
    def __init__(self, net, name: str = "net"):
        self.net, self.name = net, name

    def act(self, g: E.Game) -> int:
        p, _ = self.net.evaluate(F.observe(g, g.decision)[None], F.mask(g)[None], g.n)
        return int(np.argmax(p[0]))


class SearchBot:
    def __init__(self, net, sims: int = 200, name: str = "search", seed: int = 0):
        self.search = Search(net_evaluator(net), sims=sims, seed=seed)
        self.name = name

    def act(self, g: E.Game) -> int:
        self.search.seed += 1
        return self.search.run(g)["best"]


def play(bots: list, seed: int, rules: E.Rules = E.COLONIST_4P, max_actions: int = 20000) -> E.Game:
    """One game; ``bots[q]`` plays seat q."""
    g = E.Game(rules, seed=seed)
    for _ in range(max_actions):
        if g.over:
            break
        g.apply(bots[g.decision].act(g))
    return g
