"""Opening drills on fresh boards: you place 1st and 4th, or 2nd and 3rd after the advisor's 1st. Each of your
settlements is rated against the advisor's choice from the same spot in the draft; the advisor places the roads
(its best road for each settlement) and the opponent's settlements."""

from __future__ import annotations

import json
import os
import random
import threading
import uuid

from ..core import engine as E
from . import board as D
from .state import DIFF, FULL, ColonistGame
from .svg import render

TEMPLATE = os.path.join(os.path.dirname(__file__), "setup_board.json")  # a Colonist 1v1 game state at the start
TILES = [0] + [1] * 4 + [2] * 3 + [3] * 4 + [4] * 4 + [5] * 3  # desert, wood, brick, wool, grain, ore
NUMBERS = [2, 3, 3, 4, 4, 5, 5, 6, 6, 8, 8, 9, 9, 10, 10, 11, 11, 12]


def _diff(game: ColonistGame, diff: dict) -> None:
    game.feed({"data": {"type": DIFF, "payload": {"diff": diff}}})


def deal(rng: random.Random, first: bool) -> ColonistGame:
    """A new random board (no 6 or 8 next to each other, ports shuffled), at the start of the setup draft."""
    t = json.load(open(TEMPLATE, encoding="utf-8"))
    gs, me = t["gameState"], t["playerColor"]
    order = [me] + [c for c in t["playOrder"] if c != me]
    order = order if first else order[::-1]
    hexes = gs["mapState"]["tileHexStates"]
    probe = ColonistGame()
    probe.feed({"data": {"type": FULL, "payload": {"gameState": gs, "playerColor": me, "playOrder": order}}})
    nodes = [set(h) for h in probe.board()["hex_nodes"]]
    near = [{j for j in range(19) if j != i and nodes[i] & nodes[j]} for i in range(19)]
    while True:
        tiles, nums = TILES[:], NUMBERS[:]
        rng.shuffle(tiles)
        rng.shuffle(nums)
        it = iter(nums)
        num = [0 if tiles[i] == 0 else next(it) for i in range(19)]
        red = [i for i in range(19) if num[i] in (6, 8)]
        if not any(j in near[i] for i in red for j in red):
            break
    for i in range(19):
        hexes[str(i)].update(type=tiles[i], diceNumber=num[i])
    ports = list(gs["mapState"]["portEdgeStates"].values())
    kinds = [p["type"] for p in ports]
    rng.shuffle(kinds)
    for p, k in zip(ports, kinds):
        p["type"] = k
    gs["mechanicRobberState"]["locationTileIndex"] = tiles.index(0)
    gs["currentState"].update(completedTurns=0, turnState=0, currentTurnPlayerColors=[order[0]])
    for c in order:
        gs["playerStates"][str(c)]["actionState"] = 1 if c == order[0] else 0
    game = ColonistGame()
    game.feed({"data": {"type": FULL, "payload": {
        "gameState": gs, "playerColor": me, "playOrder": order, "gameSettings": t["gameSettings"]}}})  # fmt: skip
    return game


class Drill:
    """One board's draft. ``seq`` is who places each of the four settlements (snake order)."""

    def __init__(self, adv, rng: random.Random, first: bool):
        self.adv, self.first = adv, first
        self.game = deal(rng, first)
        a, b = self.game.order
        self.seq, self.k, self.hand = [a, b, b, a], 0, {a: [], b: []}
        self.results: list[dict] = []
        self._auto()

    @property
    def done(self) -> bool:
        return self.k >= 4

    def _engine(self) -> E.Game:
        st, _ = self.game.build()
        g = E.Game(seed=0, config=D.engine_config(self.game.rules()))
        g.set_state(st)
        return g

    def _settle(self, c: int, corner: int) -> None:
        vp = {"0": 1 + (self.k >= 2)}
        diff = {
            "mapState": {"tileCornerStates": {str(corner): {"owner": c, "buildingType": 1}}},
            "playerStates": {str(c): {"actionState": 3, "victoryPointsState": vp}},
        }
        if self.k >= 2:  # the second settlement pays one card from each tile around it
            b = self.game.board()
            hexes = self.game.gs["mapState"]["tileHexStates"]
            self.hand[c] = [
                int(hexes[str(i)]["type"]) for i in range(19) if corner in b["hex_nodes"][i] and hexes[str(i)]["type"]
            ]
            me, opp = self.game.me, self.game.opp
            diff["playerStates"][str(c)]["resourceCards"] = {
                "cards": self.hand[c] if c == me else [0] * len(self.hand[c])
            }
            held = self.hand[me] + self.hand[opp]
            diff["bankState"] = {"resourceCards": {str(r): 19 - held.count(r) for r in range(1, 6)}}
        _diff(self.game, diff)

    def _road(self, c: int, edge: int) -> None:
        self.k += 1
        nxt = self.seq[self.k] if self.k < 4 else self.seq[0]
        ps = {str(c): {"actionState": 0}}
        ps[str(nxt)] = {"actionState": 1 if self.k < 4 else 0}
        cs = {"completedTurns": self.k, "currentTurnPlayerColors": [nxt]}
        if self.k == 4:
            cs["turnState"] = 1
        _diff(self.game, {"mapState": {"tileEdgeStates": {str(edge): {"owner": c, "type": 1}}},
                          "currentState": cs, "playerStates": ps})  # fmt: skip

    def _best(self) -> dict:
        return self.adv.advise(self.game)["moves"][0]

    def _place(self, c: int, corner: int) -> None:
        self._settle(c, corner)
        self._road(c, self._best()["edge"])

    def _auto(self) -> None:
        while not self.done and self.seq[self.k] != self.game.me:
            self._place(self.seq[self.k], self._best()["corner"])

    def view(self) -> dict:
        out = {
            "first": self.first,
            "k": self.k,
            "done": self.done,
            "mine": sum(c == self.game.me for c in self.seq[: self.k]),
        }
        if self.done:
            out["svg"] = render(self.game, None)
            return out
        g = self._engine()
        codec = D.ActionCodec(self.game.bmap)
        legal = g.legal()
        out["svg"] = render(
            self.game, None, spots=[codec.encode(a)["args"][0] for a in range(E.A_SETTLE, E.A_CITY) if legal[a]]
        )
        return out

    def pick(self, corner: int) -> dict:
        """Rate ``corner`` against the advisor's settlement here, then place it (with the advisor's road for it)
        and the opponent's settlements until it's your turn again."""
        if self.done or self.seq[self.k] != self.game.me:
            raise ValueError("not your placement")
        g, codec = self._engine(), D.ActionCodec(self.game.bmap)
        acts = {codec.encode(a)["args"][0]: a for a in range(E.A_SETTLE, E.A_CITY) if g.legal()[a]}
        if corner not in acts:
            raise ValueError("you can't settle there")
        out = self.adv.advise(self.game)
        best = out["moves"][0]
        a, b = acts[corner], int(best["action"])
        sims = self.adv.budget(1.0, key=True)
        vals = self.adv.after_values(g, [b, a] if a != b else [b], sims)
        vb, va = vals[0], vals[-1]
        mine = self.adv.describe(self.game, codec.encode(a), a)
        top = [{"text": m["text"], "win": m.get("win"), "p": m["p"]} for m in out["moves"][:5]]
        res = {
            "n": self.k, "you": {"text": mine["text"], "win": va}, "best": {"text": best["text"], "win": vb},
            "loss": max(0, vb - va), "top": top, "svg": render(self.game, [best], played=None if a == b else mine),
        }  # fmt: skip
        self.results.append(res)
        self._settle(self.game.me, corner)
        self._road(self.game.me, self._best()["edge"])
        self._auto()
        return res


class Drills:
    """The drills in progress (a few at most), each run with its own advisor."""

    def __init__(self, make_advisor):
        self.make, self.adv, self.lock = make_advisor, None, threading.Lock()
        self.live: dict[str, Drill] = {}
        self.rng = random.Random()

    def new(self, first: bool | None = None) -> dict:
        with self.lock:
            if self.adv is None:
                self.adv = self.make()
            first = self.rng.random() < 0.5 if first is None else first
            d = Drill(self.adv, random.Random(self.rng.random()), first)
            key = uuid.uuid4().hex[:10]
            self.live = dict(list(self.live.items())[-7:]) | {key: d}
            return {"id": key} | d.view()

    def pick(self, key: str, corner: int) -> dict:
        with self.lock:
            d = self.live[key]
            res = d.pick(corner)
            return {"id": key, "result": res, "results": d.results} | d.view()
