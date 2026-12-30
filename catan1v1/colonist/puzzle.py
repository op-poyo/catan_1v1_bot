""" "Find the win" puzzles: positions from self-play on fresh boards where the player to move can win this turn
without any luck, but only with two or more moves (a trade, a dev card, a road before the settlement...).
You play the moves one at a time; a move that throws the win away ends the puzzle and shows the winning line."""

from __future__ import annotations

import random
import time

import numpy as np

from ..bots import finish as F
from ..bots.finish import MAIN, win_line
from ..core import engine as E
from . import board as D
from .drill import _diff, deal
from .svg import render
from .vinco import RES, describe

MIN_STEPS, MAX_STEPS = 2, 6
DEVS = ("knight", "vp", "road building", "year of plenty", "monopoly")


def shortest(g: E.Game, depth: int = MAX_STEPS, max_nodes: int = 20000) -> list[int] | None:
    """The shortest line of moves that wins this turn without luck (breadth first, same pruning as
    ``win_line``), or None."""
    if win_line(g) is None:
        return None
    me, cur, goal = g.decision, F._OFF["cur"].start, g.config.vp_to_win
    level, seen, budget = [(g, [])], set(), max_nodes
    for _ in range(depth):
        nxt = []
        for h, line in level:
            m = h.legal().astype(bool) & ~F._SKIP
            for a in F._ORDER[m[F._ORDER]]:
                budget -= 1
                if budget <= 0:
                    return None
                c = h.clone()
                c.apply(int(a))
                if c.over:
                    if c.winner == me:
                        return line + [int(a)]
                    continue
                if E.A_ROBBER <= a < E.A_BUYDEV or c.decision != me:
                    continue
                f = F._flat(c)
                k = f[F._KEY[me]].tobytes()
                if f[cur] != me or k in seen or F._hopeless(f, me, goal - c.total_vp(me)):
                    continue
                seen.add(k)
                nxt.append((c, line + [int(a)]))
        level = nxt
    return None


def _json(st: dict) -> dict:
    return {
        k: (v.tolist() if isinstance(v, np.ndarray) else int(v) if isinstance(v, np.integer) else v)
        for k, v in st.items()
    }


def _state(st: dict) -> dict:
    return {k: (np.asarray(v, np.int32) if isinstance(v, list) else v) for k, v in st.items()}


def _engine(game, st: dict) -> E.Game:
    g = E.Game(seed=0, config=D.engine_config(game.rules()))
    g.set_state(_state(st))
    return g


def find(adv, seed: int, first: bool, budget: float = 8.0) -> dict | None:
    """Self-play on the board ``seed`` deals (net policy, sampled) until a player can win this turn only with a
    line of ``MIN_STEPS`` or more moves. None if no such position came up."""
    rng, t0 = random.Random(seed), time.time()
    game = deal(random.Random(seed), first)
    st, _ = game.build()
    g = E.Game(seed=seed, config=D.engine_config(game.rules()))
    g.set_state(st)
    target, seen = D.engine_config(game.rules()).vp_to_win, set()
    for _ in range(3000):
        if g.over or time.time() - t0 > budget:
            return None
        dec = int(g.decision)
        turn = int(g.state()["turn"])
        if g.phase == MAIN and (turn, dec) not in seen and g.total_vp(dec) >= target - 5:
            seen.add((turn, dec))
            wl = win_line(g) and shortest(g)
            if wl and len(wl) >= MIN_STEPS and g.total_vp(dec) < target:
                return {"seed": seed, "first": first, "me": dec, "state": _json(g.state()), "steps": len(wl)}
        p, _, jm = adv._scores(g, dec)
        q = np.where(jm, np.maximum(p, 1e-9), 0.0) ** 1.5
        g.apply(int(rng.choices(range(len(q)), weights=q)[0]))
    return None


class Puzzle:
    def __init__(self, data: dict):
        self.data, self.game = data, deal(random.Random(data["seed"]), data["first"])
        self.me = int(data["me"])
        self.reset()

    def reset(self) -> None:
        self.g = _engine(self.game, self.data["state"])
        self.line = shortest(self.g) or win_line(self.g) or []
        self.played: list[str] = []
        self.status, self.plan = "playing", []

    def _colonist(self, st: dict):
        """The dealt Colonist game with the engine state's pieces and robber drawn on it."""
        game = deal(random.Random(self.data["seed"]), self.data["first"])
        game.build()
        bm, col = game.bmap, game.order
        cs = {str(int(bm.node_inv[n])): {"owner": col[int(o)], "buildingType": int(st["node_level"][n])}
              for n, o in enumerate(st["node_owner"]) if int(o) >= 0}  # fmt: skip
        es = {
            str(int(bm.edge_inv[e])): {"owner": col[int(o)], "type": 1}
            for e, o in enumerate(st["edge_owner"])
            if int(o) >= 0
        }
        _diff(game, {"mapState": {"tileCornerStates": cs, "tileEdgeStates": es},
                     "mechanicRobberState": {"locationTileIndex": int(bm.tile_inv[int(st["robber"])])}})  # fmt: skip
        return game

    def options(self, st: dict) -> list[dict]:
        self.game.build()
        bm = self.game.bmap
        out = []
        for a in np.flatnonzero(self.g.legal()):
            a = int(a)
            d = describe(st, a)
            m = {"a": a, "text": d["text"], "kind": d["kind"]}
            if E.A_SETTLE <= a < E.A_ROAD:
                m["corner"] = int(bm.node_inv[(a - E.A_SETTLE) % 54])
                m["kind"] = "build_city" if a >= E.A_CITY else "build_settlement"
            elif E.A_ROAD <= a < E.A_ROBBER:
                m["edge"] = int(bm.edge_inv[a - E.A_ROAD])
            elif E.A_ROBBER <= a < E.A_BUYDEV:
                m["tile"] = int(bm.tile_inv[a - E.A_ROBBER])
            out.append(m)
        return sorted(out, key=lambda m: (m["kind"] == "end_turn", m["kind"] == "road" or "edge" in m))

    def view(self) -> dict:
        st = self.g.state()
        game = self._colonist(st)
        opts = self.options(st) if self.status == "playing" else []
        me, op = self.me, 1 - self.me
        target = D.engine_config(game.rules()).vp_to_win
        dev = [f"{DEVS[i]} {n}" for i, n in enumerate(st[f"p{me}_dev"]) if n]
        new = [f"{DEVS[i]} {n}" for i, n in enumerate(st[f"p{me}_dev_new"]) if n]
        out = {
            "status": self.status, "steps": self.data["steps"], "played": self.played, "target": target,
            "you": {"vp": int(self.g.total_vp(me)), "cards": {r: int(n) for r, n in zip(RES, st[f"p{me}_res"])},
                    "dev": dev, "dev_new": new, "ratio": {r: int(n) for r, n in zip(RES, st[f"p{me}_ratio"])},
                    "road": int(st[f"p{me}_road_len"]), "lr": int(st["lr_holder"]) == me,
                    "la": int(st["la_holder"]) == me},
            "them": {"vp": int(self.g.public_vp(op)), "cards": int(sum(st[f"p{op}_res"])),
                     "dev": int(sum(st[f"p{op}_dev"]) + sum(st[f"p{op}_dev_new"])),
                     "road": int(st[f"p{op}_road_len"]),
                     "lr": int(st["lr_holder"]) == op, "la": int(st["la_holder"]) == op},
            "options": [{k: m[k] for k in ("a", "text", "kind")} for m in opts],
            "svg": render(game, opts or self.plan[:1] or None, line=self.plan),
        }  # fmt: skip
        if self.status != "playing":
            out["line"] = self.solution
        return out

    def _plan(self, g: E.Game, line: list[int]) -> list[dict]:
        """The board pieces of a line of moves, for drawing it."""
        out, keep = [], self.g
        try:
            for a in line:
                self.g = g
                out += [m for m in self.options(g.state()) if m["a"] == a and ("corner" in m or "edge" in m)]
                g.apply(int(a))
        finally:
            self.g = keep
        return out

    def move(self, a: int) -> dict:
        if self.status != "playing" or not self.g.legal()[a]:
            raise ValueError("that move isn't available")
        st, g0 = self.g.state(), self.g.clone()
        before = shortest(self.g) or win_line(self.g) or []
        self.played.append(describe(st, a)["text"])
        self.g.apply(a)
        if self.g.over:
            self.status = "solved" if int(self.g.winner) == self.me else "failed"
        elif int(self.g.decision) != self.me or not win_line(self.g):
            self.status = "failed"
        if self.status != "playing":
            fix = [describe(st, int(x))["text"] for x in before]
            self.solution = self.played[:-1] + fix if self.status == "failed" else self.played
            self.plan = self._plan(g0, before) if self.status == "failed" else []
        return self.view()
