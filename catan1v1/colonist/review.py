"""Move review for the advisor: how much win chance each of your moves cost, over the whole game."""

from __future__ import annotations

import numpy as np

from ..core import engine as E
from .explain import REASONS_FROM, explain
from .state import ColonistGame, D

LOSS_SHOWN = 5  # points of win chance; smaller changes are mostly search noise


def _signature(gs: dict) -> tuple:
    """What changes when a move is made (not timers or chat)."""
    cs, ps, ms = gs.get("currentState", {}), gs.get("playerStates", {}), gs.get("mapState", {})
    pieces = tuple(
        (k, v.get("owner"), v.get("buildingType"))
        for part in ("tileCornerStates", "tileEdgeStates")
        for k, v in sorted((ms.get(part) or {}).items())
    )

    def n(p: dict, k: str) -> int:
        return len((p.get(k) or {}).get("cards") or [])

    hands = tuple(
        (c, n(p, "resourceCards"), n(p, "developmentCards"), p.get("actionState")) for c, p in sorted(ps.items())
    )
    return (cs.get("completedTurns"), cs.get("turnState"), hands, pieces,
            (gs.get("mechanicRobberState") or {}).get("locationTileIndex"))  # fmt: skip


def _dice(gs: dict) -> tuple:
    d = gs.get("diceState") or {}
    return bool(d.get("diceThrown")), d.get("dice1"), d.get("dice2")


MIN_VISITS = 8  # the search's value of a move it barely tried is too noisy to judge by


def played_action(g, nxt: dict) -> int | None:
    """The move from ``g`` (the engine game at your decision) that leads to the engine state ``nxt``, judged by the
    board, your hand and your played dev cards; None if no single move fits (a roll, or several steps at once)."""
    st = g.state()
    me = int(st["decision"])
    same = ("node_owner", "node_level", "edge_owner", "robber", f"p{me}_played")
    hits = []
    for a in np.flatnonzero(g.legal()):
        a = int(a)
        if a == E.A_ROLL:
            continue
        h = g.clone()
        h.apply(a)
        s = h.state()
        if not all(np.array_equal(s[k], nxt[k]) for k in same):
            continue
        if not E.A_ROBBER <= a < E.A_BUYDEV and not np.array_equal(s[f"p{me}_res"], nxt[f"p{me}_res"]):
            continue  # (a robber move's steal is random, so the hand can't tell those apart)
        hits.append(a)
    return hits[0] if len(hits) == 1 else None


class Review:
    """Each of your moves, against the advisor's best move from the same position. Both moves' values come from
    the one search when it tried both enough; otherwise from ``evaluate(g, [best, played])`` (win % each). Two
    separate estimates (before and after your move) would count search noise as a loss."""

    def __init__(self, name=None, evaluate=None):
        self.name = name or (lambda game, a: E.action_name(a))
        self.evaluate = evaluate
        self.game_id = None
        self.reset()

    def reset(self):
        self.points: list[int] = []  # your win chance at each of your decisions
        self.moves: list[dict] = []  # your judged moves: turn, what you played, the best move, loss
        self._sig = None
        self._pending: dict | None = None

    def update(self, game: ColonistGame, adv: dict, last: dict | None = None) -> dict:
        """Call after each searched piece of advice, with the advisor's ``_last`` for that position."""
        if game.game_id != self.game_id:
            self.game_id = game.game_id
            self.reset()
        gs = game.gs or {}
        sig = _signature(gs)
        win = adv.get("win") if adv.get("ok") else None
        if win is None or sig == self._sig:
            return self.summary()
        self._sig = sig
        p, self._pending = self._pending, None
        if p is not None and last is not None:
            rec = self._judge(game, p, last["g"].state())
            if rec is not None:
                self.moves.append(rec)
        if adv.get("my_turn"):
            self.points.append(int(win))
            if last is not None and last.get("me") == int(last["g"].decision) and last["phase"] != D.P_DISCARD:
                self._pending = {
                    **last,
                    "before": int(win),
                    "turn": int(gs.get("currentState", {}).get("completedTurns", 0)),
                }
        return self.summary()

    def _judge(self, game: ColonistGame, p: dict, nxt: dict) -> dict | None:
        g = p["g"]
        a = played_action(g, nxt)
        if a is None:
            return None
        best = int(np.argmax(p["p"]))
        q, n = p.get("q"), p.get("visits")
        if a == best:
            loss, how = 0, "same"
        elif q is not None and n[a] >= MIN_VISITS and n[best] >= MIN_VISITS:
            loss, how = round(50 * float(q[best] - q[a])), "search"
        elif self.evaluate is not None:
            vb, va = self.evaluate(g, [best, a])
            loss, how = round(vb - va), "checked"
        else:
            return None
        rec = {"turn": p["turn"], "before": p["before"], "after": p["before"] - loss, "loss": loss, "how": how,
                "played": self.name(game, a), "best": self.name(game, best),
                "action": int(a), "best_action": best, "phase": int(p["phase"])}  # fmt: skip
        if a != best and loss >= REASONS_FROM:
            try:
                rec["reasons"] = explain(g, best, a)
            except Exception:  # noqa: BLE001  (a move is still judged without its reasons)
                pass
        return rec

    def summary(self, worst: int = 5) -> dict:
        last = self.moves[-1] if self.moves else None
        bad = sorted((m for m in self.moves if (m["loss"] or 0) >= LOSS_SHOWN), key=lambda m: -m["loss"])[:worst]
        return {"points": self.points[-300:], "last": last, "worst": bad, "shown_from": LOSS_SHOWN}
