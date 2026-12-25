"""Move review for the advisor: how much win chance each of your moves cost, over the whole game."""

from __future__ import annotations

from .state import TS_TURN, ColonistGame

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


def _followed(game: ColonistGame, m: dict) -> bool:
    """Whether the board now shows the suggested build or robber move (other kinds can't be told apart)."""
    ms = game.gs["mapState"]
    if "edge" in m:
        return ms["tileEdgeStates"][str(m["edge"])].get("owner") == game.me
    if "corner" in m:
        c = ms["tileCornerStates"][str(m["corner"])]
        return c.get("owner") == game.me and c.get("buildingType") == (2 if m.get("kind") == "build_city" else 1)
    if "tile" in m:
        return (game.gs.get("mechanicRobberState") or {}).get("locationTileIndex") == m["tile"]
    return False


class Review:
    def __init__(self):
        self.game_id = None
        self.reset()

    def reset(self):
        self.points: list[int] = []  # your win chance at each of your decisions
        self.moves: list[dict] = []  # your moves: turn, before, after, loss, what was suggested
        self._sig = None
        self._pending: dict | None = None

    def update(self, game: ColonistGame, adv: dict) -> dict:
        """Call after each piece of advice. A move is judged by your win chance just before and just after it,
        both from searches where you decide (the net's estimate shifts when the side to move changes), so
        the last move of a turn gets no number; a roll in between voids the comparison."""
        if game.game_id != self.game_id:
            self.game_id = game.game_id
            self.reset()
        gs = game.gs or {}
        sig = _signature(gs)
        win = adv.get("win") if adv.get("ok") else None
        if win is None or sig == self._sig:
            return self.summary()
        self._sig = sig
        mine = bool(adv.get("my_turn"))
        p, self._pending = self._pending, None
        if p is not None and not (_dice(gs) != p["dice"] and _dice(gs)[0]):
            best, main = p.pop("best_move"), p.pop("main")
            del p["dice"]
            if not mine:
                if main and best.get("kind") != "end_turn":
                    self.moves.append({**p, "after": None, "loss": None, "ended": True})
            elif not _followed(game, best):
                self.moves.append({**p, "after": win, "loss": p["before"] - win})
        moves = adv.get("moves") or []
        if mine:
            self.points.append(int(win))
            if moves and moves[0].get("kind") != "roll":
                self._pending = {"turn": int(gs.get("currentState", {}).get("completedTurns", 0)), "before": win,
                                 "best": moves[0]["text"], "best_move": moves[0], "dice": _dice(gs),
                                 "main": gs.get("currentState", {}).get("turnState") == TS_TURN}  # fmt: skip
        return self.summary()

    def summary(self, worst: int = 5) -> dict:
        last = self.moves[-1] if self.moves else None
        bad = sorted((m for m in self.moves if (m["loss"] or 0) >= LOSS_SHOWN), key=lambda m: -m["loss"])[:worst]
        return {"points": self.points[-300:], "last": last, "worst": bad, "shown_from": LOSS_SHOWN}
