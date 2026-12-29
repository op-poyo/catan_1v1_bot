"""Luck report for the advisor: dice, robber, discards and steals over the game, for you and your opponent.

Dice luck is in win-chance points: before each roll the net rates every total, and a roll's luck is how much better
the total that came up was than the average over all totals (at Colonist's balanced-dice odds). Cards are counted
from the board at each roll: what each player's buildings produced, what the robber blocked, and what each player
would have produced on average.
"""

from __future__ import annotations

import numpy as np

from . import board as D
from .state import LOG_DISCARD, LOG_ROLL, LOG_STOLE_THIEF, LOG_STOLE_VICTIM, RES_NAME, ColonistGame, _seq

LOG_ROBBER = 11
FIELDS = ("rolls", "sevens", "win", "got", "expected", "blocked", "blocked_rolls", "discard_own7", "discard_their7",
          "stolen", "robbed", "blocks", "quick_replies")  # fmt: skip


def production(st: dict, seat: int) -> tuple[np.ndarray, np.ndarray]:
    """Cards ``seat`` gets on each total 2..12 from its buildings: (produced, blocked by the robber)."""
    rings = D.topology().tile_nodes
    got, blocked = np.zeros(11), np.zeros(11)
    for t, (res, num) in enumerate(zip(st["tile_res"], st["tile_num"])):
        if res == D.DESERT or not 2 <= num <= 12:
            continue
        mine = rings[t][np.asarray(st["node_owner"])[rings[t]] == seat]
        n = float(np.asarray(st["node_level"])[mine].sum())
        (blocked if t == int(st["robber"]) else got)[num - 2] += n
    return got, blocked


def tile_cards(st: dict, seat: int, fair: np.ndarray, total: int) -> dict[int, tuple[str, float, float, float]]:
    """Per tile ``seat`` builds on: (name, cards expected from this roll at the fair odds, got, blocked)."""
    rings = D.topology().tile_nodes
    out = {}
    for t, (res, num) in enumerate(zip(st["tile_res"], st["tile_num"])):
        if res == D.DESERT or not 2 <= num <= 12:
            continue
        mine = rings[t][np.asarray(st["node_owner"])[rings[t]] == seat]
        n = float(np.asarray(st["node_level"])[mine].sum())
        if n:
            hit = n if num == total else 0.0
            got, blocked = (0.0, hit) if t == int(st["robber"]) else (hit, 0.0)
            out[t] = (f"{RES_NAME[res]} {num}", float(fair[num - 2]) * n, got, blocked)
    return out


def touches(st: dict, tile: int, seat: int) -> bool:
    return bool((np.asarray(st["node_owner"])[D.topology().tile_nodes[tile]] == seat).any())


class Luck:
    def __init__(self):
        self.game_id = None
        self.reset()

    def reset(self):
        self.seen = 0
        self.stats = {s: dict.fromkeys(FIELDS, 0.0) for s in (0, 1)}
        self.tiles: dict[int, dict[int, list]] = {0: {}, 1: {}}  # tile: [name, expected, got, blocked]
        self.roll_odds: dict | None = None  # the advisor's values of each total before the coming roll
        self.last_seven: int | None = None
        self.last_robber: tuple[int, int] | None = None  # (mover, rolls so far)
        self.dice = D.BalancedDice()
        self.nrolls = 0
        self.partial = False  # a reload replayed old log entries, so their board-based counts were skipped

    def update(self, game: ColonistGame, adv: dict) -> dict:
        if game.game_id != self.game_id:
            self.game_id = game.game_id
            self.reset()
        log = _seq(game.gs.get("gameLogState") or {})
        if len(log) < self.seen:  # the log restarted
            self.reset()
        new, self.seen = log[self.seen :], len(log)
        if new:
            st = None
            if len(new) <= 8:  # live: the board is as it was at these entries (a reload replays the whole log)
                try:
                    st, _ = game.build()
                except Exception:  # noqa: BLE001  (setup and game-over positions: board-based counts are skipped)
                    pass
            else:
                self.partial = self.nrolls > 0 or any((e.get("text") or {}).get("type") == LOG_ROLL for e in new)
            for e in new:
                self._entry(game, e.get("text") or {}, st)
        if adv.get("roll"):
            self.roll_odds = adv["roll"]
        return self.summary(game)

    def _entry(self, game: ColonistGame, t: dict, st: dict | None) -> None:
        k, col = t.get("type"), t.get("playerColor")
        if col is None and k not in (LOG_STOLE_THIEF, LOG_STOLE_VICTIM):
            return
        if k == LOG_ROLL:
            roller, total = game.seat(col), int(t["firstDice"]) + int(t["secondDice"])
            s = self.stats[roller]
            s["rolls"] += 1
            self.nrolls += 1
            fair = self.dice.distribution(roller)
            self.dice.update(roller, total)
            if total == 7:
                s["sevens"] += 1
                self.last_seven = roller
            odds, self.roll_odds = self.roll_odds, None
            if odds and odds["roller"] == roller and str(total) in odds["v"]:
                v, p = odds["v"], odds["p"]
                s["win"] += 50 * (v[str(total)] - sum(p[c] * v[c] for c in p))
            if st is not None:
                for q in (0, 1):
                    got, blocked = production(st, q)
                    self.stats[q]["got"] += got[total - 2]
                    self.stats[q]["expected"] += float(fair @ got)
                    self.stats[q]["blocked"] += blocked[total - 2]
                    self.stats[q]["blocked_rolls"] += float(blocked.any())
                    for t, (name, e, g, b) in tile_cards(st, q, fair, total).items():
                        row = self.tiles[q].setdefault(t, [name, 0.0, 0.0, 0.0])
                        row[1] += e
                        row[2] += g
                        row[3] += b
        elif k == LOG_DISCARD and t.get("areResourceCards", True):
            who = game.seat(col)
            key = "discard_own7" if self.last_seven == who else "discard_their7"
            self.stats[who][key] += len(t.get("cardEnums") or [])
        elif k in (LOG_STOLE_THIEF, LOG_STOLE_VICTIM):
            me, opp = game.seat(game.me), game.seat(game.opp)
            thief, victim = (me, opp) if k == LOG_STOLE_THIEF else (opp, me)
            self.stats[victim]["stolen"] += len(t.get("cardEnums") or [])
            self.stats[thief]["robbed"] += len(t.get("cardEnums") or [])
        elif k == LOG_ROBBER:
            mover = game.seat(col)
            if st is not None and touches(st, int(st["robber"]), 1 - mover):
                self.stats[mover]["blocks"] += 1
            if self.last_robber and self.last_robber[0] != mover and self.nrolls - self.last_robber[1] <= 1:
                self.stats[mover]["quick_replies"] += 1
            self.last_robber = (mover, self.nrolls)

    def summary(self, game: ColonistGame) -> dict:
        def side(q: int) -> dict:
            s = self.stats[q]
            out = {k: round(v, 1) for k, v in s.items()}
            out["cards_luck"] = round(s["got"] - s["expected"], 1)
            # dice luck per tile: cards its number paid (robber or not) against the fair-odds average
            out["tiles"] = [{"tile": t, "name": n, "expected": round(e, 1), "got": round(g, 1), "blocked": round(b, 1),
                             "luck": round(g + b - e, 1)}
                            for t, (n, e, g, b) in sorted(self.tiles[q].items(), key=lambda x: -x[1][1])]  # fmt: skip
            out["tile_expected"] = round(sum(r[1] for r in self.tiles[q].values()), 1)
            out["card_luck"] = round(s["got"] + s["blocked"] - out["tile_expected"], 1)
            return out

        me = game.seat(game.me)
        you, them = side(me), side(1 - me)
        return {"you": you, "them": them, "dice_win": round(you["win"] - them["win"], 1), "partial": self.partial}
