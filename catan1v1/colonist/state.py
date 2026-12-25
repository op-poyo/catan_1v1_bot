"""Rebuild a jvstokes engine state from Colonist.io's game messages (1v1 base game only).

Colonist sends the whole game once (message type 4) and then merges diffs (type 91). Colonist ids are
used as the "dcog" ids of jvstokes's board mapper, which fits them to the engine board by geometry.
Resource enums: Colonist 1 lumber, 2 brick, 3 wool, 4 grain, 5 ore; jvstokes brick, wood, sheep, wheat, ore.
"""

from __future__ import annotations

import copy
import importlib
import math
from math import comb

import numpy as np

from ..external.jvstokes import E  # noqa: F401  (puts jvstokes-catan on sys.path)

dcog = importlib.import_module("catan.dcog")

D = dcog
FULL, DIFF, LEGAL_CORNERS, LEGAL_EDGES, LEGAL_TILES = 4, 91, 30, 31, 33
# Colonist actionState values
A_ROBBER = (24, 25)
A_STEAL, A_DISCARD = 27, 28
A_ROADB = {30: 2, 31: 1}
A_YOP, A_MONO = 32, 33
A_BUILDING = (0, 4, 6, 7)  # nothing chosen yet, or a build button pressed
TS_SETUP, TS_ROLL, TS_TURN, TS_OVER = 0, 1, 2, 3
C2J = {1: 1, 2: 0, 3: 2, 4: 3, 5: 4}
J2C = {v: k for k, v in C2J.items()}
RES_NAME = ("brick", "lumber", "wool", "grain", "ore")
TILE_NAME = {0: "desert", 1: "lumber", 2: "brick", 3: "wool", 4: "grain", 5: "ore"}
# Colonist development-card enums -> jvstokes order (knight, vp, road building, year of plenty, monopoly).
DEV = {11: D.KNIGHT, 12: D.VPCARD, 13: D.MONO, 14: D.ROADB, 15: D.YOP}
HIDDEN_DEV = 10
DEV_NAME = {D.KNIGHT: "knight", D.VPCARD: "VP", D.ROADB: "road building", D.YOP: "year of plenty", D.MONO: "monopoly"}
COSTS = {
    "road": (1, 1, 0, 0, 0), "settlement": (1, 1, 1, 1, 0), "city": (0, 0, 0, 2, 3), "dev card": (0, 0, 1, 1, 1),
}  # fmt: skip
LOG_ROLL = 10
# Game-log entry types that move resource cards (Colonist's log enum).
LOG_BUY_DEV, LOG_BUILT, LOG_STOLE_THIEF, LOG_STOLE_VICTIM, LOG_YOP = 1, 5, 14, 15, 21
LOG_GOT, LOG_DISCARD, LOG_MONO, LOG_TRADE, LOG_BANK_TRADE = 47, 55, 86, 115, 116
PIECE_COST = {0: COSTS["road"], 2: COSTS["settlement"], 3: COSTS["city"]}

_V = {
    "N": lambda q, r: (q, r, 0), "S": lambda q, r: (q, r, 1), "NE": lambda q, r: (q + 1, r - 1, 1),
    "NW": lambda q, r: (q, r - 1, 1), "SE": lambda q, r: (q, r + 1, 0), "SW": lambda q, r: (q - 1, r + 1, 0),
}  # fmt: skip
_SIDE = {0: ("NW", "N"), 1: ("SW", "NW"), 2: ("S", "SW")}  # edge z -> its two corners


class Unsupported(RuntimeError):
    """The position can't be given to the model (unknown phase, wrong game mode, missing data)."""


class Info(Exception):
    """Nothing for the model to decide; the message is shown instead."""


def dev_odds(pool, h: int, vp_belief=None) -> dict[int, tuple[float, float]]:
    """Expected count and chance of at least one of each dev card among ``h`` hidden cards drawn from
    ``pool`` (the cards we haven't seen). ``vp_belief[v]``: odds that ``v`` of them are VP cards, e.g. from
    card timing; by default the plain draw odds."""
    pool = [int(x) for x in pool]
    n, nv = sum(pool), pool[D.VPCARD]
    h = min(h, n)
    if h <= 0:
        return {}
    if vp_belief is None:
        vp_belief = [comb(nv, v) * comb(n - nv, h - v) / comb(n, h) for v in range(h + 1)]
    out = {}
    for k in range(5):
        if not pool[k]:
            continue
        mean = anyp = 0.0
        for v, b in enumerate(vp_belief):
            if b <= 0 or v > h:
                continue
            if k == D.VPCARD:
                mean, anyp = mean + b * v, anyp + b * (v > 0)
                continue
            rest, others = h - v, n - nv
            if rest <= 0 or others <= 0:
                continue
            mean += b * rest * pool[k] / others
            anyp += b * (1 - comb(others - pool[k], rest) / comb(others, rest))
        out[k] = (mean, anyp)
    return out


def merge(dst: dict, diff: dict) -> None:
    for k, v in diff.items():
        if v is None:
            dst.pop(k, None)
        elif isinstance(v, dict) and isinstance(dst.get(k), dict):
            merge(dst[k], v)
        else:
            dst[k] = copy.deepcopy(v)


def _hex_xy(q: int, r: int) -> tuple[float, float]:
    return math.sqrt(3) * (q + r / 2), 1.5 * r


def _seq(d: dict) -> list:
    return [d[k] for k in sorted(d, key=int)]


class ColonistGame:
    def __init__(self):
        self.gs: dict | None = None
        self.me = None
        self.order: list[int] = []
        self.settings: dict = {}
        self.legal_corners: list[int] = []
        self.legal_edges: list[int] = []
        self.legal_tiles: list[int] = []
        self.bmap = None
        self._turn_key = None
        self.special: str | None = None
        self.turn_col = None
        self.free_roads = 0
        self._turn_start: dict = {}
        self.opp_dev_events: list[tuple[str, int]] = []  # opponent's ("buy" | "play" | "end", turn), for card timing
        self._dev_seen: tuple[int, int] | None = None
        self.game_id = 0  # bumped for each full game message (a new game or a reload)
        self.opp_hist: list[dict] = []  # changes to the opponent's hand, newest last
        self._opp_prev: np.ndarray | None = None
        self.hand_source = "bank"  # where hands() got the opponent's cards: "bank" counts or the game "log"

    # ---- messages -------------------------------------------------------------------------------
    def feed(self, msg: dict) -> bool:
        """Apply one decoded Colonist message; returns True if the game state changed."""
        data = msg.get("data") if isinstance(msg, dict) else None
        if not isinstance(data, dict):
            return False
        t, p = data.get("type"), data.get("payload")
        if t == FULL and isinstance(p, dict) and "gameState" in p:
            self.gs = copy.deepcopy(p["gameState"])
            self.me = p["playerColor"]
            self.order = list(p["playOrder"])
            self.settings = dict(p.get("gameSettings") or {})
            self.bmap = None
            self._turn_key = None
            self.opp_dev_events, self._dev_seen = [], None
            self.opp_hist, self._opp_prev = [], None
            self.game_id += 1
        elif t == DIFF and isinstance(p, dict) and self.gs is not None:
            merge(self.gs, p.get("diff") or {})
        elif t == LEGAL_CORNERS:
            self.legal_corners = list(p or [])
            return False
        elif t == LEGAL_EDGES:
            self.legal_edges = list(p or [])
            return False
        elif t == LEGAL_TILES:
            self.legal_tiles = list(p or [])
            return False
        else:
            return False
        self._track_turn()
        return True

    @property
    def ready(self) -> bool:
        return self.gs is not None

    def seat(self, color) -> int:
        return self.order.index(int(color))

    @property
    def opp(self) -> int:
        return next(c for c in self.order if c != self.me)

    # ---- board ----------------------------------------------------------------------------------
    def board(self) -> dict:
        ms = self.gs["mapState"]
        corners = {int(k): (v["x"], v["y"], v["z"]) for k, v in ms["tileCornerStates"].items()}
        cid = {v: k for k, v in corners.items()}
        edges = {int(k): (v["x"], v["y"], v["z"]) for k, v in ms["tileEdgeStates"].items()}
        hexes = {int(k): v for k, v in ms["tileHexStates"].items()}
        if (len(hexes), len(corners), len(edges)) != (19, 54, 72):
            raise Unsupported(f"not the base map ({len(hexes)} tiles, {len(corners)} corners)")

        def edge_corners(x, y, z):
            return [cid[_V[a](x, y)] for a in _SIDE[z]]

        def corner_xy(c):
            x, y = _hex_xy(c[0], c[1])
            return x, y - 1 if c[2] == 0 else y + 1

        ports = []
        for p in _seq(ms.get("portEdgeStates") or {}):
            nodes = edge_corners(p["x"], p["y"], p["z"])
            kind = int(p["type"])
            ports.append(
                {"nodes": nodes, "resource": None if kind == 1 else C2J[kind - 1], "ratio": 3 if kind == 1 else 2}
            )
        b = {
            "hex_nodes": [
                [cid[_V[d](hexes[i]["x"], hexes[i]["y"])] for d in ("N", "NE", "SE", "S", "SW", "NW")]
                for i in range(19)
            ],
            "edge_nodes": [edge_corners(*edges[j]) for j in range(72)],
            "hex_positions": [_hex_xy(hexes[i]["x"], hexes[i]["y"]) for i in range(19)],
            "node_positions": [corner_xy(corners[k]) for k in range(54)],
            "resources": [None if hexes[i]["type"] == 0 else C2J[hexes[i]["type"]] for i in range(19)],
            "numbers": [None if hexes[i]["type"] == 0 else hexes[i]["diceNumber"] for i in range(19)],
            "ports": ports,
        }
        own, lev, road = [None] * 54, [0] * 54, [None] * 72
        for k, v in ms["tileCornerStates"].items():
            if v.get("owner") is not None and v.get("buildingType"):
                own[int(k)], lev[int(k)] = int(v["owner"]), int(v["buildingType"])
        for k, v in ms["tileEdgeStates"].items():
            if v.get("owner") is not None and v.get("type"):
                road[int(k)] = int(v["owner"])
        b.update(buildings=own, levels=lev, roads=road, robber=int(self.gs["mechanicRobberState"]["locationTileIndex"]))
        return b

    # ---- per-turn bookkeeping -------------------------------------------------------------------
    def _devs(self, color) -> tuple[list, list]:
        pl = self.gs["mechanicDevelopmentCardsState"]["players"][str(color)]
        return list((pl.get("developmentCards") or {}).get("cards") or []), list(pl.get("developmentCardsUsed") or [])

    def _track_turn(self) -> None:
        cs = self.gs["currentState"]
        key = (cs.get("completedTurns"), tuple(cs.get("currentTurnPlayerColors") or []))
        prev = self._turn_key
        h, u = map(len, self._devs(self.opp))
        if self._dev_seen is not None:
            t = int((prev or key)[0] or 0)
            self.opp_dev_events += [("play", t)] * max(0, u - self._dev_seen[1])
            self.opp_dev_events += [("buy", t)] * max(0, (h - self._dev_seen[0]) + (u - self._dev_seen[1]))
        self._dev_seen = (h, u)
        if prev is not None and prev[0] != key[0] and self.opp in prev[1]:
            self.opp_dev_events.append(("end", int(prev[0] or 0)))
        if key != self._turn_key:
            self._turn_key = key
            self._turn_start = {c: self._devs(c) for c in self.order}

    # ---- state ----------------------------------------------------------------------------------
    def rules(self) -> dict:
        s = self.settings
        return {
            "victory_points": int(s.get("victoryPointsToWin") or 15),
            "discard_limit": int(s.get("cardDiscardLimit") or 9),
            "friendly_robber": bool(s.get("friendlyRobber", True)),
            "friendly_robber_min_public_vp": 3,
        }

    def warnings(self) -> list[str]:
        w = []
        r = self.rules()
        if len(self.order) != 2:
            w.append(f"{len(self.order)} players: the model only plays 1v1")
        if r["victory_points"] != 15:
            w.append(f"{r['victory_points']} VP game: the model was trained for 15")
        if r["discard_limit"] != 9:
            w.append(f"discard limit {r['discard_limit']}: the model was trained for 9")
        if not r["friendly_robber"]:
            w.append("friendly robber is off: the model was trained with it on")
        if self.settings.get("diceSetting") not in (None, 1):
            w.append("random dice: the model was trained with balanced dice")
        return w

    def phase(self) -> tuple[int, int]:
        """(jvstokes phase, deciding colour)."""
        cs = self.gs["currentState"]
        cur = int((cs.get("currentTurnPlayerColors") or [self.order[0]])[0])
        ts = cs.get("turnState")
        acts = {int(c): self.gs["playerStates"][str(c)].get("actionState", 0) for c in self.order}
        a = acts[cur]
        self.turn_col, self.special, self.free_roads = cur, None, 0
        if ts == TS_OVER:
            raise Info("Game over")
        disc = [c for c in self.order if acts[c] == A_DISCARD]
        if disc:
            return D.P_DISCARD, (self.me if self.me in disc else disc[0])
        if ts == TS_SETUP:
            if a == 1:
                return D.P_SETUP_SETTLE, cur
            if a == 3:
                return D.P_SETUP_ROAD, cur
            raise Unsupported(f"setup action state {a}")
        if a in A_ROBBER:
            return D.P_ROBBER, cur
        if a == A_STEAL:
            raise Info("Steal from your opponent (the only choice)" if cur == self.me else "Opponent is stealing")
        if a in A_ROADB:
            self.free_roads = A_ROADB[a]
            return D.P_FREE_ROAD, cur
        if a in (A_YOP, A_MONO):
            self.special = "yop" if a == A_YOP else "mono"
        elif a not in A_BUILDING:
            raise Unsupported(f"turn state {ts}, action state {a}")
        return (D.P_PRE_ROLL if ts == TS_ROLL else D.P_MAIN), cur

    def ledger(self) -> dict[int, np.ndarray]:
        """Both hands replayed from the game log. In 1v1 every resource move is public to us, steals included."""
        h = {c: np.zeros(5, np.int64) for c in self.order}

        def cards(xs) -> np.ndarray:
            v = np.zeros(5, np.int64)
            for c in xs or ():
                if int(c) in C2J:
                    v[C2J[int(c)]] += 1
            return v

        for e in _seq(self.gs.get("gameLogState") or {}):
            t = e.get("text") or {}
            k, col = t.get("type"), t.get("playerColor")
            if k in (LOG_GOT, LOG_YOP):
                h[col] += cards(t.get("cardsToBroadcast") if k == LOG_GOT else t.get("cardEnums"))
            elif k == LOG_BUILT and t.get("pieceEnum") in PIECE_COST:
                h[col] -= np.array(PIECE_COST[t["pieceEnum"]])
            elif k == LOG_BUY_DEV:
                h[col] -= np.array(COSTS["dev card"])
            elif k in (LOG_STOLE_THIEF, LOG_STOLE_VICTIM):
                # each side is sent its own version of a steal, so we are the thief in one and the victim in the other
                thief, victim = (self.me, self.opp) if k == LOG_STOLE_THIEF else (self.opp, self.me)
                v = cards(t.get("cardEnums"))
                h[thief] += v
                h[victim] -= v
            elif k == LOG_DISCARD and t.get("areResourceCards", True):
                h[col] -= cards(t.get("cardEnums"))
            elif k == LOG_MONO and int(t.get("cardEnum", 0)) in C2J:
                r, n = C2J[int(t["cardEnum"])], int(t.get("amountStolen", 0))
                h[col][r] += n
                for c in self.order:
                    if c != col:
                        h[c][r] -= n
            elif k == LOG_TRADE:
                g, r, o = cards(t.get("givenCardEnums")), cards(t.get("receivedCardEnums")), t["acceptingPlayerColor"]
                h[col] += r - g
                h[o] += g - r
            elif k == LOG_BANK_TRADE:
                h[col] += cards(t.get("receivedCardEnums")) - cards(t.get("givenCardEnums"))
        return h

    def hands(self) -> dict[int, np.ndarray]:
        """Both resource hands, exactly: from the bank counts, or from the game log if the bank counts don't fit."""
        gs = self.gs
        mine = np.zeros(5, np.int64)
        for c in gs["playerStates"][str(self.me)]["resourceCards"]["cards"]:
            mine[C2J[int(c)]] += 1
        n_opp = len(gs["playerStates"][str(self.opp)]["resourceCards"]["cards"])

        def fits(opp) -> bool:
            return not (opp < 0).any() and int(opp.sum()) == n_opp

        bank = np.full(5, -1, np.int64)
        for k, v in (gs.get("bankState") or {}).get("resourceCards", {}).items():
            bank[C2J[int(k)]] = int(v)
        if (bank >= 0).all() and fits(19 - bank - mine):
            self.hand_source = "bank"
            return {self.me: mine, self.opp: 19 - bank - mine}
        led = self.ledger()
        if (led[self.me] == mine).all() and fits(led[self.opp]):
            self.hand_source = "log"
            return {self.me: mine, self.opp: led[self.opp]}
        raise Unsupported("opponent hand doesn't add up from the bank counts or the game log")

    def opp_info(self, vp_belief=None, keep: int = 6) -> dict:
        """The opponent's exact hand, its recent changes and the odds of each hidden dev card."""
        hand = self.hands()[self.opp]
        turn = int(self.gs["currentState"].get("completedTurns", 0))
        if self._opp_prev is not None and (hand != self._opp_prev).any():
            d = hand - self._opp_prev
            why = next((k for k, c in COSTS.items() if (d == -np.array(c)).all()), "")
            self.opp_hist.append({"turn": turn, "d": [[RES_NAME[r], int(d[r])] for r in range(5) if d[r]], "why": why})
            del self.opp_hist[:-keep]
        self._opp_prev = hand
        mine, _ = self._devs(self.me)
        played = np.zeros((2, 5), np.int64)
        for col in self.order:
            for c in self._devs(col)[1]:
                if c in DEV:
                    played[self.seat(col), DEV[c]] += 1
        pool = D.DEV_DECK - played.sum(0)
        for c in mine:
            if c in DEV:
                pool[DEV[c]] -= 1
        pool = np.maximum(pool, 0)
        h = len(self._devs(self.opp)[0])
        odds = dev_odds(pool, h, vp_belief)
        return {
            "res": {RES_NAME[r]: int(hand[r]) for r in range(5)},
            "cards": int(hand.sum()),
            "source": self.hand_source,
            "hist": list(self.opp_hist),
            "dev_hidden": h,
            "dev": [{"card": DEV_NAME[k], "mean": round(m, 2), "any": round(100 * a)} for k, (m, a) in odds.items()],
            "dev_played": {DEV_NAME[k]: int(n) for k, n in enumerate(played[self.seat(self.opp)]) if n},
            "deck_left": max(0, int(pool.sum()) - h),
        }

    def dice(self) -> dcog.BalancedDice:
        bd = dcog.BalancedDice()
        for e in _seq(self.gs.get("gameLogState") or {}):
            t = e.get("text") or {}
            if t.get("type") == LOG_ROLL:
                bd.update(self.seat(t["playerColor"]), int(t["firstDice"]) + int(t["secondDice"]))
        return bd

    def build(self) -> tuple[dict, list[str]]:
        """jvstokes state dict for the current position, plus notes on approximations."""
        if not self.ready:
            raise Unsupported("no game seen yet")
        if len(self.order) != 2:
            raise Unsupported("only 2-player games are supported")
        notes: list[str] = []
        gs = self.gs
        b = self.board()
        if self.bmap is None:
            self.bmap = D.map_board(b)
        bm = self.bmap
        st = D._template()
        st["tile_res"], st["tile_num"] = bm.tiles(b)
        st["node_port"] = bm.node_ports(b)
        owner, level, roads = bm.pieces(b, self.seat)
        st["node_owner"], st["node_level"], st["edge_owner"] = owner, level, roads
        st["robber"] = int(bm.tile[b["robber"]])
        phase, dcol = self.phase()
        cur = self.seat(dcol)
        hands = self.hands()

        mine_dev, _ = self._devs(self.me)
        start_dev = self._turn_start.get(self.me, ([], []))[0]
        dev = {q: np.zeros(5, np.int64) for q in (0, 1)}
        dev_new = {q: np.zeros(5, np.int64) for q in (0, 1)}
        played = np.zeros((2, 5), np.int64)
        old = list(start_dev) if self.turn_col == self.me else list(mine_dev)
        for c in mine_dev:
            if c not in DEV:
                raise Unsupported(f"unknown development card {c}")
            if c in old:
                old.remove(c)
                dev[self.seat(self.me)][DEV[c]] += 1
            else:
                dev_new[self.seat(self.me)][DEV[c]] += 1
        for col in self.order:
            for c in self._devs(col)[1]:
                if c in DEV:
                    played[self.seat(col), DEV[c]] += 1
        me, op = self.seat(self.me), self.seat(self.opp)
        resolving = None
        if self.special:  # the card being resolved: treat it as still in hand so the model picks its resources
            q, k = self.seat(self.turn_col), D.YOP if self.special == "yop" else D.MONO
            if played[q, k] > 0:
                played[q, k] -= 1
            dev[q][k] += 1
            resolving = (q, k)
        pool = D.DEV_DECK - dev[me] - dev_new[me] - played[0] - played[1]
        if resolving and resolving[0] == op:
            pool[resolving[1]] = max(0, pool[resolving[1]] - 1)
        hidden = len(self._devs(self.opp)[0])
        hidden_new = 0
        if self.turn_col == self.opp:
            hidden_new = max(0, min(hidden, hidden - len(self._turn_start.get(self.opp, ([], []))[0])))
        for i in range(hidden):  # the opponent's hidden cards: fill from what's left, most common first
            c = int(np.argmax(pool))
            if pool[c] <= 0:
                raise Unsupported("opponent holds more development cards than remain")
            pool[c] -= 1
            (dev_new if i < hidden_new else dev)[op][c] += 1
        if hidden:
            notes.append("opponent's dev cards are hidden; filled with the likeliest")
        deck = [c for c in range(5) for _ in range(int(pool[c]))]
        st["deck_n"] = len(deck)
        st["deck"] = np.array(deck + [0] * (25 - len(deck)), np.int32)

        for col in self.order:
            q = self.seat(col)
            own = owner == q
            ns, nc = int((own & (level == 1)).sum()), int((own & (level == 2)).sum())
            st[f"p{q}_res"] = hands[col].astype(np.int32)
            st[f"p{q}_dev"] = dev[q].astype(np.int32)
            st[f"p{q}_dev_new"] = dev_new[q].astype(np.int32)
            st[f"p{q}_played"] = played[q].astype(np.int32)
            st[f"p{q}_settlements_left"] = 5 - ns
            st[f"p{q}_cities_left"] = 4 - nc
            st[f"p{q}_roads_left"] = 15 - int((roads == q).sum())
            st[f"p{q}_ratio"] = D._ratios(st["node_port"], owner, q)
            st[f"p{q}_n_settle"] = ns
            st[f"p{q}_n_city"] = nc
        bank = 19 - hands[self.me] - hands[self.opp]
        st["bank"] = bank.astype(np.int32)
        st["phase"], st["cur"], st["decision"] = phase, self.seat(self.turn_col), cur
        nroads = int((roads >= 0).sum())
        st["setup_step"] = min(nroads, 4) if phase in (D.P_SETUP_SETTLE, D.P_SETUP_ROAD) else 4
        st["last_settle"] = -1
        if phase == D.P_SETUP_ROAD:
            T = D.engine_topology()
            lone = [
                int(n) for n in np.flatnonzero(owner == cur) if not any(roads[e] == cur for e in T.node_edges[int(n)])
            ]
            st["last_settle"] = lone[0] if len(lone) == 1 else -1
        start_used = len(self._turn_start.get(self.turn_col, ([], []))[1])
        st["dev_played"] = 0 if self.special else int(len(self._devs(self.turn_col)[1]) > start_used)
        st["free_roads"] = self.free_roads
        rolled = bool(gs.get("diceState", {}).get("diceThrown"))
        st["ret_phase"] = D.P_MAIN if rolled else D.P_PRE_ROLL
        st["discard_left"] = np.zeros(2, np.int32)
        for c in self.order:
            if gs["playerStates"][str(c)].get("actionState") == A_DISCARD:
                st["discard_left"][self.seat(c)] = len(gs["playerStates"][str(c)]["resourceCards"]["cards"]) // 2
        st["lr_holder"], st["la_holder"] = self._holders()
        st["winner"], st["truncated"] = -1, 0
        ds = gs.get("diceState") or {}
        st["last_roll"] = int(ds.get("dice1", 0)) + int(ds.get("dice2", 0)) if ds.get("diceThrown") else 0
        st["balanced"] = 1
        st["turn"] = max(0, int(gs["currentState"].get("completedTurns", 0)) - 4)
        st["nactions"] = 0
        st.update(self.dice().fields())
        notes.append("same-turn bank-trade limits aren't tracked yet")
        g = D._scratch_game()
        g.set_state(st)
        for q in (0, 1):
            st[f"p{q}_road_len"] = g.longest_road(q)
        return st, notes

    def _holders(self) -> tuple[int, int]:
        lr = la = -1
        for col in self.order:
            if (self.gs.get("mechanicLongestRoadState", {}).get(str(col)) or {}).get("hasLongestRoad"):
                lr = self.seat(col)
            if (self.gs.get("mechanicLargestArmyState", {}).get(str(col)) or {}).get("hasLargestArmy"):
                la = self.seat(col)
        return lr, la
