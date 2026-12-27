"""Read a TwoSheep (twosheep.io) 1v1 game for the advisor.

The extension copies the page's own game object (``game.toProto()``, already decoded by TwoSheep's client) plus the
viewer's colour to the local helper; nothing is ever sent to TwoSheep. TwoSheep's 1v1 rules match Colonist's (15 VP,
discard above 9, friendly robber, balanced dice), so the position maps straight onto the engine.

Coordinates: tiles are cube coordinates (x + y + z = 0); corners are lattice points with x + y + z = 1 or 2; an edge
is a corner of total 1 plus one of its three directions.
"""

from __future__ import annotations

import math

import numpy as np

from . import board as D

RES = {1: 1, 2: 0, 3: 2, 4: 3, 5: 4}  # TwoSheep resource -> engine (brick, wood, sheep, wheat, ore)
TERRAIN = {1: 1, 2: 0, 3: 2, 4: 3, 5: 4}  # forest, hills, pasture, fields, mountains; desert is 6
DESERT = 6
DIRS = {2: (1, 0, 0), 3: (0, 0, 1), 4: (0, 1, 0)}  # vertex directions NE, NW, S (the ones an edge is stored with)
B_SETTLE, B_CITY, B_ROAD = 3, 4, 2
CORNERS = ((0, 1, 0), (1, 0, 0), (0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 1, 0))


class Unsupported(RuntimeError):
    pass


def _c(p: dict) -> tuple[int, int, int]:
    return int(p.get("x", 0)), int(p.get("y", 0)), int(p.get("z", 0))


def _add(a, b):
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


def _xy(c, turn: float = 0.0) -> tuple[float, float]:
    axes = [(math.cos(turn + a), math.sin(turn + a)) for a in (0.0, 2 * math.pi / 3, 4 * math.pi / 3)]
    return sum(k * ax[0] for k, ax in zip(c, axes)), sum(k * ax[1] for k, ax in zip(c, axes))


def _hexes_of(v) -> list:
    if sum(v) == 1:
        return [_add(v, d) for d in ((0, -1, 0), (-1, 0, 0), (0, 0, -1))]
    return [_add(v, d) for d in ((0, -1, -1), (-1, 0, -1), (-1, -1, 0))]


def _edge(e: dict) -> tuple:
    v = _c(e.get("vertex") or {})
    d = DIRS.get(int(e.get("direction", 0)))
    if d is None or sum(v) != 1:
        raise Unsupported(f"unexpected edge {e}")
    return v, _add(v, d)


def _counts(items, key: str, size: int = 6) -> np.ndarray:
    """``[{key: k, count: n}]`` or ``[k, k, ...]`` -> counts indexed by k."""
    out = np.zeros(size, np.int64)
    for it in items or []:
        if isinstance(it, dict):
            out[int(it.get(key, 0))] += int(it.get("count", 1))
        else:
            out[int(it)] += 1
    return out


def _res(items) -> np.ndarray:
    c = _counts(items, "resource")
    out = np.zeros(5, np.int64)
    for k, j in RES.items():
        out[j] = c[k]
    return out


def _devs(items) -> np.ndarray:
    return _counts(items, "card")[1:6]


class Layout:
    """TwoSheep's land tiles, corners and edges, and their fit onto the engine board."""

    def __init__(self, tiles: list):
        land = [t for t in tiles if int(t.get("terrain", 0)) in (*TERRAIN, DESERT)]
        if len(land) != 19:
            raise Unsupported(f"not the 19-tile base board ({len(land)} land tiles)")
        self.tiles = [_c(t["location"]) for t in land]
        self.tile_ix = {c: i for i, c in enumerate(self.tiles)}
        corners = sorted({_add(h, d) for h in self.tiles for d in CORNERS})
        self.node_ix = {v: i for i, v in enumerate(corners)}
        edges = []
        for v in corners:
            if sum(v) == 1:
                for d in DIRS.values():
                    w = _add(v, d)
                    if w in self.node_ix:
                        edges.append((v, w))
        self.edge_ix = {frozenset(e): i for i, e in enumerate(edges)}
        err = None
        for turn in (0.0, math.pi / 6):  # the engine's hexes may sit at either of the two hex orientations
            try:
                self.map = D.map_board({
                    "hex_positions": [_xy(h, turn) for h in self.tiles],
                    "node_positions": [np.mean([_xy(h, turn) for h in _hexes_of(v)], axis=0) for v in corners],
                    "edge_nodes": [[self.node_ix[a], self.node_ix[b]] for a, b in edges],
                })  # fmt: skip
                return
            except D.BoardError as e:
                err = e
        raise err

    def tile(self, c) -> int:
        return int(self.map.tile[self.tile_ix[c]])

    def node(self, v) -> int:
        return int(self.map.node[self.node_ix[v]])

    def edge(self, e: dict) -> int:
        return int(self.map.edge[self.edge_ix[frozenset(_edge(e))]])


def _dice(p: dict, seat) -> dict:
    """The engine's balanced-dice fields from TwoSheep's (same rule as Colonist's: a 36-card deck refilled below 13)."""
    drawn = set(int(x) for x in p.get("balancedDiceDrawn") or [])
    left = [int(10 * a + b) for a in range(1, 7) for b in range(1, 7) if 10 * a + b not in drawn]
    pairs = [0] * 11
    for c in left:
        pairs[c // 10 + c % 10 - 2] += 1
    recent = [int(x) - 2 for x in (p.get("balancedDiceRecent") or [])][-5:]
    rc = [0] * 11
    for i in recent:
        rc[i] += 1
    sevens = [0, 0]
    for it in p.get("sevensPerPlayer") or []:
        if seat(it.get("player")) is not None:
            sevens[seat(it["player"])] = int(it.get("count", 0))
    rolled = [0, 0]
    for k, n in (p.get("turnsRolled") or {}).items():
        if seat(k) is not None and n:
            rolled[seat(k)] = 1
    sp = seat(p.get("sevenStreakPlayer"))
    a = lambda x: np.array(x, np.int32)  # noqa: E731
    pad = recent + [0] * (6 - len(recent))
    return {"dice_pairs_left": a(pairs), "dice_cards_left": len(left), "dice_recent": a(pad),
            "dice_nrecent": len(recent), "dice_recent_count": a(rc), "dice_streak_player": -1 if sp is None else sp,
            "dice_streak_count": int(p.get("sevenStreakCount") or 0) if sp is not None else 0,
            "dice_sevens": a(sevens), "dice_rolled": a(rolled)}  # fmt: skip


class TwoSheepGame:
    def __init__(self):
        self.proto: dict | None = None
        self.me = None
        self.layout: Layout | None = None
        self.key = None
        self.notes: list[str] = []

    def feed(self, msg: dict) -> bool:
        """Take one snapshot ``{"game": toProto() JSON, "viewer": colour}``; returns whether the position changed."""
        p = msg.get("game") if isinstance(msg, dict) else None
        if not isinstance(p, dict) or "board" not in p:
            return False
        opts = p.get("options") or {}
        seed = opts.get("seed")
        if self.proto is None or seed != (self.proto.get("options") or {}).get("seed"):
            self.layout = None
        if msg.get("viewer"):
            self.me = int(msg["viewer"])
        key = (seed, p.get("stateVersion"), p.get("turnNumber"), len(str(p)))
        changed = key != self.key
        self.proto, self.key = p, key
        return changed

    @property
    def ready(self) -> bool:
        return self.proto is not None

    @property
    def order(self) -> list[int]:
        return [int(c) for c in self.proto.get("turnOrder") or []]

    def seat(self, color):
        try:
            return self.order.index(int(color))
        except (TypeError, ValueError):
            return None

    @property
    def human(self) -> int:
        s = self.seat(self.me)
        return 0 if s is None else s

    @property
    def winner(self):
        return self.seat(self.proto.get("winner"))

    def rules(self) -> dict:
        o = self.proto.get("options") or {}
        return {"victory_points": int(o.get("victoryPoints") or 15), "discard_limit": int(o.get("discardLimit") or 9),
                "friendly_robber": int(o.get("robberMode", 2)) == 2}  # fmt: skip

    @property
    def balanced(self) -> bool:
        return int((self.proto.get("options") or {}).get("diceMode", 8)) in (8, 9)

    def check(self) -> None:
        o, p = self.proto.get("options") or {}, self.proto
        if len(self.order) != 2:
            raise Unsupported("only 1v1 games are supported")
        for k in ("seafarers", "citiesAndKnights", "fisherman", "eventCards", "turboMode", "harbormaster"):
            if o.get(k):
                raise Unsupported(f"the {k} variant isn't supported")
        if len((p.get("board") or {}).get("robbers") or []) != 1:
            raise Unsupported("expected one robber")

    def state(self) -> dict:
        """Engine state dict for the current position (``self.notes`` lists the approximations)."""
        self.check()
        p, b = self.proto, self.proto["board"]
        if self.layout is None:
            self.layout = Layout(b.get("tiles") or [])
        L, notes, seat = self.layout, [], self.seat
        st = D.template()
        res, num = np.full(19, D.DESERT, np.int32), np.zeros(19, np.int32)
        for t in b["tiles"]:
            c = _c(t["location"])
            if c in L.tile_ix and int(t["terrain"]) in TERRAIN:
                res[L.tile(c)], num[L.tile(c)] = TERRAIN[int(t["terrain"])], int((t.get("numbers") or [0])[0])
        st["tile_res"], st["tile_num"] = res, num
        port = np.full(54, -1, np.int32)
        for pt in b.get("ports") or []:
            kind = D.ANY_PORT if int(pt.get("resource", 0)) == 0 else RES[int(pt["resource"])]
            for v in _edge(pt["edge"]):
                port[L.node(v)] = kind
        st["node_port"] = port
        owner, level, roads = np.full(54, -1, np.int32), np.zeros(54, np.int32), np.full(72, -1, np.int32)
        for vb in b.get("vertexBuildings") or []:
            n, kind = L.node(_c(vb["vertex"])), int(vb.get("building", 0))
            if kind not in (B_SETTLE, B_CITY):
                raise Unsupported(f"unknown corner building {kind}")
            owner[n], level[n] = seat(vb["owner"]), 1 if kind == B_SETTLE else 2
        for eb in b.get("edgeBuildings") or []:
            if int(eb.get("building", 0)) != B_ROAD:
                raise Unsupported(f"unknown edge building {eb.get('building')}")
            roads[L.edge(eb["edge"])] = seat(eb["owner"])
        st["node_owner"], st["node_level"], st["edge_owner"] = owner, level, roads
        st["robber"] = L.tile(_c(b["robbers"][0]))

        me, op = self.human, 1 - self.human
        priv = {seat(s["player"]): s for s in p.get("playerStates") or [] if seat(s.get("player")) is not None}
        pub = {seat(s["player"]): s for s in p.get("playerPublicStates") or [] if seat(s.get("player")) is not None}
        bank = _res(p.get("resourceDeck"))
        hands = {q: _res((priv.get(q) or {}).get("hand")) for q in (0, 1)}
        for q in (0, 1):
            count = int((pub.get(q) or {}).get("cardCount", hands[q].sum()))
            if hands[q].sum() != count:
                if q == me:
                    raise Unsupported("your hand doesn't match its card count")
                hands[q] = np.maximum(0, 19 - bank - hands[me])  # 1v1: every card outside the bank is in a hand
                if hands[q].sum() != count:
                    raise Unsupported("can't place the opponent's cards")
                notes.append("opponent's hand worked out from the bank")
        if not (bank + hands[0] + hands[1] == 19).all():
            notes.append("bank and hands don't add up to 19 of each resource")
            bank = np.maximum(0, 19 - hands[0] - hands[1])

        played = np.zeros((2, 5), np.int64)
        dev, dev_new = np.zeros((2, 5), np.int64), np.zeros((2, 5), np.int64)
        for q in (0, 1):
            played[q] = _devs((pub.get(q) or {}).get("playedDevCards"))
            have, new = (
                _devs((priv.get(q) or {}).get("unplayedDevCards")),
                _devs((priv.get(q) or {}).get("devCardsPurchasedThisTurn")),
            )  # noqa: E501
            total = int((pub.get(q) or {}).get("unplayedDevCardCount", have.sum() + new.sum()))
            if have.sum() == total:
                have = np.maximum(0, have - new)
            dev[q], dev_new[q] = have, new
        deck_known = p.get("devCardDeck") is not None
        pool = _devs(p.get("devCardDeck")) if deck_known else D.DEV_DECK - played.sum(0) - dev[me] - dev_new[me]
        tot_op = int((pub.get(op) or {}).get("unplayedDevCardCount", dev[op].sum() + dev_new[op].sum()))
        if dev[op].sum() + dev_new[op].sum() != tot_op:  # hidden: what isn't played, mine or in the deck is theirs
            left = D.DEV_DECK - played.sum(0) - dev[me] - dev_new[me] - (pool if deck_known else 0)
            dev[op], dev_new[op] = 0, 0
            if deck_known and left.sum() == tot_op and (left >= 0).all():
                dev[op] = left
            else:
                src = pool.copy()
                for _ in range(tot_op):
                    c = int(np.argmax(src))
                    src[c] -= 1
                    dev[op][c] += 1
                notes.append("opponent's dev cards are hidden; filled with the likeliest")
        cur = seat(p.get("currentPlayer"))
        if cur is None:
            raise Unsupported("no current player")
        phase, dec = self._phase(st, cur, owner, roads, played, dev, notes)
        pfr = [x for x in p.get("pendingFreeResources") or [] if int(x.get("count", 0)) > 0]
        if pfr:  # Year of Plenty being resolved: treat the card as still in hand so the model picks the resources
            if played[cur, D.YOP] > 0:
                played[cur, D.YOP] -= 1
            dev[cur, D.YOP] += 1
        deck = [c for c in range(5) for _ in range(int(pool[c]))]
        st["deck_n"], st["deck"] = len(deck), np.array(deck + [0] * (25 - len(deck)), np.int32)
        for q in (0, 1):
            own = owner == q
            ns, nc = int((own & (level == 1)).sum()), int((own & (level == 2)).sum())
            st[f"p{q}_res"] = hands[q].astype(np.int32)
            st[f"p{q}_dev"], st[f"p{q}_dev_new"] = dev[q].astype(np.int32), dev_new[q].astype(np.int32)
            st[f"p{q}_played"] = played[q].astype(np.int32)
            st[f"p{q}_settlements_left"], st[f"p{q}_cities_left"] = 5 - ns, 4 - nc
            st[f"p{q}_roads_left"] = 15 - int((roads == q).sum())
            st[f"p{q}_ratio"] = D.ratios(port, owner, q)
            st[f"p{q}_n_settle"], st[f"p{q}_n_city"] = ns, nc
        st["bank"] = bank.astype(np.int32)
        st["phase"], st["cur"], st["decision"] = phase, cur, dec
        st["dev_played"] = 0 if pfr else int(bool(p.get("playedDevCardThisTurn")))
        st["ret_phase"] = D.P_MAIN if p.get("rolledThisTurn") else D.P_PRE_ROLL
        lr, la = seat(p.get("longestRoadPlayer")), seat(p.get("largestArmyPlayer"))
        st["lr_holder"], st["la_holder"] = (-1 if lr is None else lr), (-1 if la is None else la)
        st["winner"], st["truncated"] = -1, 0
        dice = p.get("dice") or {}
        st["last_roll"] = int(dice.get("die1", 0)) + int(dice.get("die2", 0)) if p.get("rolledThisTurn") else 0
        st["balanced"] = int(self.balanced)
        st["turn"] = int(p.get("diceRollCount") or 0)
        st["nactions"] = 0
        st.update(_dice(p, seat))
        notes.append("same-turn bank-trade limits aren't tracked yet")
        g = D.scratch_game()
        g.set_state(st)
        for q in (0, 1):
            st[f"p{q}_road_len"] = g.longest_road(q)
        self.notes = notes
        return st

    def _phase(self, st, cur, owner, roads, played, dev, notes) -> tuple[int, int]:
        p, seat = self.proto, self.seat
        st["setup_step"], st["last_settle"], st["free_roads"] = 4, -1, 0
        st["discard_left"] = np.zeros(2, np.int32)
        disc = {
            seat(x["player"]): int(x.get("count", 0))
            for x in p.get("pendingDiscards") or []
            if seat(x.get("player")) is not None
        }  # noqa: E501
        disc = {q: n for q, n in disc.items() if n > 0}
        free = {
            seat(x["player"]): [int(s) for s in x.get("structures") or []] for x in p.get("pendingFreeStructures") or []
        }  # noqa: E501
        if p.get("isSetupPhase"):
            st["setup_step"] = min(int((roads >= 0).sum()), 4)
            if B_SETTLE in free.get(cur, [B_SETTLE]) and (owner == cur).sum() <= (roads == cur).sum():
                return D.P_SETUP_SETTLE, cur
            T = D.topology()
            mine = np.flatnonzero(owner == cur)
            lone = [int(n) for n in mine if not any(roads[e] == cur for e in T.node_edges[int(n)])]
            st["last_settle"] = lone[0] if len(lone) == 1 else -1
            return D.P_SETUP_ROAD, cur
        if disc:
            for q, n in disc.items():
                st["discard_left"][q] = n
            dec = self.human if self.human in disc else next(iter(disc))
            return D.P_DISCARD, dec
        if p.get("pendingRobberOrPiratePlacement"):
            return D.P_ROBBER, cur
        if p.get("pendingRobberStealLocation"):
            raise Unsupported("waiting for the steal")
        roads_free = free.get(cur, []).count(B_ROAD)
        if roads_free:
            st["free_roads"] = roads_free
            return D.P_FREE_ROAD, cur
        if not p.get("rolledThisTurn"):
            return D.P_PRE_ROLL, cur
        return D.P_MAIN, cur
