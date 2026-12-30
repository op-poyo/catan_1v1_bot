"""Colonist 4-player games: the position for the 4-player engine, advice (moves, trade offers, replies to offers)
and the review of your moves.

The tracker reuses ``ColonistGame`` (Colonist's messages are the same for any number of players). What differs
from 1v1: steals between two other players are hidden from us, so other hands are a belief (exact counts, cards
known from the log, the rest drawn so the bank adds up) rather than exact; and there are player trades.
"""

from __future__ import annotations

import math
import os
import random

import numpy as np

from ..board import TOPOLOGY as T
from ..board import Board
from ..constants import DESERT, GENERIC_PORT, pips
from ..four import engine as E4
from ..four.net import Net4
from ..four.search import Search, net_evaluator, uniform_evaluator
from . import board as D
from .state import (
    A_BUILDING,
    A_DISCARD,
    A_MONO,
    A_ROADB,
    A_ROBBER,
    A_STEAL,
    A_YOP,
    C2J,
    DEV,
    LOG_BANK_TRADE,
    LOG_BUILT,
    LOG_BUY_DEV,
    LOG_DISCARD,
    LOG_GOT,
    LOG_MONO,
    LOG_STOLE_THIEF,
    LOG_STOLE_VICTIM,
    LOG_TRADE,
    LOG_YOP,
    PIECE_COST,
    TS_OVER,
    TS_ROLL,
    TS_SETUP,
    ColonistGame,
    Info,
    Unsupported,
    _seq,
)  # fmt: skip

J2P = {0: 1, 1: 0, 2: 2, 3: 3, 4: 4}  # 1v1-engine resource order (brick first) -> this engine's (wood first)
RES = E4.RES
DEFAULT_MODEL4 = os.environ.get("CATAN_ADVISOR_MODEL4", os.path.join("models", "four.pt"))


def is_four(game: ColonistGame) -> bool:
    return game.ready and len(game.order) > 2


def rules(game: ColonistGame) -> E4.Rules:
    s = game.settings
    return E4.Rules(
        players=len(game.order),
        vp_to_win=int(s.get("victoryPointsToWin") or 10),
        discard_limit=int(s.get("cardDiscardLimit") or 7),
        friendly_robber=bool(s.get("friendlyRobber", False)),
        balanced_dice=s.get("diceSetting") == 1,
    )


# ---- board -------------------------------------------------------------------------------------------------------
def _xy_tiles() -> np.ndarray:
    return np.array([(x * math.sqrt(3) / 2, y / 2) for x, y in T.hex_centers])


def _xy_nodes() -> np.ndarray:
    return np.array([(x * math.sqrt(3) / 2, y / 2) for x, y in T.vertex_coords])


def _match(src: np.ndarray, dst: np.ndarray, tol: float = 0.1) -> np.ndarray | None:
    d = np.linalg.norm(src[:, None] - dst[None], axis=2)
    near = d.argmin(1)
    ok = d[np.arange(len(src)), near].max() < tol and len(set(near.tolist())) == len(src)
    return near if ok else None


def fit_board(b: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Colonist tile, corner and edge ids -> this engine's, by geometry (any rotation or mirror)."""
    hxy, nxy = np.asarray(b["hex_positions"], float), np.asarray(b["node_positions"], float)
    c = hxy.mean(0)
    for flip in (1, -1):
        for k in range(6):
            co, si = math.cos(k * math.pi / 3), math.sin(k * math.pi / 3)
            lin = np.array([[co, -si], [si, co]]) @ np.diag([1.0, flip])
            tile = _match((hxy - c) @ lin.T, _xy_tiles())
            node = _match((nxy - c) @ lin.T, _xy_nodes())
            if tile is None or node is None:
                continue
            edge = [T.edge_index.get(tuple(sorted((int(node[x]), int(node[y]))))) for x, y in b["edge_nodes"]]
            if None not in edge and len(set(edge)) == len(edge):
                return tile, node, np.asarray(edge)
    raise Unsupported("the board doesn't fit the standard 19-hex layout")


def engine_board(b: dict, tile: np.ndarray, node: np.ndarray) -> Board:
    res, num = [DESERT] * 19, [0] * 19
    for i, (r, n) in enumerate(zip(b["resources"], b["numbers"])):
        res[tile[i]], num[tile[i]] = (DESERT, 0) if r is None else (J2P[int(r)], int(n))
    ports = []
    for p in b.get("ports") or []:
        e = T.edge_index[tuple(sorted(int(node[x]) for x in p["nodes"]))]
        ports.append((e, GENERIC_PORT if p["resource"] is None else J2P[int(p["resource"])]))
    return Board(tuple(res), tuple(num), tuple(ports))


# ---- hands -------------------------------------------------------------------------------------------------------
def _cards(xs) -> np.ndarray:
    v = np.zeros(5, np.int64)
    for c in xs or ():
        if int(c) in C2J:
            v[J2P[C2J[int(c)]]] += 1
    return v


def belief(game: ColonistGame) -> dict:
    """Every hand as far as we can tell: ``known[col]`` (cards the log shows, which can go negative after hidden
    steals), ``count[col]`` (exact sizes), our own exact hand and the cards all others hold together (from the bank).
    """
    gs, me = game.gs, game.me
    count = {c: len(gs["playerStates"][str(c)]["resourceCards"]["cards"]) for c in game.order}
    mine = _cards(gs["playerStates"][str(me)]["resourceCards"]["cards"])
    known = {c: np.zeros(5, np.int64) for c in game.order}
    for e in _seq(gs.get("gameLogState") or {}):
        t = e.get("text") or {}
        k, col = t.get("type"), t.get("playerColor")
        if col not in known and k not in (LOG_STOLE_THIEF, LOG_STOLE_VICTIM):
            continue
        if k in (LOG_GOT, LOG_YOP):
            known[col] += _cards(t.get("cardsToBroadcast") if k == LOG_GOT else t.get("cardEnums"))
        elif k == LOG_BUILT and t.get("pieceEnum") in PIECE_COST:
            known[col] -= np.array([PIECE_COST[t["pieceEnum"]][i] for i in (1, 0, 2, 3, 4)])
        elif k == LOG_BUY_DEV:
            known[col] -= np.array([0, 0, 1, 1, 1])
        elif k == LOG_DISCARD and t.get("areResourceCards", True):
            known[col] -= _cards(t.get("cardEnums"))
        elif k == LOG_MONO and int(t.get("cardEnum", 0)) in C2J:
            r, n = J2P[C2J[int(t["cardEnum"])]], int(t.get("amountStolen", 0))
            known[col][r] += n  # who lost how many isn't logged per player: the bank check below absorbs it
        elif k == LOG_TRADE and t.get("acceptingPlayerColor") in known:
            g, r = _cards(t.get("givenCardEnums")), _cards(t.get("receivedCardEnums"))
            known[col] += r - g
            known[t["acceptingPlayerColor"]] += g - r
        elif k == LOG_BANK_TRADE:
            known[col] += _cards(t.get("receivedCardEnums")) - _cards(t.get("givenCardEnums"))
    bank = np.full(5, -1, np.int64)
    for kk, v in (gs.get("bankState") or {}).get("resourceCards", {}).items():
        if int(kk) in C2J:
            bank[J2P[C2J[int(kk)]]] = int(v)
    others = 19 - bank - mine if (bank >= 0).all() else None
    return {"known": known, "count": count, "mine": mine, "others": others}


def hand_sampler(game: ColonistGame, seat_of) -> callable:
    """Draws the other players' hands: each keeps what the log shows it has (up to its size), the rest is dealt from
    the cards no one is known to hold, so every size and the bank add up."""
    b = belief(game)
    others = [c for c in game.order if c != game.me]
    n = len(game.order)

    def draw(rng: random.Random) -> list:
        hands = [[0] * 5 for _ in range(n)]
        hands[seat_of(game.me)] = [int(x) for x in b["mine"]]
        base = {c: np.minimum(np.maximum(b["known"][c], 0), 99) for c in others}
        for c in others:
            while base[c].sum() > b["count"][c]:
                r = rng.choice([i for i in range(5) if base[c][i] > 0])
                base[c][r] -= 1
        pool = (b["others"] if b["others"] is not None else np.full(5, 19)) - sum(base.values())
        pool = np.maximum(pool, 0)
        for c in others:
            h = base[c].copy()
            for _ in range(int(b["count"][c] - h.sum())):
                w = pool if pool.sum() > 0 else np.ones(5)
                r = rng.choices(range(5), weights=w.tolist())[0]
                h[r] += 1
                pool[r] = max(0, pool[r] - 1)
            hands[seat_of(c)] = [int(x) for x in h]
        return hands

    return draw


# ---- position ----------------------------------------------------------------------------------------------------
def phase(game: ColonistGame) -> tuple[int, int]:
    """(this engine's phase, deciding colour)."""
    gs = game.gs
    cs = gs["currentState"]
    cur = int((cs.get("currentTurnPlayerColors") or [game.order[0]])[0])
    ts = cs.get("turnState")
    acts = {int(c): gs["playerStates"][str(c)].get("actionState", 0) for c in game.order}
    a = acts[cur]
    game.turn_col, game.special, game.free_roads = cur, None, 0
    if ts == TS_OVER:
        raise Info("Game over")
    disc = [c for c in game.order if acts[c] == A_DISCARD]
    if disc:
        return E4.DISCARD, (game.me if game.me in disc else disc[0])
    if ts == TS_SETUP:
        if a in (1, 3):
            return (E4.SETUP_SETTLE if a == 1 else E4.SETUP_ROAD), cur
        raise Unsupported(f"setup action state {a}")
    if a in A_ROBBER:
        return E4.ROBBER, cur
    if a == A_STEAL:
        return E4.STEAL, cur
    if a in A_ROADB:
        game.free_roads = A_ROADB[a]
        return E4.FREE_ROAD, cur
    if a in (A_YOP, A_MONO):
        game.special = "yop" if a == A_YOP else "mono"
    elif a not in A_BUILDING:
        raise Unsupported(f"turn state {ts}, action state {a}")
    return (E4.PRE_ROLL if ts == TS_ROLL else E4.MAIN), cur


def build(game: ColonistGame, rng: random.Random | None = None) -> tuple[E4.Game, list[str]]:
    """The engine position. Other players' resource hands are one draw from the belief (the search redraws them)."""
    if not game.ready:
        raise Unsupported("no game seen yet")
    gs, notes = game.gs, []
    b = game.board()
    tile, node, edge = fit_board(b)
    seat = game.seat
    g = E4.Game(rules(game), seed=0, board=engine_board(b, tile, node))
    g.node_owner, g.node_level = [-1] * len(g.node_owner), [0] * len(g.node_level)
    g.edge_owner = [-1] * len(g.edge_owner)
    for i, (o, lv) in enumerate(zip(b["buildings"], b["levels"])):
        if o is not None:
            g.node_owner[node[i]], g.node_level[node[i]] = seat(o), int(lv)
    for j, o in enumerate(b["roads"]):
        if o is not None:
            g.edge_owner[edge[j]] = seat(o)
    g.robber = int(tile[b["robber"]])
    ph, dcol = phase(game)
    g.phase, g.decision = ph, seat(dcol)
    g.cur = seat(game.turn_col)
    hands = hand_sampler(game, seat)(rng or random.Random(0))
    if len(game.order) > 2 and any(sum(h) for q, h in enumerate(hands) if q != seat(game.me)):
        notes.append("other players' hands are partly hidden (steals between them): the search samples them")
    g.hand = hands
    played = [[0] * 5 for _ in game.order]
    dev = [[0] * 5 for _ in game.order]
    for col in game.order:
        q = seat(col)
        held, used = game._devs(col)
        for c in used:
            if c in DEV:
                played[q][DEV[c]] += 1
        if col == game.me:
            for c in held:
                if c in DEV:
                    dev[q][DEV[c]] += 1
    pool = list(np.asarray(D.DEV_DECK) - np.sum(played, 0) - np.asarray(dev[seat(game.me)]))
    deck = [c for c in range(5) for _ in range(max(0, int(pool[c])))]
    random.Random(0).shuffle(deck)
    for col in game.order:
        if col != game.me:
            for _ in range(len(game._devs(col)[0])):
                if deck:
                    dev[seat(col)][deck.pop()] += 1
    g.dev, g.played, g.dev_new = dev, played, [[0] * 5 for _ in game.order]
    g.deck = deck
    g.bank = [19 - sum(h[r] for h in hands) for r in range(5)]
    for q in range(g.n):
        own = [v for v in range(len(g.node_owner)) if g.node_owner[v] == q]
        g.left[q] = [
            15 - g.edge_owner.count(q),
            5 - sum(g.node_level[v] == 1 for v in own),
            4 - sum(g.node_level[v] == 2 for v in own),
        ]
    g.road_len = [g.longest_road(q) for q in range(g.n)]
    lr, la = game._holders()  # already seats
    g.lr, g.la = lr, la
    rolled = bool((gs.get("diceState") or {}).get("diceThrown"))
    g.rolled = rolled
    g.ret = E4.MAIN if rolled else E4.PRE_ROLL
    for c in game.order:
        if gs["playerStates"][str(c)].get("actionState") == A_DISCARD:
            g.discard_left[seat(c)] = len(gs["playerStates"][str(c)]["resourceCards"]["cards"]) // 2
    if ph == E4.SETUP_ROAD:
        lone = [
            v for v in range(len(g.node_owner))
            if g.node_owner[v] == g.cur and not any(g.edge_owner[e] == g.cur for e in T.vertex_edges[v])
        ]  # fmt: skip
        g.last_settle = lone[0] if lone else -1
        g.setup_i = sum(o >= 0 for o in g.edge_owner)
    elif ph == E4.SETUP_SETTLE:
        g.setup_i = sum(o >= 0 for o in g.edge_owner)
    g.turn = max(1, int(gs["currentState"].get("completedTurns", 0)) - 2 * g.n)
    g.free_roads = game.free_roads
    start_used = len(game._turn_start.get(game.turn_col, ([], []))[1])
    g.dev_played = bool(not game.special and len(game._devs(game.turn_col)[1]) > start_used)
    if game.special:  # the card being played: still in hand, so the engine picks its resources
        q, k = seat(game.turn_col), E4.YOP if game.special == "yop" else E4.MONO
        g.played[q][k] = max(0, g.played[q][k] - 1)
        g.dev[q][k] += 1
    return g, notes


# ---- words -------------------------------------------------------------------------------------------------------
def _spot(g: E4.Game, v: int) -> str:
    b = g.board
    parts = [
        f"{b.hex_number[h]} {RES[b.hex_resource[h]]}"
        for h in sorted(T.vertex_hexes[v], key=lambda h: -pips(b.hex_number[h]))
        if b.hex_resource[h] >= 0
    ]  # fmt: skip
    return " / ".join(parts) or "the coast"


def move_text(g: E4.Game, a: int, names: list[str]) -> str:
    k, i = E4.kind(a)
    if k == "settle":
        return f"Settlement at {_spot(g, i)}"
    if k == "city":
        return f"City at {_spot(g, i)}"
    if k == "road":
        x, y = T.edge_vertices[i]
        return f"Road toward {_spot(g, y if g.node_owner[x] == g.decision else x)}"
    if k == "robber":
        b = g.board
        who = sorted({names[g.node_owner[v]] for v in T.hex_vertices[i] if g.node_owner[v] not in (-1, g.cur)})
        res = "desert" if b.hex_resource[i] < 0 else f"{b.hex_number[i]} {RES[b.hex_resource[i]]}"
        return f"Robber to {res}" + (f" (blocks {', '.join(who)})" if who else "")
    if k == "steal":
        return f"Steal from {names[i]}"
    if k == "bank":
        gv, t = E4.BANKS[i]
        return f"Bank: {g.ratios(g.cur)[gv]} {RES[gv]} for 1 {RES[t]}"
    if k == "offer":
        n, gv, t = E4.OFFERS[i]
        return f"Offer {n} {RES[gv]} for 1 {RES[t]}"
    if k == "confirm":
        return f"Trade with {names[i]}"
    if k == "yop":
        x, y = E4.YOP_PAIRS[i]
        return f"Year of Plenty: {RES[x]} + {RES[y]}"
    if k == "mono":
        return f"Monopoly on {RES[i]}"
    if k == "discard":
        return f"Discard {RES[i]}"
    return {
        "buy_dev": "Buy a dev card", "knight": "Play knight", "road_building": "Play Road Building", "roll": "Roll",
        "end": "End turn", "accept": "Accept the offer", "decline": "Decline the offer", "cancel": "Cancel the offer",
    }[k]  # fmt: skip


def seat_names(game: ColonistGame) -> list[str]:
    names = {}
    for u in game.settings.get("playerUserStates") or game.gs.get("playerUserStates") or []:
        if isinstance(u, dict):
            names[u.get("selectedColor")] = u.get("username")
    return [("You" if c == game.me else names.get(c) or f"Player {k + 1}") for k, c in enumerate(game.order)]


# ---- advice ------------------------------------------------------------------------------------------------------
def incoming_offers(game: ColonistGame) -> list[dict]:
    """Open player-trade offers made to us: {from colour, give (they give), get (they want)} in this engine's
    resource order. The field names are read defensively: confirm them on a captured 4-player game."""
    ts = (game.gs or {}).get("tradeState") or {}
    out = []
    for o in (ts.get("activeOffers") or {}).values() if isinstance(ts.get("activeOffers"), dict) else []:
        frm = o.get("creator")
        if frm is None or frm == game.me:
            continue
        out.append({"from": frm, "give": _cards(o.get("offeredResources")).tolist(),
                    "get": _cards(o.get("wantedResources")).tolist()})  # fmt: skip
    return out


class Advisor4:
    """Moves, offers worth making and replies to offers, from a max-n search over the sampled hidden hands."""

    def __init__(self, model: str | None = DEFAULT_MODEL4, sims: int = 200):
        self.net = Net4.load(model) if model and os.path.exists(model) else None
        self.evaluate = net_evaluator(self.net) if self.net else uniform_evaluator()
        self.sims, self.quick = sims, False
        self.last: dict | None = None

    def values(self, g: E4.Game, seat: int) -> np.ndarray:
        """Each seat's win chance (seat order), as seen from ``seat``."""
        return np.asarray(self.evaluate(g, seat)[1])

    def _swap(self, g: E4.Game, me: int, other: int, give: list, get: list) -> E4.Game:
        h = g.clone()
        for r in range(5):
            h.hand[me][r] += get[r] - give[r]
            h.hand[other][r] += give[r] - get[r]
        return h

    def offers(self, g: E4.Game, me: int, names: list[str], top: int = 3) -> list[dict]:
        """Offers to make now: who would take each (it helps them too), and our gain with the best taker."""
        now = self.values(g, me)[me]
        out = []
        for n, gv, t in E4.OFFERS:
            if g.hand[me][gv] < n:
                continue
            give, get = [0] * 5, [0] * 5
            give[gv], get[t] = n, 1
            takers = []
            for q in range(g.n):
                if q == me or g.hand[q][t] < 1:
                    continue
                after = self._swap(g, me, q, give, get)
                if self.values(after, q)[q] > self.values(g, q)[q]:
                    takers.append((self.values(after, me)[me], q))
            if takers:
                v, q = max(takers)
                if v > now:
                    out.append({"text": f"Offer {n} {RES[gv]} for 1 {RES[t]}", "takers": [names[x] for _, x in takers],
                                "win": round(100 * v), "delta": round(100 * (v - now), 1)})  # fmt: skip
        return sorted(out, key=lambda o: -o["delta"])[:top]

    def replies(self, game: ColonistGame, g: E4.Game, me: int, names: list[str]) -> list[dict]:
        out = []
        for o in incoming_offers(game):
            q = game.seat(o["from"])
            # they give o["give"] and want o["get"]: from their side the swap is give -> us
            if any(g.hand[me][r] < o["get"][r] for r in range(5)):
                continue
            after = self._swap(g, q, me, o["give"], o["get"])
            a, d = self.values(after, me)[me], self.values(g, me)[me]
            gv = " + ".join(f"{o['give'][r]} {RES[r]}" for r in range(5) if o["give"][r])
            gt = " + ".join(f"{o['get'][r]} {RES[r]}" for r in range(5) if o["get"][r])
            out.append({"text": f"{names[q]} offers {gv} for your {gt}", "accept": round(100 * a),
                        "decline": round(100 * d), "delta": round(100 * (a - d))})  # fmt: skip
        return out

    def advise(self, game: ColonistGame) -> dict:
        g, notes = build(game)
        me = game.seat(game.me)
        names = seat_names(game)
        sims = 0 if self.quick else self.sims
        search = Search(self.evaluate, sims=max(1, sims), sample_hands=hand_sampler(game, game.seat))
        prior, value = self.evaluate(g, me)
        legal = g.legal_actions()
        if sims:
            r = search.run(g, seat=me)
            tot = sum(r["visits"].values())
            ranked = sorted(r["visits"], key=lambda a: -r["visits"][a])
            moves = [{"text": move_text(g, a, names), "p": round(100 * r["visits"][a] / tot), "i": int(a),
                      "win": None if math.isnan(r["q"].get(a, float("nan"))) or g.decision != me
                      else round(100 * r["q"][a])} for a in ranked[:4]]  # fmt: skip
            if r["value"] is not None:
                value = np.asarray(r["value"])
        else:
            r = None
            ranked = sorted(legal, key=lambda a: -prior[a])
            moves = [{"text": move_text(g, a, names), "p": round(100 * prior[a]), "i": int(a), "win": None}
                     for a in ranked[:4]]  # fmt: skip
        self.last = {"g": g, "me": me, "search": r, "prior": prior, "names": names}
        out = {
            "ok": True,
            "four": True,
            "my_turn": g.decision == me,
            "win": round(100 * float(value[me])),
            "moves": moves,
            "sims": sims,
            "quick": not sims,
            "seats": [
                {
                    "name": names[q],
                    "win": round(100 * float(value[q])),
                    "vp": g.public_vp(q),
                    "cards": sum(g.hand[q]),
                    "me": q == me,
                }
                for q in range(g.n)
            ],  # fmt: skip
            "trades": self.replies(game, g, me, names),
            "warnings": [] if self.net else ["4-player net not trained yet: advice uses a VP-share stand-in"],
            "notes": notes,
        }
        if g.decision == me and g.phase == E4.MAIN and not self.quick:
            out["offers"] = self.offers(g, me, names)
        return out


# ---- review ------------------------------------------------------------------------------------------------------
def _sig(g: E4.Game, me: int) -> tuple:
    return (tuple(g.node_owner), tuple(g.node_level), tuple(g.edge_owner), g.robber, tuple(map(tuple, g.played)),
            tuple(sum(d) for d in g.dev), g.cur, g.rolled, g.offers, g.phase in (E4.RESPOND, E4.CONFIRM))  # fmt: skip


def played_action(before: E4.Game, after: E4.Game, me: int) -> int | None:
    """Which of ``before``'s legal moves leads to ``after`` (dice, steals and dev draws aside)."""
    target = _sig(after, me)
    for a in before.legal_actions():
        h = before.clone()
        h.apply(a)
        if _sig(h, me) == target:
            return a
    return None


class Review4:
    """Your moves against the advisor's best, scored in your own win chance (25% is an even share of 4)."""

    MIN_VISITS = 8

    def __init__(self):
        self.game_id = None
        self.reset()

    def reset(self):
        self.points: list[int] = []
        self.seats: list[list[int]] = []
        self.moves: list[dict] = []
        self._pending: dict | None = None

    def update(self, game: ColonistGame, out: dict, last: dict | None) -> dict:
        if game.game_id != self.game_id:
            self.game_id = game.game_id
            self.reset()
        if not out.get("ok") or last is None:
            return self.summary()
        g, me = last["g"], last["me"]
        p, self._pending = self._pending, None
        if p is not None:
            a = played_action(p["g"], g, me)
            if a is not None:
                self.moves.append(self._judge(p, a))
        self.seats.append([s["win"] for s in out.get("seats") or []])
        if g.decision == me and last.get("search"):
            self.points.append(out["win"])
            self._pending = {**last, "before": out["win"], "turn": g.turn}
        return self.summary()

    def _judge(self, p: dict, a: int) -> dict:
        r, g, names = p["search"], p["g"], p["names"]
        best = r["best"]
        n = r["visits"]
        if a == best:
            loss, how = 0, "same"
        elif n.get(a, 0) >= self.MIN_VISITS:
            loss, how = round(100 * (r["q"][best] - r["q"][a])), "search"
        else:
            loss, how = None, "unexplored"
        return {"turn": p["turn"], "before": p["before"], "loss": loss, "how": how, "action": int(a),
                "best_action": int(best), "played": move_text(g, a, names), "best": move_text(g, best, names),
                "phase": E4.PHASES[g.phase]}  # fmt: skip

    def summary(self, worst: int = 5) -> dict:
        judged = [m for m in self.moves if m["loss"] is not None]
        bad = sorted((m for m in judged if m["loss"] >= 5), key=lambda m: -m["loss"])[:worst]
        last = self.moves[-1] if self.moves else None
        return {"points": self.points[-300:], "seats": self.seats[-300:], "last": last, "worst": bad, "shown_from": 5}
