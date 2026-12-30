"""Rules engine for 2-4 player Catan with player-to-player trades, as integer actions.

A reference implementation in Python: correct first, then ported to C++ for self-play speed, with this file as
the oracle. Board topology and generation come from the 1v1 Python engine (same base map).

Player trades follow Colonist: after rolling, the player whose turn it is offers cards; every other player
accepts or declines in turn; the offerer then picks one of those who accepted, or cancels.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from ..board import NUM_EDGES, NUM_HEXES, NUM_VERTICES, Board
from ..board import TOPOLOGY as T
from ..constants import CITY_COST, DESERT, DEV_COST, GENERIC_PORT, NO_PORT, ROAD_COST, SETTLEMENT_COST

KNIGHT, VPCARD, ROADB, YOP, MONO = range(5)
RES = ("wood", "brick", "wool", "grain", "ore")


@dataclass(frozen=True)
class Rules:
    players: int = 4
    vp_to_win: int = 10
    discard_limit: int = 7  # more than this many cards discards half on a 7
    friendly_robber: bool = False
    friendly_robber_max_vp: int = 2
    balanced_dice: bool = False
    max_offers: int = 2  # player-trade offers per turn
    bank_size: int = 19
    dev_deck: tuple = (14, 5, 2, 2, 2)
    max_turns: int = 400


COLONIST_4P = Rules()

# ---- action layout -----------------------------------------------------------------------------------------------
YOP_PAIRS = tuple((a, b) for a in range(5) for b in range(a, 5))
OFFERS = tuple((n, g, t) for g in range(5) for t in range(5) if t != g for n in (1, 2))  # give n of g for 1 of t
BANKS = tuple((g, t) for g in range(5) for t in range(5) if t != g)
_layout = [
    ("settle", NUM_VERTICES), ("road", NUM_EDGES), ("city", NUM_VERTICES), ("buy_dev", 1), ("knight", 1),
    ("road_building", 1), ("yop", len(YOP_PAIRS)), ("mono", 5), ("roll", 1), ("end", 1), ("discard", 5),
    ("robber", NUM_HEXES), ("steal", 4), ("bank", len(BANKS)), ("offer", len(OFFERS)), ("accept", 1),
    ("decline", 1), ("confirm", 4), ("cancel", 1),
]  # fmt: skip
BASE: dict[str, int] = {}
_n = 0
for _k, _w in _layout:
    BASE[_k] = _n
    _n += _w
NUM_ACTIONS = _n
KINDS = tuple(k for k, w in _layout for _ in range(w))


def kind(a: int) -> tuple[str, int]:
    """('road', 17) for the road on edge 17, and so on."""
    k = KINDS[a]
    return k, a - BASE[k]


# ---- phases ------------------------------------------------------------------------------------------------------
SETUP_SETTLE, SETUP_ROAD, PRE_ROLL, DISCARD, ROBBER, STEAL, MAIN, FREE_ROAD, RESPOND, CONFIRM, OVER = range(11)
PHASES = ("setup settle", "setup road", "pre-roll", "discard", "robber", "steal", "main", "free road",
          "respond", "confirm", "over")  # fmt: skip


class Game:
    """Full game state. ``decision`` is the seat to act; it differs from ``cur`` on discards and trade replies."""

    def __init__(self, rules: Rules = COLONIST_4P, seed: int | None = None, board: Board | None = None):
        self.rules = r = rules
        self.n = r.players
        self.rng = random.Random(seed)
        self.board = board or Board.generate(self.rng, True)
        n = self.n
        self.hand = [[0] * 5 for _ in range(n)]
        self.dev = [[0] * 5 for _ in range(n)]  # unplayed, including bought this turn
        self.dev_new = [[0] * 5 for _ in range(n)]
        self.played = [[0] * 5 for _ in range(n)]
        self.left = [[15, 5, 4] for _ in range(n)]  # roads, settlements, cities
        self.bank = [r.bank_size] * 5
        self.node_owner = [-1] * NUM_VERTICES
        self.node_level = [0] * NUM_VERTICES
        self.edge_owner = [-1] * NUM_EDGES
        self.robber = self.board.desert
        self.deck = [c for c, k in enumerate(r.dev_deck) for _ in range(k)]
        self.rng.shuffle(self.deck)
        self.dice_deck: list = []
        self.setup_order = tuple(range(n)) + tuple(reversed(range(n)))
        self.setup_i = 0
        self.phase, self.cur, self.decision = SETUP_SETTLE, 0, 0
        self.turn = 0
        self.dev_played = False
        self.rolled = False
        self.free_roads = 0
        self.ret = MAIN
        self.discard_left = [0] * n
        self.last_settle = -1
        self.road_len = [0] * n
        self.lr = self.la = -1
        self.winner = -1
        self.last_roll = 0
        self.offers = 0
        self.offer: tuple | None = None  # (n, give, get)
        self.answers: dict[int, bool] = {}
        self.log: list[tuple] = []  # public events: ("steal", thief, victim) etc., for trackers and review

    # ---- copies ------------------------------------------------------------------------------------------------
    def clone(self) -> Game:
        g = Game.__new__(Game)
        d = self.__dict__.copy()
        for k in ("hand", "dev", "dev_new", "played", "left"):
            d[k] = [x[:] for x in d[k]]
        for k in ("bank", "node_owner", "node_level", "edge_owner", "deck", "dice_deck", "discard_left", "road_len"):
            d[k] = d[k][:]
        d["answers"] = dict(d["answers"])
        d["log"] = []
        d["rng"] = random.Random(self.rng.random())
        g.__dict__.update(d)
        return g

    def determinize(self, seat: int, rng: random.Random, hands: list | None = None) -> Game:
        """A copy where what ``seat`` can't see is redrawn: other players' unplayed dev cards are dealt again from
        the deck and their cards; ``hands`` (if given) replaces the other players' resource hands, e.g. sampled
        from a tracker's belief."""
        g = self.clone()
        g.rng = random.Random(rng.random())
        pool = list(g.deck)
        for q in range(g.n):
            if q != seat:
                for c in range(5):
                    pool += [c] * g.dev[q][c]
        rng.shuffle(pool)
        for q in range(g.n):
            if q == seat:
                continue
            k_old = sum(g.dev[q]) - sum(g.dev_new[q])
            k_new = sum(g.dev_new[q])
            g.dev[q], g.dev_new[q] = [0] * 5, [0] * 5
            for _ in range(k_old):
                g.dev[q][pool.pop()] += 1
            for _ in range(k_new):
                c = pool.pop()
                g.dev[q][c] += 1
                g.dev_new[q][c] += 1
        g.deck = pool
        if hands is not None:
            for q in range(g.n):
                if q != seat:
                    g.hand[q] = list(hands[q])
        return g

    # ---- scores ------------------------------------------------------------------------------------------------
    def public_vp(self, p: int) -> int:
        v = sum(self.node_level[x] for x in range(NUM_VERTICES) if self.node_owner[x] == p)
        return v + 2 * (self.lr == p) + 2 * (self.la == p)

    def total_vp(self, p: int) -> int:
        return self.public_vp(p) + self.dev[p][VPCARD]

    @property
    def over(self) -> bool:
        return self.phase == OVER

    def ratios(self, p: int) -> list[int]:
        r = [4] * 5
        b = self.board
        for v in range(NUM_VERTICES):
            if self.node_owner[v] == p and b.vertex_port[v] != NO_PORT:
                pt = b.vertex_port[v]
                if pt == GENERIC_PORT:
                    r = [min(x, 3) for x in r]
                else:
                    r[pt] = 2
        return r

    # ---- legality ----------------------------------------------------------------------------------------------
    def _free(self, v: int) -> bool:
        return self.node_owner[v] == -1 and all(self.node_owner[u] == -1 for u in T.vertex_neighbors[v])

    def settle_spots(self, p: int, setup: bool = False) -> list[int]:
        if setup:
            return [v for v in range(NUM_VERTICES) if self._free(v)]
        return [
            v for v in range(NUM_VERTICES)
            if self._free(v) and any(self.edge_owner[e] == p for e in T.vertex_edges[v])
        ]  # fmt: skip

    def road_spots(self, p: int) -> list[int]:
        out = []
        for e in range(NUM_EDGES):
            if self.edge_owner[e] != -1:
                continue
            for v in T.edge_vertices[e]:
                o = self.node_owner[v]
                if o == p or (o == -1 and any(self.edge_owner[f] == p for f in T.vertex_edges[v] if f != e)):
                    out.append(e)
                    break
        return out

    def robber_spots(self) -> list[int]:
        p, r = self.cur, self.rules
        out = []
        for h in range(NUM_HEXES):
            if h == self.robber:
                continue
            if r.friendly_robber and any(
                self.node_owner[v] not in (-1, p) and self.public_vp(self.node_owner[v]) <= r.friendly_robber_max_vp
                for v in T.hex_vertices[h]
            ):
                continue
            out.append(h)
        return out or [h for h in range(NUM_HEXES) if h != self.robber]

    def victims(self) -> list[int]:
        p = self.cur
        return sorted({
            self.node_owner[v] for v in T.hex_vertices[self.robber]
            if self.node_owner[v] not in (-1, p) and sum(self.hand[self.node_owner[v]]) > 0
        })  # fmt: skip

    def _afford(self, p: int, cost) -> bool:
        return all(h >= c for h, c in zip(self.hand[p], cost))

    def _dev_moves(self, out: list[int]) -> None:
        p = self.cur
        if self.dev_played:
            return
        ok = [self.dev[p][c] - self.dev_new[p][c] > 0 for c in range(5)]
        if ok[KNIGHT]:
            out.append(BASE["knight"])
        if ok[ROADB] and self.left[p][0] > 0 and self.road_spots(p):
            out.append(BASE["road_building"])
        if ok[YOP]:
            for i, (a, b) in enumerate(YOP_PAIRS):
                if self.bank[a] >= 1 + (a == b) and self.bank[b] >= 1:
                    out.append(BASE["yop"] + i)
        if ok[MONO]:
            out.extend(BASE["mono"] + r for r in range(5))

    def legal_actions(self) -> list[int]:
        ph, p = self.phase, self.cur
        out: list[int] = []
        if ph == OVER:
            return out
        if ph == SETUP_SETTLE:
            return [BASE["settle"] + v for v in self.settle_spots(p, setup=True)]
        if ph == SETUP_ROAD:
            return [BASE["road"] + e for e in T.vertex_edges[self.last_settle] if self.edge_owner[e] == -1]
        if ph == PRE_ROLL:
            out.append(BASE["roll"])
            self._dev_moves(out)
            return out
        if ph == DISCARD:
            d = self.decision
            return [BASE["discard"] + r for r in range(5) if self.hand[d][r] > 0]
        if ph == ROBBER:
            return [BASE["robber"] + h for h in self.robber_spots()]
        if ph == STEAL:
            return [BASE["steal"] + q for q in self.victims()]
        if ph == FREE_ROAD:
            return [BASE["road"] + e for e in self.road_spots(p)]
        if ph == RESPOND:
            n, g, t = self.offer
            return ([BASE["accept"]] if self.hand[self.decision][t] >= 1 else []) + [BASE["decline"]]
        if ph == CONFIRM:
            return [BASE["confirm"] + q for q, yes in self.answers.items() if yes] + [BASE["cancel"]]
        # MAIN
        h, lf = self.hand[p], self.left[p]
        if lf[0] and self._afford(p, ROAD_COST):
            out.extend(BASE["road"] + e for e in self.road_spots(p))
        if lf[1] and self._afford(p, SETTLEMENT_COST):
            out.extend(BASE["settle"] + v for v in self.settle_spots(p))
        if lf[2] and self._afford(p, CITY_COST):
            out.extend(
                BASE["city"] + v for v in range(NUM_VERTICES) if self.node_owner[v] == p and self.node_level[v] == 1
            )
        if self.deck and self._afford(p, DEV_COST):
            out.append(BASE["buy_dev"])
        self._dev_moves(out)
        rt = self.ratios(p)
        out.extend(BASE["bank"] + i for i, (g, t) in enumerate(BANKS) if h[g] >= rt[g] and self.bank[t] > 0)
        if self.offers < self.rules.max_offers:
            out.extend(BASE["offer"] + i for i, (n, g, t) in enumerate(OFFERS) if h[g] >= n)
        out.append(BASE["end"])
        return out

    def legal_mask(self) -> list[bool]:
        m = [False] * NUM_ACTIONS
        for a in self.legal_actions():
            m[a] = True
        return m

    # ---- moves -------------------------------------------------------------------------------------------------
    def apply(self, a: int) -> None:
        k, i = kind(a)
        p = self.cur
        ph = self.phase
        if k == "settle":
            if ph == SETUP_SETTLE:
                self._place(p, i)
                self.last_settle = i
                if self.setup_i >= self.n:
                    for hx in T.vertex_hexes[i]:
                        r = self.board.hex_resource[hx]
                        if r != DESERT and self.bank[r] > 0:
                            self.hand[p][r] += 1
                            self.bank[r] -= 1
                self.phase = SETUP_ROAD
            else:
                self._pay(p, SETTLEMENT_COST)
                self._place(p, i)
                self._update_road()
        elif k == "road":
            if ph != SETUP_ROAD and ph != FREE_ROAD:
                self._pay(p, ROAD_COST)
            self.edge_owner[i] = p
            self.left[p][0] -= 1
            self._update_road()
            if ph == SETUP_ROAD:
                self.setup_i += 1
                if self.setup_i >= len(self.setup_order):
                    self.cur, self.turn, self.phase = 0, 1, PRE_ROLL
                else:
                    self.cur, self.phase = self.setup_order[self.setup_i], SETUP_SETTLE
            elif ph == FREE_ROAD:
                self.free_roads -= 1
                if self.free_roads <= 0 or not self.left[p][0] or not self.road_spots(p):
                    self.phase = self.ret
        elif k == "city":
            self._pay(p, CITY_COST)
            self.node_level[i] = 2
            self.left[p][1] += 1
            self.left[p][2] -= 1
        elif k == "buy_dev":
            self._pay(p, DEV_COST)
            c = self.deck.pop()
            self.dev[p][c] += 1
            self.dev_new[p][c] += 1
        elif k in ("knight", "road_building", "yop", "mono"):
            c = {"knight": KNIGHT, "road_building": ROADB, "yop": YOP, "mono": MONO}[k]
            self.dev[p][c] -= 1
            self.played[p][c] += 1
            self.dev_played = True
            self.log.append(("play", p, c))
            if k == "knight":
                self._update_army()
                self.ret, self.phase = ph, ROBBER
            elif k == "road_building":
                self.free_roads = min(2, self.left[p][0])
                self.ret, self.phase = ph, FREE_ROAD
            elif k == "yop":
                for r in YOP_PAIRS[i]:
                    self.hand[p][r] += 1
                    self.bank[r] -= 1
            else:
                got = 0
                for q in range(self.n):
                    if q != p:
                        got += self.hand[q][i]
                        self.hand[q][i] = 0
                self.hand[p][i] += got
        elif k == "roll":
            d = self._dice()
            self.last_roll = d
            self.rolled = True
            self.log.append(("roll", p, d))
            if d == 7:
                for q in range(self.n):
                    c = sum(self.hand[q])
                    self.discard_left[q] = c // 2 if c > self.rules.discard_limit else 0
                self.ret = MAIN
                self._after_discards()
            else:
                self._produce(d)
                self.phase = MAIN
        elif k == "discard":
            d = self.decision
            self.hand[d][i] -= 1
            self.bank[i] += 1
            self.discard_left[d] -= 1
            self._after_discards()
            return self._check_win()
        elif k == "robber":
            self.robber = i
            vs = self.victims()
            if len(vs) > 1:
                self.phase = STEAL
            else:
                if vs:
                    self._steal(vs[0])
                self.phase = self.ret
        elif k == "steal":
            self._steal(i)
            self.phase = self.ret
        elif k == "bank":
            g, t = BANKS[i]
            r = self.ratios(p)[g]
            self.hand[p][g] -= r
            self.bank[g] += r
            self.hand[p][t] += 1
            self.bank[t] -= 1
        elif k == "offer":
            self.offer = OFFERS[i]
            self.offers += 1
            self.answers = {}
            self.log.append(("offer", p, OFFERS[i]))
            self.phase = RESPOND
            self.decision = (p + 1) % self.n
            return
        elif k in ("accept", "decline"):
            self.answers[self.decision] = k == "accept"
            nxt = (self.decision + 1) % self.n
            if nxt != p:
                self.decision = nxt
                return
            self.decision = p
            self.phase = CONFIRM if any(self.answers.values()) else MAIN
            if self.phase == MAIN:
                self.offer = None
            return
        elif k == "confirm":
            n, g, t = self.offer
            self.hand[p][g] -= n
            self.hand[i][g] += n
            self.hand[i][t] -= 1
            self.hand[p][t] += 1
            self.log.append(("trade", p, i, self.offer))
            self.offer, self.phase = None, MAIN
        elif k == "cancel":
            self.offer, self.phase = None, MAIN
        elif k == "end":
            self.dev_new[p] = [0] * 5
            self.cur = (p + 1) % self.n
            self.turn += 1
            self.dev_played = self.rolled = False
            self.offers = 0
            self.phase = PRE_ROLL
            if self.turn > self.rules.max_turns:
                self.phase = OVER
        if self.phase != DISCARD:
            self.decision = self.cur
        self._check_win()

    def _check_win(self) -> None:
        if self.phase in (SETUP_SETTLE, SETUP_ROAD, OVER):
            return
        if self.total_vp(self.cur) >= self.rules.vp_to_win:
            self.winner, self.phase = self.cur, OVER

    def _after_discards(self) -> None:
        owing = [q for q in range(self.n) if self.discard_left[q] > 0]
        if owing:
            # in turn order from the roller (Colonist has them discard at once; the order doesn't matter)
            q = min(owing, key=lambda x: (x - self.cur) % self.n)
            self.phase, self.decision = DISCARD, q
        else:
            self.phase, self.decision = ROBBER, self.cur

    def _steal(self, victim: int) -> None:
        h = self.hand[victim]
        pick = self.rng.randrange(sum(h))
        for r in range(5):
            if pick < h[r]:
                break
            pick -= h[r]
        h[r] -= 1
        self.hand[self.cur][r] += 1
        self.log.append(("steal", self.cur, victim, r))

    def _pay(self, p: int, cost) -> None:
        for r in range(5):
            self.hand[p][r] -= cost[r]
            self.bank[r] += cost[r]

    def _place(self, p: int, v: int) -> None:
        self.node_owner[v] = p
        self.node_level[v] = 1
        self.left[p][1] -= 1

    def _dice(self) -> int:
        if self.rules.balanced_dice:
            if len(self.dice_deck) <= 5:
                self.dice_deck = [a + b for a in range(1, 7) for b in range(1, 7)]
                self.rng.shuffle(self.dice_deck)
            return self.dice_deck.pop()
        return self.rng.randint(1, 6) + self.rng.randint(1, 6)

    def _produce(self, d: int) -> None:
        owed = [[0] * 5 for _ in range(self.n)]
        b = self.board
        for h in range(NUM_HEXES):
            if b.hex_number[h] != d or h == self.robber:
                continue
            r = b.hex_resource[h]
            for v in T.hex_vertices[h]:
                o = self.node_owner[v]
                if o != -1:
                    owed[o][r] += self.node_level[v]
        for r in range(5):
            tot = sum(owed[q][r] for q in range(self.n))
            if not tot:
                continue
            gets = [q for q in range(self.n) if owed[q][r]]
            if tot <= self.bank[r]:
                for q in gets:
                    self.hand[q][r] += owed[q][r]
                self.bank[r] -= tot
            elif len(gets) == 1:
                self.hand[gets[0]][r] += self.bank[r]
                self.bank[r] = 0

    def longest_road(self, p: int) -> int:
        eo, vo = self.edge_owner, self.node_owner
        mine = [e for e in range(NUM_EDGES) if eo[e] == p]
        best, seen = 0, set()

        def dfs(v: int, n: int) -> None:
            nonlocal best
            best = max(best, n)
            if n and vo[v] not in (-1, p):
                return
            for e in T.vertex_edges[v]:
                if eo[e] == p and e not in seen:
                    seen.add(e)
                    a, b = T.edge_vertices[e]
                    dfs(b if a == v else a, n + 1)
                    seen.discard(e)

        for v in {v for e in mine for v in T.edge_vertices[e]}:
            dfs(v, 0)
        return best

    def _update_road(self) -> None:
        ls = [self.longest_road(q) for q in range(self.n)]
        self.road_len = ls
        top = max(ls)
        if top < 5:
            self.lr = -1
        elif self.lr == -1 or ls[self.lr] < top:
            lead = [q for q in range(self.n) if ls[q] == top]
            self.lr = lead[0] if len(lead) == 1 else (-1 if self.lr == -1 or ls[self.lr] < top else self.lr)

    def _update_army(self) -> None:
        p, k = self.cur, self.played[self.cur][KNIGHT]
        if k >= 3 and (self.la == -1 or k > self.played[self.la][KNIGHT]):
            self.la = p

    # ---- outcome -----------------------------------------------------------------------------------------------
    def result(self) -> list[float]:
        """Each seat's share of the win: 1 for the winner; an unfinished game is split by VP lead."""
        if self.winner >= 0:
            return [float(q == self.winner) for q in range(self.n)]
        vp = [self.total_vp(q) for q in range(self.n)]
        top = [q for q in range(self.n) if vp[q] == max(vp)]
        return [1.0 / len(top) if q in top else 0.0 for q in range(self.n)]
