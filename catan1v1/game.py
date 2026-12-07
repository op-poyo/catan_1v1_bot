"""Game state, legal move generation and state transitions for 2-player Catan."""

from __future__ import annotations

import random
from enum import IntEnum
from typing import NamedTuple

from .board import NUM_EDGES, NUM_HEXES, NUM_VERTICES, TOPOLOGY, Board
from .constants import (
    CITY_COST,
    DESERT,
    DEV_COST,
    GENERIC_PORT,
    ROAD_COST,
    SETTLEMENT_COST,
    DevCard,
    can_afford,
)
from .rules import COLONIST_1V1, Rules

T = TOPOLOGY
NUM_PLAYERS = 2


class Phase(IntEnum):
    SETUP_SETTLEMENT = 0
    SETUP_ROAD = 1
    PRE_ROLL = 2
    DISCARD = 3
    MOVE_ROBBER = 4
    MAIN = 5
    ROAD_BUILDING = 6
    DECIDE_TRADE = 7
    GAME_OVER = 8


class ActionType(IntEnum):
    PLACE_SETTLEMENT = 0
    PLACE_ROAD = 1
    BUILD_CITY = 2
    BUY_DEV = 3
    PLAY_KNIGHT = 4
    PLAY_ROAD_BUILDING = 5
    PLAY_YEAR_OF_PLENTY = 6
    PLAY_MONOPOLY = 7
    ROLL = 8
    DISCARD = 9
    MOVE_ROBBER = 10
    BANK_TRADE = 11
    PROPOSE_TRADE = 12
    ACCEPT_TRADE = 13
    REJECT_TRADE = 14
    END_TURN = 15


def _tupleize(x):
    if isinstance(x, list):
        return tuple(_tupleize(i) for i in x)
    return x


def _ints_or_none(x) -> bool:
    if x is None:
        return True
    if isinstance(x, tuple):
        return all(_ints_or_none(i) and i is not None for i in x)
    return isinstance(x, int) and not isinstance(x, bool)


class Action(NamedTuple):
    """A move. ``value`` depends on ``kind``:

    PLACE_SETTLEMENT/BUILD_CITY: vertex id; PLACE_ROAD: edge id; MOVE_ROBBER: hex id;
    DISCARD/PLAY_MONOPOLY: resource; PLAY_YEAR_OF_PLENTY: (res, res);
    BANK_TRADE: (give_resource, get_resource);
    PROPOSE_TRADE: (give_counts[5], get_counts[5]) from the proposer's view.
    """

    kind: ActionType
    value: object = None

    def to_json(self) -> dict:
        v = self.value
        if isinstance(v, tuple):
            v = [list(i) if isinstance(i, tuple) else i for i in v]
        return {"kind": self.kind.name, "value": v}

    @staticmethod
    def from_json(d: dict) -> Action:
        value = _tupleize(d.get("value"))
        if not _ints_or_none(value):
            raise TypeError("action values must be integers")
        return Action(ActionType[d["kind"]], value)


class Player:
    __slots__ = (
        "hand",
        "dev",
        "dev_new",
        "knights",
        "roads_left",
        "settlements_left",
        "cities_left",
        "road_length",
    )

    def __init__(self, rules: Rules | None = None) -> None:
        if rules is None:
            return
        self.hand = [0] * 5
        self.dev = [0] * 5  # unplayed dev cards (including ones bought this turn)
        self.dev_new = [0] * 5  # bought this turn (can't be played yet)
        self.knights = 0
        self.roads_left = rules.max_roads
        self.settlements_left = rules.max_settlements
        self.cities_left = rules.max_cities
        self.road_length = 0

    def copy(self) -> Player:
        p = Player()
        p.hand = self.hand[:]
        p.dev = self.dev[:]
        p.dev_new = self.dev_new[:]
        p.knights = self.knights
        p.roads_left = self.roads_left
        p.settlements_left = self.settlements_left
        p.cities_left = self.cities_left
        p.road_length = self.road_length
        return p


class IllegalAction(ValueError):
    pass


class GameState:
    def __init__(self, rules: Rules | None = None, seed: int | None = None, board: Board | None = None):
        self.rules = rules or COLONIST_1V1
        r = self.rules
        self.rng = random.Random(seed)
        self.board = board if board is not None else Board.generate(self.rng, r.separate_red_numbers)
        self.players = [Player(r) for _ in range(NUM_PLAYERS)]
        self.bank = [r.bank_size] * 5
        self.vertex_owner = [-1] * NUM_VERTICES
        self.vertex_level = [0] * NUM_VERTICES  # 1 settlement, 2 city
        self.edge_owner = [-1] * NUM_EDGES
        self.robber = self.board.desert
        self.dev_deck = [c for c, n in enumerate(r.dev_deck) for _ in range(n)]
        self.rng.shuffle(self.dev_deck)
        self.dice_deck: list = []
        self.phase = Phase.SETUP_SETTLEMENT
        self.setup_order = (0, 1, 1, 0)
        self.setup_index = 0
        self.current = 0
        self.turn = 0
        self.dev_played = False
        self.trades_proposed = 0
        self.pending_trade = None
        self.free_roads = 0
        self.return_phase = Phase.MAIN
        self.discard_pending = [0] * NUM_PLAYERS
        self.longest_road_holder = -1
        self.largest_army_holder = -1
        self.winner: int | None = None
        self.last_roll = None
        self.last_steal = None  # (thief, victim, resource)
        self.last_setup_vertex = -1

    # ------------------------------------------------------------------ copy
    def copy(self) -> GameState:
        s = GameState.__new__(GameState)
        s.__dict__.update(self.__dict__)
        s.rng = random.Random()
        s.rng.setstate(self.rng.getstate())
        s.players = [p.copy() for p in self.players]
        s.bank = self.bank[:]
        s.vertex_owner = self.vertex_owner[:]
        s.vertex_level = self.vertex_level[:]
        s.edge_owner = self.edge_owner[:]
        s.dev_deck = self.dev_deck[:]
        s.dice_deck = self.dice_deck[:]
        s.discard_pending = self.discard_pending[:]
        return s

    def determinize(self, perspective: int, rng: random.Random) -> GameState:
        """Copy with hidden information (opponent dev cards, deck orders) resampled."""
        s = self.copy()
        s.rng = random.Random(rng.random())
        for o in range(NUM_PLAYERS):
            if o == perspective:
                continue
            op = s.players[o]
            n_hidden = sum(op.dev)
            n_new = sum(op.dev_new)
            pool = s.dev_deck + [c for c in range(5) for _ in range(op.dev[c])]
            rng.shuffle(pool)
            op.dev = [0] * 5
            op.dev_new = [0] * 5
            for i in range(n_hidden):
                c = pool.pop()
                op.dev[c] += 1
                if i < n_new:
                    op.dev_new[c] += 1
            s.dev_deck = pool
        rng.shuffle(s.dice_deck)
        return s

    # --------------------------------------------------------------- queries
    @property
    def is_over(self) -> bool:
        return self.phase == Phase.GAME_OVER

    def decider(self) -> int:
        """The player who must act next."""
        if self.phase == Phase.DISCARD:
            for i in range(NUM_PLAYERS):
                p = (self.current + i) % NUM_PLAYERS
                if self.discard_pending[p] > 0:
                    return p
        if self.phase == Phase.DECIDE_TRADE:
            return 1 - self.current
        return self.current

    def visible_vp(self, p: int) -> int:
        pl = self.players[p]
        r = self.rules
        vp = (r.max_settlements - pl.settlements_left) + 2 * (r.max_cities - pl.cities_left)
        if self.longest_road_holder == p:
            vp += 2
        if self.largest_army_holder == p:
            vp += 2
        return vp

    def victory_points(self, p: int) -> int:
        return self.visible_vp(p) + self.players[p].dev[DevCard.VICTORY_POINT]

    def trade_ratios(self, p: int) -> list:
        ratios = [4] * 5
        vp = self.board.vertex_port
        for e, ptype in self.board.port_edges:
            for v in T.edge_vertices[e]:
                if self.vertex_owner[v] == p:
                    if ptype == GENERIC_PORT:
                        ratios = [min(x, 3) for x in ratios]
                    else:
                        ratios[ptype] = 2
        del vp
        return ratios

    def _vertex_free(self, v: int) -> bool:
        vo = self.vertex_owner
        if vo[v] != -1:
            return False
        for n in T.vertex_neighbors[v]:
            if vo[n] != -1:
                return False
        return True

    def settlement_spots(self, p: int, setup: bool = False) -> list:
        eo = self.edge_owner
        out = []
        for v in range(NUM_VERTICES):
            if not self._vertex_free(v):
                continue
            if not setup and not any(eo[e] == p for e in T.vertex_edges[v]):
                continue
            out.append(v)
        return out

    def road_spots(self, p: int) -> list:
        eo, vo = self.edge_owner, self.vertex_owner
        out = []
        for e in range(NUM_EDGES):
            if eo[e] != -1:
                continue
            for v in T.edge_vertices[e]:
                if vo[v] == p:
                    out.append(e)
                    break
                if vo[v] == -1 and any(eo[e2] == p for e2 in T.vertex_edges[v] if e2 != e):
                    out.append(e)
                    break
        return out

    def city_spots(self, p: int) -> list:
        return [v for v in range(NUM_VERTICES) if self.vertex_owner[v] == p and self.vertex_level[v] == 1]

    def robber_hexes(self) -> list:
        p = self.current
        r = self.rules
        out = []
        for h in range(NUM_HEXES):
            if h == self.robber:
                continue
            if r.friendly_robber:
                blocked = False
                for v in T.hex_vertices[h]:
                    o = self.vertex_owner[v]
                    if o != -1 and o != p and self.visible_vp(o) <= r.friendly_robber_max_vp:
                        blocked = True
                        break
                if blocked:
                    continue
            out.append(h)
        if not out:
            out = [h for h in range(NUM_HEXES) if h != self.robber]
        return out

    def _dev_plays(self) -> list:
        if self.dev_played:
            return []
        pl = self.players[self.current]
        acts = []

        def playable(c):
            return pl.dev[c] - pl.dev_new[c] > 0

        if playable(DevCard.KNIGHT):
            acts.append(Action(ActionType.PLAY_KNIGHT))
        if playable(DevCard.ROAD_BUILDING) and pl.roads_left > 0 and self.road_spots(self.current):
            acts.append(Action(ActionType.PLAY_ROAD_BUILDING))
        if playable(DevCard.YEAR_OF_PLENTY):
            for a in range(5):
                for b in range(a, 5):
                    need = 2 if a == b else 1
                    if self.bank[a] >= need and self.bank[b] >= need:
                        acts.append(Action(ActionType.PLAY_YEAR_OF_PLENTY, (a, b)))
        if playable(DevCard.MONOPOLY):
            acts.extend(Action(ActionType.PLAY_MONOPOLY, r) for r in range(5))
        return acts

    def trade_proposals(self) -> list:
        """Enumerated 1:1, 2:1 and 1:2 offers (the full space is only checked by is_legal)."""
        p = self.current
        h = self.players[p].hand
        oh = self.players[1 - p].hand
        acts = []
        for g in range(5):
            if h[g] == 0:
                continue
            for t in range(5):
                if t == g or oh[t] == 0:
                    continue
                for ng, nt in ((1, 1), (2, 1), (1, 2)):
                    if h[g] >= ng and oh[t] >= nt:
                        give = [0] * 5
                        get = [0] * 5
                        give[g] = ng
                        get[t] = nt
                        acts.append(Action(ActionType.PROPOSE_TRADE, (tuple(give), tuple(get))))
        return acts

    def legal_actions(self) -> list:
        ph = self.phase
        p = self.current
        if ph == Phase.GAME_OVER:
            return []
        if ph == Phase.SETUP_SETTLEMENT:
            return [Action(ActionType.PLACE_SETTLEMENT, v) for v in self.settlement_spots(p, setup=True)]
        if ph == Phase.SETUP_ROAD:
            return [
                Action(ActionType.PLACE_ROAD, e)
                for e in T.vertex_edges[self.last_setup_vertex]
                if self.edge_owner[e] == -1
            ]
        if ph == Phase.PRE_ROLL:
            return [Action(ActionType.ROLL)] + self._dev_plays()
        if ph == Phase.DISCARD:
            d = self.decider()
            return [Action(ActionType.DISCARD, r) for r in range(5) if self.players[d].hand[r] > 0]
        if ph == Phase.MOVE_ROBBER:
            return [Action(ActionType.MOVE_ROBBER, h) for h in self.robber_hexes()]
        if ph == Phase.ROAD_BUILDING:
            return [Action(ActionType.PLACE_ROAD, e) for e in self.road_spots(p)]
        if ph == Phase.DECIDE_TRADE:
            acts = [Action(ActionType.REJECT_TRADE)]
            give, get = self.pending_trade
            if can_afford(self.players[1 - p].hand, get):
                acts.insert(0, Action(ActionType.ACCEPT_TRADE))
            return acts
        # MAIN
        pl = self.players[p]
        h = pl.hand
        acts = []
        if pl.roads_left > 0 and can_afford(h, ROAD_COST):
            acts.extend(Action(ActionType.PLACE_ROAD, e) for e in self.road_spots(p))
        if pl.settlements_left > 0 and can_afford(h, SETTLEMENT_COST):
            acts.extend(Action(ActionType.PLACE_SETTLEMENT, v) for v in self.settlement_spots(p))
        if pl.cities_left > 0 and can_afford(h, CITY_COST):
            acts.extend(Action(ActionType.BUILD_CITY, v) for v in self.city_spots(p))
        if self.dev_deck and can_afford(h, DEV_COST):
            acts.append(Action(ActionType.BUY_DEV))
        acts.extend(self._dev_plays())
        ratios = self.trade_ratios(p)
        for g in range(5):
            if h[g] >= ratios[g]:
                for t in range(5):
                    if t != g and self.bank[t] > 0:
                        acts.append(Action(ActionType.BANK_TRADE, (g, t)))
        if self.rules.player_trades and self.trades_proposed < self.rules.max_trade_proposals_per_turn:
            acts.extend(self.trade_proposals())
        acts.append(Action(ActionType.END_TURN))
        return acts

    def is_legal(self, action: Action) -> bool:
        if action.kind == ActionType.PROPOSE_TRADE:
            return self._valid_proposal(action.value)
        return action in self.legal_actions()

    def _valid_proposal(self, value) -> bool:
        if self.phase != Phase.MAIN or not self.rules.player_trades:
            return False
        if self.trades_proposed >= self.rules.max_trade_proposals_per_turn:
            return False
        try:
            give, get = value
            give, get = tuple(int(x) for x in give), tuple(int(x) for x in get)
        except (TypeError, ValueError):
            return False
        if len(give) != 5 or len(get) != 5 or min(give) < 0 or min(get) < 0:
            return False
        if sum(give) == 0 or sum(get) == 0:
            return False
        if any(g and t for g, t in zip(give, get)):
            return False
        return can_afford(self.players[self.current].hand, give)

    # ----------------------------------------------------------- transitions
    def apply(self, action: Action, validate: bool = True) -> None:
        if validate and not self.is_legal(action):
            raise IllegalAction(f"illegal action {action} in phase {self.phase.name}")
        k = action.kind
        v = action.value
        p = self.current
        pl = self.players[p]
        A = ActionType
        if k == A.PLACE_SETTLEMENT:
            if self.phase == Phase.SETUP_SETTLEMENT:
                self._place_settlement(p, v)
                self.last_setup_vertex = v
                if self.setup_index >= NUM_PLAYERS:
                    for hx in T.vertex_hexes[v]:
                        r = self.board.hex_resource[hx]
                        if r != DESERT and self.bank[r] > 0:
                            pl.hand[r] += 1
                            self.bank[r] -= 1
                self.phase = Phase.SETUP_ROAD
            else:
                self._pay(pl, SETTLEMENT_COST)
                self._place_settlement(p, v)
                self._update_longest_road()
        elif k == A.PLACE_ROAD:
            if self.phase == Phase.SETUP_ROAD:
                self._place_road(p, v)
                self._update_longest_road()
                self.setup_index += 1
                if self.setup_index >= len(self.setup_order):
                    self.current = 0
                    self.turn = 1
                    self.phase = Phase.PRE_ROLL
                else:
                    self.current = self.setup_order[self.setup_index]
                    self.phase = Phase.SETUP_SETTLEMENT
            elif self.phase == Phase.ROAD_BUILDING:
                self._place_road(p, v)
                self.free_roads -= 1
                self._update_longest_road()
                if self.free_roads <= 0 or pl.roads_left == 0 or not self.road_spots(p):
                    self.phase = self.return_phase
            else:
                self._pay(pl, ROAD_COST)
                self._place_road(p, v)
                self._update_longest_road()
        elif k == A.BUILD_CITY:
            self._pay(pl, CITY_COST)
            self.vertex_level[v] = 2
            pl.settlements_left += 1
            pl.cities_left -= 1
        elif k == A.BUY_DEV:
            self._pay(pl, DEV_COST)
            c = self.dev_deck.pop()
            pl.dev[c] += 1
            pl.dev_new[c] += 1
        elif k == A.PLAY_KNIGHT:
            pl.dev[DevCard.KNIGHT] -= 1
            pl.knights += 1
            self.dev_played = True
            self._update_largest_army()
            self.return_phase = self.phase
            self.phase = Phase.MOVE_ROBBER
        elif k == A.PLAY_ROAD_BUILDING:
            pl.dev[DevCard.ROAD_BUILDING] -= 1
            self.dev_played = True
            self.free_roads = min(2, pl.roads_left)
            self.return_phase = self.phase
            self.phase = Phase.ROAD_BUILDING
        elif k == A.PLAY_YEAR_OF_PLENTY:
            pl.dev[DevCard.YEAR_OF_PLENTY] -= 1
            self.dev_played = True
            for r in v:
                pl.hand[r] += 1
                self.bank[r] -= 1
        elif k == A.PLAY_MONOPOLY:
            pl.dev[DevCard.MONOPOLY] -= 1
            self.dev_played = True
            for o in range(NUM_PLAYERS):
                if o != p:
                    pl.hand[v] += self.players[o].hand[v]
                    self.players[o].hand[v] = 0
        elif k == A.ROLL:
            d = self._roll_dice()
            self.last_roll = d
            total = d[0] + d[1]
            if total == 7:
                lim = self.rules.discard_limit
                for o in range(NUM_PLAYERS):
                    n = sum(self.players[o].hand)
                    self.discard_pending[o] = n // 2 if n > lim else 0
                self.return_phase = Phase.MAIN
                self.phase = Phase.DISCARD if any(self.discard_pending) else Phase.MOVE_ROBBER
            else:
                self._produce(total)
                self.phase = Phase.MAIN
        elif k == A.DISCARD:
            d = self.decider()
            self.players[d].hand[v] -= 1
            self.bank[v] += 1
            self.discard_pending[d] -= 1
            if not any(self.discard_pending):
                self.phase = Phase.MOVE_ROBBER
        elif k == A.MOVE_ROBBER:
            self.robber = v
            self.last_steal = None
            victims = sorted(
                {
                    self.vertex_owner[x]
                    for x in T.hex_vertices[v]
                    if self.vertex_owner[x] not in (-1, p) and sum(self.players[self.vertex_owner[x]].hand) > 0
                }
            )
            if victims:
                victim = victims[0] if len(victims) == 1 else self.rng.choice(victims)
                vh = self.players[victim].hand
                pick = self.rng.randrange(sum(vh))
                for r in range(5):
                    if pick < vh[r]:
                        break
                    pick -= vh[r]
                vh[r] -= 1
                pl.hand[r] += 1
                self.last_steal = (p, victim, r)
            self.phase = self.return_phase
        elif k == A.BANK_TRADE:
            g, t = v
            ratio = self.trade_ratios(p)[g]
            pl.hand[g] -= ratio
            self.bank[g] += ratio
            pl.hand[t] += 1
            self.bank[t] -= 1
        elif k == A.PROPOSE_TRADE:
            give, get = v
            self.pending_trade = (tuple(int(x) for x in give), tuple(int(x) for x in get))
            self.trades_proposed += 1
            self.phase = Phase.DECIDE_TRADE
        elif k == A.ACCEPT_TRADE:
            give, get = self.pending_trade
            other = self.players[1 - p]
            for r in range(5):
                pl.hand[r] += get[r] - give[r]
                other.hand[r] += give[r] - get[r]
            self.pending_trade = None
            self.phase = Phase.MAIN
        elif k == A.REJECT_TRADE:
            self.pending_trade = None
            self.phase = Phase.MAIN
        elif k == A.END_TURN:
            pl.dev_new = [0] * 5
            self.current = (p + 1) % NUM_PLAYERS
            self.turn += 1
            self.dev_played = False
            self.trades_proposed = 0
            self.phase = Phase.PRE_ROLL
            if self.turn > self.rules.max_turns:
                self.phase = Phase.GAME_OVER
                return
        else:  # pragma: no cover
            raise IllegalAction(f"unknown action {action}")
        if self.phase not in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD, Phase.GAME_OVER):
            if self.victory_points(self.current) >= self.rules.vp_to_win:
                self.winner = self.current
                self.phase = Phase.GAME_OVER

    # --------------------------------------------------------------- helpers
    def _pay(self, pl: Player, cost) -> None:
        for r in range(5):
            pl.hand[r] -= cost[r]
            self.bank[r] += cost[r]

    def _place_settlement(self, p: int, v: int) -> None:
        self.vertex_owner[v] = p
        self.vertex_level[v] = 1
        self.players[p].settlements_left -= 1

    def _place_road(self, p: int, e: int) -> None:
        self.edge_owner[e] = p
        self.players[p].roads_left -= 1

    def _roll_dice(self):
        if self.rules.balanced_dice:
            if len(self.dice_deck) <= self.rules.balanced_dice_reshuffle_at:
                self.dice_deck = [(a, b) for a in range(1, 7) for b in range(1, 7)]
                self.rng.shuffle(self.dice_deck)
            return self.dice_deck.pop()
        return (self.rng.randint(1, 6), self.rng.randint(1, 6))

    def _produce(self, number: int) -> None:
        owed = [[0] * 5 for _ in range(NUM_PLAYERS)]
        b = self.board
        for h in range(NUM_HEXES):
            if b.hex_number[h] != number or h == self.robber:
                continue
            r = b.hex_resource[h]
            for v in T.hex_vertices[h]:
                o = self.vertex_owner[v]
                if o != -1:
                    owed[o][r] += self.vertex_level[v]
        for r in range(5):
            total = sum(owed[o][r] for o in range(NUM_PLAYERS))
            if total == 0:
                continue
            receivers = [o for o in range(NUM_PLAYERS) if owed[o][r]]
            if total <= self.bank[r]:
                for o in receivers:
                    self.players[o].hand[r] += owed[o][r]
                self.bank[r] -= total
            elif len(receivers) == 1:
                o = receivers[0]
                self.players[o].hand[r] += self.bank[r]
                self.bank[r] = 0

    def longest_road(self, p: int) -> int:
        eo, vo = self.edge_owner, self.vertex_owner
        my_edges = [e for e in range(NUM_EDGES) if eo[e] == p]
        if not my_edges:
            return 0
        best = 0
        visited = set()

        def dfs(v, length):
            nonlocal best
            if length > best:
                best = length
            if length > 0 and vo[v] != -1 and vo[v] != p:
                return
            for e in T.vertex_edges[v]:
                if eo[e] == p and e not in visited:
                    a, b = T.edge_vertices[e]
                    visited.add(e)
                    dfs(b if a == v else a, length + 1)
                    visited.discard(e)

        starts = {v for e in my_edges for v in T.edge_vertices[e]}
        for v in starts:
            dfs(v, 0)
        return best

    def _update_longest_road(self) -> None:
        lengths = [self.longest_road(o) for o in range(NUM_PLAYERS)]
        for o in range(NUM_PLAYERS):
            self.players[o].road_length = lengths[o]
        best = max(lengths)
        holder = self.longest_road_holder
        if best < self.rules.longest_road_min:
            self.longest_road_holder = -1
        elif holder != -1 and lengths[holder] == best:
            pass
        else:
            leaders = [o for o in range(NUM_PLAYERS) if lengths[o] == best]
            self.longest_road_holder = leaders[0] if len(leaders) == 1 else -1

    def _update_largest_army(self) -> None:
        p = self.current
        k = self.players[p].knights
        holder = self.largest_army_holder
        if k >= self.rules.largest_army_min and (holder == -1 or k > self.players[holder].knights):
            self.largest_army_holder = p
