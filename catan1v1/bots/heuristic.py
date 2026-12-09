"""Rule-based bot: greedy builds toward a target, sensible robber/discard/trade play."""

from __future__ import annotations

from ..board import TOPOLOGY as T
from ..constants import (
    CITY_COST,
    DEV_COST,
    ROAD_COST,
    SETTLEMENT_COST,
    DevCard,
    can_afford,
    missing_cards,
)
from ..game import Action, GameState, Phase
from ..game import ActionType as A
from .analysis import (
    DEFAULT_WEIGHTS,
    Weights,
    best_road,
    build_options,
    choose_target,
    hand_utility,
    production,
    vertex_value,
)
from .base import Bot

_BUILD_ACTION = {"settlement": A.PLACE_SETTLEMENT, "city": A.BUILD_CITY, "road": A.PLACE_ROAD, "dev": A.BUY_DEV}


class HeuristicBot(Bot):
    name = "heuristic"

    def __init__(
        self,
        allow_trades: bool = True,
        max_proposals: int = 2,
        accept_margin: float = 0.3,
        weights: Weights = DEFAULT_WEIGHTS,
    ) -> None:
        self.w = weights
        self.allow_trades = allow_trades
        self.max_proposals = max_proposals
        self.accept_margin = accept_margin

    # ------------------------------------------------------------------ api
    def decide(self, state: GameState) -> Action:
        ph = state.phase
        p = state.decider()
        if ph == Phase.SETUP_SETTLEMENT:
            prod = production(state, p, ignore_robber=True)
            spots = state.settlement_spots(p, setup=True)
            owned = sum(1 for x in state.vertex_owner if x == p)

            if owned or self.w.pair_planning <= 0:
                return Action(A.PLACE_SETTLEMENT, max(spots, key=lambda v: vertex_value(state, v, prod, self.w)))
            # First pick: find the best pair (each member scored with the other's
            # production in place), then play the stronger member now.
            best_pair, bij = -1e18, (spots[0], spots[min(1, len(spots) - 1)])
            for i, v1 in enumerate(spots):
                for v2 in spots[i + 1 :]:
                    if T.vertex_distance[v1][v2] < 2:
                        continue
                    prod1 = [prod[r] + state.board.vertex_pips[v1][r] for r in range(5)]
                    prod2 = [prod[r] + state.board.vertex_pips[v2][r] for r in range(5)]
                    x = vertex_value(state, v1, prod2, self.w) + vertex_value(state, v2, prod1, self.w)
                    if x > best_pair:
                        best_pair, bij = x, (v1, v2)
            play = max(bij, key=lambda v: vertex_value(state, v, prod, self.w))
            return Action(A.PLACE_SETTLEMENT, play)
        if ph == Phase.SETUP_ROAD:
            edges = [e for e in T.vertex_edges[state.last_setup_vertex] if state.edge_owner[e] == -1]
            return Action(A.PLACE_ROAD, best_road(state, p, edges, w=self.w))
        if ph == Phase.PRE_ROLL:
            knight = self._knight(state, p, pre_roll=True)
            return knight or Action(A.ROLL)
        if ph == Phase.DISCARD:
            return Action(A.DISCARD, self._discard_choice(state, p))
        if ph == Phase.MOVE_ROBBER:
            return Action(A.MOVE_ROBBER, self.robber_hex(state, p))
        if ph == Phase.ROAD_BUILDING:
            return Action(A.PLACE_ROAD, best_road(state, p, state.road_spots(p), w=self.w))
        if ph == Phase.DECIDE_TRADE:
            return Action(A.ACCEPT_TRADE) if self.should_accept(state, p) else Action(A.REJECT_TRADE)
        return self._main(state, p)

    # ----------------------------------------------------------------- main
    def _main(self, state: GameState, p: int) -> Action:
        pl = state.players[p]
        h = pl.hand
        target = choose_target(state, p, w=self.w)
        legal = set(state.legal_actions())

        if target is not None:
            act = self._build_action(target)
            if act in legal:
                return act

        dev = self._dev_play(state, p, target)
        if dev is not None and dev in legal:
            return dev

        if target is not None:
            trade = self._bank_trade(state, p, target[2])
            if trade is not None and trade in legal:
                return trade
            if self.allow_trades:
                prop = self.suggest_trade(state, p, target)
                if prop is not None:
                    return prop

        if sum(h) > state.rules.discard_limit:
            for act in self._spend_anything(state, p):
                if act in legal:
                    return act

        buy = Action(A.BUY_DEV)
        if buy in legal:
            after = [h[r] - DEV_COST[r] for r in range(5)]
            if target is None or missing_cards(after, target[2]) <= missing_cards(h, target[2]):
                return buy
        return Action(A.END_TURN)

    @staticmethod
    def _build_action(target) -> Action:
        _, name, _, arg = target
        kind = _BUILD_ACTION[name]
        return Action(kind) if kind == A.BUY_DEV else Action(kind, arg)

    def _spend_anything(self, state: GameState, p: int):
        h = state.players[p].hand
        prod = production(state, p, ignore_robber=True)
        if can_afford(h, CITY_COST):
            for v in state.city_spots(p):
                yield Action(A.BUILD_CITY, v)
        if can_afford(h, SETTLEMENT_COST):
            for v in state.settlement_spots(p):
                yield Action(A.PLACE_SETTLEMENT, v)
        if can_afford(h, DEV_COST):
            yield Action(A.BUY_DEV)
        if can_afford(h, ROAD_COST):
            e = best_road(state, p, state.road_spots(p), prod, self.w)
            if e is not None:
                yield Action(A.PLACE_ROAD, e)

    def _bank_trade(self, state: GameState, p: int, cost):
        h = state.players[p].hand
        ratios = state.trade_ratios(p)
        needs = [r for r in range(5) if h[r] < cost[r] and state.bank[r] > 0]
        if not needs:
            return None
        want = max(needs, key=lambda r: cost[r] - h[r])
        givers = [g for g in range(5) if g != want and h[g] - cost[g] >= ratios[g]]
        if not givers:
            return None
        give = max(givers, key=lambda g: (h[g] - cost[g]) - ratios[g])
        return Action(A.BANK_TRADE, (give, want))

    # ---------------------------------------------------------- dev cards
    def _knight(self, state: GameState, p: int, pre_roll: bool = False):
        pl = state.players[p]
        if state.dev_played or pl.dev[DevCard.KNIGHT] - pl.dev_new[DevCard.KNIGHT] <= 0:
            return None
        robbed = any(state.vertex_owner[v] == p for v in T.hex_vertices[state.robber])
        if pre_roll and not robbed and self.w.knight_eager <= 0:
            # Otherwise wait for the main phase so we know our hand after the roll.
            return None
        return Action(A.PLAY_KNIGHT)

    def _dev_play(self, state: GameState, p: int, target):
        if state.dev_played:
            return None
        pl = state.players[p]

        def playable(c):
            return pl.dev[c] - pl.dev_new[c] > 0

        knight = self._knight(state, p)
        if knight is not None:
            return knight
        opp = state.players[1 - p].hand
        if playable(DevCard.MONOPOLY):
            r = max(range(5), key=lambda x: opp[x])
            if opp[r] >= self.w.monopoly_min:
                return Action(A.PLAY_MONOPOLY, r)
        if playable(DevCard.YEAR_OF_PLENTY) and target is not None:
            h = pl.hand
            cost = target[2]
            need = []
            for r in range(5):
                need += [r] * max(0, cost[r] - h[r])
            if len(need) <= 2:
                while len(need) < 2:
                    need.append(max(range(5), key=lambda r: self.w.res[r] * (state.bank[r] > 1)))
                a, b = sorted(need[:2])
                act = Action(A.PLAY_YEAR_OF_PLENTY, (a, b))
                if act in state.legal_actions():
                    return act
        if playable(DevCard.ROAD_BUILDING) and pl.roads_left > 0:
            if target is None or target[1] == "road" or not state.settlement_spots(p):
                if state.road_spots(p):
                    return Action(A.PLAY_ROAD_BUILDING)
        return None

    # -------------------------------------------------------------- robber
    def robber_hex(self, state: GameState, p: int) -> int:
        b = state.board
        from ..constants import pips

        def value(h):
            pp = pips(b.hex_number[h])
            s = 0.0
            for v in T.hex_vertices[h]:
                o = state.vertex_owner[v]
                if o == -1:
                    continue
                w = pp * state.vertex_level[v] * (self.w.res[b.hex_resource[h]] if b.hex_resource[h] >= 0 else 0)
                s += w if o != p else -self.w.robber_self_penalty * w
                if o != p and sum(state.players[o].hand) > 0:
                    s += self.w.robber_steal_bonus
            return s

        return max(state.robber_hexes(), key=value)

    def _discard_choice(self, state: GameState, p: int) -> int:
        h = state.players[p].hand
        target = choose_target(state, p, w=self.w)
        cost = target[2] if target else (0, 0, 0, 0, 0)
        options = [r for r in range(5) if h[r] > 0]
        return max(options, key=lambda r: (h[r] - cost[r], -self.w.res[r]))

    # -------------------------------------------------------------- trades
    def suggest_trade(self, state: GameState, p: int, target=None):
        """A 1v1 trade offer that helps reach ``target``, or None."""
        r = state.rules
        if not r.player_trades or state.phase != Phase.MAIN:
            return None
        if state.trades_proposed >= min(self.max_proposals, r.max_trade_proposals_per_turn):
            return None
        if target is None:
            target = choose_target(state, p, w=self.w)
            if target is None:
                return None
        h = state.players[p].hand
        opp = state.players[1 - p].hand
        cost = target[2]
        wants = [x for x in range(5) if h[x] < cost[x] and opp[x] > 0]
        if not wants:
            return None
        want = max(wants, key=lambda x: cost[x] - h[x])
        spare = [g for g in range(5) if g != want and h[g] - cost[g] >= 1]
        if not spare:
            return None
        give_r = max(spare, key=lambda g: (h[g] - cost[g], -self.w.res[g]))
        n_give = 1 if state.trades_proposed == 0 else min(2, h[give_r] - cost[give_r])
        give = [0] * 5
        get = [0] * 5
        give[give_r] = n_give
        get[want] = 1
        act = Action(A.PROPOSE_TRADE, (tuple(give), tuple(get)))
        return act if state.is_legal(act) else None

    def trade_gain(self, state: GameState, p: int, receive, send) -> float:
        """Net value for ``p`` of receiving ``receive`` and sending ``send`` vs the opponent."""
        o = 1 - p
        me = state.players[p].hand
        op = state.players[o].hand
        me_after = [me[r] + receive[r] - send[r] for r in range(5)]
        op_after = [op[r] - receive[r] + send[r] for r in range(5)]
        mine_opts, their_opts = build_options(state, p, self.w), build_options(state, o, self.w)
        w = self.w
        mine = hand_utility(state, p, me_after, w, mine_opts) - hand_utility(state, p, me, w, mine_opts)
        theirs = hand_utility(state, o, op_after, w, their_opts) - hand_utility(state, o, op, w, their_opts)
        return mine - theirs

    def should_accept(self, state: GameState, p: int) -> bool:
        give, get = state.pending_trade  # proposer gives ``give`` and receives ``get``
        if not can_afford(state.players[p].hand, get):
            return False
        o = 1 - p
        if state.visible_vp(o) >= state.rules.vp_to_win - 2:
            op_after = [state.players[o].hand[r] - give[r] + get[r] for r in range(5)]
            if can_afford(op_after, SETTLEMENT_COST) or can_afford(op_after, CITY_COST):
                return False
        return self.trade_gain(state, p, give, get) > self.accept_margin
