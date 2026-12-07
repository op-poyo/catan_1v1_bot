"""Heuristic bot driven by exact card counting (see :mod:`.tracking`)."""

from __future__ import annotations

from ..board import TOPOLOGY as T
from ..constants import CITY_COST, SETTLEMENT_COST, can_afford, pips
from ..game import Action, GameState
from ..game import ActionType as A
from .analysis import choose_target
from .heuristic import HeuristicBot
from .tracking import ResourceTracker


class TrackerBot(HeuristicBot):
    """Plays like :class:`HeuristicBot` but reads the opponent only through a tracker.

    On top of the tracked hand it uses what the hand reveals: it robs the
    resources the opponent is short of, offers trades the opponent actually
    wants, and counts unseen dev cards to estimate hidden victory points.
    """

    name = "tracker"
    observes = True

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.tracker: ResourceTracker | None = None

    def new_game(self, state: GameState, seat: int) -> None:
        self.tracker = ResourceTracker(state, seat)

    def observe(self, before: GameState, action: Action, after: GameState) -> None:
        if self.tracker is not None:
            self.tracker.observe(before, action, after)

    def decide(self, state: GameState) -> Action:
        return super().decide(self._view(state))

    def _view(self, state: GameState) -> GameState:
        """The state as this bot knows it: the opponent's hand comes from the tracker."""
        if self.tracker is None:
            return state  # not hooked up to observe; the hand is publicly derivable anyway
        view = state.copy()
        view.players[1 - self.tracker.me].hand = self.tracker.opp_hand()
        return view

    def _opp_vp(self, state: GameState, p: int) -> float:
        if self.tracker is None:
            return state.visible_vp(1 - p)
        return self.tracker.opp_expected_vp(state)

    def _opp_needs(self, state: GameState, p: int) -> list:
        """Resources the opponent is missing for the build it is most likely saving for."""
        o = 1 - p
        target = choose_target(state, o, w=self.w)
        if target is None:
            return [0] * 5
        h = state.players[o].hand
        return [max(0, target[2][r] - h[r]) for r in range(5)]

    # -------------------------------------------------------------- robber
    def robber_hex(self, state: GameState, p: int) -> int:
        b = state.board
        need = self._opp_needs(state, p)
        opp_cards = sum(state.players[1 - p].hand)

        def value(h):
            r = b.hex_resource[h]
            pp = pips(b.hex_number[h])
            s = 0.0
            for v in T.hex_vertices[h]:
                o = state.vertex_owner[v]
                if o == -1 or r < 0:
                    continue
                w = pp * state.vertex_level[v] * self.w.res[r]
                if o == p:
                    s -= self.w.robber_self_penalty * w
                else:
                    s += w * (1.0 + 0.5 * min(need[r], 2))
                    if opp_cards:
                        s += 0.5
            return s

        return max(state.robber_hexes(), key=value)

    # -------------------------------------------------------------- trades
    def suggest_trade(self, state: GameState, p: int, target=None):
        prop = super().suggest_trade(state, p, target)
        if prop is None:
            return None
        give, get = prop.value
        give_r = next(r for r in range(5) if give[r])
        need = self._opp_needs(state, p)
        h = state.players[p].hand
        cost = (target or choose_target(state, p, w=self.w) or (None, None, (0,) * 5))[2]
        want = next(r for r in range(5) if get[r])
        # Offer something the opponent is short of: they are more likely to take it.
        better = [g for g in range(5) if need[g] and g != want and h[g] - cost[g] >= give[give_r]]
        if better and not need[give_r]:
            new = [0] * 5
            new[max(better, key=lambda g: need[g])] = give[give_r]
            act = Action(A.PROPOSE_TRADE, (tuple(new), get))
            if state.is_legal(act):
                return act
        return prop

    def should_accept(self, state: GameState, p: int) -> bool:
        give, get = state.pending_trade
        o = 1 - p
        if self._opp_vp(state, p) >= state.rules.vp_to_win - 2.5:
            op_after = [state.players[o].hand[r] - give[r] + get[r] for r in range(5)]
            if can_afford(op_after, SETTLEMENT_COST) or can_afford(op_after, CITY_COST):
                return False
        return super().should_accept(state, p)
