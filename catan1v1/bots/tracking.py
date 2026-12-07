"""Card counting from public information only.

In 1v1 every resource movement is public: production follows from the dice and
the board, builds/trades/discards/Monopoly/Year of Plenty are announced, and a
robber steal is seen by both players (the thief and the only possible victim).
So both hands can be tracked exactly. The only hidden information left is the
type of each unplayed development card, which is estimated by counting the
cards that are still unseen.
"""

from __future__ import annotations

from ..board import TOPOLOGY as T
from ..constants import CITY_COST, DESERT, DEV_COST, ROAD_COST, SETTLEMENT_COST, DevCard
from ..game import NUM_PLAYERS, Action, GameState, Phase
from ..game import ActionType as A


class ResourceTracker:
    """Follows a game from ``perspective``'s seat using only what that player can see."""

    def __init__(self, state: GameState, perspective: int) -> None:
        self.me = perspective
        self.hands = [[0] * 5 for _ in range(NUM_PLAYERS)]
        self.unseen = list(state.rules.dev_deck)  # dev cards whose type we haven't seen
        self.opp_devs = 0  # opponent's unplayed dev cards (types unknown)
        self.opp_new = 0  # ...of which bought this turn
        self.my_devs = [0] * 5

    # ------------------------------------------------------------ updates
    def observe(self, before: GameState, action: Action, after: GameState) -> None:
        """Update from one applied action. Reads only public fields of ``before``/``after``."""
        k, v = action.kind, action.value
        p = before.current
        h = self.hands[p]

        def pay(cost):
            for r in range(5):
                h[r] -= cost[r]

        if k == A.PLACE_SETTLEMENT:
            if before.phase == Phase.SETUP_SETTLEMENT:
                if before.setup_index >= NUM_PLAYERS:
                    bank = before.bank[:]
                    for hx in T.vertex_hexes[v]:
                        r = before.board.hex_resource[hx]
                        if r != DESERT and bank[r] > 0:
                            h[r] += 1
                            bank[r] -= 1
            else:
                pay(SETTLEMENT_COST)
        elif k == A.PLACE_ROAD:
            if before.phase not in (Phase.SETUP_ROAD, Phase.ROAD_BUILDING):
                pay(ROAD_COST)
        elif k == A.BUILD_CITY:
            pay(CITY_COST)
        elif k == A.BUY_DEV:
            pay(DEV_COST)
            if p == self.me:
                c = _bought_card(before, after, p)
                self.my_devs[c] += 1
                self.unseen[c] -= 1
            else:
                self.opp_devs += 1
                self.opp_new += 1
        elif k in _PLAY:
            c = _PLAY[k]
            if p == self.me:
                self.my_devs[c] -= 1
            else:
                self.opp_devs -= 1
                self.unseen[c] -= 1
            if k == A.PLAY_YEAR_OF_PLENTY:
                for r in v:
                    h[r] += 1
            elif k == A.PLAY_MONOPOLY:
                for o in range(NUM_PLAYERS):
                    if o != p:
                        h[v] += self.hands[o][v]
                        self.hands[o][v] = 0
        elif k == A.ROLL:
            total = sum(after.last_roll)
            if total != 7:
                self._produce(before, total)
        elif k == A.DISCARD:
            self.hands[before.decider()][v] -= 1
        elif k == A.MOVE_ROBBER:
            if after.last_steal is not None:
                thief, victim, r = after.last_steal
                self.hands[victim][r] -= 1
                self.hands[thief][r] += 1
        elif k == A.BANK_TRADE:
            g, t = v
            h[g] -= before.trade_ratios(p)[g]
            h[t] += 1
        elif k == A.ACCEPT_TRADE:
            give, get = before.pending_trade
            o = self.hands[1 - p]
            for r in range(5):
                h[r] += get[r] - give[r]
                o[r] += give[r] - get[r]
        elif k == A.END_TURN and p != self.me:
            self.opp_new = 0

    def _produce(self, s: GameState, number: int) -> None:
        owed = [[0] * 5 for _ in range(NUM_PLAYERS)]
        b = s.board
        for hx in range(len(b.hex_number)):
            if b.hex_number[hx] != number or hx == s.robber:
                continue
            r = b.hex_resource[hx]
            for vx in T.hex_vertices[hx]:
                o = s.vertex_owner[vx]
                if o != -1:
                    owed[o][r] += s.vertex_level[vx]
        for r in range(5):
            total = sum(owed[o][r] for o in range(NUM_PLAYERS))
            if not total:
                continue
            receivers = [o for o in range(NUM_PLAYERS) if owed[o][r]]
            if total <= s.bank[r]:
                for o in receivers:
                    self.hands[o][r] += owed[o][r]
            elif len(receivers) == 1:
                self.hands[receivers[0]][r] += s.bank[r]

    # ------------------------------------------------------------ queries
    def opp_hand(self) -> list:
        return self.hands[1 - self.me][:]

    def opp_dev_expectation(self) -> list:
        """Expected count of each dev-card type in the opponent's unplayed cards."""
        n = sum(self.unseen)
        if not n:
            return [0.0] * 5
        return [self.opp_devs * c / n for c in self.unseen]

    def opp_expected_vp(self, state: GameState) -> float:
        return state.visible_vp(1 - self.me) + self.opp_dev_expectation()[DevCard.VICTORY_POINT]

    def opp_playable_knight_prob(self) -> float:
        """Chance the opponent holds at least one knight it could play now."""
        n = sum(self.unseen)
        old = self.opp_devs - self.opp_new
        if not n or old <= 0:
            return 0.0
        miss = 1.0
        knights = self.unseen[DevCard.KNIGHT]
        for i in range(old):
            if n - i <= 0:
                break
            miss *= max(0, n - knights - i) / (n - i)
        return 1.0 - miss


_PLAY = {
    A.PLAY_KNIGHT: DevCard.KNIGHT,
    A.PLAY_ROAD_BUILDING: DevCard.ROAD_BUILDING,
    A.PLAY_YEAR_OF_PLENTY: DevCard.YEAR_OF_PLENTY,
    A.PLAY_MONOPOLY: DevCard.MONOPOLY,
}


def _bought_card(before: GameState, after: GameState, p: int) -> int:
    """The type of the card ``p`` just bought (``p`` sees its own card)."""
    for c in range(5):
        if after.players[p].dev[c] > before.players[p].dev[c]:
            return c
    raise AssertionError("no dev card bought")
