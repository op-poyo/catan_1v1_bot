"""Human-readable log lines for actions."""

from __future__ import annotations

from ..constants import RESOURCE_NAMES
from ..game import Action, GameState
from ..game import ActionType as A


def _cards(counts) -> str:
    parts = [f"{n} {RESOURCE_NAMES[r]}" for r, n in enumerate(counts) if n]
    return ", ".join(parts) or "nothing"


def describe(before: GameState, after: GameState, action: Action, names) -> str:
    actor = names[before.decider()]
    k, v = action.kind, action.value
    if k == A.PLACE_SETTLEMENT:
        return f"{actor} built a settlement"
    if k == A.PLACE_ROAD:
        return f"{actor} built a road"
    if k == A.BUILD_CITY:
        return f"{actor} upgraded to a city"
    if k == A.BUY_DEV:
        return f"{actor} bought a development card"
    if k == A.PLAY_KNIGHT:
        return f"{actor} played a knight"
    if k == A.PLAY_ROAD_BUILDING:
        return f"{actor} played road building"
    if k == A.PLAY_YEAR_OF_PLENTY:
        return f"{actor} played year of plenty for {RESOURCE_NAMES[v[0]]} and {RESOURCE_NAMES[v[1]]}"
    if k == A.PLAY_MONOPOLY:
        taken = after.players[before.current].hand[v] - before.players[before.current].hand[v]
        return f"{actor} played monopoly on {RESOURCE_NAMES[v]} and took {taken}"
    if k == A.ROLL:
        d = after.last_roll
        return f"{actor} rolled {d[0]} + {d[1]} = {d[0] + d[1]}"
    if k == A.DISCARD:
        return f"{actor} discarded {RESOURCE_NAMES[v]}"
    if k == A.MOVE_ROBBER:
        if after.last_steal:
            _, victim, r = after.last_steal
            return f"{actor} moved the robber and stole {RESOURCE_NAMES[r]} from {names[victim]}"
        return f"{actor} moved the robber"
    if k == A.BANK_TRADE:
        ratio = before.trade_ratios(before.current)[v[0]]
        return f"{actor} traded {ratio} {RESOURCE_NAMES[v[0]]} with the bank for 1 {RESOURCE_NAMES[v[1]]}"
    if k == A.PROPOSE_TRADE:
        give, get = v
        return f"{actor} offered {_cards(give)} for {_cards(get)}"
    if k == A.ACCEPT_TRADE:
        return f"{actor} accepted the trade"
    if k == A.REJECT_TRADE:
        return f"{actor} rejected the trade"
    if k == A.END_TURN:
        return f"{actor} ended their turn"
    return f"{actor}: {k.name}"
