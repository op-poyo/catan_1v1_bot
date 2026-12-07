"""Fixed-size discrete action space so learned policies can output an index."""

from __future__ import annotations

from ..board import NUM_EDGES, NUM_HEXES, NUM_VERTICES
from ..game import Action, GameState
from ..game import ActionType as A

_YOP = [(a, b) for a in range(5) for b in range(a, 5)]
_PAIRS = [(g, t) for g in range(5) for t in range(5) if g != t]
_SHAPES = ((1, 1), (2, 1), (1, 2))
_PROPOSALS = []
for _g, _t in _PAIRS:
    for _ng, _nt in _SHAPES:
        _give = [0] * 5
        _get = [0] * 5
        _give[_g] = _ng
        _get[_t] = _nt
        _PROPOSALS.append((tuple(_give), tuple(_get)))

_ACTIONS: list = []
_ACTIONS += [Action(A.PLACE_SETTLEMENT, v) for v in range(NUM_VERTICES)]
_ACTIONS += [Action(A.PLACE_ROAD, e) for e in range(NUM_EDGES)]
_ACTIONS += [Action(A.BUILD_CITY, v) for v in range(NUM_VERTICES)]
_ACTIONS += [Action(A.BUY_DEV), Action(A.PLAY_KNIGHT), Action(A.PLAY_ROAD_BUILDING)]
_ACTIONS += [Action(A.PLAY_YEAR_OF_PLENTY, p) for p in _YOP]
_ACTIONS += [Action(A.PLAY_MONOPOLY, r) for r in range(5)]
_ACTIONS += [Action(A.ROLL)]
_ACTIONS += [Action(A.DISCARD, r) for r in range(5)]
_ACTIONS += [Action(A.MOVE_ROBBER, h) for h in range(NUM_HEXES)]
_ACTIONS += [Action(A.BANK_TRADE, p) for p in _PAIRS]
_ACTIONS += [Action(A.PROPOSE_TRADE, p) for p in _PROPOSALS]
_ACTIONS += [Action(A.ACCEPT_TRADE), Action(A.REJECT_TRADE), Action(A.END_TURN)]

ACTIONS = tuple(_ACTIONS)
ACTION_INDEX = {a: i for i, a in enumerate(ACTIONS)}
NUM_ACTIONS = len(ACTIONS)


def action_to_index(action: Action) -> int:
    return ACTION_INDEX[action]


def index_to_action(index: int) -> Action:
    if not 0 <= index < NUM_ACTIONS:
        raise IndexError(f"action index {index} out of range [0, {NUM_ACTIONS})")
    return ACTIONS[index]


def legal_mask(state: GameState) -> list:
    """0/1 list of length NUM_ACTIONS marking legal actions for ``state.decider()``."""
    mask = [0] * NUM_ACTIONS
    for a in state.legal_actions():
        i = ACTION_INDEX.get(a)
        if i is not None:
            mask[i] = 1
    return mask
