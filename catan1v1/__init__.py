"""1v1 Settlers of Catan engine and bots."""

from .board import TOPOLOGY, Board
from .game import Action, ActionType, GameState, IllegalAction, Phase
from .rules import COLONIST_1V1, PRESETS, STANDARD, Rules, get_rules

__all__ = [
    "Action",
    "ActionType",
    "Board",
    "COLONIST_1V1",
    "GameState",
    "IllegalAction",
    "PRESETS",
    "Phase",
    "Rules",
    "STANDARD",
    "TOPOLOGY",
    "get_rules",
]
__version__ = "0.1.0"
