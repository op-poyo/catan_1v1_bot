"""Shared constants: resources, development cards, costs and port types."""

from enum import IntEnum


class Resource(IntEnum):
    WOOD = 0
    BRICK = 1
    SHEEP = 2
    WHEAT = 3
    ORE = 4


RESOURCES = tuple(Resource)
RESOURCE_NAMES = ("wood", "brick", "sheep", "wheat", "ore")
NUM_RESOURCES = 5
DESERT = -1


class DevCard(IntEnum):
    KNIGHT = 0
    VICTORY_POINT = 1
    ROAD_BUILDING = 2
    YEAR_OF_PLENTY = 3
    MONOPOLY = 4


DEV_NAMES = ("knight", "victory_point", "road_building", "year_of_plenty", "monopoly")

ROAD_COST = (1, 1, 0, 0, 0)
SETTLEMENT_COST = (1, 1, 1, 1, 0)
CITY_COST = (0, 0, 0, 2, 3)
DEV_COST = (0, 0, 1, 1, 1)

# Port types 0-4 are 2:1 ports for that resource; GENERIC_PORT is a 3:1 port.
GENERIC_PORT = 5
NO_PORT = -1

HEX_RESOURCE_COUNTS = (4, 3, 4, 4, 3)  # wood, brick, sheep, wheat, ore (+1 desert)
NUMBER_TOKENS = (2, 3, 3, 4, 4, 5, 5, 6, 6, 8, 8, 9, 9, 10, 10, 11, 11, 12)
PORT_TYPES = (0, 1, 2, 3, 4, GENERIC_PORT, GENERIC_PORT, GENERIC_PORT, GENERIC_PORT)


def pips(number: int) -> int:
    """Number of dice combinations (out of 36) that roll ``number``."""
    if not number or number == 7:
        return 0
    return 6 - abs(7 - number)


def can_afford(hand, cost) -> bool:
    return all(h >= c for h, c in zip(hand, cost))


def missing_cards(hand, cost) -> int:
    return sum(max(0, c - h) for h, c in zip(hand, cost))
