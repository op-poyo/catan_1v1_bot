"""Configurable rule sets. ``COLONIST_1V1`` mirrors colonist.io's 1v1 defaults."""

from dataclasses import asdict, dataclass, fields, replace


@dataclass(frozen=True)
class Rules:
    name: str = "colonist_1v1"
    vp_to_win: int = 15
    # A player holding MORE than this many cards discards half when a 7 is rolled.
    discard_limit: int = 9
    # Balanced dice: draw rolls from a shuffled deck of the 36 combinations,
    # reshuffling when only ``balanced_dice_reshuffle_at`` remain.
    balanced_dice: bool = True
    balanced_dice_reshuffle_at: int = 5
    # Friendly robber: the robber can't block hexes touching a player whose
    # visible VP is at most ``friendly_robber_max_vp``.
    friendly_robber: bool = True
    friendly_robber_max_vp: int = 2
    player_trades: bool = True
    max_trade_proposals_per_turn: int = 3
    separate_red_numbers: bool = True
    bank_size: int = 19
    dev_deck: tuple = (14, 5, 2, 2, 2)  # knight, VP, road building, year of plenty, monopoly
    max_settlements: int = 5
    max_cities: int = 4
    max_roads: int = 15
    longest_road_min: int = 5
    largest_army_min: int = 3
    max_turns: int = 500

    def to_dict(self) -> dict:
        d = asdict(self)
        d["dev_deck"] = list(self.dev_deck)
        return d


COLONIST_1V1 = Rules()
STANDARD = Rules(
    name="standard",
    vp_to_win=10,
    discard_limit=7,
    balanced_dice=False,
    friendly_robber=False,
)

PRESETS = {r.name: r for r in (COLONIST_1V1, STANDARD)}
_FIELD_NAMES = {f.name for f in fields(Rules)}


def get_rules(preset: str = "colonist_1v1", **overrides) -> Rules:
    """Return a preset, optionally overriding individual fields."""
    if preset not in PRESETS:
        raise ValueError(f"unknown rules preset {preset!r}; choose from {sorted(PRESETS)}")
    unknown = set(overrides) - _FIELD_NAMES
    if unknown:
        raise ValueError(f"unknown rule fields: {sorted(unknown)}")
    if "dev_deck" in overrides:
        overrides["dev_deck"] = tuple(overrides["dev_deck"])
    return replace(PRESETS[preset], **overrides)
