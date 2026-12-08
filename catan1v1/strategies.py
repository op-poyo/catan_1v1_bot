"""Named heuristic strategies modelled on common human 1v1 plans.

A strategy is a flat dict of every ``Weights`` field (resources split into
``res_wood`` ... ``res_ore``) plus the bot's trade settings. The same dict
drives the Python ``HeuristicBot`` and the C simulator (``catan1v1.fast``).
"""

from __future__ import annotations

import json
import math
import os
import random
from dataclasses import asdict

from .bots.analysis import DEFAULT_WEIGHTS, Weights
from .bots.heuristic import HeuristicBot

RES_KEYS = ("res_wood", "res_brick", "res_sheep", "res_wheat", "res_ore")
BOT_KEYS = ("accept_margin", "max_proposals", "allow_trades")
DISCRETE = {"max_proposals", "allow_trades", "knight_eager"}


def baseline() -> dict:
    d = {k: v for k, v in asdict(DEFAULT_WEIGHTS).items() if k != "res"}
    d.update(dict(zip(RES_KEYS, DEFAULT_WEIGHTS.res, strict=True)))
    d.update(accept_margin=0.3, max_proposals=2.0, allow_trades=1.0)
    return {k: float(v) for k, v in d.items()}


def _res(wood, brick, sheep, wheat, ore) -> dict:
    return dict(zip(RES_KEYS, (wood, brick, sheep, wheat, ore), strict=True))


# Overrides on top of the baseline, one per human archetype.
ARCHETYPES = {
    "balanced": {},
    "ows_dev": {  # ore/wheat/sheep: cities and dev cards, few roads
        **_res(0.7, 0.7, 1.1, 1.35, 1.45), "city_priority": 1.45, "settlement_priority": 1.15, "dev_priority": 0.95,
    },
    "city_rush": {  # pure ore/wheat, upgrade cities as fast as possible
        **_res(0.8, 0.8, 0.6, 1.4, 1.6), "city_priority": 1.6, "settlement_priority": 1.1, "dev_priority": 0.5,
    },
    "wood_brick_expand": {  # wood/brick: build out settlements and roads
        **_res(1.4, 1.4, 0.85, 0.9, 0.7), "settlement_priority": 1.5, "city_priority": 1.05,
        "road_priority": 1.1, "road_decay": 0.6,
    },
    "longest_road": {  # wood/brick plus roads even while spots are open
        **_res(1.45, 1.45, 0.8, 0.9, 0.7), "extra_road_priority": 1.0, "road_priority": 1.2, "road_decay": 0.65,
    },
    "dev_army": {  # buy dev cards, play knights early for largest army
        **_res(0.8, 0.8, 1.2, 1.2, 1.3), "dev_priority": 1.25, "knight_eager": 1.0, "monopoly_min": 2.0,
    },
    "port_trader": {  # value harbours, trade freely with bank and opponent
        "generic_port": 3.0, "specific_port": 0.8, "accept_margin": 0.0, "max_proposals": 3.0,
        "new_resource_bonus": 1.15,
    },
    "diversity": {  # make sure every resource is produced
        "new_resource_bonus": 2.0, **_res(1.0, 1.0, 1.0, 1.05, 1.05),
    },
    "robber_aggro": {  # hit the opponent's best hex, accept blocking yourself less
        "robber_self_penalty": 3.0, "robber_steal_bonus": 2.0, "knight_eager": 1.0,
    },
    "no_trade_hoarder": {  # never trade with the opponent, spend big hands
        "allow_trades": 0.0, "hand_card_value": 0.15, "overflow_penalty": 1.2,
    },
}  # fmt: skip

# Ablations: switch one feature off in any strategy.
ABLATIONS = {
    "no_ports": {"generic_port": 0.0, "specific_port": 0.0},
    "no_diversity": {"new_resource_bonus": 1.0},
    "no_player_trades": {"allow_trades": 0.0},
    "no_dev_cards": {"dev_priority": 0.0},
    "no_robber_logic": {"robber_self_penalty": 0.0, "robber_steal_bonus": 0.0},
    "uniform_resources": dict.fromkeys(RES_KEYS, 1.0),
    "no_hand_value": {"hand_card_value": 0.0, "overflow_penalty": 0.0},
}


def archetype(name: str) -> dict:
    d = baseline()
    d.update({k: float(v) for k, v in ARCHETYPES[name].items()})
    return d


def lean(name: str, amount: float) -> dict:
    """Interpolate from the baseline (0) to the archetype (1) and beyond (>1)."""
    base, arch = baseline(), archetype(name)
    out = {}
    for k in base:
        if k in DISCRETE:
            out[k] = arch[k] if amount >= 0.5 else base[k]
        else:
            out[k] = max(0.0, base[k] + amount * (arch[k] - base[k]))
    return out


def ablate(d: dict, ablation: str) -> dict:
    return {**d, **ABLATIONS[ablation]}


def jitter(d: dict, rng: random.Random, sigma: float = 0.12) -> dict:
    """Multiplicative noise on every continuous weight."""
    return {k: (v if k in DISCRETE else v * math.exp(rng.gauss(0, sigma))) for k, v in d.items()}


def to_weights(d: dict) -> Weights:
    kw = {k: v for k, v in d.items() if k not in RES_KEYS and k not in BOT_KEYS}
    return Weights(res=tuple(d[k] for k in RES_KEYS), **kw)


def to_bot(d: dict) -> HeuristicBot:
    return HeuristicBot(
        allow_trades=d["allow_trades"] > 0.5,
        max_proposals=int(round(d["max_proposals"])),
        accept_margin=d["accept_margin"],
        weights=to_weights(d),
    )


def to_params(d: dict) -> list:
    from . import fast

    return fast.params(to_weights(d), d["accept_margin"], int(round(d["max_proposals"])), d["allow_trades"] > 0.5)


CHAMPION_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "overnight", "champion.json")


def champion() -> dict:
    """The overnight search's best strategy (falls back to the baseline if the file is missing)."""
    if not os.path.exists(CHAMPION_PATH):
        return baseline()
    with open(CHAMPION_PATH) as f:
        return {k: float(v) for k, v in json.load(f)["params"].items()}


def champion_bot() -> HeuristicBot:
    bot = to_bot(champion())
    bot.name = "champion"
    return bot
