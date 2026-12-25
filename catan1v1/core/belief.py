"""How many of the opponent's hidden dev cards are VP cards, from how long each has gone unplayed.

Each turn a non-VP card is held without being played makes it less likely to be one (factor ``EPS`` per turn),
VP cards are never played. ``card_ages`` turns public buy/play/end-turn events into those per-card ages.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from math import comb

import numpy as np

DECK = np.array([14, 5, 2, 2, 2])  # knight, VP, road building, year of plenty, monopoly
VP = 1
EPS = 0.6


def card_ages(events: Iterable[tuple[str, int]]) -> list[int]:
    """Turns each still-hidden card has been held without a play, from ("buy" | "play" | "end", turn) events.
    A play removes the newest card bought before that turn."""
    held: list[list[int]] = []  # [turn bought, turns passed unplayed]
    played_turns: set[int] = set()
    for kind, t in events:
        if kind == "buy":
            held.append([t, 0])
        elif kind == "play":
            played_turns.add(t)
            older = [i for i, c in enumerate(held) if c[0] < t]
            if older:
                held.pop(older[-1])
            elif held:
                held.pop()
        elif kind == "end":
            if t not in played_turns:
                for c in held:
                    c[1] += c[0] < t
        else:
            raise ValueError(f"unknown event {kind!r}")
    return [c[1] for c in held]


def vp_distribution(ages: Sequence[int], pool: Sequence[int], public_vp: int, *, eps: float = EPS,
                    vp_to_win: int = 15) -> np.ndarray | None:  # fmt: skip
    """P(x of the held cards are VPs) for x = 0..len(ages), given the unseen ``pool`` of dev cards."""
    h = len(ages)
    pool = np.asarray(pool, np.int64)
    v, other = int(pool[VP]), int(pool.sum() - pool[VP])
    if h == 0 or h > v + other:
        return None
    # e[k]: sum over ways to pick which k cards are non-VP of the product of their eps**age
    e = np.zeros(h + 1)
    e[0] = 1.0
    for i, a in enumerate(ages):
        e[1 : i + 2] += float(eps) ** int(a) * e[: i + 1]
    lo, hi = max(0, h - other), min(h, v, vp_to_win - 1 - int(public_vp))
    w = np.zeros(h + 1)
    for x in range(lo, hi + 1):
        w[x] = comb(v, x) * comb(other, h - x) * e[h - x] / comb(h, x)
    return w / w.sum() if w.sum() > 0 else None


def unseen_pool(state: dict, observer: int) -> np.ndarray:
    o = 1 - observer
    return DECK - sum(np.asarray(state[k]) for k in (f"p{observer}_dev", f"p{observer}_dev_new",
                                                         f"p{observer}_played", f"p{o}_played"))  # fmt: skip


def hidden_count(state: dict, observer: int) -> int:
    o = 1 - observer
    return int(np.sum(state[f"p{o}_dev"]) + np.sum(state[f"p{o}_dev_new"]))


def game_belief(game, observer: int, ages: Sequence[int], *, eps: float = EPS) -> np.ndarray | None:
    st = game.state()
    h = hidden_count(st, observer)
    if h == 0:
        return None
    ages = sorted((int(a) for a in ages), reverse=True)[:h]
    ages += [0] * (h - len(ages))
    return vp_distribution(ages, unseen_pool(st, observer), int(game.public_vp(1 - observer)), eps=eps,
                           vp_to_win=int(getattr(game.config, "vp_to_win", 15)))  # fmt: skip
