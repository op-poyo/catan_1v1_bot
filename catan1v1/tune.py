"""Tune ``HeuristicBot`` weights by self-play hill climbing.

Each generation perturbs the champion's weights, plays every candidate against
the champion with seats swapped, and promotes a candidate only if a second,
larger match on fresh seeds confirms it is stronger.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict

from .bots.analysis import DEFAULT_WEIGHTS, Weights
from .bots.heuristic import HeuristicBot
from .rules import COLONIST_1V1, Rules
from .simulate import match, win_rate_interval


def _score(cand: Weights, champ: Weights, games: int, seed: int, rules: Rules, workers: int) -> float:
    a, b = HeuristicBot(weights=cand), HeuristicBot(weights=champ)
    wa, _, d, _ = match(a, b, games, rules, seed=seed, workers=workers)
    return (wa + d / 2) / games


def perturb(w: Weights, rng: random.Random, sigma: float) -> Weights:
    return Weights.from_vector(x * math.exp(rng.gauss(0, sigma)) for x in w.as_vector())


def tune(
    generations: int = 20,
    population: int = 8,
    games: int = 400,
    confirm_games: int = 2000,
    threshold: float = 0.52,
    sigma: float = 0.2,
    start: Weights = DEFAULT_WEIGHTS,
    rules: Rules = COLONIST_1V1,
    workers: int = 1,
    seed: int = 0,
    log=print,
) -> Weights:
    rng = random.Random(seed)
    champ = start
    next_seed = 10_000 * (seed + 1)
    for gen in range(generations):
        cands = [perturb(champ, rng, sigma) for _ in range(population)]
        scores = []
        for c in cands:
            scores.append(_score(c, champ, games, next_seed, rules, workers))
            next_seed += games
        best = max(range(population), key=scores.__getitem__)
        msg = f"gen {gen + 1}: best screen {scores[best]:.1%}"
        if scores[best] >= threshold:
            rate = _score(cands[best], champ, confirm_games, next_seed, rules, workers)
            next_seed += confirm_games
            lo, _ = win_rate_interval(rate * confirm_games, confirm_games)
            msg += f", confirm {rate:.1%} (low {lo:.1%})"
            if lo > 0.5:
                champ = cands[best]
                msg += " -> promoted"
        log(msg, flush=True)
    return champ


def save(w: Weights, path: str) -> None:
    with open(path, "w") as f:
        json.dump(asdict(w), f, indent=2)


def load(path: str) -> Weights:
    with open(path) as f:
        d = json.load(f)
    d["res"] = tuple(d["res"])
    return Weights(**d)
