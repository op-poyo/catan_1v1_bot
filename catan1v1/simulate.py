"""Run bot-vs-bot games."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

from .bots.base import Bot
from .game import GameState
from .rules import COLONIST_1V1, Rules


@dataclass
class GameResult:
    winner: int | None  # seat index, None for a draw (turn limit)
    turns: int
    vp: tuple
    seconds: float


def play_game(bots: Sequence[Bot], rules: Rules = COLONIST_1V1, seed: int | None = None) -> GameResult:
    t0 = time.perf_counter()
    s = GameState(rules, seed=seed)
    watchers = [b for b in bots if b.observes]
    for seat, b in enumerate(bots):
        if b.observes:
            b.new_game(s, seat)
    while not s.is_over:
        a = bots[s.decider()].decide(s)
        before = s.copy() if watchers else None
        s.apply(a)
        for b in watchers:
            b.observe(before, a, s)
    return GameResult(s.winner, s.turn, (s.victory_points(0), s.victory_points(1)), time.perf_counter() - t0)


def _play_seated(args):
    bot_a, bot_b, a_seat, rules, seed = args
    bots = [bot_a, bot_b] if a_seat == 0 else [bot_b, bot_a]
    return play_game(bots, rules, seed=seed)


def match(
    bot_a: Bot,
    bot_b: Bot,
    games: int,
    rules: Rules = COLONIST_1V1,
    seed: int = 0,
    verbose: bool = False,
    workers: int = 1,
):
    """Play ``games`` games alternating seats. Returns (wins_a, wins_b, draws, results).

    With ``workers > 1`` games run in separate processes (bots are pickled per game).
    """
    jobs = [(bot_a, bot_b, g % 2, rules, seed + g) for g in range(games)]
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(workers) as ex:
            played = ex.map(_play_seated, jobs)
            results = list(_tally(played, jobs, verbose))
    else:
        results = list(_tally(map(_play_seated, jobs), jobs, verbose))
    wins_a = sum(1 for r, j in zip(results, jobs, strict=True) if r.winner == j[2])
    draws = sum(1 for r in results if r.winner is None)
    return wins_a, games - wins_a - draws, draws, results


def _tally(played, jobs, verbose):
    for g, (res, job) in enumerate(zip(played, jobs, strict=False)):
        if verbose:
            a_seat = job[2]
            who = "draw" if res.winner is None else ("A" if res.winner == a_seat else "B")
            print(f"game {g + 1}: winner={who} turns={res.turns} vp={res.vp} ({res.seconds:.1f}s)", flush=True)
        yield res


def win_rate_interval(wins: float, n: int, z: float = 1.96) -> tuple:
    """Wilson score interval for a win rate (count draws as half a win)."""
    if n == 0:
        return (0.0, 1.0)
    phat = wins / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * ((phat * (1 - phat) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))
