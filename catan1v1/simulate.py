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
    while not s.is_over:
        s.apply(bots[s.decider()].decide(s))
    return GameResult(s.winner, s.turn, (s.victory_points(0), s.victory_points(1)), time.perf_counter() - t0)


def match(bot_a: Bot, bot_b: Bot, games: int, rules: Rules = COLONIST_1V1, seed: int = 0, verbose: bool = False):
    """Play ``games`` games alternating seats. Returns (wins_a, wins_b, draws, results)."""
    wins_a = wins_b = draws = 0
    results = []
    for g in range(games):
        a_seat = g % 2
        bots = [bot_a, bot_b] if a_seat == 0 else [bot_b, bot_a]
        res = play_game(bots, rules, seed=seed + g)
        results.append(res)
        if res.winner is None:
            draws += 1
        elif res.winner == a_seat:
            wins_a += 1
        else:
            wins_b += 1
        if verbose:
            who = "draw" if res.winner is None else ("A" if res.winner == a_seat else "B")
            print(f"game {g + 1}: winner={who} turns={res.turns} vp={res.vp} ({res.seconds:.1f}s)", flush=True)
    return wins_a, wins_b, draws, results
