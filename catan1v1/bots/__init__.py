from .base import Bot, RandomBot
from .heuristic import HeuristicBot
from .mcts import MCTSBot
from .policy import PolicyBot

BOTS = {
    "random": RandomBot,
    "heuristic": HeuristicBot,
    "mcts": MCTSBot,
}


def make_bot(name: str, **kwargs) -> Bot:
    if name not in BOTS:
        raise ValueError(f"unknown bot {name!r}; choose from {sorted(BOTS)}")
    return BOTS[name](**kwargs)


__all__ = ["BOTS", "Bot", "HeuristicBot", "MCTSBot", "PolicyBot", "RandomBot", "make_bot"]
