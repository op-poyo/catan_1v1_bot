from .base import Bot, RandomBot
from .heuristic import HeuristicBot
from .mcts import MCTSBot
from .policy import PolicyBot
from .tracker_bot import TrackerBot


def _rl_bot(**kwargs) -> Bot:
    from ..rl.model import RLBot  # needs torch: pip install -e .[rl]

    return RLBot(**kwargs)


BOTS = {
    "random": RandomBot,
    "heuristic": HeuristicBot,
    "mcts": MCTSBot,
    "tracker": TrackerBot,
    "rl": _rl_bot,
}


def make_bot(name: str, **kwargs) -> Bot:
    if name not in BOTS:
        raise ValueError(f"unknown bot {name!r}; choose from {sorted(BOTS)}")
    return BOTS[name](**kwargs)


__all__ = ["BOTS", "Bot", "HeuristicBot", "MCTSBot", "PolicyBot", "RandomBot", "TrackerBot", "make_bot"]
