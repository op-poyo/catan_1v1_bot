import pytest

from catan1v1.bots import HeuristicBot, RandomBot, TrackerBot
from catan1v1.bots.tracking import ResourceTracker
from catan1v1.game import GameState
from catan1v1.simulate import play_game


@pytest.mark.parametrize("seed", range(12))
def test_tracker_reconstructs_both_hands_from_public_info(seed):
    bots = [HeuristicBot(), RandomBot(seed=seed)] if seed % 3 == 0 else [HeuristicBot(), HeuristicBot(accept_margin=0)]
    s = GameState(seed=seed)
    trackers = [ResourceTracker(s, 0), ResourceTracker(s, 1)]
    while not s.is_over:
        a = bots[s.decider()].decide(s)
        before = s.copy()
        s.apply(a)
        for t in trackers:
            t.observe(before, a, s)
            assert t.hands == [pl.hand for pl in s.players]
            opp = s.players[1 - t.me]
            assert t.opp_devs == sum(opp.dev)
            assert sum(t.unseen) == len(s.dev_deck) + sum(opp.dev)


def test_tracker_bot_plays_and_counts_dev_cards():
    bot = TrackerBot()
    res = play_game([bot, HeuristicBot()], seed=4)
    assert res.turns > 0
    exp = bot.tracker.opp_dev_expectation()
    assert sum(exp) == pytest.approx(bot.tracker.opp_devs)
