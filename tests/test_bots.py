from catan1v1 import GameState, Phase
from catan1v1.bots import HeuristicBot, MCTSBot, PolicyBot, RandomBot
from catan1v1.rl import NUM_ACTIONS, OBS_SIZE, CatanEnv, action_to_index, encode, index_to_action, legal_mask
from catan1v1.simulate import match, play_game


def test_heuristic_beats_random():
    wins_h, wins_r, _, _ = match(HeuristicBot(), RandomBot(seed=0), 10, seed=100)
    assert wins_h >= 9


def test_heuristic_self_play_finishes():
    res = play_game([HeuristicBot(), HeuristicBot()], seed=5)
    assert res.winner is not None
    assert max(res.vp) >= 15


def test_mcts_returns_legal_actions():
    s = GameState(seed=2)
    h = HeuristicBot()
    m = MCTSBot(time_limit=None, iterations=30, seed=0)
    for _ in range(150):
        if s.is_over:
            break
        bot = m if s.decider() == 0 else h
        a = bot.decide(s)
        assert s.is_legal(a)
        s.apply(a)


def test_heuristic_trade_response():
    s = GameState(seed=3)
    h = HeuristicBot()
    while s.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
        s.apply(h.decide(s))
    s.phase = Phase.MAIN
    s.players[0].hand = [0, 0, 0, 0, 4]
    s.players[1].hand = [1, 1, 1, 0, 0]
    s.pending_trade = ((0, 0, 0, 0, 4), (1, 0, 0, 0, 0))  # 4 ore for 1 wood: generous
    s.phase = Phase.DECIDE_TRADE
    assert h.should_accept(s, 1)
    s.pending_trade = ((0, 0, 0, 0, 1), (1, 1, 1, 0, 0))  # 1 ore for 3 cards: bad
    assert not h.should_accept(s, 1)


def test_rl_action_space_and_encoding():
    s = GameState(seed=0)
    assert NUM_ACTIONS == 311
    for a in s.legal_actions():
        assert index_to_action(action_to_index(a)) == a
    assert sum(legal_mask(s)) == len(s.legal_actions())
    assert len(encode(s, 0)) == OBS_SIZE


def test_env_and_policy_bot():
    env = CatanEnv(seed=1)
    obs, info = env.reset()
    assert len(obs) == env.observation_size

    def first_legal(_obs, mask):
        return mask.index(1)

    bot = PolicyBot(first_legal)
    done = False
    steps = 0
    while not done and steps < 5000:
        obs, reward, terminated, truncated, info = env.step(action_to_index(bot.decide(env.state)))
        done = terminated or truncated
        steps += 1
    assert done


def test_index_to_action_rejects_out_of_range():
    import pytest

    for i in (-1, NUM_ACTIONS):
        with pytest.raises(IndexError):
            index_to_action(i)


def test_weights_round_trip_and_tuned_bot_plays(tmp_path):
    from catan1v1.bots.analysis import DEFAULT_WEIGHTS, Weights
    from catan1v1.tune import load, perturb, save

    assert Weights.from_vector(DEFAULT_WEIGHTS.as_vector()) == DEFAULT_WEIGHTS
    import random

    w = perturb(DEFAULT_WEIGHTS, random.Random(0), 0.3)
    path = tmp_path / "w.json"
    save(w, str(path))
    assert load(str(path)) == w
    res = play_game([HeuristicBot(weights=w), HeuristicBot()], seed=3)
    assert res.turns > 0


def test_parallel_match_matches_serial():
    serial = match(HeuristicBot(), HeuristicBot(accept_margin=0.0), 4, seed=7)
    parallel = match(HeuristicBot(), HeuristicBot(accept_margin=0.0), 4, seed=7, workers=2)
    assert serial[:3] == parallel[:3]
    assert [r.turns for r in serial[3]] == [r.turns for r in parallel[3]]
