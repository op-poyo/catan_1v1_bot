import random

import pytest

from catan1v1 import Action, GameState, IllegalAction, Phase, get_rules
from catan1v1 import ActionType as A
from catan1v1.board import TOPOLOGY as T
from catan1v1.constants import DevCard


def play_random(seed, rules=None, max_actions=30000):
    s = GameState(rules, seed=seed)
    rng = random.Random(seed)
    for _ in range(max_actions):
        if s.is_over:
            break
        s.apply(rng.choice(s.legal_actions()))
        total = sum(s.bank) + sum(sum(p.hand) for p in s.players)
        assert total == 5 * s.rules.bank_size
        assert all(c >= 0 for p in s.players for c in p.hand)
    return s


@pytest.mark.parametrize("seed", range(8))
def test_random_games_preserve_invariants(seed):
    s = play_random(seed)
    assert s.is_over


def test_standard_rules_random_game():
    play_random(1, get_rules("standard"))


def setup_game(seed=0):
    s = GameState(seed=seed)
    while s.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
        s.apply(s.legal_actions()[0])
    return s


def test_setup_snake_order_and_starting_resources():
    s = GameState(seed=0)
    order = []
    while s.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
        if s.phase == Phase.SETUP_SETTLEMENT:
            order.append(s.current)
        s.apply(s.legal_actions()[0])
    assert order == [0, 1, 1, 0]
    assert s.phase == Phase.PRE_ROLL and s.current == 0
    assert all(s.victory_points(p) == 2 for p in range(2))
    assert sum(s.players[0].hand) + sum(s.players[1].hand) > 0


def test_cannot_act_out_of_phase():
    s = setup_game()
    with pytest.raises(IllegalAction):
        s.apply(Action(A.END_TURN))


def test_discard_limit_and_robber_flow():
    s = setup_game()
    s.players[0].hand = [3, 3, 2, 1, 1]  # 10 cards > 9
    s.players[1].hand = [1, 1, 1, 1, 1]
    s.dice_deck = [(3, 4)] * 10
    s.apply(Action(A.ROLL))
    assert s.phase == Phase.DISCARD
    assert s.discard_pending == [5, 0]
    for _ in range(5):
        assert s.decider() == 0
        s.apply(s.legal_actions()[0])
    assert s.phase == Phase.MOVE_ROBBER


def test_no_discard_at_limit():
    s = setup_game()
    s.players[0].hand = [3, 3, 2, 1, 0]  # exactly 9
    s.dice_deck = [(3, 4)] * 10
    s.apply(Action(A.ROLL))
    assert s.phase == Phase.MOVE_ROBBER


def test_friendly_robber_blocks_low_vp_opponent():
    s = setup_game()
    opp_hexes = {h for v in range(T.num_vertices) if s.vertex_owner[v] == 1 for h in T.vertex_hexes[v]}
    my_only = {h for v in range(T.num_vertices) if s.vertex_owner[v] == 0 for h in T.vertex_hexes[v]} - opp_hexes
    legal = set(s.robber_hexes())
    assert not (opp_hexes & legal)
    assert my_only - {s.robber} <= legal

    unfriendly = GameState(get_rules(friendly_robber=False), seed=0)
    while unfriendly.phase in (Phase.SETUP_SETTLEMENT, Phase.SETUP_ROAD):
        unfriendly.apply(unfriendly.legal_actions()[0])
    assert len(unfriendly.robber_hexes()) == 18


def test_balanced_dice_deck():
    s = setup_game()
    rolls = [s._roll_dice() for _ in range(31)]
    assert len(set(rolls)) == 31  # drawn without replacement from the 36 combos


def test_player_trade_accept_and_reject():
    s = setup_game()
    s.phase = Phase.MAIN
    s.players[0].hand = [2, 0, 0, 0, 0]
    s.players[1].hand = [0, 0, 0, 0, 1]
    offer = Action(A.PROPOSE_TRADE, ((2, 0, 0, 0, 0), (0, 0, 0, 0, 1)))
    assert s.is_legal(offer)
    s.apply(offer)
    assert s.phase == Phase.DECIDE_TRADE and s.decider() == 1
    s.apply(Action(A.ACCEPT_TRADE))
    assert s.players[0].hand == [0, 0, 0, 0, 1]
    assert s.players[1].hand == [2, 0, 0, 0, 0]
    assert s.phase == Phase.MAIN

    s.apply(Action(A.PROPOSE_TRADE, ((0, 0, 0, 0, 1), (1, 0, 0, 0, 0))))
    s.apply(Action(A.REJECT_TRADE))
    assert s.players[0].hand == [0, 0, 0, 0, 1]


def test_invalid_trade_proposals():
    s = setup_game()
    s.phase = Phase.MAIN
    s.players[0].hand = [1, 0, 0, 0, 0]
    bad = [
        ((2, 0, 0, 0, 0), (0, 1, 0, 0, 0)),  # can't afford
        ((1, 0, 0, 0, 0), (1, 0, 0, 0, 0)),  # same resource both sides
        ((0, 0, 0, 0, 0), (0, 1, 0, 0, 0)),  # gift request
        ((1, 0, 0, 0), (0, 1, 0, 0)),  # wrong length
    ]
    for v in bad:
        assert not s.is_legal(Action(A.PROPOSE_TRADE, v))
    s.trades_proposed = s.rules.max_trade_proposals_per_turn
    assert not s.is_legal(Action(A.PROPOSE_TRADE, ((1, 0, 0, 0, 0), (0, 1, 0, 0, 0))))


def test_dev_card_cannot_be_played_the_turn_it_is_bought():
    s = setup_game()
    s.phase = Phase.MAIN
    s.players[0].hand = [0, 0, 1, 1, 1]
    s.dev_deck.append(DevCard.KNIGHT)
    s.apply(Action(A.BUY_DEV))
    assert Action(A.PLAY_KNIGHT) not in s.legal_actions()
    s.apply(Action(A.END_TURN))
    assert s.players[0].dev_new == [0] * 5


def test_win_on_reaching_target():
    s = setup_game()
    s.phase = Phase.MAIN
    s.players[0].dev[DevCard.VICTORY_POINT] = s.rules.vp_to_win - 3
    s.players[0].hand = [0, 0, 1, 1, 1]
    s.dev_deck.append(DevCard.VICTORY_POINT)
    s.apply(Action(A.BUY_DEV))
    assert s.is_over and s.winner == 0


def test_longest_road_and_blocking():
    s = GameState(seed=0)
    # Build a chain of 5 roads for player 0 along the coast.
    path = list(T.coastal_edges[:5])
    for e in path:
        s.edge_owner[e] = 0
    assert s.longest_road(0) == 5
    shared = set(T.edge_vertices[path[1]]) & set(T.edge_vertices[path[2]])
    v = shared.pop()
    s.vertex_owner[v] = 1
    s.vertex_level[v] = 1
    assert s.longest_road(0) == 3


def test_copy_is_independent_and_determinize_hides_dev_cards():
    s = setup_game()
    s.players[1].dev = [2, 1, 0, 0, 0]
    for _ in range(3):
        s.dev_deck.pop()
    c = s.copy()
    c.players[0].hand[0] += 5
    c.edge_owner[0] = 1
    assert s.players[0].hand[0] != c.players[0].hand[0] or s.edge_owner[0] != c.edge_owner[0]
    d = s.determinize(0, random.Random(1))
    assert sum(d.players[1].dev) == 3
    assert len(d.dev_deck) == len(s.dev_deck)
    assert d.players[0].dev == s.players[0].dev


def test_action_json_roundtrip():
    a = Action(A.PROPOSE_TRADE, ((1, 0, 0, 0, 0), (0, 2, 0, 0, 0)))
    assert Action.from_json(a.to_json()) == a
    b = Action(A.PLACE_ROAD, 7)
    assert Action.from_json(b.to_json()) == b


def test_from_json_rejects_non_integer_values():
    with pytest.raises(TypeError):
        Action.from_json({"kind": "BUILD_CITY", "value": 12.0})
    with pytest.raises(TypeError):
        Action.from_json({"kind": "PROPOSE_TRADE", "value": [[1, 0, 0, 0, 0.5], [0, 1, 0, 0, 0]]})


def test_setup_roads_can_award_longest_road():
    s = GameState(get_rules(longest_road_min=1), seed=0)
    s.apply(s.legal_actions()[0])
    s.apply(s.legal_actions()[0])
    assert s.longest_road_holder == 0
