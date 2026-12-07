import random
from collections import Counter

from catan1v1.board import TOPOLOGY as T
from catan1v1.board import Board
from catan1v1.constants import DESERT, HEX_RESOURCE_COUNTS, NUMBER_TOKENS


def test_topology_counts():
    assert T.num_hexes == 19
    assert T.num_vertices == 54
    assert T.num_edges == 72
    assert len(T.coastal_edges) == 30
    assert all(len(hv) == 6 for hv in T.hex_vertices)
    assert all(2 <= len(n) <= 3 for n in T.vertex_neighbors)


def test_port_slots_do_not_share_vertices():
    used = [v for e in T.port_slots for v in T.edge_vertices[e]]
    assert len(used) == len(set(used)) == 18
    assert all(len(T.edge_hexes[e]) == 1 for e in T.port_slots)


def test_generated_board_contents():
    for seed in range(50):
        b = Board.generate(random.Random(seed))
        counts = Counter(b.hex_resource)
        assert counts[DESERT] == 1
        assert [counts[r] for r in range(5)] == list(HEX_RESOURCE_COUNTS)
        assert sorted(n for n in b.hex_number if n) == sorted(NUMBER_TOKENS)
        assert b.hex_number[b.desert] == 0
        assert len(b.port_edges) == 9
        for h, n in enumerate(b.hex_number):
            if n in (6, 8):
                assert all(b.hex_number[o] not in (6, 8) for o in T.hex_neighbors[h])
