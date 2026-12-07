"""Board topology (hexes, vertices, edges) and random board generation.

Hexes are pointy-topped, in axial coordinates of radius 2. Vertices are
identified by integer "half-unit" coordinates (X, Y): pixel x = X * sqrt(3)/2,
pixel y = Y / 2 (for a hex radius of 1).
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field

from .constants import (
    DESERT,
    GENERIC_PORT,
    HEX_RESOURCE_COUNTS,
    NO_PORT,
    NUMBER_TOKENS,
    PORT_TYPES,
    pips,
)

HEX_COORDS = tuple((q, r) for r in range(-2, 3) for q in range(-2, 3) if -2 <= -q - r <= 2)
_CORNER_OFFSETS = ((0, -2), (1, -1), (1, 1), (0, 2), (-1, 1), (-1, -1))
# Gaps (in coastal edges) between consecutive ports around the 30-edge coastline.
_PORT_GAPS = (3, 3, 4, 3, 3, 4, 3, 3, 4)


class Topology:
    def __init__(self) -> None:
        corners = []
        for q, r in HEX_COORDS:
            cx, cy = 2 * q + r, 3 * r
            corners.append([(cx + dx, cy + dy) for dx, dy in _CORNER_OFFSETS])
        coords = sorted({c for cs in corners for c in cs}, key=lambda p: (p[1], p[0]))
        vid = {c: i for i, c in enumerate(coords)}
        self.vertex_coords = tuple(coords)
        self.hex_centers = tuple((2 * q + r, 3 * r) for q, r in HEX_COORDS)
        self.hex_vertices = tuple(tuple(vid[c] for c in cs) for cs in corners)

        edges = set()
        for hv in self.hex_vertices:
            for k in range(6):
                a, b = hv[k], hv[(k + 1) % 6]
                edges.add((min(a, b), max(a, b)))
        self.edge_vertices = tuple(sorted(edges))
        self.edge_index = {ev: i for i, ev in enumerate(self.edge_vertices)}
        self.num_hexes = len(HEX_COORDS)
        self.num_vertices = len(coords)
        self.num_edges = len(self.edge_vertices)

        vh = [[] for _ in range(self.num_vertices)]
        for h, hv in enumerate(self.hex_vertices):
            for v in hv:
                vh[v].append(h)
        self.vertex_hexes = tuple(tuple(x) for x in vh)

        vn = [[] for _ in range(self.num_vertices)]
        ve = [[] for _ in range(self.num_vertices)]
        for e, (a, b) in enumerate(self.edge_vertices):
            vn[a].append(b)
            vn[b].append(a)
            ve[a].append(e)
            ve[b].append(e)
        self.vertex_neighbors = tuple(tuple(x) for x in vn)
        self.vertex_edges = tuple(tuple(x) for x in ve)

        eh = []
        for a, b in self.edge_vertices:
            eh.append(tuple(sorted(set(self.vertex_hexes[a]) & set(self.vertex_hexes[b]))))
        self.edge_hexes = tuple(eh)

        hn = [set() for _ in range(self.num_hexes)]
        for hs in self.edge_hexes:
            if len(hs) == 2:
                hn[hs[0]].add(hs[1])
                hn[hs[1]].add(hs[0])
        self.hex_neighbors = tuple(tuple(sorted(x)) for x in hn)

        def angle(e):
            a, b = self.edge_vertices[e]
            x = (coords[a][0] + coords[b][0]) * math.sqrt(3) / 4
            y = (coords[a][1] + coords[b][1]) / 4
            return math.atan2(y, x)

        coastal = [e for e in range(self.num_edges) if len(self.edge_hexes[e]) == 1]
        self.coastal_edges = tuple(sorted(coastal, key=angle))
        slots, pos = [], 0
        for gap in _PORT_GAPS:
            slots.append(self.coastal_edges[pos])
            pos += gap
        self.port_slots = tuple(slots)

        # All-pairs shortest path (in edges) over the vertex graph.
        dist = []
        for s in range(self.num_vertices):
            d = [99] * self.num_vertices
            d[s] = 0
            dq = deque([s])
            while dq:
                u = dq.popleft()
                for w in self.vertex_neighbors[u]:
                    if d[w] == 99:
                        d[w] = d[u] + 1
                        dq.append(w)
            dist.append(tuple(d))
        self.vertex_distance = tuple(dist)


TOPOLOGY = Topology()
NUM_HEXES = TOPOLOGY.num_hexes
NUM_VERTICES = TOPOLOGY.num_vertices
NUM_EDGES = TOPOLOGY.num_edges


@dataclass
class Board:
    hex_resource: tuple  # resource index per hex, DESERT for the desert
    hex_number: tuple  # dice number per hex, 0 for the desert
    port_edges: tuple  # ((edge, port_type), ...)
    vertex_port: tuple = field(init=False)
    vertex_pips: tuple = field(init=False)  # per vertex: pips per resource
    desert: int = field(init=False)

    def __post_init__(self) -> None:
        t = TOPOLOGY
        vp = [NO_PORT] * t.num_vertices
        for e, ptype in self.port_edges:
            for v in t.edge_vertices[e]:
                vp[v] = ptype
        self.vertex_port = tuple(vp)
        vpips = []
        for v in range(t.num_vertices):
            p = [0] * 5
            for h in t.vertex_hexes[v]:
                if self.hex_resource[h] != DESERT:
                    p[self.hex_resource[h]] += pips(self.hex_number[h])
            vpips.append(tuple(p))
        self.vertex_pips = tuple(vpips)
        self.desert = self.hex_resource.index(DESERT)

    @classmethod
    def generate(cls, rng: random.Random, separate_red_numbers: bool = True) -> Board:
        resources = [r for r, n in enumerate(HEX_RESOURCE_COUNTS) for _ in range(n)] + [DESERT]
        rng.shuffle(resources)
        land = [h for h, r in enumerate(resources) if r != DESERT]
        for _ in range(10_000):
            nums = list(NUMBER_TOKENS)
            rng.shuffle(nums)
            numbers = [0] * NUM_HEXES
            for h, n in zip(land, nums):
                numbers[h] = n
            if not separate_red_numbers or _reds_separated(numbers):
                break
        ports = list(PORT_TYPES)
        rng.shuffle(ports)
        return cls(tuple(resources), tuple(numbers), tuple(zip(TOPOLOGY.port_slots, ports)))

    def to_dict(self) -> dict:
        t = TOPOLOGY
        return {
            "hexes": [
                {
                    "id": h,
                    "center": t.hex_centers[h],
                    "vertices": t.hex_vertices[h],
                    "resource": self.hex_resource[h],
                    "number": self.hex_number[h],
                }
                for h in range(t.num_hexes)
            ],
            "vertices": [
                {"id": v, "x": x, "y": y, "port": self.vertex_port[v]} for v, (x, y) in enumerate(t.vertex_coords)
            ],
            "edges": [{"id": e, "vertices": ev} for e, ev in enumerate(t.edge_vertices)],
            "ports": [{"edge": e, "type": p, "generic": p == GENERIC_PORT} for e, p in self.port_edges],
        }


def _reds_separated(numbers) -> bool:
    for h, n in enumerate(numbers):
        if n in (6, 8):
            if any(numbers[o] in (6, 8) for o in TOPOLOGY.hex_neighbors[h]):
                return False
    return True
