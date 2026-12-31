"""Runs TSVRN9's v89w (depth-2 value-net expectimax with trade search) on positions of our 4-player engine.

Started by ``four.teacher`` with the other project's venv python and its directory as the cwd. Reads one JSON
message per line on stdin and writes one per line on stdout:
  {"board": {...}}  -> {"ok": true}          our board (Board fields), sets the map
  {"state": {...}}  -> {"move": [type, a, b, c]}   the move in our ids (see four.teacher for the state fields)
The teacher sees the full state (every hand and the dev deck), so as an opponent it is, if anything, stronger.
"""

import json
import os
import sys

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.environ["OUR_REPO"])

import catan_engine  # noqa: E402
import rust_bridge as rb  # noqa: E402
from catanatron.models.coordinate_system import UNIT_VECTORS, add  # noqa: E402
from catanatron.models.enums import RESOURCES, NodeRef  # noqa: E402
from catanatron.models.map import (  # noqa: E402
    BASE_MAP_TEMPLATE,
    PORT_DIRECTION_TO_NODEREFS,
    CatanMap,
    initialize_tiles,
)
from catanatron.models.tiles import LandTile, Port, Water  # noqa: E402
from value_net import rust_value_net  # noqa: E402

from catan1v1.board import HEX_COORDS  # noqa: E402
from catan1v1.board import TOPOLOGY as T

NET = os.environ.get("V89W_NET", "checkpoints_value/v89w.pt")
OFF = {
    NodeRef.NORTH: (0, -2),
    NodeRef.NORTHEAST: (1, -1),
    NodeRef.SOUTHEAST: (1, 1),
    NodeRef.SOUTH: (0, 2),
    NodeRef.SOUTHWEST: (-1, 1),
    NodeRef.NORTHWEST: (-1, -1),
}
DEV_TO_THEIRS = (0, 4, 3, 1, 2)  # ours: knight, vp, road building, yop, mono; theirs: knight, yop, mono, rb, vp
GENERIC = 5
SYMS = [(p, s) for p in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)) for s in (1, -1)]


def pix(cube):  # catanatron cube -> half-unit pixel (y down), the frame of our board's vertex coords
    x, y, z = cube
    return (-2 * y - z, 3 * z)


def sym_vertex(xy, sym):
    """Our vertex (half units) -> pixel in catanatron's frame under a cube symmetry (fractional cube coords)."""
    X, Y = xy
    r = Y / 3
    q = (X - r) / 2
    c = (q, -q - r, r)
    p, s = sym
    c2 = tuple(s * c[i] for i in p)
    return pix(c2)


class Board:
    def __init__(self, b):
        self.tiles = initialize_tiles(BASE_MAP_TEMPLATE, number_placement="random")
        node_at = {}
        for cube, t in self.tiles.items():
            c = pix(cube)
            for ref, nid in t.nodes.items():
                xy = (c[0] + OFF[ref][0], c[1] + OFF[ref][1])
                assert node_at.setdefault(xy, nid) == nid
        best = None
        ports = [(tuple(T.edge_vertices[e]), p) for e, p in b["port_edges"]]
        for sym in SYMS:
            try:
                vmap = [node_at[tuple(round(v) for v in sym_vertex(xy, sym))] for xy in T.vertex_coords]
            except KeyError:
                continue
            if len(set(vmap)) != len(vmap):
                continue
            theirs = {
                frozenset(t.nodes[r] for r in PORT_DIRECTION_TO_NODEREFS[t.direction])
                for t in self.tiles.values()
                if isinstance(t, Port)
            }
            hits = sum(frozenset((vmap[a], vmap[c])) in theirs for (a, c), _ in ports)
            if best is None or hits > best[0]:
                best = (hits, sym, vmap)
        _, self.sym, self.vmap = best
        self.vinv = {n: v for v, n in enumerate(self.vmap)}
        # land tiles: our hex for each catanatron land coord, by the hex's corner set
        hex_of = {frozenset(self.vmap[v] for v in T.hex_vertices[h]): h for h in range(len(HEX_COORDS))}
        self.hex_tile, self.tile_hex = {}, {}
        for _cube, t in self.tiles.items():
            if isinstance(t, LandTile):
                h = hex_of[frozenset(t.nodes.values())]
                r = b["hex_resource"][h]
                t.resource = None if r < 0 else RESOURCES[r]
                t.number = None if r < 0 else b["hex_number"][h]
        # ports: every water/port tile becomes water, then ours are placed on the coast edge they sit on
        for cube, t in list(self.tiles.items()):
            if isinstance(t, Port):
                self.tiles[cube] = Water(t.nodes, t.edges)
        pid = 0
        for (a, c), p in ports:
            pair = {self.vmap[a], self.vmap[c]}
            for cube, t in self.tiles.items():
                if not isinstance(t, Water):
                    continue
                for d, (ra, rc) in PORT_DIRECTION_TO_NODEREFS.items():
                    if {t.nodes[ra], t.nodes[rc]} == pair:
                        land = add(cube, UNIT_VECTORS[d])
                        if isinstance(self.tiles.get(land), LandTile):
                            self.tiles[cube] = Port(pid, None if p == GENERIC else RESOURCES[p], d, t.nodes, t.edges)
                            pid += 1
                            break
                else:
                    continue
                break
            else:
                raise ValueError(f"no water tile for port edge {(a, c)}")
        self.map = CatanMap.from_tiles(self.tiles)
        self.ctx = rb.Ctx(self.map)
        self.lay = rb.layout(self.ctx)
        for tid, t in self.map.tiles_by_id.items():
            h = hex_of[frozenset(t.nodes.values())]
            self.hex_tile[h], self.tile_hex[tid] = tid, h
        self.edge_ours = {}
        for e, (a, c) in enumerate(T.edge_vertices):
            self.edge_ours[self.ctx.edge_idx[tuple(sorted((self.vmap[a], self.vmap[c])))]] = e
        self.edge_theirs = {v: k for k, v in self.edge_ours.items()}
        self.adj = [[] for _ in range(54)]
        for x, y in self.ctx.edges:
            self.adj[x].append(y)
            self.adj[y].append(x)


def components(bd, s, p):
    """catanatron's connected_components for seat p: nodes joined by p's roads, cut at other players' buildings."""
    own_edges = [bd.edge_theirs[e] for e, o in enumerate(s["edge_owner"]) if o == p]
    nodes = {bd.vmap[v] for v, o in enumerate(s["node_owner"]) if o == p}
    g = {}
    for e in own_edges:
        x, y = bd.ctx.edges[e]
        g.setdefault(x, []).append(y)
        g.setdefault(y, []).append(x)
        nodes |= {x, y}
    enemy = {bd.vmap[v] for v, o in enumerate(s["node_owner"]) if o >= 0 and o != p}
    seen, out = set(), []
    for n0 in sorted(nodes):
        if n0 in seen:
            continue
        comp, stack = set(), [n0]
        while stack:
            n = stack.pop()
            if n in comp:
                continue
            comp.add(n)
            if n in enemy:
                continue
            stack.extend(g.get(n, []))
        seen |= comp
        out.append(sorted(comp))
    return out


PROMPT = {
    0: "BUILD_INITIAL_SETTLEMENT",
    1: "BUILD_INITIAL_ROAD",
    2: "PLAY_TURN",
    3: "DISCARD",
    4: "MOVE_ROBBER",
    5: "MOVE_ROBBER",
    6: "PLAY_TURN",
    7: "PLAY_TURN",
    8: "DECIDE_TRADE",
    9: "DECIDE_ACCEPTEES",
}


def spec(bd, s):
    n = s["n"]
    vm = bd.vmap
    ph = s["phase"]
    owner, is_city = [-1] * 54, [False] * 54
    for v, o in enumerate(s["node_owner"]):
        if o >= 0:
            owner[vm[v]], is_city[vm[v]] = o, s["node_level"][v] == 2
    road_owner = [-1] * 72
    for e, o in enumerate(s["edge_owner"]):
        if o >= 0:
            road_owner[bd.edge_theirs[e]] = o
    buildable = sorted(n for n in bd.map.land_nodes if owner[n] < 0 and all(owner[m] < 0 for m in bd.adj[n]))

    def dv(c):
        out = [0] * 5
        for i, k in enumerate(c):
            out[DEV_TO_THEIRS[i]] = k
        return out

    trade = [0] * 11
    if s["offer"]:
        k, give, get = s["offer"]
        trade[give] = k
        trade[5 + get] = 1
        trade[10] = s["cur"]
    pub = s["public_vp"]
    return {
        "n": n,
        "hand": s["hand"],
        "devs": [dv(x) for x in s["dev"]],
        "played": [dv(x) for x in s["played"]],
        "owned_at_start": [
            [d - nw > 0 for d, nw in zip(dv(s["dev"][i]), dv(s["dev_new"][i]))][:4] + [False] for i in range(n)
        ],
        "vp": pub,
        "actual_vp": s["total_vp"],
        "roads_available": [x[0] for x in s["left"]],
        "settlements_available": [x[1] for x in s["left"]],
        "cities_available": [x[2] for x in s["left"]],
        "has_road": [s["lr"] == i for i in range(n)],
        "has_army": [s["la"] == i for i in range(n)],
        "has_rolled": [s["rolled"] and i == s["cur"] for i in range(n)],
        "has_played_dev": [s["dev_played"] and i == s["cur"] for i in range(n)],
        "longest_road_length": s["road_len"],
        "settlements": [
            [vm[v] for v, o in enumerate(s["node_owner"]) if o == i and s["node_level"][v] == 1] for i in range(n)
        ],
        "cities": [
            [vm[v] for v, o in enumerate(s["node_owner"]) if o == i and s["node_level"][v] == 2] for i in range(n)
        ],
        "roads": [[bd.edge_theirs[e] for e, o in enumerate(s["edge_owner"]) if o == i] for i in range(n)],
        "bank": s["bank"],
        "dev_deck": [DEV_TO_THEIRS[c] for c in s["deck"]],
        "owner": owner,
        "is_city": is_city,
        "road_owner": road_owner,
        "components": [components(bd, s, i) for i in range(n)],
        "buildable": buildable,
        "road_lengths": s["road_len"],
        "road_color": s["lr"],
        "road_length": s["road_len"][s["lr"]] if s["lr"] >= 0 else 0,
        "robber": bd.hex_tile[s["robber"]],
        "current_player": s["decision"],
        "current_turn": s["cur"],
        "prompt": PROMPT[ph],
        "initial_phase": ph in (0, 1),
        "is_discarding": ph == 3,
        "discard_counts": s["discard_left"],
        "is_moving_knight": ph in (4, 5) and s["knight"],
        "is_road_building": ph == 7,
        "free_roads": s["free_roads"],
        "num_turns": s["turn"],
        "discard_limit": 7,
        "vps_to_win": 10,
        "friendly_robber": False,
        "is_resolving_trade": ph in (8, 9),
        "current_trade": trade,
        "acceptees": [bool(s["answers"].get(str(i), False)) for i in range(n)],
        "spent_offers": [],
    }


def to_ours(bd, a):
    t, x, y, z = a
    if t in ("BUILD_SETTLEMENT", "BUILD_CITY"):
        return [t, bd.vinv[x], y, z]
    if t == "BUILD_ROAD":
        return [t, bd.edge_ours[x], y, z]
    if t == "MOVE_ROBBER":
        return [t, bd.tile_hex[x], y, z]
    if t == "PLAY_YEAR_OF_PLENTY":
        return [t, x, x if y < 0 else y, z]
    if t == "OFFER_TRADE":
        return [t, list(rb.unpack_bundle(x)), list(rb.unpack_bundle(y)), z]
    return [t, x, y, z]


def main():
    bd = None
    net = rust_value_net(NET)
    for line in sys.stdin:
        m = json.loads(line)
        if "board" in m:
            bd = Board(m["board"])
            out = {"ok": True}
        elif "values" in m:  # its win probability for every seat, each from that seat's own view
            s = m["values"]
            rs = catan_engine.State.from_spec(bd.ctx.map, spec(bd, s))
            out = {"values": [net.win_prob(rs, bd.lay, p) for p in range(s["n"])]}
        else:
            s = m["state"]
            rs = catan_engine.State.from_spec(bd.ctx.map, spec(bd, s))
            lay = bd.lay
            if s["phase"] in (8, 9):  # trade replies and picking a partner: its 1-ply net policy
                a = rs.trade_action(lay, net)
            else:
                k = m.get("trade_search", 3)
                a = rs.decide_vnet_trades(net, lay, 2, k, 0, 40 if k else 0, 2 if k else 0, 0, 20000, [])
            out = {"move": None if a is None else to_ours(bd, list(a))}
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
