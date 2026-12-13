"""Targeted test positions: resource droughts with a reachable 2:1 port, and contested expansion spots.

Positions come from plain-net self-play. A fixed high-budget search with the reference net is the oracle: each
player is scored by how often it picks the oracle's move and by its regret in the oracle's completed Q values.

  python -m catan1v1.rl.probes build --out runs/probes.npz
  python -m catan1v1.rl.probes score --probes runs/probes.npz --net models/hex2_u425.pt --players plain,search:sims=256
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from ..external.jvstokes import E
from . import hexzero as H
from . import jvsearch as J
from .gpu import DEV

# isort: split
from catan import distill as DI
from catan import search as S

TOPO = E.topology()
NODE_TILES = [np.flatnonzero((TOPO["tile_nodes"] == n).any(1)) for n in range(E.NUM_NODES)]
NBR = [set() for _ in range(E.NUM_NODES)]
for a, b in TOPO["edge_nodes"]:
    NBR[a].add(int(b))
    NBR[b].add(int(a))
PIPS = np.array([0, 0, 1, 2, 3, 4, 5, 0, 5, 4, 3, 2, 1])
MAIN = E.PHASES.index("main")
DROUGHT_RES = (0, 4)  # brick, ore


def production(s: dict, p: int) -> np.ndarray:
    out = np.zeros(5)
    for n in np.flatnonzero(s["node_owner"] == p):
        for t in NODE_TILES[n]:
            if s["tile_res"][t] < 5:
                out[s["tile_res"][t]] += PIPS[s["tile_num"][t]] * s["node_level"][n]
    return out


def reach(s: dict, p: int, steps: int) -> dict[int, int]:
    """Road distance from ``p``'s network to each node, through nodes not owned by the opponent."""
    eo, no = s["edge_owner"], s["node_owner"]
    start = {int(n) for n in np.flatnonzero(no == p)}
    for e in np.flatnonzero(eo == p):
        start |= {int(x) for x in TOPO["edge_nodes"][e]}
    dist = dict.fromkeys(start, 0)
    frontier = list(start)
    for d in range(1, steps + 1):
        nxt = []
        for a in frontier:
            if no[a] not in (-1, p):
                continue
            for b in NBR[a]:
                if b not in dist:
                    dist[b] = d
                    nxt.append(b)
        frontier = nxt
    return dist


def open_spots(s: dict) -> set[int]:
    no = s["node_owner"]
    return {n for n in range(E.NUM_NODES) if no[n] == -1 and all(no[m] == -1 for m in NBR[n])}


def classify(s: dict) -> list[str]:
    p = int(s["decision"])
    kinds = []
    spots = open_spots(s)
    mine, theirs = reach(s, p, 2), reach(s, 1 - p, 2)
    prod = production(s, p)
    for r in DROUGHT_RES:
        if prod[r] <= 1 and s[f"p{p}_ratio"][r] > 2:
            if any(s["node_port"][n] == r and n in mine for n in spots):
                kinds.append("drought")
                break
    if any(n in mine and n in theirs and mine[n] >= 1 for n in spots):
        kinds.append("contested")
    return kinds


def build(out: str, games: int, per_kind: int, net_path: str, seed: int) -> None:
    net = H.load(net_path).eval()
    found: dict[str, list] = {"drought": [], "contested": []}
    rng = np.random.default_rng(seed)
    for gi in range(games):
        g = E.Game(seed=seed + gi)
        while not g.over:
            jm = g.legal().astype(bool)
            if jm.sum() > 1:
                if g.phase == MAIN and jm.sum() >= 3 and rng.random() < 0.25:
                    s = g.state()
                    for k in classify(s):
                        if len(found[k]) < per_kind:
                            found[k].append(E.encode_state(s))
                with torch.no_grad():
                    o = torch.from_numpy(g.obs(g.decision, version=2)[None].astype(np.float32)).to(DEV)
                    lg, _ = net(o)
                lg = lg.float().cpu().numpy()[0]
                lg[~jm] = -1e9
                g.apply(int(lg.argmax()))
            else:
                g.apply(int(jm.argmax()))
        if all(len(v) >= per_kind for v in found.values()):
            break
    print({k: len(v) for k, v in found.items()}, f"from {gi + 1} games")
    np.savez_compressed(out, **{k: np.stack(v) for k, v in found.items() if v})


def games_from(states: np.ndarray) -> list[E.Game]:
    out = []
    for i, st in enumerate(states):
        g = E.Game(seed=10_000 + i)
        g.set_state(E.decode_state(st))
        out.append(g)
    return out


def searched(net, gs: list[E.Game], spec: str) -> tuple[np.ndarray, list[dict]]:
    pool = S.SearchPool(len(gs), J.search_config(spec))
    for i, g in enumerate(gs):
        pool.set_root(i, g, g.decision)
    pool.run(J.TorchEvaluator(net))
    res = [pool.result(i) for i in range(len(gs))]
    for i, r in enumerate(res):
        r["root_value"] = pool.stats(i)["root_value"]
    return np.array([r["action"] for r in res]), res


def plain_actions(net, gs: list[E.Game]) -> np.ndarray:
    o = np.stack([g.obs(g.decision, version=2) for g in gs]).astype(np.float32)
    m = np.stack([g.legal() for g in gs]).astype(bool)
    with torch.no_grad():
        lg, _ = net(torch.from_numpy(o).to(DEV))
    lg = lg.float().cpu().numpy()
    lg[~m] = -1e9
    return lg.argmax(1)


def score(probes: str, net_path: str, players: list[str], oracle: str, oracle_net: str) -> None:
    data = np.load(probes)
    net, onet = H.load(net_path).eval(), H.load(oracle_net).eval()
    for kind in data.files:
        gs = games_from(data[kind])
        _, ores = searched(onet, gs, oracle)
        o = np.stack([g.obs(g.decision, version=2) for g in gs]).astype(np.float32)
        m = np.stack([g.legal() for g in gs]).astype(bool)
        with torch.no_grad():
            prior = onet(torch.from_numpy(o).to(DEV))[0].float().cpu().numpy()
        qc = DI.completed_q(np.stack([r["q"] for r in ores]), np.stack([r["visits"] for r in ores]), prior, m,
                            np.array([r["root_value"] for r in ores]))  # fmt: skip
        qc = np.where(m, qc, -np.inf)
        best = qc.argmax(1)
        line = [f"{kind} (n={len(gs)}):"]
        for pl in players:
            name, _, spec = pl.partition(":")
            acts = plain_actions(net, gs) if name == "plain" else searched(net, gs, spec)[0]
            regret = qc[np.arange(len(gs)), best] - qc[np.arange(len(gs)), acts]
            line.append(f"{pl} agree {np.mean(acts == best):.1%} regret {regret.mean():.4f}")
        print("  ".join(line), flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m catan1v1.rl.probes")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", default="runs/probes.npz")
    b.add_argument("--games", type=int, default=400)
    b.add_argument("--per-kind", type=int, default=200)
    b.add_argument("--net", default="models/hex2_u425.pt")
    b.add_argument("--seed", type=int, default=7)
    s = sub.add_parser("score")
    s.add_argument("--probes", default="runs/probes.npz")
    s.add_argument("--net", default="models/hex2_u425.pt")
    s.add_argument("--players", default="plain,search:sims=256")
    s.add_argument("--oracle", default="sims=2048")
    s.add_argument("--oracle-net", default="models/hex2_u425.pt")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.out, a.games, a.per_kind, a.net, a.seed)
    else:
        score(a.probes, a.net, a.players.split(","), a.oracle, a.oracle_net)


if __name__ == "__main__":
    main()
