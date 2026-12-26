"""Reply-aware setup search: every candidate placement (settlement and its road) is scored by the best answer of the
player who places next, down to ``widths`` placements, then by the net's value.

The net picks the candidates: at depth d, the ``widths[d]`` settlements it rates highest, each with up to ``roads``
of its roads. A placement's value is the max (our placements) or min (theirs) over the placements that follow it, so a
start the opponent can block with their next settlement and road scores what it is worth after that block.

As a setupmatch side: ``reply:w=10-8,r=3`` (``w`` the widths per placement, ``r`` the roads per settlement).
"""

from __future__ import annotations

import numpy as np
import torch

from ..core import engine as E

SETTLE, ROAD = E.PHASES.index("setup_settle"), E.PHASES.index("setup_road")


def _net_eval(net, games: list) -> tuple[np.ndarray, np.ndarray]:
    """Masked move logits and value, each for the player deciding in each game."""
    dev = next(net.parameters()).device
    obs = np.stack([g.obs(g.decision) for g in games]).astype(np.float32)
    mask = np.stack([g.legal() for g in games]).astype(bool)
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        lg, v = net(torch.from_numpy(obs).to(dev))[:2]
    lg = lg.float().cpu().numpy()
    lg[~mask] = -np.inf
    return lg, v.float().cpu().numpy().reshape(-1)


def _top(lg: np.ndarray, k: int) -> list[int]:
    ok = np.flatnonzero(np.isfinite(lg))
    return [int(a) for a in ok[np.argsort(-lg[ok])][:k]]


class _Node:
    __slots__ = ("g", "kids")

    def __init__(self, g):
        self.g, self.kids = g, []  # kids: (first action, node)


def _expand(net, nodes: list, width: int, roads: int) -> list:
    """Children of each node: its decider's ``width`` best settlements, each with its ``roads`` best roads (or just the
    roads when the settlement is already placed)."""
    pend = []  # (node, first action, game at its road)
    settle = [n for n in nodes if n.g.phase == SETTLE]
    if settle:
        lg, _ = _net_eval(net, [n.g for n in settle])
        for n, row in zip(settle, lg):
            for a in _top(row, width):
                h = n.g.clone()
                h.apply(a)
                pend.append((n, a, h))
    pend += [(n, None, n.g) for n in nodes if n.g.phase == ROAD]
    out = []
    at_road = [p for p in pend if p[2].phase == ROAD]
    if at_road:
        lg, _ = _net_eval(net, [h for _, _, h in at_road])
        for (n, a, h), row in zip(at_road, lg):
            for r in _top(row, roads):
                c = h.clone()
                c.apply(r)
                kid = _Node(c)
                n.kids.append((r if a is None else a, kid))
                out.append(kid)
    for n, a, h in pend:
        if h.phase != ROAD:  # the road was forced or the game moved on
            kid = _Node(h)
            n.kids.append((a, kid))
            out.append(kid)
    return out


def reply_search(net, game, widths=(10, 8), roads: int = 3) -> tuple[int, dict]:
    """The best move at a setup settlement or road for the player deciding, and each candidate's value for them."""
    me = game.decision
    root = _Node(game.clone())
    front = [root]
    for w in widths:
        front = _expand(net, [n for n in front if n.g.phase in (SETTLE, ROAD)], w, roads)
        if not front:
            break
    leaves, stack = [], [root]
    while stack:
        n = stack.pop()
        if n.kids:
            stack += [k for _, k in n.kids]
        else:
            leaves.append(n)
    val = {}
    if leaves:
        _, v = _net_eval(net, [n.g for n in leaves])
        for n, x in zip(leaves, v):
            val[id(n)] = float(x) if n.g.decision == me else -float(x)

    def back(n) -> float:
        if not n.kids:
            return val[id(n)]
        vs = [back(k) for _, k in n.kids]
        return max(vs) if n.g.decision == me else min(vs)

    scores: dict[int, float] = {}
    for a, k in root.kids:
        scores[a] = max(scores.get(a, -2.0), back(k))
    best = max(scores, key=scores.get)
    return best, scores


def reply_player(net, spec: str = ""):
    """A setupmatch side: ``reply_search`` at setup moves (other moves: the net's top move)."""
    kv = dict(x.split("=") for x in filter(None, spec.split(",")))
    widths = tuple(int(x) for x in kv.get("w", "10-8").split("-"))
    roads = int(kv.get("r", 3))

    def f(env, obs, mask, idx):
        st = env.get_flat_states(idx)
        out = np.zeros(len(idx), np.int32)
        for j, s in enumerate(st):
            g = E.Game(config=env.config)
            g.set_flat(s)
            if g.phase in (SETTLE, ROAD) and int(mask[idx[j]].sum()) > 1:
                out[j] = reply_search(net, g, widths, roads)[0]
            else:
                lg, _ = _net_eval(net, [g])
                out[j] = int(np.argmax(lg[0]))
        return out

    return f
