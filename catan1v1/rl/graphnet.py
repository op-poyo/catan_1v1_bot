"""Our board-graph policy/value network over v2 observations.

The board is three sets of vectors: 54 corners, 72 roads and 19 tiles, plus one global vector. Each residual block
lets every corner hear its neighbouring corners (through the road between them), its tiles and the global vector,
and every tile hear its corners; every ``global_every``-th block also pools the board back into the global vector.
``attn`` adds board-wide self-attention after the listed blocks; ``aux`` adds the extra prediction heads used by
``hexplus``. Output: 249 move logits and a value in [-1, 1].
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..core import engine as E

OBS = E.OBS_V2
N_NODE, N_EDGE, N_TILE = OBS.num_nodes, OBS.num_edges, OBS.num_tiles
N_GLOBAL_MOVES = E.NUM_ACTIONS - E.A_BUYDEV
GRAPH = ("g2", "s2", "a_nt", "a_tn", "gab")


def graph_operators() -> dict[str, np.ndarray]:
    """Dense averaging/gather matrices over the board graph (applied along the first, per-item axis).

    g2: corner -> each road's two directed ends; s2: directed road ends -> their corner (mean);
    a_nt: tiles -> corner (mean); a_tn: corners -> tile (mean); gab: the two corners -> road (sum)."""
    topo = E.topology()
    ends = np.asarray(topo["edge_nodes"], np.int64).reshape(N_EDGE, 2)
    rings = np.asarray(topo["tile_nodes"], np.int64).reshape(N_TILE, 6)
    degree = np.bincount(ends.ravel(), minlength=N_NODE).astype(np.float32)
    e = np.arange(N_EDGE)
    to_dir = np.zeros((2 * N_EDGE, N_NODE), np.float32)
    to_dir[e, ends[:, 1]] = 1
    to_dir[N_EDGE + e, ends[:, 0]] = 1
    from_dir = np.zeros((N_NODE, 2 * N_EDGE), np.float32)
    from_dir[ends[:, 0], e] = 1 / degree[ends[:, 0]]
    from_dir[ends[:, 1], N_EDGE + e] = 1 / degree[ends[:, 1]]
    member = np.zeros((N_NODE, N_TILE), np.float32)
    for t, ring in enumerate(rings):
        member[ring, t] = 1
    road = np.zeros((N_EDGE, N_NODE), np.float32)
    road[e, ends[:, 0]] = road[e, ends[:, 1]] = 1
    return {"g2": to_dir, "s2": from_dir, "a_nt": member / member.sum(1, keepdims=True), "a_tn": member.T / 6.0,
            "gab": road}  # fmt: skip


def spread(op: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """``op`` (out_items, in_items) applied to ``x`` (in_items, batch, dim)."""
    n, b, d = x.shape
    return (op @ x.reshape(n, b * d)).reshape(op.shape[0], b, d)


def board_pool(nodes: torch.Tensor, tiles: torch.Tensor) -> torch.Tensor:
    return torch.cat([nodes.mean(0), nodes.amax(0), tiles.mean(0), tiles.amax(0)], -1)


class Block(nn.Module):
    def __init__(self, d: int, dg: int, hid: int, update_global: bool):
        super().__init__()
        self.ln_n, self.ln_t, self.ln_g = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(dg)
        self.self_n, self.self_t = nn.Linear(d, hid), nn.Linear(d, hid)
        self.msg_n, self.tile_n, self.node_t = (nn.Linear(d, hid, bias=False) for _ in range(3))
        self.glob = nn.Linear(dg, hid, bias=False)
        self.out_n, self.out_t = nn.Linear(hid, d), nn.Linear(hid, d)
        self.update_global = update_global
        if update_global:
            self.ln_pool, self.up_g = nn.LayerNorm(4 * d), nn.Linear(4 * d, dg)

    def forward(self, nodes, tiles, glob, road_feat, ops):
        n, t, g = self.ln_n(nodes), self.ln_t(tiles), self.ln_g(glob)
        shared = self.glob(g)[None]
        directed = F.gelu(spread(ops["g2"], self.msg_n(n)) + torch.cat([road_feat, road_feat], 0))
        node_in = self.self_n(n) + spread(ops["s2"], directed) + spread(ops["a_nt"], self.tile_n(t)) + shared
        tile_in = self.self_t(t) + spread(ops["a_tn"], self.node_t(n)) + shared
        nodes = nodes + self.out_n(F.gelu(node_in))
        tiles = tiles + self.out_t(F.gelu(tile_in))
        if self.update_global:
            glob = glob + self.up_g(F.gelu(self.ln_pool(board_pool(nodes, tiles))))
        return nodes, tiles, glob


class BoardAttention(nn.Module):
    """Self-attention over all corner and tile vectors; zero-initialised output, so adding it changes nothing."""

    def __init__(self, d: int, heads: int = 4):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads)
        nn.init.zeros_(self.attn.out_proj.weight)
        nn.init.zeros_(self.attn.out_proj.bias)

    def forward(self, nodes, tiles):
        x = self.ln(torch.cat([nodes, tiles], 0))
        y, _ = self.attn(x, x, x, need_weights=False)
        return nodes + y[: len(nodes)], tiles + y[len(nodes) :]


class GraphNet(nn.Module):
    def __init__(self, d=64, dg=128, hid=64, blocks=6, global_every=2, head=144, attn=(), **_):
        super().__init__()
        self.emb_n, self.emb_t, self.emb_e = (
            nn.Linear(OBS.f_node, d),
            nn.Linear(OBS.f_tile, d),
            nn.Linear(OBS.f_edge, hid),
        )
        self.emb_g1, self.ln_g0, self.emb_g2 = nn.Linear(OBS.f_glob, dg), nn.LayerNorm(dg), nn.Linear(dg, dg)
        self.blocks = nn.ModuleList(Block(d, dg, hid, (i + 1) % global_every == 0) for i in range(blocks))
        self.attn_at = tuple(int(a) for a in attn)
        self.attn = nn.ModuleDict({str(a): BoardAttention(d) for a in self.attn_at})
        self.ln_n, self.ln_t, self.ln_g = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(dg)
        self.h_glob = nn.Linear(dg, d, bias=False)
        self.h_node, self.o_node = nn.Linear(d, d), nn.Linear(d, 2)
        self.h_edge, self.h_edgef, self.o_edge = nn.Linear(d, d), nn.Linear(hid, d, bias=False), nn.Linear(d, 1)
        self.h_tile, self.o_tile = nn.Linear(d, d), nn.Linear(d, 1)
        self.ln_pool = nn.LayerNorm(4 * d)
        self.t1, self.tln, self.t2 = nn.Linear(dg + 4 * d, head), nn.LayerNorm(head), nn.Linear(head, head)
        self.heads = nn.ModuleDict({"o_glob": nn.Linear(head, N_GLOBAL_MOVES), "o_value": nn.Linear(head, 1)})
        for name, op in graph_operators().items():
            self.register_buffer(name, torch.from_numpy(op), persistent=False)

    def trunk(self, obs):
        """Final corner/road/tile/global features and the pooled head input ``z``."""
        b = obs.shape[0]
        cut = np.cumsum([N_NODE * OBS.f_node, N_EDGE * OBS.f_edge, N_TILE * OBS.f_tile])
        parts = (obs[:, : cut[0]], obs[:, cut[0] : cut[1]], obs[:, cut[1] : cut[2]])
        xn, xe, xt = (p.reshape(b, -1, f).transpose(0, 1) for p, f in zip(parts, (OBS.f_node, OBS.f_edge, OBS.f_tile)))
        ops = {k: getattr(self, k).to(obs.dtype) for k in GRAPH}
        nodes, tiles, road_feat = self.emb_n(xn), self.emb_t(xt), self.emb_e(xe)
        glob = self.emb_g2(self.ln_g0(F.gelu(self.emb_g1(obs[:, cut[2] :]))))
        for i, blk in enumerate(self.blocks, 1):
            nodes, tiles, glob = blk(nodes, tiles, glob, road_feat, ops)
            if i in self.attn_at:
                nodes, tiles = self.attn[str(i)](nodes, tiles)
        n, t, g = self.ln_n(nodes), self.ln_t(tiles), self.ln_g(glob)
        shared = self.h_glob(g)[None]
        hnode = F.gelu(self.h_node(n) + shared)
        hedge = F.gelu(self.h_edge(spread(ops["gab"], n)) + self.h_edgef(road_feat) + shared)
        htile = F.gelu(self.h_tile(t) + shared)
        z = F.gelu(self.t2(self.tln(F.gelu(self.t1(torch.cat([g, self.ln_pool(board_pool(n, t))], -1))))))
        return hnode, hedge, htile, z

    def policy_value(self, hnode, hedge, htile, z):
        node = self.o_node(hnode).transpose(0, 1)
        moves = [node[..., 0], node[..., 1], self.o_edge(hedge)[..., 0].T, self.o_tile(htile)[..., 0].T]
        logits = torch.cat([*moves, self.heads["o_glob"](z)], -1)
        return logits, torch.tanh(0.5 * self.heads["o_value"](z)[:, 0])

    def forward(self, obs):
        return self.policy_value(*self.trunk(obs))
