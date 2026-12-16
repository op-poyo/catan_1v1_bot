"""HexNet plus three optional parts, each zero-initialised so an upgraded checkpoint plays identically at first.

- ``attn``: global self-attention over all corner and tile vectors after the listed blocks (1-based), so
  distant parts of the board see each other in one step instead of through 6 neighbour hops.
- ``aux``: extra prediction heads trained alongside PPO, as in jvstokes's design: final VP margin, turns left,
  final owner of every corner and road, and the opponent's hidden development cards.
- The opponent-card head doubles as a hand guesser: ``vp_belief`` turns it into the distribution of hidden
  VP cards that jvstokes's search uses when it samples the opponent's hand.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..external.jv_torch import NE, NN, HexNet, _mix
from ..external.jvstokes import E

VP_BINS = 31
N_DEV = len(E.DEV_CARDS)
OPP_DEV_CLASSES = 4
TURN_BIN_EDGES = np.array([0, 2, 4, 6, 9, 12, 16, 21, 28, 37, 50, 70])
N_AUX = VP_BINS + N_DEV * OPP_DEV_CLASSES + len(TURN_BIN_EDGES)
NODE_CLASSES, EDGE_CLASSES = 5, 3  # empty / my settlement, city / their settlement, city; empty / mine / theirs
VP_CARD = E.DEV_CARDS.index("vp")
_PRIV = E.LAYOUT["priv"]


class GlobalAttention(nn.Module):
    def __init__(self, d: int, heads: int = 4):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads)
        nn.init.zeros_(self.attn.out_proj.weight)
        nn.init.zeros_(self.attn.out_proj.bias)

    def forward(self, hn, ht):
        x = self.ln(torch.cat([hn, ht], 0))  # (tokens, batch, d)
        y, _ = self.attn(x, x, x, need_weights=False)
        return hn + y[: hn.shape[0]], ht + y[hn.shape[0] :]


class HexPlus(HexNet):
    def __init__(self, d=64, dg=128, hid=64, blocks=6, global_every=2, head=144, attn=(), aux=False, **_):
        super().__init__(d=d, dg=dg, hid=hid, blocks=blocks, global_every=global_every, head=head)
        self.attn_at = tuple(int(a) for a in attn)
        self.attn = nn.ModuleDict({str(a): GlobalAttention(d) for a in self.attn_at})
        self.has_aux = bool(aux)
        self.aux_detach = False  # train only the extra heads, leaving the shared layers alone (warm-up)
        if self.has_aux:
            self.o_aux = nn.Linear(head, N_AUX)
            self.o_node_aux, self.o_edge_aux = nn.Linear(d, NODE_CLASSES), nn.Linear(d, EDGE_CLASSES)
            for m in (self.o_aux, self.o_node_aux, self.o_edge_aux):
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, obs, aux: bool = False):
        from ..external.jv_torch import D

        B = obs.shape[0]
        i0, i1, i2 = D.node_size, D.node_size + D.edge_size, D.glob_offset
        xn = obs[:, :i0].reshape(B, NN, D.f_node).transpose(0, 1)
        xe = obs[:, i0:i1].reshape(B, NE, D.f_edge).transpose(0, 1)
        xt = obs[:, i1:i2].reshape(B, -1, D.f_tile).transpose(0, 1)
        xg = obs[:, i2:]
        m = {k: getattr(self, k).to(obs.dtype) for k in ("g2", "s2", "a_nt", "a_tn", "gab")}
        hn, ht, ze = self.emb_n(xn), self.emb_t(xt), self.emb_e(xe)
        g = self.emb_g2(self.ln_g0(F.gelu(self.emb_g1(xg))))
        for i, blk in enumerate(self.blocks, 1):
            hn, ht, g = blk(hn, ht, g, ze, m)
            if i in self.attn_at:
                hn, ht = self.attn[str(i)](hn, ht)
        an, at, ag = self.ln_n(hn), self.ln_t(ht), self.ln_g(g)
        c = self.h_glob(ag)[None]
        hnode = F.gelu(self.h_node(an) + c)
        hedge = F.gelu(self.h_edge(_mix(m["gab"], an)) + self.h_edgef(ze) + c)
        node = self.o_node(hnode).transpose(0, 1)
        edge = self.o_edge(hedge).transpose(0, 1)
        tile = self.o_tile(F.gelu(self.h_tile(at) + c)).transpose(0, 1)
        pool = self.ln_pool(torch.cat([an.mean(0), an.amax(0), at.mean(0), at.amax(0)], -1))
        z = F.gelu(self.t2(self.tln(F.gelu(self.t1(torch.cat([ag, pool], -1))))))
        logits = torch.cat([node[..., 0], node[..., 1], edge[..., 0], tile[..., 0], self.heads["o_glob"](z)], -1)
        value = torch.tanh(0.5 * self.heads["o_value"](z)[:, 0])
        if not aux:
            return logits, value
        out = {}
        if self.has_aux:
            if self.aux_detach:
                z, hnode, hedge = z.detach(), hnode.detach(), hedge.detach()
            a = self.o_aux(z)
            j = VP_BINS + N_DEV * OPP_DEV_CLASSES
            out["vp_margin"], out["turns_left"] = a[:, :VP_BINS], a[:, j:]
            out["opp_dev"] = a[:, VP_BINS:j].reshape(B, N_DEV, OPP_DEV_CLASSES)
            out["own_node"] = self.o_node_aux(hnode).transpose(0, 1)
            out["own_edge"] = self.o_edge_aux(hedge).transpose(0, 1)
        return logits, value, out


def opp_dev_class(priv: np.ndarray) -> np.ndarray:
    counts = np.rint((priv[:, _PRIV["opp_dev"]] + priv[:, _PRIV["opp_dev_new"]]) * 5).astype(np.int64)
    return np.minimum(counts, OPP_DEV_CLASSES - 1)


def turns_left_class(turns_left: np.ndarray) -> np.ndarray:
    return np.searchsorted(TURN_BIN_EDGES, np.maximum(turns_left, 0), side="right") - 1


def end_targets(done: np.ndarray, player: np.ndarray, turn: np.ndarray, finals: dict) -> dict:
    """Per-decision targets from the end of each game finished inside the rollout window ``(T, N)``.

    ``finals[(t, i)]`` is game ``i``'s final row if it ended at step ``t``; decisions whose game is still
    running at the end of the window get weight 0.
    """
    T, N = done.shape
    rec = np.full((T, N), -1, np.int64)
    keys = list(finals)
    lookup = {k: n for n, k in enumerate(keys)}
    cur = np.full(N, -1, np.int64)
    for t in range(T - 1, -1, -1):
        for i in np.flatnonzero(done[t] >= 0):
            cur[i] = lookup[(t, int(i))]
        rec[t] = cur
    out = {
        "vp": np.zeros((T, N), np.int64),
        "turns": np.zeros((T, N), np.int64),
        "node": np.zeros((T, N, E.NUM_NODES), np.int64),
        "edge": np.zeros((T, N, E.NUM_EDGES), np.int64),
        "w": (rec >= 0).astype(np.float32),
    }
    sel = np.nonzero(rec >= 0)
    if len(sel[0]):
        rows = np.stack([finals[k] for k in keys])[rec[sel]]
        tg = E.final_targets(rows, player[sel], turn[sel])
        out["vp"][sel] = tg["vp_margin"] + 15
        out["turns"][sel] = turns_left_class(tg["turns_left"])
        out["node"][sel] = tg["node"]
        out["edge"][sel] = tg["edge"]
    return out


def aux_loss(out: dict, tg: dict) -> torch.Tensor:
    """jvstokes's weights: VP margin 1, turns left 0.5, corners 1, roads 0.5, opponent cards 1."""
    w = tg["w"]
    nf = w.sum().clamp(min=1.0)

    def fin(x):
        return (x * w).sum() / nf

    ce = F.cross_entropy
    return (
        fin(ce(out["vp_margin"].float(), tg["vp"], reduction="none"))
        + 0.5 * fin(ce(out["turns_left"].float(), tg["turns"], reduction="none"))
        + fin(ce(out["own_node"].float().transpose(1, 2), tg["node"], reduction="none").mean(-1))
        + 0.5 * fin(ce(out["own_edge"].float().transpose(1, 2), tg["edge"], reduction="none").mean(-1))
        + ce(out["opp_dev"].float().transpose(1, 2), tg["dev"], reduction="none").mean()
    )


@torch.no_grad()
def vp_belief(net: HexPlus, obs: torch.Tensor) -> np.ndarray:
    """(B, OPP_DEV_CLASSES) probabilities of the opponent holding 0, 1, 2, 3+ hidden VP cards."""
    _, _, out = net(obs, aux=True)
    return torch.softmax(out["opp_dev"][:, VP_CARD].float(), -1).cpu().numpy().astype(np.float64)
