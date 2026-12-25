"""PyTorch re-implementation of jvstokes's released ``HexNet`` (dense layout) for batched GPU inference.

Used only as a sparring opponent and benchmark; weights are read from jvstokes's ``catan.safetensors``.
"""

from __future__ import annotations

import json
import struct

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..core import engine as E

D = E.OBS_V2
NN, NE, NT = D.num_nodes, D.num_edges, D.num_tiles
N_GLOBAL_ACTIONS = E.NUM_ACTIONS - E.A_BUYDEV


def _tables() -> dict:
    t = E.topology()
    edge_nodes = np.asarray(t["edge_nodes"], np.int64).reshape(NE, 2)
    tile_nodes = np.asarray(t["tile_nodes"], np.int64).reshape(NT, 6)
    deg = np.zeros(NN, np.float32)
    for a, b in edge_nodes:
        deg[a] += 1
        deg[b] += 1
    g2 = np.zeros((2 * NE, NN), np.float32)
    s2 = np.zeros((NN, 2 * NE), np.float32)
    for e, (a, b) in enumerate(edge_nodes):
        g2[e, b], g2[NE + e, a] = 1, 1
        s2[a, e], s2[b, NE + e] = 1 / deg[a], 1 / deg[b]
    a_nt = np.zeros((NN, NT), np.float32)
    for k, ring in enumerate(tile_nodes):
        a_nt[ring, k] = 1
    a_tn = a_nt.T / 6.0
    a_nt = a_nt / a_nt.sum(1, keepdims=True)
    gab = np.zeros((NE, NN), np.float32)
    gab[np.arange(NE), edge_nodes[:, 0]] = 1
    gab[np.arange(NE), edge_nodes[:, 1]] = 1
    return {"g2": g2, "s2": s2, "a_nt": a_nt, "a_tn": a_tn, "gab": gab}


def _mix(a, x):
    k, b, d = x.shape
    return (a @ x.reshape(k, b * d)).reshape(a.shape[0], b, d)


class HexBlock(nn.Module):
    def __init__(self, d: int, dg: int, hid: int, update_global: bool):
        super().__init__()
        self.ln_n, self.ln_t, self.ln_g = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(dg)
        self.self_n = nn.Linear(d, hid)
        self.msg_n = nn.Linear(d, hid, bias=False)
        self.tile_n = nn.Linear(d, hid, bias=False)
        self.self_t = nn.Linear(d, hid)
        self.node_t = nn.Linear(d, hid, bias=False)
        self.glob = nn.Linear(dg, hid, bias=False)
        self.out_n, self.out_t = nn.Linear(hid, d), nn.Linear(hid, d)
        self.update_global = update_global
        if update_global:
            self.ln_pool = nn.LayerNorm(4 * d)
            self.up_g = nn.Linear(4 * d, dg)

    def forward(self, hn, ht, g, ze, m):
        an, at, ag = self.ln_n(hn), self.ln_t(ht), self.ln_g(g)
        gb = self.glob(ag)[None]
        msgs = _mix(m["s2"], F.gelu(_mix(m["g2"], self.msg_n(an)) + torch.cat([ze, ze], 0)))
        un = self.self_n(an) + msgs + _mix(m["a_nt"], self.tile_n(at)) + gb
        ut = self.self_t(at) + _mix(m["a_tn"], self.node_t(an)) + gb
        hn = hn + self.out_n(F.gelu(un))
        ht = ht + self.out_t(F.gelu(ut))
        if self.update_global:
            pool = torch.cat([hn.mean(0), hn.amax(0), ht.mean(0), ht.amax(0)], -1)
            g = g + self.up_g(F.gelu(self.ln_pool(pool)))
        return hn, ht, g


class HexNet(nn.Module):
    """Returns (249 logits, value in [-1, 1]) for jvstokes v2 observations."""

    def __init__(self, d=64, dg=128, hid=64, blocks=6, global_every=2, head=144, **_):
        super().__init__()
        self.emb_n = nn.Linear(D.f_node, d)
        self.emb_t = nn.Linear(D.f_tile, d)
        self.emb_e = nn.Linear(D.f_edge, hid)
        self.emb_g1, self.ln_g0, self.emb_g2 = nn.Linear(D.f_glob, dg), nn.LayerNorm(dg), nn.Linear(dg, dg)
        self.blocks = nn.ModuleList(HexBlock(d, dg, hid, (i + 1) % global_every == 0) for i in range(blocks))
        self.ln_n, self.ln_t, self.ln_g = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(dg)
        self.h_glob = nn.Linear(dg, d, bias=False)
        self.h_node, self.o_node = nn.Linear(d, d), nn.Linear(d, 2)
        self.h_edge, self.h_edgef, self.o_edge = nn.Linear(d, d), nn.Linear(hid, d, bias=False), nn.Linear(d, 1)
        self.h_tile, self.o_tile = nn.Linear(d, d), nn.Linear(d, 1)
        self.ln_pool = nn.LayerNorm(4 * d)
        self.t1, self.tln, self.t2 = nn.Linear(dg + 4 * d, head), nn.LayerNorm(head), nn.Linear(head, head)
        self.heads = nn.ModuleDict({"o_glob": nn.Linear(head, N_GLOBAL_ACTIONS), "o_value": nn.Linear(head, 1)})
        for k, v in _tables().items():
            self.register_buffer(k, torch.from_numpy(v), persistent=False)

    def forward(self, obs):
        B = obs.shape[0]
        i0, i1, i2 = D.node_size, D.node_size + D.edge_size, D.glob_offset
        xn = obs[:, :i0].reshape(B, NN, D.f_node).transpose(0, 1)
        xe = obs[:, i0:i1].reshape(B, NE, D.f_edge).transpose(0, 1)
        xt = obs[:, i1:i2].reshape(B, NT, D.f_tile).transpose(0, 1)
        xg = obs[:, i2:]
        m = {k: getattr(self, k).to(obs.dtype) for k in ("g2", "s2", "a_nt", "a_tn", "gab")}
        hn, ht, ze = self.emb_n(xn), self.emb_t(xt), self.emb_e(xe)
        g = self.emb_g2(self.ln_g0(F.gelu(self.emb_g1(xg))))
        for blk in self.blocks:
            hn, ht, g = blk(hn, ht, g, ze, m)
        an, at, ag = self.ln_n(hn), self.ln_t(ht), self.ln_g(g)
        c = self.h_glob(ag)[None]
        node = self.o_node(F.gelu(self.h_node(an) + c)).transpose(0, 1)
        edge = self.o_edge(F.gelu(self.h_edge(_mix(m["gab"], an)) + self.h_edgef(ze) + c)).transpose(0, 1)
        tile = self.o_tile(F.gelu(self.h_tile(at) + c)).transpose(0, 1)
        pool = self.ln_pool(torch.cat([an.mean(0), an.amax(0), at.mean(0), at.amax(0)], -1))
        z = F.gelu(self.t2(self.tln(F.gelu(self.t1(torch.cat([ag, pool], -1))))))
        logits = torch.cat([node[..., 0], node[..., 1], edge[..., 0], tile[..., 0], self.heads["o_glob"](z)], -1)
        return logits, torch.tanh(0.5 * self.heads["o_value"](z)[:, 0])


_DT = {"F32": np.float32, "F16": np.float16, "BF16": None}


def read_safetensors(path: str) -> dict:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        raw = f.read()
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        a, b = info["data_offsets"]
        buf = raw[a:b]
        if info["dtype"] == "BF16":
            t = torch.frombuffer(bytearray(buf), dtype=torch.bfloat16).float()
        else:
            t = torch.from_numpy(np.frombuffer(buf, dtype=_DT[info["dtype"]]).copy()).float()
        out[name] = t.reshape(info["shape"])
    return out


def load(path: str | None = None, device="cpu") -> HexNet:
    import os

    from .jvstokes import JV_DIR

    path = path or os.path.join(JV_DIR, "weights", "catan.safetensors")
    with open(path + ".json") as f:
        cfg = json.load(f)["net"]
    assert not cfg.get("aux_heads") and not cfg.get("priv_critic") and cfg.get("layout", "dense") == "dense"
    net = HexNet(**cfg)
    state = read_safetensors(path)
    net.load_state_dict(state, strict=True)
    return net.to(device).eval()
