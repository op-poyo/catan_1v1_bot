"""Residual MLP policy/value net exported to numpy, and the bot that plays it without torch.

``catan1v1.rl.gpu`` trains the net; ``export_npz`` writes the weights so that the bot runs anywhere
numpy is available (e.g. jvstokes's virtualenv for head-to-head matches).
"""

from __future__ import annotations

import os

import numpy as np

from ..bots.base import Bot
from ..game import Action, GameState
from .action_space import ACTION_INDEX, NUM_ACTIONS, index_to_action
from .encoding import encode

# obs layout (see rl/encoding.py): hexes 19x8, vertices 54x10, edges 72x2, then global features
HEX_END, V_END, E_END = 19 * 8, 19 * 8 + 54 * 10, 19 * 8 + 54 * 10 + 72 * 2


def board_features(obs, S, cat):
    """Topology-derived features the flat encoding leaves implicit (works on torch tensors or numpy arrays).

    Per vertex: pips of each adjacent resource, robbed pips, occupied neighbours, adjacent own/opponent roads.
    Global: each player's production per resource and own port access.
    """
    b = obs.shape[0]
    hx = obs[:, :HEX_END].reshape(b, 19, 8)
    vx = obs[:, HEX_END:V_END].reshape(b, 54, 10)
    ex = obs[:, V_END:E_END].reshape(b, 72, 2)
    pips = hx[..., 6:7]
    vprod = S["Svh"] @ (hx[..., :5] * pips)
    vrob = S["Svh"] @ (hx[..., 7:8] * pips)
    nocc = S["Svv"] @ vx[..., :4].sum(-1, keepdims=True)
    roads = S["Sve"] @ ex
    mine = vx[..., 0:1] + 2 * vx[..., 1:2]
    theirs = vx[..., 2:3] + 2 * vx[..., 3:4]
    ports = ((vx[..., 0:1] + vx[..., 1:2]) * vx[..., 4:10]).sum(1)
    parts = [vprod, vrob, nocc, roads]
    flat = [x.reshape(b, -1) for x in parts]
    return cat([obs, *flat, (mine * vprod).sum(1), (theirs * vprod).sum(1), ports])


class NpzNet:
    """Numpy forward pass of ``gpu.PVNet`` weights saved by ``gpu.export_npz``."""

    def __init__(self, path: str) -> None:
        z = np.load(path)
        self.graph = "arch_graph" in z.files
        self.blocks = int(z["arch_graph"] if self.graph else z["blocks"])
        self.w = {k: z[k].astype(np.float32) for k in z.files if k not in ("blocks", "arch_graph")}

    def __call__(self, obs: np.ndarray):
        if self.graph:
            return self._graph(obs)
        w = self.w
        if "Svh" in w:
            o2 = obs.reshape(-1, obs.shape[-1])
            obs = board_features(o2, w, lambda xs: np.concatenate(xs, -1))[0 if obs.ndim == 1 else slice(None)]
        x = (obs - w["mean"]) / w["std"]
        h = np.maximum(x @ w["inp.w"] + w["inp.b"], 0.0)
        for i in range(self.blocks):
            y = np.maximum(h @ w[f"b{i}.0.w"] + w[f"b{i}.0.b"], 0.0)
            h = np.maximum(h + y @ w[f"b{i}.1.w"] + w[f"b{i}.1.b"], 0.0)
        return h @ w["pi.w"] + w["pi.b"], np.tanh(h @ w["v.w"] + w["v.b"])[..., 0]

    def _graph(self, obs: np.ndarray):
        w = self.w

        def lin(x, k):
            return x @ w[k + ".weight"].T + w[k + ".bias"]

        def relu(x):
            return np.maximum(x, 0.0)

        x = ((obs - w["mean"]) / w["std"]).reshape(-1, obs.shape[-1])
        n = x.shape[0]
        he, ve, ee = 19 * 8, 19 * 8 + 54 * 10, 19 * 8 + 54 * 10 + 72 * 2
        h = lin(x[:, :he].reshape(n, 19, 8), "emb_h") + w["pos_h"]
        v = lin(x[:, he:ve].reshape(n, 54, 10), "emb_v") + w["pos_v"]
        e = lin(x[:, ve:ee].reshape(n, 72, 2), "emb_e") + w["pos_e"]
        g = lin(x[:, ee:], "emb_g")
        d = h.shape[-1]
        for i in range(self.blocks):
            p = f"blocks.{i}."
            pv = lin(v, p + "p_v")
            ph = h @ w[p + "p_h.weight"].T
            pe = e @ w[p + "p_e.weight"].T
            pg = lin(g, p + "p_g")
            pooled = np.concatenate([pv[..., :d].mean(1), ph[..., :d].mean(1), pe[..., :d].mean(1)], -1)
            pool = pooled @ w[p + "p_pool.weight"].T
            uv = pv[..., :d] + w["Avv"] @ pv[..., d : 2 * d] + w["Avh"] @ ph[..., d:] + w["Ave"] @ pe[..., d:]
            uh = ph[..., :d] + w["Ahv"] @ pv[..., 2 * d : 3 * d]
            ue = pe[..., :d] + w["Aev"] @ pv[..., 3 * d :]
            v = v + lin(relu(uv + pg[:, None, :d]), p + "v_out")
            h = h + lin(relu(uh + pg[:, None, d : 2 * d]), p + "h_out")
            e = e + lin(relu(ue + pg[:, None, 2 * d : 3 * d]), p + "e_out")
            g = g + lin(relu(pg[:, 3 * d :] + pool), p + "g_out")
        lv, le, lh, lg = lin(v, "head_v"), lin(e, "head_e")[..., 0], lin(h, "head_h")[..., 0], lin(g, "head_g")
        logits = np.concatenate([lv[..., 0], le, lv[..., 1], lg[:, :29], lh, lg[:, 29:]], -1)
        val = np.tanh(lin(relu(lin(g, "value1")), "value2"))[..., 0]
        if obs.ndim == 1:
            return logits[0], val[0]
        return logits, val


class NetBot(Bot):
    """Plays the highest-probability legal move of an exported net."""

    name = "net"

    def __init__(self, path: str | None = None) -> None:
        self.path = path or os.path.join(os.path.dirname(__file__), "..", "..", "models", "ppo.npz")
        self.net = None

    def __getstate__(self):
        return {**self.__dict__, "net": None}

    def decide(self, state: GameState) -> Action:
        acts = state.legal_actions()
        idx = [ACTION_INDEX[a] for a in acts if a in ACTION_INDEX]
        if len(idx) <= 1:
            return index_to_action(idx[0]) if idx else acts[0]
        if self.net is None:
            self.net = NpzNet(self.path)
        logits, _ = self.net(np.asarray(encode(state, state.decider()), np.float32))
        masked = np.full(NUM_ACTIONS, -np.inf, np.float32)
        masked[idx] = logits[idx]
        return index_to_action(int(masked.argmax()))
