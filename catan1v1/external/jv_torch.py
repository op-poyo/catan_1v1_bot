"""jvstokes's released net as a sparring opponent and benchmark: his ``catan.safetensors`` weights, read from his
checkout, loaded into our ``GraphNet`` (same shapes and parameter names)."""

from __future__ import annotations

import json
import struct

import numpy as np
import torch

from ..rl.graphnet import GraphNet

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


def load(path: str | None = None, device="cpu") -> GraphNet:
    import os

    from .jvstokes import JV_DIR

    path = path or os.path.join(JV_DIR, "weights", "catan.safetensors")
    with open(path + ".json") as f:
        cfg = json.load(f)["net"]
    assert not cfg.get("aux_heads") and not cfg.get("priv_critic") and cfg.get("layout", "dense") == "dense"
    net = GraphNet(**cfg)
    state = read_safetensors(path)
    net.load_state_dict(state, strict=True)
    return net.to(device).eval()
