"""Win-estimate accuracy on held-out searched positions (runs/teach shards): log-loss and squared error vs result."""

import sys

import numpy as np
import torch

from catan1v1.rl.gpu import DEV
from catan1v1.rl.hexzero import load

d = [np.load(f"runs/teach/data/shard_{i:03d}.npz") for i in (10, 11)]
obs = np.concatenate([x["obs"] for x in d])
z = np.concatenate([x["z"] for x in d]).astype(np.float64)
root = np.concatenate([x["root"] for x in d]).astype(np.float64)
phase = np.concatenate([x["phase"] for x in d])
for m in sys.argv[1:]:
    net = load(f"models/{m}.pt").eval()
    vs = []
    with torch.no_grad():
        for i in range(0, len(obs), 4096):
            o = torch.from_numpy(obs[i : i + 4096].astype(np.float32)).to(DEV)
            vs.append(net(o)[1].float().cpu().numpy())
    v = np.concatenate(vs).astype(np.float64)
    p, y = np.clip((v + 1) / 2, 1e-4, 1 - 1e-4), (z + 1) / 2
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    per = " ".join(f"ph{k}:{ll[phase == k].mean():.4f}" for k in np.unique(phase))
    print(
        f"{m}: logloss {ll.mean():.4f} | se {((v - z) ** 2).mean():.4f} | se_vs_search {((v - root) ** 2).mean():.4f}"
        f" | sign-acc {(np.sign(v) == np.sign(z))[z != 0].mean():.4f} | n {len(v)} | {per}"
    )
