"""Why does search help jvstokes's net more than ours? Two checks.

swap:  256-sim search vs jvstokes's net with the same search, where our side uses one net's move priors and the
       other net's win prediction (ours+ours, ours+jv, jv+ours). If ours+jv beats ours+ours, our win prediction
       is what limits our search.
calib: raw-net games ours vs jv; both nets predict the result of every position (same positions for both).
       Reports mean squared error vs the result and a calibration table, by game stage.

python -m catan1v1.rl.diag swap --model runs/sunL/best.pt --games 1000
python -m catan1v1.rl.diag calib --model runs/sunL/best.pt --games 1000
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from torch import nn

from ..external.jvstokes import E
from . import hexzero as H
from .gpu import DEV
from .jvsearch import make_player, match, search_player


class Hybrid(nn.Module):
    """Move priors from ``pol``, win prediction from ``val``."""

    def __init__(self, pol, val):
        super().__init__()
        self.pol, self.val = pol, val

    def forward(self, o):
        return self.pol(o)[0], self.val(o)[1]


def swap(a) -> None:
    ours, jv = H.load(a.model).eval(), H._JVNet().eval()
    res = {}
    for name, (p, v) in {"ours+ours": (ours, ours), "ours+jv": (ours, jv), "jv+ours": (jv, ours)}.items():
        if a.only and name not in a.only.split(","):
            continue
        net = p if p is v else Hybrid(p, v).eval()
        side = search_player(net, a.games, f"sims={a.sims}", a.threads)
        r = match(side, make_player(f"jvsearch:sims={a.sims}", None, a.games, a.threads), a.games, a.seed,
                  threads=a.threads)  # fmt: skip
        res[name] = r
        print(f"{name} (priors+win prediction) vs jv+jv, both {a.sims} sims:", H.fmt(r), f"{r['secs']}s", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


@torch.no_grad()
def calib(a) -> None:
    ours, jv = H.load(a.model).eval(), H._JVNet().eval()
    n = a.games
    env = E.VecEnv(n, seed=a.seed, threads=a.threads)
    obs, mask, player = env.reset()
    seat = (np.arange(n) % 2).astype(np.int32)
    res = np.full(n, -9)
    rec = {k: [] for k in ("g", "p", "t", "vo", "vj", "ours")}
    while (res == -9).any():
        live = res == -9
        idx = np.flatnonzero(live)
        o = torch.from_numpy(obs[idx]).to(DEV)
        m = torch.from_numpy(mask[idx]).to(DEV).bool()
        lo, vo = H.forward(ours, o, m)
        lj, vj = H.forward(jv, o, m)
        mine = player[idx] == seat[idx]
        acts = mask.argmax(1).astype(np.int32)
        acts[idx] = torch.where(torch.from_numpy(mine).to(DEV), lo.argmax(-1), lj.argmax(-1)).int().cpu().numpy()
        free = mask[idx].sum(1) >= 2
        for k, x in (("g", idx), ("p", player[idx]), ("t", np.asarray(env.turn)[idx]), ("vo", vo.cpu().numpy()),
                     ("vj", vj.cpu().numpy()), ("ours", mine)):  # fmt: skip
            rec[k].append(np.asarray(x)[free])
        obs, mask, player, done, info = env.step(acts)
        new = (done > 0) & live
        res[new] = info[new, 0]
    d = {k: np.concatenate(v) for k, v in rec.items()}
    w = res[d["g"]]
    z = np.where(w == d["p"], 1.0, np.where(w == 1 - d["p"], -1.0, 0.0))
    out = {"positions": len(z), "ours_win_rate": float(np.mean((res == seat) + 0.5 * ((res != 0) & (res != 1))))}
    print(f"{len(z)} positions from {n} games (ours raw vs jv raw: {100 * out['ours_win_rate']:.1f}%)")
    print("stage (turn)     n      mse ours  mse jv   mean |ours-jv|")
    for lo_t, hi_t in ((0, 10), (10, 30), (30, 50), (50, 70), (70, 999), (0, 999)):
        s = (d["t"] >= lo_t) & (d["t"] < hi_t)
        if s.any():
            r = [float(np.mean((d["vo"][s] - z[s]) ** 2)), float(np.mean((d["vj"][s] - z[s]) ** 2)),
                 float(np.mean(np.abs(d["vo"][s] - d["vj"][s])))]  # fmt: skip
            out[f"turn {lo_t}-{hi_t}"] = [int(s.sum()), *r]
            print(f"{lo_t:>3}-{hi_t:<4} {s.sum():>9} {r[0]:>9.4f} {r[1]:>8.4f} {r[2]:>9.4f}")
    print("calibration: predicted win prob bin -> actual win rate (ours | jv)")
    for name, v in (("ours", d["vo"]), ("jv", d["vj"])):
        p = (v + 1) / 2
        b = np.clip((p * 10).astype(int), 0, 9)
        row = [(float(p[b == i].mean()), float(((z[b == i] + 1) / 2).mean()), int((b == i).sum())) for i in range(10)
               if (b == i).any()]  # fmt: skip
        out[f"calib_{name}"] = row
        print(f"  {name:>4}: " + "  ".join(f"{100 * pp:.0f}->{100 * aa:.0f}" for pp, aa, _ in row))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m catan1v1.rl.diag")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("swap", "calib"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--games", type=int, default=1000)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--threads", type=int, default=8)
        p.add_argument("--out", default="")
    sub.choices["swap"].add_argument("--sims", type=int, default=256)
    sub.choices["swap"].add_argument("--only", default="", help="comma-separated subset of ours+ours,ours+jv,jv+ours")
    a = ap.parse_args(argv)
    {"swap": swap, "calib": calib}[a.cmd](a)


if __name__ == "__main__":
    main()
