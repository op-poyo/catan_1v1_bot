"""Summarise scripts/teacher_probe.py output: how far each search budget moves from our net, per phase."""

from __future__ import annotations

import json
import sys

import numpy as np


def main(path: str = "runs/teacher/probe.jsonl"):
    rows = [json.loads(line) for line in open(path)]
    sims = sorted(int(k[1:]) for k in rows[0] if k[0] == "s" and k[1:].isdigit())
    print(f"{'phase':6} {'n':>5} {'legal':>5} | " + " | ".join(
        f"s{s}: diff  TV   Qgain  =jv" for s in sims) + " | net=jv")  # fmt: skip
    for ph in ("setup", "early", "mid", "late", "all"):
        r = [x for x in rows if ph in ("all", x["phase"])]
        if not r:
            continue
        cells = []
        for s in sims:
            diff = np.mean([x[f"s{s}"] != x["net_top"] for x in r])
            tv = np.mean([0.5 * np.abs(np.array(x["net_p"]) - np.array(x[f"pol{s}"])).sum() for x in r])
            qg = []
            for x in r:
                a, q, nv = x["acts"], x[f"q{s}"], x[f"n{s}"]
                i, j = a.index(x[f"s{s}"]), a.index(x["net_top"])
                qg.append(q[i] - q[j] if nv[j] > 0 else 0.0)
            agree_jv = np.mean([x[f"s{s}"] == x["jv"] for x in r])
            cells.append(f"   {diff:5.1%} {np.mean(tv):.3f} {np.mean(qg):+.3f} {agree_jv:4.0%}")
        net_jv = np.mean([x["net_top"] == x["jv"] for x in r])
        legal = np.mean([x["legal"] for x in r])
        print(f"{ph:6} {len(r):5d} {legal:5.1f} |" + " |".join(cells) + f" | {net_jv:5.0%}")


if __name__ == "__main__":
    main(*sys.argv[1:])
