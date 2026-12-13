"""Summarise results/overnight/*.jsonl into results/overnight/REPORT.md."""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict

from catan1v1 import strategies as S

OUT = "results/overnight"


def load(name: str) -> list:
    path = os.path.join(OUT, f"{name}.jsonl")
    return [json.loads(x) for x in open(path)] if os.path.exists(path) else []


def se(p: float, n: int) -> float:
    return math.sqrt(max(p * (1 - p), 1e-9) / n)


def main() -> None:
    lines = ["# Overnight strategy search (C simulator)", ""]
    variants = load("variants")
    total_games = sum(r["games"] for r in variants)

    # 1. lean amounts per family
    fam = defaultdict(dict)
    jit = defaultdict(list)
    for r in variants:
        n = r["name"]
        if "~" in n:
            jit[n.split("@")[0].split("~")[0]].append(r["score"])
        elif "@" in n:
            f, amt = n.split("@")
            fam[f][float(amt)] = r["score"]
    base = next((r["score"] for r in variants if r["name"] == "baseline"), None)
    amts = sorted({a for d in fam.values() for a in d})
    n_games = variants[0]["games"] if variants else 1
    ci = 1.96 * se(0.5, n_games)
    lines += [f"## 1. Strategy archetypes vs a mixed pool ({n_games:,} games per entry, ±{ci:.1%})",
              "", f"Baseline (current heuristic): **{base:.1%}**", "",
              "| Strategy | " + " | ".join(f"lean {a:g}" for a in amts) + " | best jitter |",
              "|---|" + "---|" * (len(amts) + 1)]  # fmt: skip
    for f in sorted(fam, key=lambda f: -max(fam[f].values())):
        cells = []
        best_a = max(fam[f], key=fam[f].get)
        for a in amts:
            v = fam[f].get(a)
            cells.append("" if v is None else (f"**{v:.1%}**" if a == best_a else f"{v:.1%}"))
        lines.append(f"| {f} | " + " | ".join(cells) + f" | {max(jit[f]):.1%} |" if jit[f] else " |")
    lines.append("")

    # 2. round robin
    rr = load("roundrobin")
    if rr:
        table = defaultdict(dict)
        for r in rr:
            table[r["a"]][r["b"]] = r["score_a"]
            table[r["b"]][r["a"]] = 1 - r["score_a"]
        avg = {n: sum(v.values()) / len(v) for n, v in table.items()}
        lines += [f"## 2. Round robin ({len(avg)} entrants, {rr[0]['games']:,} games per pair)", "",
                  "| Rank | Entrant | Avg score |", "|---|---|---|"]  # fmt: skip
        for i, n in enumerate(sorted(avg, key=avg.get, reverse=True)):
            lines.append(f"| {i + 1} | {n} | {avg[n]:.1%} |")
        full = [n for n in table if n.endswith("@1.0")] + ["baseline"]
        header = " | ".join(x.replace("@1.0", "") for x in full)
        lines += ["", "Full-strength archetypes head to head (row's score vs column):", "",
                  f"| | {header} |", "|---|" + "---|" * len(full)]  # fmt: skip
        for a in full:
            cells = " | ".join("—" if a == b else f"{table[a].get(b, float('nan')):.0%}" for b in full)
            lines.append(f"| {a.replace('@1.0', '')} | {cells} |")
        lines.append("")
        total_games += sum(r["games"] for r in rr)

    # 3. search
    search = load("search")
    if search:
        runs = defaultdict(list)
        for r in search:
            runs[r["run"]].append(r)
        lines += ["## 3. Evolution-strategy search", "",
                  "| Start | Generations | First confirmed | Best confirmed |", "|---|---|---|---|"]  # fmt: skip
        for run, rs in runs.items():
            lines.append(f"| {run} | {len(rs)} | {rs[0]['confirmed']:.1%} | {max(x['confirmed'] for x in rs):.1%} |")
        lines.append("")

    champ_path = os.path.join(OUT, "champion.json")
    if os.path.exists(champ_path):
        ch = json.load(open(champ_path))
        p, b = ch["params"], S.baseline()
        lines += [f"## 4. Champion (from `{ch['from_run']}`, pool score {ch['confirmed_pool_score']:.1%})", "",
                  "| Parameter | Baseline | Champion | Change |", "|---|---|---|---|"]  # fmt: skip
        for k in b:
            pk = p.get(k, b[k])  # parameters added after the run keep their baseline value
            ch_ = pk / b[k] - 1 if b[k] else float("inf") if pk else 0.0
            mark = f"{ch_:+.0%}" if math.isfinite(ch_) else "new"
            lines.append(f"| {k} | {b[k]:.3g} | {pk:.3g} | {mark} |")
        lines.append("")

    final = load("final")
    if final:
        lines += ["## 5. Ablations (score vs search pool)", "", "| Ablation | Champion | Δ | Baseline | Δ |",
                  "|---|---|---|---|---|"]  # fmt: skip
        by = defaultdict(dict)
        for r in final:
            if "ablation" in r:
                by[r["ablation"] or "none (reference)"][r["who"]] = r
        for ab, d in by.items():
            c, bb = d.get("champion", {}), d.get("baseline", {})
            lines.append(f"| {ab} | {c.get('score', 0):.1%} | {c.get('delta', 0):+.1%} | "
                         f"{bb.get('score', 0):.1%} | {bb.get('delta', 0):+.1%} |")  # fmt: skip
        cvb = [r for r in final if r.get("who") == "champion_vs_baseline"]
        if cvb:
            r = cvb[0]
            lines += ["", f"Champion vs baseline, {r['games']:,} fresh games: **{r['score_a']:.2%}** "
                      f"(±{1.96 * se(r['score_a'], r['games']):.2%}), avg {r['avg_turns']:.1f} turns."]  # fmt: skip
            total_games += r["games"]
        lines.append("")

    pv = os.path.join(OUT, "python_validation.json")
    if os.path.exists(pv):
        lines += ["## 6. Champion in the Python engine vs every bot", "", "| Bot | Opponent | Games | Score | 95% CI |",
                  "|---|---|---|---|---|"]  # fmt: skip
        for r in json.load(open(pv)):
            lines.append(f"| {r['bot']} | {r['opponent']} | {r['games']} | {r['rate']:.1%} | "
                         f"{r['ci'][0]:.1%}–{r['ci'][1]:.1%} |")  # fmt: skip
        lines.append("")
    pool_path = os.path.join(OUT, "search_pool.json")
    if os.path.exists(pool_path):
        # each generation: 12 candidates + the mean at 5,000 games, then a 10,000-game confirmation, per pool member
        total_games += len(load("search")) * len(json.load(open(pool_path))) * (13 * 5000 + 10000)
    lines.insert(2, f"About {total_games / 1e6:.0f}M simulated games in total.\n")
    open(os.path.join(OUT, "REPORT.md"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
