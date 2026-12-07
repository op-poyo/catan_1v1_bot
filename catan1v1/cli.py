"""Command line: ``catan1v1 serve`` and ``catan1v1 bench``."""

from __future__ import annotations

import argparse
import time

from .bots import BOTS, make_bot
from .rules import PRESETS, get_rules
from .simulate import match


def _bot(name: str, think: float, seed: int):
    if name == "mcts":
        return make_bot(name, time_limit=think, seed=seed)
    if name == "random":
        return make_bot(name, seed=seed)
    return make_bot(name)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="catan1v1")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("serve", help="run the web UI")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8000)

    bp = sub.add_parser("bench", help="play bot-vs-bot games")
    bp.add_argument("a", choices=sorted(BOTS))
    bp.add_argument("b", choices=sorted(BOTS))
    bp.add_argument("--games", type=int, default=20)
    bp.add_argument("--rules", default="colonist_1v1", choices=sorted(PRESETS))
    bp.add_argument("--think", type=float, default=0.5, help="MCTS seconds per decision")
    bp.add_argument("--seed", type=int, default=0)
    bp.add_argument("-v", "--verbose", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("catan1v1.server.app:app", host=args.host, port=args.port)
        return

    rules = get_rules(args.rules)
    t0 = time.perf_counter()
    wa, wb, d, results = match(
        _bot(args.a, args.think, args.seed),
        _bot(args.b, args.think, args.seed + 1),
        args.games,
        rules,
        seed=args.seed,
        verbose=args.verbose,
    )
    n = len(results)
    avg_turns = sum(r.turns for r in results) / max(1, n)
    print(f"{args.a} (A) vs {args.b} (B) over {n} games [{rules.name}]")
    print(f"  A wins: {wa} ({100 * wa / n:.0f}%)  B wins: {wb} ({100 * wb / n:.0f}%)  draws: {d}")
    print(f"  avg turns: {avg_turns:.1f}  total time: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
