"""Local helper for the overlay extension (Colonist and VINCO): receives game data, returns the model's advice.

Run: python -m catan1v1.colonist.server [--model models/net_a2.pt] [--port 8765]
Colonist game messages are saved locally, one file per game (JSON lines), to the `games` folder next to the program
(CATAN_ADVISOR_GAMES=<folder> to change it, =0 to turn it off), so finished games can be replayed and reviewed.
Login and chat traffic is never decoded or kept. Nothing is ever sent to either site.
If advice fails, the error is shown in the panel and the traceback printed here. CATAN_ADVISOR_DUMP=<file> also
saves the failing Colonist game state to that file, so the failure can be replayed.
VINCO (catan.dcog.com) support is off unless CATAN_ADVISOR_VINCO=1.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import threading
import time
import traceback

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from .advisor import DEFAULT_MODEL, Advisor
from .luck import Luck
from .review import Review
from .state import ColonistGame
from .svg import render
from .vinco import VincoGame
from .wire import game_message


def _failed(e: Exception, where: str) -> dict:
    traceback.print_exc(file=sys.stderr)
    return {"ok": False, "error": f"advisor error at {where}: {type(e).__name__}: {e}"}


def games_folder() -> str:
    """``games`` next to the exe, or in the current folder when run from source."""
    base = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.getcwd()
    return os.path.join(base, "games")


def load_game(path: str) -> list[dict]:
    """The messages of one saved game, in order (feed them to a fresh ``ColonistGame``)."""
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def create_app(model: str = DEFAULT_MODEL) -> FastAPI:
    app = FastAPI()
    app.add_middleware(CORSMiddleware, allow_origin_regex=r"chrome-extension://.*|https://colonist\.io|https://catan\.dcog\.com",
                       allow_methods=["*"], allow_headers=["*"])  # fmt: skip
    adv = Advisor(model)
    game = ColonistGame()
    review = Review()
    luck = Luck()
    lock = threading.Lock()
    trace = os.environ.get("CATAN_ADVISOR_TRACE")  # optional: append one line of advice per update (no game data)
    dump = os.environ.get("CATAN_ADVISOR_DUMP")  # optional: save the game state when advice fails
    games_dir = os.environ.get("CATAN_ADVISOR_GAMES", games_folder())
    saved = {"id": None, "file": None}

    def save(m: dict) -> None:
        """Append one game message to the current game's file (a new file for each new game or reload)."""
        if games_dir == "0":
            return
        try:
            if saved["id"] != game.game_id or saved["file"] is None:
                os.makedirs(games_dir, exist_ok=True)
                saved["id"] = game.game_id
                saved["file"] = os.path.join(games_dir, time.strftime("%Y%m%d-%H%M%S") + f"-{game.game_id}.jsonl")
            with open(saved["file"], "a") as f:
                f.write(json.dumps(m, default=str) + "\n")
        except OSError as e:
            print(f"could not save the game: {e}", file=sys.stderr)

    def where() -> str:
        try:
            cs, ps = game.gs["currentState"], game.gs["playerStates"]
            acts = "/".join(str(ps[str(c)].get("actionState")) for c in game.order)
            return f"turn state {cs.get('turnState')}, action states {acts}"
        except Exception:
            return "unknown state"

    def advise() -> dict:
        try:
            return adv.advise(game)
        except Exception as e:
            out = _failed(e, where())
            if dump and game.ready:
                with open(dump, "w") as f:
                    json.dump({"me": game.me, "order": game.order, "settings": game.settings, "gameState": game.gs}, f)
                out["error"] += f" (state saved to {dump})"
            return out

    def set_sims(body: dict) -> None:
        """The panel's strength buttons: search sims per move (0 = the net alone)."""
        if isinstance(body.get("sims"), int):
            adv.sims = max(0, min(2000, body["sims"]))

    last: dict = {"ok": False, "error": "waiting for a Colonist game (open or reload the game tab)"}

    @app.post("/frames")
    async def frames(req: Request):
        body = await req.json()
        with lock:
            set_sims(body)
            changed = False
            for b64 in body.get("frames", []):
                try:
                    m = game_message(base64.b64decode(b64))
                    if m is not None:
                        changed |= game.feed(m)
                        if game.ready:
                            save(m)
                except Exception as e:
                    last.clear()
                    last.update(_failed(e, "reading a game message"))
                    return last
            if changed or body.get("refresh"):
                last.clear()
                last.update(advise())
                if game.ready:
                    try:
                        last["review"] = review.update(game, last)
                    except Exception as e:
                        last["review_error"] = str(e)
                    try:
                        last["luck"] = luck.update(game, last)
                    except Exception as e:  # the advice still stands without the luck report
                        last["luck_error"] = str(e)
                if game.ready:
                    try:
                        extra = [(b["i"], b, col) for key, col in (("options", game.me), ("threats", game.opp))
                                 for r in last.get(key) or [] for b in r.get("best", []) if "i" in b]  # fmt: skip
                        last["svg"] = render(game, last.get("moves") or [], last.get("line"), extra)
                    except Exception as e:  # the panel still works without the map
                        last["svg_error"] = str(e)
                if trace:
                    with open(trace, "a") as f:
                        keep = ("ok", "error", "win", "my_turn", "legal_mismatch", "svg_error")
                        row = {k: last.get(k) for k in keep}
                        gs = game.gs or {}
                        cs, ps = gs.get("currentState", {}), gs.get("playerStates", {})
                        row["state"] = [cs.get("turnState"), {c: ps[c].get("actionState") for c in ps}]
                        row["moves"] = [(m["text"], m["p"]) for m in last.get("moves", [])[:3]]
                        f.write(json.dumps(row) + "\n")
            return last

    vinco = VincoGame()
    vinco_on = os.environ.get("CATAN_ADVISOR_VINCO") == "1"
    vlast: dict = {"ok": False, "error": "waiting for a VINCO game (open or reload the game page)"}

    @app.post("/vinco")
    async def vinco_matches(req: Request):
        if not vinco_on:
            return {"ok": False, "error": "VINCO support is off (start the helper with CATAN_ADVISOR_VINCO=1)"}
        body = await req.json()
        with lock:
            set_sims(body)
            changed = False
            for m in body.get("matches", []):
                try:
                    changed |= vinco.feed(m)
                except RuntimeError as e:  # the VINCO tracker's errors
                    vlast.clear()
                    vlast.update(ok=False, error=f"could not follow the game: {e}")
                    return vlast
            if changed or body.get("refresh"):
                vlast.clear()
                try:
                    vlast.update(adv.advise_vinco(vinco))
                except Exception as e:
                    vlast.update(_failed(e, "VINCO advice"))
            return vlast

    @app.get("/health")
    def health():
        return {"ok": True}

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    uvicorn.run(create_app(a.model), host="127.0.0.1", port=a.port, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
