"""Local helper for the overlay extension (Colonist and VINCO): receives game data, returns the model's advice.

Run: python -m catan1v1.colonist.server [--model models/hexL.pt] [--port 8765]
Frames are only decoded in memory; nothing is logged or written to disk. Nothing is ever sent to either site.
VINCO (catan.dcog.com) support is off unless CATAN_ADVISOR_VINCO=1.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import threading

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from .advisor import DEFAULT_MODEL, Advisor
from .state import ColonistGame, D
from .svg import render
from .vinco import VincoGame
from .wire import game_message


def create_app(model: str = DEFAULT_MODEL) -> FastAPI:
    app = FastAPI()
    app.add_middleware(CORSMiddleware, allow_origin_regex=r"chrome-extension://.*|https://colonist\.io|https://catan\.dcog\.com",
                       allow_methods=["*"], allow_headers=["*"])  # fmt: skip
    adv = Advisor(model)
    game = ColonistGame()
    lock = threading.Lock()
    trace = os.environ.get("CATAN_ADVISOR_TRACE")  # optional: append one line of advice per update (no game data)
    last: dict = {"ok": False, "error": "waiting for a Colonist game (open or reload the game tab)"}

    @app.post("/frames")
    async def frames(req: Request):
        body = await req.json()
        with lock:
            changed = False
            for b64 in body.get("frames", []):
                m = game_message(base64.b64decode(b64))
                if m is not None and game.feed(m):
                    changed = True
            if changed or body.get("refresh"):
                last.clear()
                last.update(adv.advise(game))
                if game.ready:
                    try:
                        last["svg"] = render(game, (last.get("moves") or [None])[0], last.get("line"))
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
            changed = False
            for m in body.get("matches", []):
                try:
                    changed |= vinco.feed(m)
                except D.DcogError as e:
                    vlast.clear()
                    vlast.update(ok=False, error=f"could not follow the game: {e}")
                    return vlast
            if changed or body.get("refresh"):
                vlast.clear()
                vlast.update(adv.advise_vinco(vinco))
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
