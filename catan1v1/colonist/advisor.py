"""Suggest moves for a live Colonist game with our graph network."""

from __future__ import annotations

import os

import numpy as np
import torch

from ..external.jv_torch import HexNet
from ..external.jvstokes import E
from .state import RES_NAME, TILE_NAME, ColonistGame, D, Info, Unsupported

DEFAULT_MODEL = os.path.join(os.path.dirname(__file__), "..", "..", "models", "hex2_u425.pt")
OBS_VERSION = 2


def _pct(v: float) -> int:
    return round(50 * (v + 1))


class Advisor:
    def __init__(self, model: str = DEFAULT_MODEL, top: int = 4):
        ck = torch.load(model, map_location="cpu", weights_only=False)  # our own checkpoint (meta has numpy scalars)
        self.net = HexNet(**ck["cfg"])
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval()
        self.top = top

    @torch.no_grad()
    def _scores(self, g: E.Game, player: int, only: range | None = None):
        obs = g.obs(player, version=OBS_VERSION)[None].astype(np.float32)
        jm = g.legal().astype(bool)
        if only is not None:
            keep = np.zeros_like(jm)
            keep[only] = True
            jm &= keep
        logits, v = self.net(torch.from_numpy(obs))
        logits = logits.float().masked_fill(~torch.from_numpy(jm[None]), -1e9)
        return torch.softmax(logits, -1)[0].numpy(), float(v.float()[0]), jm

    def advise(self, game: ColonistGame) -> dict:
        out = {"ok": False, "warnings": game.warnings() if game.ready else [], "notes": []}
        try:
            st, notes = game.build()
        except Info as e:
            out.update(ok=True, win=None, my_turn=game.turn_col == game.me, moves=[{"p": 100.0, "text": str(e)}])
            return out
        except Unsupported as e:
            out["error"] = str(e)
            return out
        out["notes"] = notes
        out["my_turn"] = st["decision"] == game.seat(game.me)
        cfg = D.engine_config(game.rules())
        g = E.Game(seed=0, config=cfg)
        g.set_state(st)
        only = {"yop": range(E.A_YOP, E.A_MONO), "mono": range(E.A_MONO, E.A_ROLL)}.get(game.special)
        p, v, jm = self._scores(g, int(st["decision"]), only)
        me_decides = out["my_turn"]
        out["win"] = _pct(v if me_decides else -v)
        if st["phase"] == D.P_DISCARD:
            moves = [self._discard(g, int(st["decision"]), int(st["discard_left"][st["decision"]]))]
        else:
            order = np.argsort(-p)[: self.top]
            codec = D.ActionCodec(game.bmap)
            moves = []
            for a in order:
                if not jm[a]:
                    break
                j = int(a)
                moves.append({"p": round(float(p[a]) * 100, 1), **self.describe(game, codec.encode(j), j)})
        out["moves"] = moves
        out["legal_mismatch"] = self._check_legal(game, st, jm)
        out["ok"] = True
        return out

    def _discard(self, g: E.Game, player: int, n: int) -> dict:
        """Colonist discards all cards at once; the engine one at a time, so chain the model's picks."""
        g = g.clone()
        cards = np.zeros(5, np.int64)
        for _ in range(n):
            if g.phase != D.P_DISCARD or g.decision != player:
                break
            p, _, _ = self._scores(g, player)
            a = int(np.argmax(p))
            cards[a - E.A_DISCARD] += 1
            g.apply(a)
        text = "Discard " + ", ".join(f"{int(c)} {RES_NAME[r]}" for r, c in enumerate(cards) if c)
        return {"p": 100.0, "kind": "discard", "text": text}

    def _check_legal(self, game: ColonistGame, st: dict, jm: np.ndarray) -> list[str]:
        """Compare the engine's legal settlement/road spots with the ones Colonist highlights."""
        bad = []
        if st["phase"] == D.P_SETUP_SETTLE and game.legal_corners:
            eng = {int(game.bmap.node_inv[a - E.A_SETTLE]) for a in np.flatnonzero(jm) if E.A_SETTLE <= a < E.A_CITY}
            if eng != set(game.legal_corners):
                bad.append("settlement spots differ from Colonist's")
        if st["phase"] == D.P_SETUP_ROAD and game.legal_edges:
            eng = {int(game.bmap.edge_inv[a - E.A_ROAD]) for a in np.flatnonzero(jm) if E.A_ROAD <= a < E.A_ROBBER}
            if eng != set(game.legal_edges):
                bad.append("road spots differ from Colonist's")
        if st["phase"] == D.P_ROBBER and game.legal_tiles:
            eng = {int(game.bmap.tile_inv[a - E.A_ROBBER]) for a in np.flatnonzero(jm) if E.A_ROBBER <= a < E.A_BUYDEV}
            if eng != set(game.legal_tiles):
                bad.append("robber tiles differ from Colonist's")
        return bad

    @staticmethod
    def _tiles_of_corner(game: ColonistGame, corner: int) -> str:
        ms = game.gs["mapState"]
        c = ms["tileCornerStates"][str(corner)]
        q, r, z = c["x"], c["y"], c["z"]
        cells = [(q, r), (q, r - 1), (q + 1, r - 1)] if z == 0 else [(q, r), (q, r + 1), (q - 1, r + 1)]
        names = []
        for h in ms["tileHexStates"].values():
            if (h["x"], h["y"]) in cells:
                names.append(f"{h['diceNumber']} {TILE_NAME[h['type']]}" if h["type"] else "desert")
        return " / ".join(names) or "coast"

    def describe(self, game: ColonistGame, act: dict, j: int) -> dict:
        k, args = act["kind"], act["args"]
        hl = {}
        if k in ("build_settlement", "build_city"):
            text = f"{'Settlement' if k == 'build_settlement' else 'City'} at {self._tiles_of_corner(game, args[0])}"
            hl = {"corner": args[0]}
        elif k == "build_road":
            a, b = game.board()["edge_nodes"][args[0]]
            text = f"Road between {self._tiles_of_corner(game, a)} and {self._tiles_of_corner(game, b)}"
            hl = {"edge": args[0], "corners": [a, b]}
        elif k == "move_robber":
            h = game.gs["mapState"]["tileHexStates"][str(args[0])]
            text = f"Robber to {h['diceNumber']} {TILE_NAME[h['type']]}" if h["type"] else "Robber to desert"
            hl = {"tile": args[0]}
        elif k == "bank_trade":
            text = f"Bank trade: give {RES_NAME[args[0]]}, get {RES_NAME[args[1]]}"
        elif k == "play_year_of_plenty":
            text = "Year of Plenty: " + " + ".join(RES_NAME[r] for r in args)
        elif k == "play_monopoly":
            text = f"Monopoly on {RES_NAME[args[0]]}"
        elif k == "discard":
            text = "Discard"
        else:
            text = {
                "buy_dev": "Buy development card", "play_knight": "Play Knight", "roll": "Roll dice",
                "play_road_building": "Play Road Building", "end_turn": "End turn",
            }.get(k, k)  # fmt: skip
        return {"kind": k, "text": text, "action": j, **hl}
