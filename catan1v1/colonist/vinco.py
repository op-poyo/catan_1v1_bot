"""Read a VINCO (catan.dcog.com) game from the match JSON its web client fetches, for the advisor.

The extension copies the page's own ``/api/games/...`` responses to the local helper; nothing is ever sent to
VINCO. jvstokes's ``dcog.Adapter`` tracks the match (board mapping, hidden hand, balanced dice) into an engine state.
It needs a jvstokes-catan checkout, so VINCO support isn't part of the Windows build.
"""

from __future__ import annotations

import numpy as np

from ..core import engine as E

RES = ("brick", "lumber", "wool", "grain", "ore")


class VincoGame:
    def __init__(self):
        self.adapter = None

    def feed(self, match: dict) -> bool:
        """Track one match response; a new match id starts over. Returns whether the view changed."""
        if not isinstance(match, dict) or ("view" not in match and "events" not in match):
            return False
        mid = match.get("id")
        if self.adapter is None or (mid is not None and mid != self.adapter.tracker.match_id):
            from ..external.jvstokes import jv_engine

            jv_engine()  # puts jvstokes-catan on sys.path
            from catan.dcog import Adapter

            self.adapter = Adapter()
        before = self.adapter.view and self.adapter.view.get("revision")
        self.adapter.observe(match)
        view = self.adapter.view
        return view is not None and view.get("revision") != before

    @property
    def ready(self) -> bool:
        return self.adapter is not None and self.adapter.view is not None


def _tiles(st: dict, node: int) -> str:
    tn = E.topology()["tile_nodes"]
    names = []
    for t in np.flatnonzero((tn == node).any(1)):
        num, res = int(st["tile_num"][t]), int(st["tile_res"][t])
        names.append(f"{num} {RES[res]}" if num and 0 <= res < len(RES) else "desert")
    return " / ".join(names) or "coast"


def describe(st: dict, a: int) -> dict:
    """Readable text for engine action ``a`` in state ``st`` (tiles named by number and resource)."""
    en = E.topology()["edge_nodes"]
    if E.A_SETTLE <= a < E.A_CITY:
        return {"kind": "build_settlement", "text": f"Settlement at {_tiles(st, a - E.A_SETTLE)}"}
    if E.A_CITY <= a < E.A_ROAD:
        return {"kind": "build_city", "text": f"City at {_tiles(st, a - E.A_CITY)}"}
    if E.A_ROAD <= a < E.A_ROBBER:
        x, y = en[a - E.A_ROAD]
        return {"kind": "build_road", "text": f"Road between {_tiles(st, int(x))} and {_tiles(st, int(y))}"}
    if E.A_ROBBER <= a < E.A_BUYDEV:
        t = a - E.A_ROBBER
        num, res = int(st["tile_num"][t]), int(st["tile_res"][t])
        return {"kind": "move_robber", "text": f"Robber to {num} {RES[res]}" if num else "Robber to desert"}
    name = E.action_name(a)
    kind, _, arg = name.partition("(")
    arg = arg.rstrip(")").replace("wood", "lumber").replace("sheep", "wool").replace("wheat", "grain")
    if kind == "trade":
        give, get = arg.split("->")
        return {"kind": "bank_trade", "text": f"Bank trade: give {give}, get {get}"}
    text = {"buy_dev": "Buy development card", "knight": "Play Knight", "roll": "Roll dice", "end_turn": "End turn",
            "road_building": "Play Road Building", "yop": f"Year of Plenty: {arg.replace(',', ' + ')}",
            "monopoly": f"Monopoly on {arg}"}.get(kind, name)  # fmt: skip
    return {"kind": kind, "text": text}
