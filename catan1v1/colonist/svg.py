"""A small SVG of the Colonist board with the suggested move highlighted."""

from __future__ import annotations

import math

from .state import ColonistGame, _hex_xy

TILE_FILL = {0: "#d9c78f", 1: "#2e7d32", 2: "#c8552b", 3: "#9ccc65", 4: "#f2c230", 5: "#9e9e9e"}
PLAYER = {1: "#d32f2f", 2: "#1e63d6", 3: "#f57c00", 4: "#fafafa", 5: "#388e3c", 6: "#7b1fa2"}
S = 22.0


def _corner_xy(c: dict) -> tuple[float, float]:
    x, y = _hex_xy(c["x"], c["y"])
    return x * S, (y - 1 if c["z"] == 0 else y + 1) * S


def _plan(board: dict, corners: dict, line: list[dict]) -> list[str]:
    """The search's planned builds as dashed ghost pieces, numbered in order."""
    out = []
    for i, m in enumerate(line, 1):
        if "edge" in m:
            a, b = board["edge_nodes"][m["edge"]]
            (x1, y1), (x2, y2) = _corner_xy(corners[str(a)]), _corner_xy(corners[str(b)])
            x, y = (x1 + x2) / 2, (y1 + y2) / 2
            out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#80deea" '
                       f'stroke-width="4" stroke-dasharray="3 3" stroke-linecap="round"/>')  # fmt: skip
        elif "corner" in m:
            x, y = _corner_xy(corners[str(m["corner"])])
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="8" fill="none" stroke="#80deea" stroke-width="2.5" '
                       f'stroke-dasharray="3 2"/>')  # fmt: skip
        else:
            continue
        out.append(f'<text x="{x + 7:.1f}" y="{y - 6:.1f}" font-size="10" font-weight="bold" fill="#e0f7fa" '
                   f'stroke="#004d40" stroke-width="0.6">{i}</text>')  # fmt: skip
    return out


def render(game: ColonistGame, move: dict | None, line: list[dict] | None = None) -> str:
    ms = game.gs["mapState"]
    corners = ms["tileCornerStates"]
    out = []
    for k, h in ms["tileHexStates"].items():
        cx, cy = (v * S for v in _hex_xy(h["x"], h["y"]))
        pts = " ".join(f"{cx + S * math.cos(math.radians(a)):.1f},{cy + S * math.sin(math.radians(a)):.1f}"
                       for a in range(-90, 270, 60))  # fmt: skip
        stroke = ' stroke="#fff" stroke-width="3"' if move and move.get("tile") == int(k) else ' stroke="#5d4a2a"'
        out.append(f'<polygon points="{pts}" fill="{TILE_FILL[h["type"]]}"{stroke}/>')
        if h["type"]:
            red = h["diceNumber"] in (6, 8)
            fill = "#b71c1c" if red else "#222"
            out.append(
                f'<text x="{cx:.1f}" y="{cy + 4:.1f}" font-size="11" text-anchor="middle" '
                f'font-weight="bold" fill="{fill}">{h["diceNumber"]}</text>'
            )
    if game.gs["mechanicRobberState"].get("locationTileIndex") is not None:
        h = ms["tileHexStates"][str(game.gs["mechanicRobberState"]["locationTileIndex"])]
        cx, cy = (v * S for v in _hex_xy(h["x"], h["y"]))
        out.append(f'<circle cx="{cx:.1f}" cy="{cy - 10:.1f}" r="4" fill="#111"/>')
    board = game.board()
    for j, (a, b) in enumerate(board["edge_nodes"]):
        e = ms["tileEdgeStates"][str(j)]
        hi = move and move.get("edge") == j
        if e.get("owner") is None and not hi:
            continue
        (x1, y1), (x2, y2) = _corner_xy(corners[str(a)]), _corner_xy(corners[str(b)])
        col = "#ffeb3b" if hi else PLAYER.get(e["owner"], "#000")
        out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" '
                   f'stroke-width="{6 if hi else 4}" stroke-linecap="round"/>')  # fmt: skip
    out += _plan(board, corners, line or [])
    for k, c in corners.items():
        x, y = _corner_xy(c)
        if c.get("owner") is not None and c.get("buildingType"):
            r = 6 if c["buildingType"] == 2 else 4.5
            out.append(f'<rect x="{x - r:.1f}" y="{y - r:.1f}" width="{2 * r}" height="{2 * r}" '
                       f'fill="{PLAYER.get(c["owner"], "#000")}" stroke="#000"/>')  # fmt: skip
        if move and move.get("corner") == int(k):
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9" fill="none" stroke="#ffeb3b" stroke-width="3"/>')
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="-130 -125 260 250" width="260" height="250">'
            + "".join(out) + "</svg>")  # fmt: skip
