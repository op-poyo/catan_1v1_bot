"""Entry point for the one-file Colonist advisor build (PyInstaller): helper, model and our engine bundled."""

from __future__ import annotations

import os
import sys

if getattr(sys, "frozen", False):
    root = sys._MEIPASS  # type: ignore[attr-defined]
    model = os.path.join(root, "models", "net_a4.pt")
else:
    model = os.path.join(os.path.dirname(__file__), "..", "models", "net_a4.pt")


def selftest() -> None:
    import numpy as np
    import torch

    from catan1v1.colonist.advisor import Advisor
    from catan1v1.colonist.analyse import PAGE, calibration
    from catan1v1.core import engine as E

    adv = Advisor(model)
    g = E.Game(seed=0)
    p, v, jm = adv._scores(g, int(g.decision))
    assert jm.any() and np.isfinite(p).all() and -1 <= v <= 1, (v, jm.sum())
    adv.sims = 32
    sr = adv._search(g, int(g.decision))
    assert sr["sims"] > 0 and abs(sr["p"].sum() - 1) < 1e-3, sr["sims"]
    msg = f"torch {torch.__version__}, {int(jm.sum())} legal moves, value {v:+.2f}, search {sr['sims']} sims"
    assert os.path.exists(PAGE) and len(calibration([])) == 10
    print(f"selftest ok: {msg}, {type(adv._ev).__name__}")


def main() -> None:
    if "--selftest" in sys.argv:
        selftest()
        return
    import uvicorn

    from catan1v1.colonist.server import create_app

    port = 8765
    page = f"http://127.0.0.1:{port}/analysis"
    if "--analyse" in sys.argv:
        import urllib.request
        import webbrowser

        from catan1v1.colonist.analyse import open_when_ready

        try:  # the helper is already running: just open its analysis page
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
            webbrowser.open(page)
            return
        except OSError:
            open_when_ready(page, f"http://127.0.0.1:{port}/health")
    print("Catan 1v1 advisor for Colonist.io")
    print(f"Loading the model... (helper on http://127.0.0.1:{port})")
    app = create_app(model)
    print("Ready. Open or reload your Colonist game tab. Close this window to stop.")
    print(f"Game analysis of your saved games: {page}")
    try:
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning", access_log=False)
    except Exception as e:  # keep the window open so the error is readable
        print(f"error: {e}")
        input("Press Enter to close.")


if __name__ == "__main__":
    main()
