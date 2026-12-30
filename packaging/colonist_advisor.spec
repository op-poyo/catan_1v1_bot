# PyInstaller spec for the one-file Colonist advisor. Build from the repo root:
#   pyinstaller packaging/colonist_advisor.spec
# Needs our engine built first: python -c "from catan1v1.core import engine" (or engine.build()).
import os
import sys

from PyInstaller.utils.hooks import collect_submodules

lib = "_core.dll" if sys.platform == "win32" else "_core.so"
datas = [
    (os.path.join(SPECPATH, "..", "models", "net_a4.pt"), "models"),
    (os.path.join(SPECPATH, "..", "catan1v1", "core", lib), "catan1v1/core"),
    (os.path.join(SPECPATH, "..", "catan1v1", "colonist", "analysis.html"), "catan1v1/colonist"),
    (os.path.join(SPECPATH, "..", "catan1v1", "colonist", "setup_board.json"), "catan1v1/colonist"),
]

a = Analysis(
    [os.path.join(SPECPATH, "colonist_advisor.py")],
    pathex=[os.path.join(SPECPATH, "..")],
    datas=datas,
    hiddenimports=collect_submodules("uvicorn")
    + ["catan1v1.colonist.server", "msgpack", "gzip", "uuid", "http.cookiejar", "urllib.request", "ctypes"],
    excludes=["tkinter", "matplotlib", "IPython", "pytest"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    name="catan-colonist-advisor",
    console=True,
    upx=False,
)
