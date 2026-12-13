# PyInstaller spec for the one-file Colonist advisor. Build from the repo root:
#   JVSTOKES_DIR=../jvstokes-catan pyinstaller packaging/colonist_advisor.spec
# Needs jvstokes-catan's engine built first (engine/catan.dll on Windows, engine/libcatan.so elsewhere).
import os
import sys

from PyInstaller.utils.hooks import collect_submodules

jv = os.path.abspath(os.environ.get("JVSTOKES_DIR", os.path.join("..", "jvstokes-catan")))
lib = "catan.dll" if sys.platform == "win32" else "libcatan.so"
datas = [
    (os.path.join(SPECPATH, "..", "models", "hex2_u425.pt"), "models"),
    (os.path.join(jv, "engine", lib), "jvstokes-catan/engine"),
    (os.path.join(jv, "LICENSE"), "jvstokes-catan"),
]
for f in ("__init__.py", "engine.py", "dcog.py", "vp_belief.py", "search.py"):
    datas.append((os.path.join(jv, "catan", f), "jvstokes-catan/catan"))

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
