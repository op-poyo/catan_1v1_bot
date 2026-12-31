#!/usr/bin/env bash
# Sets up TSVRN9/settlers_of_catan_rl (v89w) as a 4-player teacher/opponent, CPU only.
# Needs uv and a Rust toolchain (cargo). Usage: bash catan1v1/four/ext/setup_v89w.sh [dir]
# Then point four.teacher at it with V89W_DIR=<dir> (default: ../ext_settlers_of_catan_rl next to this repo).
set -euo pipefail
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
command -v cargo >/dev/null || curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal
HERE="$(cd "$(dirname "$0")/../../.." && pwd)"
DIR="${1:-$(dirname "$HERE")/ext_settlers_of_catan_rl}"
[ -d "$DIR" ] || git clone -q https://github.com/TSVRN9/settlers_of_catan_rl "$DIR"
cd "$DIR"
git checkout -q 76897d762f998fbaca7c1dbf241e85f5b9a7c121
[ -x .venv/bin/python ] || uv venv -q -p 3.12 .venv
uv pip install -q --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install -q --python .venv/bin/python numpy gymnasium sb3-contrib maturin \
  "catanatron[gym] @ git+https://github.com/TSVRN9/catanatron@de759e4d75f5cabbd062892fb7b512cc85b33d0f"
VIRTUAL_ENV="$DIR/.venv" .venv/bin/maturin develop -q --release -m catan_engine/Cargo.toml
mkdir -p checkpoints_value
.venv/bin/python - <<'PY'
import json
import numpy as np
import torch
from value_net import N_FEATURES, ValueNet

meta = json.load(open("web/public/models/v89w.json"))
w = np.frombuffer(open("web/public/models/v89w.bin", "rb").read(), "<f4")
net = ValueNet(hidden=meta["hidden"])
lin = [m for m in net.mlp if isinstance(m, torch.nn.Linear)]
i = N_FEATURES
net.mask.copy_(torch.from_numpy(w[:i].copy()))
for m in lin:
    o, k = m.weight.shape
    m.weight.data = torch.from_numpy(w[i : i + o * k].reshape(o, k).copy()); i += o * k
    m.bias.data = torch.from_numpy(w[i : i + o].copy()); i += o
assert i == len(w)
net.eval()
p = json.load(open("catan_engine/testdata/v89w_parity.json"))
err = (net.heads(torch.tensor(p["x"])) - torch.tensor(p["heads"])).abs().max().item()
assert err < 1e-3, err
torch.save(net.state_dict(), "checkpoints_value/v89w.pt")
print(f"v89w ready in {__import__('os').getcwd()} (parity error {err:.1e})")
PY
