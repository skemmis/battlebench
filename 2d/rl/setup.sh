#!/usr/bin/env bash
# One-time setup for league training on this machine: builds the Rust sim core, makes a Python environment, checks both.
set -euo pipefail
cd "$(dirname "$0")"
command -v cargo >/dev/null || { echo "Rust is missing. Install it with: curl https://sh.rustup.rs -sSf | sh"; exit 1; }
(cd ../core && cargo build --release)
PY=${PYTHON:-python3}
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q numpy torch
.venv/bin/python parity.py 28
.venv/bin/python bench.py 1024 100
.venv/bin/python -c "import torch; print('torch', torch.__version__, '| mps', torch.backends.mps.is_available(), '| cuda', torch.cuda.is_available())"
