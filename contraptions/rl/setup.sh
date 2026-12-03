#!/usr/bin/env bash
# One-command setup for BattleBench Contraptions RL training (Mac Mini Apple Silicon, CUDA GPU, or Linux CPU).
set -euo pipefail
cd "$(dirname "$0")"

command -v cargo >/dev/null || { echo "Rust is missing. Install it with: curl https://sh.rustup.rs -sSf | sh"; exit 1; }
command -v node >/dev/null || { echo "Node.js is missing. Install Node 20+ first."; exit 1; }

echo "1/4 Building blazing-fast Rust Contraptions physics core..."
(cd ../core && cargo build --release)

echo "2/4 Exporting wheel-free starter roster..."
(cd .. && node scripts/export-roster.mjs)

echo "3/4 Setting up Python virtual environment + PyTorch..."
PY=${PYTHON:-python3}
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q numpy torch

echo "4/4 Verifying exact JS<->Rust parity across all 7 arenas and benchmarking speed..."
.venv/bin/python parity.py
.venv/bin/python bench.py 256 200
.venv/bin/python -c "import torch; print('PyTorch', torch.__version__, '| Apple MPS:', torch.backends.mps.is_available(), '| CUDA:', torch.cuda.is_available())"
echo ""
echo "Ready to train all 7 dedicated stateful-memory specialist brains! Try:"
echo "  .venv/bin/python train_league.py --pass1-steps 2000000 --pass2-steps 1000000"
