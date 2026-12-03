# BattleBench Contraptions — Wheel-Free Pure Physics

A pure articulated-physics arena built with **zero wheels, zero HP bars, and zero pre-made weapons**.
Every creature is built from popsicle-wood sticks, duct-taped iron weights, grippy rubber pads, brass-brad hinges, foil pistons, rubber-band springs, and clothespin clamps — battling across **7 distinct arenas** (Sumo Table, Rolling Ridge, Stepped Arena, Boulder Yard, live pivoting Seesaw Bridge, Twin Islands, and Crater Bowl).

## Quick Start (Mac Mini, Cloud GPU, or Linux)

### 1. One-time setup (builds the fast Rust engine, sets up Python + PyTorch, verifies parity & speed)
```bash
cd contraptions/rl
./setup.sh
```

### 2. Train dedicated stateful-memory (GRU) specialist brains for all 7 creatures
```bash
# Train all 7 dedicated specialists + Pass 2 cross-species co-evolution league (~15-25 min on Mac Mini):
.venv/bin/python train_league.py --pass1-steps 2000000 --pass2-steps 1000000

# Or train a single dedicated specialist (e.g. index 2 = Hopper):
.venv/bin/python train.py --bot 2 --steps 2000000 --out ../trained/Hopper.json
```

### 3. Rebuild the standalone playable viewer (automatically bundles any trained pilots in `trained/`)
```bash
cd ..
npm run build
# Open dist/contraptions.html in your browser!
```

### 4. Run the Frontier-Model Design Benchmark
```bash
# Multi-arena benchmark on the built-in wheel-free roster:
node scripts/arena-bench.mjs --local-only

# Pit frontier LLMs against each other across multiple design rounds:
OPENROUTER_API_KEY=... node scripts/arena-bench.mjs \
  --models anthropic/claude-sonnet-4,openai/gpt-4.1,google/gemini-2.5-pro \
  --rounds 2 --train-rl
```
