# BattleBench Contraptions — Wheel-Free Pure Physics

A pure articulated-physics arena built with **zero wheels, zero HP bars, and zero pre-made weapons**.
Every creature is built from popsicle-wood sticks, duct-taped iron weights, grippy rubber pads, brass-brad hinges, foil pistons, rubber-band springs, and clothespin clamps — battling across **7 distinct arenas** (Sumo Table, Rolling Ridge, Stepped Arena, Boulder Yard, live pivoting Seesaw Bridge, Twin Islands, and Crater Bowl).

## Quick Start (Mac Mini, Cloud GPU, or Linux)

### 1. One-time setup (builds the fast Rust engine, sets up Python + PyTorch, verifies parity & speed)
```bash
cd contraptions/rl
./setup.sh
```

### 2. Train neural pilots (Solo Locomotion Warm-up -> Multi-Terrain Self-Play League)
```bash
# Train one universal pilot across all 7 creatures & all 7 terrains (~10 min on Apple Silicon Mac Mini):
.venv/bin/python train.py --steps 3000000 --out ../trained/universal.json

# Or train a dedicated specialist for one creature (e.g., index 0 = Starfish):
.venv/bin/python train.py --bot 0 --steps 1500000 --out ../trained/Starfish.json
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
