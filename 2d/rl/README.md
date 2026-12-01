# League Training & Model-Build Benchmark for BattleBench 2D

One generalist policy learns to pilot any legal bot build by fighting itself, past versions, dedicated Exploiters, and co-evolved builds. Then any candidate bot (e.g. designed by an LLM) can be benchmarked fairly with a short per-bot specialization burst.

## What's inside

- `../core/` — batched Rust simulator (parity-checked against `../src/sim.js`).
- `bb_env.py` — Python ctypes wrapper (`glob`, `own`, `foe`, `obj`, 2D 4-channel `map` vision, and training-only `priv` critic features).
- `model.py` — entity-attention transformer + 2D arena CNN + GRU core + valid-action masking + coupled `(aim -> power)` head + asymmetric privileged critic.
- `train.py` — recurrent PPO with:
  - **Main Agent** (self-play + PFSP over past versions and frozen Exploiters),
  - **Main Exploiter** (trained solely to break Main, promoted into the league pool when strong, then reset),
  - **Closed-loop Build Co-Evolution** (periodic Quality-Diversity mutations evaluated by the live RL pilot),
  - **Clean reward schedule** (zero-sum pickups, shaping annealed to `0.0`).
- `benchmark.py` — evaluates a folder of candidate bot JSONs (or the built-in roster) by starting from a trained generalist pilot, running a short per-bot specialization burst, and scoring against a frozen gauntlet + head-to-head round-robin.
- `export.py` — writes a checkpoint's actor weights as JSON for `../src/rlnet.js`.
- `parity.py` & `parity_net.py` — verify exact JS↔Rust simulator, observation, and policy parity.

## Quick start (Apple Silicon Mac Mini or CUDA GPU)

```bash
./setup.sh

# 1. Train the generalist league pilot (uses Apple Silicon MPS or CUDA automatically)
.venv/bin/python train.py --name main --envs 512 --steps 128 --updates 3000   # add --resume to continue

# 2. Export for the browser viewer
.venv/bin/python export.py runs/main/latest.pt ../trained/league/main.json

# 3. Benchmark candidate bot JSONs (with fast per-bot RL specialization)
.venv/bin/python benchmark.py --pilot runs/main/latest.pt --bots path/to/submissions/ --finetune-updates 60
```
