> Ported to the trim-and-tidy rules on 2026-12-01 (22 parts, shared battery, bigger parts, 9 by 5 grid, one health bar, fixed flamethrower). `rl/parity.py` and `rl/parity_net.py` pass. `scripts/evalleague.mjs`, `scripts/evalrl.mjs` and `scripts/train*.mjs` have not been re-checked, and the page no longer bundles learned pilots.

# League training for BattleBench 2D

One network learns to pilot any build by fighting itself and its own past versions.

- `../core/` is the sim in Rust (a port of `../src/sim.js`), with a batched environment behind a C interface.
- `bb_env.py` wraps it for Python. `parity.py` replays the same fights in the JS and Rust sims and compares them.
- `model.py` is the policy: every part of the bot, every enemy part and every loose object is a token; a transformer
  mixes them, a recurrent core carries memory, and each own part gets its own action head (use, aim, power).
- `train.py` is recurrent PPO with a self-play league: half the fights against the current self, half against past
  versions picked in proportion to how often the learner still loses to them. Bodies (the 8 starter builds plus random
  legal builds), maps and hazards change every fight.
- `export.py` writes a checkpoint as JSON; `../src/rlnet.js` runs it in the page. `parity_net.py` checks that the page's
  observations and network outputs match training.

```
./setup.sh                                                   # build, install, check
.venv/bin/python train.py --name main --envs 512 --updates 3000   # add --resume to continue
.venv/bin/python export.py runs/main/latest.pt ../trained/league/main.json
node ../scripts/evalleague.mjs                               # network vs hand-written vs does-nothing, per build
node ../scripts/build.mjs                                    # page with "<Bot> (league)" entries
```

Progress is printed every 5 updates and logged to `runs/<name>/log.jsonl` (fight length, how fights end, damage, win
rate against the pool, rating).
