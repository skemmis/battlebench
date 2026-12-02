"""Benchmark multi-threaded Rust physics throughput on this machine."""
import sys
import time
import numpy as np
from env import VecContraptionsEnv, load_roster, ACT_DIM

n_envs = int(sys.argv[1]) if len(sys.argv) > 1 else 256
n_steps = int(sys.argv[2]) if len(sys.argv) > 2 else 200

roster = load_roster()
env = VecContraptionsEnv(roster, n_envs=n_envs)
rng = np.random.default_rng(1)
ba = rng.integers(0, len(roster), size=n_envs)
bb = rng.integers(0, len(roster), size=n_envs)
tiers = rng.integers(0, 7, size=n_envs)
env.reset_all(ba, bb, tiers)

aa = rng.uniform(-1, 1, size=(n_envs, ACT_DIM)).astype(np.float32)
ab = rng.uniform(-1, 1, size=(n_envs, ACT_DIM)).astype(np.float32)

t0 = time.perf_counter()
resets = 0
for _ in range(n_steps):
    _, _, _, _, done, _ = env.step(aa, ab, shaping_w=0.5)
    for i in np.where(done > 0)[0]:
        env.reset_one(int(i), int(ba[i]), int(bb[i]), int(tiers[i]))
        resets += 1
dt = time.perf_counter() - t0
dec_steps = n_envs * n_steps
phys_frames = dec_steps * 3
print(f"{n_envs} parallel fights x {n_steps} steps in {dt:.2f}s:")
print(f"  {dec_steps/dt:,.0f} decision steps/sec  |  {phys_frames/dt:,.0f} physics frames/sec  |  {resets/dt*60:,.0f} finished fights/min")
