"""Throughput of the batched environment with random actions: decisions and sim ticks per second."""
import sys, time
import numpy as np
from bb_env import BBEnv, ROSTER, random_actions

n = int(sys.argv[1]) if len(sys.argv) > 1 else 1024; steps = int(sys.argv[2]) if len(sys.argv) > 2 else 200
for threads in ([1, 2, 4, 8, 16] if len(sys.argv) < 4 else [int(sys.argv[3])]):
    import os
    if threads > (os.cpu_count() or 1): break
    env = BBEnv(n, threads); ids = [env.add_build(b['parts']) for b in ROSTER]; rng = np.random.default_rng(1); seed = 0
    def fresh(i):
        global seed; seed += 1; a, b = rng.choice(len(ids), 2, replace=False); return [i, ids[a], ids[b], seed, -1, 0]
    env.reset([fresh(i) for i in range(n)])
    acts = [random_actions(rng, n, env) for _ in range(8)]
    for a in acts: a[:, :, 3::3] = rng.random(a[:, :, 3::3].shape) < 0.1
    fights = 0; ticks = 0; causes = np.zeros(4); t_step = t_obs = 0.0; t0 = time.time()
    for s in range(steps):
        t = time.time(); rew, done, info = env.step(acts[s % 8]); t_step += time.time() - t
        d = np.nonzero(done)[0]
        if len(d):
            fights += len(d); ticks += info[d, 2].sum(); 
            for c in info[d, 1]: causes[int(c)] += 1
            env.reset([fresh(i) for i in d])
        t = time.time(); env.observe(); t_obs += time.time() - t
    dt = time.time() - t0
    print(f"threads {threads}: {n*steps/dt:,.0f} decisions/s ({n*steps*6/dt:,.0f} ticks/s, {2*n*steps/dt:,.0f} agent steps/s); step {t_step:.2f}s observe {t_obs:.2f}s; "
          f"{fights} fights, avg {ticks/max(fights,1)/60:.1f}s; destroyed {causes[1]:.0f} ring-out {causes[2]:.0f} time {causes[3]:.0f}")
