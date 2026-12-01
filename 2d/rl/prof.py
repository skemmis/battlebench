"""Where does training time go on this machine? Times acting and gradient steps on real observations at several sizes.
  python prof.py [--device mps|cpu] [--d 128 --layers 3 --core 256]"""
import argparse, time
import numpy as np, torch
from bb_env import BBEnv, ROSTER, random_actions
from builds import random_build
from model import Policy

p = argparse.ArgumentParser(); p.add_argument('--device', default=''); p.add_argument('--d', type=int, default=128); p.add_argument('--layers', type=int, default=3); p.add_argument('--core', type=int, default=256)
a = p.parse_args(); dev = torch.device(a.device or ('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'))
def sync():
    if dev.type == 'mps': torch.mps.synchronize()
    elif dev.type == 'cuda': torch.cuda.synchronize()
def mem(): return torch.mps.driver_allocated_memory() / 1e9 if dev.type == 'mps' else torch.cuda.max_memory_allocated() / 1e9 if dev.type == 'cuda' else float('nan')
N, T = 128, 64; S = N * 2; env = BBEnv(N); rng = np.random.default_rng(0); br = np.random.default_rng(12345)
ids = [env.add_build(b['parts']) for b in ROSTER] + [env.add_build(random_build(br)) for _ in range(60)]
dims = {k: getattr(env, k) for k in ('G', 'MAXP', 'OWN_F', 'FOE_F', 'MAX_OBJ', 'OBJ_F', 'ACT', 'AIM_BINS', 'POW_BINS')}
env.reset([[i, ids[rng.integers(len(ids))], ids[rng.integers(len(ids))], i + 1, -1, 0] for i in range(N)])
keys = ['glob', 'own', 'own_m', 'foe', 'foe_m', 'obj', 'obj_m']; seq = {k: [] for k in keys}; acts = []; seed = N
for t in range(T):
    o = env.observe()
    for k, v in zip(keys, o): seq[k].append(v.reshape(S, *v.shape[2:]).copy())
    act = random_actions(rng, N, env); act[:, :, 1] = rng.random((N, 2)) < 0.1; acts.append(act.reshape(S, -1)); _, done, _ = env.step(act)
    for i in np.nonzero(done)[0]: seed += 1; env.reset([[i, ids[rng.integers(len(ids))], ids[rng.integers(len(ids))], seed, -1, 0]])
obs = {k: torch.from_numpy(np.stack(v)).to(dev) for k, v in seq.items()}
for k in ('own_m', 'foe_m', 'obj_m'): obs[k] = obs[k].bool()
acts = torch.from_numpy(np.stack(acts)).to(dev)
tok = 1 + sum(int(obs[k].any(0).any(0).nonzero().max()) + 1 for k in ('own_m', 'foe_m', 'obj_m'))
net = Policy(dims, a.d, a.layers, 4, a.core).to(dev); opt = torch.optim.Adam(net.parameters(), 3e-4)
print(f'device {dev}, torch {torch.__version__}, {sum(q.numel() for q in net.parameters()):,} weights, {tok} token slots in use')
for B in (256, 512, 1024):
    o = {k: v[:4].flatten(0, 1)[:B] for k, v in obs.items()}; B = o['glob'].shape[0]; h = torch.zeros(B, a.core, device=dev)
    net.act(o, h); sync(); t0 = time.time()
    for _ in range(10): net.act(o, h)
    sync(); print(f'acting, batch {B}: {10 * B / (time.time() - t0):,.0f} decisions/s')
for nb in (16, 32, 64, 128):
    if nb > S: break
    o = {k: v[:, :nb] for k, v in obs.items()}
    def step():
        lp, en, v = net.evaluate(o, torch.zeros(nb, a.core, device=dev), torch.zeros(T, nb, device=dev), acts[:, :nb]); loss = -(lp.mean() * 0.01) + v.pow(2).mean() - 0.01 * en.mean()
        opt.zero_grad(); loss.backward(); opt.step()
    try:
        step(); sync(); t0 = time.time()
        for _ in range(3): step()
        sync(); print(f'gradient step, {nb} sequences x {T} steps: {3 * nb * T / (time.time() - t0):,.0f} samples/s, memory {mem():.1f} GB', flush=True)
    except RuntimeError as e:
        print(f'gradient step, {nb} sequences: failed ({str(e)[:120]})'); break
