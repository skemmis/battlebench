"""Checks the page's copy of the policy against training: observations (JS vs Rust, including 2D map)
and network outputs (JS vs PyTorch) on the same replayed fights."""
import json, os, subprocess, sys, tempfile
import numpy as np, torch
from bb_env import BBEnv, ROSTER, random_actions, HERE
from model import Policy

rng = np.random.default_rng(3); env = BBEnv(1, 1); ids = [env.add_build(b['parts']) for b in ROSTER]; torch.manual_seed(0)
dims = {k: getattr(env, k) for k in ('G', 'MAXP', 'OWN_F', 'FOE_F', 'MAX_OBJ', 'OBJ_F', 'ACT', 'AIM_BINS', 'POW_BINS', 'MAP_C', 'MAP_H', 'MAP_W', 'PRIV')}
net = Policy(dims, 64, 2, 4, 96).eval()
with torch.no_grad():
    for m in (net.move, net.part_out, net.pow_head): m.weight.mul_(50)
tmp = tempfile.mkdtemp(); ck = os.path.join(tmp, 'ck.pt'); js_net = os.path.join(tmp, 'net.json'); job = os.path.join(tmp, 'job.json')
torch.save(dict(net=net.state_dict(), cfg=net.cfg, state=dict(update=0, frames=0)), ck)
subprocess.run([sys.executable, os.path.join(HERE, 'export.py'), ck, js_net], check=True, capture_output=True)
STEPS = 40; cases = []
for i in range(16):
    a, b = rng.choice(len(ROSTER), 2, replace=False); acts = np.concatenate([random_actions(rng, 1, env) for _ in range(STEPS)]); acts[:, :, 3::3] = rng.random(acts[:, :, 3::3].shape) < 0.3
    cases.append(dict(a=int(a), b=int(b), seed=500 + i, map=i % 7, actions=acts.tolist()))
json.dump(dict(cases=cases), open(job, 'w'))
js = json.loads(subprocess.run(['node', os.path.join(HERE, '..', 'scripts', 'parity-obs.mjs'), job, js_net], capture_output=True, text=True, check=True).stdout)
worst = dict(glob=0.0, own=0.0, foe=0.0, obj=0.0, map=0.0, masks=0, move=0.0, parts=0.0, hidden=0.0); n = 0
for c, rows in zip(cases, js):
    env.reset([[0, ids[c['a']], ids[c['b']], c['seed'], c['map'], 0]]); h = torch.zeros(2, 96)
    for k, row in enumerate(rows):
        g, o, om, f, fm, ob, obm, mp, pv = [x.copy() for x in env.observe()]
        for s in range(2):
            r = row[s]; n += 1
            worst['glob'] = max(worst['glob'], float(np.abs(g[0, s] - r['glob']).max()))
            worst['own'] = max(worst['own'], float(np.abs(o[0, s].ravel() - r['own']).max()))
            worst['foe'] = max(worst['foe'], float(np.abs(f[0, s].ravel() - r['foe']).max()))
            worst['obj'] = max(worst['obj'], float(np.abs(ob[0, s].ravel() - r['obj']).max()))
            worst['map'] = max(worst['map'], float(np.abs(mp[0, s].ravel() - r['map']).max()))
            worst['masks'] += int((om[0, s] != r['ownM']).sum() + (fm[0, s] != r['foeM']).sum() + (obm[0, s] != r['objM']).sum())
        t = lambda x, b=False: torch.from_numpy(x[0]).bool() if b else torch.from_numpy(x[0])
        obs = dict(glob=t(g), own=t(o), own_m=t(om, True), foe=t(f), foe_m=t(fm, True), obj=t(ob), obj_m=t(obm, True), map=t(mp), priv=t(pv))
        with torch.no_grad():
            tok, ty, m, ready, x = net.encode(obs); h = net.gru(x, h); mv, ph, pa, v = net.heads(tok, h, obs['priv'])
        for s in range(2):
            r = row[s]; alive = np.nonzero(om[0, s])[0]
            worst['move'] = max(worst['move'], float(np.abs(mv[s].numpy() - r['move']).max()))
            worst['hidden'] = max(worst['hidden'], float(np.abs(h[s, :8].numpy() - r['h']).max()))
            if len(alive): worst['parts'] = max(worst['parts'], float(np.abs(pa[s, alive].numpy() - np.array(r['parts'])).max()))
        env.step(np.array(c['actions'][k], np.int8)[None])
print(json.dumps(dict(agent_steps=n, largest_differences=worst)))
