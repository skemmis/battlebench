"""Checks the Rust core against the JS sim: same builds, seed, map and actions, compared decision by decision.
The two use different math libraries, so tiny rounding differences grow over a fight; we report how long they agree
and whether outcomes match overall."""
import json, os, subprocess, sys, tempfile
import numpy as np
from bb_env import BBEnv, ROSTER, random_actions, HERE

n = int(sys.argv[1]) if len(sys.argv) > 1 else 56
rng = np.random.default_rng(7); env = BBEnv(1, threads=1)
ids = [env.add_build(b['parts']) for b in ROSTER]
cases = []
for i in range(n):
    a, b = rng.choice(len(ROSTER), 2, replace=False)
    acts = np.concatenate([random_actions(rng, 1, env) for _ in range(560)])
    if i % 2: acts[:, :, 3::3] = (rng.random(acts[:, :, 3::3].shape) < 0.15)  # fire less often in half the cases
    cases.append(dict(a=int(a), b=int(b), seed=1000 + i, map=i % 7, noHazards=int(i % 5 == 4), actions=acts.tolist()))
with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as fp: json.dump(dict(cases=cases), fp)
js = json.loads(subprocess.run(['node', os.path.join(HERE, '..', 'scripts', 'parity.mjs'), fp.name], capture_output=True, text=True, check=True).stdout)
terr_ok = same_winner = exact_all = 0; agree = []
for c, j in zip(cases, js):
    env.reset([[0, ids[c['a']], ids[c['b']], c['seed'], c['map'], c['noHazards']]])
    t = env.terrain(0).astype(np.int64).ravel(); h = 0
    # same rolling hash as parity.mjs, done in chunks to stay fast
    for v in t.reshape(-1, 640): 
        for x in v.tolist(): h = (h * 31 + x) & 0xFFFFFFFF
    h = h - (1 << 32) if h >= (1 << 31) else h
    terr_ok += h == j['terrain']
    first_bad, res = None, None
    for k, act in enumerate(c['actions']):
        rew, done, info = env.step(np.array(act, np.int8)[None]); s = env.state(0)
        if k < len(j['rows']) and first_bad is None and not np.allclose(s, j['rows'][k], atol=1e-6, rtol=1e-9): first_bad = k
        if done[0]: res = int(info[0, 0]); break
    jw = j['result']['winner'] if j['result'] else None; jw = -1 if jw is None else jw
    same_winner += res == jw; exact_all += first_bad is None and k + 1 == len(j['rows']); agree.append(first_bad if first_bad is not None else k + 1)
print(json.dumps(dict(fights=n, terrain_identical=int(terr_ok), identical_to_the_end=int(exact_all), same_winner=int(same_winner), median_decisions_identical=float(np.median(agree)), min_decisions_identical=int(min(agree)))))
