"""Verifies exact JS <-> Rust physics & observation parity across all 7 terrain tiers!"""
import json
import os
import subprocess
import numpy as np
from env import VecContraptionsEnv, load_roster, ACT_DIM

roster = load_roster()
here = os.path.dirname(os.path.abspath(__file__))

# Deterministic synthetic raw-force action sequence (40 decision steps = 2.0s of physics)
rng = np.random.default_rng(42)
T = 40
seq_a = rng.uniform(-1, 1, size=(T, ACT_DIM)).astype(np.float32)
seq_b = rng.uniform(-1, 1, size=(T, ACT_DIM)).astype(np.float32)

js_script = f"""
import {{ createFight, step, DECIDE_EVERY }} from './src/sim.js';
import {{ buildObs, decodeAction }} from './src/rlobs.js';
import {{ ROSTER }} from './src/bots.js';
const seqA = {json.dumps(seq_a.tolist())};
const seqB = {json.dumps(seq_b.tolist())};
const out = [];
for (let tier = 0; tier <= 6; tier++) {{
  const aIdx = tier % ROSTER.length, bIdx = (tier + 1) % ROSTER.length;
  const f = createFight(ROSTER[aIdx], ROSTER[bIdx], 1, {{ tier }});
  let prevA = new Float32Array(16), prevB = new Float32Array(16);
  for (let t = 0; t < seqA.length; t++) {{
    f.bots[0].act = decodeAction(f.bots[0], seqA[t]);
    f.bots[1].act = decodeAction(f.bots[1], seqB[t]);
    const nm0 = f.bots[0].joints.filter(j => j.type !== 'fixed').length;
    const nm1 = f.bots[1].joints.filter(j => j.type !== 'fixed').length;
    prevA.fill(0); prevB.fill(0);
    for (let i = 0; i < Math.min(12, nm0); i++) prevA[i] = Math.max(-1, Math.min(1, seqA[t][i]));
    for (let c = 0; c < Math.min(4, f.bots[0].clamps.length); c++) prevA[12 + c] = Math.max(-1, Math.min(1, seqA[t][12 + c]));
    for (let i = 0; i < Math.min(12, nm1); i++) prevB[i] = Math.max(-1, Math.min(1, seqB[t][i]));
    for (let c = 0; c < Math.min(4, f.bots[1].clamps.length); c++) prevB[12 + c] = Math.max(-1, Math.min(1, seqB[t][12 + c]));
    for (let k = 0; k < DECIDE_EVERY && !f.result; k++) step(f);
  }}
  out.push({{
    tier, aIdx, bIdx,
    obsA: Array.from(buildObs(f, 0, undefined, false, prevA)),
    obsB: Array.from(buildObs(f, 1, undefined, false, prevB)),
    done: !!f.result,
  }});
}}
console.log(JSON.stringify(out));
"""
res = subprocess.run(
    ["node", "--input-type=module", "-e", js_script],
    cwd=os.path.join(here, ".."),
    capture_output=True, text=True, check=True,
)
js_cases = json.loads(res.stdout)

env = VecContraptionsEnv(roster, n_envs=1)
max_err_all = 0.0
for c in js_cases:
    env.reset_one(0, c["aIdx"], c["bIdx"], tier=c["tier"], solo=False)
    for t in range(T):
        env.step(seq_a[t:t+1], seq_b[t:t+1], shaping_w=0.0)
    err_a = float(np.max(np.abs(env.obs_a[0] - np.array(c["obsA"], dtype=np.float32))))
    err_b = float(np.max(np.abs(env.obs_b[0] - np.array(c["obsB"], dtype=np.float32))))
    err = max(err_a, err_b)
    max_err_all = max(max_err_all, err)
    status = "OK" if err < 1e-4 else "DRIFT"
    print(f"Tier {c['tier']} ({roster[c['aIdx']]['name']} vs {roster[c['bIdx']]['name']}): max obs diff = {err:.2e} [{status}]")

assert max_err_all < 1e-4, f"JS<->Rust parity drift too large: {max_err_all}"
print(f"\nALL 7 TIERS PASSED JS<->RUST PARITY (max diff {max_err_all:.2e})!")
