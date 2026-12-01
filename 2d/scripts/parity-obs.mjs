// Replays recorded fights in the JS sim and prints what the JS policy code sees and outputs, for rl/parity_net.py to compare.
import { readFileSync } from 'node:fs';
import { createFight, step, DECIDE_EVERY, MAP_TYPES } from '../src/sim.js';
import { decodeAction } from '../src/rlact.js';
import { observeRL } from '../src/rlobs.js';
import { loadNet, policyStep } from '../src/rlnet.js';
import { ROSTER } from '../src/bots.js';
const job = JSON.parse(readFileSync(process.argv[2], 'utf8')), net = loadNet(JSON.parse(readFileSync(process.argv[3], 'utf8'))), out = [];
const arr = a => Array.from(a);
for (const c of job.cases) {
  const f = createFight(ROSTER[c.a], ROSTER[c.b], c.seed, { map: MAP_TYPES[c.map] }), rows = [], hs = [new Float32Array(net.cfg.core), new Float32Array(net.cfg.core)];
  c.actions.forEach((act, k) => {
    if (f.result) return;
    const row = [];
    for (let s = 0; s < 2; s++) { const o = observeRL(f, s), r = policyStep(net, o, hs[s], () => 0.5);
      row.push({ glob: arr(o.glob), own: arr(o.own), ownM: arr(o.ownM), foe: arr(o.foe), foeM: arr(o.foeM), obj: arr(o.obj), objM: arr(o.objM), map: arr(o.map), move: arr(r.logits.move), parts: r.logits.parts.map(arr), h: arr(hs[s]).slice(0, 8) }); }
    rows.push(row);
    for (let s = 0; s < 2; s++) if (f.bots[s].alive) f.bots[s].act = decodeAction(f, s, act[s]);
    for (let i = 0; i < DECIDE_EVERY && !f.result; i++) step(f);
  });
  out.push(rows);
}
process.stdout.write(JSON.stringify(out));
