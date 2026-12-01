// Replays a recorded fight (builds, seed, map, one action row per side per decision) in the JS sim and prints its state after each decision.
// rl/parity.py runs the same thing in the Rust core and compares.
import { readFileSync } from 'node:fs';
import { createFight, step, DECIDE_EVERY, MAP_TYPES } from '../src/sim.js';
import { decodeAction } from '../src/rlact.js';
import { ROSTER } from '../src/bots.js';
const job = JSON.parse(readFileSync(process.argv[2], 'utf8')), out = [];
for (const c of job.cases) {
  const f = createFight(ROSTER[c.a], ROSTER[c.b], c.seed, { map: c.map < 0 ? undefined : MAP_TYPES[c.map], noHazards: !!c.noHazards }), rows = [];
  let terrain = 0; for (let i = 0; i < f.terrain.length; i++) terrain = (terrain * 31 + f.terrain[i]) | 0;
  for (const act of c.actions) {
    if (f.result) break;
    for (let s = 0; s < 2; s++) if (f.bots[s].alive) f.bots[s].act = decodeAction(f, s, act[s]);
    for (let k = 0; k < DECIDE_EVERY && !f.result; k++) step(f);
    const r = [f.tick, f.gooY];
    for (const b of f.bots) r.push(b.x, b.y, b.vx, b.vy, b.a, b.w, b.core.hp, b.alive ? 1 : 0);
    r.push(f.shells.length, f.props.filter(p => p.alive).length, f.mines.filter(m => !m.dead).length, f.crates.filter(c => !c.dead).length);
    rows.push(r);
  }
  out.push({ terrain, rows, result: f.result || null });
}
process.stdout.write(JSON.stringify(out));
