import { validateBuild, createFight, step, decide, fightHash, DECIDE_EVERY } from '../src/sim.js';
import { ROSTER } from '../src/bots.js';
let bad = 0;
for (const b of ROSTER) { const v = validateBuild(b); console.log(b.name.padEnd(10), 'cost', String(v.cost).padStart(3), v.ok ? 'ok' : 'INVALID ' + v.errors.join('; ')); if (!v.ok) bad++; }
const run = seed => { const f = createFight(ROSTER[0], ROSTER[1], seed); while (!f.result && f.tick < 3600) { if (f.tick % DECIDE_EVERY === 0) decide(f, [ROSTER[0], ROSTER[1]]); step(f); } return fightHash(f); };
const a = run(7), b = run(7), c = run(8);
console.log('same seed repeats:', a === b ? 'yes' : 'NO', '| different seed differs:', a !== c ? 'yes' : 'NO');
if (a !== b) bad++;
process.exit(bad ? 1 : 0);
