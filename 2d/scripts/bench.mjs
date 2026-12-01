import { runFight, createFight, step } from '../src/sim.js';
import { ROSTER } from '../src/bots.js';
let t0 = performance.now(), fights = 0, ticks = 0;
for (let s = 1; s <= 12; s++) for (let i = 0; i < ROSTER.length; i++) { const r = runFight(ROSTER[i], ROSTER[(i + 1 + s) % ROSTER.length === i ? (i + 1) % ROSTER.length : (i + 1 + s) % ROSTER.length], s); fights++; ticks += r.ticks; }
let sec = (performance.now() - t0) / 1000;
console.log(`with programs: ${fights} fights, ${(sec / fights * 1000).toFixed(1)} ms per fight, ${(fights / sec * 60).toFixed(0)} fights/min, ${(ticks / sec).toFixed(0)} steps/s`);
t0 = performance.now(); ticks = 0;
for (let s = 1; s <= 40; s++) { const f = createFight(ROSTER[s % 8], ROSTER[(s + 3) % 8], s); for (let k = 0; k < 1800 && !f.result; k++) { step(f); ticks++; } }
sec = (performance.now() - t0) / 1000;
console.log(`sim only (idle bots): ${(ticks / sec).toFixed(0)} steps/s`);
