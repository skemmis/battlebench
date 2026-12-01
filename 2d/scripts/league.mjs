import { runFight } from '../src/sim.js';
import { ROSTER } from '../src/bots.js';
const seeds = +process.argv[2] || 10, base = +process.argv[3] || 1;
const n = ROSTER.length, wins = ROSTER.map(() => 0), played = ROSTER.map(() => 0), reasons = {}, grid = ROSTER.map(() => ROSTER.map(() => 0));
let fights = 0, ticks = 0, errs = new Set(); const t0 = performance.now();
for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { if (i === j) continue;
  for (let s = 0; s < seeds; s++) { const r = runFight(ROSTER[i], ROSTER[j], base + s); fights++; ticks += r.ticks; played[i]++; played[j]++;
    reasons[r.winner < 0 ? 'draw' : r.reason] = (reasons[r.winner < 0 ? 'draw' : r.reason] || 0) + 1;
    if (r.winner === 0) { wins[i]++; grid[i][j]++; } if (r.winner === 1) { wins[j]++; grid[j][i]++; }
    r.errs.forEach((e, k) => e && errs.add(ROSTER[k ? j : i].name + ': ' + e)); } }
const sec = (performance.now() - t0) / 1000;
console.log(`${fights} fights in ${sec.toFixed(1)} s = ${(fights / sec * 60).toFixed(0)} fights/min on one core, average fight ${(ticks / fights / 60).toFixed(1)} s of game time`);
console.log('ended by:', JSON.stringify(reasons));
console.log(''.padEnd(10) + ROSTER.map(b => b.name.slice(0, 5).padStart(6)).join('') + '   win%');
ROSTER.map((b, i) => i).sort((a, b) => wins[b] / played[b] - wins[a] / played[a]).forEach(i => console.log(ROSTER[i].name.padEnd(10) + grid[i].map((g, j) => (i === j ? '-' : String(g)).padStart(6)).join('') + '   ' + (100 * wins[i] / played[i]).toFixed(0).padStart(3)));
if (errs.size) console.log('program errors:', [...errs]);
