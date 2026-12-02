import { runFight } from '../src/sim.js';
import { ROSTER } from '../src/bots.js';

const seeds = +(process.argv[2] || 3), tier = +(process.argv[3] || 0);
const n = ROSTER.length, wins = ROSTER.map(() => 0), played = ROSTER.map(() => 0), grid = ROSTER.map(() => ROSTER.map(() => 0));
const reasons = {}; let fights = 0, ticks = 0, totalSnaps = 0;
const t0 = performance.now();
for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
  if (i === j) continue;
  for (let s = 0; s < seeds; s++) {
    const r = runFight(ROSTER[i], ROSTER[j], 10 + s, { tier });
    fights++; ticks += r.ticks; totalSnaps += r.snaps[0] + r.snaps[1];
    played[i]++; played[j]++;
    reasons[r.reason] = (reasons[r.reason] || 0) + 1;
    if (r.winner === 0) { wins[i]++; grid[i][j]++; }
    else if (r.winner === 1) { wins[j]++; grid[j][i]++; }
  }
}
const sec = (performance.now() - t0) / 1000;
console.log(`Tier ${tier} | ${fights} fights in ${sec.toFixed(1)}s = ${(fights / sec * 60).toFixed(0)} fights/min | avg ${(ticks / fights / 60).toFixed(1)}s | avg snaps/fight ${(totalSnaps / fights).toFixed(2)}`);
console.log('ended by:', JSON.stringify(reasons));
console.log(''.padEnd(11) + ROSTER.map(b => b.name.slice(0, 6).padStart(7)).join('') + '   win%');
ROSTER.map((_, i) => i).sort((a, b) => wins[b] / played[b] - wins[a] / played[a]).forEach(i => {
  console.log(ROSTER[i].name.padEnd(11) + grid[i].map((g, j) => (i === j ? '-' : String(g)).padStart(7)).join('') + '   ' + (100 * wins[i] / played[i]).toFixed(0).padStart(3));
});
