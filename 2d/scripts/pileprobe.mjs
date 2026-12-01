// Which parts make a random pile win? Many random piles fight the starters on the same generic pilot;
// we then compare the win rate of piles that have a part against piles that do not. Shows what is too strong or dead weight.
import { runFight, PARTS, rng, validateBuild } from '../src/sim.js';
import { ROSTER, genericPilot } from '../src/bots.js';
import { randomPile } from './design.mjs';
const N = +process.argv[2] || 150, fly = b => ({ name: b.name, parts: b.parts, program: genericPilot }), r = rng(4242), rows = [];
const how = {};
for (let i = 0; i < N; i++) {
  const p = randomPile(r, i % 2 ? 2 : 0); let w = 0, n = 0;
  ROSTER.forEach((d, di) => { const seed = i * 13 + di, res = (i + di) % 2 ? runFight(fly(d), fly(p), seed) : runFight(fly(p), fly(d), seed), ps = (i + di) % 2 ? 1 : 0; n++; if (res.winner === ps) { w++; const k = res.how || res.cause || '?'; how[k] = (how[k] || 0) + 1; } });
  const c = {}; for (const q of p.parts) c[q.t] = (c[q.t] || 0) + 1;
  rows.push({ win: w / n, c, cost: validateBuild(p).cost, n: p.parts.length });
}
const mean = a => a.reduce((s, x) => s + x, 0) / Math.max(1, a.length), pc = v => (100 * v).toFixed(0).padStart(3) + '%';
console.log('piles', N, 'overall win', pc(mean(rows.map(x => x.win))), 'wins by', JSON.stringify(how));
const out = Object.keys(PARTS).filter(t => t !== 'core').map(t => { const a = rows.filter(x => x.c[t]), b = rows.filter(x => !x.c[t]); return [t, mean(a.map(x => x.win)), mean(b.map(x => x.win)), a.length]; }).sort((a, b) => (b[1] - b[2]) - (a[1] - a[2]));
for (const [t, a, b, n] of out) console.log(t.padEnd(9), 'with', pc(a), 'without', pc(b), 'diff', ((a - b) * 100).toFixed(0).padStart(4), ' (in', n, 'piles)');
for (const [lo, hi] of [[0, 40], [40, 60], [60, 80], [80, 101]]) { const a = rows.filter(x => x.cost >= lo && x.cost < hi); console.log('cost', lo, 'to', hi, pc(mean(a.map(x => x.win))), 'n', a.length); }
const top = rows.slice().sort((a, b) => b.win - a.win).slice(0, 8); for (const x of top) console.log(pc(x.win), 'cost', x.cost, JSON.stringify(x.c));
