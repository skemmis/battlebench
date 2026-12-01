// Probe of the design space: evolve builds under the one generic pilot and see what wins and why.
// node scripts/evolve.mjs [generations] [population] [seed]
import { runFight, validateBuild, PARTS, cellsOf, rng, GX, GY, BUDGET, MAX_SPECIAL } from '../src/sim.js';
import { ROSTER, genericPilot } from '../src/bots.js';
import { randomPile } from './design.mjs';
import { writeFileSync } from 'node:fs';
const gens = +process.argv[2] || 12, N = +process.argv[3] || 24, r = rng(+process.argv[4] || 5);
const fly = b => ({ name: b.name, parts: b.parts, program: genericPilot });
const types = Object.keys(PARTS).filter(t => t !== 'core'), dirs = [0, 180, -90, 90, -45, -135];
const pick = a => a[(r() * a.length) | 0];
function mutate(b) {
  for (let tries = 0; tries < 60; tries++) {
    const parts = b.parts.map(p => ({ ...p })), k = r();
    if (k < .3 && parts.length > 3) { const i = 1 + ((r() * (parts.length - 1)) | 0); if (parts[i].t !== 'core') parts.splice(i, 1); }
    else if (k < .65) { const t = pick(types), d = PARTS[t]; parts.push({ t, x: ((r() * (2 * GX + 1)) | 0) - GX, y: ((r() * (2 * GY + 1)) | 0) - GY, dir: d.dir || d.shape ? pick(dirs) : 0 }); }
    else if (k < .8) { const p = pick(parts); if (p.t !== 'core') { const t = pick(types), d = PARTS[t]; p.t = t; p.dir = d.dir || d.shape ? pick(dirs) : 0; } }
    else if (k < .9) { const p = pick(parts); p.dir = pick(dirs); }
    else { const p = pick(parts); p.x += pick([-1, 0, 1]); p.y += pick([-1, 0, 1]); }
    const c = { name: 'Evo', parts }; if (validateBuild(c).ok) return c;
  }
  return b;
}
let pop = []; for (let i = 0; i < N; i++) pop.push(randomPile(r, 2));
const desc = b => { const c = {}; for (const p of b.parts) if (p.t !== 'core') c[p.t] = (c[p.t] || 0) + 1; const v = validateBuild(b); return `cost ${v.cost} mass ${b.parts.reduce((a, p) => a + PARTS[p.t].mass, 0).toFixed(0)}: ` + Object.entries(c).sort((a, b) => b[1] - a[1]).map(([t, n]) => (n > 1 ? n + ' ' : '') + t).join(', '); };
for (let g = 0; g <= gens; g++) {
  const foes = ROSTER.map(fly).concat(pop.map(fly)), score = pop.map(() => 0), how = pop.map(() => ({})); let n = 0;
  pop.forEach((b, i) => { foes.forEach((o, j) => { if (j === i + ROSTER.length) return; for (let s = 0; s < 2; s++) { const seed = g * 1000 + j * 2 + s, res = s ? runFight(fly(b), o, seed) : runFight(o, fly(b), seed); if (res.winner === (s ? 0 : 1)) { score[i]++; const k = res.reason === 'ring-out' ? res.how : res.reason; how[i][k] = (how[i][k] || 0) + 1; } } }); });
  const per = (foes.length - 1) * 2, order = pop.map((_, i) => i).sort((a, b) => score[b] - score[a]);
  const vsR = b => { let w = 0, m = 0; for (const o of ROSTER) for (let s = 0; s < 6; s++) { const res = s % 2 ? runFight(fly(b), fly(o), 9000 + s) : runFight(fly(o), fly(b), 9000 + s); m++; if (res.winner === (s % 2 ? 0 : 1)) w++; } return 100 * w / m; };
  console.log(`gen ${g}: best ${(100 * score[order[0]] / per).toFixed(0)}%, median ${(100 * score[order[N >> 1]] / per).toFixed(0)}%, worst ${(100 * score[order[N - 1]] / per).toFixed(0)}%. Best beats starters ${vsR(pop[order[0]]).toFixed(0)}%. ${desc(pop[order[0]])} ${JSON.stringify(how[order[0]])}`);
  if (g === gens) { order.slice(0, 5).forEach(i => console.log('  ' + (100 * score[i] / per).toFixed(0) + '% ' + desc(pop[i]) + ' ' + JSON.stringify(how[i]))); writeFileSync(new URL('../evolved.json', import.meta.url), JSON.stringify(order.slice(0, 5).map(i => pop[i]))); break; }
  const keep = order.slice(0, N >> 1).map(i => pop[i]); pop = keep.concat(keep.map(b => mutate(r() < .3 ? mutate(b) : b)));
}
