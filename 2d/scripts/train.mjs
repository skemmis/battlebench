// Trains a neural network brain for one starter build by evolution strategies:
// try many slightly different copies of the network, fight them, move toward the ones that did better.
// usage: node scripts/train.mjs <BotName> [generations] [pairs] [fightsEach]
import { Worker } from 'node:worker_threads';
import { writeFileSync, existsSync, readFileSync } from 'node:fs';
import { rng } from '../src/sim.js';
import { ROSTER } from '../src/bots.js';
import { N_PARAMS } from '../src/policy.js';
import { noise, score } from './train-worker.mjs';
const [, , base = 'Lobster', gens = 100, pairs = 20, fights = 6] = process.argv, G = +gens, P = +pairs, F = +fights, sigma = 0.08, lr = 0.03;
const build = ROSTER.find(b => b.name === base), file = new URL(`../trained/${base}.json`, import.meta.url);
const r = rng(12345 + base.length * 77 + (process.argv.includes('--resume') ? 999 : 0)), theta = new Float32Array(N_PARAMS), log = [];
if (existsSync(file) && process.argv.includes('--resume')) theta.set(JSON.parse(readFileSync(file)).theta); else noise(999, theta).forEach((v, i) => theta[i] = v * 0.1);
const NW = 4, workers = Array.from({ length: NW }, () => new Worker(new URL('./train-worker.mjs', import.meta.url)));
const ask = (w, msg) => new Promise(res => { w.once('message', res); w.postMessage(msg); });
const m = new Float32Array(N_PARAMS), v = new Float32Array(N_PARAMS), eps = new Float32Array(N_PARAMS), grad = new Float32Array(N_PARAMS);
const evalSet = []; for (let i = 0; i < 48; i++) evalSet.push({ opp: i % ROSTER.length, seed: 5000 + i, side: i % 2 });
const vsArg = process.argv.find(a => a.startsWith('--vs=')), extra = vsArg ? vsArg.slice(5).split(',').filter(n => n && n !== base) : [], NP = ROSTER.length + extra.length;
const t0 = Date.now(), gen0 = existsSync(file) && process.argv.includes('--resume') ? JSON.parse(readFileSync(file)).gens : 0;
for (let g = 1; g <= G; g++) {
  const matchups = []; for (let i = 0; i < F; i++) matchups.push({ opp: (r() * NP) | 0, seed: 100000 + ((r() * 1e6) | 0), side: i % 2 });
  const jobs = []; for (let p = 0; p < P; p++) { const seed = (r() * 2 ** 31) | 0; jobs.push({ id: p * 2, seed, sign: 1 }, { id: p * 2 + 1, seed, sign: -1 }); }
  const chunks = Array.from({ length: NW }, (_, k) => jobs.filter((_, i) => i % NW === k));
  const res = (await Promise.all(chunks.map((c, k) => ask(workers[k], { base, theta, sigma, jobs: c, matchups, extra })))).flat().sort((a, b) => a.id - b.id);
  const order = res.map((x, i) => i).sort((a, b) => res[a].fit - res[b].fit), rank = new Float32Array(res.length); order.forEach((i, k) => rank[i] = k / (res.length - 1) - 0.5);
  grad.fill(0); for (let p = 0; p < P; p++) { noise(jobs[p * 2].seed, eps); const d = rank[p * 2] - rank[p * 2 + 1]; for (let i = 0; i < N_PARAMS; i++) grad[i] += d * eps[i]; }
  for (let i = 0; i < N_PARAMS; i++) { const gi = grad[i] / (P * sigma) - 0.002 * theta[i]; m[i] = 0.9 * m[i] + 0.1 * gi; v[i] = 0.999 * v[i] + 0.001 * gi * gi; theta[i] += lr * (m[i] / (1 - 0.9 ** g)) / (Math.sqrt(v[i] / (1 - 0.999 ** g)) + 1e-8); }
  if (g % 10 === 0 || g === G) {
    const e = score(build, theta, evalSet), row = { gen: gen0 + g, popWinRate: +(res.reduce((a, x) => a + x.wins, 0) / (res.length * F)).toFixed(3), heldOutWinRate: +(e.wins / evalSet.length).toFixed(3), minutes: +((Date.now() - t0) / 60000).toFixed(1) };
    log.push(row); console.log(base, JSON.stringify(row));
    writeFileSync(file, JSON.stringify({ base, gens: gen0 + g, vs: extra, log, theta: Array.from(theta, x => +x.toFixed(4)) }));
  }
}
workers.forEach(w => w.terminate());
