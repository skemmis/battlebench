import { parentPort } from 'node:worker_threads';
import { runFight, rng } from '../src/sim.js';
import { ROSTER } from '../src/bots.js';
import { policyProgram, N_PARAMS } from '../src/policy.js';
import { readFileSync } from 'node:fs';
const cache = new Map();
// The sparring pool: the hand-written roster, then any trained brains named in `extra`.
export function pool(extra) { return ROSTER.concat((extra || []).map(n => { if (!cache.has(n)) { const b = ROSTER.find(x => x.name === n), t = JSON.parse(readFileSync(new URL(`../trained/${n}.json`, import.meta.url))); cache.set(n, { name: n + ' (trained)', parts: b.parts, program: policyProgram(b, Float32Array.from(t.theta)) }); } return cache.get(n); })); }
export function noise(seed, out) { const r = rng(seed); for (let i = 0; i < out.length; i += 2) { const u = Math.max(1e-9, r()), v = r(), m = Math.sqrt(-2 * Math.log(u)); out[i] = m * Math.cos(6.283185307 * v); if (i + 1 < out.length) out[i + 1] = m * Math.sin(6.283185307 * v); } return out; }
export function score(build, theta, matchups, extra) {
  const POOL = pool(extra);
  const me = { name: build.name, parts: build.parts, program: policyProgram(build, theta) }; let tot = 0, wins = 0;
  for (const m of matchups) {
    const opp = POOL[m.opp], r = m.side ? runFight(opp, me, m.seed) : runFight(me, opp, m.seed), mine = m.side;
    const won = r.winner === mine, lost = r.winner === 1 - mine; if (won) wins++;
    tot += (won ? 1 : lost ? -1 - 0.3 * (1 - r.t / 55) : 0) + Math.max(-0.3, Math.min(0.3, 0.001 * (r.dmg[mine] - r.dmg[1 - mine])));
  }
  return { fit: tot / matchups.length, wins };
}
if (parentPort) {
  const eps = new Float32Array(N_PARAMS), th = new Float32Array(N_PARAMS);
  parentPort.on('message', ({ base, theta, sigma, jobs, matchups, extra }) => {
    const build = ROSTER.find(b => b.name === base), res = [];
    for (const j of jobs) { noise(j.seed, eps); for (let i = 0; i < N_PARAMS; i++) th[i] = theta[i] + j.sign * sigma * eps[i]; res.push({ id: j.id, ...score(build, th, matchups, extra) }); }
    parentPort.postMessage(res);
  });
}
