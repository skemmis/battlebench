// Compares, for each trained build: the trained brain, the hand-written program, and a bot that does nothing.
import { readFileSync, existsSync } from 'node:fs';
import { runFight } from '../src/sim.js';
import { ROSTER } from '../src/bots.js';
import { policyProgram } from '../src/policy.js';
const names = process.argv.slice(2).filter(a => !a.startsWith('-')), N = 20;
for (const name of names.length ? names : ROSTER.map(b => b.name)) {
  const build = ROSTER.find(b => b.name === name), file = new URL(`../trained/${name}.json`, import.meta.url);
  const brains = { 'hand-written': build.program, 'does nothing': () => ({}) };
  if (existsSync(file)) brains.trained = policyProgram(build, Float32Array.from(JSON.parse(readFileSync(file)).theta));
  for (const [label, program] of Object.entries(brains)) {
    const me = { name, parts: build.parts, program }; let w = 0, n = 0, t = 0, ro = 0, de = 0, selfRo = 0, picked = 0, dealt = 0, taken = 0; const fired = {}, vs = [];
    ROSTER.forEach((opp, oi) => { let ow = 0; for (let s = 0; s < N; s++) { const side = s % 2, r = side ? runFight(opp, me, 9000 + s) : runFight(me, opp, 9000 + s); n++; t += r.t;
      if (r.winner === side) { w++; ow++; if (r.reason === 'ring-out') ro++; else if (r.reason === 'destroyed') de++; } else if (r.winner === 1 - side && r.reason === 'ring-out' && r.dmg[1 - side] < 5) selfRo++;
      picked += r.picked[side]; dealt += r.dmg[side]; taken += r.dmg[1 - side]; for (const k in r.fired[side]) fired[k] = (fired[k] || 0) + r.fired[side][k]; } vs.push(opp.name.slice(0, 4) + ' ' + ow); });
    const fr = Object.entries(fired).map(([k, v]) => k + ' ' + (v / n).toFixed(1)).join(', ');
    console.log(`${name} / ${label}: wins ${(100 * w / n).toFixed(0)}% (by ring-out ${ro}, by destroy ${de}), fell off untouched ${selfRo} of ${n}, avg fight ${(t / n).toFixed(0)} s, damage dealt ${(dealt / n).toFixed(0)} taken ${(taken / n).toFixed(0)}, power-ups ${(picked / n).toFixed(1)}, uses per fight: ${fr || 'none'} | wins of ${N} vs ${vs.join(', ')}`);
  }
}
