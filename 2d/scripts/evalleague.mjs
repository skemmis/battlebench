// How good is a league-trained network as a pilot? For each starter build: the network vs the hand-written program vs doing nothing,
// each against all eight hand-written bots.   node scripts/evalleague.mjs [trained/league/main.json] [fights per opponent]
import { readFileSync } from 'node:fs';
import { runFight } from '../src/sim.js';
import { ROSTER } from '../src/bots.js';
import { loadNet, makePilot } from '../src/rlnet.js';
const file = process.argv[2] || new URL('../trained/league/main.json', import.meta.url), N = +(process.argv[3] || 10);
const json = JSON.parse(readFileSync(file, 'utf8')), pilot = makePilot(loadNet(json)), t0 = Date.now();
console.log(`network from update ${json.update}, ${json.frames} agent steps of practice; ${N} fights against each of ${ROSTER.length} hand-written bots`);
const tot = {};
for (const build of ROSTER) {
  const line = [];
  for (const [label, me] of [['network', { name: build.name, parts: build.parts, rl: pilot }], ['hand-written', build], ['does nothing', { name: build.name, parts: build.parts, program: () => ({}) }]]) {
    let w = 0, n = 0, ro = 0, de = 0, dealt = 0, t = 0;
    for (const opp of ROSTER) for (let s = 0; s < N; s++) { const side = s % 2, r = side ? runFight(opp, me, 7000 + s) : runFight(me, opp, 7000 + s); n++; t += r.t; dealt += r.dmg[side];
      if (r.winner === side) { w++; if (r.reason === 'ring-out') ro++; else if (r.reason === 'destroyed') de++; } }
    line.push(`${label} ${(100 * w / n).toFixed(0)}% (ring-out ${ro}, destroy ${de}, dmg ${(dealt / n).toFixed(0)}, ${(t / n).toFixed(0)} s)`); tot[label] = (tot[label] || 0) + w / n / ROSTER.length;
  }
  console.log(build.name.padEnd(9), line.join(' | '));
}
console.log('overall  ', Object.entries(tot).map(([k, v]) => `${k} ${(100 * v).toFixed(0)}%`).join(' | '), `(${((Date.now() - t0) / 1000).toFixed(0)} s)`);
