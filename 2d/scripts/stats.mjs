import { runFight } from '../src/sim.js';
import { ROSTER } from '../src/bots.js';
const n = ROSTER.length, seeds = +process.argv[2] || 6; let early = 0, tot = 0, hp = 0, hist = {};
const per = ROSTER.map(() => ({ earlyLoss: 0, selfRing: 0 }));
for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j) for (let s = 1; s <= seeds; s++) {
  const r = runFight(ROSTER[i], ROSTER[j], s); tot++; const k = Math.floor(r.t / 5) * 5; hist[k] = (hist[k] || 0) + 1;
  if (r.t < 25) { early++; if (r.winner >= 0) per[r.winner ? i : j].earlyLoss++; }
  hp += r.hp[0] + r.hp[1];
  if (r.reason === 'ring-out' && r.winner >= 0 && r.dmg[r.winner] < 5 && r.t < 25) per[r.winner ? i : j].selfRing++;
}
console.log('ended before flood:', early, 'of', tot, '| mean core hp at end', (hp / tot / 2).toFixed(0), '| end time histogram', JSON.stringify(hist));
ROSTER.forEach((b, i) => console.log(b.name.padEnd(10), 'early losses', per[i].earlyLoss, 'of which untouched ring-outs', per[i].selfRing));
