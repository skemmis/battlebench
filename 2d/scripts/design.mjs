// Does design matter? Three checks, all with fixed seeds.
//  1. Idle: each starter bot against a copy of each other starter that does nothing. An idle bot should almost never win.
//  2. Piles: random legal piles of parts against the starters, everyone flown by the same generic pilot. Piles should lose badly.
//  3. Ablation (pass "ablate"): take one part off a starter and see if it gets worse. No part should be dead weight.
import { runFight, validateBuild, PARTS, cellsOf, rng, GX, GY, BUDGET, MAX_SPECIAL } from '../src/sim.js';
import { ROSTER, genericPilot } from '../src/bots.js';
const seeds = +process.argv[2] || 4, mode = process.argv[3] || '';
const pct = (a, b) => (100 * a / Math.max(1, b)).toFixed(0).padStart(3) + '%';

export function randomPile(r, movers) {
  const types = Object.keys(PARTS).filter(t => t !== 'core'), dirs = [0, 180, -90, 90, -45, -135];
  for (;;) {
    const parts = [{ t: 'core', x: 0, y: 0, dir: 0 }], used = new Set(['0,0']); let cost = 0, special = 0; const want = 6 + ((r() * 12) | 0);
    for (let tries = 0; tries < 300 && parts.length < want; tries++) {
      const t = movers && parts.length <= movers ? (r() < .7 ? 'wheel' : 'leg') : types[(r() * types.length) | 0], d = PARTS[t];
      if (cost + d.cost > BUDGET || (d.group !== 'structure' && special >= MAX_SPECIAL)) continue;
      const p = { t, x: ((r() * (2 * GX + 1)) | 0) - GX, y: ((r() * (2 * GY + 1)) | 0) - GY, dir: d.dir || d.shape ? dirs[(r() * dirs.length) | 0] : 0 };
      const cs = cellsOf(p).map(([ox, oy]) => [p.x + ox, p.y + oy]);
      if (cs.some(([x, y]) => Math.abs(x) > GX || Math.abs(y) > GY || used.has(x + ',' + y))) continue;
      if (!cs.some(([x, y]) => [[1, 0], [-1, 0], [0, 1], [0, -1]].some(([ax, ay]) => used.has((x + ax) + ',' + (y + ay))))) continue;
      parts.push(p); cs.forEach(([x, y]) => used.add(x + ',' + y)); cost += d.cost; if (d.group !== 'structure') special++;
    }
    const b = { name: 'Pile', parts }; if (validateBuild(b).ok) return b;
  }
}
const fly = b => ({ name: b.name, parts: b.parts, program: genericPilot });

if (!import.meta.url.endsWith(process.argv[1].split('/').pop())) { /* imported for randomPile only */ } else if (mode !== 'ablate') {
  let idleWins = 0, idleN = 0; const per = [];
  for (const a of ROSTER) { let w = 0, n = 0; for (const b of ROSTER) for (let s = 1; s <= seeds; s++) { const idle = { name: b.name, parts: b.parts, program: () => ({}) }; const r = s % 2 ? runFight(a, idle, s) : runFight(idle, a, s); n++; if (r.winner === (s % 2 ? 1 : 0)) w++; } per.push(a.name + ' ' + pct(w, n)); idleWins += w; idleN += n; }
  console.log(`1. An idle bot wins ${pct(idleWins, idleN)} of ${idleN} fights. Lost to an idle bot, by attacker: ${per.join(', ')}`);
  for (const movers of [0, 2]) {
    const r = rng(99 + movers), piles = []; for (let i = 0; i < 24; i++) piles.push(randomPile(r, movers));
    let pw = 0, dw = 0, n = 0; const per = ROSTER.map(() => 0);
    ROSTER.forEach((d, di) => piles.forEach((p, pi) => { for (let s = 1; s <= Math.max(1, seeds >> 1); s++) { const seed = pi * 7 + s, r = (pi + s) % 2 ? runFight(fly(d), fly(p), seed) : runFight(fly(p), fly(d), seed), dside = (pi + s) % 2 ? 0 : 1; n++; if (r.winner === dside) { dw++; per[di]++; } else if (r.winner >= 0) pw++; } }));
    const each = n / ROSTER.length;
    console.log(`2. Random piles${movers ? ' given ' + movers + ' wheels or legs first' : ''} vs starters, same pilot: starters win ${pct(dw, n)}, piles ${pct(pw, n)}, draws ${pct(n - dw - pw, n)} of ${n}. By starter: ${ROSTER.map((d, i) => d.name + ' ' + pct(per[i], each)).join(', ')}`);
  }
  let ow = 0, gw = 0, n = 0;
  for (const a of ROSTER) for (const b of ROSTER) if (a !== b) for (let s = 1; s <= Math.max(1, seeds >> 1); s++) { const r = runFight(a, fly(b), s); n++; if (r.winner === 0) ow++; else if (r.winner === 1) gw++; }
  console.log(`   For reference, a starter with its own program beats another starter on the generic pilot ${pct(ow, n)} to ${pct(gw, n)}.`);
} else {
  const score = b => { let w = 0, n = 0; for (const o of ROSTER) if (o.name !== b.name) for (let s = 1; s <= seeds; s++) { const r = s % 2 ? runFight(fly(b), fly(o), s) : runFight(fly(o), fly(b), s); n++; if (r.winner === (s % 2 ? 0 : 1)) w++; } return 100 * w / n; };
  for (const b of ROSTER) {
    const base = score(b), rows = [];
    b.parts.forEach((p, i) => { if (p.t === 'core') return; const cut = { name: b.name, parts: b.parts.filter((_, k) => k !== i) }; if (!validateBuild(cut).ok) return; rows.push([p.t + '@' + p.x + ',' + p.y, score(cut) - base]); });
    rows.sort((a, b) => a[1] - b[1]);
    console.log(b.name.padEnd(9), 'wins', base.toFixed(0) + '%.', 'Without:', rows.map(([k, d]) => `${k} ${d >= 0 ? '+' : ''}${d.toFixed(0)}`).join(', '));
  }
}
