// Physics Realism & Feel Audit for BattleBench Contraptions.
// Catches "touch-and-explode" glitches, Baumgarte energy spikes, stretchy joints, and confetti breakage!
import { createFight, step, decide, DECIDE_EVERY } from '../src/sim.js';
import { ROSTER } from '../src/bots.js';

function toWorld(b, lx, ly) {
  const c = Math.cos(b.a), s = Math.sin(b.a);
  return [b.x + lx * c - ly * s, b.y + lx * s + ly * c];
}

function auditFight(A, B, seed, tier = 0) {
  const f = createFight(A, B, seed, { tier }), bots = [A, B];
  let maxV = 0, maxW = 0, maxJointErr = 0, maxDV = 0;
  let firstContactT = -1, firstSnapT = -1;
  const snapTimes = [[], []];
  const prevV = new Map();

  while (!f.result) {
    if (f.tick % DECIDE_EVERY === 0) decide(f, bots);
    step(f);

    if (firstContactT < 0 && (f.bots[0].hitT > 0 || f.bots[1].hitT > 0)) firstContactT = f.t;
    for (const e of f.events) {
      if (e.e === 'snap') {
        if (firstSnapT < 0) firstSnapT = f.t;
        if (e.side === 0 || e.side === 1) snapTimes[e.side].push(f.t);
      }
    }

    for (const b of f.bodies) {
      const sp = Math.hypot(b.vx, b.vy);
      if (sp > maxV) maxV = sp;
      if (Math.abs(b.w) > maxW) maxW = Math.abs(b.w);
      const pv = prevV.get(b);
      if (pv) {
        const dv = Math.hypot(b.vx - pv[0], b.vy - pv[1]);
        if (dv > maxDV) maxDV = dv;
      }
      prevV.set(b, [b.vx, b.vy]);
    }
    for (const j of f.joints) {
      if (j.broken || j.type === 'piston') continue;
      const [ax, ay] = toWorld(j.A, j.ax, j.ay);
      const [bx, by] = toWorld(j.B, j.bx, j.by);
      const err = Math.hypot(bx - ax, by - ay);
      if (err > maxJointErr) maxJointErr = err;
    }
  }

  let burstEvents = 0;
  for (const ts of snapTimes) {
    for (let i = 1; i < ts.length; i++) {
      if (ts[i] - ts[i - 1] < 0.25) burstEvents++;
    }
  }
  const totalSnaps = snapTimes[0].length + snapTimes[1].length;
  const snapDelay = firstContactT >= 0 && firstSnapT >= 0 ? firstSnapT - firstContactT : null;
  return {
    name: `${A.name} vs ${B.name}`,
    t: f.result.t, reason: f.result.reason, winner: f.result.winner,
    maxV, maxW, maxDV, maxJointErr, totalSnaps, burstEvents, snapDelay, firstContactT, firstSnapT,
  };
}

const tier = +(process.argv[2] || 0);
const results = [];
for (let i = 0; i < ROSTER.length; i++) {
  for (let j = i + 1; j < ROSTER.length; j++) {
    results.push(auditFight(ROSTER[i], ROSTER[j], 1 + i * 7 + j, tier));
  }
}

const avg = fn => results.reduce((s, r) => s + fn(r), 0) / results.length;
const max = fn => Math.max(...results.map(fn));
const bursts = results.filter(r => r.burstEvents > 0).length;
const instantSnaps = results.filter(r => r.snapDelay !== null && r.snapDelay < 0.2).length;
const delays = results.filter(r => r.snapDelay !== null).map(r => r.snapDelay);

console.log(`=== PHYSICS REALISM AUDIT (Tier ${tier}, ${results.length} matchups) ===`);
console.log(`avg fight len:      ${avg(r => r.t).toFixed(2)}s  (target: 7-18s)`);
console.log(`max body speed:     ${max(r => r.maxV).toFixed(0)} px/s  avg peak: ${avg(r => r.maxV).toFixed(0)} px/s  (target: < 700)`);
console.log(`max 1-frame dV:     ${max(r => r.maxDV).toFixed(0)} px/s  avg peak: ${avg(r => r.maxDV).toFixed(0)} px/s  (target: < 300)`);
console.log(`max ang speed:      ${max(r => r.maxW).toFixed(1)} rad/s  (target: < 28)`);
console.log(`max joint stretch:  ${max(r => r.maxJointErr).toFixed(1)} px  avg peak: ${avg(r => r.maxJointErr).toFixed(1)} px  (target: < 4)`);
console.log(`avg snaps/fight:    ${avg(r => r.totalSnaps).toFixed(2)}  (target: 0.8-2.5)`);
console.log(`confetti bursts:    ${bursts}/${results.length} fights had 2+ snaps within 0.25s  (target: 0)`);
console.log(`instant-touch snap: ${instantSnaps}/${results.length} fights snapped <0.2s after 1st touch  (target: 0)`);
if (delays.length) console.log(`median snap delay:  ${delays.sort((a, b) => a - b)[Math.floor(delays.length / 2)].toFixed(2)}s after 1st touch`);
console.log('\nWorst 5 by burst/speed:');
for (const r of [...results].sort((a, b) => (b.burstEvents * 500 + b.maxV) - (a.burstEvents * 500 + a.maxV)).slice(0, 5)) {
  console.log(`  ${r.name.padEnd(24)} t=${r.t.toFixed(1)}s  snaps=${r.totalSnaps}  bursts=${r.burstEvents}  maxV=${r.maxV.toFixed(0)}  dV=${r.maxDV.toFixed(0)}  stretch=${r.maxJointErr.toFixed(1)}px  delay=${r.snapDelay == null ? '-' : r.snapDelay.toFixed(2) + 's'}`);
}
