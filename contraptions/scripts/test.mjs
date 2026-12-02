import { validateBuild, createFight, decide, step, DECIDE_EVERY } from '../src/sim.js';
import { ROSTER } from '../src/bots.js';

let ok = true;
for (const b of ROSTER) {
  const v = validateBuild(b);
  console.log(b.name.padEnd(11), 'parts', String(v.parts).padStart(2), 'weight', String(v.weight).padStart(5), v.ok ? 'ok' : 'FAIL: ' + v.errors.join(', '));
  if (!v.ok) ok = false;
}

// Repeatability check
function hashFight(A, B, seed, tier) {
  const f = createFight(A, B, seed, { tier });
  for (let t = 0; t < 600 && !f.result; t++) {
    if (f.tick % DECIDE_EVERY === 0) decide(f, [A, B]);
    step(f);
  }
  return f.bots.map(b => `${Math.round(b.core.x * 10)},${Math.round(b.core.y * 10)}`).join('|') + '|' + (f.result ? f.result.winner : 'run');
}
const h1 = hashFight(ROSTER[0], ROSTER[1], 7, 0);
const h2 = hashFight(ROSTER[0], ROSTER[1], 7, 0);
const h3 = hashFight(ROSTER[0], ROSTER[1], 8, 0);
console.log('same seed repeats:', h1 === h2 ? 'yes' : 'NO', '| snaps/stability check...');
if (h1 !== h2) ok = false;

// Check no NaNs or spawn explosions across all bots on Tier 0
for (const b of ROSTER) {
  const idle = { name: 'Dummy', parts: [{ id: 'core', shape: 'core', mat: 'wood' }], program: () => ({}) };
  const f = createFight(b, idle, 1, { tier: 0 });
  let nan = false, earlySnaps = 0;
  for (let t = 0; t < 180 && !f.result; t++) {
    if (f.tick % DECIDE_EVERY === 0) decide(f, [b, idle]);
    step(f);
    for (const bd of f.bodies) if (!Number.isFinite(bd.x) || !Number.isFinite(bd.y)) nan = true;
    if (t === 90) earlySnaps = f.bots[0].joints.filter(j => j.broken).length;
  }
  const dx = Math.round(f.bots[0].core.x - f.spawnX[0]);
  console.log('  solo', b.name.padEnd(11), 'moved', String(dx).padStart(4) + 'px in 3s | self-snaps:', earlySnaps, '| nan:', nan);
  if (nan) ok = false;
}
if (!ok) process.exit(1);
