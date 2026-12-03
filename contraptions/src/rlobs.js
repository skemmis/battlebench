// Canonical RL Observation & Action interface for BattleBench Contraptions (v2: Memory + Enemy Limbs + Rhythm).
// Mirrors Rust core/src/lib.rs 1:1 so trained stateful GRU pilots run identically in the browser viewer!
import { W, H, JOINT_TYPES, wrap, clamp, surfaceYAt } from './sim.js';

export const OBS_DIM = 200;
export const MAX_MOTORS = 12;
export const MAX_CLAMPS = 4;
export const ACT_DIM = MAX_MOTORS + MAX_CLAMPS; // 16 continuous outputs: 12 motors [-1,1] + 4 clamps (>0 = ON)

const PROBE_OFFSETS = [-120, -70, -30, 0, 30, 70, 120];
const RHYTHM_HZ = [0.75, 1.5, 2.8];

export function controllableJoints(bot) {
  return bot.joints.filter(j => JOINT_TYPES[j.type]?.controllable).slice(0, MAX_MOTORS);
}

function limbGrounded(bot, body) {
  if (body.grounded) return 1;
  for (let i = 0; i < bot.joints.length; i++) {
    const ch = bot.joints[i];
    if (!ch.broken && ch.A === body && ch.type === 'fixed' && ch.B.grounded) return 1;
  }
  return 0;
}

export function buildObs(f, side, out = new Float32Array(OBS_DIM), solo = false, prevAct = null) {
  out.fill(0);
  const me = f.bots[side];
  const isSolo = (solo || !!f.coinMode || f.bots.length < 2) && !f.crateMode;
  const foe = isSolo ? me : f.bots[1 - side];
  const sg = side === 0 ? 1 : -1;
  const c = me.core, fc = foe.core;
  const intact = me.bodies.filter(p => !p.detached).reduce((s, p) => s + p.m, 0) / me.initMass;
  const fIntact = (isSolo || f.crateMode) ? 1 : foe.bodies.filter(p => !p.detached).reduce((s, p) => s + p.m, 0) / foe.initMass;
  const [e0, e1] = f.stageEdges;
  const edgeBack = sg > 0 ? c.x - e0 : e1 - c.x;
  const edgeFront = sg > 0 ? e1 - c.x : c.x - e0;

  let k = 0;
  // 0..15: Self core + arena bounds + stage tier
  out[k++] = ((c.x - W / 2) / (W / 2)) * sg;
  out[k++] = (c.y - 280) / 160;
  out[k++] = (c.vx * sg) / 300;
  out[k++] = c.vy / 300;
  out[k++] = Math.sin(c.a * sg);
  out[k++] = Math.cos(c.a);
  out[k++] = (c.w * sg) / 12;
  out[k++] = me.stillT / 8;
  out[k++] = intact;
  out[k++] = f.t / f.maxT;
  out[k++] = clamp(edgeBack / 300, -1, 2);
  out[k++] = clamp(edgeFront / 300, -1, 2);
  out[k++] = clamp((f.gooY - c.y) / 200, -1, 2);
  out[k++] = f.tier / 6;
  out[k++] = (!isSolo && !f.crateMode) ? 1 : (f.crateMode ? 0.5 : 0);

  // 15..22: 7 local terrain elevation probes
  for (let i = 0; i < PROBE_OFFSETS.length; i++) {
    const sy = surfaceYAt(f, c.x + sg * PROBE_OFFSETS[i]);
    out[k++] = sy > H ? 1.5 : clamp((sy - c.y) / 120, -1.5, 1.5);
  }

  // 22..32: UNIFIED target senses across Stage 1 (Coin), Stage 2a (Crate), and Stage 2b (1v1 Rival)!
  if (!isSolo) {
    const fEdge = Math.min(fc.x - e0, e1 - fc.x);
    const tdx = (fc.x - c.x) * sg;
    const tdy = fc.y - c.y;
    const tdist = Math.hypot(tdx, tdy);
    out[k++] = clamp(tdx / 300, -2.5, 2.5);
    out[k++] = clamp(tdy / 160, -2, 2);
    out[k++] = clamp(tdist / 300, 0, 3);
    out[k++] = tdx > 8 ? 1 : (tdx < -8 ? -1 : tdx / 8);
    out[k++] = (fc.vx * sg) / 300;
    out[k++] = fc.vy / 300;
    out[k++] = Math.sin(fc.a * sg);
    out[k++] = 1 - Math.cos(fc.a);
    out[k++] = 1 - fIntact;
    out[k++] = clamp(fEdge / 300, -1, 2);
  } else if (f.coinMode) {
    const cdx = (f.coinX - c.x) * sg;
    const cdy = f.coinY - c.y;
    const cdist = Math.hypot(cdx, cdy);
    const cEdge = Math.min(f.coinX - e0, e1 - f.coinX);
    out[k++] = clamp(cdx / 300, -2.5, 2.5);
    out[k++] = clamp(cdy / 160, -2, 2);
    out[k++] = clamp(cdist / 300, 0, 3);
    out[k++] = cdx > 8 ? 1 : (cdx < -8 ? -1 : cdx / 8);
    k += 5;
    out[k++] = clamp(cEdge / 300, -1, 2);
  } else {
    k += 10;
  }

  // 32..36: Nearest loose boulder or severed debris
  let bestB = null, bestD = 1e9;
  for (const b of f.bodies) {
    if (b.kind === 'boulder' || b.detached) {
      const d = Math.hypot(b.x - c.x, b.y - c.y);
      if (d < bestD) { bestD = d; bestB = b; }
    }
  }
  if (bestB) {
    out[k++] = clamp(((bestB.x - c.x) * sg) / 300, -2, 2);
    out[k++] = clamp((bestB.y - c.y) / 160, -2, 2);
    out[k++] = (bestB.vx * sg) / 300;
    out[k++] = 1;
  } else {
    k += 4;
  }

  // 36..132: Up to 12 controllable motor joints (8 floats each)
  const mjs = controllableJoints(me);
  for (let i = 0; i < MAX_MOTORS; i++) {
    const j = mjs[i];
    if (j) {
      out[k++] = 1;
      out[k++] = j.type === 'hinge' ? 0.25 : j.type === 'piston' ? 0.50 : j.type === 'spring' ? 0.75 : 1.0;
      if (j.type === 'piston') {
        const ca = Math.cos(j.A.a), sa = Math.sin(j.A.a);
        const ux = j.axisX * ca - j.axisY * sa, uy = j.axisX * sa + j.axisY * ca;
        const axPos = (j.B.x - j.A.x) * ux + (j.B.y - j.A.y) * uy;
        const vu = (j.B.vx - j.A.vx) * ux + (j.B.vy - j.A.vy) * uy;
        out[k++] = clamp(axPos / 50, -2, 2);
        out[k++] = clamp(vu / 150, -2, 2);
      } else {
        out[k++] = (wrap((j.B.a - j.A.a) - j.refAngle) * sg) / Math.PI;
        out[k++] = ((j.B.w - j.A.w) * sg) / 12;
      }
      out[k++] = j.wear;
      out[k++] = j.broken ? -1 : limbGrounded(me, j.B);
      out[k++] = clamp(((j.B.x - c.x) * sg) / 100, -2, 2);
      out[k++] = clamp((j.B.y - c.y) / 100, -2, 2);
    } else {
      k += 8;
    }
  }

  // 132..148: Up to 4 clamp slots (4 floats each)
  for (let i = 0; i < MAX_CLAMPS; i++) {
    const cl = me.clamps[i];
    if (cl && !cl.detached) {
      const held = cl.clampedJoint && !cl.clampedJoint.broken ? cl.clampedJoint.B : null;
      const heldTerr = held && (held.static || held.kind === 'plank');
      out[k++] = 1;
      out[k++] = heldTerr ? 1 : 0;
      out[k++] = held && !heldTerr ? 1 : 0;
      out[k++] = clamp(((cl.x - c.x) * sg) / 100, -2, 2);
    } else {
      k += 4;
    }
  }

  // 148..154: 3-frequency internal rhythm clock (enables smooth, coherent walking/hopping/swinging gaits!)
  for (let i = 0; i < RHYTHM_HZ.length; i++) {
    const ph = 2 * Math.PI * RHYTHM_HZ[i] * f.t;
    out[k++] = Math.sin(ph);
    out[k++] = Math.cos(ph);
  }

  // 154..170: Previous action feedback (16 floats -> proprioceptive continuity!)
  if (prevAct) {
    for (let i = 0; i < ACT_DIM; i++) out[k++] = prevAct[i] || 0;
  } else {
    k += ACT_DIM;
  }

  // 170..200: Enemy 6 closest non-Core limbs (6 x 5 floats: rel_x, rel_y, rel_vx, rel_vy, tag)
  if (!isSolo) {
    const limbs = [];
    for (let i = 1; i < foe.bodies.length; i++) {
      const p = foe.bodies[i];
      if (p.detached) continue;
      const d2 = (p.x - c.x) ** 2 + (p.y - c.y) ** 2;
      limbs.push({ p, d2, i });
    }
    limbs.sort((a, b) => a.d2 - b.d2 || a.i - b.i);
    for (let i = 0; i < 6; i++) {
      const item = limbs[i];
      if (item) {
        const p = item.p;
        out[k++] = clamp(((p.x - c.x) * sg) / 200, -2.5, 2.5);
        out[k++] = clamp((p.y - c.y) / 140, -2, 2);
        out[k++] = clamp((p.vx * sg) / 300, -2.5, 2.5);
        out[k++] = clamp(p.vy / 300, -2.5, 2.5);
        out[k++] = p.shape === 'clamp' ? 0.5 : (p.mat === 'iron' ? 1.0 : (p.mat === 'rubber' ? -0.5 : 0.2));
      } else {
        k += 5;
      }
    }
  }
  return out;
}

export function decodeAction(bot, actVec) {
  const motors = {}, clamps = {};
  const mjs = controllableJoints(bot);
  for (let i = 0; i < mjs.length; i++) {
    motors[mjs[i].id] = clamp(actVec[i] || 0, -1, 1);
  }
  for (let i = 0; i < Math.min(MAX_CLAMPS, bot.clamps.length); i++) {
    clamps[bot.clamps[i].id] = (actVec[MAX_MOTORS + i] || 0) > 0;
  }
  return { motors, clamps };
}
