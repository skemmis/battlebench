// BattleBench Fluid Team V4 — Exact 1:1 JS Physics Mirror of Rust bb_fluid_team (F1, F3, F4, F5, F8).
// Unified 20 Hz cadence, 45s/30s/15s/16s modes, 5-goal mercy, V4 76D obs & 11D action bus,
// 7 tactical scenarios, and per-team mixed-protocol (Blue=v4 vs Red=v2) support!
import { clamp, wrap, MAX_MOTORS, SEG_OBS_DIM } from './sim.js';

export const TW = 1280, TH = 720, TMARGIN = 30, TBEVEL = 110, TGOAL_HALF_H = 130, TORB_R = 20;
export const TVISION_R = 520, TPAD_SCENT_R = 540, TLIGHT_THRESH = 0.10;
export const THZ = 60, TSUB = 3, TDT = 1 / (THZ * TSUB), TITER = 8, TPOS_ITER = 2, TDECIDE_EVERY = 3;
export const CORTEX_OBS_DIM = 48, CORTEX_ACT_DIM = 8;
export const CORTEX_V4_OBS_DIM = 76, CORTEX_V4_ACT_DIM = 11, GLOBAL_V4_DIM = 88;

export const MODE_S1_AGILITY = 0;
export const MODE_DRILL_1V0 = 1;
export const MODE_DUEL_1V1 = 2;
export const MODE_MATCH_2V2 = 3;

export const SCENARIO_STANDARD = 0;
export const SCENARIO_CORNER_TRAP = 1;
export const SCENARIO_BALL_BEHIND = 2;
export const SCENARIO_CLUTCH_TIED = 3;
export const SCENARIO_ASYMMETRIC_ENDGAME = 4;
export const SCENARIO_BREAKAWAY_SAVE = 5;
export const SCENARIO_LOW_FUEL = 6;

const TINV_SQ2 = 0.7071067811865476;
const TTIME_EPS = 1e-6;

function makeRng(seed) {
  const s0 = (typeof seed === 'bigint' ? seed : BigInt(Math.trunc(seed))) & 0xFFFFFFFFFFFFFFFFn;
  let s = (s0 + 0x9E3779B97F4A7C15n) & 0xFFFFFFFFFFFFFFFFn;
  return () => {
    s = (s + 0x9E3779B97F4A7C15n) & 0xFFFFFFFFFFFFFFFFn;
    let z = s;
    z = ((z ^ (z >> 30n)) * 0xBF58476D1CE4E5B9n) & 0xFFFFFFFFFFFFFFFFn;
    z = ((z ^ (z >> 27n)) * 0x94D049BB133111EBn) & 0xFFFFFFFFFFFFFFFFn;
    z = z ^ (z >> 31n);
    return Number(z >> 11n) / 9007199254740992;
  };
}

function rngRange(rng, lo, hi) {
  return lo + (hi - lo) * rng();
}

function safeUnit(fx, fy) {
  const d = Math.hypot(fx, fy);
  return d > 1e-6 ? [fx / d, fy / d] : [0, 0];
}

function normalizeProto(p) {
  if (p === 4 || p === 'v4' || p === '4') return 'v4';
  return 'v2';
}

export function nearestWallBevel(x, y) {
  let dMin = x - TMARGIN;
  let wnX = 1, wnY = 0;

  let d = (TW - TMARGIN) - x;
  if (d < dMin) { dMin = d; wnX = -1; wnY = 0; }

  d = y - TMARGIN;
  if (d < dMin) { dMin = d; wnX = 0; wnY = 1; }

  d = (TH - TMARGIN) - y;
  if (d < dMin) { dMin = d; wnX = 0; wnY = -1; }

  d = ((x - TMARGIN) + (y - TMARGIN) - TBEVEL) * TINV_SQ2;
  if (d < dMin) { dMin = d; wnX = TINV_SQ2; wnY = TINV_SQ2; }

  d = ((TW - TMARGIN - x) + (y - TMARGIN) - TBEVEL) * TINV_SQ2;
  if (d < dMin) { dMin = d; wnX = -TINV_SQ2; wnY = TINV_SQ2; }

  d = ((x - TMARGIN) + (TH - TMARGIN - y) - TBEVEL) * TINV_SQ2;
  if (d < dMin) { dMin = d; wnX = TINV_SQ2; wnY = -TINV_SQ2; }

  d = ((TW - TMARGIN - x) + (TH - TMARGIN - y) - TBEVEL) * TINV_SQ2;
  if (d < dMin) { dMin = d; wnX = -TINV_SQ2; wnY = -TINV_SQ2; }

  return [dMin, wnX, wnY];
}

function buildPropTopologyJS(org) {
  const props = org.parts.filter(p => p.joint === 'servo' && (p.role || 0) === 0);
  const idToMi = {};
  props.forEach((p, i) => { idToMi[p.id] = i; });
  const M = Math.min(props.length, MAX_MOTORS);
  const upIdx = new Int32Array(MAX_MOTORS).fill(-1);
  const dnIdx = new Int32Array(MAX_MOTORS).fill(-1);
  for (let i = 0; i < M; i++) {
    const p = props[i];
    if (p.upNeighbor && p.upNeighbor in idToMi) upIdx[i] = idToMi[p.upNeighbor];
    if (p.dnNeighbor && p.dnNeighbor in idToMi) dnIdx[i] = idToMi[p.dnNeighbor];
  }
  return { M, upIdx, dnIdx };
}

function toWorld(b, lx, ly) {
  const c = Math.cos(b.a), s = Math.sin(b.a);
  return [b.x + lx * c - ly * s, b.y + lx * s + ly * c];
}

function applyImpulse(b, jx, jy, rx, ry) {
  if (b.invM === 0) return;
  b.vx += jx * b.invM;
  b.vy += jy * b.invM;
  b.w += (rx * jy - ry * jx) * b.invI;
}

function makeOrb(x, y, vx = 0, vy = 0) {
  const m = 1.55, r = TORB_R, I = 0.5 * m * r * r;
  return {
    isCircle: true, isOrb: true, role: 0, x, y, vx, vy, a: 0, w: 0,
    invM: 1 / m, invI: 1 / I, hw: r, hh: r, r, density: 1.0, bounce: 0.90, grip: 0.25,
    agentId: -1, vPar: 0, vPerp: 0, flank: 0, chainPos: 0, rowPos: 0, depth: 0, wakePush: 0,
  };
}

function makePads() {
  return [
    { x: 195,       y: 145,       value: 0.65, respawnDur: 9.0, cooldown: 0, r: 15.0, big: true },
    { x: TW - 195,  y: 145,       value: 0.65, respawnDur: 9.0, cooldown: 0, r: 15.0, big: true },
    { x: 195,       y: TH - 145,  value: 0.65, respawnDur: 9.0, cooldown: 0, r: 15.0, big: true },
    { x: TW - 195,  y: TH - 145,  value: 0.65, respawnDur: 9.0, cooldown: 0, r: 15.0, big: true },
    { x: TW * 0.5,  y: 118,       value: 0.40, respawnDur: 6.0, cooldown: 0, r: 11.5, big: false },
    { x: TW * 0.5,  y: TH - 118,  value: 0.40, respawnDur: 6.0, cooldown: 0, r: 11.5, big: false },
  ];
}

function spawnAgent(bp, botId, team, slot, agIdx, sx, sy, heading, protocol = 'v2') {
  const bodies = [], joints = [], propJoints = [], manipJoints = [], byId = {};
  let densSum = 0;
  for (const def of bp.parts) {
    const isCircle = def.shape === 'cell';
    const densRaw = Math.fround(def.density ?? 1.0);
    const dens = Math.max(0.5, densRaw);
    const role = def.role || 0;
    densSum += dens;
    let m, hw, hh, r, I;
    if (isCircle) {
      r = Math.max(6, Math.fround(def.r ?? 10));
      m = Math.max(1.2, Math.PI * r * r * 0.0055 * dens);
      hw = r; hh = r; I = Math.max(35, 0.5 * m * r * r);
    } else {
      const w = Math.max(6, Math.fround(def.w ?? 16)), h = Math.max(2, Math.fround(def.h ?? 4));
      m = Math.max(0.32, w * h * 0.0075 * dens);
      hw = w * 0.5; hh = h * 0.5; r = 0;
      I = Math.max(12, m * (w * w + h * h) / 12);
    }
    const b = {
      id: def.id, shape: def.shape, isCircle, isOrb: false, role,
      x: sx, y: sy, vx: 0, vy: 0, a: wrap(heading), w: 0,
      invM: 1 / m, invI: 1 / I, hw, hh, r,
      density: dens,
      bounce: clamp(Math.fround(def.bounce ?? 0.55), 0.05, 1.25),
      grip: clamp(Math.fround(def.grip ?? 0.30), 0.05, 0.95),
      agentId: agIdx,
      vPar: 0, vPerp: 0, wakePush: 0, motorIdx: -1,
      flank: Math.fround(def.flank ?? 0),
      chainPos: Math.fround(def.chainPos ?? 0),
      rowPos: Math.fround(def.rowPos ?? 0),
      depth: Math.fround(def.depth ?? 0),
    };
    if (def.parent) {
      const par = byId[def.parent];
      const ax = Math.fround(def.ax ?? 0), ay = Math.fround(def.ay ?? 0);
      const bx = Math.fround(def.bx ?? 0), by = Math.fround(def.by ?? 0);
      const relA = Math.fround(def.angle ?? 0) * Math.PI / 180;
      b.a = wrap(par.a + relA);
      const [wax, way] = toWorld(par, ax, ay);
      const c = Math.cos(b.a), s = Math.sin(b.a);
      b.x = wax - (bx * c - by * s);
      b.y = way - (bx * s + by * c);
      const j = {
        jtype: def.joint === 'servo' ? 2 : 1, role, A: par, B: b,
        ax, ay, bx, by,
        refAngle: relA,
        minA: Math.fround(def.minA ?? -65) * Math.PI / 180,
        maxA: Math.fround(def.maxA ?? 65) * Math.PI / 180,
        maxTorque: Math.fround(def.torque ?? 1.0) * 125000,
        maxSpeed: Math.fround(def.speed ?? 2.0) * 9.5,
        input: 0, powerScale: 1.0, jMot: 0, jLim: 0,
      };
      joints.push(j);
      if (j.jtype === 2) {
        if (role === 1 && manipJoints.length < 12) manipJoints.push(j);
        else if (role === 0 && propJoints.length < MAX_MOTORS) {
          b.motorIdx = propJoints.length;
          propJoints.push(j);
        }
      }
    }
    byId[def.id] = b;
    bodies.push(b);
  }
  return {
    botId, name: bp.name, style: bp.style, color: bp.color, team, slot, agIdx, build: bp,
    protocol: normalizeProto(protocol),
    core: bodies[0], bodies, joints, propJoints, manipJoints,
    topo: buildPropTopologyJS(bp),
    prevProp: new Float64Array(MAX_MOTORS),
    prevManip: new Float64Array(12),
    waveMsg: new Float32Array(MAX_MOTORS * 2),
    fuel: 0.85, throttle: 1.0, light: [0, 0],
    meanDensity: densSum / Math.max(1, bp.parts.length),
    hasManip: manipJoints.length > 0 ? 1 : 0,
    touchOrbImp: 0, touchOrbFx: 0, touchOrbFy: 0,
    touchOppImp: 0, touchOppFx: 0, touchOppFy: 0,
    touchWall: 0,
    fuelPickups: 0,
    orbHits: 0,
    oppHits: 0,
    stuckTicks: 0,
    stuckConsec: 0,
    limpTicks: 0,
  };
}

function applyFluidDrag(b) {
  b.wakePush = 0;
  if (b.isOrb) {
    const sp = Math.hypot(b.vx, b.vy);
    const k = Math.max(0.75, 1 - (0.22 + 0.0014 * sp) * TDT);
    b.vx *= k; b.vy *= k; b.w *= 0.992;
    return;
  }
  if (b.isCircle) {
    const sp = Math.hypot(b.vx, b.vy), area = b.r / 14;
    const damp = Math.min(0.45, (0.42 * area + 0.0032 * area * sp) * b.invM * TDT);
    b.vx *= 1 - damp; b.vy *= 1 - damp;
    b.w *= 1 - Math.min(0.35, 1.5 * area * TDT);
    const c = Math.cos(b.a), s = Math.sin(b.a);
    b.vPar = b.vx * c + b.vy * s; b.vPerp = -b.vx * s + b.vy * c;
    return;
  }
  const c = Math.cos(b.a), s = Math.sin(b.a);
  const tx = c, ty = s, nx = -s, ny = c;
  const len = b.hw * 2, thk = b.hh * 2;
  const areaPar = thk / 20, areaPerp = len / 20;
  b.vPar = b.vx * tx + b.vy * ty;
  b.vPerp = b.vx * nx + b.vy * ny;

  let fxTot = 0, fyTot = 0, tauTot = 0;
  const offs = [-0.36 * len, 0, 0.36 * len];
  for (let k = 0; k < 3; k++) {
    const off = offs[k];
    const vxp = b.vx + b.w * off * nx, vyp = b.vy + b.w * off * ny;
    const vp = vxp * tx + vyp * ty, vn = vxp * nx + vyp * ny;
    const fp = -(0.18 * vp + 0.0018 * Math.abs(vp) * vp) * areaPar / 3;
    const fn = -(3.10 * vn + 0.056 * Math.abs(vn) * vn) * areaPerp / 3;
    fxTot += fp * tx + fn * nx;
    fyTot += fp * ty + fn * ny;
    tauTot += off * fn;
    b.wakePush += Math.abs(fn);
  }
  const dvx = fxTot * b.invM * TDT, dvy = fyTot * b.invM * TDT;
  const maxDv = Math.hypot(b.vx, b.vy) * 0.65 + 45;
  const mag = Math.hypot(dvx, dvy);
  if (mag > maxDv && mag > 1e-6) { const sc = maxDv / mag; b.vx += dvx * sc; b.vy += dvy * sc; }
  else { b.vx += dvx; b.vy += dvy; }
  b.w += clamp(tauTot * b.invI * TDT, -Math.abs(b.w) * 0.65 - 4, Math.abs(b.w) * 0.65 + 4);
}

function solveJointVel(j) {
  const A = j.A, B = j.B;
  const [pax, pay] = toWorld(A, j.ax, j.ay);
  const [pbx, pby] = toWorld(B, j.bx, j.by);
  const rax = pax - A.x, ray = pay - A.y, rbx = pbx - B.x, rby = pby - B.y;
  const k11 = A.invM + B.invM + ray * ray * A.invI + rby * rby * B.invI;
  const k12 = -rax * ray * A.invI - rbx * rby * B.invI;
  const k22 = A.invM + B.invM + rax * rax * A.invI + rbx * rbx * B.invI;
  const det = k11 * k22 - k12 * k12;
  if (det > 1e-12) {
    const vax = A.vx - A.w * ray, vay = A.vy + A.w * rax;
    const vbx = B.vx - B.w * rby, vby = B.vy + B.w * rbx;
    const ex = clamp((pbx - pax) * 0.08 / TDT, -32, 32), ey = clamp((pby - pay) * 0.08 / TDT, -32, 32);
    const rx = -(vbx - vax + ex), ry = -(vby - vay + ey);
    const jx = (k22 * rx - k12 * ry) / det, jy = (-k12 * rx + k11 * ry) / det;
    applyImpulse(A, -jx, -jy, rax, ray);
    applyImpulse(B,  jx,  jy, rbx, rby);
  }
  const kAng = A.invI + B.invI;
  if (kAng <= 0) return;
  const rel = wrap((B.a - A.a) - j.refAngle);
  if (j.jtype === 1) {
    const jAng = -((B.w - A.w) + clamp(0.08 * rel / TDT, -1.6, 1.6)) / kAng;
    A.w -= jAng * A.invI; B.w += jAng * B.invI;
  } else if (j.jtype === 2) {
    const u = clamp(j.input, -1, 1);
    const effTorque = j.maxTorque * j.powerScale;
    const effSpeed = j.maxSpeed * (0.45 + 0.55 * j.powerScale);
    if (effTorque > 0) {
      const maxImp = effTorque * TDT;
      const targetRel = 0.5 * (j.minA + j.maxA) + 0.5 * (j.maxA - j.minA) * u;
      const targetW = clamp(wrap(targetRel - rel) * 16, -effSpeed, effSpeed);
      const old = j.jMot;
      j.jMot = clamp(old + (targetW - (B.w - A.w)) / kAng, -maxImp, maxImp);
      const dj = j.jMot - old;
      A.w -= dj * A.invI; B.w += dj * B.invI;
    }
    if (rel < j.minA || rel > j.maxA) {
      const err = rel < j.minA ? rel - j.minA : rel - j.maxA;
      const raw = -((B.w - A.w) + clamp(0.06 * err / TDT, -1, 1)) / kAng;
      const old = j.jLim;
      j.jLim = rel < j.minA ? Math.max(0, old + raw) : Math.min(0, old + raw);
      const dj = j.jLim - old;
      A.w -= dj * A.invI; B.w += dj * B.invI;
    }
  }
}

function solvePositions(joints) {
  for (const j of joints) {
    const A = j.A, B = j.B;
    const [pax, pay] = toWorld(A, j.ax, j.ay);
    const [pbx, pby] = toWorld(B, j.bx, j.by);
    const dx = clamp(pbx - pax, -6, 6) * 0.72, dy = clamp(pby - pay, -6, 6) * 0.72;
    const rax = pax - A.x, ray = pay - A.y, rbx = pbx - B.x, rby = pby - B.y;
    const k11 = A.invM + B.invM + ray * ray * A.invI + rby * rby * B.invI;
    const k12 = -rax * ray * A.invI - rbx * rby * B.invI;
    const k22 = A.invM + B.invM + rax * rax * A.invI + rbx * rbx * B.invI;
    const det = k11 * k22 - k12 * k12;
    if (det > 1e-12) {
      const lx = (k22 * dx - k12 * dy) / det, ly = (-k12 * dx + k11 * dy) / det;
      if (A.invM > 0) { A.x += lx * A.invM; A.y += ly * A.invM; A.a = wrap(A.a + (rax * ly - ray * lx) * A.invI); }
      if (B.invM > 0) { B.x -= lx * B.invM; B.y -= ly * B.invM; B.a = wrap(B.a - (rbx * ly - rby * lx) * B.invI); }
    }
    const kAng = A.invI + B.invI;
    if (kAng > 0) {
      const rel = wrap((B.a - A.a) - j.refAngle);
      if (j.jtype === 1) {
        const c = clamp(rel, -0.25, 0.25) * 0.75 / kAng;
        if (A.invI > 0) A.a = wrap(A.a + c * A.invI);
        if (B.invI > 0) B.a = wrap(B.a - c * B.invI);
      } else if (rel < j.minA || rel > j.maxA) {
        const aErr = rel < j.minA ? rel - j.minA : rel - j.maxA;
        const c = clamp(aErr, -0.25, 0.25) * 0.65 / kAng;
        if (A.invI > 0) A.a = wrap(A.a + c * A.invI);
        if (B.invI > 0) B.a = wrap(B.a - c * B.invI);
      }
    }
  }
}

function closestOnRod(b, px, py) {
  if (b.isCircle) return [b.x, b.y, b.r];
  const c = Math.cos(b.a), s = Math.sin(b.a);
  const proj = clamp((px - b.x) * c + (py - b.y) * s, -b.hw, b.hw);
  return [b.x + proj * c, b.y + proj * s, b.hh + 1.5];
}

function resolvePair(A, B, agents, events) {
  let [cax, cay, ra] = closestOnRod(A, B.x, B.y);
  const [cbx, cby, rb] = closestOnRod(B, cax, cay);
  [cax, cay, ra] = closestOnRod(A, cbx, cby);
  const dx = cbx - cax, dy = cby - cay, rsum = ra + rb, d2 = dx * dx + dy * dy;
  if (d2 >= rsum * rsum) return;
  const d = Math.sqrt(d2), nx = d > 1e-6 ? dx / d : 1, ny = d > 1e-6 ? dy / d : 0;
  const msum = A.invM + B.invM;
  if (msum <= 0) return;
  const corr = Math.max(0, rsum - d - 0.22) * 0.70 / msum;
  A.x -= nx * corr * A.invM; A.y -= ny * corr * A.invM;
  B.x += nx * corr * B.invM; B.y += ny * corr * B.invM;

  const cx = cax + nx * ra, cy = cay + ny * ra;
  const rax = cx - A.x, ray = cy - A.y;
  const rbx = cbx - nx * rb - B.x, rby = cby - ny * rb - B.y;
  const vax = A.vx - A.w * ray, vay = A.vy + A.w * rax;
  const vbx = B.vx - B.w * rby, vby = B.vy + B.w * rbx;
  const rvx = vbx - vax, rvy = vby - vay;
  const vn = rvx * nx + rvy * ny;
  if (vn >= 0) return;

  const e = A.isOrb ? B.bounce : (B.isOrb ? A.bounce : 0.5 * (A.bounce + B.bounce));
  const rnA = rax * ny - ray * nx, rnB = rbx * ny - rby * nx;
  const kn = msum + rnA * rnA * A.invI + rnB * rnB * B.invI;
  const jn = -(1 + e) * vn / kn;

  const tx = -ny, ty = nx;
  const vt = rvx * tx + rvy * ty;
  const rtA = rax * ty - ray * tx, rtB = rbx * ty - rby * tx;
  const kt = msum + rtA * rtA * A.invI + rtB * rtB * B.invI;
  const mu = Math.max(A.grip, B.grip);
  const jt = clamp(-vt / kt, -jn * mu, jn * mu);

  const jx = jn * nx + jt * tx, jy = jn * ny + jt * ty;
  applyImpulse(A, -jx, -jy, rax, ray);
  applyImpulse(B,  jx,  jy, rbx, rby);

  const imp = Math.abs(jn);
  if (A.isOrb && B.agentId >= 0) {
    const ag = agents[B.agentId];
    ag.touchOrbImp += imp; ag.touchOrbFx += cx - ag.core.x; ag.touchOrbFy += cy - ag.core.y;
    if (imp > 55) events.push({ e: 'hit', x: cx, y: cy, imp, kind: 'orb' });
  } else if (B.isOrb && A.agentId >= 0) {
    const ag = agents[A.agentId];
    ag.touchOrbImp += imp; ag.touchOrbFx += cx - ag.core.x; ag.touchOrbFy += cy - ag.core.y;
    if (imp > 55) events.push({ e: 'hit', x: cx, y: cy, imp, kind: 'orb' });
  } else if (A.agentId >= 0 && B.agentId >= 0 && A.agentId !== B.agentId) {
    const aAg = agents[A.agentId], bAg = agents[B.agentId];
    if (aAg.team !== bAg.team) {
      aAg.touchOppImp += imp; aAg.touchOppFx += cx - aAg.core.x; aAg.touchOppFy += cy - aAg.core.y;
      bAg.touchOppImp += imp; bAg.touchOppFx += cx - bAg.core.x; bAg.touchOppFy += cy - bAg.core.y;
      if (imp > 80) events.push({ e: 'hit', x: cx, y: cy, imp, kind: 'opp' });
    }
  }
}

export function resetTeamKickoff(m, preserveStats = false) {
  const saved = preserveStats
    ? m.agents.map(a => ({
        orbHits: a.orbHits,
        oppHits: a.oppHits,
        stuckTicks: a.stuckTicks,
        fuelPickups: a.fuelPickups,
        limpTicks: a.limpTicks,
      }))
    : null;

  m.agents = []; m.bodies = []; m.joints = [];
  m.pads = makePads();
  const npt = m.nPerTeam;

  if (m.mode === MODE_S1_AGILITY) {
    const sx = TW * 0.5, sy = TH * 0.5, hd = 0;
    const ag = spawnAgent(m.squadBps[0], m.squadIds[0], 0, 0, 0, sx, sy, hd, m.protocols[0]);
    ag.fuel = 1.0;
    m.agents.push(ag);
    m.bodies.push(...ag.bodies);
    m.joints.push(...ag.joints);
    m.orb = null;
    return;
  }

  for (let team = 0; team < 2; team++) {
    for (let slot = 0; slot < npt; slot++) {
      const agIdx = team * npt + slot;
      const frac = npt === 1 ? 0 : slot / (npt - 1) - 0.5;
      const xOff = npt === 3
        ? (slot === 0 ? 475 : slot === 1 ? 365 : 255)
        : npt === 2
          ? (slot === 0 ? 455 : 290)
          : (slot === Math.floor(npt / 2) ? 450 : 300);
      const sx = (team === 0 ? xOff : TW - xOff) + rngRange(m.rng, -18, 18);
      const sy = TH * 0.5 + frac * (TH * 0.44) + rngRange(m.rng, -22, 22);
      const hd = team === 0 ? rngRange(m.rng, -0.30, 0.30) : wrap(Math.PI + rngRange(m.rng, -0.30, 0.30));
      const bp = m.squadBps[agIdx];
      const ag = spawnAgent(bp, m.squadIds[agIdx], team, slot, agIdx, sx, sy, hd, m.protocols[team]);
      if (saved && saved[agIdx]) {
        ag.orbHits = saved[agIdx].orbHits;
        ag.oppHits = saved[agIdx].oppHits;
        ag.stuckTicks = saved[agIdx].stuckTicks;
        ag.fuelPickups = saved[agIdx].fuelPickups;
        ag.limpTicks = saved[agIdx].limpTicks;
      }
      m.agents.push(ag);
      m.bodies.push(...ag.bodies);
      m.joints.push(...ag.joints);
    }
  }
  m.orb = makeOrb(
    TW * 0.5 + rngRange(m.rng, -25, 25),
    TH * 0.5 + rngRange(m.rng, -70, 70),
    rngRange(m.rng, -18, 18),
    rngRange(m.rng, -18, 18),
  );
  m.bodies.push(m.orb);
}

export function resetTeamScenario(m, scenarioId = SCENARIO_STANDARD, seed = null) {
  if (seed !== null && seed !== undefined) {
    m.seed = seed;
    m.rng = makeRng(seed);
  }
  m.t = 0;
  m.tick = 0;
  m.stepCnt = 0;
  m.score = [0, 0];
  m.shotsOnTarget = [0, 0];
  m.shotCd = [0, 0];
  m.spacingSum = [0, 0];
  m.spacingSamples = 0;
  m.goalPause = 0;
  m.result = null;
  m.events.length = 0;
  m.scenarioId = scenarioId;

  if (m.mode === MODE_DRILL_1V0) {
    m.agents = []; m.bodies = []; m.joints = [];
    m.pads = makePads();
    const sBig = typeof m.seed === 'bigint' ? m.seed : BigInt(Math.trunc(m.seed ?? 7));
    const slice = (scenarioId >= 0 && scenarioId < 4) ? scenarioId : Number(((sBig % 4n) + 4n) % 4n);
    let sx, sy, hd, ox, oy, ovx = 0, ovy = 0;
    if (slice === 0) {
      sx = 620 + rngRange(m.rng, -40, 40);
      sy = 360 + rngRange(m.rng, -80, 80);
      hd = rngRange(m.rng, -0.30, 0.30);
      ox = sx - rngRange(m.rng, 160, 240);
      oy = clamp(sy + rngRange(m.rng, -70, 70), 140, TH - 140);
    } else if (slice === 1) {
      const top = rngRange(m.rng, 0, 1) < 0.5;
      sx = rngRange(m.rng, 340, 740);
      sy = top ? TMARGIN + 48 : TH - TMARGIN - 48;
      hd = top ? -Math.PI * 0.5 + rngRange(m.rng, -0.35, 0.35) : Math.PI * 0.5 + rngRange(m.rng, -0.35, 0.35);
      ox = rngRange(m.rng, 620, 900);
      oy = TH * 0.5 + rngRange(m.rng, -140, 140);
    } else if (slice === 2) {
      const top = rngRange(m.rng, 0, 1) < 0.5;
      const right = rngRange(m.rng, 0, 1) < 0.7;
      ox = right ? (TW - TMARGIN - TBEVEL - 25 + rngRange(m.rng, -15, 15)) : (TMARGIN + TBEVEL + 25 + rngRange(m.rng, -15, 15));
      oy = top ? (TMARGIN + 70 + rngRange(m.rng, -10, 15)) : (TH - TMARGIN - 70 + rngRange(m.rng, -15, 10));
      const dirX = right ? -1 : 1;
      const dirY = top ? 1 : -1;
      const distB = rngRange(m.rng, 220, 300);
      sx = clamp(ox + dirX * distB * 0.78, TMARGIN + 120, TW - TMARGIN - 120);
      sy = clamp(oy + dirY * distB * 0.62, TMARGIN + 100, TH - TMARGIN - 100);
      hd = rngRange(m.rng, -Math.PI, Math.PI);
    } else {
      sx = rngRange(m.rng, 360, 580);
      sy = TH * 0.5 + rngRange(m.rng, -130, 130);
      hd = rngRange(m.rng, -Math.PI, Math.PI);
      ox = rngRange(m.rng, 620, 860);
      oy = TH * 0.5 + rngRange(m.rng, -150, 150);
      ovx = rngRange(m.rng, -90, 90);
      const vyMag = rngRange(m.rng, 110, 190);
      const vySign = rngRange(m.rng, 0, 1) < 0.5 ? 1 : -1;
      ovy = vyMag * vySign;
    }
    const ag = spawnAgent(m.squadBps[0], m.squadIds[0], 0, 0, 0, sx, sy, hd, m.protocols[0]);
    ag.fuel = 1.0;
    m.agents.push(ag);
    m.bodies.push(...ag.bodies);
    m.joints.push(...ag.joints);
    m.orb = makeOrb(ox, oy, ovx, ovy);
    m.bodies.push(m.orb);
    return;
  }

  const sc = (scenarioId >= 0 && scenarioId <= 6) ? scenarioId : SCENARIO_STANDARD;
  const npt = m.nPerTeam;

  if (sc === SCENARIO_STANDARD) {
    resetTeamKickoff(m, false);
  } else if (sc === SCENARIO_CORNER_TRAP) {
    m.agents = []; m.bodies = []; m.joints = [];
    m.pads = makePads();
    const ci = clamp(Math.trunc(rngRange(m.rng, 0, 4)), 0, 3);
    let bmx, bmy, onx, ony;
    if (ci === 0) { bmx = TMARGIN + 0.5 * TBEVEL; bmy = TMARGIN + 0.5 * TBEVEL; onx = -TINV_SQ2; ony = -TINV_SQ2; }
    else if (ci === 1) { bmx = TW - TMARGIN - 0.5 * TBEVEL; bmy = TMARGIN + 0.5 * TBEVEL; onx = TINV_SQ2; ony = -TINV_SQ2; }
    else if (ci === 2) { bmx = TMARGIN + 0.5 * TBEVEL; bmy = TH - TMARGIN - 0.5 * TBEVEL; onx = -TINV_SQ2; ony = TINV_SQ2; }
    else { bmx = TW - TMARGIN - 0.5 * TBEVEL; bmy = TH - TMARGIN - 0.5 * TBEVEL; onx = TINV_SQ2; ony = TINV_SQ2; }

    const dBevel = rngRange(m.rng, 44, 54);
    const b0x = bmx - onx * dBevel;
    const b0y = bmy - ony * dBevel;
    const b0h = wrap(Math.atan2(ony, onx) + rngRange(m.rng, -0.22, 0.22));

    const dOrb = rngRange(m.rng, 115, 145);
    const ox = bmx - onx * dOrb + rngRange(m.rng, -20, 20);
    const oy = bmy - ony * dOrb + rngRange(m.rng, -20, 20);

    const r0x = clamp(ox - onx * 130 + rngRange(m.rng, -20, 20), TMARGIN + 100, TW - TMARGIN - 100);
    const r0y = clamp(oy - ony * 130 + rngRange(m.rng, -20, 20), TMARGIN + 100, TH - TMARGIN - 100);
    const r0h = wrap(Math.atan2(oy - r0y, ox - r0x) + rngRange(m.rng, -0.25, 0.25));

    for (let team = 0; team < 2; team++) {
      for (let slot = 0; slot < npt; slot++) {
        const agIdx = team * npt + slot;
        let sx, sy, hd;
        if (team === 0 && slot === 0) { sx = b0x; sy = b0y; hd = b0h; }
        else if (team === 1 && slot === 0) { sx = r0x; sy = r0y; hd = r0h; }
        else {
          const baseX = team === 0 ? TW * 0.5 - 160 : TW * 0.5 + 160;
          sx = baseX + rngRange(m.rng, -25, 25);
          sy = TH * 0.5 + (slot - 0.5) * 140 + rngRange(m.rng, -20, 20);
          hd = wrap(Math.atan2(oy - sy, ox - sx));
        }
        const ag = spawnAgent(m.squadBps[agIdx], m.squadIds[agIdx], team, slot, agIdx, sx, sy, hd, m.protocols[team]);
        m.agents.push(ag);
        m.bodies.push(...ag.bodies);
        m.joints.push(...ag.joints);
      }
    }
    m.orb = makeOrb(ox, oy, 0, 0);
    m.bodies.push(m.orb);
  } else if (sc === SCENARIO_BALL_BEHIND) {
    m.agents = []; m.bodies = []; m.joints = [];
    m.pads = makePads();
    const ox = TW * 0.5 + rngRange(m.rng, -100, 100);
    const oy = TH * 0.5 + rngRange(m.rng, -120, 120);
    const ovx = rngRange(m.rng, -30, 30);
    const ovy = rngRange(m.rng, -30, 30);

    for (let team = 0; team < 2; team++) {
      for (let slot = 0; slot < npt; slot++) {
        const agIdx = team * npt + slot;
        const frac = npt === 1 ? 0 : slot / (npt - 1) - 0.5;
        const xOff = npt === 3
          ? (slot === 0 ? 475 : slot === 1 ? 365 : 255)
          : npt === 2
            ? (slot === 0 ? 455 : 290)
            : (slot === Math.floor(npt / 2) ? 450 : 300);
        const sx = (team === 0 ? xOff : TW - xOff) + rngRange(m.rng, -18, 18);
        const sy = TH * 0.5 + frac * (TH * 0.44) + rngRange(m.rng, -22, 22);
        const hd = wrap(Math.atan2(oy - sy, ox - sx) + Math.PI + rngRange(m.rng, -0.30, 0.30));
        const ag = spawnAgent(m.squadBps[agIdx], m.squadIds[agIdx], team, slot, agIdx, sx, sy, hd, m.protocols[team]);
        m.agents.push(ag);
        m.bodies.push(...ag.bodies);
        m.joints.push(...ag.joints);
      }
    }
    m.orb = makeOrb(ox, oy, ovx, ovy);
    m.bodies.push(m.orb);
  } else if (sc === SCENARIO_CLUTCH_TIED) {
    resetTeamKickoff(m, false);
    m.score = [0, 0];
    m.t = Math.max(0, m.maxT - 10.0);
    for (const ag of m.agents) ag.fuel = rngRange(m.rng, 0.45, 0.85);
  } else if (sc === SCENARIO_ASYMMETRIC_ENDGAME) {
    resetTeamKickoff(m, false);
    const blueLeads = rngRange(m.rng, 0, 1) < 0.5;
    m.score = blueLeads ? [1, 0] : [0, 1];
    m.t = Math.max(0, m.maxT - 12.0);
    for (const ag of m.agents) ag.fuel = rngRange(m.rng, 0.45, 0.85);
  } else if (sc === SCENARIO_BREAKAWAY_SAVE) {
    m.agents = []; m.bodies = []; m.joints = [];
    m.pads = makePads();
    const ox = TMARGIN + rngRange(m.rng, 260, 330);
    const oy = TH * 0.5 + rngRange(m.rng, -60, 60);
    const ovx = -rngRange(m.rng, 155, 215);
    const ovy = rngRange(m.rng, -25, 25);

    for (let team = 0; team < 2; team++) {
      for (let slot = 0; slot < npt; slot++) {
        const agIdx = team * npt + slot;
        let sx, sy, hd;
        if (team === 0 && slot === 0) {
          sx = TMARGIN + rngRange(m.rng, 110, 145);
          sy = clamp(oy + rngRange(m.rng, -18, 18), TMARGIN + 100, TH - TMARGIN - 100);
          hd = wrap(Math.atan2(oy - sy, ox - sx) + rngRange(m.rng, -0.15, 0.15));
        } else if (team === 0) {
          sx = TW * 0.5 + rngRange(m.rng, -50, 50);
          sy = TH * 0.5 + (oy > TH * 0.5 ? -130 : 130) + rngRange(m.rng, -30, 30);
          hd = wrap(Math.atan2(oy - sy, ox - sx));
        } else if (slot === 0) {
          sx = ox + rngRange(m.rng, 95, 130);
          sy = clamp(oy + rngRange(m.rng, -35, 35), TMARGIN + 100, TH - TMARGIN - 100);
          hd = wrap(Math.atan2(oy - sy, ox - sx) + rngRange(m.rng, -0.15, 0.15));
        } else {
          sx = TW * 0.5 + 140 + rngRange(m.rng, -40, 40);
          sy = TH * 0.5 + (oy > TH * 0.5 ? -110 : 110) + rngRange(m.rng, -30, 30);
          hd = wrap(Math.atan2(oy - sy, ox - sx));
        }
        const ag = spawnAgent(m.squadBps[agIdx], m.squadIds[agIdx], team, slot, agIdx, sx, sy, hd, m.protocols[team]);
        m.agents.push(ag);
        m.bodies.push(...ag.bodies);
        m.joints.push(...ag.joints);
      }
    }
    m.orb = makeOrb(ox, oy, ovx, ovy);
    m.bodies.push(m.orb);
  } else if (sc === SCENARIO_LOW_FUEL) {
    resetTeamKickoff(m, false);
    for (const ag of m.agents) ag.fuel = rngRange(m.rng, 0.08, 0.20);
  } else {
    resetTeamKickoff(m, false);
  }
}

export function createTeamMatch(orgs, squadIds, nPerTeam, seed = 7, opts = {}) {
  const mode = opts.mode ?? (nPerTeam === 1 ? MODE_DUEL_1V1 : MODE_MATCH_2V2);
  const effNpt = (mode === MODE_S1_AGILITY || mode === MODE_DRILL_1V0 || mode === MODE_DUEL_1V1) ? 1 : nPerTeam;
  const defaultMaxT = mode === MODE_S1_AGILITY ? 16.0
    : mode === MODE_DRILL_1V0 ? 15.0
    : mode === MODE_DUEL_1V1 ? 30.0
    : 45.0;
  const defaultMercy = mode === MODE_S1_AGILITY ? 0
    : mode === MODE_DRILL_1V0 ? 1
    : 5;
  const rawProto = opts.protocols ?? opts.teamProto ?? ['v2', 'v2'];
  const goalPauseSec = opts.instantKickoff ? 0 : (opts.goalPauseSec ?? opts.goalPauseDur ?? 0.95);

  const m = {
    mode,
    nPerTeam: effNpt,
    seed,
    squadIds: [...squadIds],
    squadBps: squadIds.map(i => orgs[i]),
    protocols: [normalizeProto(rawProto[0]), normalizeProto(rawProto[1])],
    rng: makeRng(seed),
    agents: [], bodies: [], joints: [], orb: null, pads: [],
    t: 0,
    maxT: opts.maxT ?? defaultMaxT,
    mercyGoals: opts.mercyGoals ?? defaultMercy,
    goalPauseSec,
    tick: 0,
    stepCnt: 0,
    score: [0, 0],
    shotsOnTarget: [0, 0],
    shotCd: [0, 0],
    spacingSum: [0, 0],
    spacingSamples: 0,
    goalPause: 0,
    result: null,
    events: [],
    scenarioId: opts.scenarioId ?? SCENARIO_STANDARD,
  };
  if (m.mode === MODE_DRILL_1V0 || m.scenarioId !== SCENARIO_STANDARD) {
    resetTeamScenario(m, m.scenarioId, null);
  } else {
    resetTeamKickoff(m, false);
  }
  return m;
}

// Legacy V2 48D observation (preserved 100% untouched for v2 baseline compatibility)
export function buildCortexObs(m, ai) {
  const out = new Float32Array(CORTEX_OBS_DIM);
  const me = m.agents[ai], mc = me.core, ob = m.orb;
  const ca = Math.cos(mc.a), sa = Math.sin(mc.a);
  const toEgo = (wx, wy) => {
    const dx = wx - mc.x, dy = wy - mc.y;
    return [dx * ca + dy * sa, -dx * sa + dy * ca];
  };

  out[0] = clamp((mc.vx * ca + mc.vy * sa) / 180, -2, 2);
  out[1] = clamp((-mc.vx * sa + mc.vy * ca) / 180, -2, 2);
  out[2] = clamp(mc.w / 6, -2, 2);
  out[3] = me.fuel;
  out[4] = me.fuel < 0.15 ? 1 : 0;
  out[5] = me.slot === 0 ? 1 : 0;
  out[6] = me.slot === 1 ? 1 : 0;
  out[7] = me.slot >= 2 ? 1 : 0;
  out[8] = me.hasManip;

  out[9]  = clamp(me.touchOrbImp / 120, 0, 1.5);
  out[10] = clamp((me.touchOrbFx * ca + me.touchOrbFy * sa) / 45, -1.5, 1.5);
  out[11] = clamp((-me.touchOrbFx * sa + me.touchOrbFy * ca) / 45, -1.5, 1.5);
  out[12] = clamp(me.touchOppImp / 140, 0, 1.5);
  out[13] = clamp((-me.touchOppFx * sa + me.touchOppFy * ca) / 45, -1.5, 1.5);
  out[14] = me.touchWall;

  const oppGx = me.team === 0 ? TW - TMARGIN : TMARGIN;
  const ownGx = me.team === 0 ? TMARGIN : TW - TMARGIN;
  if (ob) {
    const [of, ol] = toEgo(ob.x, ob.y);
    const tgx = oppGx - ob.x, tgy = TH * 0.5 - ob.y, tgl = Math.max(1, Math.hypot(tgx, tgy));
    const atkX = clamp(ob.x - (tgx / tgl) * 38, TMARGIN + 30, TW - TMARGIN - 30);
    const atkY = clamp(ob.y - (tgy / tgl) * 38, TMARGIN + 30, TH - TMARGIN - 30);
    const [af, al] = toEgo(atkX, atkY);
    out[15] = 1;
    out[16] = clamp(of / 360, -3.5, 3.5);
    out[17] = clamp(ol / 360, -3.5, 3.5);
    out[18] = clamp((ob.vx * ca + ob.vy * sa) / 260, -2.5, 2.5);
    out[19] = clamp((-ob.vx * sa + ob.vy * ca) / 260, -2.5, 2.5);
    out[20] = clamp(af / 360, -3.5, 3.5);
    out[21] = clamp(al / 360, -3.5, 3.5);
  }

  const [gf, gl] = toEgo(oppGx, TH * 0.5);
  const [df, dl] = toEgo(ownGx, TH * 0.5);
  out[22] = clamp(gf / 600, -2.5, 2.5);
  out[23] = clamp(gl / 600, -2.5, 2.5);
  out[24] = clamp(df / 600, -2.5, 2.5);
  out[25] = clamp(dl / 600, -2.5, 2.5);

  let bestPad = null, bestPd = 1e9;
  for (const pad of m.pads) {
    if (pad.cooldown > 0) continue;
    const d = Math.hypot(pad.x - mc.x, pad.y - mc.y);
    if (d < bestPd) { bestPd = d; bestPad = pad; }
  }
  if (bestPad) {
    const [pf, pl] = toEgo(bestPad.x, bestPad.y);
    out[26] = clamp(pf / 400, -3.2, 3.2);
    out[27] = clamp(pl / 400, -3.2, 3.2);
    out[28] = clamp(bestPd / 600, 0, 2.5);
    out[29] = bestPad.value;
  }

  const mates = [], opps = [];
  for (let oi = 0; oi < m.agents.length; oi++) {
    if (oi === ai) continue;
    const o = m.agents[oi], oc = o.core;
    const d = Math.hypot(oc.x - mc.x, oc.y - mc.y);
    if (o.team === me.team) mates.push([d, oi]);
    else opps.push([d, oi]);
  }
  mates.sort((a, b) => a[0] - b[0]);
  opps.sort((a, b) => a[0] - b[0]);

  for (let s = 0; s < 2; s++) {
    const pick = s < mates.length
      ? mates[s]
      : (m.nPerTeam <= 2 && s === 1 && opps.length >= 2 ? opps[1] : null);
    if (!pick) continue;
    const o = m.agents[pick[1]], d = pick[0];
    const [mf, ml] = toEgo(o.core.x, o.core.y);
    const dl = Math.max(1, Math.hypot(mf, ml));
    const off = 30 + s * 6;
    out[off]     = 1;
    out[off + 1] = mf / dl;
    out[off + 2] = ml / dl;
    out[off + 3] = clamp(d / 600, 0, 2.4);
    out[off + 4] = o.light[0];
    out[off + 5] = o.light[1];
  }
  if (opps.length > 0) {
    const [bestOppD, bestOpp] = opps[0];
    const o = m.agents[bestOpp];
    const [ef, el] = toEgo(o.core.x, o.core.y);
    const dl = Math.max(1, Math.hypot(ef, el));
    out[42] = 1;
    out[43] = ef / dl;
    out[44] = el / dl;
    out[45] = clamp(bestOppD / 600, 0, 2.4);
    out[46] = o.light[0];
  }
  const wd = Math.min(mc.x - TMARGIN, TW - TMARGIN - mc.x, mc.y - TMARGIN, TH - TMARGIN - mc.y);
  out[47] = clamp(1 - wd / 95, 0, 1);
  return out;
}

// Exact V4 76D Actor Observation (PROJECT.md § 6.1 — mirrored 1:1 with Rust fill_cortex_obs_agent_v4!)
export function buildCortexObsV4(m, ai) {
  const out = new Float32Array(CORTEX_V4_OBS_DIM);
  const me = m.agents[ai], mc = me.core, ob = m.orb;
  const ca = Math.cos(mc.a), sa = Math.sin(mc.a);
  const sg = me.team === 0 ? 1 : -1;
  const hasOrb = m.mode !== MODE_S1_AGILITY && !!ob;
  const hasPads = m.mode !== MODE_S1_AGILITY;

  const toEgo = (wx, wy) => {
    const dx = wx - mc.x, dy = wy - mc.y;
    return [dx * ca + dy * sa, -dx * sa + dy * ca];
  };
  const velEgo = (vx, vy) => [vx * ca + vy * sa, -vx * sa + vy * ca];

  // 0..3: Self Velocity
  out[0] = clamp((mc.vx * ca + mc.vy * sa) / 200, -2.5, 2.5);
  out[1] = clamp((-mc.vx * sa + mc.vy * ca) / 200, -2.5, 2.5);
  out[2] = clamp(mc.w / 6, -2.5, 2.5);

  // 3..5: Self Fuel
  out[3] = clamp(me.fuel, 0, 1);
  out[4] = me.fuel < 0.15 ? 1 : 0;

  // 5..11: Species & Role Conditioning
  out[5] = me.slot === 0 ? 1 : 0;
  out[6] = me.slot === 1 ? 1 : 0;
  out[7] = me.hasManip;
  out[8] = me.propJoints.length / 28;
  out[9] = me.manipJoints.length / 8;
  out[10] = me.botId / 20;

  // 11..14: Match Urgency (Draws-as-Loss)
  const sdiff = m.score[me.team] - m.score[1 - me.team];
  out[11] = clamp(sdiff / 3, -1, 1);
  out[12] = clamp(1 - m.t / Math.max(m.maxT, 1e-6), 0, 1);
  out[13] = sdiff === 0 ? 1 : 0;

  // 14..18: Arena Position & Heading
  out[14] = clamp(sg * (mc.x - TW * 0.5) / (TW * 0.5), -1.2, 1.2);
  out[15] = clamp((mc.y - TH * 0.5) / (TH * 0.5), -1.2, 1.2);
  out[16] = sg * ca;
  out[17] = sg * sa;

  // 18..21: Bevel-Aware Wall Geometry
  const [dWall, wnX, wnY] = nearestWallBevel(mc.x, mc.y);
  out[18] = clamp(1 - dWall / 120, 0, 1);
  out[19] = wnX * ca + wnY * sa;
  out[20] = -wnX * sa + wnY * ca;

  // 21..28: Tactile Contact
  out[21] = clamp(me.touchOrbImp / 120, 0, 2);
  out[22] = clamp((me.touchOrbFx * ca + me.touchOrbFy * sa) / 45, -2, 2);
  out[23] = clamp((-me.touchOrbFx * sa + me.touchOrbFy * ca) / 45, -2, 2);
  out[24] = clamp(me.touchOppImp / 140, 0, 2);
  out[25] = clamp((me.touchOppFx * ca + me.touchOppFy * sa) / 45, -2, 2);
  out[26] = clamp((-me.touchOppFx * sa + me.touchOppFy * ca) / 45, -2, 2);
  out[27] = me.touchWall;

  const oppGx = me.team === 0 ? TW - TMARGIN : TMARGIN;
  const ownGx = me.team === 0 ? TMARGIN : TW - TMARGIN;

  // 28..38: Ball Entity
  if (hasOrb) {
    const [of, ol] = toEgo(ob.x, ob.y);
    const od = Math.hypot(of, ol);
    const [odf, odl] = safeUnit(of, ol);
    const [ovf, ovl] = velEgo(ob.vx, ob.vy);
    const tgx = oppGx - ob.x, tgy = TH * 0.5 - ob.y;
    const tglRaw = Math.hypot(tgx, tgy);
    const tgl = Math.max(1, tglRaw);
    const atkX = clamp(ob.x - (tgx / tgl) * 38, TMARGIN + 30, TW - TMARGIN - 30);
    const atkY = clamp(ob.y - (tgy / tgl) * 38, TMARGIN + 30, TH - TMARGIN - 30);
    const [af, al] = toEgo(atkX, atkY);

    out[28] = clamp(of / 400, -2.5, 2.5);
    out[29] = clamp(ol / 400, -2.5, 2.5);
    out[30] = odf;
    out[31] = odl;
    out[32] = clamp(od / 700, 0, 2.5);
    out[33] = clamp(ovf / 300, -2.5, 2.5);
    out[34] = clamp(ovl / 300, -2.5, 2.5);
    out[35] = clamp(af / 400, -2.5, 2.5);
    out[36] = clamp(al / 400, -2.5, 2.5);
    out[37] = clamp(tglRaw / 1220, 0, 1.5);
  }

  // 38..46: Goals Entity
  const [gf, gl] = toEgo(oppGx, TH * 0.5);
  const [gdf, gdl] = safeUnit(gf, gl);
  const [df, dl] = toEgo(ownGx, TH * 0.5);
  const [ddf, ddl] = safeUnit(df, dl);
  out[38] = clamp(gf / 650, -2.5, 2.5);
  out[39] = clamp(gl / 650, -2.5, 2.5);
  out[40] = gdf;
  out[41] = gdl;
  out[42] = clamp(df / 650, -2.5, 2.5);
  out[43] = clamp(dl / 650, -2.5, 2.5);
  out[44] = ddf;
  out[45] = ddl;

  // 46..73: Teammate [46..55], Opp0 [55..64] (nearest to orb), Opp1 [64..73]
  const mates = [], opps = [];
  for (let oi = 0; oi < m.agents.length; oi++) {
    if (oi === ai) continue;
    const o = m.agents[oi], oc = o.core;
    if (o.team === me.team) {
      mates.push([Math.hypot(oc.x - mc.x, oc.y - mc.y), oi]);
    } else {
      const d = hasOrb ? Math.hypot(oc.x - ob.x, oc.y - ob.y) : Math.hypot(oc.x - mc.x, oc.y - mc.y);
      opps.push([d, oi]);
    }
  }
  mates.sort((a, b) => (a[0] - b[0]) || (a[1] - b[1]));
  opps.sort((a, b) => (a[0] - b[0]) || (a[1] - b[1]));

  const writeEnt = (off, oi) => {
    const o = m.agents[oi], oc = o.core;
    const [ef, el] = toEgo(oc.x, oc.y);
    const [udf, udl] = safeUnit(ef, el);
    const [evf, evl] = velEgo(oc.vx, oc.vy);
    out[off]     = 1;
    out[off + 1] = clamp(ef / 500, -2.5, 2.5);
    out[off + 2] = clamp(el / 500, -2.5, 2.5);
    out[off + 3] = udf;
    out[off + 4] = udl;
    out[off + 5] = clamp(evf / 250, -2.5, 2.5);
    out[off + 6] = clamp(evl / 250, -2.5, 2.5);
    out[off + 7] = o.light[0];
    out[off + 8] = o.light[1];
  };

  if (mates.length > 0) writeEnt(46, mates[0][1]);
  if (opps.length > 0) writeEnt(55, opps[0][1]);
  if (opps.length > 1) writeEnt(64, opps[1][1]);

  // 73..76: Nearest Active Fuel Pad
  if (hasPads) {
    let bestPad = null, bestPd = 1e9;
    for (const pad of m.pads) {
      if (pad.cooldown > 0) continue;
      const d = Math.hypot(pad.x - mc.x, pad.y - mc.y);
      if (d < bestPd) { bestPd = d; bestPad = pad; }
    }
    if (bestPad) {
      const [pf, pl] = toEgo(bestPad.x, bestPad.y);
      out[73] = bestPad.value;
      out[74] = clamp(pf / 500, -2.5, 2.5);
      out[75] = clamp(pl / 500, -2.5, 2.5);
    }
  }
  return out;
}

export function buildObsForAgent(m, ai) {
  const ag = m.agents[ai];
  return m.protocols[ag.team] === 'v4' ? buildCortexObsV4(m, ai) : buildCortexObs(m, ai);
}

export function buildSegObsV4(m, ai, vFwdCmd, yawCmd, vLatCmd, effort, outBuf = null) {
  const segObs = outBuf || new Float32Array(MAX_MOTORS * SEG_OBS_DIM);
  segObs.fill(0);
  const ag = m.agents[ai], mc = ag.core;
  const ca = Math.cos(mc.a), sa = Math.sin(mc.a);
  const vFwd = mc.vx * ca + mc.vy * sa;
  const [, wnX, wnY] = nearestWallBevel(mc.x, mc.y);
  const wnFwd = wnX * ca + wnY * sa;
  const nm = Math.min(ag.propJoints.length, MAX_MOTORS);

  for (let mi = 0; mi < nm; mi++) {
    const j = ag.propJoints[mi], A = j.A, B = j.B;
    const sym = B.flank < 0 ? -1 : 1;
    const relA = wrap((B.a - A.a) - j.refAngle), relW = B.w - A.w;
    const base = mi * SEG_OBS_DIM;
    segObs[base]      = clamp((sym * relA) / Math.PI, -1, 1);
    segObs[base + 1]  = clamp((sym * relW) / 10, -1.5, 1.5);
    segObs[base + 2]  = ag.prevProp[mi];
    segObs[base + 3]  = clamp(B.vPar / 220, -2, 2);
    segObs[base + 4]  = clamp((sym * B.vPerp) / 220, -2, 2);
    segObs[base + 5]  = (B.hw * 2) / 22;
    segObs[base + 6]  = Math.abs(B.flank);
    segObs[base + 7]  = B.chainPos;
    segObs[base + 8]  = B.rowPos;
    segObs[base + 9]  = B.depth;
    segObs[base + 10] = vFwdCmd;
    segObs[base + 11] = sym * yawCmd;
    segObs[base + 12] = sym * vLatCmd;
    segObs[base + 13] = clamp(vFwd / 220, -2, 2);
    segObs[base + 14] = effort;
    segObs[base + 15] = clamp((sym * mc.w) / 6.0, -2, 2);
    segObs[base + 16] = ag.touchWall;
    segObs[base + 17] = wnFwd;
    segObs[base + 18] = Math.sin(2 * Math.PI * 2.2 * m.t);
    segObs[base + 19] = Math.cos(2 * Math.PI * 2.2 * m.t);
  }
  return segObs;
}

function safeActVal(v, lo = -1, hi = 1) {
  const f = Math.fround(v);
  if (Number.isNaN(f)) return 0 < lo ? lo : (0 > hi ? hi : 0);
  return clamp(f, lo, hi);
}

function applyAgentActionV2(m, ai, cAct, localNet, segObs) {
  const decisionDt = TDECIDE_EVERY / THZ;
  const ag = m.agents[ai];

  const rawFwd = safeActVal(cAct[0], -1, 1);
  const rawLat = safeActVal(cAct[1], -1, 1);
  const norm = Math.max(0.15, Math.hypot(rawFwd, rawLat));
  const cmdFwd = (rawFwd / norm) * 280;
  const cmdLat = (rawLat / norm) * 280;
  const cmdDist = 280;
  const throttle = 0.22 + 0.78 * (0.5 * (safeActVal(cAct[2], -1, 1) + 1));
  const limbA = safeActVal(cAct[3], -1, 1);
  const limbB = safeActVal(cAct[4], -1, 1);
  const limbC = safeActVal(cAct[5], -1, 1);
  const la = Math.fround(safeActVal(cAct[6], -1, 1));
  const lb = Math.fround(safeActVal(cAct[7], -1, 1));
  ag.throttle = throttle;
  ag.light[0] = la; ag.light[1] = lb;

  const fuelPower = ag.fuel >= 0.15 ? 1.0 : 0.30 + 0.70 * (ag.fuel / 0.15);
  const effPower = fuelPower * (0.55 + 0.45 * throttle);
  if (ag.fuel < 0.15) ag.limpTicks++;

  const mc = ag.core, ca = Math.cos(mc.a), sa = Math.sin(mc.a);
  const vFwd = mc.vx * ca + mc.vy * sa;
  const nm = Math.min(ag.propJoints.length, MAX_MOTORS);
  segObs.fill(0);
  for (let mi = 0; mi < nm; mi++) {
    const j = ag.propJoints[mi], A = j.A, B = j.B;
    const sym = B.flank < 0 ? -1 : 1;
    const relA = wrap((B.a - A.a) - j.refAngle), relW = B.w - A.w;
    const base = mi * SEG_OBS_DIM;
    segObs[base]      = clamp((sym * relA) / Math.PI, -1, 1);
    segObs[base + 1]  = clamp((sym * relW) / 10, -1.5, 1.5);
    segObs[base + 2]  = ag.prevProp[mi];
    segObs[base + 3]  = clamp(B.vPar / 220, -2, 2);
    segObs[base + 4]  = clamp((sym * B.vPerp) / 220, -2, 2);
    segObs[base + 5]  = (B.hw * 2) / 22;
    segObs[base + 6]  = Math.abs(B.flank);
    segObs[base + 7]  = B.chainPos;
    segObs[base + 8]  = B.rowPos;
    segObs[base + 9]  = B.depth;
    segObs[base + 10] = clamp(cmdFwd / 320, -2, 2);
    segObs[base + 11] = clamp((sym * cmdLat) / 320, -2, 2);
    segObs[base + 12] = clamp(cmdDist / 450, 0, 2.5);
    segObs[base + 13] = clamp(vFwd / 220, -2, 2);
    segObs[base + 18] = Math.sin(2 * Math.PI * 2.2 * m.t);
    segObs[base + 19] = Math.cos(2 * Math.PI * 2.2 * m.t);
  }

  const mAct = localNet.step(segObs, ag.waveMsg);
  let actMag = 0;
  const hasM = ag.hasManip > 0.5;
  for (let mi = 0; mi < nm; mi++) {
    const j = ag.propJoints[mi], bFlank = j.B.flank;
    const sym = bFlank < 0 ? -1 : 1;
    const overrideU = !hasM
      ? (bFlank === 0 ? 0.42 * limbA : (bFlank < 0 ? 0.35 * limbA : 0.35 * limbB))
      : 0;
    const raw = clamp(mAct[mi] + overrideU, -1, 1);
    const prev = ag.prevProp[mi];
    const tgt = prev + 0.62 * (raw - prev);
    ag.prevProp[mi] = tgt;
    actMag += Math.abs(tgt);
    j.input = sym * tgt;
    j.powerScale = effPower;
  }

  let manipEffort = 0;
  for (let ki = 0; ki < ag.manipJoints.length; ki++) {
    const j = ag.manipJoints[ki], b = j.B;
    const cmd = b.flank < 0
      ? (b.depth < 0.5 ? -limbA : -limbC)
      : (b.flank > 0
        ? (b.depth < 0.5 ? limbB : limbC)
        : (b.chainPos <= 0.55 ? limbA : clamp(limbB + 0.45 * limbC, -1, 1)));
    const prev = ag.prevManip[ki];
    const tgt = prev + 0.75 * (cmd - prev);
    ag.prevManip[ki] = tgt;
    manipEffort += Math.abs(tgt - prev) * b.density;
    j.input = tgt;
    j.powerScale = fuelPower;
  }

  const meanProp = nm > 0 ? actMag / nm : 0;
  const densFactor = 0.85 + 0.15 * ag.meanDensity;
  const burn = (0.008 + 0.048 * meanProp * throttle * densFactor + 0.012 * manipEffort) * decisionDt;
  const trickle = 0.014 * decisionDt;
  ag.fuel = clamp(ag.fuel - burn + trickle, 0, 1);

  ag.touchOrbImp = 0; ag.touchOrbFx = 0; ag.touchOrbFy = 0;
  ag.touchOppImp = 0; ag.touchOppFx = 0; ag.touchOppFy = 0;
  ag.touchWall = 0;
}

function applyAgentActionV4(m, ai, cAct, localNet, segObs) {
  const decisionDt = TDECIDE_EVERY / THZ;
  const ag = m.agents[ai];

  const vFwdCmd = safeActVal(cAct[0], -1, 1);
  const yawCmd  = safeActVal(cAct[1], -1, 1);
  const vLatCmd = safeActVal(cAct[2], -1, 1);
  const effort  = 0.5 * (safeActVal(cAct[3], -1, 1) + 1);
  const resAsym = safeActVal(cAct[4], -1, 1);
  const resCurl = safeActVal(cAct[5], -1, 1);
  const limbA   = safeActVal(cAct[6], -1, 1);
  const limbB   = safeActVal(cAct[7], -1, 1);
  const limbC   = safeActVal(cAct[8], -1, 1);
  const la = Math.fround(safeActVal(cAct[9], -1, 1));
  const lb = Math.fround(safeActVal(cAct[10], -1, 1));

  ag.throttle = effort;
  ag.light[0] = la; ag.light[1] = lb;

  const fuelPower = ag.fuel >= 0.15 ? 1.0 : 0.30 + 0.70 * (ag.fuel / 0.15);
  const powerFrac = 0.05 + 0.95 * effort;
  const effPower = fuelPower * powerFrac;
  if (ag.fuel < 0.15) ag.limpTicks++;

  buildSegObsV4(m, ai, vFwdCmd, yawCmd, vLatCmd, effort, segObs);

  const nm = Math.min(ag.propJoints.length, MAX_MOTORS);
  const mAct = localNet.step(segObs, ag.waveMsg);
  let actMag = 0;
  for (let mi = 0; mi < nm; mi++) {
    const j = ag.propJoints[mi], b = j.B, bFlank = b.flank;
    const sym = bFlank < 0 ? -1 : 1;
    const overrideU = bFlank !== 0
      ? 0.40 * (sym * resAsym + (b.chainPos - 0.5) * resCurl)
      : 0.40 * (resAsym + (b.chainPos - 0.5) * resCurl);
    const raw = clamp(mAct[mi] + overrideU, -1, 1);
    const prev = ag.prevProp[mi];
    const tgt = prev + 0.62 * (raw - prev);
    ag.prevProp[mi] = tgt;
    actMag += Math.abs(tgt);
    j.input = sym * tgt;
    j.powerScale = effPower;
  }

  let manipEffort = 0;
  for (let ki = 0; ki < ag.manipJoints.length; ki++) {
    const j = ag.manipJoints[ki], b = j.B;
    const cmd = b.flank < 0
      ? (b.depth < 0.5 ? -limbA : -limbC)
      : (b.flank > 0
        ? (b.depth < 0.5 ? limbB : limbC)
        : (b.chainPos <= 0.55 ? limbA : clamp(limbB + 0.45 * limbC, -1, 1)));
    const prev = ag.prevManip[ki];
    const tgt = prev + 0.75 * (cmd - prev);
    ag.prevManip[ki] = tgt;
    manipEffort += Math.abs(tgt - prev) * b.density;
    j.input = tgt;
    j.powerScale = fuelPower;
  }

  const meanProp = nm > 0 ? actMag / nm : 0;
  const densFactor = 0.85 + 0.15 * ag.meanDensity;
  const burn = (0.008 + 0.048 * meanProp * powerFrac * densFactor + 0.012 * manipEffort) * decisionDt;
  const trickle = 0.014 * decisionDt;
  ag.fuel = clamp(ag.fuel - burn + trickle, 0, 1);

  ag.touchOrbImp = 0; ag.touchOrbFx = 0; ag.touchOrbFy = 0;
  ag.touchOppImp = 0; ag.touchOppFx = 0; ag.touchOppFy = 0;
  ag.touchWall = 0;
}

export function applyTeamActions(m, actionsByAgent, localNets) {
  const segObs = new Float32Array(MAX_MOTORS * SEG_OBS_DIM);
  for (let ai = 0; ai < m.agents.length; ai++) {
    const ag = m.agents[ai];
    if (m.protocols[ag.team] === 'v4') {
      applyAgentActionV4(m, ai, actionsByAgent[ai], localNets[ai], segObs);
    } else {
      applyAgentActionV2(m, ai, actionsByAgent[ai], localNets[ai], segObs);
    }
  }
}

export function stepTeamDecision(m, cortexNets, localNets) {
  const actionsByAgent = new Array(m.agents.length);
  for (let ai = 0; ai < m.agents.length; ai++) {
    const cObs = buildObsForAgent(m, ai);
    actionsByAgent[ai] = cortexNets[ai].step(cObs);
  }
  applyTeamActions(m, actionsByAgent, localNets);
}

export function stepTeamDish(m) {
  m.events.length = 0;
  if (m.result) return;
  if (m.goalPause > 0) {
    m.goalPause -= 1 / THZ;
    if (m.goalPause <= 0) {
      m.goalPause = 0;
      resetTeamKickoff(m, true);
      m.events.push({ e: 'kickoff' });
    }
    return;
  }

  const gTop = TH * 0.5 - TGOAL_HALF_H, gBot = TH * 0.5 + TGOAL_HALF_H;
  const hasOrb = m.mode !== MODE_S1_AGILITY && !!m.orb;

  for (let s = 0; s < TSUB; s++) {
    for (const b of m.bodies) applyFluidDrag(b);
    for (const j of m.joints) { j.jMot = 0; j.jLim = 0; }
    for (let it = 0; it < TITER; it++) for (const j of m.joints) solveJointVel(j);

    for (const b of m.bodies) {
      const sp = Math.hypot(b.vx, b.vy), cap = b.isOrb ? 740 : 420;
      if (sp > cap) { const sc = cap / sp; b.vx *= sc; b.vy *= sc; }
      b.w = clamp(b.w, -22, 22);
      b.x += b.vx * TDT; b.y += b.vy * TDT; b.a = wrap(b.a + b.w * TDT);

      const rad = b.isCircle ? b.r : b.hh + 2;
      const inGoalY = b.isOrb && b.y > gTop + rad * 0.5 && b.y < gBot - rad * 0.5;
      let hitW = false;
      if (!inGoalY) {
        if (b.x < TMARGIN + rad) { b.x = TMARGIN + rad; if (b.vx < 0) b.vx *= -0.78; hitW = true; }
        if (b.x > TW - TMARGIN - rad) { b.x = TW - TMARGIN - rad; if (b.vx > 0) b.vx *= -0.78; hitW = true; }
      }
      if (b.y < TMARGIN + rad) { b.y = TMARGIN + rad; if (b.vy < 0) b.vy *= -0.78; hitW = true; }
      if (b.y > TH - TMARGIN - rad) { b.y = TH - TMARGIN - rad; if (b.vy > 0) b.vy *= -0.78; hitW = true; }

      const th = TBEVEL + rad * 1.41421356;
      const cList = [
        [(b.x - TMARGIN) + (b.y - TMARGIN),  TINV_SQ2,  TINV_SQ2],
        [(TW - TMARGIN - b.x) + (b.y - TMARGIN), -TINV_SQ2,  TINV_SQ2],
        [(b.x - TMARGIN) + (TH - TMARGIN - b.y),  TINV_SQ2, -TINV_SQ2],
        [(TW - TMARGIN - b.x) + (TH - TMARGIN - b.y), -TINV_SQ2, -TINV_SQ2],
      ];
      for (let ci = 0; ci < 4; ci++) {
        const u = cList[ci][0], nx = cList[ci][1], ny = cList[ci][2];
        if (u < th) {
          const push = (th - u) * TINV_SQ2;
          b.x += nx * push; b.y += ny * push;
          const vn = b.vx * nx + b.vy * ny;
          if (vn < 0) { b.vx -= 1.78 * vn * nx; b.vy -= 1.78 * vn * ny; }
          hitW = true;
        }
      }
      if (hitW && b.agentId >= 0) m.agents[b.agentId].touchWall = 1;
    }

    // Broad-phase core position snapshot BEFORE orb & agent-agent collisions (matches Rust lib.rs!)
    const ox = hasOrb ? m.orb.x : 0;
    const oy = hasOrb ? m.orb.y : 0;
    const nAg = m.agents.length;
    const agPosX = new Float64Array(nAg), agPosY = new Float64Array(nAg);
    for (let ai = 0; ai < nAg; ai++) {
      const ag = m.agents[ai], c = ag.core;
      agPosX[ai] = c.x; agPosY[ai] = c.y;
      if (hasOrb && Math.hypot(c.x - ox, c.y - oy) < 150) {
        for (const b of ag.bodies) resolvePair(b, m.orb, m.agents, m.events);
      }
    }
    for (let a = 0; a < nAg; a++) {
      for (let b = a + 1; b < nAg; b++) {
        const dx = agPosX[a] - agPosX[b], dy = agPosY[a] - agPosY[b];
        if (dx * dx + dy * dy < 185 * 185) {
          const ba = m.agents[a].bodies, bb = m.agents[b].bodies;
          for (let i = 0; i < ba.length; i++) {
            for (let j = 0; j < bb.length; j++) resolvePair(ba[i], bb[j], m.agents, m.events);
          }
        }
      }
    }
    for (let pi = 0; pi < TPOS_ITER; pi++) solvePositions(m.joints);
  }

  m.t += 1 / THZ;
  m.tick++;

  // 20 Hz gate for telemetry, fuel pads, goals, mercy, and regulation timeout (1:1 Rust cadence!)
  if (m.tick % TDECIDE_EVERY !== 0) return;

  m.stepCnt++;
  const decisionDt = TDECIDE_EVERY / THZ;

  // 1) 20 Hz telemetry: hits, wall-stuck, spacing, shots-on-target
  for (const ag of m.agents) {
    if (ag.touchOrbImp > 15) ag.orbHits++;
    if (ag.touchOppImp > 20) ag.oppHits++;
    const mc = ag.core;
    const [dWall] = nearestWallBevel(mc.x, mc.y);
    const spd = Math.hypot(mc.vx, mc.vy);
    if ((ag.touchWall > 0.5 || dWall < 48) && spd < 30) {
      ag.stuckTicks++;
      ag.stuckConsec++;
    } else {
      ag.stuckConsec = 0;
    }
  }
  if (m.nPerTeam >= 2) {
    for (let team = 0; team < 2; team++) {
      const mates = m.agents.filter(a => a.team === team);
      if (mates.length >= 2) {
        let sSum = 0, sCnt = 0;
        for (let i = 0; i < mates.length; i++) {
          for (let j = i + 1; j < mates.length; j++) {
            sSum += Math.hypot(mates[i].core.x - mates[j].core.x, mates[i].core.y - mates[j].core.y);
            sCnt++;
          }
        }
        if (sCnt > 0) m.spacingSum[team] += sSum / sCnt;
      }
    }
    m.spacingSamples++;
  }
  for (let team = 0; team < 2; team++) {
    if (m.shotCd[team] > 0) m.shotCd[team] = Math.max(0, m.shotCd[team] - decisionDt);
  }
  if (hasOrb) {
    if (m.shotCd[0] <= 0 && m.orb.x > TW * 0.5 && m.orb.vx > 120) {
      const projY = m.orb.y + m.orb.vy * (((TW - TMARGIN) - m.orb.x) / m.orb.vx);
      if (Math.abs(projY - TH * 0.5) <= TGOAL_HALF_H) { m.shotsOnTarget[0]++; m.shotCd[0] = 1.0; }
    }
    if (m.shotCd[1] <= 0 && m.orb.x < TW * 0.5 && m.orb.vx < -120) {
      const projY = m.orb.y + m.orb.vy * ((TMARGIN - m.orb.x) / m.orb.vx);
      if (Math.abs(projY - TH * 0.5) <= TGOAL_HALF_H) { m.shotsOnTarget[1]++; m.shotCd[1] = 1.0; }
    }
  }

  // 2) 20 Hz nutrient fuel pad cooldowns & pickups
  if (m.mode !== MODE_S1_AGILITY) {
    for (const pad of m.pads) {
      if (pad.cooldown > 0) {
        pad.cooldown = Math.max(0, pad.cooldown - decisionDt);
        continue;
      }
      for (const ag of m.agents) {
        const c = ag.core;
        if (Math.hypot(c.x - pad.x, c.y - pad.y) < c.r + pad.r + 14) {
          ag.fuel = Math.min(1, ag.fuel + pad.value);
          ag.fuelPickups++;
          pad.cooldown = pad.respawnDur;
          m.events.push({ e: 'fuel', x: pad.x, y: pad.y, team: ag.team, big: pad.big });
          break;
        }
      }
    }
  }

  // 3) 20 Hz goal & mercy check (checked BEFORE regulation timeout!)
  let scored = -1;
  if (hasOrb) {
    if (m.orb.x > TW - TMARGIN + 6) scored = 0;
    else if (m.orb.x < TMARGIN - 6) scored = 1;
  }
  const timeUp = m.t >= m.maxT - TTIME_EPS;

  if (scored >= 0) {
    m.score[scored]++;
    m.events.push({ e: 'goal', side: scored, x: scored === 0 ? TW - TMARGIN : TMARGIN, y: m.orb.y });
    const mercyHit = m.mercyGoals > 0 && m.score[scored] >= m.mercyGoals;
    if (mercyHit) {
      m.result = {
        winner: scored,
        reason: scored === 0
          ? `Blue Squad wins ${m.score[0]}-${m.score[1]}!`
          : `Red Squad wins ${m.score[1]}-${m.score[0]}!`,
      };
    } else if (!timeUp) {
      if (m.goalPauseSec > 0) {
        m.goalPause = m.goalPauseSec;
      } else {
        resetTeamKickoff(m, true);
        m.events.push({ e: 'kickoff' });
      }
    }
  }

  // 4) Strict regulation end (NO overtime; draws count as loss for BOTH teams!)
  if (!m.result && timeUp) {
    const w = m.score[0] > m.score[1] ? 0 : m.score[1] > m.score[0] ? 1 : -1;
    const reason = w === 0
      ? `Blue Squad wins ${m.score[0]}-${m.score[1]}!`
      : w === 1
        ? `Red Squad wins ${m.score[1]}-${m.score[0]}!`
        : `DRAW — BOTH LOSE (${m.score[0]}-${m.score[1]})`;
    m.result = { winner: w, reason };
  }
}
