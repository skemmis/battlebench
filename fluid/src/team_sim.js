// BattleBench Fluid Team — Exact 1:1 JS Physics Mirror of Rust bb_fluid_team (3v3 / 5v5!).
// Widescreen beveled petri dish, 6 Rocket-League-style respawning nutrient fuel pads,
// metabolic burn + limp-home mode, and 2-channel bioluminescent light communication!
import { buildTopologyJS, clamp, wrap, MAX_MOTORS, SEG_OBS_DIM } from './sim.js';

export const TW = 1280, TH = 720, TMARGIN = 30, TBEVEL = 110, TGOAL_HALF_H = 130, TORB_R = 20;
export const THZ = 60, TSUB = 3, TDT = 1 / (THZ * TSUB), TITER = 8, TPOS_ITER = 2, TDECIDE_EVERY = 3;
export const CORTEX_OBS_DIM = 36, CORTEX_ACT_DIM = 5;

function makeRng(seed) {
  let s = (BigInt(seed >>> 0) + 0x9E3779B97F4A7C15n) & 0xFFFFFFFFFFFFFFFFn;
  return () => {
    s = (s + 0x9E3779B97F4A7C15n) & 0xFFFFFFFFFFFFFFFFn;
    let z = s;
    z = ((z ^ (z >> 30n)) * 0xBF58476D1CE4E5B9n) & 0xFFFFFFFFFFFFFFFFn;
    z = ((z ^ (z >> 27n)) * 0x94D049BB133111EBn) & 0xFFFFFFFFFFFFFFFFn;
    z = z ^ (z >> 31n);
    return Number(z >> 11n) / 9007199254740992;
  };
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
    isCircle: true, isOrb: true, x, y, vx, vy, a: 0, w: 0,
    invM: 1 / m, invI: 1 / I, hw: r, hh: r, r, agentId: -1, treeId: 0,
    vPar: 0, vPerp: 0, flank: 0, chainPos: 0, rowPos: 0, depth: 0, wakePush: 0,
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

function spawnAgent(bp, botId, team, agIdx, sx, sy, heading) {
  const treeId = agIdx + 1;
  const bodies = [], joints = [], motorJoints = [], byId = {};
  for (const def of bp.parts) {
    const isCircle = def.shape === 'cell';
    let m, hw, hh, r, I;
    if (isCircle) {
      r = Math.max(6, def.r || 12);
      m = Math.max(1.2, Math.PI * r * r * 0.0055);
      hw = r; hh = r; I = Math.max(35, 0.5 * m * r * r);
    } else {
      const w = Math.max(6, def.w || 16), h = Math.max(2, def.h || 4);
      m = Math.max(0.32, w * h * 0.0075);
      hw = w * 0.5; hh = h * 0.5; r = 0;
      I = Math.max(12, m * (w * w + h * h) / 12);
    }
    const b = {
      id: def.id, shape: def.shape, isCircle, isOrb: false,
      x: sx, y: sy, vx: 0, vy: 0, a: wrap(heading), w: 0,
      invM: 1 / m, invI: 1 / I, hw, hh, r, agentId: agIdx, treeId,
      vPar: 0, vPerp: 0, wakePush: 0, motorIdx: -1,
      flank: def.flank || 0, chainPos: def.chainPos || 0, rowPos: def.rowPos || 0, depth: def.depth || 0,
    };
    if (def.parent) {
      const par = byId[def.parent];
      const relA = (def.angle || 0) * Math.PI / 180;
      b.a = wrap(par.a + relA);
      const [wax, way] = toWorld(par, def.ax || 0, def.ay || 0);
      const c = Math.cos(b.a), s = Math.sin(b.a);
      b.x = wax - ((def.bx || 0) * c - (def.by || 0) * s);
      b.y = way - ((def.bx || 0) * s + (def.by || 0) * c);
      const j = {
        jtype: def.joint === 'servo' ? 2 : 1, A: par, B: b,
        ax: def.ax || 0, ay: def.ay || 0, bx: def.bx || 0, by: def.by || 0,
        refAngle: relA,
        minA: (def.minA ?? -65) * Math.PI / 180,
        maxA: (def.maxA ?? 65) * Math.PI / 180,
        maxTorque: (def.torque || 1.0) * 125000,
        maxSpeed: (def.speed || 2.0) * 9.5,
        input: 0, powerScale: 1.0, jMot: 0, jLim: 0,
      };
      joints.push(j);
      if (j.jtype === 2) {
        b.motorIdx = motorJoints.length;
        motorJoints.push(j);
      }
    }
    byId[def.id] = b;
    bodies.push(b);
  }
  return {
    botId, name: bp.name, style: bp.style, color: bp.color, team, agIdx, build: bp,
    core: bodies[0], bodies, joints, motorJoints,
    topo: buildTopologyJS(bp),
    prevAct: new Float64Array(MAX_MOTORS),
    waveMsg: new Float32Array(MAX_MOTORS * 2),
    fuel: 0.85, throttle: 1.0, light: [0, 0],
    fuelPickups: 0, lightPulseT: 0,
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

function resolvePair(A, B) {
  let [cax, cay, ra] = closestOnRod(A, B.x, B.y);
  const [cbx, cby, rb] = closestOnRod(B, cax, cay);
  [cax, cay, ra] = closestOnRod(A, cbx, cby);
  const dx = cbx - cax, dy = cby - cay, rsum = ra + rb, d2 = dx * dx + dy * dy;
  if (d2 >= rsum * rsum) return;
  const d = Math.sqrt(d2), nx = d > 1e-6 ? dx / d : 1, ny = d > 1e-6 ? dy / d : 0;
  const msum = A.invM + B.invM;
  if (msum <= 0) return;
  const corr = Math.max(0, rsum - d - 0.25) * 0.65 / msum;
  A.x -= nx * corr * A.invM; A.y -= ny * corr * A.invM;
  B.x += nx * corr * B.invM; B.y += ny * corr * B.invM;
  const rax = cax + nx * ra - A.x, ray = cay + ny * ra - A.y;
  const rbx = cbx - nx * rb - B.x, rby = cby - ny * rb - B.y;
  const vax = A.vx - A.w * ray, vay = A.vy + A.w * rax;
  const vbx = B.vx - B.w * rby, vby = B.vy + B.w * rbx;
  const vn = (vbx - vax) * nx + (vby - vay) * ny;
  if (vn >= 0) return;
  const e = (A.isOrb || B.isOrb) ? 0.92 : 0.34;
  const rnA = rax * ny - ray * nx, rnB = rbx * ny - rby * nx;
  const kn = msum + rnA * rnA * A.invI + rnB * rnB * B.invI;
  const jn = -(1 + e) * vn / kn;
  applyImpulse(A, -jn * nx, -jn * ny, rax, ray);
  applyImpulse(B,  jn * nx,  jn * ny, rbx, rby);
}

export function resetTeamKickoff(m) {
  m.agents = []; m.bodies = []; m.joints = [];
  m.pads = makePads();
  const npt = m.nPerTeam;
  for (let team = 0; team < 2; team++) {
    for (let slot = 0; slot < npt; slot++) {
      const agIdx = team * npt + slot;
      const frac = npt === 1 ? 0 : slot / (npt - 1) - 0.5;
      const xOff = slot === Math.floor(npt / 2) ? 390 : 245;
      const sx = (team === 0 ? xOff : TW - xOff) + (m.rng() - 0.5) * 36;
      const sy = TH * 0.5 + frac * (TH * 0.56) + (m.rng() - 0.5) * 44;
      const hd = team === 0 ? (m.rng() - 0.5) * 0.6 : wrap(Math.PI + (m.rng() - 0.5) * 0.6);
      const bp = m.squadBps[agIdx];
      const ag = spawnAgent(bp, m.squadIds[agIdx], team, agIdx, sx, sy, hd);
      m.agents.push(ag);
      m.bodies.push(...ag.bodies);
      m.joints.push(...ag.joints);
    }
  }
  m.orb = makeOrb(
    TW * 0.5 + (m.rng() - 0.5) * 40,
    TH * 0.5 + (m.rng() - 0.5) * 130,
    (m.rng() - 0.5) * 36,
    (m.rng() - 0.5) * 36,
  );
  m.bodies.push(m.orb);
}

export function createTeamMatch(orgs, squadIds, nPerTeam, seed = 7) {
  const m = {
    nPerTeam,
    squadIds: [...squadIds],
    squadBps: squadIds.map(i => orgs[i]),
    rng: makeRng(seed),
    agents: [], bodies: [], joints: [], orb: null, pads: [],
    t: 0, maxT: 60, tick: 0, score: [0, 0], goalPause: 0, result: null, events: [],
  };
  resetTeamKickoff(m);
  return m;
}

export function buildCortexObs(m, ai) {
  const out = new Float32Array(CORTEX_OBS_DIM);
  const me = m.agents[ai], mc = me.core, ob = m.orb;
  const ca = Math.cos(mc.a), sa = Math.sin(mc.a);
  const sg = me.team === 0 ? 1 : -1;
  const toEgo = (wx, wy) => {
    const dx = wx - mc.x, dy = wy - mc.y;
    return [dx * ca + dy * sa, -dx * sa + dy * ca];
  };

  out[0] = clamp((mc.vx * ca + mc.vy * sa) / 180, -2, 2);
  out[1] = clamp((-mc.vx * sa + mc.vy * ca) / 180, -2, 2);
  out[2] = clamp(mc.w / 6, -2, 2);
  out[3] = me.fuel;
  out[4] = me.fuel < 0.15 ? 1 : 0;

  const [of, ol] = toEgo(ob.x, ob.y);
  out[5] = clamp(of / 400, -2.5, 2.5);
  out[6] = clamp(ol / 400, -2.5, 2.5);
  out[7] = clamp((ob.vx * ca + ob.vy * sa) / 250, -2, 2);
  out[8] = clamp((-ob.vx * sa + ob.vy * ca) / 250, -2, 2);

  const oppGx = me.team === 0 ? TW - TMARGIN : TMARGIN;
  const ownGx = me.team === 0 ? TMARGIN : TW - TMARGIN;
  const [gf, gl] = toEgo(oppGx, TH * 0.5);
  const [df, dl] = toEgo(ownGx, TH * 0.5);
  out[9]  = clamp(gf / 600, -2, 2);
  out[10] = clamp(gl / 600, -2, 2);
  out[11] = clamp(df / 600, -2, 2);
  out[12] = clamp(dl / 600, -2, 2);

  const tgx = oppGx - ob.x, tgy = TH * 0.5 - ob.y, tgl = Math.max(1, Math.hypot(tgx, tgy));
  const atkX = clamp(ob.x - (tgx / tgl) * 38, TMARGIN + 30, TW - TMARGIN - 30);
  const atkY = clamp(ob.y - (tgy / tgl) * 38, TMARGIN + 30, TH - TMARGIN - 30);
  const [af, al] = toEgo(atkX, atkY);
  out[13] = clamp(af / 400, -2.5, 2.5);
  out[14] = clamp(al / 400, -2.5, 2.5);
  out[15] = clamp(((ob.x - TW * 0.5) / (TW * 0.5)) * sg, -1, 1);
  out[16] = clamp((ob.y - TH * 0.5) / (TH * 0.5), -1, 1);

  let bestPad = null, bestPd = 1e9;
  for (const pad of m.pads) {
    if (pad.cooldown > 0) continue;
    const d = Math.hypot(pad.x - mc.x, pad.y - mc.y);
    if (d < bestPd) { bestPd = d; bestPad = pad; }
  }
  if (bestPad) {
    const [pf, pl] = toEgo(bestPad.x, bestPad.y);
    out[17] = clamp(pf / 400, -2.5, 2.5);
    out[18] = clamp(pl / 400, -2.5, 2.5);
    out[19] = clamp(bestPd / 500, 0, 2.5);
    out[20] = bestPad.value;
  }

  const mates = [];
  let bestOpp = null, bestOppD = 1e9;
  for (let oi = 0; oi < m.agents.length; oi++) {
    if (oi === ai) continue;
    const oc = m.agents[oi].core;
    const d = Math.hypot(oc.x - mc.x, oc.y - mc.y);
    if (m.agents[oi].team === me.team) mates.push([d, oi]);
    else if (d < bestOppD) { bestOppD = d; bestOpp = oi; }
  }
  mates.sort((a, b) => a[0] - b[0]);
  for (let s = 0; s < 2 && s < mates.length; s++) {
    const o = m.agents[mates[s][1]];
    const [mf, ml] = toEgo(o.core.x, o.core.y);
    const off = 21 + s * 5;
    out[off]     = clamp(mf / 450, -2.5, 2.5);
    out[off + 1] = clamp(ml / 450, -2.5, 2.5);
    out[off + 2] = o.fuel;
    out[off + 3] = o.light[0];
    out[off + 4] = o.light[1];
  }
  if (bestOpp !== null) {
    const o = m.agents[bestOpp];
    const [ef, el] = toEgo(o.core.x, o.core.y);
    out[31] = clamp(ef / 450, -2.5, 2.5);
    out[32] = clamp(el / 450, -2.5, 2.5);
    out[33] = o.fuel;
    out[34] = o.light[0];
  }
  const wd = Math.min(mc.x - TMARGIN, TW - TMARGIN - mc.x, mc.y - TMARGIN, TH - TMARGIN - mc.y);
  out[35] = clamp(1 - wd / 95, 0, 1);
  return out;
}

export function stepTeamDecision(m, cortexNets, localNets) {
  const decisionDt = TDECIDE_EVERY / THZ;
  const segObs = new Float32Array(MAX_MOTORS * SEG_OBS_DIM);

  for (let ai = 0; ai < m.agents.length; ai++) {
    const ag = m.agents[ai];
    const cObs = buildCortexObs(m, ai);
    const cAct = cortexNets[ai].step(cObs);

    const rawFwd = clamp(cAct[0], -1, 1);
    const rawLat = clamp(cAct[1], -1, 1);
    const norm = Math.max(0.15, Math.hypot(rawFwd, rawLat));
    const cmdFwd = (rawFwd / norm) * 280;
    const cmdLat = (rawLat / norm) * 280;
    const cmdDist = 280;
    const throttle = 0.22 + 0.78 * (0.5 * (clamp(cAct[2], -1, 1) + 1));
    const la = clamp(cAct[3], -1, 1), lb = clamp(cAct[4], -1, 1);
    ag.throttle = throttle;
    ag.light[0] = la; ag.light[1] = lb;

    const fuelPower = ag.fuel >= 0.15 ? 1.0 : 0.30 + 0.70 * (ag.fuel / 0.15);
    const effPower = fuelPower * (0.35 + 0.65 * throttle);

    const mc = ag.core, ca = Math.cos(mc.a), sa = Math.sin(mc.a);
    const vFwd = mc.vx * ca + mc.vy * sa;
    const nm = Math.min(ag.motorJoints.length, MAX_MOTORS);
    segObs.fill(0);
    for (let mi = 0; mi < nm; mi++) {
      const j = ag.motorJoints[mi], A = j.A, B = j.B;
      const sym = B.flank < 0 ? -1 : 1;
      const relA = wrap((B.a - A.a) - j.refAngle), relW = B.w - A.w;
      const base = mi * SEG_OBS_DIM;
      segObs[base]     = clamp((sym * relA) / Math.PI, -1, 1);
      segObs[base + 1] = clamp((sym * relW) / 10, -1.5, 1.5);
      segObs[base + 2] = ag.prevAct[mi];
      segObs[base + 3] = clamp(B.vPar / 220, -2, 2);
      segObs[base + 4] = clamp((sym * B.vPerp) / 220, -2, 2);
      segObs[base + 5] = (B.hw * 2) / 22;
      segObs[base + 6] = Math.abs(B.flank);
      segObs[base + 7] = B.chainPos;
      segObs[base + 8] = B.rowPos;
      segObs[base + 9] = B.depth;
      segObs[base + 10] = clamp(cmdFwd / 320, -2, 2);
      segObs[base + 11] = clamp((sym * cmdLat) / 320, -2, 2);
      segObs[base + 12] = clamp(cmdDist / 450, 0, 2.5);
      segObs[base + 13] = clamp(vFwd / 220, -2, 2);
      segObs[base + 18] = Math.sin(2 * Math.PI * 2.2 * m.t);
      segObs[base + 19] = Math.cos(2 * Math.PI * 2.2 * m.t);
    }

    const mAct = localNets[ai].step(segObs, ag.waveMsg);
    let actMag = 0;
    for (let mi = 0; mi < nm; mi++) {
      const raw = clamp(mAct[mi], -1, 1) * (0.28 + 0.72 * throttle);
      const prev = ag.prevAct[mi];
      const tgt = prev + 0.62 * (raw - prev);
      ag.prevAct[mi] = tgt;
      actMag += Math.abs(tgt);
      const j = ag.motorJoints[mi];
      const sym = j.B.flank < 0 ? -1 : 1;
      j.input = sym * tgt;
      j.powerScale = effPower;
    }
    const meanEffort = nm > 0 ? actMag / nm : 0;
    const burn = (0.012 + 0.088 * meanEffort * throttle) * decisionDt;
    const trickle = 0.015 * decisionDt;
    ag.fuel = clamp(ag.fuel - burn + trickle, 0, 1);
  }
}

export function stepTeamDish(m) {
  m.events.length = 0;
  if (m.result) return;
  if (m.goalPause > 0) {
    m.goalPause -= 1 / THZ;
    if (m.goalPause <= 0) {
      resetTeamKickoff(m);
      m.events.push({ e: 'kickoff' });
    }
    return;
  }

  const gTop = TH * 0.5 - TGOAL_HALF_H, gBot = TH * 0.5 + TGOAL_HALF_H;
  const INV_SQ2 = 0.7071067811865476;

  for (let s = 0; s < TSUB; s++) {
    for (const b of m.bodies) applyFluidDrag(b);
    for (const j of m.joints) { j.jMot = 0; j.jLim = 0; }
    for (let it = 0; it < TITER; it++) for (const j of m.joints) solveJointVel(j);

    for (const b of m.bodies) {
      const sp = Math.hypot(b.vx, b.vy), cap = b.isOrb ? 680 : 420;
      if (sp > cap) { const sc = cap / sp; b.vx *= sc; b.vy *= sc; }
      b.w = clamp(b.w, -20, 20);
      b.x += b.vx * TDT; b.y += b.vy * TDT; b.a = wrap(b.a + b.w * TDT);

      const rad = b.isCircle ? b.r : b.hh + 2;
      const inGoalY = b.isOrb && b.y > gTop + rad * 0.5 && b.y < gBot - rad * 0.5;
      if (!inGoalY) {
        if (b.x < TMARGIN + rad) { b.x = TMARGIN + rad; if (b.vx < 0) b.vx *= -0.78; }
        if (b.x > TW - TMARGIN - rad) { b.x = TW - TMARGIN - rad; if (b.vx > 0) b.vx *= -0.78; }
      }
      if (b.y < TMARGIN + rad) { b.y = TMARGIN + rad; if (b.vy < 0) b.vy *= -0.78; }
      if (b.y > TH - TMARGIN - rad) { b.y = TH - TMARGIN - rad; if (b.vy > 0) b.vy *= -0.78; }

      const th = TBEVEL + rad * 1.41421356;
      const cList = [
        [(b.x - TMARGIN) + (b.y - TMARGIN),  INV_SQ2,  INV_SQ2],
        [(TW - TMARGIN - b.x) + (b.y - TMARGIN), -INV_SQ2,  INV_SQ2],
        [(b.x - TMARGIN) + (TH - TMARGIN - b.y),  INV_SQ2, -INV_SQ2],
        [(TW - TMARGIN - b.x) + (TH - TMARGIN - b.y), -INV_SQ2, -INV_SQ2],
      ];
      for (let ci = 0; ci < 4; ci++) {
        const u = cList[ci][0], nx = cList[ci][1], ny = cList[ci][2];
        if (u < th) {
          const push = (th - u) * INV_SQ2;
          b.x += nx * push; b.y += ny * push;
          const vn = b.vx * nx + b.vy * ny;
          if (vn < 0) { b.vx -= 1.78 * vn * nx; b.vy -= 1.78 * vn * ny; }
        }
      }
    }

    // Broad-phase bounding-circle culling for silky 60 FPS even in 5v5!
    const ox = m.orb.x, oy = m.orb.y;
    const nAg = m.agents.length;
    for (let ai = 0; ai < nAg; ai++) {
      const ag = m.agents[ai], c = ag.core;
      if (Math.hypot(c.x - ox, c.y - oy) < 135) {
        for (const b of ag.bodies) resolvePair(b, m.orb);
      }
    }
    for (let a = 0; a < nAg; a++) {
      const ca = m.agents[a].core;
      for (let b = a + 1; b < nAg; b++) {
        const cb = m.agents[b].core;
        const dx = ca.x - cb.x, dy = ca.y - cb.y;
        if (dx * dx + dy * dy < 170 * 170) {
          const ba = m.agents[a].bodies, bb = m.agents[b].bodies;
          for (let i = 0; i < ba.length; i++) for (let j = 0; j < bb.length; j++) resolvePair(ba[i], bb[j]);
        }
      }
    }
    for (let pi = 0; pi < TPOS_ITER; pi++) solvePositions(m.joints);
  }

  m.t += 1 / THZ; m.tick++;

  // Nutrient pad cooldowns & pickups
  const dtStep = 1 / THZ;
  for (const pad of m.pads) {
    if (pad.cooldown > 0) {
      pad.cooldown = Math.max(0, pad.cooldown - dtStep);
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

  // Goal detection
  if (m.orb.x > TW - TMARGIN + 6) {
    m.score[0]++;
    m.events.push({ e: 'goal', side: 0, x: TW - TMARGIN, y: m.orb.y });
    if (m.score[0] >= 5) m.result = { winner: 0, reason: `Blue Squad wins ${m.score[0]}-${m.score[1]}!` };
    else m.goalPause = 0.95;
  } else if (m.orb.x < TMARGIN - 6) {
    m.score[1]++;
    m.events.push({ e: 'goal', side: 1, x: TMARGIN, y: m.orb.y });
    if (m.score[1] >= 5) m.result = { winner: 1, reason: `Red Squad wins ${m.score[1]}-${m.score[0]}!` };
    else m.goalPause = 0.95;
  } else if (m.t >= m.maxT) {
    const w = m.score[0] > m.score[1] ? 0 : m.score[1] > m.score[0] ? 1 : -1;
    m.result = { winner: w, reason: `Full time ${m.score[0]}-${m.score[1]}` };
  }
}
