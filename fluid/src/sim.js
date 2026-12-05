// BattleBench Fluid — Exact 1:1 JS Physics Mirror of Rust bb_fluid.
// Pure top-down Resistive Force Theory hydrodynamics (zero free lunches, zero pre-built flippers!).

export const W = 960, H = 540, MARGIN = 26, GOAL_HALF_H = 105, ORB_R = 18;
export const HZ = 60, SUB = 4, DT = 1 / (HZ * SUB), ITER = 10, POS_ITER = 3, DECIDE_EVERY = 3;
export const MAX_MOTORS = 28, SEG_OBS_DIM = 20;

export const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
export function wrap(a) {
  while (a > Math.PI) a -= 2 * Math.PI;
  while (a < -Math.PI) a += 2 * Math.PI;
  return a;
}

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
  const m = 1.9, r = ORB_R, I = 0.5 * m * r * r;
  return {
    isCircle: true, isOrb: true, x, y, vx, vy, a: 0, w: 0,
    m, invM: 1 / m, invI: 1 / I, hw: r, hh: r, r, side: -1, treeId: 0,
    vPar: 0, vPerp: 0, flank: 0, chainPos: 0, rowPos: 0, depth: 0, wakePush: 0,
  };
}

export function buildTopologyJS(org) {
  const servos = org.parts.filter(p => p.joint === 'servo');
  const idToMi = {};
  servos.forEach((p, i) => { idToMi[p.id] = i; });
  const M = Math.min(servos.length, MAX_MOTORS);
  const upIdx = new Int32Array(MAX_MOTORS).fill(-1);
  const dnIdx = new Int32Array(MAX_MOTORS).fill(-1);
  for (let i = 0; i < M; i++) {
    const p = servos[i];
    if (p.upNeighbor && p.upNeighbor in idToMi) upIdx[i] = idToMi[p.upNeighbor];
    if (p.dnNeighbor && p.dnNeighbor in idToMi) dnIdx[i] = idToMi[p.dnNeighbor];
  }
  return { M, upIdx, dnIdx };
}

function spawnOrg(bp, side, sx, sy, heading) {
  const treeId = side + 1;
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
      m, invM: 1 / m, invI: 1 / I, hw, hh, r, side, treeId,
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
        input: 0, jMot: 0, jLim: 0,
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
    name: bp.name, style: bp.style, color: bp.color, side, build: bp,
    core: bodies[0], bodies, joints, motorJoints,
    topo: buildTopologyJS(bp),
    prevAct: new Float64Array(MAX_MOTORS),
    waveMsg: new Float32Array(MAX_MOTORS * 2),
  };
}

function applyFluidDrag(b) {
  b.wakePush = 0;
  if (b.isOrb) {
    const sp = Math.hypot(b.vx, b.vy);
    const k = Math.max(0.75, 1 - (0.24 + 0.0015 * sp) * DT);
    b.vx *= k; b.vy *= k; b.w *= 0.992;
    return;
  }
  if (b.isCircle) {
    const sp = Math.hypot(b.vx, b.vy), area = b.r / 14;
    const damp = Math.min(0.45, (0.42 * area + 0.0032 * area * sp) * b.invM * DT);
    b.vx *= 1 - damp; b.vy *= 1 - damp;
    b.w *= 1 - Math.min(0.35, 1.5 * area * DT);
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
  const dvx = fxTot * b.invM * DT, dvy = fyTot * b.invM * DT;
  const maxDv = Math.hypot(b.vx, b.vy) * 0.65 + 45;
  const mag = Math.hypot(dvx, dvy);
  if (mag > maxDv && mag > 1e-6) { const sc = maxDv / mag; b.vx += dvx * sc; b.vy += dvy * sc; }
  else { b.vx += dvx; b.vy += dvy; }
  b.w += clamp(tauTot * b.invI * DT, -Math.abs(b.w) * 0.65 - 4, Math.abs(b.w) * 0.65 + 4);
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
    const ex = clamp((pbx - pax) * 0.08 / DT, -32, 32), ey = clamp((pby - pay) * 0.08 / DT, -32, 32);
    const rx = -(vbx - vax + ex), ry = -(vby - vay + ey);
    const jx = (k22 * rx - k12 * ry) / det, jy = (-k12 * rx + k11 * ry) / det;
    applyImpulse(A, -jx, -jy, rax, ray);
    applyImpulse(B,  jx,  jy, rbx, rby);
  }
  const kAng = A.invI + B.invI;
  if (kAng <= 0) return;
  const rel = wrap((B.a - A.a) - j.refAngle);
  if (j.jtype === 1) {
    const jAng = -((B.w - A.w) + clamp(0.08 * rel / DT, -1.6, 1.6)) / kAng;
    A.w -= jAng * A.invI; B.w += jAng * B.invI;
  } else if (j.jtype === 2) {
    const u = clamp(j.input, -1, 1);
    if (j.maxTorque > 0) {
      const maxImp = j.maxTorque * DT;
      const targetRel = 0.5 * (j.minA + j.maxA) + 0.5 * (j.maxA - j.minA) * u;
      const targetW = clamp(wrap(targetRel - rel) * 16, -j.maxSpeed, j.maxSpeed);
      const old = j.jMot;
      j.jMot = clamp(old + (targetW - (B.w - A.w)) / kAng, -maxImp, maxImp);
      const dj = j.jMot - old;
      A.w -= dj * A.invI; B.w += dj * B.invI;
    }
    if (rel < j.minA || rel > j.maxA) {
      const err = rel < j.minA ? rel - j.minA : rel - j.maxA;
      const raw = -((B.w - A.w) + clamp(0.06 * err / DT, -1, 1)) / kAng;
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
        const err = rel < j.minA ? rel - j.minA : rel - j.maxA;
        const c = clamp(err, -0.25, 0.25) * 0.65 / kAng;
        if (A.invI > 0) A.a = wrap(A.a + c * A.invI);
        if (B.invI > 0) B.a = wrap(B.a - c * B.invI);
      }
    }
  }
}

function resolvePair(A, B) {
  const ar = A.isCircle ? A.r : A.hh + 2;
  const br = B.isCircle ? B.r : B.hh + 2;
  let pax = A.x, pay = A.y, pbx = B.x, pby = B.y;
  if (!A.isCircle) {
    const c = Math.cos(A.a), s = Math.sin(A.a);
    const t = clamp((B.x - A.x) * c + (B.y - A.y) * s, -A.hw, A.hw);
    pax = A.x + t * c; pay = A.y + t * s;
  }
  if (!B.isCircle) {
    const c = Math.cos(B.a), s = Math.sin(B.a);
    const t = clamp((pax - B.x) * c + (pay - B.y) * s, -B.hw, B.hw);
    pbx = B.x + t * c; pby = B.y + t * s;
  }
  const dx = pbx - pax, dy = pby - pay, minD = ar + br, d2 = dx * dx + dy * dy;
  if (d2 >= minD * minD) return;
  const d = Math.max(1e-5, Math.sqrt(d2)), nx = dx / d, ny = dy / d, pen = minD - d;
  const invSum = A.invM + B.invM;
  if (invSum <= 0) return;
  const corr = pen * 0.55 / invSum;
  A.x -= nx * corr * A.invM; A.y -= ny * corr * A.invM;
  B.x += nx * corr * B.invM; B.y += ny * corr * B.invM;

  const rax = pax - A.x, ray = pay - A.y, rbx = pbx - B.x, rby = pby - B.y;
  const vax = A.vx - A.w * ray, vay = A.vy + A.w * rax;
  const vbx = B.vx - B.w * rby, vby = B.vy + B.w * rbx;
  const vn = (vbx - vax) * nx + (vby - vay) * ny;
  if (vn >= 0) return;
  const ran = rax * ny - ray * nx, rbn = rbx * ny - rby * nx;
  const k = invSum + ran * ran * A.invI + rbn * rbn * B.invI;
  const e = (A.isOrb || B.isOrb) ? 0.82 : 0.35;
  const jn = -(1 + e) * vn / Math.max(1e-9, k);
  applyImpulse(A, -jn * nx, -jn * ny, rax, ray);
  applyImpulse(B,  jn * nx,  jn * ny, rbx, rby);
}

export function spawnNutrient(m, mx = null, my = null) {
  if (mx != null && my != null) {
    m.target = { x: clamp(mx, MARGIN + 24, W - MARGIN - 24), y: clamp(my, MARGIN + 24, H - MARGIN - 24) };
    return;
  }
  const c = m.orgs[0].core;
  let tx = W * 0.5, ty = H * 0.5;
  for (let k = 0; k < 10; k++) {
    const cx = MARGIN + 85 + m.rng() * (W - 2 * MARGIN - 170);
    const cy = MARGIN + 65 + m.rng() * (H - 2 * MARGIN - 130);
    const d = Math.hypot(cx - c.x, cy - c.y);
    tx = cx; ty = cy;
    if (d > 190 && d < 520) break;
  }
  m.target = { x: tx, y: ty };
}

export function resetSoccerKickoff(m) {
  const y0 = H * 0.5 + (m.rng() - 0.5) * 140;
  const y1 = H * 0.5 + (m.rng() - 0.5) * 140;
  const o0 = spawnOrg(m.blueBp, 0, 230, y0, (m.rng() - 0.5) * 0.7);
  const o1 = spawnOrg(m.redBp, 1, W - 230, y1, wrap(Math.PI + (m.rng() - 0.5) * 0.7));
  m.orgs = [o0, o1];
  m.orb = makeOrb(W * 0.5 + (m.rng() - 0.5) * 36, H * 0.5 + (m.rng() - 0.5) * 110, (m.rng() - 0.5) * 40, (m.rng() - 0.5) * 40);
  m.bodies = [...o0.bodies, ...o1.bodies, m.orb];
  m.joints = [...o0.joints, ...o1.joints];
  m.goalPause = 0;
}

export function createDish(blueBp, redBp, seed = 7, opts = {}) {
  const mode = opts.mode ?? 1; // 1=Stage 1 Foraging, 2=Stage 2 1v1 Fluid Soccer
  const m = {
    mode, seed, blueBp, redBp: redBp || blueBp,
    rng: makeRng(seed), orgs: [], bodies: [], joints: [], orb: null, target: null,
    t: 0, maxT: mode === 2 ? 45 : 999, tick: 0,
    nutrients: 0, score: [0, 0], goalPause: 0, result: null, events: [],
  };
  if (mode === 1) {
    const sx = 240 + m.rng() * (W - 480), sy = 150 + m.rng() * (H - 300);
    const hd = (m.rng() - 0.5) * 2 * Math.PI;
    const o0 = spawnOrg(blueBp, 0, sx, sy, hd);
    m.orgs = [o0]; m.bodies = [...o0.bodies]; m.joints = [...o0.joints];
    spawnNutrient(m);
  } else {
    resetSoccerKickoff(m);
  }
  return m;
}

export function buildSegObs(m, side) {
  const out = new Float32Array(MAX_MOTORS * SEG_OBS_DIM);
  const me = m.orgs[side], mc = me.core;
  const ca = Math.cos(mc.a), sa = Math.sin(mc.a);
  const tx = m.mode === 1 ? m.target.x : m.orb.x;
  const ty = m.mode === 1 ? m.target.y : m.orb.y;
  const dx = tx - mc.x, dy = ty - mc.y;
  const tFwd = dx * ca + dy * sa, tLat = -dx * sa + dy * ca, tDist = Math.hypot(dx, dy);
  const vFwd = mc.vx * ca + mc.vy * sa;

  let gFwd = 0, gLat = 0, oLat = 0;
  if (m.mode === 2 && m.orgs[1 - side]) {
    const gx = side === 0 ? W - MARGIN : MARGIN, gy = H * 0.5;
    const gdx = gx - mc.x, gdy = gy - mc.y;
    gFwd = (gdx * ca + gdy * sa) / 500;
    gLat = (-gdx * sa + gdy * ca) / 500;
    const oc = m.orgs[1 - side].core;
    const odx = oc.x - mc.x, ody = oc.y - mc.y;
    oLat = (-odx * sa + ody * ca) / 400;
  }

  const nm = Math.min(me.motorJoints.length, MAX_MOTORS);
  for (let mi = 0; mi < nm; mi++) {
    const j = me.motorJoints[mi], A = j.A, B = j.B;
    const sym = B.flank < 0 ? -1 : 1;
    const relA = wrap((B.a - A.a) - j.refAngle), relW = B.w - A.w;
    const base = mi * SEG_OBS_DIM;
    out[base]     = clamp((sym * relA) / Math.PI, -1, 1);
    out[base + 1] = clamp((sym * relW) / 10, -1.5, 1.5);
    out[base + 2] = me.prevAct[mi];
    out[base + 3] = clamp(B.vPar / 220, -2, 2);
    out[base + 4] = clamp((sym * B.vPerp) / 220, -2, 2);
    out[base + 5] = (B.hw * 2) / 22;
    out[base + 6] = Math.abs(B.flank);
    out[base + 7] = B.chainPos;
    out[base + 8] = B.rowPos;
    out[base + 9] = B.depth;
    out[base + 10] = clamp(tFwd / 320, -2, 2);
    out[base + 11] = clamp((sym * tLat) / 320, -2, 2);
    out[base + 12] = clamp(tDist / 450, 0, 2.5);
    out[base + 13] = clamp(vFwd / 220, -2, 2);
    out[base + 14] = clamp(gFwd, -2, 2);
    out[base + 15] = clamp(sym * gLat, -2, 2);
    out[base + 16] = clamp(sym * oLat, -2, 2);
    out[base + 17] = m.mode === 1 ? 0 : 1;
    out[base + 18] = Math.sin(2 * Math.PI * 2.2 * m.t);
    out[base + 19] = Math.cos(2 * Math.PI * 2.2 * m.t);
  }
  return out;
}

export function applyFluidActions(m, actA, actB) {
  const nSides = m.mode === 1 ? 1 : 2;
  for (let side = 0; side < nSides; side++) {
    const org = m.orgs[side], act = side === 0 ? actA : actB;
    if (!act) continue;
    const nm = Math.min(org.motorJoints.length, MAX_MOTORS);
    for (let mi = 0; mi < nm; mi++) {
      const raw = clamp(act[mi] || 0, -1, 1);
      const prev = org.prevAct[mi];
      const tgt = prev + 0.62 * (raw - prev);
      org.prevAct[mi] = tgt;
      const j = org.motorJoints[mi];
      const sym = j.B.flank < 0 ? -1 : 1;
      j.input = sym * tgt;
    }
  }
}

export function stepDish(m) {
  m.events.length = 0;
  if (m.result) return;
  if (m.goalPause > 0) {
    m.goalPause -= 1 / HZ;
    if (m.goalPause <= 0 && m.mode === 2) resetSoccerKickoff(m);
    return;
  }
  const gTop = H * 0.5 - GOAL_HALF_H, gBot = H * 0.5 + GOAL_HALF_H;
  for (let s = 0; s < SUB; s++) {
    for (const b of m.bodies) applyFluidDrag(b);
    for (const j of m.joints) { j.jMot = 0; j.jLim = 0; }
    for (let it = 0; it < ITER; it++) for (const j of m.joints) solveJointVel(j);
    for (const b of m.bodies) {
      const sp = Math.hypot(b.vx, b.vy), cap = b.isOrb ? 620 : 420;
      if (sp > cap) { const sc = cap / sp; b.vx *= sc; b.vy *= sc; }
      b.w = clamp(b.w, -20, 20);
      b.x += b.vx * DT; b.y += b.vy * DT; b.a = wrap(b.a + b.w * DT);
      const rad = b.isCircle ? b.r : b.hh + 2;
      const inGoalY = m.mode === 2 && b.isOrb && b.y > gTop + rad * 0.5 && b.y < gBot - rad * 0.5;
      if (!inGoalY) {
        if (b.x < MARGIN + rad) { b.x = MARGIN + rad; if (b.vx < 0) b.vx *= -0.78; }
        if (b.x > W - MARGIN - rad) { b.x = W - MARGIN - rad; if (b.vx > 0) b.vx *= -0.78; }
      }
      if (b.y < MARGIN + rad) { b.y = MARGIN + rad; if (b.vy < 0) b.vy *= -0.78; }
      if (b.y > H - MARGIN - rad) { b.y = H - MARGIN - rad; if (b.vy > 0) b.vy *= -0.78; }

      const BV = 88, INV_SQ2 = 0.7071067811865476, th = BV + rad * 1.41421356;
      const cList = [
        [(b.x - MARGIN) + (b.y - MARGIN),  INV_SQ2,  INV_SQ2],
        [(W - MARGIN - b.x) + (b.y - MARGIN), -INV_SQ2,  INV_SQ2],
        [(b.x - MARGIN) + (H - MARGIN - b.y),  INV_SQ2, -INV_SQ2],
        [(W - MARGIN - b.x) + (H - MARGIN - b.y), -INV_SQ2, -INV_SQ2],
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
    for (let i = 0; i < m.bodies.length; i++) {
      for (let j = i + 1; j < m.bodies.length; j++) {
        const A = m.bodies[i], B = m.bodies[j];
        if (A.treeId > 0 && A.treeId === B.treeId) continue;
        resolvePair(A, B);
      }
    }
    for (let pi = 0; pi < POS_ITER; pi++) solvePositions(m.joints);
  }
  m.t += 1 / HZ; m.tick++;

  if (m.mode === 1 && m.target) {
    const o = m.orgs[0], c = o.core;
    let hit = Math.hypot(m.target.x - c.x, m.target.y - c.y) < 34;
    if (!hit) {
      for (const b of o.bodies) if (b.isCircle && Math.hypot(b.x - m.target.x, b.y - m.target.y) < b.r + 16) { hit = true; break; }
    }
    if (hit) {
      m.nutrients++;
      m.events.push({ e: 'nutrient', x: m.target.x, y: m.target.y, n: m.nutrients });
      spawnNutrient(m);
    }
  } else if (m.mode === 2 && m.orb) {
    if (m.orb.x > W - MARGIN + 6) {
      m.score[0]++;
      m.events.push({ e: 'goal', side: 0, x: W - MARGIN, y: m.orb.y });
      if (m.score[0] >= 5) m.result = { winner: 0, reason: `${m.orgs[0].name} wins ${m.score[0]}-${m.score[1]}!` };
      else m.goalPause = 0.85;
    } else if (m.orb.x < MARGIN - 6) {
      m.score[1]++;
      m.events.push({ e: 'goal', side: 1, x: MARGIN, y: m.orb.y });
      if (m.score[1] >= 5) m.result = { winner: 1, reason: `${m.orgs[1].name} wins ${m.score[1]}-${m.score[0]}!` };
      else m.goalPause = 0.85;
    } else if (m.t >= m.maxT) {
      const w = m.score[0] > m.score[1] ? 0 : m.score[1] > m.score[0] ? 1 : -1;
      m.result = { winner: w, reason: `Full time ${m.score[0]}-${m.score[1]}` };
    }
  }
}
