// BattleBench Soccer — Exact 1:1 JS Physics Mirror of Rust bb_soccer.
// Pure enclosed-stadium soccer: zero arbitrary damage, zero cliffs, lively ball physics & crisp articulated servos!

export const W = 960, H = 540;
export const FLOOR_Y = 460, CEIL_Y = 24;
export const GOAL_L_X = 84, GOAL_R_X = 876, CROSSBAR_Y = 326;
export const BALL_R = 18;
export const HZ = 60, SUB = 5, DT = 1 / (HZ * SUB), ITER = 8, POS_ITER = 3;
export const GRAV = 760, DECIDE_EVERY = 3;

export const PITCHES = [
  { id: 0, name: 'Pitch 0 · Classic Stadium' },
  { id: 1, name: 'Pitch 1 · Midfield Mound' },
  { id: 2, name: 'Pitch 2 · Wing Kick-Ramps' },
];

const MATS = {
  wood:   { dens: 0.0085, mu: 0.72, e: 0.14 },
  iron:   { dens: 0.0175, mu: 0.62, e: 0.12 },
  rubber: { dens: 0.0095, mu: 1.48, e: 0.14 },
};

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

function computeBounds(b) {
  if (b.isCircle) {
    b.minX = b.x - b.r; b.maxX = b.x + b.r;
    b.minY = b.y - b.r; b.maxY = b.y + b.r;
    return;
  }
  const c = Math.cos(b.a), s = Math.sin(b.a);
  let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
  for (let i = 0; i < b.lv.length; i++) {
    const lx = b.lv[i][0], ly = b.lv[i][1];
    const wx = b.x + lx * c - ly * s, wy = b.y + lx * s + ly * c;
    b.wv[i][0] = wx; b.wv[i][1] = wy;
    if (wx < x0) x0 = wx; if (wx > x1) x1 = wx;
    if (wy < y0) y0 = wy; if (wy > y1) y1 = wy;
  }
  b.minX = x0; b.maxX = x1; b.minY = y0; b.maxY = y1;
}

function applyImpulse(b, jx, jy, rx, ry) {
  if (b.invM === 0) return;
  b.vx += jx * b.invM;
  b.vy += jy * b.invM;
  b.w += (rx * jy - ry * jx) * b.invI;
}

function makeStaticBox(x, y, hw, hh, a, mu, e, kind = 'wall') {
  const b = {
    isStatic: true, isCircle: false, isBall: false, kind,
    x, y, vx: 0, vy: 0, a, w: 0, m: 0, invM: 0, invI: 0,
    hw, hh, r: 0, mu, e, side: -1, treeId: 0, grounded: false, ballTouch: false,
    lv: [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]],
    wv: [[0, 0], [0, 0], [0, 0], [0, 0]],
  };
  computeBounds(b);
  return b;
}

function makeBall(x, y, vx = 0, vy = 0) {
  const m = 2.0, r = BALL_R, I = 0.5 * m * r * r;
  const b = {
    isStatic: false, isCircle: true, isBall: true, kind: 'ball',
    x, y, vx, vy, a: 0, w: 0, m, invM: 1 / m, invI: 1 / I,
    hw: r, hh: r, r, mu: 0.50, e: 0.80, side: -1, treeId: 0,
    grounded: false, ballTouch: false, lv: [], wv: [],
  };
  computeBounds(b);
  return b;
}

function partMass(p) {
  if (p.shape === 'core') return 12.0;
  const mat = MATS[p.mat] || MATS.wood;
  const w = clamp(p.w || 36, 10, 120), h = clamp(p.h || 10, 6, 52);
  const area = p.shape === 'wedge' ? w * h * 0.5 : w * h;
  return Math.max(0.8, area * mat.dens);
}

export function buildInfo(bp) {
  let wt = 0;
  for (const p of bp.parts) wt += partMass(p);
  return { parts: bp.parts.length, weight: Math.round(wt) };
}

function buildStadium(pitch) {
  const stage = [
    makeStaticBox(W * 0.5, FLOOR_Y + 36, W * 0.5, 36, 0, 0.92, 0.55, 'floor'),
    makeStaticBox(W * 0.5, 10, W * 0.5, 14, 0, 0.55, 0.65, 'ceil'),
    makeStaticBox(GOAL_L_X - 8, 175, 8, 151, 0, 0.55, 0.72, 'wall'),
    makeStaticBox(GOAL_R_X + 8, 175, 8, 151, 0, 0.55, 0.72, 'wall'),
    makeStaticBox(GOAL_L_X * 0.5, CROSSBAR_Y - 6, GOAL_L_X * 0.5, 6, 0, 0.55, 0.75, 'crossbar'),
    makeStaticBox((GOAL_R_X + W) * 0.5, CROSSBAR_Y - 6, (W - GOAL_R_X) * 0.5, 6, 0, 0.55, 0.75, 'crossbar'),
    makeStaticBox(6, (CROSSBAR_Y + FLOOR_Y) * 0.5, 6, (FLOOR_Y - CROSSBAR_Y) * 0.5, 0, 0.6, 0.25, 'net'),
    makeStaticBox(W - 6, (CROSSBAR_Y + FLOOR_Y) * 0.5, 6, (FLOOR_Y - CROSSBAR_Y) * 0.5, 0, 0.6, 0.25, 'net'),
    makeStaticBox(GOAL_L_X + 20, CEIL_Y + 20, 34, 8, -0.7854, 0.5, 0.75, 'bevel'),
    makeStaticBox(GOAL_R_X - 20, CEIL_Y + 20, 34, 8, 0.7854, 0.5, 0.75, 'bevel'),
  ];
  if (pitch === 1) {
    stage.push(makeStaticBox(420, FLOOR_Y + 4, 68, 12, -0.16, 0.92, 0.55, 'turf'));
    stage.push(makeStaticBox(540, FLOOR_Y + 4, 68, 12, 0.16, 0.92, 0.55, 'turf'));
  } else if (pitch === 2) {
    stage.push(makeStaticBox(275, FLOOR_Y + 4, 56, 11, -0.15, 0.92, 0.55, 'turf'));
    stage.push(makeStaticBox(365, FLOOR_Y + 4, 56, 11, 0.15, 0.92, 0.55, 'turf'));
    stage.push(makeStaticBox(595, FLOOR_Y + 4, 56, 11, -0.15, 0.92, 0.55, 'turf'));
    stage.push(makeStaticBox(685, FLOOR_Y + 4, 56, 11, 0.15, 0.92, 0.55, 'turf'));
  }
  return stage;
}

export function floorYAt(m, x) {
  let best = FLOOR_Y;
  for (const s of m.stage) {
    if (s.y > 380 && x >= s.minX && x <= s.maxX && Math.abs(s.a) < 0.5) {
      const top = s.y + Math.tan(s.a) * (x - s.x) - s.hh / Math.max(0.5, Math.cos(s.a));
      if (top < best) best = top;
    }
  }
  return best;
}

function spawnBot(m, bp, side, sx) {
  const sg = side === 0 ? 1 : -1;
  const treeId = side + 1;
  const bodies = [], joints = [], motorJoints = [], byId = {};

  for (const def of bp.parts) {
    const mat = MATS[def.mat] || MATS.wood;
    const mass = partMass(def);
    const hw = def.shape === 'core' ? 16 : clamp(def.w || 36, 10, 120) * 0.5;
    const hh = def.shape === 'core' ? 16 : clamp(def.h || 10, 6, 52) * 0.5;
    const I = Math.max(60, mass * (hw * hw * 4 + hh * hh * 4) / 12);
    const lv = def.shape === 'wedge'
      ? (side === 1 ? [[-hw, hh], [hw, hh], [hw, -hh]] : [[-hw, hh], [hw, hh], [-hw, -hh]])
      : [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]];
    const b = {
      id: def.id, shape: def.shape, mat: def.mat || 'wood', def,
      isStatic: false, isCircle: false, isBall: false,
      x: 0, y: 0, vx: 0, vy: 0, a: 0, w: 0,
      m: mass, invM: 1 / mass, invI: 1 / I, hw, hh, r: 0,
      mu: mat.mu, e: mat.e, side, treeId, grounded: false, ballTouch: false,
      lv, wv: lv.map(() => [0, 0]),
    };
    if (def.parent) {
      const par = byId[def.parent];
      const pax = sg * (def.ax || 0), pay = def.ay || 0;
      const bax = sg * (def.bx || 0), bay = def.by || 0;
      const relA = sg * ((def.angle || 0) * Math.PI / 180);
      b.a = wrap(par.a + relA);
      const [wax, way] = toWorld(par, pax, pay);
      const c = Math.cos(b.a), s = Math.sin(b.a);
      b.x = wax - (bax * c - bay * s);
      b.y = way - (bax * s + bay * c);

      const minDeg = def.minA ?? -75, maxDeg = def.maxA ?? 75;
      const loDeg = side === 1 ? -maxDeg : minDeg;
      const hiDeg = side === 1 ? -minDeg : maxDeg;
      const jtype = def.joint === 'servo' ? 'servo' : 'fixed';
      const j = {
        type: jtype, A: par, B: b, ax: pax, ay: pay, bx: bax, by: bay,
        refAngle: relA, minA: loDeg * Math.PI / 180, maxA: hiDeg * Math.PI / 180,
        maxTorque: (def.torque || 2.0) * 260000,
        maxSpeed: (def.speed || 1.4) * 9.0,
        input: 0, jMot: 0, jLim: 0,
      };
      joints.push(j);
      if (jtype === 'servo') motorJoints.push(j);
    }
    byId[def.id] = b;
    bodies.push(b);
  }

  let lowY = -1e9;
  for (const b of bodies) { computeBounds(b); if (b.maxY > lowY) lowY = b.maxY; }
  const cx = clamp(sx, GOAL_L_X + 60, GOAL_R_X - 60);
  const gy = floorYAt(m, cx);
  const dy = gy - lowY - 2;
  for (const b of bodies) { b.x += cx; b.y += dy; computeBounds(b); }

  return {
    name: bp.name, style: bp.style, side, build: bp,
    core: bodies[0], bodies, joints, motorJoints,
    prevAct: new Float64Array(12),
  };
}

function polyProject(wv, ax, ay) {
  let lo = wv[0][0] * ax + wv[0][1] * ay, hi = lo;
  for (let i = 1; i < wv.length; i++) {
    const p = wv[i][0] * ax + wv[i][1] * ay;
    if (p < lo) lo = p; if (p > hi) hi = p;
  }
  return [lo, hi];
}

function circlePolyContact(C, P) {
  let bestD = 1e9, cx = C.x, cy = C.y, inside = true;
  const wv = P.wv, n = wv.length;
  for (let i = 0; i < n; i++) {
    const a = wv[i], b = wv[(i + 1) % n];
    const ex = b[0] - a[0], ey = b[1] - a[1];
    const len2 = ex * ex + ey * ey, len = Math.max(1e-9, Math.sqrt(len2));
    const nx = ey / len, ny = -ex / len;
    if ((C.x - a[0]) * nx + (C.y - a[1]) * ny > 0) inside = false;
    const t = clamp(((C.x - a[0]) * ex + (C.y - a[1]) * ey) / Math.max(1e-9, len2), 0, 1);
    const qx = a[0] + t * ex, qy = a[1] + t * ey;
    const d2 = (C.x - qx) ** 2 + (C.y - qy) ** 2;
    if (d2 < bestD) { bestD = d2; cx = qx; cy = qy; }
  }
  const dist = Math.sqrt(bestD);
  if (!inside && dist >= C.r) return null;
  let nx = 0, ny = -1, depth = C.r;
  if (dist > 1e-6) {
    const s = inside ? -1 : 1;
    nx = (C.x - cx) / dist * s; ny = (C.y - cy) / dist * s;
    depth = inside ? C.r + dist : C.r - dist;
  }
  return { A: P, B: C, px: cx, py: cy, nx, ny, depth, jn: 0, jt: 0 };
}

function satPolyPoly(A, B) {
  let minOv = 1e9, bestNx = 0, bestNy = 0;
  for (let s = 0; s < 2; s++) {
    const poly = s === 0 ? A : B;
    const wv = poly.wv, n = wv.length;
    for (let i = 0; i < n; i++) {
      const p1 = wv[i], p2 = wv[(i + 1) % n];
      const ex = p2[0] - p1[0], ey = p2[1] - p1[1], len = Math.hypot(ex, ey);
      if (len < 1e-6) continue;
      const ax = -ey / len, ay = ex / len;
      const [a0, a1] = polyProject(A.wv, ax, ay);
      const [b0, b1] = polyProject(B.wv, ax, ay);
      const ov = Math.min(a1, b1) - Math.max(a0, b0);
      if (ov <= 0) return null;
      if (ov < minOv) { minOv = ov; bestNx = ax; bestNy = ay; }
    }
  }
  if ((B.x - A.x) * bestNx + (B.y - A.y) * bestNy < 0) { bestNx = -bestNx; bestNy = -bestNy; }
  let bMin = 1e9, aMax = -1e9;
  for (const v of B.wv) { const p = v[0] * bestNx + v[1] * bestNy; if (p < bMin) bMin = p; }
  for (const v of A.wv) { const p = v[0] * bestNx + v[1] * bestNy; if (p > aMax) aMax = p; }
  const tx = -bestNy, ty = bestNx;
  const [ta0, ta1] = polyProject(A.wv, tx, ty);
  const [tb0, tb1] = polyProject(B.wv, tx, ty);
  const tOv0 = Math.max(ta0, tb0) - 2, tOv1 = Math.min(ta1, tb1) + 2;
  const pts = [];
  for (const v of B.wv) {
    const p = v[0] * bestNx + v[1] * bestNy, t = v[0] * tx + v[1] * ty;
    if (p <= bMin + 2.5 && p <= aMax + 2 && t >= tOv0 && t <= tOv1 && pts.length < 4) pts.push(v);
  }
  for (const v of A.wv) {
    const p = v[0] * bestNx + v[1] * bestNy, t = v[0] * tx + v[1] * ty;
    if (p >= aMax - 2.5 && p >= bMin - 2 && t >= tOv0 && t <= tOv1 && pts.length < 4) pts.push(v);
  }
  if (!pts.length) {
    const tm = 0.5 * (Math.max(ta0, tb0) + Math.min(ta1, tb1)), pm = 0.5 * (aMax + bMin);
    pts.push([tm * tx + pm * bestNx, tm * ty + pm * bestNy]);
  }
  let loI = 0, hiI = 0, loT = pts[0][0] * tx + pts[0][1] * ty, hiT = loT;
  for (let i = 1; i < pts.length; i++) {
    const t = pts[i][0] * tx + pts[i][1] * ty;
    if (t < loT) { loT = t; loI = i; } if (t > hiT) { hiT = t; hiI = i; }
  }
  const mk = pt => ({ A, B, px: pt[0], py: pt[1], nx: bestNx, ny: bestNy, depth: minOv, jn: 0, jt: 0 });
  return hiI !== loI && (hiT - loT) > 1.5 ? [mk(pts[loI]), mk(pts[hiI])] : [mk(pts[loI])];
}

function prepContact(ct) {
  const A = ct.A, B = ct.B;
  ct.rax = ct.px - A.x; ct.ray = ct.py - A.y;
  ct.rbx = ct.px - B.x; ct.rby = ct.py - B.y;
  const ran = ct.rax * ct.ny - ct.ray * ct.nx;
  const rbn = ct.rbx * ct.ny - ct.rby * ct.nx;
  ct.kN = A.invM + B.invM + ran * ran * A.invI + rbn * rbn * B.invI;
  const tx = -ct.ny, ty = ct.nx;
  const rat = ct.rax * ty - ct.ray * tx;
  const rbt = ct.rbx * ty - ct.rby * tx;
  ct.kT = A.invM + B.invM + rat * rat * A.invI + rbt * rbt * B.invI;
  ct.mu = Math.sqrt(A.mu * B.mu);
  const vax = A.vx - A.w * ct.ray, vay = A.vy + A.w * ct.rax;
  const vbx = B.vx - B.w * ct.rby, vby = B.vy + B.w * ct.rbx;
  const vn0 = (vbx - vax) * ct.nx + (vby - vay) * ct.ny;
  const e = (A.isBall || B.isBall)
    ? (vn0 < -35 ? Math.max(A.e, B.e) : 0)
    : (vn0 < -85 ? Math.min(A.e, B.e) : 0);
  ct.bias = -e * vn0;
  ct.vn0 = vn0;
  ct.jn = 0; ct.jt = 0;
}

function solveContactVel(ct) {
  const A = ct.A, B = ct.B;
  let vax = A.vx - A.w * ct.ray, vay = A.vy + A.w * ct.rax;
  let vbx = B.vx - B.w * ct.rby, vby = B.vy + B.w * ct.rbx;
  const vn = (vbx - vax) * ct.nx + (vby - vay) * ct.ny;
  let djn = (ct.bias - vn) / Math.max(1e-9, ct.kN);
  const oldN = ct.jn; ct.jn = Math.max(0, oldN + djn); djn = ct.jn - oldN;
  applyImpulse(A, -djn * ct.nx, -djn * ct.ny, ct.rax, ct.ray);
  applyImpulse(B,  djn * ct.nx,  djn * ct.ny, ct.rbx, ct.rby);

  vax = A.vx - A.w * ct.ray; vay = A.vy + A.w * ct.rax;
  vbx = B.vx - B.w * ct.rby; vby = B.vy + B.w * ct.rbx;
  const tx = -ct.ny, ty = ct.nx;
  const vt = (vbx - vax) * tx + (vby - vay) * ty;
  let djt = -vt / Math.max(1e-9, ct.kT);
  const maxF = ct.mu * ct.jn;
  const oldT = ct.jt; ct.jt = clamp(oldT + djt, -maxF, maxF); djt = ct.jt - oldT;
  applyImpulse(A, -djt * tx, -djt * ty, ct.rax, ct.ray);
  applyImpulse(B,  djt * tx,  djt * ty, ct.rbx, ct.rby);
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
    const ex = clamp((pbx - pax) * 0.06 / DT, -28, 28);
    const ey = clamp((pby - pay) * 0.06 / DT, -28, 28);
    const rx = -(vbx - vax + ex), ry = -(vby - vay + ey);
    const jx = (k22 * rx - k12 * ry) / det;
    const jy = (-k12 * rx + k11 * ry) / det;
    applyImpulse(A, -jx, -jy, rax, ray);
    applyImpulse(B,  jx,  jy, rbx, rby);
  }
  const kAng = A.invI + B.invI;
  if (kAng <= 0) return;
  const rel = wrap((B.a - A.a) - j.refAngle);
  if (j.type === 'fixed') {
    const aBias = clamp(0.06 * rel / DT, -1.2, 1.2);
    const jAng = -((B.w - A.w) + aBias) / kAng;
    A.w -= jAng * A.invI; B.w += jAng * B.invI;
  } else {
    const u = clamp(j.input, -1, 1);
    if (j.maxTorque > 0) {
      const maxImp = j.maxTorque * DT;
      const targetRel = 0.5 * (j.minA + j.maxA) + 0.5 * (j.maxA - j.minA) * u;
      const err = wrap(targetRel - rel);
      const targetW = clamp(err * 14, -j.maxSpeed, j.maxSpeed);
      const old = j.jMot;
      j.jMot = clamp(old + (targetW - (B.w - A.w)) / kAng, -maxImp, maxImp);
      const dj = j.jMot - old;
      A.w -= dj * A.invI; B.w += dj * B.invI;
    }
    if (rel < j.minA || rel > j.maxA) {
      const err = rel < j.minA ? rel - j.minA : rel - j.maxA;
      const cBias = clamp(0.05 * err / DT, -0.8, 0.8);
      const raw = -((B.w - A.w) + cBias) / kAng;
      const old = j.jLim;
      j.jLim = rel < j.minA ? Math.max(0, old + raw) : Math.min(0, old + raw);
      const dj = j.jLim - old;
      A.w -= dj * A.invI; B.w += dj * B.invI;
    }
  }
}

function solvePositions(m, contacts) {
  for (const ct of contacts) {
    const A = ct.A, B = ct.B, invSum = A.invM + B.invM;
    if (invSum <= 0) continue;
    const pen = Math.max(0, ct.depth - 0.15);
    if (pen <= 0) continue;
    const corr = Math.min(4, pen) * 0.48 / invSum;
    const cx = ct.nx * corr, cy = ct.ny * corr;
    if (A.invM > 0) { A.x -= cx * A.invM; A.y -= cy * A.invM; }
    if (B.invM > 0) { B.x += cx * B.invM; B.y += cy * B.invM; }
  }
  for (const j of m.joints) {
    const A = j.A, B = j.B;
    const [pax, pay] = toWorld(A, j.ax, j.ay);
    const [pbx, pby] = toWorld(B, j.bx, j.by);
    const dx = clamp(pbx - pax, -6, 6) * 0.78, dy = clamp(pby - pay, -6, 6) * 0.78;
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
      if (j.type === 'fixed') {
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

export function spawnTarget(m, manualX = null, manualY = null) {
  const bx = m.bots[0].core.x;
  let tx = manualX;
  if (tx == null) {
    tx = bx;
    for (let k = 0; k < 8; k++) {
      const cand = GOAL_L_X + 75 + m.rng() * (GOAL_R_X - GOAL_L_X - 150);
      if (Math.abs(cand - bx) > 160) { tx = cand; break; }
      tx = cand;
    }
  } else {
    tx = clamp(tx, GOAL_L_X + 45, GOAL_R_X - 45);
  }
  const gy = floorYAt(m, tx);
  const hOff = manualY != null ? clamp(gy - manualY, 20, 120) : (m.rng() < 0.30 ? 45 + m.rng() * 27 : 24 + m.rng() * 20);
  m.target = { x: tx, y: gy - hOff };
}

export function placeBall(m, x, y, vx = 0, vy = 0) {
  if (!m.ball) return;
  m.ball.x = clamp(x, GOAL_L_X + 26, GOAL_R_X - 26);
  m.ball.y = clamp(y, CEIL_Y + 26, FLOOR_Y - 26);
  m.ball.vx = vx; m.ball.vy = vy; m.ball.w = 0;
  computeBounds(m.ball);
  m.stuckT = 0;
}

export function respawnDrillBall(m, first = false) {
  const bx = m.bots[0].core.x;
  let x, y, vx;
  if (first) {
    x = clamp(360 + m.rng() * 260, GOAL_L_X + 120, GOAL_R_X - 120);
    y = 290 + m.rng() * 120;
    vx = (m.rng() - 0.5) * 90;
  } else {
    x = m.rng() < 0.70
      ? clamp(bx + 90 + m.rng() * 170, GOAL_L_X + 120, GOAL_R_X - 110)
      : GOAL_L_X + 140 + m.rng() * (GOAL_R_X - GOAL_L_X - 300);
    y = 270 + m.rng() * 130;
    vx = (m.rng() - 0.5) * 110;
  }
  placeBall(m, x, y, vx, 0);
}

export function resetKickoff(m) {
  const stage = buildStadium(m.pitch);
  m.stage = stage;
  m.bodies = [...stage];
  m.joints = [];
  const dx0 = (m.rng() - 0.5) * 50, dx1 = (m.rng() - 0.5) * 50;
  const b0 = spawnBot(m, m.blueBp, 0, 255 + dx0);
  const b1 = spawnBot(m, m.redBp, 1, 705 + dx1);
  m.bots = [b0, b1];
  for (const bot of m.bots) {
    m.bodies.push(...bot.bodies);
    m.joints.push(...bot.joints);
  }
  const bvx = (m.rng() - 0.5) * 56;
  const by = 250 + m.rng() * 60;
  m.ball = makeBall(W * 0.5 + (m.rng() - 0.5) * 24, by, bvx, 0);
  m.bodies.push(m.ball);
  m.stuckT = 0;
  m.goalPause = 0;
}

export function createMatch(blueBp, redBp, seed = 7, opts = {}) {
  const pitch = opts.pitch || 0;
  const mode = opts.mode ?? 0; // 0=Stage 3 1v1 Soccer, 1=Stage 1 Pitch Sprint, 2=Stage 2 Solo Shooting
  const m = {
    pitch, mode, seed, blueBp, redBp: redBp || blueBp,
    rng: makeRng(seed),
    stage: [], bodies: [], joints: [], bots: [], ball: null, target: null,
    t: 0, maxT: mode === 0 ? 45 : 999, tick: 0,
    score: [0, 0], targetsHit: 0, ownGoals: 0,
    goalPause: 0, lastScorer: -1, result: null,
    events: [], stuckT: 0, ballTrail: [],
  };
  if (mode === 1) {
    m.stage = buildStadium(pitch);
    m.bodies = [...m.stage];
    const sx = 240 + m.rng() * 480;
    const b0 = spawnBot(m, blueBp, 0, sx);
    m.bots = [b0];
    m.bodies.push(...b0.bodies);
    m.joints.push(...b0.joints);
    spawnTarget(m);
  } else if (mode === 2) {
    m.stage = buildStadium(pitch);
    m.bodies = [...m.stage];
    const sx = 200 + m.rng() * 220;
    const b0 = spawnBot(m, blueBp, 0, sx);
    m.bots = [b0];
    m.bodies.push(...b0.bodies);
    m.joints.push(...b0.joints);
    m.ball = makeBall(480, 320, 0, 0);
    m.bodies.push(m.ball);
    respawnDrillBall(m, true);
  } else {
    resetKickoff(m);
  }
  return m;
}

export function applyActions(m, actA, actB) {
  const nSides = m.mode === 0 ? 2 : 1;
  for (let side = 0; side < nSides; side++) {
    const bot = m.bots[side];
    const act = side === 0 ? actA : actB;
    if (!act) continue;
    const sg = side === 0 ? 1 : -1;
    const nm = Math.min(bot.motorJoints.length, 12);
    for (let mi = 0; mi < nm; mi++) {
      const raw = clamp(act[mi] || 0, -1, 1);
      const prev = bot.prevAct[mi];
      const target = prev + 0.58 * (raw - prev);
      bot.prevAct[mi] = target;
      bot.motorJoints[mi].input = sg * target;
    }
  }
}

export function stepMatch(m) {
  m.events.length = 0;
  if (m.result) return;
  if (m.goalPause > 0) {
    m.goalPause -= 1 / HZ;
    if (m.goalPause <= 0) {
      if (m.mode === 0) resetKickoff(m);
      else if (m.mode === 2) respawnDrillBall(m, false);
    }
    return;
  }

  for (let s = 0; s < SUB; s++) {
    for (const b of m.bodies) {
      if (b.isStatic) continue;
      b.vy += (b.isBall ? 480 : GRAV) * DT;
      const drag = b.isBall ? 0.9990 : 0.9992;
      b.vx *= drag; b.vy *= drag; b.w *= b.isBall ? 0.996 : 0.997;
      b.grounded = false; b.ballTouch = false;
    }
    for (const j of m.joints) { j.jMot = 0; j.jLim = 0; }
    for (const b of m.bodies) if (!b.isStatic) computeBounds(b);

    const contacts = [];
    const nb = m.bodies.length;
    for (let i = 0; i < nb; i++) {
      const A = m.bodies[i];
      for (let j = i + 1; j < nb; j++) {
        const B = m.bodies[j];
        if (A.isStatic && B.isStatic) continue;
        if (A.treeId > 0 && A.treeId === B.treeId) continue;
        if (A.maxX < B.minX || A.minX > B.maxX || A.maxY < B.minY || A.minY > B.maxY) continue;
        if (A.isCircle && !B.isCircle) { const c = circlePolyContact(A, B); if (c) contacts.push(c); }
        else if (!A.isCircle && B.isCircle) { const c = circlePolyContact(B, A); if (c) contacts.push(c); }
        else if (!A.isCircle && !B.isCircle) { const cs = satPolyPoly(A, B); if (cs) contacts.push(...cs); }
      }
    }
    for (const ct of contacts) prepContact(ct);
    for (let it = 0; it < ITER; it++) {
      for (const ct of contacts) solveContactVel(ct);
      for (const j of m.joints) solveJointVel(j);
    }
    const touchSide = [false, false];
    for (const ct of contacts) {
      if (ct.jn <= 0) continue;
      if (ct.A.isStatic && !ct.B.isStatic) ct.B.grounded = true;
      if (ct.B.isStatic && !ct.A.isStatic) ct.A.grounded = true;
      if (ct.A.isBall && ct.B.side >= 0) {
        ct.B.ballTouch = true;
        touchSide[ct.B.side] = true;
        if (ct.jn > 80) m.events.push({ e: 'kick', x: ct.px, y: ct.py, mag: Math.min(1, ct.jn / 280), side: ct.B.side });
      } else if (ct.B.isBall && ct.A.side >= 0) {
        ct.A.ballTouch = true;
        touchSide[ct.A.side] = true;
        if (ct.jn > 80) m.events.push({ e: 'kick', x: ct.px, y: ct.py, mag: Math.min(1, ct.jn / 280), side: ct.A.side });
      }
    }
    if (m.mode === 0 && touchSide[0] && touchSide[1] && m.ball && m.ball.vy > -180) {
      const v0 = m.bots[0].core.vx, v1 = m.bots[1].core.vx;
      m.ball.vy = Math.min(m.ball.vy - 175, -235);
      m.ball.vx += clamp((v0 + v1) * 0.85, -180, 180);
    }
    for (const b of m.bodies) {
      if (b.isStatic) continue;
      const cap = b.isBall ? 780 : 580;
      const sp = Math.hypot(b.vx, b.vy);
      if (sp > cap) { const k = cap / sp; b.vx *= k; b.vy *= k; }
      b.w = clamp(b.w, -24, 24);
      b.x += b.vx * DT; b.y += b.vy * DT; b.a = wrap(b.a + b.w * DT);
    }
    for (let pi = 0; pi < POS_ITER; pi++) solvePositions(m, contacts);
    for (const b of m.bodies) if (!b.isStatic) computeBounds(b);
  }

  m.t += 1 / HZ;
  m.tick++;

  if (m.ball) {
    const sp = Math.hypot(m.ball.vx, m.ball.vy);
    m.ballTrail.push({ x: m.ball.x, y: m.ball.y, sp });
    if (m.ballTrail.length > 14) m.ballTrail.shift();
  }

  if (m.mode === 1 && m.target) {
    const c = m.bots[0].core;
    let touched = Math.hypot(m.target.x - c.x, m.target.y - c.y) < 44;
    if (!touched) {
      for (const b of m.bots[0].bodies) {
        if (Math.hypot(b.x - m.target.x, b.y - m.target.y) < 34) { touched = true; break; }
      }
    }
    if (touched) {
      m.targetsHit++;
      m.events.push({ e: 'target', x: m.target.x, y: m.target.y, n: m.targetsHit });
      spawnTarget(m);
    }
    return;
  }

  if (m.ball) {
    const bx = m.ball.x, by = m.ball.y;
    if (bx > GOAL_R_X + 6 && by > CROSSBAR_Y) {
      m.score[0]++;
      m.lastScorer = 0;
      m.events.push({ e: 'goal', side: 0, x: GOAL_R_X, y: by });
      m.ballTrail.length = 0;
      if (m.mode === 0 && m.score[0] >= 5) {
        m.result = { winner: 0, reason: `${m.bots[0].name} wins ${m.score[0]}-${m.score[1]}!`, t: m.t };
      } else {
        m.goalPause = 0.85;
      }
    } else if (bx < GOAL_L_X - 6 && by > CROSSBAR_Y) {
      if (m.mode === 2) {
        m.ownGoals++;
        m.events.push({ e: 'own_goal', side: 0, x: GOAL_L_X, y: by });
        m.ballTrail.length = 0;
        m.goalPause = 0.65;
      } else {
        m.score[1]++;
        m.lastScorer = 1;
        m.events.push({ e: 'goal', side: 1, x: GOAL_L_X, y: by });
        m.ballTrail.length = 0;
        if (m.score[1] >= 5) {
          m.result = { winner: 1, reason: `${m.bots[1].name} wins ${m.score[1]}-${m.score[0]}!`, t: m.t };
        } else {
          m.goalPause = 0.85;
        }
      }
    } else {
      const bsp = Math.hypot(m.ball.vx, m.ball.vy);
      if (bsp < 10 && (bx < GOAL_L_X + 20 || bx > GOAL_R_X - 20)) {
        m.stuckT += 1 / HZ;
        if (m.stuckT > 2.2) {
          m.ball.vx += bx < W * 0.5 ? 120 : -120;
          m.ball.vy -= 100;
          m.stuckT = 0;
        }
      } else {
        m.stuckT = 0;
      }
    }
  }

  if (m.mode === 0 && m.t >= m.maxT && !m.result) {
    const w = m.score[0] > m.score[1] ? 0 : m.score[1] > m.score[0] ? 1 : -1;
    m.result = {
      winner: w,
      reason: w >= 0 ? `Full time ${m.score[0]}-${m.score[1]}` : `Full-time draw ${m.score[0]}-${m.score[1]}`,
      t: m.t,
    };
  }
}
