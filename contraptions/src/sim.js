// BattleBench Contraptions — 2D Articulated Rigid-Body Physics Core.
// Pure, deterministic, seeded, zero dependencies.
// Units: pixels (1 m ≈ 20 px), y points downward, angles in radians (0 = +x, -PI/2 = up).
// Built on 6 pure mechanical primitives:
//   Rigid shapes (core, beam, block, wedge, wheel) + 3 active joints (hinge, piston, spring) + Clamp/Gripper.
// Zero HP bars. Win only by Ring-out (Core into goo) or 8s Immobilization Count-out.
//
// Solver architecture (Box2D-style split-impulse):
//   - Substepped 240 Hz (4 substeps/frame) with 12 Sequential Impulse velocity iterations
//   - Accumulated impulse clamping on contacts, friction, motors, and joint limits
//   - Separate positional projection (NGS) after integration -> ZERO Baumgarte energy explosions
//   - Clipped SAT manifold contact points -> clean torque lever arms when beams cross
//   - Local shock-propagated joint stress & mechanical-fuse snapping -> dramatic single-limb breaks, never confetti

export const W = 800, H = 450, HZ = 60, SUBSTEPS = 4, DT = 1 / (HZ * SUBSTEPS), GRAV = 420;
export const DECIDE_EVERY = 3; // 20 Hz control decisions for responsive raw-force swings & walks
export const MAX_PARTS = 24, MAX_WEIGHT = 260;
const TAU = Math.PI * 2;
const ITER = 16;     // sequential impulse velocity iterations per substep
const POS_ITER = 8;  // direct positional projection iterations (crisp, non-floppy joints!)

export function wrap(a) { while (a > Math.PI) a -= TAU; while (a < -Math.PI) a += TAU; return a; }
export const clamp = (v, lo, hi) => v < lo ? lo : v > hi ? hi : v;

export function rng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6D2B79F5) >>> 0; let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Materials: real physical trade-offs (density, tactile grip, bounce, joint strength)
export const MATERIALS = {
  wood:   { density: 0.0085, mu: 0.78, e: 0.12, strength: 1.0,  label: 'Cardboard & Popsicle Wood' },
  iron:   { density: 0.0250, mu: 0.65, e: 0.08, strength: 1.75, label: 'Duct-Taped Iron Weight' },
  rubber: { density: 0.0115, mu: 2.60, e: 0.28, strength: 0.95, label: 'Grippy Rubber Pad' },
};

// Joint specs — sturdy bolted/taped contraption joints + smooth pose-tracking muscle servos
export const JOINT_TYPES = {
  fixed:  { breakF: 90000, breakT: 1850000, controllable: false },
  hinge:  { breakF: 80000, breakT: 1650000, controllable: true, maxTorque: 210000, maxSpeed: 9.0 },
  piston: { breakF: 90000, breakT: 1850000, controllable: true, maxForce: 24000, maxSpeed: 155 },
  spring: { breakF: 80000, breakT: 1650000, controllable: true, maxTorque: 205000, maxSpeed: 13.5, k: 155000, damp: 6500 },
  servo:  { breakF: 95000, breakT: 1950000, controllable: true, maxTorque: 260000, maxSpeed: 9.0 },
};

export const STAGE_TIERS = [
  { id: 0, name: 'Tier 0 · Sumo Table', desc: 'Clean flat cardboard tabletop over rising goo — ideal for learning locomotion and combat.' },
  { id: 1, name: 'Tier 1 · Rolling Ridge', desc: 'Gentle slopes and a shallow central hill.' },
  { id: 2, name: 'Tier 2 · Stepped Arena', desc: 'Low terraced steps and elevated center platform.' },
  { id: 3, name: 'Tier 3 · Boulder Yard', desc: 'Sloped stage scattered with loose papier-mache boulders to climb over, shove, or fling.' },
  { id: 4, name: 'Tier 4 · Seesaw Bridge', desc: 'A live pivoting cardboard seesaw balanced over the goo — tilts dynamically under every creature\'s weight!' },
  { id: 5, name: 'Tier 5 · Twin Islands', desc: 'Three stepping islands separated by narrow gaps over the goo — hop, bridge, or shove rivals into the middle pit!' },
  { id: 6, name: 'Tier 6 · Crater Bowl', desc: 'High banked amphitheater walls with a central pedestal — hard to knock out sideways until the rising goo forces a King-of-the-Hill brawl!' },
];

// ----- Build validation (Tree of parts attached via joints, generous weight cap, ZERO wheels!) -----
export function partMass(p) {
  const mat = MATERIALS[p.mat || 'wood'] || MATERIALS.wood;
  if (p.shape === 'core') return 14.0;
  if (p.shape === 'clamp') return 2.8;
  const w = clamp(p.w || 36, 10, 120), h = clamp(p.h || 10, 6, 48);
  const area = p.shape === 'wedge' ? w * h * 0.55 : w * h;
  return Math.max(1.2, area * mat.density);
}

export function validateBuild(b) {
  const errors = [];
  if (!b || !Array.isArray(b.parts) || b.parts.length === 0) return { ok: false, errors: ['no parts'], weight: 0 };
  if (b.parts.length > MAX_PARTS) errors.push(`too many parts (${b.parts.length} > ${MAX_PARTS})`);
  const byId = new Map();
  let cores = 0, weight = 0;
  for (const p of b.parts) {
    if (!p.id) { errors.push('part missing id'); continue; }
    if (byId.has(p.id)) errors.push('duplicate id ' + p.id);
    byId.set(p.id, p);
    if (!['core', 'beam', 'block', 'wedge', 'clamp'].includes(p.shape)) errors.push('unknown shape ' + p.shape);
    if (p.shape === 'core') cores++;
    else {
      if (!p.parent) errors.push(p.id + ' missing parent');
      if (!JOINT_TYPES[p.joint || 'fixed']) errors.push(p.id + ' unknown joint ' + p.joint);
    }
    weight += partMass(p);
  }
  if (cores !== 1) errors.push('needs exactly 1 core');
  if (weight > MAX_WEIGHT) errors.push(`weight ${weight.toFixed(1)} exceeds ${MAX_WEIGHT}`);
  if (cores === 1) {
    const core = b.parts.find(p => p.shape === 'core');
    for (const p of b.parts) {
      if (p === core) continue;
      const seen = new Set([p.id]); let cur = p;
      while (cur && cur !== core) {
        cur = byId.get(cur.parent);
        if (!cur) { errors.push(p.id + ' parent not found'); break; }
        if (seen.has(cur.id)) { errors.push(p.id + ' forms a cycle'); break; }
        seen.add(cur.id);
      }
    }
  }
  return { ok: errors.length === 0, errors, weight: +weight.toFixed(1), parts: b.parts.length };
}

// ----- Geometry helpers (convex polygons in world space, CW winding in y-down coords) -----
function localVerts(body) {
  if (body.shape === 'wedge') {
    const hw = body.hw, hh = body.hh, flip = body.flipX ? -1 : 1;
    if (flip > 0) return [[-hw, -hh], [hw, hh], [-hw, hh]];
    return [[hw, -hh], [hw, hh], [-hw, hh]];
  }
  const hw = body.hw, hh = body.hh;
  return [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]];
}

function worldVerts(b) {
  const c = Math.cos(b.a), s = Math.sin(b.a);
  return b.lv.map(([lx, ly]) => [b.x + lx * c - ly * s, b.y + lx * s + ly * c]);
}

function toWorld(b, lx, ly) {
  const c = Math.cos(b.a), s = Math.sin(b.a);
  return [b.x + lx * c - ly * s, b.y + lx * s + ly * c];
}

function computeBounds(b) {
  if (b.shape === 'circle' || b.shape === 'wheel') {
    b.minX = b.x - b.r; b.maxX = b.x + b.r; b.minY = b.y - b.r; b.maxY = b.y + b.r;
    return;
  }
  const vs = b.wv = worldVerts(b);
  let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
  for (let i = 0; i < vs.length; i++) {
    const x = vs[i][0], y = vs[i][1];
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  b.minX = x0; b.maxX = x1; b.minY = y0; b.maxY = y1;
}

// ----- Collision detection: Circle-Circle, Circle-Poly, Clipped SAT Poly-Poly -----
function collideCircleCircle(A, B) {
  const dx = B.x - A.x, dy = B.y - A.y, rSum = A.r + B.r, d2 = dx * dx + dy * dy;
  if (d2 >= rSum * rSum) return null;
  const d = Math.sqrt(d2);
  const nx = d > 1e-6 ? dx / d : 1, ny = d > 1e-6 ? dy / d : 0;
  return [{ nx, ny, depth: rSum - d, px: A.x + nx * A.r, py: A.y + ny * A.r }];
}

function collideCirclePoly(C, P, flipNorm) {
  const vs = P.wv, n = vs.length;
  let bestDist = -1e9, bestNx = 0, bestNy = 0, inside = true;
  let minEdgeD2 = 1e18, cPx = 0, cPy = 0;
  for (let i = 0; i < n; i++) {
    const a = vs[i], b = vs[(i + 1) % n];
    const ex = b[0] - a[0], ey = b[1] - a[1], len = Math.hypot(ex, ey) || 1;
    const nx = ey / len, ny = -ex / len;
    const dist = (C.x - a[0]) * nx + (C.y - a[1]) * ny;
    if (dist > C.r) return null;
    if (dist > 0) inside = false;
    if (dist > bestDist) { bestDist = dist; bestNx = nx; bestNy = ny; }
    const t = clamp(((C.x - a[0]) * ex + (C.y - a[1]) * ey) / (len * len), 0, 1);
    const qx = a[0] + ex * t, qy = a[1] + ey * t;
    const d2 = (C.x - qx) ** 2 + (C.y - qy) ** 2;
    if (d2 < minEdgeD2) { minEdgeD2 = d2; cPx = qx; cPy = qy; }
  }
  let nx, ny, depth, px, py;
  if (inside) {
    nx = -bestNx; ny = -bestNy; depth = C.r - bestDist; px = C.x + nx * C.r; py = C.y + ny * C.r;
  } else {
    const d = Math.sqrt(minEdgeD2);
    if (d >= C.r) return null;
    nx = d > 1e-6 ? (cPx - C.x) / d : -bestNx;
    ny = d > 1e-6 ? (cPy - C.y) / d : -bestNy;
    depth = C.r - d; px = cPx; py = cPy;
  }
  if (flipNorm) { nx = -nx; ny = -ny; }
  return [{ nx, ny, depth, px, py }];
}

function project(vs, ax, ay) {
  let lo = 1e18, hi = -1e18;
  for (let i = 0; i < vs.length; i++) {
    const p = vs[i][0] * ax + vs[i][1] * ay;
    if (p < lo) lo = p; if (p > hi) hi = p;
  }
  return [lo, hi];
}

// Clip a 2-point segment against half-plane (p · n <= offset)
function clipSegment(pts, nx, ny, offset) {
  if (pts.length < 2) return pts;
  const out = [];
  const d0 = pts[0][0] * nx + pts[0][1] * ny - offset;
  const d1 = pts[1][0] * nx + pts[1][1] * ny - offset;
  if (d0 <= 0) out.push(pts[0]);
  if (d1 <= 0) out.push(pts[1]);
  if ((d0 < 0 && d1 > 0) || (d0 > 0 && d1 < 0)) {
    const t = d0 / (d0 - d1);
    out.push([pts[0][0] + t * (pts[1][0] - pts[0][0]), pts[0][1] + t * (pts[1][1] - pts[0][1])]);
  }
  return out;
}

function collidePolyPoly(A, B) {
  const va = A.wv, vb = B.wv;
  let minOverlap = 1e18, bestNx = 0, bestNy = 0, refIsA = true;
  for (let i = 0; i < va.length; i++) {
    const p1 = va[i], p2 = va[(i + 1) % va.length];
    const ex = p2[0] - p1[0], ey = p2[1] - p1[1], l = Math.hypot(ex, ey) || 1;
    const ax = ey / l, ay = -ex / l;
    const [a0, a1] = project(va, ax, ay), [b0, b1] = project(vb, ax, ay);
    const ov = Math.min(a1, b1) - Math.max(a0, b0);
    if (ov <= 0) return null;
    if (ov < minOverlap) { minOverlap = ov; bestNx = ax; bestNy = ay; refIsA = true; }
  }
  for (let i = 0; i < vb.length; i++) {
    const p1 = vb[i], p2 = vb[(i + 1) % vb.length];
    const ex = p2[0] - p1[0], ey = p2[1] - p1[1], l = Math.hypot(ex, ey) || 1;
    const ax = ey / l, ay = -ex / l;
    const [a0, a1] = project(va, ax, ay), [b0, b1] = project(vb, ax, ay);
    const ov = Math.min(a1, b1) - Math.max(a0, b0);
    if (ov <= 0) return null;
    if (ov < minOverlap) { minOverlap = ov; bestNx = ax; bestNy = ay; refIsA = false; }
  }

  // Always orient collision normal (nx, ny) from A -> B
  let nx = bestNx, ny = bestNy;
  if ((B.x - A.x) * nx + (B.y - A.y) * ny < 0) { nx = -nx; ny = -ny; }

  // Outward normal of the reference face points toward the incident polygon
  const refV = refIsA ? va : vb, incV = refIsA ? vb : va;
  const rnx = refIsA ? nx : -nx, rny = refIsA ? ny : -ny;

  // Pick the edge on refV whose outward normal best aligns with (rnx, rny) (never the back face!)
  let refIdx = 0, maxDot = -1e9;
  for (let i = 0; i < refV.length; i++) {
    const p1 = refV[i], p2 = refV[(i + 1) % refV.length];
    const ex = p2[0] - p1[0], ey = p2[1] - p1[1], l = Math.hypot(ex, ey) || 1;
    const dot = (ey / l) * rnx + (-ex / l) * rny;
    if (dot > maxDot) { maxDot = dot; refIdx = i; }
  }
  const r1 = refV[refIdx], r2 = refV[(refIdx + 1) % refV.length];
  let rx = r2[0] - r1[0], ry = r2[1] - r1[1];
  const rLen = Math.hypot(rx, ry) || 1;
  rx /= rLen; ry /= rLen;

  // Find most anti-parallel edge on incident polygon
  let incIdx = 0, minDot = 1e9;
  for (let i = 0; i < incV.length; i++) {
    const q1 = incV[i], q2 = incV[(i + 1) % incV.length];
    const qx = q2[0] - q1[0], qy = q2[1] - q1[1], ql = Math.hypot(qx, qy) || 1;
    const qnx = qy / ql, qny = -qx / ql;
    const dot = qnx * rnx + qny * rny;
    if (dot < minDot) { minDot = dot; incIdx = i; }
  }
  let seg = [incV[incIdx], incV[(incIdx + 1) % incV.length]];

  // Clip incident edge against reference face side planes
  const side1 = r1[0] * rx + r1[1] * ry;
  const side2 = r2[0] * rx + r2[1] * ry;
  seg = clipSegment(seg, -rx, -ry, -side1);
  seg = clipSegment(seg, rx, ry, side2);
  if (!seg.length) return null;

  // Keep points behind reference face plane
  const refOffset = r1[0] * rnx + r1[1] * rny;
  const out = [];
  for (const p of seg) {
    const sep = (p[0] * rnx + p[1] * rny) - refOffset;
    if (sep <= 0.35) out.push({ nx, ny, depth: Math.max(0.01, -sep), px: p[0], py: p[1] });
  }
  if (!out.length) {
    const m = seg.length === 2 ? [(seg[0][0] + seg[1][0]) * 0.5, (seg[0][1] + seg[1][1]) * 0.5] : seg[0];
    out.push({ nx, ny, depth: minOverlap, px: m[0], py: m[1] });
  }
  return out;
}

function detectCollision(A, B) {
  if (A.maxX < B.minX || B.maxX < A.minX || A.maxY < B.minY || B.maxY < A.minY) return null;
  const cA = A.shape === 'circle' || A.shape === 'wheel';
  const cB = B.shape === 'circle' || B.shape === 'wheel';
  if (cA && cB) return collideCircleCircle(A, B);
  if (cA && !cB) return collideCirclePoly(A, B, false);
  if (!cA && cB) return collideCirclePoly(B, A, true);
  return collidePolyPoly(A, B);
}

// ----- Stage Builder (Curriculum Tiers 0..3) -----
function makeStaticBox(x, y, w, h, a = 0, label = 'stage') {
  const b = {
    id: label, static: true, shape: 'block', mat: 'wood', x, y, vx: 0, vy: 0, a, w: 0,
    m: 0, invM: 0, I: 0, invI: 0, hw: w / 2, hh: h / 2, r: 0, mu: 1.25, e: 0.10,
    side: -1, treeId: -1, flipX: false, impactHeat: 0,
  };
  b.lv = localVerts(b);
  computeBounds(b);
  return b;
}

function makeBoulder(x, y, r = 13, id = 'boulder') {
  const m = Math.PI * r * r * 0.022;
  const b = {
    id, static: false, shape: 'circle', mat: 'iron', kind: 'boulder', x, y, vx: 0, vy: 0, a: 0, w: 0,
    m, invM: 1 / m, I: 0.5 * m * r * r, invI: 1 / (0.5 * m * r * r), hw: r, hh: r, r, mu: 0.65, e: 0.22,
    side: -1, treeId: -2, impactHeat: 0,
  };
  computeBounds(b);
  return b;
}

function buildStage(f, tier) {
  f.tier = tier;
  f.stage = [];
  f.spawnX = [250, W - 250];
  f.stageEdges = [95, W - 95];
  if (tier === 0) {
    f.stage.push(makeStaticBox(W / 2, 348, 610, 56, 0, 'table'));
    f.stageEdges = [W / 2 - 305, W / 2 + 305];
    f.spawnX = [255, W - 255];
  } else if (tier === 1) {
    f.stage.push(makeStaticBox(W / 2, 355, 620, 50, 0, 'base'));
    f.stage.push(makeStaticBox(W / 2 - 75, 326, 170, 22, -0.14, 'slopeL'));
    f.stage.push(makeStaticBox(W / 2 + 75, 326, 170, 22, 0.14, 'slopeR'));
    f.stageEdges = [W / 2 - 310, W / 2 + 310];
    f.spawnX = [220, W - 220];
  } else if (tier === 2) {
    f.stage.push(makeStaticBox(W / 2, 360, 630, 44, 0, 'base'));
    f.stage.push(makeStaticBox(W / 2, 330, 380, 26, 0, 'step1'));
    f.stage.push(makeStaticBox(W / 2, 304, 170, 26, 0, 'step2'));
    f.stage.push(makeStaticBox(W / 2 - 220, 336, 75, 14, -0.26, 'rampL'));
    f.stage.push(makeStaticBox(W / 2 + 220, 336, 75, 14, 0.26, 'rampR'));
    f.stageEdges = [W / 2 - 315, W / 2 + 315];
    f.spawnX = [175, W - 175];
  } else if (tier === 3) {
    f.stage.push(makeStaticBox(W / 2, 354, 620, 50, 0, 'base'));
    f.stage.push(makeStaticBox(W / 2 - 245, 330, 140, 20, 0.12, 'lipL'));
    f.stage.push(makeStaticBox(W / 2 + 245, 330, 140, 20, -0.12, 'lipR'));
    f.stageEdges = [W / 2 - 310, W / 2 + 310];
    f.spawnX = [235, W - 235];
    f.bodies.push(makeBoulder(W / 2, 305, 13, 'boulder_mid'));
    f.bodies.push(makeBoulder(W / 2 - 72, 308, 10, 'boulder_L'));
    f.bodies.push(makeBoulder(W / 2 + 72, 308, 10, 'boulder_R'));
  } else if (tier === 4) {
    // Tier 4: Live Pivoting Seesaw Bridge balanced on a central brass brad right over the goo!
    const fulcrum = makeStaticBox(W / 2, 374, 46, 54, 0, 'fulcrum');
    f.stage.push(fulcrum);
    const pw = 540, ph = 22, m = 155;
    const I = m * (pw * pw + ph * ph) / 12;
    const plank = {
      id: 'seesaw', static: false, shape: 'block', mat: 'wood', kind: 'plank',
      x: W / 2, y: 332, vx: 0, vy: 0, a: 0, w: 0,
      m, invM: 1 / m, I, invI: 1 / I, hw: pw / 2, hh: ph / 2, r: 0, mu: 1.30, e: 0.08,
      side: -1, treeId: -3, flipX: false, impactHeat: 0,
    };
    plank.lv = localVerts(plank);
    computeBounds(plank);
    f.bodies.push(plank);
    f.joints.push({
      id: 'seesaw_pin', type: 'spring', A: fulcrum, B: plank, side: -1,
      ax: 0, ay: -42, bx: 0, by: 0, refAngle: 0, restAngle: 0,
      minA: -0.28, maxA: 0.28, k: 680000, damp: 160000,
      maxTorque: 0, maxForce: 0, maxSpeed: 0,
      breakF: 1e12, breakT: 1e12, wear: 0, stress: 0, broken: false, input: 0,
      sumJx: 0, sumJy: 0, sumJt: 0, jMot: 0, jLim: 0,
    });
    f.stageEdges = [W / 2 - 268, W / 2 + 268];
    f.spawnX = [255, W - 255];
  } else if (tier === 5) {
    // Tier 5: Twin Islands with a stepping center island & narrow pit gaps over the goo!
    f.stage.push(makeStaticBox(215, 344, 224, 46, 0, 'islandL'));
    f.stage.push(makeStaticBox(W - 215, 344, 224, 46, 0, 'islandR'));
    f.stage.push(makeStaticBox(W / 2, 340, 86, 36, 0, 'islandMid'));
    f.stageEdges = [103, W - 103];
    f.spawnX = [220, W - 220];
    f.bodies.push(makeBoulder(W / 2, 306, 12, 'boulder_mid'));
  } else {
    // Tier 6: Crater Bowl — tall banked walls + elevated King-of-the-Hill pedestal!
    f.stage.push(makeStaticBox(W / 2, 366, 620, 40, 0, 'floor'));
    f.stage.push(makeStaticBox(W / 2 - 275, 314, 150, 24, 0.56, 'wallL'));
    f.stage.push(makeStaticBox(W / 2 + 275, 314, 150, 24, -0.56, 'wallR'));
    f.stage.push(makeStaticBox(W / 2, 340, 144, 22, 0, 'dais'));
    f.stage.push(makeStaticBox(W / 2 - 102, 344, 82, 14, -0.15, 'daisL'));
    f.stage.push(makeStaticBox(W / 2 + 102, 344, 82, 14, 0.15, 'daisR'));
    f.stageEdges = [110, W - 110];
    f.spawnX = [230, W - 230];
    f.bodies.push(makeBoulder(W / 2 - 36, 314, 11, 'boulder_L'));
    f.bodies.push(makeBoulder(W / 2 + 36, 314, 11, 'boulder_R'));
  }
}

function stageTopY(f, x) {
  let best = 322;
  for (const s of f.stage) {
    if (x >= s.minX && x <= s.maxX && s.minY < best) best = s.minY;
  }
  for (const b of f.bodies) {
    if (b.kind === 'plank' && x >= b.minX && x <= b.maxX && b.minY < best) best = b.minY;
  }
  return best;
}

// ----- Assemble a bot's tree of articulated bodies & joints -----
function spawnBot(f, build, side) {
  const sg = side === 0 ? 1 : -1;
  const byId = new Map();
  const bodies = [], joints = [], clamps = [];
  const baseTreeId = side + 1;

  const coreDef = build.parts.find(p => p.shape === 'core');
  const ordered = [coreDef];
  const added = new Set([coreDef.id]);
  while (ordered.length < build.parts.length) {
    let progressed = false;
    for (const p of build.parts) {
      if (!added.has(p.id) && added.has(p.parent)) { ordered.push(p); added.add(p.id); progressed = true; }
    }
    if (!progressed) break;
  }

  for (const def of ordered) {
    const matName = def.mat || (def.shape === 'wheel' ? 'rubber' : 'wood');
    const mat = MATERIALS[matName] || MATERIALS.wood;
    const m = partMass(def);
    let shape = def.shape, hw = 16, hh = 16, r = 0, I = 1;
    if (shape === 'core') { hw = 16; hh = 16; I = m * (hw * hw * 4 + hh * hh * 4) / 12; }
    else if (shape === 'wheel') { r = clamp(def.r || 14, 8, 28); hw = r; hh = r; I = 0.5 * m * r * r; }
    else if (shape === 'clamp') { hw = 11; hh = 8; I = m * (hw * hw * 4 + hh * hh * 4) / 12; }
    else { hw = clamp(def.w || 36, 10, 120) / 2; hh = clamp(def.h || 10, 6, 48) / 2; I = m * (hw * hw * 4 + hh * hh * 4) / 12; }

    const body = {
      id: def.id, partId: def.id, static: false, shape, mat: matName,
      x: 0, y: 0, vx: 0, vy: 0, a: 0, w: 0, m, invM: 1 / m, I: Math.max(I, 60), invI: 1 / Math.max(I, 60),
      hw, hh, r, mu: mat.mu, e: mat.e, side, treeId: baseTreeId, flipX: side === 1,
      def, alive: true, detached: false, clampedJoint: null, clampOn: false,
      impactHeat: 0, impactPeak: 0,
    };
    if (shape !== 'wheel' && shape !== 'circle') body.lv = localVerts(body);

    if (def === coreDef) {
      body.x = 0; body.y = 0; body.a = 0;
    } else {
      const parent = byId.get(def.parent);
      const pax = sg * (def.ax || 0), pay = def.ay || 0;
      const bax = sg * (def.bx || 0), bay = def.by || 0;
      const relAng = sg * ((def.angle || 0) * Math.PI / 180);
      body.a = wrap(parent.a + relAng);
      const [wax, way] = toWorld(parent, pax, pay);
      const c = Math.cos(body.a), s = Math.sin(body.a);
      body.x = wax - (bax * c - bay * s);
      body.y = way - (bax * s + bay * c);

      const jType = def.joint || 'fixed';
      const jSpec = JOINT_TYPES[jType];
      const strMult = Math.min(MATERIALS[parent.mat].strength, mat.strength) * (def.strength || 1.0);
      const j = {
        id: def.id, type: jType, A: parent, B: body, side,
        ax: pax, ay: pay, bx: bax, by: bay,
        refAngle: relAng,
        axisX: sg * Math.cos((def.axis || 0) * Math.PI / 180),
        axisY: Math.sin((def.axis || 0) * Math.PI / 180),
        minA: def.minA != null ? (sg > 0 ? def.minA : -def.maxA) * Math.PI / 180 : null,
        maxA: def.maxA != null ? (sg > 0 ? def.maxA : -def.minA) * Math.PI / 180 : null,
        minLen: def.minLen ?? -24, maxLen: def.maxLen ?? 28,
        restAngle: relAng + sg * ((def.restOffset || 0) * Math.PI / 180),
        k: def.k || jSpec.k || 0, damp: def.damp || jSpec.damp || 0,
        maxTorque: (def.torque || 1) * (jSpec.maxTorque || 0),
        maxForce: (def.force || 1) * (jSpec.maxForce || 0),
        maxSpeed: (def.speed || 1) * (jSpec.maxSpeed || 10),
        breakF: jSpec.breakF * strMult,
        breakT: jSpec.breakT * strMult,
        wear: 0, stress: 0, broken: false, input: 0,
        sumJx: 0, sumJy: 0, sumJt: 0, jMot: 0, jLim: 0,
      };
      joints.push(j);
      body.parentJoint = j;
    }
    byId.set(def.id, body);
    bodies.push(body);
    if (shape === 'clamp') clamps.push(body);
  }

  let lowY = -1e9;
  for (const b of bodies) { computeBounds(b); lowY = Math.max(lowY, b.maxY); }
  const sx = f.spawnX[side];
  const groundY = stageTopY(f, sx);
  const dy = groundY - lowY - 2;
  for (const b of bodies) { b.x += sx; b.y += dy; computeBounds(b); f.bodies.push(b); }
  for (const j of joints) f.joints.push(j);

  for (const cl of clamps) {
    if (cl.def.carry === 'boulder') {
      const [cx, cy] = toWorld(cl, sg * 12, 0);
      const bld = makeBoulder(cx, cy, 11, cl.id + '_ammo');
      f.bodies.push(bld);
      const grabJ = makeClampJoint(cl, bld);
      cl.clampedJoint = grabJ;
      cl.clampOn = true;
      f.joints.push(grabJ);
    }
  }

  const core = bodies[0];
  return {
    side, name: build.name || ('Bot ' + side), style: build.style || '', idea: build.idea || '',
    build, core, bodies, joints, clamps, byId,
    initMass: bodies.reduce((s, b) => s + b.m, 0),
    alive: true, cause: '', act: {}, mem: {},
    stillT: 0, anchorX: core.x, anchorY: core.y,
    hitT: -9, lastSnapT: -9,
  };
}

function makeClampJoint(cl, target) {
  const c = Math.cos(-target.a), s = Math.sin(-target.a);
  const dx = cl.x - target.x, dy = cl.y - target.y;
  const bx = dx * c - dy * s, by = dx * s + dy * c;
  return {
    id: cl.id + '_grab', type: 'clamp', A: cl, B: target, side: cl.side,
    ax: 0, ay: 0, bx, by, refAngle: wrap(target.a - cl.a),
    breakF: 48000, breakT: 1400000, wear: 0, stress: 0, broken: false, input: 0,
    sumJx: 0, sumJy: 0, sumJt: 0, jMot: 0, jLim: 0,
  };
}

function updateDetached(f, bot) {
  const reach = new Set([bot.core]);
  let changed = true;
  while (changed) {
    changed = false;
    for (const j of bot.joints) {
      if (j.broken) continue;
      if (reach.has(j.A) && !reach.has(j.B)) { reach.add(j.B); changed = true; }
      else if (reach.has(j.B) && !reach.has(j.A)) { reach.add(j.A); changed = true; }
    }
  }
  for (const b of bot.bodies) {
    if (!reach.has(b) && !b.detached) {
      b.detached = true;
      b.treeId = -(100 + f.nextDebrisId++);
      if (b.clampedJoint && !b.clampedJoint.broken) { b.clampedJoint.broken = true; b.clampedJoint = null; }
    }
  }
}

// ----- Box2D-Style Split-Impulse Velocity & Position Solvers -----
function applyImpulse(B, jx, jy, rx, ry) {
  if (B.invM === 0) return;
  B.vx += jx * B.invM; B.vy += jy * B.invM; B.w += (rx * jy - ry * jx) * B.invI;
}

function prepContact(A, B, ct, f) {
  const { nx, ny, px, py } = ct;
  const raX = px - A.x, raY = py - A.y, rbX = px - B.x, rbY = py - B.y;
  const rvx = (B.vx - B.w * rbY) - (A.vx - A.w * raY);
  const rvy = (B.vy + B.w * rbX) - (A.vy + A.w * raX);
  const vn0 = rvx * nx + rvy * ny;
  const rnA = raX * ny - raY * nx, rnB = rbX * ny - rbY * nx;
  const tx = -ny, ty = nx;
  const rtA = raX * ty - raY * tx, rtB = rbX * ty - rbY * tx;
  ct.raX = raX; ct.raY = raY; ct.rbX = rbX; ct.rbY = rbY;
  ct.kN = A.invM + B.invM + rnA * rnA * A.invI + rnB * rnB * B.invI;
  ct.kT = A.invM + B.invM + rtA * rtA * A.invI + rtB * rtB * B.invI;
  ct.mu = Math.sqrt(A.mu * B.mu);
  // Restitution bias computed ONCE (no Baumgarte velocity explosion!)
  ct.bias = vn0 < -65 ? -Math.min(A.e, B.e) * vn0 : 0;
  ct.jn = 0; ct.jt = 0; ct.vn0 = vn0;

  if (vn0 < -55 && A.side !== B.side) {
    const enemyHit = !A.static && !B.static;
    const hardSlam = vn0 < -150;
    if (enemyHit || hardSlam) {
      if (A.side >= 0) f.bots[A.side].hitT = f.t;
      if (B.side >= 0) f.bots[B.side].hitT = f.t;
      if (vn0 < -90 && f.sparkCd <= 0) {
        f.sparkCd = 0.06;
        f.events.push({ e: 'spark', x: px, y: py, mag: Math.min(1, -vn0 / 260) });
      }
    }
  }
}

function solveContactVel(A, B, ct) {
  if (ct.kN <= 1e-12) return;
  const { nx, ny, raX, raY, rbX, rbY } = ct;
  const rvx = (B.vx - B.w * rbY) - (A.vx - A.w * raY);
  const rvy = (B.vy + B.w * rbX) - (A.vy + A.w * raX);
  const vn = rvx * nx + rvy * ny;
  let djn = (-vn + ct.bias) / ct.kN;
  const oldJn = ct.jn;
  ct.jn = Math.max(0, oldJn + djn);
  djn = ct.jn - oldJn;
  if (djn !== 0) {
    applyImpulse(A, -djn * nx, -djn * ny, raX, raY);
    applyImpulse(B, djn * nx, djn * ny, rbX, rbY);
  }
  if (ct.kT <= 1e-12) return;
  const tx = -ny, ty = nx;
  const rvx2 = (B.vx - B.w * rbY) - (A.vx - A.w * raY);
  const rvy2 = (B.vy + B.w * rbX) - (A.vy + A.w * raX);
  const vt = rvx2 * tx + rvy2 * ty;
  let djt = -vt / ct.kT;
  const staticGrip = Math.abs(vt) < 28 ? 1.35 : 1.0;
  const maxF = ct.mu * staticGrip * ct.jn;
  const oldJt = ct.jt;
  ct.jt = clamp(oldJt + djt, -maxF, maxF);
  djt = ct.jt - oldJt;
  if (djt !== 0) {
    applyImpulse(A, -djt * tx, -djt * ty, raX, raY);
    applyImpulse(B, djt * tx, djt * ty, rbX, rbY);
  }
}

function solveJointVel(j) {
  if (j.broken) return;
  const A = j.A, B = j.B;
  const [pax, pay] = toWorld(A, j.ax, j.ay);
  const [pbx, pby] = toWorld(B, j.bx, j.by);
  const raX = pax - A.x, raY = pay - A.y, rbX = pbx - B.x, rbY = pby - B.y;

  if (j.type === 'piston') {
    const ca = Math.cos(A.a), sa = Math.sin(A.a);
    const ux = j.axisX * ca - j.axisY * sa, uy = j.axisX * sa + j.axisY * ca;
    const px = -uy, py = ux;
    const dx = pbx - pax, dy = pby - pay;
    const axPos = dx * ux + dy * uy;
    const rvx = (B.vx - B.w * rbY) - (A.vx - A.w * raY);
    const rvy = (B.vy + B.w * rbX) - (A.vy + A.w * raX);

    // 1. Perpendicular rail lock (pure velocity + tiny capped bias)
    const rpA = raX * py - raY * px, rpB = rbX * py - rbY * px;
    const kP = A.invM + B.invM + rpA * rpA * A.invI + rpB * rpB * B.invI;
    if (kP > 1e-12) {
      const vp = rvx * px + rvy * py;
      const perpErr = dx * px + dy * py;
      const bias = clamp(0.06 * perpErr / DT, -25, 25);
      const jp = -(vp + bias) / kP;
      applyImpulse(A, -jp * px, -jp * py, raX, raY);
      applyImpulse(B, jp * px, jp * py, rbX, rbY);
      j.sumJx += jp * px; j.sumJy += jp * py;
    }

    // 2. Integrated axial motor (solved INSIDE SI loop -> smooth, grounded push!)
    const ruA = raX * uy - raY * ux, ruB = rbX * uy - rbY * ux;
    const kU = A.invM + B.invM + ruA * ruA * A.invI + ruB * ruB * B.invI;
    if (kU > 1e-12) {
      const u = clamp(j.input || 0, -1, 1);
      if (u !== 0 && !A.detached && !B.detached) {
        const rvxM = (B.vx - B.w * rbY) - (A.vx - A.w * raY);
        const rvyM = (B.vy + B.w * rbX) - (A.vy + A.w * raX);
        const vu = rvxM * ux + rvyM * uy;
        const targetV = u * j.maxSpeed;
        const maxImp = Math.abs(u) * j.maxForce * DT;
        const old = j.jMot;
        j.jMot = clamp(old + (targetV - vu) / kU, -maxImp, maxImp);
        const djm = j.jMot - old;
        applyImpulse(A, -djm * ux, -djm * uy, raX, raY);
        applyImpulse(B, djm * ux, djm * uy, rbX, rbY);
      }

      // 3. Axial travel limits (accumulated impulse -> zero bounce explosion)
      if (axPos < j.minLen || axPos > j.maxLen) {
        const rvx2 = (B.vx - B.w * rbY) - (A.vx - A.w * raY);
        const rvy2 = (B.vy + B.w * rbX) - (A.vy + A.w * raX);
        const vu = rvx2 * ux + rvy2 * uy;
        const dju = -vu / kU;
        const old = j.jLim;
        j.jLim = axPos < j.minLen ? Math.max(0, old + dju) : Math.min(0, old + dju);
        const apply = j.jLim - old;
        if (apply !== 0) {
          applyImpulse(A, -apply * ux, -apply * uy, raX, raY);
          applyImpulse(B, apply * ux, apply * uy, rbX, rbY);
          j.sumJx += apply * ux; j.sumJy += apply * uy;
        }
      }
    }

    // 4. Angular lock along piston rail
    const kAng = A.invI + B.invI;
    if (kAng > 1e-12) {
      const aErr = wrap((B.a - A.a) - j.refAngle);
      const aBias = clamp(0.06 * aErr / DT, -1.2, 1.2);
      const jAng = -((B.w - A.w) + aBias) / kAng;
      A.w -= jAng * A.invI; B.w += jAng * B.invI;
      j.sumJt += jAng;
    }
    return;
  }

  // Point-to-point anchor constraint (fixed, hinge, spring, clamp)
  const k11 = A.invM + B.invM + raY * raY * A.invI + rbY * rbY * B.invI;
  const k22 = A.invM + B.invM + raX * raX * A.invI + rbX * rbX * B.invI;
  const k12 = -raX * raY * A.invI - rbX * rbY * B.invI;
  const det = k11 * k22 - k12 * k12;
  if (det > 1e-12) {
    const rvx = (B.vx - B.w * rbY) - (A.vx - A.w * raY);
    const rvy = (B.vy + B.w * rbX) - (A.vy + A.w * raX);
    // Tiny velocity bias only (position correction does the heavy lifting with zero fake energy!)
    const cap = j.type === 'clamp' ? 18 : 26;
    const ex = clamp((pbx - pax) * 0.06 / DT, -cap, cap);
    const ey = clamp((pby - pay) * 0.06 / DT, -cap, cap);
    const bx_ = -(rvx + ex), by_ = -(rvy + ey);
    let jx = (k22 * bx_ - k12 * by_) / det;
    let jy = (-k12 * bx_ + k11 * by_) / det;
    // Clamp grip has finite holding strength so it feels physical, never an infinite-force bomb
    if (j.type === 'clamp') {
      const lim = 55000 * DT;
      const mag = Math.hypot(jx, jy);
      if (mag > lim) { jx *= lim / mag; jy *= lim / mag; }
    }
    applyImpulse(A, -jx, -jy, raX, raY);
    applyImpulse(B, jx, jy, rbX, rbY);
    j.sumJx += jx; j.sumJy += jy;
  }

  // Angular constraint + integrated hinge/spring motor
  const kAng = A.invI + B.invI;
  if (kAng > 1e-12) {
    const rel = wrap((B.a - A.a) - j.refAngle);
    if (j.type === 'fixed' || j.type === 'clamp') {
      const aBias = clamp(0.06 * rel / DT, -1.2, 1.2);
      let jAng = -((B.w - A.w) + aBias) / kAng;
      if (j.type === 'clamp') jAng = clamp(jAng, -900000 * DT, 900000 * DT);
      A.w -= jAng * A.invI; B.w += jAng * B.invI;
      j.sumJt += jAng;
    } else {
      // Motorized hinge, spring, or smooth pose-tracking servo solved INSIDE SI loop!
      const u = clamp(j.input || 0, -1, 1);
      if (j.type === 'servo') {
        if (!A.detached && !B.detached) {
          const lo = j.minA != null ? j.minA : -Math.PI * 0.5;
          const hi = j.maxA != null ? j.maxA : Math.PI * 0.5;
          const targetA = 0.5 * (lo + hi) + u * 0.5 * (hi - lo);
          const err = wrap(targetA - rel);
          const targetW = clamp(err * 14.0, -j.maxSpeed, j.maxSpeed);
          const maxImp = j.maxTorque * DT;
          const old = j.jMot;
          j.jMot = clamp(old + (targetW - (B.w - A.w)) / kAng, -maxImp, maxImp);
          const djm = j.jMot - old;
          A.w -= djm * A.invI; B.w += djm * B.invI;
        }
      } else if (!A.detached && !B.detached && u !== 0) {
        const targetW = u * j.maxSpeed;
        const maxImp = Math.abs(u) * j.maxTorque * DT;
        const old = j.jMot;
        j.jMot = clamp(old + (targetW - (B.w - A.w)) / kAng, -maxImp, maxImp);
        const djm = j.jMot - old;
        A.w -= djm * A.invI; B.w += djm * B.invI;
      }
      // Angular stops (accumulated impulse -> crisp clunk, no violent rebound)
      if (j.minA != null && j.maxA != null) {
        if (rel < j.minA) {
          const djl = -(B.w - A.w) / kAng;
          const old = j.jLim;
          j.jLim = Math.max(0, old + djl);
          const apply = j.jLim - old;
          if (apply !== 0) { A.w -= apply * A.invI; B.w += apply * B.invI; j.sumJt += apply; }
        } else if (rel > j.maxA) {
          const djl = -(B.w - A.w) / kAng;
          const old = j.jLim;
          j.jLim = Math.min(0, old + djl);
          const apply = j.jLim - old;
          if (apply !== 0) { A.w -= apply * A.invI; B.w += apply * B.invI; j.sumJt += apply; }
        }
      }
    }
  }
}

// Direct Positional Projection (adds ZERO kinetic energy — completely eliminates Baumgarte explosions!)
function solvePositions(f, contacts) {
  // 1. Separate overlapping contacts directly in position space
  for (let i = 0; i < contacts.length; i++) {
    const [A, B, ct] = contacts[i];
    const corr = Math.min(2.2, Math.max(0, ct.depth - 0.35) * 0.28);
    if (corr <= 0) continue;
    const invSum = A.invM + B.invM;
    if (invSum <= 1e-12) continue;
    const s = corr / invSum;
    A.x -= ct.nx * s * A.invM; A.y -= ct.ny * s * A.invM;
    B.x += ct.nx * s * B.invM; B.y += ct.ny * s * B.invM;
    // Refresh remaining depth approximately for next pos iter
    ct.depth = Math.max(0, ct.depth - corr);
  }

  // 2. Pull drifted joints tightly back together in position space
  for (let i = 0; i < f.joints.length; i++) {
    const j = f.joints[i];
    if (j.broken) continue;
    const A = j.A, B = j.B;
    const [pax, pay] = toWorld(A, j.ax, j.ay);
    const [pbx, pby] = toWorld(B, j.bx, j.by);
    const invSum = A.invM + B.invM;

    if (j.type === 'piston') {
      const ca = Math.cos(A.a), sa = Math.sin(A.a);
      const ux = j.axisX * ca - j.axisY * sa, uy = j.axisX * sa + j.axisY * ca;
      const px = -uy, py = ux;
      const dx = pbx - pax, dy = pby - pay;
      const perpErr = clamp(dx * px + dy * py, -4, 4) * 0.65;
      if (invSum > 1e-12) {
        const s = perpErr / invSum;
        A.x += px * s * A.invM; A.y += py * s * A.invM;
        B.x -= px * s * B.invM; B.y -= py * s * B.invM;
      }
      const axPos = dx * ux + dy * uy;
      let axErr = 0;
      if (axPos < j.minLen) axErr = axPos - j.minLen;
      else if (axPos > j.maxLen) axErr = axPos - j.maxLen;
      if (axErr !== 0 && invSum > 1e-12) {
        const s = clamp(axErr, -4, 4) * 0.6 / invSum;
        A.x += ux * s * A.invM; A.y += uy * s * A.invM;
        B.x -= ux * s * B.invM; B.y -= uy * s * B.invM;
      }
      const kAng = A.invI + B.invI;
      if (kAng > 1e-12) {
        const aErr = clamp(wrap((B.a - A.a) - j.refAngle), -0.25, 0.25) * 0.65;
        A.a = wrap(A.a + aErr * A.invI / kAng);
        B.a = wrap(B.a - aErr * B.invI / kAng);
      }
      continue;
    }

    const dx = clamp(pbx - pax, -6, 6) * (j.type === 'clamp' ? 0.35 : 0.78);
    const dy = clamp(pby - pay, -6, 6) * (j.type === 'clamp' ? 0.35 : 0.78);
    if (invSum > 1e-12) {
      const raX = pax - A.x, raY = pay - A.y, rbX = pbx - B.x, rbY = pby - B.y;
      const k11 = A.invM + B.invM + raY * raY * A.invI + rbY * rbY * B.invI;
      const k22 = A.invM + B.invM + raX * raX * A.invI + rbX * rbX * B.invI;
      const k12 = -raX * raY * A.invI - rbX * rbY * B.invI;
      const det = k11 * k22 - k12 * k12;
      if (det > 1e-12) {
        const lx = (k22 * dx - k12 * dy) / det;
        const ly = (-k12 * dx + k11 * dy) / det;
        A.x += lx * A.invM; A.y += ly * A.invM; A.a = wrap(A.a + (raX * ly - raY * lx) * A.invI);
        B.x -= lx * B.invM; B.y -= ly * B.invM; B.a = wrap(B.a - (rbX * ly - rbY * lx) * B.invI);
      }
    }
    const kAng = A.invI + B.invI;
    if (kAng > 1e-12) {
      const rel = wrap((B.a - A.a) - j.refAngle);
      if (j.type === 'fixed' || j.type === 'clamp') {
        const aErr = clamp(rel, -0.25, 0.25) * (j.type === 'clamp' ? 0.3 : 0.75);
        A.a = wrap(A.a + aErr * A.invI / kAng);
        B.a = wrap(B.a - aErr * B.invI / kAng);
      } else if (j.minA != null && j.maxA != null) {
        let aErr = 0;
        if (rel < j.minA) aErr = rel - j.minA;
        else if (rel > j.maxA) aErr = rel - j.maxA;
        if (aErr !== 0) {
          const c = clamp(aErr, -0.25, 0.25) * 0.65;
          A.a = wrap(A.a + c * A.invI / kAng);
          B.a = wrap(B.a - c * B.invI / kAng);
        }
      }
    }
  }
}

function stepSub(f) {
  for (const b of f.bodies) {
    if (b.static) continue;
    b.vy += GRAV * DT;
    b.vx *= 0.9992; b.vy *= 0.9992; b.w *= 0.997;
    b.impactHeat *= 0.96;
    b.impactPeak = 0;
    b.grounded = 0;
  }

  // Spring passive restoring torque (gentle, clamped so springs feel springy, never explosive)
  for (const j of f.joints) {
    if (j.broken) continue;
    j.sumJx = 0; j.sumJy = 0; j.sumJt = 0; j.jMot = 0; j.jLim = 0;
    if (j.type === 'spring' && !j.A.detached && !j.B.detached) {
      const relA = wrap((j.B.a - j.A.a) - j.restAngle);
      const relW = j.B.w - j.A.w;
      const lim = j.maxTorque > 0 ? j.maxTorque * 1.6 : 2500000;
      const tau = clamp(-j.k * relA - j.damp * relW, -lim, lim);
      j.A.w -= tau * DT * j.A.invI;
      j.B.w += tau * DT * j.B.invI;
    }
  }

  for (const b of f.bodies) computeBounds(b);
  const contacts = [];
  const nb = f.bodies.length;
  for (let i = 0; i < nb; i++) {
    const A = f.bodies[i];
    for (let s = 0; s < f.stage.length; s++) {
      if (A.kind === 'plank' && f.stage[s].id === 'fulcrum') continue;
      const cts = detectCollision(A, f.stage[s]);
      if (cts) for (const ct of cts) contacts.push([A, f.stage[s], ct]);
    }
    for (let k = i + 1; k < nb; k++) {
      const B = f.bodies[k];
      if (A.treeId > 0 && A.treeId === B.treeId) continue;
      if ((A.clampedJoint && !A.clampedJoint.broken && A.clampedJoint.B === B) ||
          (B.clampedJoint && !B.clampedJoint.broken && B.clampedJoint.B === A)) continue;
      const cts = detectCollision(A, B);
      if (cts) for (const ct of cts) contacts.push([A, B, ct]);
    }
  }

  for (let c = 0; c < contacts.length; c++) prepContact(contacts[c][0], contacts[c][1], contacts[c][2], f);

  for (let it = 0; it < ITER; it++) {
    for (let c = 0; c < contacts.length; c++) solveContactVel(contacts[c][0], contacts[c][1], contacts[c][2]);
    for (let ji = 0; ji < f.joints.length; ji++) solveJointVel(f.joints[ji]);
  }

  // Record foot ground-contact sensors + localized impact heat ONLY on genuinely hard hits
  for (let c = 0; c < contacts.length; c++) {
    const [A, B, ct] = contacts[c];
    if (ct.jn <= 0) continue;
    if (A.static || A.kind === 'plank') { if (!B.static) B.grounded = 1; }
    if (B.static || B.kind === 'plank') { if (!A.static) A.grounded = 1; }
    if (A.side === B.side) continue;
    const isBotClash = !f.coinMode && !f.crateMode && A.side >= 0 && B.side >= 0;
    const hardClash = isBotClash && ct.vn0 < -110;
    const isEnemyOrBoulder = !A.static && !B.static && A.kind !== 'plank' && B.kind !== 'plank';
    const hardGroundSlam = (A.static || B.static || A.kind === 'plank' || B.kind === 'plank') && ct.vn0 < -310;
    if (!isEnemyOrBoulder && !hardGroundSlam) continue;
    const imp = ct.jn;
    if (!A.static && A.kind !== 'plank' && imp > 55) {
      A.impactHeat = Math.min(1, A.impactHeat + imp / 750);
      if (hardClash) A.impactPeak = Math.max(A.impactPeak, imp);
    }
    if (!B.static && B.kind !== 'plank' && imp > 55) {
      B.impactHeat = Math.min(1, B.impactHeat + imp / 750);
      if (hardClash) B.impactPeak = Math.max(B.impactPeak, imp);
    }
  }

  // Integrate positions with soft velocity safety limits (keeps tabletop speeds physically grounded)
  for (const b of f.bodies) {
    if (b.static) continue;
    const sp = Math.hypot(b.vx, b.vy);
    if (sp > 620) { const s = 620 / sp; b.vx *= s; b.vy *= s; }
    b.w = clamp(b.w, -22, 22);
    b.x += b.vx * DT; b.y += b.vy * DT; b.a = wrap(b.a + b.w * DT);
  }

  // Direct positional projection (rock-solid joints & zero-explosion overlap separation!)
  for (let pi = 0; pi < POS_ITER; pi++) solvePositions(f, contacts);

  // Physical joint stress & mechanical-fuse breakage (only breaks under real heavy punishment!)
  if (f.t > 0.8) {
    let snapped = false;
    for (const j of f.joints) {
      if (j.broken) continue;
      if (j.type === 'clamp') {
        const [pax, pay] = toWorld(j.A, j.ax, j.ay), [pbx, pby] = toWorld(j.B, j.bx, j.by);
        if (Math.hypot(pbx - pax, pby - pay) > 16) {
          j.broken = true; j.A.clampedJoint = null; j.A.regrabCd = 0.35;
          f.events.push({ e: 'release', x: pax, y: pay });
          continue;
        }
      }
      const bot = j.side >= 0 ? f.bots[j.side] : null;
      const localHeat = Math.max(j.A.impactHeat || 0, j.B.impactHeat || 0);
      const localPeak = Math.max(j.A.impactPeak || 0, j.B.impactPeak || 0);
      const netF = Math.hypot(j.sumJx, j.sumJy) / DT;
      const netT = Math.abs(j.sumJt) / DT;
      const load = Math.max(netF / j.breakF, netT / j.breakT);

      const shocked = (localHeat > 0.18) || (j.type === 'clamp' && load > 1.5);
      j.stress = Math.max(j.stress * 0.92, shocked ? Math.min(1.5, load) : load * 0.12);

      const canWear = shocked && (!bot || (f.t - bot.lastSnapT > 0.55));
      if (canWear) {
        let dw = 0;
        if (load > 1.15) {
          const impactBoost = localPeak > 260 ? 1.5 : 1.0;
          dw += Math.min(0.08, (load - 1.15) * 7.0 * impactBoost * DT);
        }
        if (localPeak > 190 && j.type !== 'fixed') {
          const strScale = 240000 / Math.max(80000, j.breakF);
          dw += Math.min(0.16, ((localPeak - 190) / 1400) * strScale);
        }
        if (dw > 0) j.wear = Math.min(1.0, j.wear + dw);
      }

      if (j.wear >= 1.0) {
        j.broken = true; snapped = true;
        if (bot) bot.lastSnapT = f.t;
        const [sx, sy] = toWorld(j.A, j.ax, j.ay);
        f.events.push({ e: 'snap', x: sx, y: sy, side: j.side, type: j.type });
        if (j.type === 'clamp') j.A.clampedJoint = null;
      }
    }
    if (snapped) {
      for (const bot of f.bots) updateDetached(f, bot);
    }
  }
}

function updateClamps(f) {
  const dtFrame = 1 / HZ;
  for (const bot of f.bots) {
    for (const cl of bot.clamps) {
      if (cl.regrabCd > 0) cl.regrabCd -= dtFrame;
      if (cl.detached) continue;
      const want = !!(bot.act.clamps && bot.act.clamps[cl.id]);
      cl.clampOn = want;
      if (!want && cl.clampedJoint && !cl.clampedJoint.broken) {
        const isTerrain = cl.clampedJoint.B.static || cl.clampedJoint.B.kind === 'plank';
        cl.clampedJoint.broken = true;
        cl.clampedJoint = null;
        cl.regrabCd = isTerrain ? 0.08 : 0.35;
        if (!isTerrain) f.events.push({ e: 'release', x: cl.x, y: cl.y });
      } else if (want && !(cl.regrabCd > 0) && (!cl.clampedJoint || cl.clampedJoint.broken)) {
        let best = null, bd = 24;
        for (const cand of f.bodies) {
          if (cand === cl || cand.kind === 'plank' || (cand.treeId > 0 && cand.treeId === cl.treeId)) continue;
          const rad = cand.shape === 'circle' ? cand.r : Math.hypot(cand.hw, cand.hh);
          const d = Math.hypot(cand.x - cl.x, cand.y - cl.y) - rad;
          if (d < bd) { bd = d; best = cand; }
        }
        // Also allow gripping static stage surfaces OR dynamic seesaw planks!
        if (!best) {
          const surfaces = [...f.stage, ...f.bodies.filter(b => b.kind === 'plank')];
          for (const st of surfaces) {
            const c = Math.cos(-st.a), s = Math.sin(-st.a);
            const dx = cl.x - st.x, dy = cl.y - st.y;
            const lx = dx * c - dy * s, ly = dx * s + dy * c;
            const cx = clamp(lx, -st.hw, st.hw), cy = clamp(ly, -st.hh, st.hh);
            const dist = Math.hypot(lx - cx, ly - cy);
            if (dist < 14) { best = st; break; }
          }
        }
        if (best) {
          const gj = makeClampJoint(cl, best);
          cl.clampedJoint = gj;
          f.joints.push(gj);
          if (!best.static && best.kind !== 'plank') f.events.push({ e: 'grab', x: cl.x, y: cl.y });
        }
      }
    }
  }
}

export function surfaceYAt(f, x) {
  let best = H + 60;
  for (const s of f.stage) {
    if (x >= s.minX && x <= s.maxX) {
      const dy = Math.tan(s.a) * (x - s.x);
      const topY = s.y + dy - s.hh / Math.max(0.5, Math.cos(s.a));
      if (topY < best) best = topY;
    }
  }
  for (const b of f.bodies) {
    if (b.kind === 'plank' && x >= b.minX && x <= b.maxX) {
      const dy = Math.tan(b.a) * (x - b.x);
      const topY = b.y + dy - b.hh / Math.max(0.5, Math.cos(b.a));
      if (topY < best) best = topY;
    }
  }
  return best;
}

const COIN_SPOTS = [
  [155, 250, 345, 455, 550, 645],                 // Tier 0 · Sumo Table
  [150, 255, 345, 400, 455, 545, 650],            // Tier 1 · Rolling Ridge
  [140, 255, 365, 400, 435, 545, 660],            // Tier 2 · Stepped Arena (3 spots on top step2!)
  [155, 260, 355, 445, 540, 645],                 // Tier 3 · Boulder Yard
  [195, 285, 365, 435, 515, 605],                 // Tier 4 · Seesaw Bridge
  [160, 250, 400, 550, 640],                      // Tier 5 · Twin Islands
  [175, 275, 400, 525, 625],                      // Tier 6 · Crater Bowl
];

function nextCoinU32(f) {
  f.coinRng = (Math.imul(f.coinRng, 1664525) + 1013904223) >>> 0;
  return f.coinRng;
}

const CRATE_SPOTS = [
  [210, 340, 460, 590],
  [200, 320, 400, 480, 600],
  [195, 365, 400, 435, 605],
  [205, 350, 450, 595],
  [240, 355, 445, 560],
  [220, 400, 580],
  [220, 400, 580],
];

export function spawnNextCoin(f, manualX = null) {
  const spots = COIN_SPOTS[f.tier] || COIN_SPOTS[0];
  let cx;
  if (manualX != null) {
    cx = clamp(manualX, f.stageEdges[0] + 32, f.stageEdges[1] - 32);
  } else {
    const meX = f.bots[0]?.core?.x ?? 250;
    const cands = spots.filter(sx => Math.abs(sx - meX) >= 150);
    const pool = cands.length ? cands : spots;
    cx = pool[nextCoinU32(f) % pool.length];
  }
  const sy = surfaceYAt(f, cx);
  f.coinX = cx;
  f.coinY = Math.min(sy, H - 60) - 28;
  f.coinSpawnT = f.t;
}

export function spawnNextCrate(f, manualX = null) {
  const spots = CRATE_SPOTS[f.tier] || CRATE_SPOTS[0];
  let cx;
  if (manualX != null) {
    cx = clamp(manualX, f.stageEdges[0] + 42, f.stageEdges[1] - 42);
  } else {
    const meX = f.bots[0]?.core?.x ?? 250;
    const cands = spots.filter(sx => Math.abs(sx - meX) >= 145);
    const pool = cands.length ? cands : spots;
    cx = pool[nextCoinU32(f) % pool.length];
  }
  const sy = surfaceYAt(f, cx);
  const b = f.crateBody;
  b.x = cx;
  b.y = Math.min(sy, H - 60) - 29;
  b.vx = 0; b.vy = 0; b.a = 0; b.w = 0;
  computeBounds(b);
  f.bots[1].alive = true;
  f.bots[1].stillT = 0;
  f.coinSpawnT = f.t;
}

export function createFight(A, B, seed, opts = {}) {
  const coinMode = !!opts.coinMode;
  const crateMode = !!opts.crateMode;
  const f = {
    seed, r: rng(seed), tick: 0, t: 0,
    tier: opts.tier ?? 0,
    coinMode, crateMode,
    coinRng: ((seed * 2654435761) ^ ((opts.tier ?? 0) * 997 + 17)) >>> 0,
    coinX: W / 2, coinY: 280, coinSpawnT: 0, coins: 0, reachedTopStep: false,
    crateBody: null,
    gooY: H - 16, floodAt: (coinMode || crateMode) ? 9999 : (opts.floodAt ?? 32), maxT: opts.maxT ?? (crateMode ? 25 : 60),
    stage: [], bodies: [], joints: [], bots: [], events: [],
    nextDebrisId: 1, sparkCd: 0, result: null,
  };
  buildStage(f, f.tier);
  if (coinMode) {
    f.bots.push(spawnBot(f, A, 0));
    spawnNextCoin(f);
  } else if (crateMode) {
    f.bots.push(spawnBot(f, A, 0));
    const hw = 20, hh = 27, m = 30;
    const I = m * (40 * 40 + 54 * 54) / 12;
    const cb = {
      id: 'crate', kind: 'crate', shape: 'box', mat: 'iron',
      static: false, x: W / 2, y: 200, vx: 0, vy: 0, a: 0, w: 0,
      m, invM: 1 / m, I, invI: 1 / I, hw, hh,
      mu: 0.22, e: 0.14, side: 1, treeId: -3, detached: false,
      lv: [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], wv: null,
      minX: 0, maxX: 0, minY: 0, maxY: 0, impactHeat: 0, impactPeak: 0, grounded: false,
    };
    f.bodies.push(cb);
    f.crateBody = cb;
    f.bots.push({
      side: 1, name: 'Sumo Crate', core: cb, bodies: [cb], joints: [], clamps: [],
      initMass: m, alive: true, cause: null, stillT: 0, anchorX: cb.x, anchorY: cb.y,
      hitT: -9, lastSnapT: -9, act: {}, mem: {},
    });
    spawnNextCrate(f);
  } else {
    f.bots.push(spawnBot(f, A, 0), spawnBot(f, B, 1));
  }
  return f;
}

export function observe(f, side) {
  const me = f.bots[side], foe = f.bots[1 - side] || me;
  const view = b => ({
    side: b.side, x: b.core.x, y: b.core.y, vx: b.core.vx, vy: b.core.vy, a: b.core.a, w: b.core.w,
    stillT: b.stillT,
    intactFrac: b.bodies.filter(p => !p.detached).reduce((s, p) => s + p.m, 0) / b.initMass,
    parts: Object.fromEntries(b.bodies.map(p => [p.id, {
      x: p.x, y: p.y, vx: p.vx, vy: p.vy, a: p.a, w: p.w, detached: p.detached, grounded: !!p.grounded,
      holding: !!(p.clampedJoint && !p.clampedJoint.broken),
      holdingEnemy: !!(p.clampedJoint && !p.clampedJoint.broken && !p.clampedJoint.B.static),
    }])),
    joints: Object.fromEntries(b.joints.map(j => [j.id, { broken: j.broken, wear: j.wear, relA: wrap((j.B.a - j.A.a) - j.refAngle), relW: j.B.w - j.A.w }])),
  });
  const loose = f.bodies.filter(b => b.side < 0 || b.detached).map(b => ({ id: b.id, x: b.x, y: b.y, vx: b.vx, vy: b.vy, r: b.r || b.hw }));
  return [view(me), view(foe), { t: f.t, gooY: f.gooY, edges: f.stageEdges, tier: f.tier, loose, coinX: f.coinX, coinY: f.coinY, coinMode: f.coinMode, crateMode: f.crateMode }];
}

export function decide(f, bots) {
  for (let s = 0; s < f.bots.length; s++) {
    const b = f.bots[s];
    if (!b.alive || !bots[s]?.program) continue;
    try {
      const [me, foe, world] = observe(f, s);
      b.act = bots[s].program(me, foe, world, b.mem) || {};
    } catch (err) { b.act = {}; b.err = String(err); }
  }
}

export function step(f) {
  if (f.result) return f.result;
  f.events.length = 0;
  f.tick++;
  const dtFrame = 1 / HZ;
  f.t = f.tick * dtFrame;
  if (f.sparkCd > 0) f.sparkCd -= dtFrame;
  if (f.t > f.floodAt) f.gooY -= 8.5 * dtFrame;

  for (const bot of f.bots) {
    const sg = bot.side === 0 ? 1 : -1;
    const motors = bot.act.motors || {};
    for (const j of bot.joints) {
      if (j.broken || !JOINT_TYPES[j.type]?.controllable) continue;
      const raw = motors[j.id];
      const target = Number.isFinite(raw) ? clamp(j.type === 'piston' ? raw : sg * raw, -1, 1) : 0;
      if (j.type === 'servo') j.input += 0.26 * (target - j.input);
      else j.input = target;
    }
  }
  updateClamps(f);

  for (let s = 0; s < SUBSTEPS; s++) stepSub(f);

  for (const b of f.bodies) {
    if (b.detached && b.y > H + 120) { b.vx = 0; b.vy = 0; b.w = 0; }
  }

  const nCheck = (f.coinMode || f.crateMode) ? 1 : f.bots.length;
  for (let bi = 0; bi < nCheck; bi++) {
    const bot = f.bots[bi];
    if (!bot.alive) continue;
    const c = bot.core;
    if (c.y > f.gooY || c.x < -40 || c.x > W + 40 || c.y > H + 40) {
      bot.alive = false;
      bot.cause = f.t - bot.hitT < 4 ? 'knocked into the goo' : (f.t > f.floodAt + 2 ? 'caught by the rising goo' : 'fell into the goo');
      f.events.push({ e: 'splash', x: c.x, y: Math.min(c.y, f.gooY) });
      continue;
    }
    const moved = Math.hypot(c.x - bot.anchorX, c.y - bot.anchorY);
    if (moved > 18) { bot.anchorX = c.x; bot.anchorY = c.y; bot.stillT = 0; }
    else { bot.stillT += dtFrame; }
    if (!f.coinMode && !f.crateMode && bot.stillT >= 8.0) {
      bot.alive = false;
      bot.cause = 'immobilized (8s count-out)';
      f.events.push({ e: 'ko', x: c.x, y: c.y });
    }
  }

  if (f.coinMode || f.crateMode) {
    const a = f.bots[0];
    if (a.alive) {
      const c = a.core;
      if (f.tier === 2 && c.x >= 315 && c.x <= 485 && c.y <= 285) f.reachedTopStep = true;
      if (f.coinMode) {
        let hit = Math.hypot(c.x - f.coinX, c.y - f.coinY) < 42;
        if (!hit) {
          for (let i = 1; i < a.bodies.length; i++) {
            const p = a.bodies[i];
            if (!p.detached && Math.hypot(p.x - f.coinX, p.y - f.coinY) < 28) { hit = true; break; }
          }
        }
        if (hit) {
          const dtCoin = Math.max(0, f.t - f.coinSpawnT);
          f.coins++;
          f.events.push({ e: 'coin', x: f.coinX, y: f.coinY, n: f.coins, dt: dtCoin });
          spawnNextCoin(f);
        }
      } else {
        const cr = f.crateBody;
        if (cr.y > f.gooY || cr.x < -40 || cr.x > W + 40 || cr.y > H + 40) {
          const dtCrate = Math.max(0, f.t - f.coinSpawnT);
          f.coins++;
          f.events.push({ e: 'splash', x: cr.x, y: Math.min(cr.y, f.gooY) });
          f.events.push({ e: 'crate_ko', x: clamp(cr.x, 80, W - 80), y: f.gooY - 36, n: f.coins, dt: dtCrate });
          spawnNextCrate(f);
        }
      }
    }
    if (!a.alive) {
      f.result = { winner: -1, reason: a.cause, t: f.t, coins: f.coins };
    } else if (f.t >= f.maxT) {
      f.result = { winner: 0, reason: f.crateMode ? `${f.coins} crates pushed off` : `${f.coins} coins collected`, t: f.t, coins: f.coins };
    }
    return f.result;
  }

  const [a, b] = f.bots;
  if (!a.alive || !b.alive) {
    const winner = a.alive ? 0 : b.alive ? 1 : -1;
    const loser = winner < 0 ? a : f.bots[1 - winner];
    f.result = { winner, reason: winner < 0 ? 'double knockout' : loser.cause, t: f.t };
  } else if (f.t >= f.maxT) {
    const ma = a.bodies.filter(p => !p.detached).reduce((s, p) => s + p.m, 0) / a.initMass;
    const mb = b.bodies.filter(p => !p.detached).reduce((s, p) => s + p.m, 0) / b.initMass;
    const d = ma - mb;
    f.result = { winner: Math.abs(d) < 0.04 ? -1 : d > 0 ? 0 : 1, reason: 'more intact at time-up', t: f.t };
  }
  return f.result;
}

export function runFight(A, B, seed, opts = {}) {
  const f = createFight(A, B, seed, opts), bots = opts.coinMode ? [A] : [A, B];
  while (!f.result) {
    if (f.tick % DECIDE_EVERY === 0) decide(f, bots);
    step(f);
  }
  const intact = f.bots.map(b => +(b.bodies.filter(p => !p.detached).reduce((s, p) => s + p.m, 0) / b.initMass).toFixed(2));
  const snaps = f.bots.map(b => b.joints.filter(j => j.broken).length);
  return { ...f.result, ticks: f.tick, intact, snaps };
}
