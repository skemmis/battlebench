// BattleBench Contraptions — 2D Articulated Rigid-Body Physics Core.
// Pure, deterministic, seeded, zero dependencies.
// Units: pixels (1 m ≈ 20 px), y points downward, angles in radians (0 = +x, -PI/2 = up).
// Built on 6 pure mechanical primitives:
//   Rigid shapes (core, beam, block, wedge, wheel) + 3 active joints (hinge, piston, spring) + Clamp/Gripper.
// Zero HP bars. Win only by Ring-out (Core into goo) or 8s Immobilization Count-out.

export const W = 800, H = 450, HZ = 60, SUBSTEPS = 4, DT = 1 / (HZ * SUBSTEPS), GRAV = 420;
export const DECIDE_EVERY = 3; // 20 Hz control decisions for responsive raw-force swings & walks
export const MAX_PARTS = 24, MAX_WEIGHT = 260;
const TAU = Math.PI * 2;
const ITER = 10; // sequential impulse iterations per substep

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

// Materials: real physical trade-offs (density, grip, bounce, joint strength)
export const MATERIALS = {
  wood:   { density: 0.0085, mu: 0.55, e: 0.22, strength: 1.0,  label: 'Cardboard & Popsicle Wood' },
  iron:   { density: 0.0280, mu: 0.45, e: 0.12, strength: 1.85, label: 'Duct-Taped Iron Weight' },
  rubber: { density: 0.0115, mu: 1.55, e: 0.55, strength: 0.90, label: 'Craft Foam & Rubber' },
};

// Joint specs (base break strength in net force/torque units)
export const JOINT_TYPES = {
  fixed:  { breakF: 260000, breakT: 8500000, controllable: false },
  hinge:  { breakF: 220000, breakT: 7000000, controllable: true, maxTorque: 480000, maxSpeed: 13.5 },
  piston: { breakF: 240000, breakT: 7600000, controllable: true, maxForce: 20000, maxSpeed: 210 },
  spring: { breakF: 220000, breakT: 7000000, controllable: true, maxTorque: 260000, maxSpeed: 16.0, k: 220000, damp: 9500 },
};

export const STAGE_TIERS = [
  { id: 0, name: 'Tier 0 · Sumo Table', desc: 'Clean flat cardboard tabletop over rising goo — ideal for learning basic movement and combat.' },
  { id: 1, name: 'Tier 1 · Rolling Ridge', desc: 'Gentle slopes and a shallow central hill.' },
  { id: 2, name: 'Tier 2 · Stepped Arena', desc: 'Low terraced steps and elevated center platform.' },
  { id: 3, name: 'Tier 3 · Boulder Yard', desc: 'Sloped stage scattered with loose papier-mache boulders to shove, grab, or catapult.' },
];

// ----- Build validation (Tree of parts attached via joints, generous weight cap) -----
export function partMass(p) {
  const mat = MATERIALS[p.mat || 'wood'] || MATERIALS.wood;
  if (p.shape === 'core') return 14.0;
  if (p.shape === 'wheel') { const r = clamp(p.r || 14, 8, 28); return Math.max(1.8, Math.PI * r * r * mat.density); }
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
    if (!['core', 'beam', 'block', 'wedge', 'wheel', 'clamp'].includes(p.shape)) errors.push('unknown shape ' + p.shape);
    if (p.shape === 'core') cores++;
    else {
      if (!p.parent) errors.push(p.id + ' missing parent');
      if (!JOINT_TYPES[p.joint || 'fixed']) errors.push(p.id + ' unknown joint ' + p.joint);
    }
    weight += partMass(p);
  }
  if (cores !== 1) errors.push('needs exactly 1 core');
  if (weight > MAX_WEIGHT) errors.push(`weight ${weight.toFixed(1)} exceeds ${MAX_WEIGHT}`);
  // Check tree connectivity (no cycles, every part reaches core)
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

// ----- Geometry helpers (convex polygons in world space) -----
function localVerts(body) {
  if (body.shape === 'wedge') {
    const hw = body.hw, hh = body.hh, flip = body.flipX ? -1 : 1;
    // Right-facing ramp by default: low nose at (+hw, +hh), tall vertical back at (-hw, -hh..+hh)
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

// ----- Collision detection: Circle-Circle, Circle-Poly, Poly-Poly (SAT) -----
function collideCircleCircle(A, B) {
  const dx = B.x - A.x, dy = B.y - A.y, rSum = A.r + B.r, d2 = dx * dx + dy * dy;
  if (d2 >= rSum * rSum) return null;
  const d = Math.sqrt(d2);
  const nx = d > 1e-6 ? dx / d : 1, ny = d > 1e-6 ? dy / d : 0;
  return [{ nx, ny, depth: rSum - d, px: A.x + nx * A.r, py: A.y + ny * A.r }];
}

function collideCirclePoly(C, P, flipNorm) {
  const vs = P.wv, n = vs.length;
  let bestDist = -1e9, bestNx = 0, bestNy = 0, bestPx = C.x, bestPy = C.y, inside = true;
  // Find closest feature on polygon to circle center
  let minEdgeD2 = 1e18, cPx = 0, cPy = 0;
  for (let i = 0; i < n; i++) {
    const a = vs[i], b = vs[(i + 1) % n];
    const ex = b[0] - a[0], ey = b[1] - a[1], len = Math.hypot(ex, ey) || 1;
    // Outward normal for CW polygon in y-down screen coordinates: (ey, -ex)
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
    // Normal points from P to C; we want A -> B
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

function polyAxes(vs) {
  const axes = [], n = vs.length;
  for (let i = 0; i < n; i++) {
    const a = vs[i], b = vs[(i + 1) % n];
    const ex = b[0] - a[0], ey = b[1] - a[1], l = Math.hypot(ex, ey) || 1;
    axes.push([ey / l, -ex / l]); // outward normal for CW y-down polygon
  }
  return axes;
}

function project(vs, ax, ay) {
  let lo = 1e18, hi = -1e18;
  for (let i = 0; i < vs.length; i++) {
    const p = vs[i][0] * ax + vs[i][1] * ay;
    if (p < lo) lo = p; if (p > hi) hi = p;
  }
  return [lo, hi];
}

function collidePolyPoly(A, B) {
  const va = A.wv, vb = B.wv;
  const axesA = polyAxes(va), axesB = polyAxes(vb);
  let minOverlap = 1e18, bestNx = 0, bestNy = 0, refIsA = true;
  for (const [ax, ay] of axesA) {
    const [a0, a1] = project(va, ax, ay), [b0, b1] = project(vb, ax, ay);
    const ov = Math.min(a1, b1) - Math.max(a0, b0);
    if (ov <= 0) return null;
    if (ov < minOverlap) { minOverlap = ov; bestNx = ax; bestNy = ay; refIsA = true; }
  }
  for (const [ax, ay] of axesB) {
    const [a0, a1] = project(va, ax, ay), [b0, b1] = project(vb, ax, ay);
    const ov = Math.min(a1, b1) - Math.max(a0, b0);
    if (ov <= 0) return null;
    if (ov < minOverlap) { minOverlap = ov; bestNx = ax; bestNy = ay; refIsA = false; }
  }
  // Ensure normal points from A to B
  if ((B.x - A.x) * bestNx + (B.y - A.y) * bestNy < 0) { bestNx = -bestNx; bestNy = -bestNy; }
  // Contact points: deepest vertices of incident polygon inside reference polygon (up to 2 contacts for flat stability!)
  const inc = refIsA ? vb : va;
  const dir = refIsA ? -1 : 1; // direction into reference polygon
  const scored = inc.map(v => ({ v, p: v[0] * bestNx * dir + v[1] * bestNy * dir })).sort((x, y) => y.p - x.p);
  const pts = [scored[0].v];
  if (scored.length > 1 && scored[0].p - scored[1].p < 2.5) pts.push(scored[1].v);
  return pts.map(p => ({ nx: bestNx, ny: bestNy, depth: minOverlap, px: p[0], py: p[1] }));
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
    m: 0, invM: 0, I: 0, invI: 0, hw: w / 2, hh: h / 2, r: 0, mu: 0.85, e: 0.15,
    side: -1, treeId: -1, flipX: false,
  };
  b.lv = localVerts(b);
  computeBounds(b);
  return b;
}

function makeBoulder(x, y, r = 13, id = 'boulder') {
  const m = Math.PI * r * r * 0.022;
  const b = {
    id, static: false, shape: 'circle', mat: 'iron', kind: 'boulder', x, y, vx: 0, vy: 0, a: 0, w: 0,
    m, invM: 1 / m, I: 0.5 * m * r * r, invI: 1 / (0.5 * m * r * r), hw: r, hh: r, r, mu: 0.65, e: 0.25,
    side: -1, treeId: -2,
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
    // Clean, forgiving flat cardboard tabletop sumo ring
    f.stage.push(makeStaticBox(W / 2, 348, 610, 56, 0, 'table'));
    f.stageEdges = [W / 2 - 305, W / 2 + 305];
    f.spawnX = [255, W - 255];
  } else if (tier === 1) {
    // Gentle rolling central ridge
    f.stage.push(makeStaticBox(W / 2, 355, 620, 50, 0, 'base'));
    f.stage.push(makeStaticBox(W / 2 - 75, 326, 170, 22, -0.14, 'slopeL'));
    f.stage.push(makeStaticBox(W / 2 + 75, 326, 170, 22, 0.14, 'slopeR'));
    f.stageEdges = [W / 2 - 310, W / 2 + 310];
    f.spawnX = [220, W - 220];
  } else if (tier === 2) {
    // Stepped pyramid arena
    f.stage.push(makeStaticBox(W / 2, 360, 630, 44, 0, 'base'));
    f.stage.push(makeStaticBox(W / 2, 330, 380, 26, 0, 'step1'));
    f.stage.push(makeStaticBox(W / 2, 304, 170, 26, 0, 'step2'));
    // Gentle side ramps onto step1
    f.stage.push(makeStaticBox(W / 2 - 220, 336, 75, 14, -0.26, 'rampL'));
    f.stage.push(makeStaticBox(W / 2 + 220, 336, 75, 14, 0.26, 'rampR'));
    f.stageEdges = [W / 2 - 315, W / 2 + 315];
    f.spawnX = [175, W - 175];
  } else {
    // Tier 3: Boulder Yard — gentle bowl with loose throwable papier-mache boulders!
    f.stage.push(makeStaticBox(W / 2, 354, 620, 50, 0, 'base'));
    f.stage.push(makeStaticBox(W / 2 - 245, 330, 140, 20, 0.12, 'lipL'));
    f.stage.push(makeStaticBox(W / 2 + 245, 330, 140, 20, -0.12, 'lipR'));
    f.stageEdges = [W / 2 - 310, W / 2 + 310];
    f.spawnX = [235, W - 235];
    f.bodies.push(makeBoulder(W / 2, 305, 13, 'boulder_mid'));
    f.bodies.push(makeBoulder(W / 2 - 72, 308, 10, 'boulder_L'));
    f.bodies.push(makeBoulder(W / 2 + 72, 308, 10, 'boulder_R'));
  }
}

function stageTopY(f, x) {
  let best = 320;
  for (const s of f.stage) {
    if (x >= s.minX && x <= s.maxX && s.minY < best) best = s.minY;
  }
  return best;
}

// ----- Assemble a bot's tree of articulated bodies & joints -----
function spawnBot(f, build, side) {
  const sg = side === 0 ? 1 : -1;
  const byId = new Map();
  const bodies = [], joints = [], clamps = [];
  const baseTreeId = side + 1; // 1 for blue, 2 for red

  // Topological order from core outward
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

    let x = 0, y = 0, a = 0;
    const body = {
      id: def.id, partId: def.id, static: false, shape, mat: matName,
      x, y, vx: 0, vy: 0, a, w: 0, m, invM: 1 / m, I: Math.max(I, 40), invI: 1 / Math.max(I, 40),
      hw, hh, r, mu: mat.mu, e: mat.e, side, treeId: baseTreeId, flipX: side === 1,
      def, alive: true, detached: false, clampedJoint: null, clampOn: false,
    };
    if (shape !== 'wheel' && shape !== 'circle') body.lv = localVerts(body);

    if (def === coreDef) {
      body.x = 0; body.y = 0; body.a = 0;
    } else {
      const parent = byId.get(def.parent);
      // Mirror attachment coordinates and angles cleanly for side 1!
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
        maxSpeed: jSpec.maxSpeed || 14,
        breakF: jSpec.breakF * strMult,
        breakT: jSpec.breakT * strMult,
        wear: 0, stress: 0, broken: false, input: 0,
        // warm-start impulses
        jx: 0, jy: 0, jt: 0,
      };
      joints.push(j);
      body.parentJoint = j;
    }
    byId.set(def.id, body);
    bodies.push(body);
    if (shape === 'clamp') clamps.push(body);
  }

  // Place entire bot cleanly above stage surface at spawnX[side]
  let lowY = -1e9;
  for (const b of bodies) { computeBounds(b); lowY = Math.max(lowY, b.maxY); }
  const sx = f.spawnX[side];
  const groundY = stageTopY(f, sx);
  const dy = groundY - lowY - 3;
  for (const b of bodies) { b.x += sx; b.y += dy; computeBounds(b); f.bodies.push(b); }
  for (const j of joints) f.joints.push(j);

  // Optional carried boulder pre-latched in a clamp (e.g., Trebuchet!)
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
    hitT: -9,
  };
}

function makeClampJoint(cl, target) {
  // Local anchor on target at clamp's world tip
  const c = Math.cos(-target.a), s = Math.sin(-target.a);
  const dx = cl.x - target.x, dy = cl.y - target.y;
  const bx = dx * c - dy * s, by = dx * s + dy * c;
  return {
    id: cl.id + '_grab', type: 'clamp', A: cl, B: target, side: cl.side,
    ax: 0, ay: 0, bx, by, refAngle: wrap(target.a - cl.a),
    breakF: 180000, breakT: 5200000, wear: 0, stress: 0, broken: false, input: 0,
    jx: 0, jy: 0, jt: 0,
  };
}

// Recompute connectivity after any joint snaps so severed subtrees become loose physical debris!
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
      b.treeId = -(100 + f.nextDebrisId++); // now collides with everything, including former bot!
      if (b.clampedJoint && !b.clampedJoint.broken) { b.clampedJoint.broken = true; b.clampedJoint = null; }
    }
  }
}

// ----- Physics Step (Substepped Sequential Impulse Solver) -----
function applyImpulse(B, jx, jy, rx, ry) {
  if (B.invM === 0) return;
  B.vx += jx * B.invM; B.vy += jy * B.invM; B.w += (rx * jy - ry * jx) * B.invI;
}

function solveContact(A, B, ct, f) {
  const { nx, ny, depth, px, py } = ct;
  const raX = px - A.x, raY = py - A.y, rbX = px - B.x, rbY = py - B.y;
  const rvx = (B.vx - B.w * rbY) - (A.vx - A.w * raY);
  const rvy = (B.vy + B.w * rbX) - (A.vy + A.w * raX);
  const vn = rvx * nx + rvy * ny;
  const rnA = raX * ny - raY * nx, rnB = rbX * ny - rbY * nx;
  const kN = A.invM + B.invM + rnA * rnA * A.invI + rnB * rnB * B.invI;
  if (kN <= 1e-12) return;

  const slop = 0.25, baum = 0.28 * Math.max(0, depth - slop) / DT;
  const rest = vn < -45 ? Math.min(A.e, B.e) : 0;
  let jn = (-(1 + rest) * vn + baum) / kN;
  if (jn < 0) jn = 0;
  if (jn > 0) {
    applyImpulse(A, -jn * nx, -jn * ny, raX, raY);
    applyImpulse(B, jn * nx, jn * ny, rbX, rbY);
    if (vn < -75 && A.side !== B.side) {
      if (A.side >= 0 && (!B.static || vn < -180)) f.bots[A.side].hitT = f.t;
      if (B.side >= 0 && (!A.static || vn < -180)) f.bots[B.side].hitT = f.t;
      if (vn < -95 && f.sparkCd <= 0) {
        f.sparkCd = 0.05;
        f.events.push({ e: 'spark', x: px, y: py, mag: Math.min(1, -vn / 240) });
      }
    }
  }
  // Friction impulse
  const tx = -ny, ty = nx;
  const rvx2 = (B.vx - B.w * rbY) - (A.vx - A.w * raY);
  const rvy2 = (B.vy + B.w * rbX) - (A.vy + A.w * raX);
  const vt = rvx2 * tx + rvy2 * ty;
  const rtA = raX * ty - raY * tx, rtB = rbX * ty - rbY * tx;
  const kT = A.invM + B.invM + rtA * rtA * A.invI + rtB * rtB * B.invI;
  if (kT <= 1e-12) return;
  const mu = Math.sqrt(A.mu * B.mu);
  const jt = clamp(-vt / kT, -mu * jn, mu * jn);
  applyImpulse(A, -jt * tx, -jt * ty, raX, raY);
  applyImpulse(B, jt * tx, jt * ty, rbX, rbY);
}

function solveJoint(j, f) {
  if (j.broken) return;
  const A = j.A, B = j.B;
  const [pax, pay] = toWorld(A, j.ax, j.ay);
  const [pbx, pby] = toWorld(B, j.bx, j.by);
  const raX = pax - A.x, raY = pay - A.y, rbX = pbx - B.x, rbY = pby - B.y;

  let linImp = 0, angImp = 0;

  if (j.type === 'piston') {
    const ca = Math.cos(A.a), sa = Math.sin(A.a);
    const ux = j.axisX * ca - j.axisY * sa, uy = j.axisX * sa + j.axisY * ca;
    const px = -uy, py = ux;
    const dx = pbx - pax, dy = pby - pay;
    const perpErr = dx * px + dy * py;
    const axPos = dx * ux + dy * uy;
    const rvx = (B.vx - B.w * rbY) - (A.vx - A.w * raY);
    const rvy = (B.vy + B.w * rbX) - (A.vy + A.w * raX);
    const rpA = raX * py - raY * px, rpB = rbX * py - rbY * px;
    const kP = A.invM + B.invM + rpA * rpA * A.invI + rpB * rpB * B.invI;
    if (kP > 1e-12) {
      const vp = rvx * px + rvy * py;
      const jp = -(vp + 0.35 * perpErr / DT) / kP;
      applyImpulse(A, -jp * px, -jp * py, raX, raY);
      applyImpulse(B, jp * px, jp * py, rbX, rbY);
      j.sumJx += jp * px; j.sumJy += jp * py;
    }
    const ruA = raX * uy - raY * ux, ruB = rbX * uy - rbY * ux;
    const kU = A.invM + B.invM + ruA * ruA * A.invI + ruB * ruB * B.invI;
    if (kU > 1e-12 && (axPos < j.minLen || axPos > j.maxLen)) {
      const rvx2 = (B.vx - B.w * rbY) - (A.vx - A.w * raY);
      const rvy2 = (B.vy + B.w * rbX) - (A.vy + A.w * raX);
      const vu = rvx2 * ux + rvy2 * uy;
      const err = axPos < j.minLen ? axPos - j.minLen : axPos - j.maxLen;
      let ju = -(vu + 0.32 * err / DT) / kU;
      if (axPos < j.minLen && ju < 0) ju = 0;
      if (axPos > j.maxLen && ju > 0) ju = 0;
      applyImpulse(A, -ju * ux, -ju * uy, raX, raY);
      applyImpulse(B, ju * ux, ju * uy, rbX, rbY);
      j.sumJx += ju * ux; j.sumJy += ju * uy;
    }
    const kAng = A.invI + B.invI;
    if (kAng > 1e-12) {
      const aErr = wrap((B.a - A.a) - j.refAngle);
      const jAng = -((B.w - A.w) + 0.35 * aErr / DT) / kAng;
      A.w -= jAng * A.invI; B.w += jAng * B.invI;
      j.sumJt += jAng;
    }
  } else {
    const k11 = A.invM + B.invM + raY * raY * A.invI + rbY * rbY * B.invI;
    const k22 = A.invM + B.invM + raX * raX * A.invI + rbX * rbX * B.invI;
    const k12 = -raX * raY * A.invI - rbX * rbY * B.invI;
    const det = k11 * k22 - k12 * k12;
    if (det > 1e-12) {
      const rvx = (B.vx - B.w * rbY) - (A.vx - A.w * raY);
      const rvy = (B.vy + B.w * rbX) - (A.vy + A.w * raX);
      const ex = (pbx - pax) * 0.35 / DT, ey = (pby - pay) * 0.35 / DT;
      const bx_ = -(rvx + ex), by_ = -(rvy + ey);
      const jx = (k22 * bx_ - k12 * by_) / det;
      const jy = (-k12 * bx_ + k11 * by_) / det;
      applyImpulse(A, -jx, -jy, raX, raY);
      applyImpulse(B, jx, jy, rbX, rbY);
      j.sumJx += jx; j.sumJy += jy;
    }
    const kAng = A.invI + B.invI;
    if (kAng > 1e-12) {
      const rel = wrap((B.a - A.a) - j.refAngle);
      if (j.type === 'fixed' || j.type === 'clamp') {
        const jAng = -((B.w - A.w) + 0.35 * rel / DT) / kAng;
        A.w -= jAng * A.invI; B.w += jAng * B.invI;
        j.sumJt += jAng;
      } else if (j.minA != null && j.maxA != null) {
        if (rel < j.minA) {
          const jAng = Math.max(0, -((B.w - A.w) + 0.3 * (rel - j.minA) / DT) / kAng);
          A.w -= jAng * A.invI; B.w += jAng * B.invI; j.sumJt += jAng;
        } else if (rel > j.maxA) {
          const jAng = Math.min(0, -((B.w - A.w) + 0.3 * (rel - j.maxA) / DT) / kAng);
          A.w -= jAng * A.invI; B.w += jAng * B.invI; j.sumJt += jAng;
        }
      }
    }
  }
}

function stepSub(f) {
  for (const b of f.bodies) {
    if (b.static) continue;
    b.vy += GRAV * DT;
    b.vx *= 0.9994; b.vy *= 0.9994; b.w *= 0.998;
    b.hitImp = 0;
  }

  for (const j of f.joints) {
    if (j.broken) continue;
    j.sumJx = 0; j.sumJy = 0; j.sumJt = 0;
    const A = j.A, B = j.B;
    if (A.detached || B.detached) continue;
    const u = clamp(j.input || 0, -1, 1);
    if (j.type === 'hinge') {
      const relW = B.w - A.w;
      let tau = u * j.maxTorque;
      if (u > 0 && relW > j.maxSpeed) tau = 0;
      if (u < 0 && relW < -j.maxSpeed) tau = 0;
      if (u !== 0) {
        A.w -= tau * DT * A.invI;
        B.w += tau * DT * B.invI;
      }
    } else if (j.type === 'spring') {
      const relA = wrap((B.a - A.a) - j.restAngle);
      const relW = B.w - A.w;
      const totalTau = -j.k * relA - j.damp * relW + u * j.maxTorque;
      A.w -= totalTau * DT * A.invI;
      B.w += totalTau * DT * B.invI;
    } else if (j.type === 'piston') {
      if (u !== 0) {
        const ca = Math.cos(A.a), sa = Math.sin(A.a);
        const ux = j.axisX * ca - j.axisY * sa, uy = j.axisX * sa + j.axisY * ca;
        const [pax, pay] = toWorld(A, j.ax, j.ay), [pbx, pby] = toWorld(B, j.bx, j.by);
        const rvx = (B.vx - B.w * (pby - B.y)) - (A.vx - A.w * (pay - A.y));
        const rvy = (B.vy + B.w * (pbx - B.x)) - (A.vy + A.w * (pax - A.x));
        const vu = rvx * ux + rvy * uy;
        let force = u * j.maxForce;
        if (u > 0 && vu > j.maxSpeed) force = 0;
        if (u < 0 && vu < -j.maxSpeed) force = 0;
        applyImpulse(A, -force * DT * ux, -force * DT * uy, pax - A.x, pay - A.y);
        applyImpulse(B, force * DT * ux, force * DT * uy, pbx - B.x, pby - B.y);
      }
    }
  }

  for (const b of f.bodies) computeBounds(b);
  const contacts = [];
  const nb = f.bodies.length;
  for (let i = 0; i < nb; i++) {
    const A = f.bodies[i];
    for (let s = 0; s < f.stage.length; s++) {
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

  for (let it = 0; it < ITER; it++) {
    for (let c = 0; c < contacts.length; c++) solveContact(contacts[c][0], contacts[c][1], contacts[c][2], f);
    for (let ji = 0; ji < f.joints.length; ji++) solveJoint(f.joints[ji], f);
  }

  for (const b of f.bodies) {
    if (b.static) continue;
    b.x += b.vx * DT; b.y += b.vy * DT; b.a = wrap(b.a + b.w * DT);
  }

  // Physical joint stress & breakage (only from genuine external blows / violent slams, after 0.8s spawn settle)
  if (f.t > 0.8) {
    let snapped = false;
    for (const j of f.joints) {
      if (j.broken) continue;
      const bot = j.side >= 0 ? f.bots[j.side] : null;
      const shocked = !bot || (f.t - bot.hitT < 0.28) || j.type === 'clamp';
      const netF = Math.hypot(j.sumJx, j.sumJy) / DT;
      const netT = Math.abs(j.sumJt) / DT;
      const load = Math.max(netF / j.breakF, netT / j.breakT);
      j.stress = Math.max(j.stress * 0.90, shocked ? load : load * 0.25);
      if (shocked) {
        if (load > 2.3) j.wear = 1.0;
        else if (load > 0.85) j.wear += (load - 0.85) * 0.45;
      }
      if (j.wear >= 1.0) {
        j.broken = true; snapped = true;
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
  for (const bot of f.bots) {
    for (const cl of bot.clamps) {
      if (cl.detached) continue;
      const want = !!(bot.act.clamps && bot.act.clamps[cl.id]);
      cl.clampOn = want;
      if (!want && cl.clampedJoint && !cl.clampedJoint.broken) {
        cl.clampedJoint.broken = true;
        cl.clampedJoint = null;
        f.events.push({ e: 'release', x: cl.x, y: cl.y });
      } else if (want && (!cl.clampedJoint || cl.clampedJoint.broken)) {
        // Grab nearest touching enemy body, loose boulder/debris, or stage edge!
        let best = null, bd = 26;
        for (const cand of f.bodies) {
          if (cand === cl || (cand.treeId > 0 && cand.treeId === cl.treeId)) continue;
          const rad = cand.shape === 'circle' || cand.shape === 'wheel' ? cand.r : Math.hypot(cand.hw, cand.hh);
          const d = Math.hypot(cand.x - cl.x, cand.y - cl.y) - rad;
          if (d < bd) { bd = d; best = cand; }
        }
        if (best) {
          const gj = makeClampJoint(cl, best);
          cl.clampedJoint = gj;
          f.joints.push(gj);
          f.events.push({ e: 'grab', x: cl.x, y: cl.y });
        }
      }
    }
  }
}

export function createFight(A, B, seed, opts = {}) {
  const f = {
    seed, r: rng(seed), tick: 0, t: 0,
    tier: opts.tier ?? 0,
    gooY: H - 16, floodAt: opts.floodAt ?? 32, maxT: opts.maxT ?? 60,
    stage: [], bodies: [], joints: [], bots: [], events: [],
    nextDebrisId: 1, sparkCd: 0, result: null,
  };
  buildStage(f, f.tier);
  f.bots.push(spawnBot(f, A, 0), spawnBot(f, B, 1));
  return f;
}

export function observe(f, side) {
  const me = f.bots[side], foe = f.bots[1 - side];
  const view = b => ({
    side: b.side, x: b.core.x, y: b.core.y, vx: b.core.vx, vy: b.core.vy, a: b.core.a, w: b.core.w,
    stillT: b.stillT,
    intactFrac: b.bodies.filter(p => !p.detached).reduce((s, p) => s + p.m, 0) / b.initMass,
    parts: Object.fromEntries(b.bodies.map(p => [p.id, { x: p.x, y: p.y, vx: p.vx, vy: p.vy, a: p.a, w: p.w, detached: p.detached, holding: !!(p.clampedJoint && !p.clampedJoint.broken) }])),
    joints: Object.fromEntries(b.joints.map(j => [j.id, { broken: j.broken, wear: j.wear, relA: wrap((j.B.a - j.A.a) - j.refAngle), relW: j.B.w - j.A.w }])),
  });
  const loose = f.bodies.filter(b => b.side < 0 || b.detached).map(b => ({ id: b.id, x: b.x, y: b.y, vx: b.vx, vy: b.vy, r: b.r || b.hw }));
  return [view(me), view(foe), { t: f.t, gooY: f.gooY, edges: f.stageEdges, tier: f.tier, loose }];
}

export function decide(f, bots) {
  for (let s = 0; s < 2; s++) {
    const b = f.bots[s];
    if (!b.alive || !bots[s].program) continue;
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

  // Apply current raw-force motor commands & clamps
  for (const bot of f.bots) {
    const sg = bot.side === 0 ? 1 : -1;
    const motors = bot.act.motors || {};
    for (const j of bot.joints) {
      if (j.broken || !JOINT_TYPES[j.type]?.controllable) continue;
      const raw = motors[j.id];
      // Mirror hinge torque sign for side 1 so programs always write "facing right"!
      j.input = Number.isFinite(raw) ? (j.type === 'piston' ? raw : sg * raw) : 0;
    }
  }
  updateClamps(f);

  for (let s = 0; s < SUBSTEPS; s++) stepSub(f);

  // Clean up debris that fell far off-screen
  for (const b of f.bodies) {
    if (b.detached && b.y > H + 120) { b.vx = 0; b.vy = 0; b.w = 0; }
  }

  // Check Ring-out & 8-second Immobilization Count-out
  for (const bot of f.bots) {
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
    if (bot.stillT >= 8.0) {
      bot.alive = false;
      bot.cause = 'immobilized (8s count-out)';
      f.events.push({ e: 'ko', x: c.x, y: c.y });
    }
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
  const f = createFight(A, B, seed, opts), bots = [A, B];
  while (!f.result) {
    if (f.tick % DECIDE_EVERY === 0) decide(f, bots);
    step(f);
  }
  const intact = f.bots.map(b => +(b.bodies.filter(p => !p.detached).reduce((s, p) => s + p.m, 0) / b.initMass).toFixed(2));
  const snaps = f.bots.map(b => b.joints.filter(j => j.broken).length);
  return { ...f.result, ticks: f.tick, intact, snaps };
}
