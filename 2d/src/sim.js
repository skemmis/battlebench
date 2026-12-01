// BattleBench 2D sim core. Pure, seeded, no dependencies. Runs in Node and the browser.
// Units: 1 terrain cell = 1 unit. y points down. Angles in radians, 0 = +x, -PI/2 = up.

export const W = 640, H = 360, CELL = 6, PR = 3, HZ = 60, DT = 1 / 60, GRAV = 220;
export const BUDGET = 100, GX = 4, GY = 2, DECIDE_EVERY = 6, MAX_SPECIAL = 10, SWING = 0.45;
const TAU = Math.PI * 2;
const DX = [], DY = [];
for (let k = 0; k < 8; k++) { DX.push(Math.cos(k * TAU / 8)); DY.push(Math.sin(k * TAU / 8)); }

export function wrap(a) { while (a > Math.PI) a -= TAU; while (a < -Math.PI) a += TAU; return a; }
const clamp = (v, lo, hi) => v < lo ? lo : v > hi ? hi : v;

export function rng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6D2B79F5) >>> 0; let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// mode: passive parts always work; hold parts work while used; fire parts trigger then cool down.
// dir: the part has a facing. aim: it can swing a little (SWING, about 25 degrees) either side of its facing. Everything else points where it is mounted.
// drain: battery used per second while on. energy: battery used per shot. shape: big = 2 by 2, long = 2 cells along its facing,
// tall = 2 cells across its facing, down = 2 cells downward. Structure parts are unlimited; a bot may carry at most MAX_SPECIAL others.
export const PARTS = {
  core:     { cost: 0,  mass: 3,   hp: 150, group: 'core', what: 'The brain, with a small battery and two booster kicks. Its 150 health is the health of the whole bot.' },
  // structure: as many as the grid and budget allow
  frame:    { cost: 1,  mass: 1,   hp: 30,  group: 'structure', what: 'Cheap light filler that joins parts.' },
  armor:    { cost: 3,  mass: 4,   hp: 60,  group: 'structure', shape: 'tall', what: 'Soaks up hits itself instead of the bot losing health, until it breaks off. Shields what sits behind it from blasts.' },
  ballast:  { cost: 2,  mass: 10,  hp: 60,  group: 'structure', shape: 'long', what: 'Dead weight. Lowers the balance point and resists shoves, but slows you down.' },
  // getting around
  wheel:    { cost: 5,  mass: 1.5, hp: 35,  group: 'move', what: 'Drives along any surface it touches. More weight per wheel means slower.' },
  leg:      { cost: 5,  mass: 1.5, hp: 35,  group: 'move', shape: 'down', what: 'Walks slowly and hops high. Heavy bots hop lower.' },
  thruster: { cost: 7,  mass: 1.5, hp: 25,  group: 'move', mode: 'hold', drain: 22, dir: true, shape: 'long', what: 'Pushes where it points, from where it is mounted. Hungry for battery.' },
  balloon:  { cost: 7,  mass: 0.6, hp: 14,  group: 'move', shape: 'big', what: 'Lifts 15 mass. Big, pops easily (especially to fire), and the wind pushes it.' },
  gyro:     { cost: 5,  mass: 2,   hp: 30,  group: 'move', what: 'Holds the body firmly at any angle you ask for. Without one the core only leans gently upright.' },
  drill:    { cost: 7,  mass: 3,   hp: 50,  group: 'move', mode: 'hold', drain: 10, dir: true, shape: 'long', what: 'Chews through ground and whatever else is in front of it.' },
  // shooting
  lobber:   { cost: 10, mass: 3.5, hp: 40,  group: 'shoot', mode: 'fire', cd: 1.5, energy: 10, dir: true, aim: true, shape: 'long', what: 'Arcing shell, medium blast. Kicks back hard where it is mounted.' },
  grenade:  { cost: 9,  mass: 2,   hp: 30,  group: 'shoot', mode: 'fire', cd: 2.5, energy: 14, dir: true, aim: true, what: 'Bounces, big blast after 2.5 s or on a bot.' },
  hook:     { cost: 7,  mass: 2,   hp: 30,  group: 'shoot', mode: 'fire', cd: 2.5, energy: 10, dir: true, aim: true, shape: 'long', what: 'Grappling hook. Yanks an enemy, keg, boulder or crate toward you, or pulls you toward the ground it bites.' },
  // hand to hand
  flamer:   { cost: 8,  mass: 2,   hp: 30,  group: 'melee', mode: 'hold', drain: 14, dir: true, shape: 'long', what: 'Short flamethrower, fixed where it points. Steady damage up close, pops balloons fast, lights kegs, melts ice, and burns your own parts if they are in the way.' },
  glove:    { cost: 7,  mass: 2,   hp: 40,  group: 'melee', mode: 'fire', cd: 1.2, energy: 7, dir: true, what: 'Close-range punch. Little damage, huge shove.' },
  spike:    { cost: 4,  mass: 1.5, hp: 50,  group: 'melee', what: 'Hurts on contact, more at speed.' },
  scoop:    { cost: 5,  mass: 2.5, hp: 50,  group: 'melee', shape: 'long', what: 'Wide wedge. Slides on ground and flips up whatever it touches.' },
  // building and defence
  girder:   { cost: 6,  mass: 1.5, hp: 25,  group: 'build', mode: 'fire', cd: 3, energy: 14, free: true, shape: 'long', what: 'Places an angled beam of new ground: aim ahead/down for a bridge or ramp, aim up for an angled roof.' },
  icer:     { cost: 6,  mass: 2,   hp: 30,  group: 'build', mode: 'fire', cd: 2, energy: 11, free: true, shape: 'tall', what: 'Freezes an ice wall ahead, or aim down to freeze a slick skating patch on the floor. Ice shatters and melts under fire.' },
  plate:    { cost: 6,  mass: 3,   hp: 80,  group: 'defend', dir: true, shape: 'tall', what: 'Wide shield. Bounces shells back the way it faces and soaks hits like armor.' },
  bubble:   { cost: 8,  mass: 1.5, hp: 30,  group: 'defend', mode: 'hold', drain: 12, shape: 'big', what: 'Soaks up 40 damage for the whole bot. Takes 0.7 s to come up, and no weapon works while it is charging or up.' },
  battery:  { cost: 5,  mass: 3,   hp: 30,  group: 'power', shape: 'tall', what: 'Adds 50 to the shared battery and recharges it faster. Heavy.' },
};
const axis = deg => { const d = (deg || 0) * Math.PI / 180, c = Math.cos(d), s = Math.sin(d); return Math.abs(c) >= Math.abs(s) - 1e-9 ? [c >= 0 ? 1 : -1, 0] : [0, s > 0 ? 1 : -1]; };
// Grid cells a part fills, as offsets from where it is placed (bot drawn facing right).
export function cellsOf(p) {
  const sh = PARTS[p.t] && PARTS[p.t].shape; if (!sh) return [[0, 0]];
  if (sh === 'big') return [[0, 0], [1, 0], [0, -1], [1, -1]];
  if (sh === 'down') return [[0, 0], [0, 1]];
  const [ux, uy] = axis(p.dir);
  return sh === 'long' ? [[0, 0], [ux, uy]] : [[0, 0], ux ? [0, -1] : [1, 0]];
}

export function validateBuild(b) {
  const errors = []; let cost = 0, cores = 0, special = 0; const seen = new Map();
  if (!b || !Array.isArray(b.parts)) return { ok: false, errors: ['no parts list'], cost: 0 };
  for (const p of b.parts) {
    const d = PARTS[p.t];
    if (!d) { errors.push('unknown part ' + p.t); continue; }
    if (!Number.isInteger(p.x) || !Number.isInteger(p.y)) { errors.push(p.t + ' is not on the grid'); continue; }
    for (const [ox, oy] of cellsOf(p)) {
      const x = p.x + ox, y = p.y + oy, k = x + ',' + y;
      if (Math.abs(x) > GX || Math.abs(y) > GY) errors.push(p.t + ' is off the 9 by 5 grid');
      if (seen.has(k)) errors.push('two parts share cell ' + k);
      seen.set(k, p);
    }
    cost += d.cost; if (p.t === 'core') cores++; else if (d.group !== 'structure') special++;
  }
  if (cores !== 1) errors.push('needs exactly one core');
  if (cost > BUDGET) errors.push('costs ' + cost + ', over the budget of ' + BUDGET);
  if (special > MAX_SPECIAL) errors.push(special + ' specialty parts, over the limit of ' + MAX_SPECIAL);
  if (cores === 1) {
    const core = b.parts.find(p => p.t === 'core'), reach = new Set(), stack = [core.x + ',' + core.y];
    while (stack.length) {
      const k = stack.pop(); if (reach.has(k) || !seen.has(k)) continue; reach.add(k); const [x, y] = k.split(',').map(Number);
      for (const [ax, ay] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) stack.push((x + ax) + ',' + (y + ay));
    }
    if (reach.size !== seen.size) errors.push('some parts do not connect to the core');
  }
  return { ok: errors.length === 0, errors, cost, special };
}

// ---------- terrain ----------
function sol(f, x, y) { x = Math.floor(x); y = Math.floor(y); return x >= 0 && x < W && y >= 0 && y < H && f.terrain[y * W + x] !== 0; }
export function ground(f, x) {
  x = Math.floor(x); if (x < 0 || x >= W) return H + 100;
  const T = f.terrain; for (let y = 0; y < H; y++) if (T[y * W + x]) return y; return H + 100;
}
function carve(f, cx, cy, R) {
  const T = f.terrain, x0 = Math.max(0, Math.floor(cx - R)), x1 = Math.min(W - 1, Math.ceil(cx + R));
  const y0 = Math.max(0, Math.floor(cy - R)), y1 = Math.min(H - 1, Math.ceil(cy + R)), R2 = R * R;
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
    const i = y * W + x; if (T[i] && T[i] !== 2 && (x - cx) * (x - cx) + (y - cy) * (y - cy) <= R2) T[i] = 0;
  }
  f.terrainDirty = true;
}
// Blast craters are wide and shallow, so they shape the ground without trapping whatever drives through.
function crater(f, cx, cy, R) {
  const T = f.terrain, ry = R * 0.42, x0 = Math.max(0, Math.floor(cx - R)), x1 = Math.min(W - 1, Math.ceil(cx + R)), y0 = Math.max(0, Math.floor(cy - ry)), y1 = Math.min(H - 1, Math.ceil(cy + ry));
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) { const i = y * W + x, ex = (x - cx) / R, ey = (y - cy) / ry; if (T[i] && T[i] !== 2 && ex * ex + ey * ey <= 1) T[i] = 0; }
  f.terrainDirty = true;
}
function ray(f, x, y, a, max) {
  const c = Math.cos(a), s = Math.sin(a);
  for (let t = 0; t < max; t += 1.5) if (sol(f, x + c * t, y + s * t)) return t;
  return max;
}

export function floorAt(f, x, y) {
  x = Math.floor(x); if (x < 0 || x >= W) return H + 100;
  const T = f.terrain; for (let yy = Math.max(0, Math.floor(y)); yy < H; yy++) if (T[yy * W + x]) return yy; return H + 100;
}
export const MAP_TYPES = ['island', 'towers', 'cavern', 'ziggurat', 'islets', 'bridge', 'mountain'];

function genMap(f, forceType) {
  const r = f.r, T = f.terrain;
  const type = f.mapType = forceType || MAP_TYPES[(r() * MAP_TYPES.length) | 0];
  const air = f.air = new Int16Array(W); // a row of open air above the main floor in each column
  const col = (x, y0, y1, t) => { x |= 0; if (x < 0 || x >= W) return; for (let y = Math.max(0, y0 | 0); y < Math.min(H, y1 | 0); y++) T[y * W + x] = t; };
  const plank = (xa, ya, xb, yb, th) => { for (let x = xa; x <= xb; x++) { const y = ya + (yb - ya) * (x - xa) / Math.max(1, xb - xa); col(x, y, y + th, 1); } };
  const metal = (cx, cy, hw) => { for (let x = cx - hw; x < cx + hw; x++) col(x, cy, cy + 4, 2); };
  const p1 = r() * TAU, p2 = r() * TAU, f1 = 1 + r() * 1.5, f2 = 3 + r() * 2;
  const wob = (x, amp) => amp * Math.sin(x / 520 * TAU * f1 + p1) + amp * 0.5 * Math.sin(x / 520 * TAU * f2 + p2);
  let spawn = [0.22, 0.78], x0 = 50 + ((r() * 25) | 0), x1 = W - 50 - ((r() * 25) | 0);
  const span = () => x1 - x0;
  if (type === 'island') {
    const sub = (r() * 4) | 0;
    for (let x = x0; x <= x1; x++) {
      const u = (x - x0) / span(), bump = (c, wd) => Math.exp(-(((u - c) / wd) ** 2));
      let y = 215 + wob(x, 3);
      if (sub === 0) y += 18 * bump(.5, .12) - 42 * (bump(.24, .1) + bump(.76, .1));
      if (sub === 1) y += 14 - 46 * ((Math.abs(u - .5) * 2) ** 2);
      if (sub === 2) y -= 46 * bump(.5, .15);
      if (sub === 3) y -= 22 * bump(.5, .3);
      const e = Math.min(u, 1 - u); col(x, y, y + 20 + 120 * Math.sqrt(Math.min(1, e * 3.5)), 1);
    }
    if (r() < .6) metal((x0 + (.34 + r() * .32) * span()) | 0, (112 + r() * 45) | 0, 22);
  } else if (type === 'towers') {
    const tops = [205 + r() * 20, 170 + r() * 30, 205 + r() * 20], xs = [[x0, x0 + 135], [W / 2 - 50, W / 2 + 50], [x1 - 135, x1]];
    xs.forEach(([a, b], i) => { for (let x = a; x <= b; x++) col(x, tops[i] + wob(x, 1.5), H, 1); });
    plank(xs[0][1] - 4, tops[0], xs[1][0] + 4, tops[1], 4); plank(xs[1][1] - 4, tops[1], xs[2][0] + 4, tops[2], 4);
    spawn = [0.14, 0.86];
  } else if (type === 'cavern') {
    x0 = 40; x1 = W - 40;
    for (let x = x0; x <= x1; x++) {
      const u = (x - x0) / span(), e = Math.min(u, 1 - u);
      col(x, 250 + wob(x, 3) - 30 * Math.exp(-(((u - .5) / .12) ** 2)), H, 1);
      const st = Math.max(0, Math.sin(x * 0.11 + p1) * Math.sin(x * 0.043 + p2)) ** 3 * 55;
      if (e > 0.04) col(x, 70 - 14 * Math.sqrt(Math.min(1, e * 6)), 128 + wob(x, 6) + st, 1);
    }
    for (let x = W / 2 - 28; x < W / 2 + 28; x++) col(x, 0, 200, 0); // a skylight
  } else if (type === 'ziggurat') {
    const steps = 3, sw = 46, ramp = 44, base = 262;
    for (let x = x0; x <= x1; x++) {
      const d = Math.abs(x - W / 2), from = span() / 2 - d; let lvl = from / (sw + ramp), fl = Math.floor(lvl), fr = (lvl - fl) * (sw + ramp);
      let h = Math.min(fl, steps) * 30 + (fl < steps ? Math.max(0, fr - sw) / ramp * 30 : 0);
      col(x, base - h + wob(x, 2), H, 1);
    }
    metal(x0 + 70, 150, 26); metal(x1 - 70, 150, 26);
    spawn = [0.08, 0.92];
  } else if (type === 'islets') {
    const n = 5, cs = [];
    for (let i = 0; i < n; i++) { const cx = x0 + 45 + i * (span() - 90) / (n - 1), cy = (i === 0 || i === n - 1) ? 225 : 175 + r() * 75; cs.push([cx, cy]);
      for (let x = cx - 44; x <= cx + 44; x++) { const k = Math.sqrt(Math.max(0, 1 - ((x - cx) / 44) ** 2)); col(x, cy - 6 * k + wob(x, 2), cy + 30 * k, 1); } }
    for (let i = 0; i < n - 1; i++) if (i === 0 || i === n - 2 || r() < .6) plank((cs[i][0] + 38) | 0, cs[i][1] - 4, (cs[i + 1][0] - 38) | 0, cs[i + 1][1] - 4, 3);
    spawn = [0.08, 0.92];
  } else if (type === 'bridge') {
    for (let x = x0; x <= x0 + 125; x++) col(x, 200 + wob(x, 2), H, 1);
    for (let x = x1 - 125; x <= x1; x++) col(x, 200 + wob(x, 2), H, 1);
    for (let x = x0 + 120; x <= x1 - 120; x++) { const u = (x - x0 - 120) / (span() - 240), y = 201 + 26 * Math.sin(u * Math.PI); col(x, y, y + 5, 1); }
    metal(W / 2 - 80, 130, 24); metal(W / 2 + 80, 130, 24);
    spawn = [0.1, 0.9];
  } else { // mountain
    const peak = 110 + r() * 25, px = W / 2 + (r() - .5) * 60;
    for (let x = x0; x <= x1; x++) { const d = Math.abs(x - px), y = Math.max(peak, Math.min(238, peak + (d - 10) * 0.6)) + wob(x, 3); const u = (x - x0) / span(), e = Math.min(u, 1 - u); col(x, y, y + 20 + 200 * Math.sqrt(Math.min(1, e * 3.5)), 1); }
    spawn = [0.1, 0.9];
  }
  const at = u => x0 + u * span();
  for (let x = 0; x < W; x++) { let y = type === 'cavern' ? 205 : 0; air[x] = y; }
  const surf = f.surf = x => floorAt(f, x, air[Math.max(0, Math.min(W - 1, x | 0))]);
  // One headline condition per arena, so a viewer (and a designer) can tell what this round is about.
  const pool = ['calm', 'wind', 'kegs', 'boulder', 'mines', 'fan', 'vent', 'storm'];
  const pick = f.hazard || pool[(r() * pool.length) | 0], wsign = r() < .5 ? -1 : 1, wmag = 30 + r() * 25;
  f.hazards = f.noHazards || pick === 'calm' ? [] : [pick];
  f.wind = f.hazards[0] === 'wind' ? Math.round(wsign * wmag) : 0;
  const spot = () => { for (let k = 0; k < 20; k++) { const u = .08 + r() * .84, x = at(u) | 0; if (Math.abs(u - spawn[0]) > .07 && Math.abs(u - spawn[1]) > .07 && surf(x) < H - 20) return x; } return at(.5) | 0; };
  const prop = (kind, x) => {
    const k = kind === 'keg' ? { r: 4.5, m: 5, hp: 8 } : { r: 7, m: 14, hp: 1e9 };
    f.props.push({ kind, x, y: surf(x) - k.r - 1, vx: 0, vy: 0, a: 0, w: 0, m: k.m, I: k.m * k.r * k.r / 2, r: k.r, hp: k.hp, alive: true });
  };
  for (const h of f.hazards) {
    if (h === 'kegs') for (let i = 0; i < 4; i++) prop('keg', spot());
    if (h === 'boulder') for (let i = 0; i < 2; i++) prop('boulder', spot());
    if (h === 'mines') for (let i = 0; i < 3; i++) { const x = spot(); f.mines.push({ x, y: surf(x) - 2, owner: -1, age: 9 }); }
    if (h === 'pads') for (let i = 0; i < 2; i++) { const x = spot(); f.pads.push({ x, y: surf(x), w: 18 }); }
    if (h === 'fan') { const x = at(.3 + r() * .4); f.fans.push({ x0: x - 30, x1: x + 30, y0: 30, y1: 300, ax: r() < .5 ? -150 : 150 }); }
    if (h === 'vent') for (let i = 0; i < 2; i++) { const x = spot(); f.vents.push({ x, y: surf(x), period: 4, phase: r() * 4, on: false }); }
    if (h === 'storm') f.storm = true;
  }
  // power-ups: one station near the middle that restocks, plus air drops through the fight
  { const x = at(.42 + r() * .16) | 0; f.stations.push({ x, kind: r() < .5 ? 'health' : 'energy', next: 5, crate: null }); }
  f.spawnX = [at(spawn[0]), at(spawn[1])];
  f.island = [x0, x1];
}

// ---------- bots ----------
function makeBot(f, build, side) {
  const parts = [], mk = (i, p, def, d, x, y, root, mass) => ({ i, t: p.t, def, root, mass, gx: side ? -x : x, gy: y, dir: side ? Math.PI - d : d, hp: def.hp, cd: 0, hit: 0, touch: 0, on: false, alive: true, lx: 0, ly: 0, wx: 0, wy: 0, sx: 0, sy: 0, n: 1, bl: 0, dn: 0 });
  build.parts.forEach((p, i) => { const def = PARTS[p.t], cs = cellsOf(p), root = mk(i, p, def, (p.dir || 0) * Math.PI / 180, p.x, p.y, null, def.mass / cs.length); root.n = cs.length;
    for (const [ox, oy] of cs) { root.sx += (side ? -ox : ox) * CELL / cs.length; root.sy += oy * CELL / cs.length; } parts.push(root); });
  // the extra cells of bigger parts ride along as shadows of their part: same type, shared health
  build.parts.forEach((p, i) => { const cs = cellsOf(p), root = parts[i]; for (let k = 1; k < cs.length; k++) parts.push(mk(-1 - parts.length, p, root.def, (p.dir || 0) * Math.PI / 180, p.x + cs[k][0], p.y + cs[k][1], root, root.mass)); });
  const b = { side, name: build.name || ('Bot ' + side), parts, core: parts.find(p => p.t === 'core'), x: 0, y: 0, vx: 0, vy: 0, a: 0, w: 0, m: 1, I: 1, m0: 1, I0: 1, rad: 1, cx: 0, cy: 0,
    energy: 0, energyMax: 50, regen: 8, wheels: 0, legs: 0, fired: {}, picked: 0, shield: 0, shieldMax: 0, shieldOn: false, shieldT: 0, shieldBusy: false, grounded: false, jumpCd: 0, padCd: 0, coyote: 0, jet: false, boosts: 2, boostT: 0, flame: 0, hitT: -9, landT: -9, alive: true, cause: '', how: '', dirty: false, act: {}, err: null };
  recompute(f, b, true);
  b.shield = b.shieldMax; b.energy = b.energyMax;
  let low = 0; for (const p of parts) low = Math.max(low, p.ly);
  b.x = f.spawnX[side]; b.y = f.surf(b.x) - low - PR - 3;
  partsWorld(b);
  return b;
}
function recompute(f, b, first) {
  const live = new Map(); for (const p of b.parts) if (p.alive) live.set(p.gx + ',' + p.gy, p);
  if (b.core.alive) {
    const reach = new Set(), stack = [b.core];
    while (stack.length) {
      const p = stack.pop(); if (reach.has(p)) continue; reach.add(p);
      for (const [ax, ay] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { const q = live.get((p.gx + ax) + ',' + (p.gy + ay)); if (q) stack.push(q); }
    }
    for (const p of live.values()) if (!reach.has(p)) { p.alive = false; f.events.push({ e: 'break', x: p.wx, y: p.wy, t: p.t, side: b.side }); }
  }
  let m = 0, cx = 0, cy = 0, sh = 0, bat = 0, wh = 0, lg = 0;
  for (const p of b.parts) if (p.alive) { m += p.mass; cx += p.mass * p.gx * CELL; cy += p.mass * p.gy * CELL; if (p.t === 'bubble') sh += 40; if (p.t === 'battery') bat++; if (p.t === 'wheel') wh++; if (p.t === 'leg' && !p.root) lg++; }
  if (m <= 0) { m = 1; }
  cx /= m; cy /= m;
  if (!first) {
    const ox = cx - b.cx, oy = cy - b.cy, c = Math.cos(b.a), s = Math.sin(b.a), wx = ox * c - oy * s, wy = ox * s + oy * c;
    b.vx -= b.w * wy; b.vy += b.w * wx; b.x += wx; b.y += wy;
  }
  b.cx = cx; b.cy = cy;
  let I = 0, rad = 0;
  for (const p of b.parts) if (p.alive) { p.lx = p.gx * CELL - cx; p.ly = p.gy * CELL - cy; const d2 = p.lx * p.lx + p.ly * p.ly; I += p.mass * (d2 + PR * PR / 2); rad = Math.max(rad, Math.sqrt(d2)); }
  b.m0 = b.m = m; b.I0 = b.I = Math.max(I, 1); b.rad = rad + PR; b.shieldMax = sh; b.shield = Math.min(b.shield, sh); b.dirty = false;
  b.energyMax = 50 + 50 * bat; b.regen = 8 + 3 * bat; b.energy = Math.min(b.energy, b.energyMax); b.wheels = wh; b.legs = lg;
}
function partsWorld(b) {
  const c = Math.cos(b.a), s = Math.sin(b.a);
  for (const p of b.parts) if (p.alive) { p.wx = b.x + p.lx * c - p.ly * s; p.wy = b.y + p.lx * s + p.ly * c; }
}
function impulse(b, jx, jy, px, py) { b.vx += jx / b.m; b.vy += jy / b.m; b.w += ((px - b.x) * jy - (py - b.y) * jx) / b.I; }

function damage(f, b, p, d, from) {
  if (p.root) p = p.root;
  // Armor, plates, and balloons take hits themselves until they break/pop. Hits on other limbs transfer 0.7x to the core; direct core hits deal 1.0x.
  if (p.t !== 'armor' && p.t !== 'plate' && p.t !== 'balloon') { if (p.t !== 'core') d *= 0.7; p = b.core; }
  if (!p.alive || d <= 0 || !b.alive) return;
  if (b.shieldOn && b.shield > 0) { const a = Math.min(b.shield, d); b.shield -= a; d -= a; if (d <= 0) return; }
  p.hp -= d; if (from >= 0 && from !== b.side) f.dmg[from] += d;
  if (p.hp <= 0) {
    p.alive = false; b.dirty = true; f.events.push({ e: 'break', x: p.wx, y: p.wy, t: p.t, side: b.side });
    if (p.n > 1) for (const q of b.parts) if (q.root === p) q.alive = false;
    if (p.t === 'core') { b.alive = false; b.cause = 'destroyed'; }
  }
}

// One circle of a body against the terrain. Returns true on contact.
function hitTerrain(f, b, p, cx, cy, rad, mu, drive) {
  let nx = 0, ny = 0, c = 0;
  for (let k = 0; k < 8; k++) if (sol(f, cx + DX[k] * rad, cy + DY[k] * rad)) { nx -= DX[k]; ny -= DY[k]; c++; }
  const cs = sol(f, cx, cy);
  if (!c && !cs) return false;
  const l = Math.hypot(nx, ny);
  if (l < 1e-3) { nx = 0; ny = -1; } else { nx /= l; ny /= l; }
  let depth, t = 0;
  if (cs) { while (t < 14 && sol(f, cx + nx * t, cy + ny * t)) t += 1; depth = rad + t; }
  else { while (t < rad && !sol(f, cx - nx * t, cy - ny * t)) t += 0.5; depth = rad - t; }
  if (depth <= 0) return false;
  const corr = Math.max(0, depth - 0.15) * 0.4; b.x += nx * corr; b.y += ny * corr;
  const px = cx - nx * rad, py = cy - ny * rad, rx = px - b.x, ry = py - b.y;
  let vpx = b.vx - b.w * ry, vpy = b.vy + b.w * rx;
  const vn = vpx * nx + vpy * ny, rn = rx * ny - ry * nx, kn = 1 / b.m + rn * rn / b.I;
  let j = 0, pad = false;
  for (const q of f.pads) if (Math.abs(px - q.x) < q.w / 2 && Math.abs(py - q.y) < 6) { pad = true; break; }
  if (pad) { if (vn < 240) { j = (240 - vn) / kn; if (b.padCd !== undefined && b.padCd <= 0) { b.padCd = 0.3; f.events.push({ e: 'boing', x: px, y: py }); } } }
  else if (vn < 0) { j = -(1 + (vn < -70 ? 0.3 : 0)) * vn / kn; if (vn < -150 && p && f.t - b.landT > 0.3) { b.landT = f.t; damage(f, b, p, (-vn - 150) * 0.1, -1); } }
  if (j) { b.vx += j * nx / b.m; b.vy += j * ny / b.m; b.w += rn * j / b.I; }
  const tx = -ny, ty = nx; vpx = b.vx - b.w * ry; vpy = b.vy + b.w * rx;
  const vt = vpx * tx + vpy * ty - drive, rt = rx * ty - ry * tx, kt = 1 / b.m + rt * rt / b.I;
  if (f.terrain[Math.floor(clamp(cy - ny * (rad + 1), 0, H - 1)) * W + Math.floor(clamp(cx - nx * (rad + 1), 0, W - 1))] === 4) mu *= 0.2;
  const mx = mu * (j + b.m * GRAV * DT * 0.5), jt = clamp(-vt / kt, -mx, mx);
  b.vx += jt * tx / b.m; b.vy += jt * ty / b.m; b.w += rt * jt / b.I;
  return true;
}

// Two circles of two bodies (bot parts or props). n points from B to A.
function circleHit(f, A, pa, B, pb, nx, ny, depth, px, py) {
  const wa = (1 / A.m) / (1 / A.m + 1 / B.m), c = depth * 0.5;
  A.x += nx * c * wa; A.y += ny * c * wa; B.x -= nx * c * (1 - wa); B.y -= ny * c * (1 - wa);
  const rax = px - A.x, ray_ = py - A.y, rbx = px - B.x, rby = py - B.y;
  const vn = ((A.vx - A.w * ray_) - (B.vx - B.w * rby)) * nx + ((A.vy + A.w * rax) - (B.vy + B.w * rbx)) * ny;
  if (vn >= 0) return;
  const ca = rax * ny - ray_ * nx, cb = rbx * ny - rby * nx, k = 1 / A.m + ca * ca / A.I + 1 / B.m + cb * cb / B.I;
  const ta = pa ? pa.t : A.kind, tb = pb ? pb.t : B.kind, closing = -vn;
  const e = (ta === 'bumper' || tb === 'bumper') ? 0.8 : 0.2, j = (1 + e) * closing / k;
  impulse(A, j * nx, j * ny, px, py); impulse(B, -j * nx, -j * ny, px, py);
  if (closing > 25) { if (pa) A.hitT = f.t; if (pb) B.hitT = f.t; }
  const special = (X, px_, Y, py_, sx, sy, tX, tY) => { // X's part type tX acts on Y
    if (tX === 'spike' && py_ && closing > 25 && px_.hit <= 0) { px_.hit = 0.35; damage(f, Y, py_, Math.min(40, 8 + (closing - 25) * 0.5), X.side); }
    if (tX === 'boulder' && py_ && closing > 40) damage(f, Y, py_, (closing - 40) * 0.5, -1);
    if (tX === 'drill' && py_ && (px_.root || px_).on) damage(f, Y, py_, 30 * DT, X.side);
    if (px_ && px_.hit <= 0 && closing > 8) {
      if (tX === 'bumper') { px_.hit = 0.3; impulse(Y, sx * 1800, sy * 1800 - 500, px, py); impulse(X, -sx * 400, -sy * 500, px, py); f.events.push({ e: 'boing', x: px, y: py }); }
      if (tX === 'scoop') { px_.hit = 0.6; impulse(Y, sx * 800, -3200, px, py); f.events.push({ e: 'boing', x: px, y: py }); }
    }
    if (tX === 'keg' && closing > 110 && X.alive) { X.alive = false; f.booms.push({ x: X.x, y: X.y, R: 20, D: 22, K: 2000, owner: -1, delay: 0 }); }
  };
  special(A, pa, B, pb, -nx, -ny, ta, tb); special(B, pb, A, pa, nx, ny, tb, ta);
}

// How much of a blast at (x, y) reaches part p: armor and plates in the way block most of it, anything else a little.
function shade(b, p, x, y) {
  const dx = p.wx - x, dy = p.wy - y, L2 = dx * dx + dy * dy; if (L2 < 1) return 1;
  const me = p.root || p; let k = 1;
  for (const q of b.parts) {
    if (!q.alive || q === me || q.root === me) continue;
    const t = ((q.wx - x) * dx + (q.wy - y) * dy) / L2; if (t <= 0 || t >= 1) continue;
    const ex = x + dx * t - q.wx, ey = y + dy * t - q.wy; if (ex * ex + ey * ey < 7) { if (q.t === 'armor' || q.t === 'plate') return 0.3; k = 0.7; }
  }
  return k;
}

function explode(f, x, y, R, D, K, owner) {
  crater(f, x, y, R * 0.8);
  f.events.push({ e: 'boom', x, y, r: R });
  for (const b of f.bots) {
    if (!b.alive || Math.hypot(b.x - x, b.y - y) > R + b.rad + PR) continue;
    let best = 0, bp = null;
    for (const p of b.parts) {
      if (!p.alive) continue;
      const fall = 1 - Math.hypot(p.wx - x, p.wy - y) / (R + PR); if (fall <= 0) continue;
      if (fall > best) { best = fall; bp = p; }
      const r = p.root || p, k = fall * shade(b, p, x, y), soak = r.t === 'armor' || r.t === 'plate' || r.t === 'balloon' ? r : b.core; if (k > soak.bl) soak.bl = k;
    }
    for (const p of b.parts) if (p.bl > 0) { const k = p.bl; p.bl = 0; damage(f, b, p, D * k, owner); }
    if (bp) {
      let nx = b.x - x, ny = b.y - y; const l = Math.hypot(nx, ny) || 1; nx /= l; ny = ny / l - 0.4; const l2 = Math.hypot(nx, ny) || 1;
      impulse(b, nx / l2 * K * best, ny / l2 * K * best, (bp.wx + b.x) / 2, (bp.wy + b.y) / 2); if (owner !== b.side) b.hitT = f.t;
    }
  }
  for (const q of f.props) {
    if (!q.alive) continue;
    const d = Math.hypot(q.x - x, q.y - y), fall = 1 - d / (R + q.r); if (fall <= 0) continue;
    const l = d || 1; impulse(q, (q.x - x) / l * K * 0.25 * fall, ((q.y - y) / l - 0.4) * K * 0.25 * fall, q.x, q.y);
    if (q.kind === 'keg') { q.hp -= D * fall; if (q.hp <= 0) { q.alive = false; f.booms.push({ x: q.x, y: q.y, R: 20, D: 22, K: 2000, owner, delay: 0.12 }); } }
  }
  for (const mn of f.mines) if (!mn.dead && Math.hypot(mn.x - x, mn.y - y) < R) { mn.dead = true; f.booms.push({ x: mn.x, y: mn.y, R: 16, D: 28, K: 1800, owner: mn.owner, delay: 0.1 }); }
}

const lobSpeed = pw => 60 + 270 * pw;
export function shellSpeed(pw) { return lobSpeed(clamp(pw, 0, 1)); }

// The working end of a part: the far cell of a long part, else the part itself.
function tip(b, p) { if (p.def.shape !== 'long') return [p.wx, p.wy]; const c = Math.cos(b.a), s = Math.sin(b.a); return [p.wx + 2 * (p.sx * c - p.sy * s), p.wy + 2 * (p.sx * s + p.sy * c)]; }
function fire(f, b, p, ang, pw, u, foe) {
  const c = Math.cos(ang), s = Math.sin(ang), [ox, oy] = tip(b, p), mx = ox + c * 5, my = oy + s * 5;
  const shell = (kind, speed, extra) => { f.shells.push(Object.assign({ kind, x: mx, y: my, vx: b.vx + c * speed, vy: b.vy + s * speed, owner: b.side, age: 0, src: p }, extra)); const kick = p.t === 'lobber' ? 250 + 450 * pw : 300; impulse(b, -c * kick, -s * kick, p.wx, p.wy); };
  switch (p.t) {
    case 'lobber': shell('shell', lobSpeed(pw)); break;
    case 'grenade': shell('grenade', lobSpeed(pw), { fuse: 2.5 }); break;
    case 'hook': shell('hook', 380); break;
    case 'icer': {
      const a = (typeof u === 'object' && isFinite(u.aim)) ? u.aim : (b.side ? Math.PI : 0), d = 16 + 24 * pw;
      const gx = Math.round(b.x + Math.cos(a) * (b.rad + d)), gy = Math.round(b.y + Math.sin(a) * (b.rad + d)); let made = 0;
      const base = floorAt(f, gx, gy - 15);
      if (Math.sin(a) > 0.35 && base - gy < 110) {
        // Aimed downward near ground: freeze a slick horizontal ice patch on the floor surface.
        for (let x = gx - 16; x < gx + 16; x++) {
          const fy = floorAt(f, x, base - 16); if (fy >= H) continue;
          for (let y = fy - 2; y < fy + 4; y++) {
            if (x < 0 || x >= W || y < 0 || y >= H) continue;
            const t = f.terrain[y * W + x]; if (t === 2 || t === 4) continue;
            let free = true; for (const o of f.bots) if (o.alive && Math.abs(o.x - x) < o.rad + 2 && Math.abs(o.y - y) < o.rad + 2) for (const q of o.parts) if (q.alive && Math.abs(q.wx - x) < PR + 1 && Math.abs(q.wy - y) < PR + 1) { free = false; break; }
            if (free && (t === 1 || t === 3 || y >= fy - 1)) { f.terrain[y * W + x] = 4; made++; }
          }
        }
      } else {
        // Standing ice wall on the ground below the aim point (or floating if over a gap).
        const top = base - gy < 110 ? base - 28 : gy - 14;
        for (let x = gx - 4; x < gx + 4; x++) for (let y = top; y < top + 28; y++) {
          if (x < 0 || x >= W || y < 0 || y >= H || f.terrain[y * W + x]) continue;
          let free = true; for (const o of f.bots) if (o.alive && Math.abs(o.x - x) < o.rad + 2 && Math.abs(o.y - y) < o.rad + 2) for (const q of o.parts) if (q.alive && Math.abs(q.wx - x) < PR + 1 && Math.abs(q.wy - y) < PR + 1) { free = false; break; }
          if (free) { f.terrain[y * W + x] = 4; made++; }
        }
      }
      if (!made) return false;
      f.terrainDirty = true; f.events.push({ e: 'ice', x: gx, y: gy }); break;
    }
    case 'glove': {
      const qx = mx + c * 8, qy = my + s * 8; let hit = false;
      for (const q of b.parts) if (q.alive && q !== p && Math.hypot(q.wx - (p.wx + c * 6), q.wy - (p.wy + s * 6)) < 3.5) { f.events.push({ e: 'punch', x: mx, y: my, a: ang, hit: false }); return true; } // its own part is in the way
      if (foe.alive) for (const q of foe.parts) if (q.alive && Math.hypot(q.wx - qx, q.wy - qy) < 11) { impulse(foe, c * 5000, s * 5000 - 1300, q.wx, q.wy); damage(f, foe, q, 14, b.side); foe.hitT = f.t; hit = true; break; }
      for (const q of f.props) if (q.alive && Math.hypot(q.x - qx, q.y - qy) < 9 + q.r) { impulse(q, c * 2500, s * 2500 - 600, q.x, q.y); hit = true; }
      impulse(b, -c * (hit ? 1500 : 400), -s * (hit ? 1500 : 400), p.wx, p.wy);
      f.events.push({ e: 'punch', x: qx, y: qy, a: ang, hit }); break;
    }
    case 'girder': {
      const a = (typeof u === 'object' && isFinite(u.aim)) ? u.aim : (b.side ? Math.PI : 0);
      const gx = Math.round(b.x + Math.cos(a) * 30), gy = Math.round(b.y + Math.sin(a) * 30);
      // Aim up -> angled roof perpendicular to aim; aim ahead/down -> bridge or climbable ramp along aim.
      let ba;
      if (Math.sin(a) < -0.35) ba = a + Math.PI / 2;
      else { const ca = Math.cos(a) >= 0 ? a : wrap(a - Math.PI); ba = clamp(ca, -0.55, 0.55); }
      const bc = Math.cos(ba), bs = Math.sin(ba);
      for (let ui = -36; ui <= 36; ui++) for (let vi = -3; vi <= 3; vi++) {
        const u_ = ui * 0.5, v_ = vi * 0.5;
        const x = Math.round(gx + u_ * bc - v_ * bs), y = Math.round(gy + u_ * bs + v_ * bc);
        if (x < 0 || x >= W || y < 0 || y >= H || f.terrain[y * W + x]) continue;
        let free = true; for (const o of f.bots) if (o.alive) for (const q of o.parts) if (q.alive && Math.abs(q.wx - x) < PR + 1 && Math.abs(q.wy - y) < PR + 1) free = false;
        if (free) f.terrain[y * W + x] = 3;
      }
      f.terrainDirty = true; break;
    }
  }
  return true;
}

function hold(f, b, p, ang, foe) {
  const c = Math.cos(ang), s = Math.sin(ang);
  const [fx, fy] = tip(b, p), inCone = (x, y, range, half) => { const dx = x - fx, dy = y - fy, d = Math.hypot(dx, dy); return d < range && d > 0.01 && (dx * c + dy * s) / d > Math.cos(half) ? d : -1; };
  switch (p.t) {
    case 'thruster': impulse(b, c * 4000 * DT, s * 4000 * DT, p.wx, p.wy); break;
    case 'bubble': b.shieldWant = true; break;
    case 'flamer': {
      let best = null, bd = 1e9; if (foe.alive) for (const q of foe.parts) if (q.alive) { const d = inCone(q.wx, q.wy, 38, 0.4); if (d >= 0 && d < bd) { bd = d; best = q; } }
      if (best) { damage(f, foe, best, (best.t === 'balloon' ? 56 : 28) * DT, b.side); }
      for (const q of b.parts) if (q.alive && q !== p && q.root !== p && inCone(q.wx, q.wy, 38, 0.4) >= 0) { damage(f, b, q, 14 * DT, -1); break; } // its own part is in the flame
      for (const q of f.props) if (q.alive && q.kind === 'keg' && inCone(q.x, q.y, 38, 0.4) >= 0) { q.hp -= 20 * DT; if (q.hp <= 0) { q.alive = false; f.booms.push({ x: q.x, y: q.y, R: 20, D: 22, K: 2000, owner: b.side, delay: 0 }); } }
      if (f.tick % 4 === 0) for (let t = 6; t < 38; t += 3) { const x = Math.floor(fx + c * t), y = Math.floor(fy + s * t); if (x >= 1 && x < W - 1 && y >= 1 && y < H - 1) { const T = f.terrain, i = y * W + x; if (T[i] === 4 || T[i + 1] === 4 || T[i - 1] === 4 || T[i + W] === 4 || T[i - W] === 4) { for (let yy = y - 2; yy <= y + 2; yy++) for (let xx = x - 2; xx <= x + 2; xx++) if (T[yy * W + xx] === 4) T[yy * W + xx] = 0; f.terrainDirty = true; break; } if (T[i]) break; } }
      p.ang = ang; break;
    }
    case 'drill': { const [ox, oy] = tip(b, p), x = ox + c * 5, y = oy + s * 5; if (sol(f, x, y)) carve(f, x, y, 4.5);
      if (foe.alive) for (const q of foe.parts) if (q.alive && Math.hypot(q.wx - x, q.wy - y) < 6) damage(f, foe, q, 30 * DT, b.side); break; }
  }
}

function stepBot(f, b) {
  const act = b.act || {}, use = act.use || {}, foe = f.bots[1 - b.side];
  b.shieldWant = false;
  if (b.jumpCd > 0) b.jumpCd -= DT; if (b.padCd > 0) b.padCd -= DT;
  // parts
  let gyros = 0, legsDown = 0;
  for (const p of b.parts) {
    if (!p.alive) continue;
    if (p.cd > 0) p.cd -= DT; if (p.hit > 0) p.hit -= DT;
    if (p.touch > 0) { p.touch--; if (p.t === 'leg') { const r = p.root || p; if (!r.dn) { r.dn = 1; legsDown++; } } }
    if (p.t === 'balloon') { const fade = clamp((p.wy - 85) / 65, 0, 1); impulse(b, f.wind * 1.2 * DT, -3.75 * GRAV * fade * DT, p.wx, p.wy); }
    if (p.root) continue;
    if (p.t === 'gyro') gyros++;
    p.on = false;
    const u = use[p.i]; if (!u) continue;
    const def = p.def, md = b.a + p.dir; let ang = md, pw = 1;
    if (typeof u === 'object') { if (def.aim && isFinite(u.aim)) ang = md + clamp(wrap(u.aim - md), -SWING, SWING); if (isFinite(u.power)) pw = clamp(u.power, 0, 1); }
    // every active part draws on the one shared battery
    if (b.shieldBusy && (def.group === 'shoot' || def.group === 'melee')) continue;
    if (def.mode === 'hold') { const need = def.drain * DT; if (b.energy >= need) { b.energy -= need; p.on = true; hold(f, b, p, ang, foe); } }
    else if (def.mode === 'fire' && p.cd <= 0 && b.energy >= def.energy) { if (fire(f, b, p, ang, pw, u, foe) !== false) { p.cd = def.cd; b.energy -= def.energy; b.fired[p.t] = (b.fired[p.t] || 0) + 1; } }
  }
  for (const p of b.parts) p.dn = 0;
  b.energy = Math.min(b.energyMax, b.energy + b.regen * DT);
  // The bubble is a commitment, not a reflex: it takes 0.7 s to come up, nothing can fire while it is charging or up, and it only refills while down.
  b.shieldT = b.shieldWant ? b.shieldT + DT : 0; b.shieldBusy = b.shieldWant;
  b.shieldOn = b.shieldT >= 0.7 && b.shield > 0;
  b.shield = b.shieldOn ? b.shield - 4 * DT : b.shieldWant ? b.shield : Math.min(b.shieldMax, b.shield + 4 * DT);
  // forces
  b.vy += GRAV * DT;
  if (gyros) { const tgt = isFinite(act.tilt) ? act.tilt : 0, want = 60 * wrap(tgt - b.a) - 10 * b.w; b.w += clamp(want * b.I0, -gyros * 150000, gyros * 150000) / b.I * DT; }
  // Without a gyro the core still leans gently toward upright: enough for a low, wide bot, not for a top-heavy one.
  else { const want = 60 * wrap(-b.a) - 10 * b.w; b.w += clamp(want * b.I0, -30000, 30000) / b.I * DT; }
  if (b.grounded) b.coyote = 9; else if (b.coyote > 0) b.coyote--;
  // Weight bites: the same hop, boost and motors move a heavy bot less.
  const lite = clamp(Math.sqrt(20 / b.m0), 0.5, 1.1);
  if (act.jump && (legsDown || b.coyote > 0) && b.jumpCd <= 0) { b.coyote = 0; const J = Math.min(170, 1400 * legsDown / b.m), dj = clamp(+act.drive || 0, -1, 1) * 55 * lite; b.vx += Math.sin(b.a) * J + dj; b.vy -= Math.cos(b.a) * J + (legsDown ? 0 : 125 * lite); b.jumpCd = 0.5; f.events.push({ e: 'hop', x: b.x, y: b.y }); }
  // Boosters, built into every core: two short mid-air kicks that each cost battery. They recharge one at a time on the ground.
  else if (act.jump && b.jumpCd <= 0 && b.boosts > 0 && b.energy >= 10) { b.boosts--; b.energy -= 10; b.jumpCd = 0.45; b.vy = Math.min(b.vy, 40) - 150 * lite; b.vx += clamp(+act.drive || 0, -1, 1) * 60 * lite; b.w = -4 * wrap(b.a); b.flame = 0.25; }
  if (b.grounded && b.boosts < 2) { b.boostT += DT; if (b.boostT >= 1.5) { b.boosts++; b.boostT = 0; } }
  // A little steering in the air: enough to brake or drift, not to fly.
  if (!b.grounded && b.coyote <= 0) { const dr = clamp(+act.drive || 0, -1, 1); if (dr && b.vx * dr < 70) b.vx += dr * 150 * lite * DT; }
  if (b.flame > 0) b.flame -= DT; b.jet = b.flame > 0;
  zoneForces(f, b, 0.3);
  b.vx *= 0.998; b.vy *= 0.999; b.w *= 0.985;
  b.x += b.vx * DT; b.y += b.vy * DT; b.a = wrap(b.a + b.w * DT);
  partsWorld(b);
  // terrain
  const drive = clamp(+act.drive || 0, -1, 1);
  const wsp = 105 * clamp(Math.sqrt(b.wheels * 9 / b.m0), 0.35, 1.2), lsp = 60 * clamp(Math.sqrt(b.legs * 9 / b.m0), 0.35, 1.2);
  b.grounded = false;
  for (let it = 0; it < 2; it++) {
    for (const p of b.parts) {
      if (!p.alive) continue;
      const t = p.t, mu = t === 'wheel' ? 1.8 : t === 'leg' ? 1.4 : t === 'scoop' ? 0.12 : 0.35;
      if (hitTerrain(f, b, p, p.wx, p.wy, PR, mu, t === 'wheel' ? drive * wsp : t === 'leg' ? drive * lsp : 0)) { p.touch = 4; b.grounded = true; }
    }
    partsWorld(b);
  }
}
function zoneForces(f, q, k) {
  for (const z of f.fans) if (q.x > z.x0 && q.x < z.x1 && q.y > z.y0 && q.y < z.y1) q.vx += z.ax * k * DT;
  for (const v of f.vents) if (v.on && Math.abs(q.x - v.x) < 11 && q.y < v.y + 4 && q.y > v.y - 110) q.vy -= 620 * k * DT;
}

function stepShells(f) {
  const out = [];
  for (const q of f.shells) {
    q.age += DT; let dead = false;
    if (q.kind !== 'hook') { q.vx += f.wind * DT; q.vy += GRAV * DT; zoneForces(f, q, 1); }
    else if (q.age > 0.5) continue;
    if (q.kind === 'popcorn' && q.age > 0.7) { split(f, q, out, 0); continue; }
    if (q.kind === 'grenade' && q.age > q.fuse) { explode(f, q.x, q.y, 18, 48, 1500, q.owner); continue; }
    const sp = Math.hypot(q.vx, q.vy), n = Math.max(1, Math.ceil(sp * DT / 2));
    for (let i = 0; i < n && !dead; i++) {
      const ox = q.x, oy = q.y; q.x += q.vx * DT / n; q.y += q.vy * DT / n;
      if (q.x < -60 || q.x > W + 60 || q.y > f.gooY) { dead = true; break; }
      let hitBot = null, hitPart = null, hitProp = null;
      for (const b of f.bots) {
        if (!b.alive || (q.kind === 'hook' && b.side === q.owner)) continue; const own = b.side === q.owner && q.age < 0.3;
        const dx = q.x - b.x, dy = q.y - b.y; if (dx * dx + dy * dy > (b.rad + 8) * (b.rad + 8)) continue;
        for (const p of b.parts) {
          if (!p.alive || (own && (p === q.src || p.root === q.src))) continue; const ex = q.x - p.wx, ey = q.y - p.wy, d2 = ex * ex + ey * ey;
          if (p.t === 'plate' && d2 < 64 && q.kind !== 'anvil' && q.owner !== b.side) {
            const pn = b.a + p.dir, cx = Math.cos(pn), cy = Math.sin(pn), vn = q.vx * cx + q.vy * cy;
            if (vn < 0) { q.vx = (q.vx - 2 * vn * cx) * 0.9; q.vy = (q.vy - 2 * vn * cy) * 0.9; q.owner = b.side; q.age = 0.1; f.events.push({ e: 'boing', x: q.x, y: q.y }); hitBot = null; break; }
          }
          if (d2 < (PR + 1) * (PR + 1)) { hitBot = b; hitPart = p; }
        }
        if (hitBot) break;
      }
      if (q.kind === 'hook' && !hitBot) for (const c of f.crates) if (!c.dead && Math.hypot(q.x - c.x, q.y - c.y) < 8) { const me = f.bots[q.owner]; f.events.push({ e: 'yank', x: c.x, y: c.y, x2: me.x, y2: me.y }); c.x = me.x; c.y = me.y; c.drop = false; dead = true; break; }
      if (dead) break;
      if (!hitBot) for (const o of f.props) if (o.alive && Math.hypot(q.x - o.x, q.y - o.y) < o.r) { hitProp = o; break; }
      const ground_ = !hitBot && !hitProp && sol(f, q.x, q.y);
      if (!hitBot && !hitProp && !ground_) continue;
      switch (q.kind) {
        case 'shell': explode(f, q.x, q.y, 14, 36, 1000, q.owner); dead = true; break;
        case 'bomblet': explode(f, q.x, q.y, 8, 13, 500, q.owner); dead = true; break;
        case 'anvil': explode(f, q.x, q.y, 11, 60, 2500, q.owner); dead = true; break;
        case 'popcorn': q.x = ox; q.y = oy; split(f, q, out, 1); dead = true; break;
        case 'flare': f.pending.push({ x: q.x, t: f.t + 1.2, owner: q.owner }); f.events.push({ e: 'flare', x: q.x, y: q.y }); dead = true; break;
        case 'grenade':
          if (hitBot || hitProp) { explode(f, q.x, q.y, 18, 48, 1500, q.owner); dead = true; }
          else { let nx = 0, ny = 0; for (let k = 0; k < 8; k++) if (sol(f, q.x + DX[k] * 2.5, q.y + DY[k] * 2.5)) { nx -= DX[k]; ny -= DY[k]; }
            const l = Math.hypot(nx, ny); if (l < 1e-3) { nx = 0; ny = -1; } else { nx /= l; ny /= l; }
            const vn = q.vx * nx + q.vy * ny; q.x = ox; q.y = oy; if (vn < 0) { q.vx = (q.vx - 1.5 * vn * nx) * 0.75; q.vy = (q.vy - 1.5 * vn * ny) * 0.75; } i = n; }
          break;
        case 'hook':
          if (hitBot) { const me = f.bots[q.owner]; let dx = me.x - hitBot.x, dy = me.y - hitBot.y; const d = Math.hypot(dx, dy) || 1; dx /= d; dy /= d;
            impulse(hitBot, dx * 4500, dy * 4500 - 1500, hitPart.wx, hitPart.wy); impulse(me, -dx * 1500, -dy * 1500, me.x, me.y); damage(f, hitBot, hitPart, 6, q.owner);
            hitBot.hitT = f.t; f.events.push({ e: 'yank', x: q.x, y: q.y, x2: me.x, y2: me.y }); }
          else { const me = f.bots[q.owner]; let dx = me.x - q.x, dy = me.y - q.y; const d = Math.hypot(dx, dy) || 1; dx /= d; dy /= d;
            if (hitProp) impulse(hitProp, dx * 1500, dy * 1500 - 500, hitProp.x, hitProp.y); // drag a keg or boulder in
            else if (me.alive) impulse(me, -dx * 3200, -dy * 3200 - 900, me.x, me.y);          // bit the ground: reel yourself to it
            f.events.push({ e: 'yank', x: q.x, y: q.y, x2: me.x, y2: me.y }); }
          dead = true; break;
      }
    }
    if (!dead) out.push(q);
  }
  f.shells = out;
}
function split(f, q, out, onHit) {
  for (let i = 0; i < 5; i++) out.push({ kind: 'bomblet', x: q.x, y: q.y - (onHit ? 2 : 0), vx: q.vx * (onHit ? 0.2 : 0.7) + (i - 2) * 32, vy: onHit ? -70 - 10 * (i % 2) : q.vy * 0.7 - 20, owner: q.owner, age: 0.3 });
  f.events.push({ e: 'pop', x: q.x, y: q.y });
}

function stepProps(f) {
  for (const q of f.props) {
    if (!q.alive) continue;
    q.vy += GRAV * DT; zoneForces(f, q, 1); q.vx *= 0.998; q.w *= 0.995;
    q.x += q.vx * DT; q.y += q.vy * DT; q.a += q.w * DT;
    for (let it = 0; it < 2; it++) hitTerrain(f, q, null, q.x, q.y, q.r, q.kind === 'boulder' ? 0.4 : 0.5, 0);
    if (q.y > f.gooY || q.x < -40 || q.x > W + 40) q.alive = false;
    for (const b of f.bots) {
      if (!b.alive || Math.hypot(b.x - q.x, b.y - q.y) > b.rad + q.r) continue;
      for (const p of b.parts) {
        if (!p.alive || !q.alive) continue;
        const dx = p.wx - q.x, dy = p.wy - q.y, d = Math.hypot(dx, dy), R = PR + q.r;
        if (d < R && d > 1e-3) circleHit(f, b, p, q, null, dx / d, dy / d, R - d, q.x + dx / d * q.r, q.y + dy / d * q.r);
      }
    }
  }
}

function botBot(f, A, B) {
  const R = A.rad + B.rad; if ((A.x - B.x) ** 2 + (A.y - B.y) ** 2 > R * R) return;
  for (const pa of A.parts) {
    if (!pa.alive) continue;
    for (const pb of B.parts) {
      if (!pb.alive) continue;
      const dx = pa.wx - pb.wx, dy = pa.wy - pb.wy, d2 = dx * dx + dy * dy; if (d2 >= 36 || d2 < 1e-6) continue;
      const d = Math.sqrt(d2); circleHit(f, A, pa, B, pb, dx / d, dy / d, 6 - d, (pa.wx + pb.wx) / 2, (pa.wy + pb.wy) / 2);
    }
  }
}

export function createFight(A, B, seed, opts = {}) {
  const f = { seed, r: rng(seed), tick: 0, t: 0, terrain: new Uint8Array(W * H), terrainDirty: true, gooY: H - 14, wind: 0, mapType: '',
    bots: [], shells: [], mines: [], props: [], crates: [], pads: [], fans: [], vents: [], pending: [], booms: [], events: [], hazards: [],
    storm: false, crateDrop: false, result: null, maxT: opts.maxT || 55, floodAt: opts.floodAt || 25, stations: [], dmg: [0, 0], builds: [A, B], mem: [{}, {}], world: null, noHazards: !!opts.noHazards, hazard: opts.hazard || '' };
  genMap(f, opts.map);
  f.bots.push(makeBot(f, A, 0), makeBot(f, B, 1));
  return f;
}

export function step(f, actA, actB) {
  if (f.result) return f.result;
  f.events.length = 0; f.tick++; const t = f.t = f.tick * DT;
  if (actA) f.bots[0].act = actA; if (actB) f.bots[1].act = actB;
  if (t > f.floodAt) f.gooY -= 6.5 * DT;
  for (const v of f.vents) { const on = ((t + v.phase) % v.period) < 0.6; if (on && !v.on) f.events.push({ e: 'vent', x: v.x, y: v.y }); v.on = on; if (!sol(f, v.x, v.y + 2)) v.y = Math.min(floorAt(f, v.x, v.y - 4), H); }
  if (f.storm && f.tick % (6 * HZ) === 0) {
    let top = null; for (const b of f.bots) if (b.alive && (!top || b.core.wy < top.core.wy)) top = b;
    if (top) { let p = null; for (const q of top.parts) if (q.alive && (!p || q.wy < p.wy)) p = q; f.events.push({ e: 'zap', x: p.wx, y: p.wy }); damage(f, top, p, 18, -1); }
  }
  if (f.tick % (10 * HZ) === 6 * HZ) { const x = f.island[0] + 30 + f.r() * (f.island[1] - f.island[0] - 60); f.crates.push({ x, y: -5, kind: f.r() < .5 ? 'health' : 'energy', drop: true }); }
  for (const st of f.stations) { if (st.crate && st.crate.dead) { st.crate = null; st.next = t + 10; } if (!st.crate && t >= st.next) { const y = f.surf(st.x); if (y < f.gooY - 6) { st.crate = { x: st.x, y: y - 5, kind: st.kind }; f.crates.push(st.crate); } else st.next = 1e9; } }
  for (const b of f.bots) if (b.alive) stepBot(f, b);
  stepProps(f);
  if (f.bots[0].alive && f.bots[1].alive) { botBot(f, f.bots[0], f.bots[1]); partsWorld(f.bots[0]); partsWorld(f.bots[1]); }
  stepShells(f);
  for (const pd of f.pending) if (!pd.done && t >= pd.t) { pd.done = true; f.shells.push({ kind: 'anvil', x: pd.x, y: -8, vx: 0, vy: 240, owner: pd.owner, age: 1 }); }
  for (const m of f.mines) {
    if (m.dead) continue; m.age += DT;
    if (!sol(f, m.x, m.y + 2)) m.y += 70 * DT; if (m.y > f.gooY) { m.dead = true; continue; }
    if (m.age < 1) continue;
    for (const b of f.bots) {
      if (!b.alive || b.side === m.owner || Math.hypot(b.x - m.x, b.y - m.y) > b.rad + 10) continue;
      for (const p of b.parts) if (p.alive && Math.hypot(p.wx - m.x, p.wy - m.y) < 9) { m.dead = true; f.booms.push({ x: m.x, y: m.y, R: 16, D: 28, K: 1800, owner: m.owner, delay: 0 }); break; }
      if (m.dead) break;
    }
  }
  for (const c of f.crates) {
    if (c.dead) continue;
    if (!sol(f, c.x, c.y + 4)) c.y += (c.drop ? 35 : 90) * DT; if (c.y > f.gooY) { c.dead = true; continue; }
    for (const b of f.bots) if (b.alive && Math.hypot(b.x - c.x, b.y - c.y) < b.rad + 6) {
      c.dead = true; f.events.push({ e: 'pickup', x: c.x, y: c.y, kind: c.kind, side: b.side }); b.picked++;
      if (c.kind === 'health') { b.core.hp = Math.min(PARTS.core.hp, b.core.hp + 45); for (const p of b.parts) if (p.alive && p !== b.core) p.hp = Math.min(p.def.hp, p.hp + 15); }
      if (c.kind === 'energy') { b.energy = b.energyMax; b.boosts = 2; }
      break;
    }
  }
  if (f.booms.length) { const cur = f.booms; f.booms = []; for (const bm of cur) { bm.delay -= DT; if (bm.delay <= 0) explode(f, bm.x, bm.y, bm.R, bm.D, bm.K, bm.owner); else f.booms.push(bm); } }
  if (f.tick % 30 === 0) { f.mines = f.mines.filter(m => !m.dead); f.crates = f.crates.filter(c => !c.dead); f.props = f.props.filter(p => p.alive); f.pending = f.pending.filter(p => !p.done); }
  for (const b of f.bots) {
    if (!b.alive) continue;
    const c = b.core;
    if (c.wy > f.gooY || c.wx < -30 || c.wx > W + 30 || c.wy > H + 30) { b.alive = false; b.cause = 'ring-out'; b.how = f.t - b.hitT < 3 ? 'knocked out' : c.wy > f.gooY && f.t > f.floodAt + 2 ? 'caught by the flood' : 'fell'; f.events.push({ e: 'splash', x: c.wx, y: Math.min(c.wy, f.gooY) }); }
    if (b.alive && b.dirty) { recompute(f, b, false); partsWorld(b); }
  }
  const [a, b] = f.bots;
  if (!a.alive || !b.alive) f.result = { winner: a.alive ? 0 : b.alive ? 1 : -1, reason: (a.alive ? b : a).cause, how: (a.alive ? b : a).how, t };
  else if (t >= f.maxT) { const d = a.core.hp - b.core.hp; f.result = { winner: Math.abs(d) < 1 ? -1 : d > 0 ? 0 : 1, reason: 'time', t }; }
  return f.result;
}

// What a brain sees. The same object shape serves written programs and (flattened) trained policies.
export function observe(f, side) {
  if (!f.world) f.world = { W, H, GRAV, solid: (x, y) => sol(f, x, y), ground: x => ground(f, x), floor: (x, y) => floorAt(f, x, y), ray: (x, y, a, max) => ray(f, x, y, a, max || 200), shellSpeed };
  const w = f.world; w.t = f.t; w.wind = f.wind; w.gooY = f.gooY; w.floodAt = f.floodAt; w.island = f.island;
  w.shells = f.shells.map(q => ({ kind: q.kind, x: q.x, y: q.y, vx: q.vx, vy: q.vy, owner: q.owner }));
  w.mines = f.mines.filter(m => !m.dead).map(m => ({ x: m.x, y: m.y, owner: m.owner }));
  w.props = f.props.filter(p => p.alive).map(p => ({ kind: p.kind, x: p.x, y: p.y, vx: p.vx, vy: p.vy, r: p.r }));
  w.crates = f.crates.filter(c => !c.dead).map(c => ({ x: c.x, y: c.y, kind: c.kind }));
  w.pads = f.pads; w.fans = f.fans; w.vents = f.vents; w.storm = f.storm;
  const view = b => ({ side: b.side, x: b.x, y: b.y, vx: b.vx, vy: b.vy, a: b.a, w: b.w, hp: b.core.hp, mass: b.m0, energy: b.energy, energyMax: b.energyMax, boosts: b.boosts, shield: b.shield, grounded: b.grounded, rad: b.rad,
    cells: b.parts.filter(p => p.alive).map(p => ({ x: p.wx, y: p.wy, i: (p.root || p).i })),
    parts: b.parts.filter(p => p.alive && !p.root).map(p => ({ i: p.i, t: p.t, x: p.wx, y: p.wy, mx: tip(b, p)[0], my: tip(b, p)[1], dir: wrap(b.a + p.dir), hp: p.hp, cd: Math.max(0, p.cd), ready: p.cd <= 0 && b.energy >= (p.def.energy || 1) })) });
  return [view(f.bots[side]), view(f.bots[1 - side]), w];
}

export function decide(f, bots) {
  for (let s = 0; s < 2; s++) {
    const b = f.bots[s]; if (!b.alive || !(bots[s].program || bots[s].rl)) continue;
    try { if (bots[s].rl) { b.act = bots[s].rl(f, s) || {}; continue; } const o = observe(f, s); b.act = bots[s].program(o[0], o[1], o[2], f.mem[s]) || {}; }
    catch (err) { b.act = {}; b.err = String(err && err.message || err); }
  }
}

export function runFight(A, B, seed, opts) {
  const f = createFight(A, B, seed, opts), bots = [A, B];
  while (!f.result) { if (f.tick % DECIDE_EVERY === 0) decide(f, bots); step(f); }
  return Object.assign({ ticks: f.tick, hp: [f.bots[0].core.hp, f.bots[1].core.hp], dmg: f.dmg, map: f.mapType, hazards: f.hazards, picked: [f.bots[0].picked, f.bots[1].picked], fired: [f.bots[0].fired, f.bots[1].fired], errs: [f.bots[0].err, f.bots[1].err] }, f.result);
}

export function fightHash(f) { let h = f.tick; for (const b of f.bots) h = (h * 31 + Math.round(b.x * 100) + Math.round(b.y * 100) * 7 + Math.round(b.core.hp * 10)) | 0; return h; }
