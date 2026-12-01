// Starter bots. Each is a build (parts on a 9 by 5 grid, drawn facing right) plus a program.
// A program is called 10 times a second: program(me, foe, world, mem) returns
// { drive: -1..1, jump: bool, tilt: radians, use: { partIndex: true | { aim, power } } }.
import { wrap, GRAV, SWING } from './sim.js';

const P = (t, x, y, dir) => ({ t, x, y, dir: dir || 0 });

// ----- helpers a program may use -----
// Best aim and power to land a shell on (tx, ty), allowing for wind and terrain in the way.
// Would a shot from (sx, sy) along angle a hit one of the bot's own parts (other than part i) on the way out?
export function selfBlocked(me, i, sx, sy, a) {
  const c = Math.cos(a), s = Math.sin(a);
  for (const q of me.cells) { if (q.i === i) continue; const dx = q.x - sx, dy = q.y - sy, t = dx * c + dy * s; if (t > -3 && t < 22 && Math.abs(dx * s - dy * c) < 4.6) return true; }
  return false;
}
export function solveShot(w, sx, sy, tx, ty, powers, clear) {
  let best = null, bs = 1e9;
  for (const pw of powers || [0.4, 0.6, 0.8, 1]) {
    const v = w.shellSpeed(pw);
    for (let k = 0; k < 40; k++) {
      const a = -Math.PI + (k + 0.5) * Math.PI * 2 / 40, vx = Math.cos(a) * v, vy = Math.sin(a) * v; if (clear && !clear(a)) continue;
      let miss = 1e9, mt = 0;
      for (let t = 0.1; t < 4; t += 0.08) { const x = sx + vx * t + 0.5 * w.wind * t * t, y = sy + vy * t + 0.5 * GRAV * t * t, d = Math.hypot(x - tx, y - ty); if (d < miss) { miss = d; mt = t; } }
      if (miss > 14 || miss >= bs) continue;
      let blocked = false;
      for (let t = 0.12; t < mt - 0.1 && !blocked; t += 0.08) blocked = w.solid(sx + vx * t + 0.5 * w.wind * t * t, sy + vy * t + 0.5 * GRAV * t * t);
      const score = miss + (blocked ? 40 : 0);
      if (score < bs) { bs = score; best = { aim: a, power: pw }; }
    }
  }
  return bs < 30 ? best : null;
}
const noGround = (w, x, y) => w.floor(x, (y === undefined ? 0 : y) - 14) > w.gooY - 3;
// Nearest power-up worth a detour: close, and at about the same height.
function crateNear(me, w, R) { let b = null, bd = R; for (const c of w.crates) { const d = Math.abs(c.x - me.x); if (d < bd && Math.abs(c.y - me.y) < 30) { bd = d; b = c; } } return b; }
// Drive toward tx but never off an edge. Detours for a nearby power-up.
// Where to drive to reach tx. Also decides when to hop: over a gap that has land on the far side, or when driving but stuck
// (a boulder, a crater wall, a step). The hop itself is added to the action by the wrapper at the bottom of this file.
export function go(me, w, tx, slack) {
  const st = (w.__nav || (w.__nav = [{ stuck: 0 }, { stuck: 0 }]))[me.side];
  const c = crateNear(me, w, 70); if (c && w.t < w.floodAt) { tx = c.x; slack = 1; }
  // is there a gap ahead with land on its far side, close enough to hop?
  const lands = d => { let gap = -1; for (let r = 0; r <= 150; r += 6) { const x = me.x + d * (me.rad + r), fy = w.floor(x, me.y - 40), land = fy < me.y + 30 && fy < w.gooY - 8; if (!land) { if (gap < 0) gap = r; } else if (gap >= 0) return r - gap <= 80; } return false; };
  if (Math.abs(me.vx) > 15 && me.grounded && noGround(w, me.x + me.vx * 0.5 + Math.sign(me.vx) * me.rad, me.y)) {
    const d = Math.sign(me.vx); if (d === Math.sign(tx - me.x) && lands(d)) { st.hop = 6; return d; }
    return -d;
  }
  const dx = tx - me.x; if (Math.abs(dx) < (slack || 5)) { st.stuck = 0; return 0; }
  const d = Math.sign(dx);
  if (noGround(w, me.x + d * (me.rad + 8), me.y)) { if (Math.abs(dx) > 40 && lands(d)) { st.hop = 6; return d; } st.stuck = 0; return 0; }
  // stuck = wanting to move but no real progress over the last 0.6 s
  if (st.stuck === 0 || Math.abs(me.x - st.x0) > 7) { st.x0 = me.x; st.stuck = 1; } else if (++st.stuck > 6) { st.hop = !noGround(w, me.x + d * (me.rad + 45), me.y) && !noGround(w, me.x + d * (me.rad + 75), me.y) ? 1 : 0; st.stuck = 0; }
  return d;
}
function highGround(w, me) {
  let bx = me.x, by = 1e9;
  // highest floor reachable by rolling: walk outward each way until a gap or a wall
  for (const d of [-1, 1]) for (let x = me.x, py = w.floor(me.x, me.y - 14); x > w.island[0] && x < w.island[1]; x += d * 10) {
    const y = w.floor(x, py - 26); if (y > w.gooY - 3 || py - y > 22) break; py = y; if (y + Math.abs(x - me.x) * 0.03 < by) { by = y + Math.abs(x - me.x) * 0.03; bx = x; } }
  return bx;
}
const incoming = (w, me, R) => w.shells.some(s => s.owner !== me.side && Math.hypot(s.x - me.x, s.y - me.y) < R) || w.mines.some(m => m.owner !== me.side && Math.hypot(m.x - me.x, m.y - me.y) < 22);
const nearestPart = (from, bot) => { let b = null, bd = 1e9; for (const q of bot.parts) { const d = Math.hypot(q.x - from.x, q.y - from.y); if (d < bd) { bd = d; b = q; } } return { part: b, d: bd }; };
const useAll = (act, me, t, v) => { for (const p of me.parts) if (p.t === t) act.use[p.i] = v === undefined ? true : v; };
function lobAt(act, me, foe, w, types, powers) {
  for (const p of me.parts) if (types.includes(p.t) && p.ready) { const s = solveShot(w, p.mx + Math.cos(p.dir) * 5, p.my + Math.sin(p.dir) * 5, foe.x + foe.vx * 0.4, foe.y, powers, a => Math.abs(wrap(a - p.dir)) < SWING && !selfBlocked(me, p.i, p.mx, p.my, a)); if (s) act.use[p.i] = s; }
}
function punch(act, me, foe) {
  for (const p of me.parts) if (p.t === 'glove' && p.ready) {
    const qx = p.x + Math.cos(p.dir) * 13, qy = p.y + Math.sin(p.dir) * 13;
    if (foe.cells.some(q => Math.hypot(q.x - qx, q.y - qy) < 10) && !selfBlocked(me, p.i, p.x, p.y, p.dir)) act.use[p.i] = true;
  }
}
const late = w => w.t > w.floodAt - 2;

// Thrusters that push roughly the way (ex, ey) points.
function thrust(act, me, ex, ey, min) { const l = Math.hypot(ex, ey) || 1; for (const p of me.parts) if (p.t === 'thruster' && (Math.cos(p.dir) * ex + Math.sin(p.dir) * ey) / l > (min || 0.6)) act.use[p.i] = true; }
// Drills run when there is ground or an enemy part right in front of them.
function drillAhead(act, me, foe, w) { for (const p of me.parts) if (p.t === 'drill') { const x = p.mx + Math.cos(p.dir) * 7, y = p.my + Math.sin(p.dir) * 7; if (w.solid(x, y) || foe.parts.some(q => Math.hypot(q.x - x, q.y - y) < 12)) act.use[p.i] = true; } }
// Flamethrowers light up whenever an enemy part is inside the flame.
function flame(act, me, foe) { for (const p of me.parts) if (p.t === 'flamer') for (const q of foe.cells) { const d = Math.hypot(q.x - p.x, q.y - p.y); if (d < 36 && Math.abs(wrap(Math.atan2(q.y - p.y, q.x - p.x) - p.dir)) < 0.38) { act.use[p.i] = true; break; } } }
// Hooks fire when there is a clear line to an enemy at middle range.
function hookFoe(act, me, foe, w, lo, hi) { const dist = Math.hypot(foe.x - me.x, foe.y - me.y); if (dist < (lo || 35) || dist > (hi || 170)) return false; let shot = false;
  for (const p of me.parts) if (p.t === 'hook' && p.ready) { const aim = Math.atan2(foe.y - p.y, foe.x - p.x); if (Math.abs(wrap(aim - p.dir)) < SWING && !selfBlocked(me, p.i, p.x, p.y, aim) && w.ray(p.x, p.y, aim, dist) >= dist - 10) { act.use[p.i] = { aim }; shot = true; } } return shot; }
// Ice makers wall off the side the enemy is on when shells are flying, at most one wall every few seconds.
function wall(act, me, foe, w, mem) { const p = me.parts.find(p => p.t === 'icer' && p.ready); if (!p || me.energy < 30 || !me.grounded || w.t < (mem.wallT || 0)) return; const d = Math.sign(foe.x - me.x) || 1;
  if (Math.abs(foe.x - me.x) > 70 && w.ray(me.x, me.y - 8, d > 0 ? 0 : Math.PI, 60) >= 60) { act.use[p.i] = { aim: d > 0 ? -0.25 : Math.PI + 0.25, power: 0.3 }; mem.wallT = w.t + 5; } }
// Girders: bridge a gap in the way, otherwise put a roof between the bot and a falling shell.
function build(act, me, w, dir) {
  const g = me.parts.find(p => p.t === 'girder' && p.ready); if (!g) return;
  if (dir && me.grounded && noGround(w, me.x + dir * (me.rad + 10), me.y)) { act.use[g.i] = { aim: dir > 0 ? 0.35 : Math.PI - 0.35 }; return; }
  const s = w.shells.find(s => s.owner !== me.side && s.vy > 0 && s.y < me.y - 20 && Math.abs(s.x + s.vx * 0.4 - me.x) < 50 && me.y - s.y < 130);
  if (s && me.energy > 40) act.use[g.i] = { aim: Math.atan2(s.y - me.y, s.x - me.x) };
}

// One pilot that can fly any build: it looks at what parts the bot has and uses each in the obvious way.
// It is the fixed pilot for the "does design matter" test, where the same brain drives designed bots and random piles.
export function genericProgram(me, foe, w, mem) {
  const act = { use: {} }, dx = foe.x - me.x, dist = Math.abs(dx), d = Math.sign(dx) || 1, has = t => me.parts.some(p => p.t === t);
  const ranged = has('lobber') || has('grenade'), rolls = has('wheel') || has('leg'), flies = has('balloon') && has('thruster');
  if (flies && !rolls) {
    const want = (foe.x + foe.vx * 0.6) - (me.x + me.vx * 1.2), edge = me.x < w.island[0] + 15 ? 1 : me.x > w.island[1] - 15 ? -1 : 0, dir = edge || (Math.abs(want) > 6 ? Math.sign(want) : 0);
    if (dir) thrust(act, me, dir, 0, 0.5);
    if (me.y < foe.y - 25) lobAt(act, me, foe, w, ['lobber', 'grenade'], [0, 0.2, 0.45]); else lobAt(act, me, foe, w, ['lobber', 'grenade']);
    return act;
  }
  let tx = ranged ? (dist < 110 ? me.x - d * 40 : dist > 260 ? foe.x : me.x) : foe.x;
  if (late(w) && (ranged || dist > 70)) tx = highGround(w, me);
  act.drive = go(me, w, tx, ranged ? 5 : 2);
  if (has('leg') && !has('wheel') && me.grounded && dist > 20 && dist < 90 && act.drive === d && !noGround(w, foe.x, foe.y - 30) && !noGround(w, foe.x + d * 30, foe.y - 30)) { act.jump = true; act.tilt = d * 0.3; }
  lobAt(act, me, foe, w, ['lobber', 'grenade']);
  punch(act, me, foe); drillAhead(act, me, foe, w); flame(act, me, foe); hookFoe(act, me, foe, w); if (ranged) wall(act, me, foe, w, mem);
  if (!ranged && me.grounded && dist < 130 && dist > 12 && me.energy > 20 && !noGround(w, me.x + d * 45, me.y) && !noGround(w, foe.x + d * 50, foe.y)) thrust(act, me, dx, foe.y - me.y, 0.75);
  if (incoming(w, me, 130)) useAll(act, me, 'bubble');
  build(act, me, w, Math.sign(tx - me.x));
  return act;
}

// ----- the roster: two or so starters for each way of fighting -----
export const ROSTER = [
  {
    name: 'Lobster', style: 'shooting', idea: 'Artillery tank. Keeps its distance and lobs shells and grenades over cover. Guns sit high with a clear arc, the extra battery keeps them fed, and the plate and armor face the enemy.',
    parts: [P('core', 0, 0), P('lobber', 0, -1, -90), P('bubble', 1, -1), P('battery', -1, 0), P('armor', 1, 0), P('plate', 2, 0, 0), P('frame', -2, 0), P('grenade', -2, -1, -90),
      P('wheel', -2, 1), P('wheel', 0, 1), P('wheel', 2, 1)],
    program(me, foe, w) {
      const act = { use: {} }, dx = foe.x - me.x, dist = Math.abs(dx);
      let tx = dist < 130 ? me.x - Math.sign(dx) * 40 : dist > 280 ? foe.x : me.x;
      if (late(w)) tx = highGround(w, me);
      act.drive = go(me, w, tx);
      lobAt(act, me, foe, w, ['lobber', 'grenade']);
      if (incoming(w, me, 130)) useAll(act, me, 'bubble');
      return act;
    },
  },
  {
    name: 'Turtle', style: 'shooting', idea: 'Fortress. One gun under a shell of armor with a plate on each side. Slow and heavy: very hard to hurt or shove, easy to outrun.',
    parts: [P('core', 0, 0), P('lobber', 0, -1, -90), P('armor', 1, 0), P('armor', -1, 0), P('armor', 1, -1), P('armor', -1, -1), P('plate', 2, 0, 0), P('plate', -2, 0, 180),
      P('wheel', -1, 1), P('wheel', 0, 1), P('wheel', 1, 1)],
    program(me, foe, w) {
      const act = { use: {} }, flee = late(w) || noGround(w, me.x, me.y) || Math.abs(foe.x - me.x) < 45;
      const tx = late(w) ? highGround(w, me) : me.x - Math.sign(foe.x - me.x) * 60;
      act.drive = flee ? go(me, w, tx) : 0;
      lobAt(act, me, foe, w, ['lobber']);
      return act;
    },
  },
  {
    name: 'Bruiser', style: 'hand to hand', idea: 'Sumo. Heavy and low behind a wide scoop on each end, with ballast in the belly. Wedges under the enemy, then punches it toward the nearest edge.',
    parts: [P('gyro', 0, -2), P('spike', -2, -1), P('glove', -1, -1, 180), P('core', 0, -1), P('glove', 1, -1, 0), P('spike', 2, -1),
      P('scoop', -2, 0, 180), P('armor', -1, 0), P('ballast', 0, 0), P('armor', 1, 0), P('scoop', 2, 0, 0),
      P('wheel', -1, 1), P('wheel', 0, 1), P('wheel', 1, 1)],
    program(me, foe, w) {
      const act = { use: {} }, dist = Math.abs(foe.x - me.x);
      act.drive = go(me, w, late(w) && dist > 60 ? highGround(w, me) : foe.x, 2);
      punch(act, me, foe);
      return act;
    },
  },
  {
    name: 'Pogo', style: 'hand to hand', idea: 'Hopper. As light as it can be on two long legs, with a spike underneath. Bounces onto the enemy and punches from either side.',
    parts: [P('core', 0, 0), P('gyro', 0, -1), P('glove', 1, 0, 0), P('glove', -1, 0, 180), P('spike', 0, 1), P('leg', -1, 1), P('leg', 1, 1)],
    program(me, foe, w) {
      const act = { use: {} }, dx = foe.x - me.x, dist = Math.abs(dx);
      // walks up, then pounces from a few body lengths away, as long as there is ground to land on
      act.drive = go(me, w, late(w) && dist > 70 ? highGround(w, me) : foe.x, 2);
      const d = Math.sign(dx);
      if (me.grounded && dist > 20 && dist < 90 && act.drive === d && !noGround(w, foe.x, foe.y - 30) && !noGround(w, foe.x + d * 30, foe.y - 30)) { act.jump = true; act.tilt = d * 0.3; }
      punch(act, me, foe);
      return act;
    },
  },
  {
    name: 'Burr', style: 'hand to hand', idea: 'Spiked ball. Wheels on every corner so it never cares which way is up, spikes between them, and a thruster each way to ram at speed.',
    parts: [P('core', 0, 0), P('wheel', -1, -1), P('wheel', 1, -1), P('wheel', -1, 1), P('wheel', 1, 1), P('gyro', 0, -1), P('spike', 0, 1), P('spike', 1, 0), P('spike', -1, 0),
      P('thruster', 2, 0, 180), P('thruster', -2, 0, 0)],
    program(me, foe, w) {
      const act = { use: {} }, dx = foe.x - me.x, dist = Math.abs(dx);
      act.drive = go(me, w, late(w) && dist > 70 ? highGround(w, me) : foe.x, 1);
      if (me.grounded && dist < 130 && dist > 12 && me.energy > 15 && !noGround(w, me.x + Math.sign(dx) * 45, me.y) && !noGround(w, foe.x + Math.sign(dx) * 50, foe.y)) thrust(act, me, dx, foe.y - me.y, 0.75);
      return act;
    },
  },
  {
    name: 'Zeppelin', style: 'flying', idea: 'Airship bomber. Two big balloons carry it over the fight, side thrusters steer, and it drops shells and grenades straight down. Everything on it is chosen to be light.',
    parts: [P('core', 0, 0), P('balloon', -2, -1), P('balloon', 1, -1), P('frame', 0, -1), P('battery', 0, -2),
      P('thruster', -1, 0, 0), P('thruster', 1, 0, 180), P('gyro', 0, 1), P('lobber', -1, 1, 90), P('grenade', 1, 1, 90)],
    program(me, foe, w) {
      const act = { use: {} }, want = (foe.x + foe.vx * 0.6) - (me.x + me.vx * 1.2);
      const edge = me.x < w.island[0] + 15 ? 1 : me.x > w.island[1] - 15 ? -1 : 0, dir = edge || (Math.abs(want) > 6 ? Math.sign(want) : 0);
      if (dir) thrust(act, me, dir, 0, 0.5);
      if (me.y < foe.y - 25) lobAt(act, me, foe, w, ['lobber', 'grenade'], [0, 0.2, 0.45]);
      return act;
    },
  },
  {
    name: 'Mole', style: 'digging', idea: 'Tunneller. A long drill out front and an armored roof. Goes through hills instead of over them and grinds whatever it reaches.',
    parts: [P('core', 0, 0), P('drill', 1, 0, 0), P('armor', -1, -1), P('armor', 0, -1), P('armor', 1, -1), P('spike', 2, -1), P('battery', -1, 0), P('gyro', -2, 0), P('drill', -2, -1, 180),
      P('wheel', -1, 1), P('wheel', 0, 1), P('wheel', 1, 1)],
    program(me, foe, w) {
      const act = { use: {} }, dist = Math.abs(foe.x - me.x);
      act.drive = go(me, w, late(w) && dist > 70 ? highGround(w, me) : foe.x, 1);
      drillAhead(act, me, foe, w);
      return act;
    },
  },
  {
    name: 'Mason', style: 'fort making', idea: 'Fort maker. Freezes an ice wall toward the enemy, roofs itself with beams when shells come down, bridges gaps, and lobs shells out over its own wall.',
    parts: [P('core', 0, 0), P('lobber', 0, -1, -90), P('girder', -1, -1), P('icer', 1, -1), P('armor', 1, 0), P('battery', -1, 0), P('frame', -2, 0), P('plate', 2, 0, 0),
      P('wheel', -2, 1), P('wheel', 0, 1), P('wheel', 2, 1)],
    program(me, foe, w, mem) {
      const act = { use: {} }, dx = foe.x - me.x, dist = Math.abs(dx);
      let tx = dist < 90 ? me.x - Math.sign(dx) * 40 : dist > 260 ? foe.x : me.x;
      if (late(w)) tx = highGround(w, me);
      act.drive = go(me, w, tx);
      build(act, me, w, Math.sign(tx - me.x));
      if (!act.drive) wall(act, me, foe, w, mem);
      lobAt(act, me, foe, w, ['lobber']);
      return act;
    },
  },
  {
    name: 'Angler', style: 'hook and flame', idea: 'Hook and cook. Hooks the enemy from range, reels it onto a row of spikes and holds a flame on it. Ballast keeps it planted while it pulls.',
    parts: [P('core', 0, 0), P('hook', 0, -1, -20), P('frame', 1, -1), P('flamer', 2, -1, 0), P('armor', 1, 0), P('spike', 2, 0), P('ballast', -1, 0), P('battery', -1, -1), P('flamer', -2, 0, 180),
      P('wheel', -1, 1), P('wheel', 0, 1), P('wheel', 1, 1)],
    program(me, foe, w) {
      const act = { use: {} }, dx = foe.x - me.x, dist = Math.hypot(dx, foe.y - me.y);
      act.drive = go(me, w, late(w) && dist > 70 ? highGround(w, me) : foe.x - Math.sign(dx) * 18, 4);
      if (hookFoe(act, me, foe, w)) act.drive = 0;
      flame(act, me, foe);
      return act;
    },
  },
];

// Adds the hop that go() asked for to a program's action.
export const withHop = inner => (me, foe, w, mem) => { const act = inner(me, foe, w, mem) || {}; const st = w.__nav && w.__nav[me.side]; if (st) { if (st.hop) { st.burn = st.hop; st.hop = 0; } if (st.burn > 0) { st.burn--; act.jump = true; } }
  // Recovery: in the air and about to come down on nothing, so kick back toward the nearest land.
  if (!me.grounded && me.boosts > 0) { const px = me.x + me.vx * 0.6; if (w.floor(px, me.y - 30) > w.gooY - 4 && (me.vy > -20 || w.floor(me.x, me.y - 30) > w.gooY - 4)) { let d = 0; for (let r = 10; r <= 200 && !d; r += 10) { const L = w.floor(px - r, 0) < w.gooY - 8, R = w.floor(px + r, 0) < w.gooY - 8; if (L || R) d = L && R ? -Math.sign(me.vx) || 1 : L ? -1 : 1; } if (d) { act.jump = true; act.drive = d; } } }
  // On its back or side: a hop and a booster kick turn it upright again.
  if (Math.abs(me.a) > 1.3 && me.boosts > 0 && Math.abs(me.w) < 3) act.jump = true;
  return act; };
for (const b of ROSTER) b.program = withHop(b.program);
export const genericPilot = withHop(genericProgram);
