// Starter bots. Each is a build (parts on a 7 by 5 grid, drawn facing right) plus a program.
// A program is called 10 times a second: program(me, foe, world, mem) returns
// { drive: -1..1, jump: bool, tilt: radians, use: { partIndex: true | { aim, power } } }.
import { wrap, GRAV } from './sim.js';

const P = (t, x, y, dir) => ({ t, x, y, dir: dir || 0 });

// ----- helpers a program may use -----
// Best aim and power to land a shell on (tx, ty), allowing for wind and terrain in the way.
export function solveShot(w, sx, sy, tx, ty, powers) {
  let best = null, bs = 1e9;
  for (const pw of powers || [0.4, 0.6, 0.8, 1]) {
    const v = w.shellSpeed(pw);
    for (let k = 0; k < 40; k++) {
      const a = -Math.PI + (k + 0.5) * Math.PI * 2 / 40, vx = Math.cos(a) * v, vy = Math.sin(a) * v;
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
  const lands = d => { for (let r = 30; r <= 80; r += 10) { const x = me.x + d * (me.rad + r), fy = w.floor(x, me.y - 40); if (fy < me.y + 30 && fy < w.gooY - 8) return true; } return false; };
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
  for (const p of me.parts) if (types.includes(p.t) && p.ready) { const s = solveShot(w, p.x + Math.cos(p.dir) * 5, p.y + Math.sin(p.dir) * 5, foe.x + foe.vx * 0.4, foe.y, powers); if (s) act.use[p.i] = s; }
}
function punch(act, me, foe) {
  for (const p of me.parts) if (p.t === 'glove' && p.ready) {
    const qx = p.x + Math.cos(p.dir) * 13, qy = p.y + Math.sin(p.dir) * 13;
    if (foe.parts.some(q => Math.hypot(q.x - qx, q.y - qy) < 10)) act.use[p.i] = true;
  }
}
const late = w => w.t > w.floodAt - 2;

// ----- the roster -----
export const ROSTER = [
  {
    name: 'Lobster', idea: 'Artillery tank. Keeps its distance, lobs shells and grenades over cover, raises a bubble when fire comes in.',
    parts: [P('core', 0, 0), P('lobber', 0, -1, -90), P('grenade', 1, -1, -90), P('bubble', -1, -1), P('armor', 1, 0), P('plate', 2, 0, 0), P('gyro', -1, 0), P('patch', -2, 0),
      P('wheel', -2, 1), P('wheel', 0, 1), P('wheel', 2, 1)],
    program(me, foe, w) {
      const act = { use: {} }, dx = foe.x - me.x, dist = Math.abs(dx);
      let tx = dist < 130 ? me.x - Math.sign(dx) * 40 : dist > 280 ? foe.x : me.x;
      if (late(w)) tx = highGround(w, me);
      act.drive = go(me, w, tx);
      lobAt(act, me, foe, w, ['lobber', 'grenade']);
      if (incoming(w, me, 60)) useAll(act, me, 'bubble');
      if (me.hp < 60) useAll(act, me, 'patch');
      return act;
    },
  },
  {
    name: 'Bouncer', idea: 'Sumo. Heavy and low, charges in behind a scoop and bumper, then punches the enemy toward the nearest edge.',
    parts: [P('stomp', -1, -2), P('gyro', 0, -2), P('anchor', 1, -2), P('glove', -1, -1, 180), P('core', 0, -1), P('glove', 1, -1, 0),
      P('bumper', -2, -1), P('bumper', 2, -1), P('scoop', -2, 0), P('armor', -1, 0), P('ballast', 0, 0), P('armor', 1, 0), P('scoop', 2, 0),
      P('wheel', -1, 1), P('wheel', 0, 1), P('wheel', 1, 1)],
    program(me, foe, w) {
      const act = { use: {} }, dist = Math.abs(foe.x - me.x);
      act.drive = go(me, w, late(w) && dist > 60 ? highGround(w, me) : foe.x, 2);
      punch(act, me, foe);
      if (dist < 40 && Math.abs(foe.y - me.y) < 30) useAll(act, me, 'stomp');
      if (incoming(w, me, 30) && me.grounded && dist > 50) useAll(act, me, 'anchor');
      return act;
    },
  },
  {
    name: 'Zeppelin', idea: 'Airship bomber. Balloons carry it over the fight, side thrusters steer, and it drops popcorn, grenades and mines straight down.',
    parts: [P('core', 0, 0), P('balloon', -2, -2), P('balloon', -1, -2), P('balloon', 0, -2), P('balloon', 1, -2), P('balloon', 2, -2),
      P('frame', -2, -1), P('frame', -1, -1), P('frame', 0, -1), P('frame', 1, -1), P('frame', 2, -1),
      P('thruster', -1, 0, 0), P('thruster', 1, 0, 180), P('gyro', 0, 1), P('popcorn', -1, 1, 90), P('grenade', 1, 1, 90), P('miner', 0, 2)],
    program(me, foe, w) {
      const act = { use: {} }, want = (foe.x + foe.vx * 0.6) - (me.x + me.vx * 1.2);
      const edge = me.x < w.island[0] + 15 ? 1 : me.x > w.island[1] - 15 ? -1 : 0, dir = edge || (Math.abs(want) > 6 ? Math.sign(want) : 0);
      for (const p of me.parts) if (p.t === 'thruster' && dir && Math.cos(p.dir) * dir > 0.5) act.use[p.i] = true;
      const above = me.y < foe.y - 25;
      if (above) lobAt(act, me, foe, w, ['popcorn', 'grenade'], [0, 0.2, 0.45]);
      if (above && Math.abs(foe.x - me.x) < 12) useAll(act, me, 'miner');
      return act;
    },
  },
  {
    name: 'Pogo', idea: 'Hopper. Light, on spring legs with a spike underneath. Bounces onto the enemy, punches from either side, blinks in from range.',
    parts: [P('core', 0, 0), P('gyro', 0, -1), P('glove', 1, 0, 0), P('glove', -1, 0, 180), P('spike', 0, 1), P('frame', -1, 1), P('frame', 1, 1), P('leg', -1, 2), P('leg', 1, 2),
      P('blink', -1, -1), P('stomp', 1, -1)],
    program(me, foe, w) {
      const act = { use: {} }, dx = foe.x - me.x, dist = Math.abs(dx);
      // hops everywhere, leaning into each hop, and will jump gaps as long as something is out there to land on
      const d = Math.sign(dx), land = [30, 60, 90].some(o => !noGround(w, me.x + d * o, me.y - 40));
      act.drive = dist > 6 && land ? d : 0;
      act.jump = act.drive !== 0 && me.grounded;
      act.tilt = act.drive * 0.35;
      punch(act, me, foe);
      if (dist < 42 && Math.abs(foe.y - me.y) < 34) useAll(act, me, 'stomp');
      if (dist > 90 && dist < 220 && !noGround(w, me.x + Math.sign(dx) * 60, me.y)) useAll(act, me, 'blink', { aim: Math.atan2(-35, Math.sign(dx) * 60), power: 1 });
      return act;
    },
  },
  {
    name: 'Turtle', idea: 'Turret. Armor on every side of the core, anchored to the ground, calling anvils and lobbing shells. Hard to hurt, hard to shove.',
    parts: [P('core', 0, 0), P('lobber', 0, -1, -90), P('flare', -1, -1, -90), P('plate', 1, -1, -45), P('armor', 1, 0), P('armor', -1, 0), P('anchor', -1, -2), P('bubble', -2, 0), P('gyro', 2, 0),
      P('wheel', -2, 1), P('wheel', 0, 1), P('wheel', 2, 1), P('armor', 0, -2)],
    program(me, foe, w) {
      const act = { use: {} }, flee = late(w) || noGround(w, me.x, me.y) || Math.abs(foe.x - me.x) < 45;
      const tx = late(w) ? highGround(w, me) : me.x - Math.sign(foe.x - me.x) * 60;
      act.drive = flee ? go(me, w, tx) : 0;
      if (!act.drive) useAll(act, me, 'anchor');
      lobAt(act, me, foe, w, ['lobber', 'flare']);
      if (incoming(w, me, 55)) useAll(act, me, 'bubble');
      return act;
    },
  },
  {
    name: 'Angler', idea: 'Hook and cook. Harpoons the enemy, yanks it onto a row of spikes, then holds a flame on it.',
    parts: [P('core', 0, 0), P('harpoon', 0, -1, -25), P('toaster', 1, -1, 0), P('gyro', -1, 0), P('armor', 1, 0), P('spike', 2, 0), P('spike', 2, -1), P('anchor', -1, -1), P('ballast', 0, -2),
      P('wheel', -1, 1), P('wheel', 0, 1), P('wheel', 1, 1), P('toaster', -2, 0, 180)],
    program(me, foe, w, mem) {
      const act = { use: {} }, dx = foe.x - me.x, dist = Math.hypot(dx, foe.y - me.y);
      act.drive = go(me, w, late(w) && dist > 70 ? highGround(w, me) : foe.x - Math.sign(dx) * 20, 4);
      for (const p of me.parts) {
        const aim = Math.atan2(foe.y - p.y, foe.x - p.x);
        if (p.t === 'harpoon' && p.ready && dist < 175 && dist > 35 && w.ray(p.x, p.y, aim, dist) >= dist - 8) { act.use[p.i] = { aim }; mem.hold = w.t + 0.5; }
        if (p.t === 'toaster' && nearestPart(p, foe).d < 36) act.use[p.i] = { aim: Math.atan2(nearestPart(p, foe).part.y - p.y, nearestPart(p, foe).part.x - p.x) };
      }
      if (w.t < (mem.hold || 0)) { useAll(act, me, 'anchor'); act.drive = 0; }
      return act;
    },
  },
  {
    name: 'Burr', idea: 'Spiked ball. Wheels on every corner so it never cares which way is up, spikes between them, and thrusters to ram at speed.',
    parts: [P('core', 0, 0), P('wheel', -1, -1), P('wheel', 1, -1), P('wheel', -1, 1), P('wheel', 1, 1), P('gyro', 0, -1), P('spike', 0, 1), P('spike', 1, 0), P('spike', -1, 0),
      P('thruster', 2, 0, 180), P('thruster', -2, 0, 0)],
    program(me, foe, w) {
      const act = { use: {} }, dx = foe.x - me.x, dist = Math.abs(dx), ex = foe.x - me.x, ey = foe.y - me.y, el = Math.hypot(ex, ey) || 1;
      act.drive = go(me, w, late(w) && dist > 70 ? highGround(w, me) : foe.x, 1);
      const safe = !noGround(w, me.x + Math.sign(dx) * 45, me.y);
      if (dist < 130 && dist > 12 && safe && me.fuel > 15) for (const p of me.parts) if (p.t === 'thruster' && (Math.cos(p.dir) * ex + Math.sin(p.dir) * ey) / el > 0.75) act.use[p.i] = true;
      return act;
    },
  },
  {
    name: 'Gale', idea: 'Leaf blower. Parks at mid range, blows the enemy and its own shells back toward the far edge, and bounces return fire off a plate.',
    parts: [P('core', 0, 0), P('blower', 1, -1, 0), P('blower', -1, -1, 180), P('lobber', 0, -1, -90), P('plate', 2, 0, 0), P('plate', -2, 0, 180), P('armor', 1, 0), P('gyro', -1, 0), P('ballast', 0, -2), P('anchor', 1, -2),
      P('wheel', -1, 1), P('wheel', 0, 1), P('wheel', 1, 1)],
    program(me, foe, w) {
      const act = { use: {} }, dx = foe.x - me.x, dist = Math.hypot(dx, foe.y - me.y);
      act.drive = go(me, w, late(w) && dist > 90 ? highGround(w, me) : foe.x - Math.sign(dx) * 50, 6);
      for (const p of me.parts) if (p.t === 'blower') {
        const aim = Math.atan2(foe.y - 6 - p.y, foe.x - p.x);
        if (dist < 85 && Math.abs(wrap(aim - p.dir)) < 1.3) act.use[p.i] = { aim };
        else { const s = w.shells.find(s => s.owner !== me.side && Math.hypot(s.x - p.x, s.y - p.y) < 70); if (s) act.use[p.i] = { aim: Math.atan2(s.y - p.y, s.x - p.x) }; }
      }
      if (dist > 60) lobAt(act, me, foe, w, ['lobber']);
      if (dist < 85 && !act.drive) useAll(act, me, 'anchor');
      return act;
    },
  },
];

// Adds the hop that go() asked for to a program's action.
export const withHop = inner => (me, foe, w, mem) => { const act = inner(me, foe, w, mem) || {}; const st = w.__nav && w.__nav[me.side]; if (st) { if (st.hop) { st.burn = st.hop; st.hop = 0; } if (st.burn > 0) { st.burn--; act.jump = true; } }
  // Recovery: nothing but goo below, so fly back toward the nearest land.
  if (!me.grounded && me.boosts > 0 && w.floor(me.x, me.y) > w.gooY - 4) { let d = 0; for (let r = 10; r <= 200 && !d; r += 10) { if (w.floor(me.x - r, 0) < w.gooY - 8) d = -1; else if (w.floor(me.x + r, 0) < w.gooY - 8) d = 1; } if (d) { act.jump = true; act.drive = d; } } return act; };
for (const b of ROSTER) b.program = withHop(b.program);
