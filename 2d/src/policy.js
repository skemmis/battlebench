// A small neural network brain that fits the same program slot as a hand-written program.
// Inputs are mirrored for the right-hand bot, so one set of weights plays either side.
import { PARTS } from './sim.js';

export const N_IN = 53, N_GATES = 8, N_OUT = 5 + N_GATES, LAYERS = [N_IN, 32, 24, N_OUT];
export const N_PARAMS = LAYERS.slice(1).reduce((n, o, i) => n + o * (LAYERS[i] + 1), 0);
const BALLISTIC = { lobber: 1, popcorn: 1, grenade: 1, flare: 1 };
const cl = (v, a, b) => v < a ? a : v > b ? b : v;

export function features(me, foe, w, gateOf, x) {
  const s = me.side ? -1 : 1; let k = 0;
  x[k++] = s * me.vx / 150; x[k++] = me.vy / 150; x[k++] = s * Math.sin(me.a); x[k++] = Math.cos(me.a); x[k++] = s * me.w / 5;
  x[k++] = me.hp / 100; x[k++] = me.fuel / 100; x[k++] = me.shield / 40; x[k++] = me.grounded ? 1 : 0;
  const dx = foe.x - me.x, dy = foe.y - me.y;
  x[k++] = s * dx / 200; x[k++] = dy / 100; x[k++] = Math.hypot(dx, dy) / 300; x[k++] = s * foe.vx / 150; x[k++] = foe.vy / 150; x[k++] = foe.hp / 100; x[k++] = foe.grounded ? 1 : 0;
  for (const o of [-80, -40, -15, 15, 40, 80]) { const y = w.floor(me.x + s * o, me.y - 16); x[k++] = y > w.gooY - 3 ? 2 : cl((y - me.y) / 60, -1.5, 2); }
  for (const o of [-30, 30]) x[k++] = w.floor(foe.x + s * o, foe.y - 16) > w.gooY - 3 ? 1 : 0;
  for (const a of [0, -Math.PI / 4, -Math.PI / 2, -3 * Math.PI / 4, Math.PI]) x[k++] = w.ray(me.x, me.y - 4, s > 0 ? a : Math.PI - a, 120) / 120;
  x[k++] = cl((w.gooY - me.y) / 150, 0, 2); x[k++] = cl((w.gooY - foe.y) / 150, 0, 2); x[k++] = s * w.wind / 50; x[k++] = w.t / 60; x[k++] = w.t > w.floodAt ? 1 : 0;
  let b = null, bd = 1e9; for (const q of w.shells) if (q.owner !== me.side) { const d = (q.x - me.x) ** 2 + (q.y - me.y) ** 2; if (d < bd) { bd = d; b = q; } }
  if (b && bd < 40000) { x[k++] = s * (b.x - me.x) / 100; x[k++] = (b.y - me.y) / 100; x[k++] = s * b.vx / 200; x[k++] = b.vy / 200; x[k++] = 1; } else { x[k++] = 0; x[k++] = 0; x[k++] = 0; x[k++] = 0; x[k++] = 0; }
  b = null; bd = 1e9; for (const q of w.crates) { const d = (q.x - me.x) ** 2 + (q.y - me.y) ** 2; if (d < bd) { bd = d; b = q; } }
  if (b) { x[k++] = cl(s * (b.x - me.x) / 150, -2, 2); x[k++] = cl((b.y - me.y) / 100, -2, 2); x[k++] = 1; } else { x[k++] = 0; x[k++] = 0; x[k++] = 0; }
  b = null; bd = 1e9; for (const q of w.mines) if (q.owner !== me.side) { const d = (q.x - me.x) ** 2 + (q.y - me.y) ** 2; if (d < bd) { bd = d; b = q; } }
  for (const q of w.props) { const d = (q.x - me.x) ** 2 + (q.y - me.y) ** 2; if (d < bd) { bd = d; b = q; } }
  if (b && bd < 22500) { x[k++] = s * (b.x - me.x) / 100; x[k++] = (b.y - me.y) / 100; x[k++] = 1; } else { x[k++] = 0; x[k++] = 0; x[k++] = 0; }
  const g0 = k; for (let i = 0; i < N_GATES; i++) x[k++] = 0;
  for (const p of me.parts) { const g = gateOf[p.i]; if (g !== undefined) x[g0 + g] = p.ready ? 1 : 0.3; }
  return x;
}

export function forward(theta, x, bufs) {
  let off = 0, inp = x;
  for (let l = 1; l < LAYERS.length; l++) {
    const ni = LAYERS[l - 1], no = LAYERS[l], out = bufs[l];
    for (let o = 0; o < no; o++) { let v = theta[off + ni * no + o]; const base = off + o * ni; for (let i = 0; i < ni; i++) v += theta[base + i] * inp[i]; out[o] = l === LAYERS.length - 1 ? v : Math.tanh(v); }
    off += ni * no + no; inp = out;
  }
  return inp;
}

// Turns a build plus a weight vector into a program.
export function policyProgram(build, theta) {
  const gateOf = {}; let g = 0;
  build.parts.forEach((p, i) => { if (PARTS[p.t].mode && g < N_GATES) gateOf[i] = g++; });
  const x = new Float32Array(N_IN), bufs = LAYERS.map(n => new Float32Array(n));
  return function (me, foe, w) {
    const y = forward(theta, features(me, foe, w, gateOf, x), bufs), s = me.side ? -1 : 1;
    const act = { use: {}, drive: s * Math.tanh(y[0]), jump: y[1] > 0, tilt: s * 0.6 * Math.tanh(y[2]) };
    const base = Math.atan2(foe.y - me.y, foe.x - me.x), loft = 1.2 * Math.tanh(y[3]), lob = base + (foe.x >= me.x ? -loft : loft), power = 1 / (1 + Math.exp(-y[4]));
    for (const p of me.parts) { const gi = gateOf[p.i]; if (gi !== undefined && y[5 + gi] > 0) act.use[p.i] = BALLISTIC[p.t] ? { aim: lob, power } : { aim: base, power: 1 }; }
    return act;
  };
}
