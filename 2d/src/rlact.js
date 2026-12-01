// The learned policies' action format, decoded into the sim's action for one bot. Mirrors decode() in core/src/env.rs.
import { PARTS } from './sim.js';
export const ACT = 3 + 45 * 3, AIM_BINS = 11, POW_BINS = 4;
export function decodeAction(f, side, a) {
  const sg = side === 0 ? 1 : -1, b = f.bots[side], foe = f.bots[1 - side], use = {};
  for (let i = 0; i < b.parts.length && i < 45; i++) {
    if (b.parts[i].root) break; // only whole parts take orders; the extra cells of big parts come after them
    if (!(a[3 + i * 3] > 0)) continue;
    const p = b.parts[i], def = PARTS[p.t], ab = a[4 + i * 3], pb = a[5 + i * 3];
    if (def.aim) { const dx = foe.x - p.wx, dy = foe.y - p.wy; use[i] = { aim: Math.atan2(dy, dx) - (dx >= 0 ? 1 : -1) * (ab - 5) * 0.3, power: (pb + 1) / POW_BINS }; }
    else if (p.t === 'icer' || p.t === 'girder') { const m = -Math.PI + ab * Math.PI * 2 / AIM_BINS; use[i] = { aim: side === 0 ? m : Math.PI - m, power: (pb + 1) / POW_BINS }; }
    else use[i] = true;
  }
  return { drive: sg * (a[0] - 1), jump: a[1] > 0, tilt: sg * (a[2] - 2) * 0.3, use };
}
