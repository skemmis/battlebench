// Can bots get past things? Each starter build, with a plain drive-at-the-enemy program, at an idle enemy with (a) a boulder in the way, (b) a crater in the way, (c) a 40-wide gap.
import * as S from '../src/sim.js'; import { ROSTER as R, go, withHop } from '../src/bots.js';
const T = ['boulder', 'crater', 'gap'];
for (const b of R) { const out = [];
  for (const kind of T) { let ok = 0; const n = 6;
    for (let s = 1; s <= n; s++) {
      const idle = { name: 'x', parts: R.find(x => x.name === 'Turtle').parts, program: () => ({}) };
      const me = { name: b.name, parts: b.parts, program: withHop((me, foe, w) => ({ drive: go(me, w, foe.x, 5) })) };
      const f = S.createFight(me, idle, s, { map: 'island', floodAt: 99, noHazards: true }); const x0 = f.bots[0].x, x1 = f.bots[1].x, mid = Math.round(x0 + 70);
      if (kind === 'boulder') f.props.push({ kind: 'boulder', x: mid, y: S.floorAt(f, mid, 0) - 9, vx: 0, vy: 0, a: 0, w: 0, m: 14, I: 14 * 49 / 2, r: 7, hp: 1e9, alive: true });
      if (kind === 'crater') { const cy = S.floorAt(f, mid, 0); for (let x = mid - 16; x <= mid + 16; x++) for (let y = 0; y < cy + 16; y++) if ((x - mid) ** 2 + (y - cy) ** 2 < 256 || y < cy) f.terrain[y * S.W + x] = 0; }
      if (kind === 'gap') for (let x = mid - 20; x <= mid + 20; x++) for (let y = 0; y < S.H; y++) f.terrain[y * S.W + x] = 0;
      let best = 0; while (!f.result && f.t < 15) { if (f.tick % 6 === 0) S.decide(f, [me, idle]); S.step(f); best = Math.max(best, f.bots[0].x - x0); }
      if (best > 110) ok++;
    }
    out.push(`${kind} ${ok}/${n}`); }
  console.log(b.name.padEnd(9), out.join(', ')); }
