// What a learned policy sees: the same numbers, in the same order, as observe() in core/src/env.rs.
// Everything is mirrored for side 1 so a policy always sees itself facing right.
import { W, H, HZ, DT, PARTS, MAP_TYPES, floorAt } from './sim.js';
export const DIMS = { G: 90, MAXP: 45, OWN_F: 13, FOE_F: 8, MAX_OBJ: 24, OBJ_F: 7, MAP_C: 4, MAP_H: 18, MAP_W: 32 };
const RL_TYPE_ID = {}; Object.keys(PARTS).forEach((n, i) => { RL_TYPE_ID[n] = i; });
const RL_SHELLS = ['shell', 'grenade', 'hook'], RL_CRATES = ['health', 'energy'];
const RL_TAU = Math.PI * 2, rlCl = (v, lo, hi) => v < lo ? lo : v > hi ? hi : v, rlC1 = v => rlCl(v, -1, 1);
function rlRay(f, x, y, a, max) {
  const c = Math.cos(a), s = Math.sin(a), T = f.terrain;
  for (let t = 0; t < max; t += 1.5) { const px = Math.floor(x + c * t), py = Math.floor(y + s * t); if (px >= 0 && px < W && py >= 0 && py < H && T[py * W + px] !== 0) return t; }
  return max;
}
function partReady(b, p) {
  const def = p.def;
  if (b.shieldBusy && (def.group === 'shoot' || def.group === 'melee')) return 0;
  if (def.mode === 'fire') return (p.cd <= 0 && b.energy >= (def.energy || 0)) ? 1 : 0;
  if (def.mode === 'hold') return (b.energy >= (def.drain || 0) * DT) ? 1 : 0;
  return 0;
}
export function observeRL(f, side) {
  const { G, MAXP, OWN_F, FOE_F, MAX_OBJ, OBJ_F, MAP_C, MAP_H, MAP_W } = DIMS;
  const sg = side === 0 ? 1 : -1, me = f.bots[side], en = f.bots[1 - side], mx = x => side === 0 ? x : W - x;
  const coreMax = PARTS.core.hp;
  const glob = new Float32Array(G); let k = 0; const put = v => { glob[k++] = v; };
  put(f.t / f.maxT); put(rlCl((f.floodAt - f.t) / 25, -1, 1)); put(f.gooY / H); put(sg * f.wind / 50); put(f.storm ? 1 : 0);
  const mt = MAP_TYPES.indexOf(f.mapType); for (let m = 0; m < 7; m++) put(mt === m ? 1 : 0);
  [me, en].forEach((b, i) => {
    let alive = 0; for (const p of b.parts) if (p.alive) alive++;
    put(mx(b.x) / W); put(b.y / H); put(rlC1(sg * b.vx / 200)); put(rlC1(b.vy / 200)); put(Math.sin(sg * b.a)); put(Math.cos(b.a)); put(rlC1(sg * b.w / 5));
    put(Math.max(b.core.hp, 0) / coreMax); put(rlCl(b.m0 / 100, 0, 2)); put(b.energy / 150); put(b.shield / 40); put(b.energyMax / 150); put(rlCl(b.shieldT / 0.7, 0, 1));
    put(b.grounded ? 1 : 0); put(b.shieldOn ? 1 : 0); put(Math.max(b.jumpCd, 0) * 2); put(b.boosts / 2); put(alive / Math.max(b.parts.length, 1));
    if (i === 1) { put(rlC1(sg * (b.x - me.x) / 300)); put(rlC1((b.y - me.y) / 200)); }
  });
  const probe = (x, y, ry) => rlCl((floorAt(f, x, y - 30) - ry) / 100, -1, 2.5);
  for (let i = 0; i < 16; i++) put(probe(me.x + sg * (-120 + 15 * i), me.y, me.y));
  for (let i = 0; i < 8; i++) put(probe(en.x + sg * (-56 + 16 * i), en.y, en.y));
  for (let i = 0; i < 8; i++) { const a = i * RL_TAU / 8; put(rlRay(f, me.core.wx, me.core.wy, side === 0 ? a : Math.PI - a, 120) / 120); }
  const e0 = side === 0 ? f.island[0] : W - f.island[1], e1 = side === 0 ? f.island[1] : W - f.island[0];
  put(rlC1((e0 - mx(me.x)) / 300)); put(rlC1((e1 - mx(me.x)) / 300)); put(rlCl((f.gooY - me.y) / 200, -1, 2)); put(rlCl((f.gooY - en.y) / 200, -1, 2));
  put(f.storm ? (f.tick % (6 * HZ)) / (6 * HZ) : 0);
  if (f.stations && f.stations.length) {
    const st = f.stations[0];
    put(rlC1(sg * (st.x - me.x) / 300));
    put(st.kind === 'health' ? 1 : -1);
    put(st.crate ? 1 : st.next > 1e8 ? 0 : rlCl(1 - (st.next - f.t) / 10, 0, 1));
  } else { put(0); put(0); put(0); }

  const own = new Float32Array(MAXP * OWN_F), ownM = new Uint8Array(MAXP), foe = new Float32Array(MAXP * FOE_F), foeM = new Uint8Array(MAXP);
  for (let i = 0; i < MAXP && i < me.parts.length; i++) {
    const p = me.parts[i]; if (p.root) break; if (!p.alive) continue; const d = me.a + p.dir, o = i * OWN_F, def = p.def; ownM[i] = 1;
    own[o] = RL_TYPE_ID[p.t] + 1; own[o + 1] = sg * (p.lx + p.sx) / 24; own[o + 2] = (p.ly + p.sy) / 12; own[o + 3] = rlC1(sg * (p.wx - me.x) / 20); own[o + 4] = rlC1((p.wy - me.y) / 20);
    own[o + 5] = Math.sin(d); own[o + 6] = sg * Math.cos(d); own[o + 7] = Math.max(p.hp, 0) / def.hp; own[o + 8] = def.cd > 0 ? rlCl(p.cd / def.cd, 0, 1) : 0;
    own[o + 9] = p.n / 4; own[o + 10] = partReady(me, p); own[o + 11] = p.touch > 0 ? 1 : 0; own[o + 12] = p.on ? 1 : 0;
  }
  if (en.alive) for (let i = 0; i < MAXP && i < en.parts.length; i++) {
    const p = en.parts[i]; if (!p.alive) continue; const rp = p.root || p, d = en.a + p.dir, o = i * FOE_F; foeM[i] = 1;
    foe[o] = RL_TYPE_ID[p.t] + 1; foe[o + 1] = rlCl(sg * (p.wx - me.x) / 150, -2, 2); foe[o + 2] = rlCl((p.wy - me.y) / 150, -2, 2); foe[o + 3] = Math.sin(d); foe[o + 4] = sg * Math.cos(d);
    foe[o + 5] = Math.max(rp.hp, 0) / p.def.hp; foe[o + 6] = partReady(en, rp); foe[o + 7] = rp.on ? 1 : 0;
  }
  const c = [], add = (kind, x, y, vx, vy, owner, extra) => {
    const dx = sg * (x - me.x), dy = y - me.y;
    c.push([dx * dx + dy * dy, kind, rlCl(dx / 150, -3, 3), rlCl(dy / 150, -3, 3), rlC1(sg * vx / 300), rlC1(vy / 300), owner < 0 || owner == null ? 0 : owner === side ? 1 : -1, extra]);
  };
  for (const q of f.shells) add(1 + RL_SHELLS.indexOf(q.kind), q.x, q.y, q.vx, q.vy, q.owner, q.kind === 'grenade' ? (q.fuse - q.age) / 2.5 : 0);
  for (const m of f.mines) if (!m.dead) add(8, m.x, m.y, 0, 0, m.owner, m.age < 1 ? 1 : 0);
  for (const p of f.props) if (p.alive) add(p.kind === 'keg' ? 9 : 10, p.x, p.y, p.vx, p.vy, -1, 0);
  for (const q of f.crates) if (!q.dead) add(11 + RL_CRATES.indexOf(q.kind), q.x, q.y, 0, q.drop ? 35 : 0, -1, 0);
  for (const z of f.fans) add(15, (z.x0 + z.x1) / 2, me.y, 0, 0, -1, sg * Math.sign(z.ax));
  for (const v of f.vents) add(16, v.x, v.y, 0, 0, -1, v.on ? 1 : 0);
  c.sort((a, b) => a[0] - b[0]);
  const obj = new Float32Array(MAX_OBJ * OBJ_F), objM = new Uint8Array(MAX_OBJ);
  for (let i = 0; i < MAX_OBJ && i < c.length; i++) { objM[i] = 1; for (let j = 0; j < OBJ_F; j++) obj[i * OBJ_F + j] = c[i][j + 1]; }

  // 2D coarse terrain vision: [4, 18, 32] = fraction of [dirt, metal, girder, ice] per 20x20 block.
  const map = new Float32Array(MAP_C * MAP_H * MAP_W), T = f.terrain, plane = MAP_H * MAP_W;
  for (let my = 0; my < MAP_H; my++) {
    for (let mxI = 0; mxI < MAP_W; mxI++) {
      let c0 = 0, c1 = 0, c2 = 0, c3 = 0;
      for (let dy = 0; dy < 10; dy++) {
        const row = (my * 20 + dy * 2) * W;
        for (let dx = 0; dx < 10; dx++) {
          const rx = mxI * 20 + dx * 2, x = side === 0 ? rx : (W - 1) - rx, tv = T[row + x];
          if (tv === 1) c0++; else if (tv === 2) c1++; else if (tv === 3) c2++; else if (tv === 4) c3++;
        }
      }
      const idx = my * MAP_W + mxI;
      map[idx] = c0 * 0.01; map[plane + idx] = c1 * 0.01; map[2 * plane + idx] = c2 * 0.01; map[3 * plane + idx] = c3 * 0.01;
    }
  }
  return { glob, own, ownM, foe, foeM, obj, objM, map };
}
