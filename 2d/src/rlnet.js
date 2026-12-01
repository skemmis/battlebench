// Runs a trained policy network in the page: the same maths as rl/model.py, in plain JS.
import { PARTS } from './sim.js';
import { DIMS, observeRL } from './rlobs.js';
import { decodeAction, ACT, AIM_BINS, POW_BINS } from './rlact.js';
const RL_NAMES = Object.keys(PARTS);
const RL_GATED = RL_NAMES.map(n => !!PARTS[n].mode);

export function loadNet(json) {
  const T = {};
  for (const [k, v] of Object.entries(json.tensors)) {
    const bin = typeof atob === 'function' ? Uint8Array.from(atob(v.b64), ch => ch.charCodeAt(0)) : new Uint8Array(Buffer.from(v.b64, 'base64'));
    T[k] = { shape: v.shape, d: new Float32Array(bin.buffer, bin.byteOffset, bin.byteLength / 4) };
  }
  return { cfg: json.cfg, T, name: json.name };
}
const rlLin = (T, name, x) => {
  const w = T[name + '.weight'], b = T[name + '.bias'].d, out = w.shape[0], inn = w.shape[1], y = new Float32Array(out), wd = w.d;
  for (let o = 0; o < out; o++) { let s = b[o], r = o * inn; for (let i = 0; i < inn; i++) s += wd[r + i] * x[i]; y[o] = s; }
  return y;
};
const rlConv2d = (T, name, x, inH, inW, stride, pad) => {
  const w = T[name + '.weight'], b = T[name + '.bias'].d, wd = w.d;
  const [outC, inC, kH, kW] = w.shape;
  const outH = Math.floor((inH + 2 * pad - kH) / stride) + 1;
  const outW = Math.floor((inW + 2 * pad - kW) / stride) + 1;
  const y = new Float32Array(outC * outH * outW);
  for (let oc = 0; oc < outC; oc++) {
    const bias = b[oc];
    for (let oy = 0; oy < outH; oy++) for (let ox = 0; ox < outW; ox++) {
      let s = bias;
      for (let ic = 0; ic < inC; ic++) {
        const wOff = (oc * inC + ic) * kH * kW, xBase = ic * inH * inW;
        for (let ky = 0; ky < kH; ky++) {
          const iy = oy * stride - pad + ky; if (iy < 0 || iy >= inH) continue;
          for (let kx = 0; kx < kW; kx++) {
            const ix = ox * stride - pad + kx; if (ix < 0 || ix >= inW) continue;
            s += wd[wOff + ky * kW + kx] * x[xBase + iy * inW + ix];
          }
        }
      }
      y[(oc * outH + oy) * outW + ox] = s;
    }
  }
  return { d: y, c: outC, h: outH, w: outW };
};
const rlErf = x => { const s = x < 0 ? -1 : 1; x = Math.abs(x); const t = 1 / (1 + 0.3275911 * x); return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x)); };
const rlGelu = x => { for (let i = 0; i < x.length; i++) x[i] = 0.5 * x[i] * (1 + rlErf(x[i] / Math.SQRT2)); return x; };
const rlNorm = (T, name, x) => { const w = T[name + '.weight'].d, b = T[name + '.bias'].d, n = x.length, y = new Float32Array(n); let m = 0, v = 0; for (let i = 0; i < n; i++) m += x[i]; m /= n; for (let i = 0; i < n; i++) v += (x[i] - m) ** 2; const s = 1 / Math.sqrt(v / n + 1e-5); for (let i = 0; i < n; i++) y[i] = (x[i] - m) * s * w[i] + b[i]; return y; };
const rlAdd = (a, b, off) => { for (let i = 0; i < a.length; i++) a[i] += b[(off || 0) + i]; return a; };
const rlSig = x => 1 / (1 + Math.exp(-x));

function encodeMapTokens(T, map, d, kind) {
  const c1 = rlConv2d(T, 'map_c1', map, DIMS.MAP_H, DIMS.MAP_W, 2, 1); rlGelu(c1.d);
  const c2 = rlConv2d(T, 'map_c2', c1.d, c1.h, c1.w, 2, 1); rlGelu(c2.d);
  const out = [], mpos = T['map_pos'].d;
  const rowBands = [[0, 2], [2, 5]];
  for (let ri = 0; ri < 2; ri++) {
    const [y0, y1] = rowBands[ri];
    for (let ci = 0; ci < 4; ci++) {
      const x0 = ci * 2, x1 = x0 + 2, cnt = (y1 - y0) * (x1 - x0);
      const vec = new Float32Array(c2.c);
      for (let ch = 0; ch < c2.c; ch++) {
        let s = 0;
        for (let yy = y0; yy < y1; yy++) for (let xx = x0; xx < x1; xx++) s += c2.d[(ch * c2.h + yy) * c2.w + xx];
        vec[ch] = s / cnt;
      }
      const ti = ri * 4 + ci;
      out.push(rlAdd(rlAdd(rlLin(T, 'map_proj', vec), mpos, ti * d), kind, 4 * d));
    }
  }
  return out;
}

// One decision for one bot. h is the recurrent state (Float32Array, updated in place). Returns the action row.
export function policyStep(net, o, h, rand) {
  const { T, cfg } = net, d = cfg.d, H = cfg.heads, dh = d / H, { MAXP, OWN_F, FOE_F, MAX_OBJ, OBJ_F } = DIMS, kind = T['kind'].d;
  const toks = [], ownIdx = [];
  const g = rlLin(T, 'glob_in.2', rlGelu(rlLin(T, 'glob_in.0', o.glob))); toks.push(rlAdd(g, kind, 0));
  for (let i = 0; i < MAXP; i++) if (o.ownM[i]) { const f = o.own.subarray(i * OWN_F, (i + 1) * OWN_F); toks.push(rlAdd(rlAdd(rlLin(T, 'own_in', f.subarray(1)), T['type_emb.weight'].d, f[0] * d), kind, d)); ownIdx.push(i); }
  for (let i = 0; i < MAXP; i++) if (o.foeM[i]) { const f = o.foe.subarray(i * FOE_F, (i + 1) * FOE_F); toks.push(rlAdd(rlAdd(rlLin(T, 'foe_in', f.subarray(1)), T['type_emb.weight'].d, f[0] * d), kind, 2 * d)); }
  for (let i = 0; i < MAX_OBJ; i++) if (o.objM[i]) { const f = o.obj.subarray(i * OBJ_F, (i + 1) * OBJ_F); toks.push(rlAdd(rlAdd(rlLin(T, 'obj_in', f.subarray(1)), T['obj_emb.weight'].d, f[0] * d), kind, 3 * d)); }
  for (const mt of encodeMapTokens(T, o.map, d, kind)) toks.push(mt);
  const L = toks.length; let x = toks;
  for (let l = 0; l < cfg.layers; l++) {
    const p = 'blocks.' + l + '.', qkv = x.map(t => rlLin(T, p + 'qkv', rlNorm(T, p + 'n1', t))), sc = 1 / Math.sqrt(dh), nx = [];
    for (let i = 0; i < L; i++) {
      const a = new Float32Array(d), qi = qkv[i];
      for (let hd = 0; hd < H; hd++) {
        const w = new Float64Array(L), off = hd * dh; let mxv = -1e30;
        for (let j = 0; j < L; j++) { let s = 0; const kj = qkv[j]; for (let c = 0; c < dh; c++) s += qi[off + c] * kj[d + off + c]; w[j] = s * sc; if (w[j] > mxv) mxv = w[j]; }
        let z = 0; for (let j = 0; j < L; j++) { w[j] = Math.exp(w[j] - mxv); z += w[j]; }
        for (let j = 0; j < L; j++) { const wj = w[j] / z, vj = qkv[j]; for (let c = 0; c < dh; c++) a[off + c] += wj * vj[2 * d + off + c]; }
      }
      const y = rlAdd(Float32Array.from(x[i]), rlLin(T, p + 'o', a));
      nx.push(rlAdd(y, rlLin(T, p + 'f2', rlGelu(rlLin(T, p + 'f1', rlNorm(T, p + 'n2', y))))));
    }
    x = nx;
  }
  x = x.map(t => rlNorm(T, 'norm', t));
  const cat = new Float32Array(2 * d); cat.set(x[0]); const n = ownIdx.length;
  for (let i = 0; i < n; i++) for (let c = 0; c < d; c++) cat[d + c] += x[1 + i][c] / Math.max(n, 1);
  const xin = rlGelu(rlLin(T, 'pre', cat)), C = cfg.core;
  const gi = rlLin(T, 'gru_ih', xin), gh = rlLin(T, 'gru_hh', h);
  for (let i = 0; i < C; i++) { const r = rlSig(gi[i] + gh[i]), z = rlSig(gi[C + i] + gh[C + i]), nn = Math.tanh(gi[2 * C + i] + r * gh[2 * C + i]); h[i] = (1 - z) * nn + z * h[i]; }
  const sample = (lg, a, b) => { let m = -1e30; for (let i = a; i < b; i++) if (lg[i] > m) m = lg[i]; let z = 0; for (let i = a; i < b; i++) z += Math.exp(lg[i] - m); let u = rand() * z; for (let i = a; i < b; i++) { u -= Math.exp(lg[i] - m); if (u <= 0) return i - a; } return b - a - 1; };
  const act = new Int8Array(ACT), mv = rlLin(T, 'move', h);
  act[0] = sample(mv, 0, 3); act[1] = sample(mv, 3, 5); act[2] = sample(mv, 5, 10);
  const logits = { move: mv, parts: [] }, aimEmb = T['aim_emb.weight'].d;
  for (let i = 0; i < n; i++) {
    const pi = ownIdx[i], ty = o.own[pi * OWN_F] - 1, ready = o.own[pi * OWN_F + 10] > 0.5;
    const inp = new Float32Array(d + C); inp.set(x[1 + i]); inp.set(h, d);
    const ph = rlGelu(rlLin(T, 'part_in', inp));
    const pa = rlLin(T, 'part_out', ph);
    logits.parts.push(pa);
    if (!RL_GATED[ty] || !ready) continue;
    const on = sample(pa, 0, 2), ab = sample(pa, 2, 2 + AIM_BINS);
    const phAim = rlAdd(Float32Array.from(ph), aimEmb, ab * d);
    const pw = rlLin(T, 'pow_head', phAim);
    act[3 + pi * 3] = on; act[4 + pi * 3] = ab; act[5 + pi * 3] = sample(pw, 0, POW_BINS);
  }
  return { act, logits };
}

// A pilot for the sim: bot.rl = makePilot(net). The sim calls it with the fight and the side.
export function makePilot(net) {
  return (f, side) => {
    const key = '__rl' + side; let st = f[key];
    if (!st) { let s = (f.seed * 2654435761 + side * 97 + 1) >>> 0; st = f[key] = { h: new Float32Array(net.cfg.core), rand: () => { s = (s + 0x6D2B79F5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; } }; }
    return decodeAction(f, side, policyStep(net, observeRL(f, side), st.h, st.rand).act);
  };
}
