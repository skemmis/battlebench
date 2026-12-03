// Zero-dependency browser neural network runner for exported PyTorch Contraptions GRU & MLP policies.
// Supports stateful recurrent GRU memory (hidden state persisted per fight!) matching contraptions/rl/model.py 1:1.
import { OBS_DIM, ACT_DIM, buildObs, decodeAction } from './rlobs.js';

function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }

function layerNorm(x, gamma, beta) {
  const n = x.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  let varSum = 0;
  for (let i = 0; i < n; i++) { const d = x[i] - mean; varSum += d * d; }
  const inv = 1 / Math.sqrt(varSum / n + 1e-5);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = (x[i] - mean) * inv * gamma[i] + beta[i];
  return out;
}

function linear(x, w, b) {
  const outDim = b.length, inDim = x.length;
  const out = new Float32Array(outDim);
  for (let o = 0; o < outDim; o++) {
    let s = b[o], off = o * inDim;
    for (let i = 0; i < inDim; i++) s += w[off + i] * x[i];
    out[o] = s;
  }
  return out;
}

function gruStep(x, h, wIh, bIh, wHh, bHh) {
  const H = h.length;
  const gi = linear(x, wIh, bIh);
  const gh = linear(h, wHh, bHh);
  const next = new Float32Array(H);
  for (let i = 0; i < H; i++) {
    const r = sigmoid(gi[i] + gh[i]);
    const z = sigmoid(gi[H + i] + gh[H + i]);
    const n = Math.tanh(gi[2 * H + i] + r * gh[2 * H + i]);
    next[i] = (1 - z) * n + z * h[i];
  }
  return next;
}

function decTensor(v) {
  if (Array.isArray(v)) return new Float32Array(v);
  const b64 = v.f32 || v.q;
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  if (v.f32) return new Float32Array(bytes.buffer);
  const i16 = new Int16Array(bytes.buffer);
  const out = new Float32Array(i16.length);
  const s = v.s;
  for (let i = 0; i < i16.length; i++) out[i] = i16[i] * s;
  return out;
}

// Returns a factory: createRunner() -> stateful per-fight runner function(f, side)
export function loadPolicy(weights) {
  const f32 = decTensor;
  const hasGru = !!weights.gru_w_ih;
  const gruRes = !!weights.gru_res;
  const discrete = !!weights.discrete;
  const mbins = weights.mbins || [-1.0, -0.5, 0.0, 0.5, 1.0];
  const H = weights.hidden;
  const net = {
    hasGru, gruRes, discrete, mbins, H,
    fc1_w: f32(weights.fc1_w), fc1_b: f32(weights.fc1_b),
    ln1_w: f32(weights.ln1_w), ln1_b: f32(weights.ln1_b),
    gru_w_ih: hasGru ? f32(weights.gru_w_ih) : null,
    gru_b_ih: hasGru ? f32(weights.gru_b_ih) : null,
    gru_w_hh: hasGru ? f32(weights.gru_w_hh) : null,
    gru_b_hh: hasGru ? f32(weights.gru_b_hh) : null,
    fc2_w: f32(weights.fc2_w), fc2_b: f32(weights.fc2_b),
    ln2_w: f32(weights.ln2_w), ln2_b: f32(weights.ln2_b),
    out_w: f32(weights.out_w), out_b: f32(weights.out_b),
  };

  return function createRunner() {
    const obsBuf = new Float32Array(OBS_DIM);
    let hState = new Float32Array(H);
    let prevAct = new Float32Array(ACT_DIM);
    return function act(f, side) {
      buildObs(f, side, obsBuf, false, prevAct);
      let x = linear(obsBuf, net.fc1_w, net.fc1_b);
      x = layerNorm(x, net.ln1_w, net.ln1_b);
      for (let i = 0; i < x.length; i++) x[i] = Math.tanh(x[i]);
      if (net.hasGru) {
        hState = gruStep(x, hState, net.gru_w_ih, net.gru_b_ih, net.gru_w_hh, net.gru_b_hh);
        if (net.gruRes) {
          const sum = new Float32Array(H);
          for (let i = 0; i < H; i++) sum[i] = hState[i] + x[i];
          x = sum;
        } else {
          x = hState;
        }
      }
      x = linear(x, net.fc2_w, net.fc2_b);
      x = layerNorm(x, net.ln2_w, net.ln2_b);
      for (let i = 0; i < x.length; i++) x[i] = Math.tanh(x[i]);
      const raw = linear(x, net.out_w, net.out_b);
      const out = new Float32Array(ACT_DIM);
      if (net.discrete) {
        const nb = net.mbins.length;
        const cOff = 12 * nb;
        for (let m = 0; m < 12; m++) {
          let bi = 0, bv = raw[m * nb];
          for (let k = 1; k < nb; k++) {
            const v = raw[m * nb + k];
            if (v > bv) { bv = v; bi = k; }
          }
          out[m] = net.mbins[bi];
        }
        for (let c = 0; c < 4; c++) {
          out[12 + c] = raw[cOff + c * 2 + 1] > raw[cOff + c * 2] ? 1.0 : -1.0;
        }
      } else {
        for (let i = 0; i < ACT_DIM; i++) out[i] = Math.tanh(raw[i]);
      }
      const actObj = decodeAction(f.bots[side], out);
      prevAct.fill(0);
      const nMot = Object.keys(actObj.motors).length;
      const nCl = Object.keys(actObj.clamps).length;
      for (let i = 0; i < nMot; i++) prevAct[i] = out[i];
      for (let i = 0; i < nCl; i++) prevAct[12 + i] = out[12 + i];
      return actObj;
    };
  };
}
