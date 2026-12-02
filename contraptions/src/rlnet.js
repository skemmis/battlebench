// Zero-dependency browser neural network runner for exported PyTorch Contraptions policies.
// Runs a clean 3-layer LayerNorm+Tanh MLP (exact match to contraptions/rl/model.py!) at 20 Hz.
import { OBS_DIM, ACT_DIM, buildObs, decodeAction } from './rlobs.js';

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

export function loadPolicy(weights) {
  // weights: { obs_dim, act_dim, hidden, fc1_w, fc1_b, ln1_w, ln1_b, fc2_w, fc2_b, ln2_w, ln2_b, out_w, out_b }
  const f32 = a => new Float32Array(a);
  const net = {
    fc1_w: f32(weights.fc1_w), fc1_b: f32(weights.fc1_b),
    ln1_w: f32(weights.ln1_w), ln1_b: f32(weights.ln1_b),
    fc2_w: f32(weights.fc2_w), fc2_b: f32(weights.fc2_b),
    ln2_w: f32(weights.ln2_w), ln2_b: f32(weights.ln2_b),
    out_w: f32(weights.out_w), out_b: f32(weights.out_b),
  };
  const obsBuf = new Float32Array(OBS_DIM);
  return function act(f, side) {
    buildObs(f, side, obsBuf, false);
    let h = linear(obsBuf, net.fc1_w, net.fc1_b);
    h = layerNorm(h, net.ln1_w, net.ln1_b);
    for (let i = 0; i < h.length; i++) h[i] = Math.tanh(h[i]);
    h = linear(h, net.fc2_w, net.fc2_b);
    h = layerNorm(h, net.ln2_w, net.ln2_b);
    for (let i = 0; i < h.length; i++) h[i] = Math.tanh(h[i]);
    const raw = linear(h, net.out_w, net.out_b);
    const out = new Float32Array(ACT_DIM);
    for (let i = 0; i < ACT_DIM; i++) out[i] = Math.tanh(raw[i]);
    return decodeAction(f.bots[side], out);
  };
}
