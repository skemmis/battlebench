// Zero-dependency GRU actor inference for BattleBench Soccer neural policies.
export function loadPolicy(w) {
  const obsDim = w.obs_dim, actDim = w.act_dim, H = w.hidden;
  const wFc = w.w_fc, bFc = w.b_fc;
  const wIh = w.w_ih, bIh = w.b_ih;
  const wHh = w.w_hh, bHh = w.b_hh;
  const wOut = w.w_out, bOut = w.b_out;

  return function createInstance() {
    const h = new Float32Array(H);
    const x = new Float32Array(H);
    const gi = new Float32Array(3 * H);
    const gh = new Float32Array(3 * H);
    const act = new Float32Array(actDim);

    return function stepPolicy(obs) {
      // Layer 1: tanh(W_fc * obs + b_fc)
      for (let i = 0; i < H; i++) {
        let s = bFc[i];
        const row = wFc[i];
        for (let j = 0; j < obsDim; j++) s += row[j] * obs[j];
        x[i] = Math.tanh(s);
      }
      // GRU cell (PyTorch gate order: r, z, n)
      for (let g = 0; g < 3 * H; g++) {
        let si = bIh[g], sh = bHh[g];
        const ri = wIh[g], rh = wHh[g];
        for (let j = 0; j < H; j++) {
          si += ri[j] * x[j];
          sh += rh[j] * h[j];
        }
        gi[g] = si;
        gh[g] = sh;
      }
      for (let i = 0; i < H; i++) {
        const r = 1 / (1 + Math.exp(-(gi[i] + gh[i])));
        const z = 1 / (1 + Math.exp(-(gi[H + i] + gh[H + i])));
        const n = Math.tanh(gi[2 * H + i] + r * gh[2 * H + i]);
        h[i] = (1 - z) * n + z * h[i];
      }
      // Output: tanh(W_out * h + b_out)
      for (let i = 0; i < actDim; i++) {
        let s = bOut[i];
        const row = wOut[i];
        for (let j = 0; j < H; j++) s += row[j] * h[j];
        act[i] = Math.tanh(s);
      }
      return act;
    };
  };
}
