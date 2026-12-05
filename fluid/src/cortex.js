// Zero-dependency browser inference for the Level-2 Strategic HeadCortex (36 -> 48 -> GRU(48) -> 5).
// Outputs: [cmd_fwd, cmd_lat, throttle, light_a, light_b]
export function loadHeadCortex(w) {
  const IN = w.obs_dim, H = w.hidden, ACT = w.act_dim;
  const wFc = w.w_fc, bFc = w.b_fc;
  const wIh = w.w_ih, bIh = w.b_ih;
  const wHh = w.w_hh, bHh = w.b_hh;
  const wAct = w.w_act, bAct = w.b_act;

  return function createCortexInstance() {
    const h = new Float32Array(H);
    const xF = new Float32Array(H);
    const gi = new Float32Array(3 * H);
    const gh = new Float32Array(3 * H);
    const out = new Float32Array(ACT);

    return {
      reset() { h.fill(0); },
      step(obs) {
        for (let i = 0; i < H; i++) {
          let s = bFc[i];
          const row = wFc[i];
          for (let j = 0; j < IN; j++) s += row[j] * obs[j];
          xF[i] = Math.tanh(s);
        }
        for (let g = 0; g < 3 * H; g++) {
          let si = bIh[g], sh = bHh[g];
          const ri = wIh[g], rh = wHh[g];
          for (let j = 0; j < H; j++) {
            si += ri[j] * xF[j];
            sh += rh[j] * h[j];
          }
          gi[g] = si; gh[g] = sh;
        }
        for (let i = 0; i < H; i++) {
          const r = 1 / (1 + Math.exp(-(gi[i] + gh[i])));
          const z = 1 / (1 + Math.exp(-(gi[H + i] + gh[H + i])));
          const n = Math.tanh(gi[2 * H + i] + r * gh[2 * H + i]);
          h[i] = (1 - z) * n + z * h[i];
        }
        for (let a = 0; a < ACT; a++) {
          let s = bAct[a];
          const row = wAct[a];
          for (let j = 0; j < H; j++) s += row[j] * h[j];
          out[a] = Math.tanh(s);
        }
        return out;
      },
    };
  };
}
