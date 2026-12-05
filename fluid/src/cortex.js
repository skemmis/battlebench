// Zero-dependency browser inference for the Level-2 Strategic HeadCortex v2 (48 -> 96 -> 96 -> GRU(96) -> 8).
// Outputs: [cmd_fwd, cmd_lat, throttle, limb_a, limb_b, limb_c, light_a, light_b]
export function loadHeadCortex(w) {
  const IN = w.obs_dim, H = w.hidden, ACT = w.act_dim;
  const isV2 = w.v === 2;
  const wFc1 = isV2 ? w.w_fc1 : w.w_fc;
  const bFc1 = isV2 ? w.b_fc1 : w.b_fc;
  const wFc2 = isV2 ? w.w_fc2 : null;
  const bFc2 = isV2 ? w.b_fc2 : null;
  const wIh = w.w_ih, bIh = w.b_ih;
  const wHh = w.w_hh, bHh = w.b_hh;
  const wAct = w.w_act, bAct = w.b_act;

  return function createCortexInstance() {
    const h = new Float32Array(H);
    const x1 = new Float32Array(H);
    const x2 = new Float32Array(H);
    const gi = new Float32Array(3 * H);
    const gh = new Float32Array(3 * H);
    const out = new Float32Array(ACT);

    return {
      reset() { h.fill(0); },
      step(obs) {
        for (let i = 0; i < H; i++) {
          let s = bFc1[i];
          const row = wFc1[i];
          for (let j = 0; j < IN; j++) s += row[j] * obs[j];
          x1[i] = Math.tanh(s);
        }
        let xIn = x1;
        if (wFc2) {
          for (let i = 0; i < H; i++) {
            let s = bFc2[i];
            const row = wFc2[i];
            for (let j = 0; j < H; j++) s += row[j] * x1[j];
            x2[i] = Math.tanh(s);
          }
          xIn = x2;
        }
        for (let g = 0; g < 3 * H; g++) {
          let si = bIh[g], sh = bHh[g];
          const ri = wIh[g], rh = wHh[g];
          for (let j = 0; j < H; j++) {
            si += ri[j] * xIn[j];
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
