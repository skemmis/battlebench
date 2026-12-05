// Zero-dependency 60 FPS browser inference for ALL 4 BattleBench Fluid 3v3 HeadCortex architectures!
// Supports: 'flat' (v1/v2), 'rolesplit' (v3), 'attn' (v3), and 'dualstream' (v3).
// Outputs: [cmd_fwd, cmd_lat, throttle, limb_a, limb_b, limb_c, light_a, light_b]

function linTanh(W, b, x, out) {
  const R = W.length, C = x.length;
  for (let i = 0; i < R; i++) {
    let s = b[i];
    const row = W[i];
    for (let j = 0; j < C; j++) s += row[j] * x[j];
    out[i] = Math.tanh(s);
  }
}

function linRaw(W, b, x, out) {
  const R = W.length, C = x.length;
  for (let i = 0; i < R; i++) {
    let s = b ? b[i] : 0;
    const row = W[i];
    for (let j = 0; j < C; j++) s += row[j] * x[j];
    out[i] = s;
  }
}

function gruStep(wIh, bIh, wHh, bHh, xIn, h, gi, gh, H, leak = 0) {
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
    const hRaw = (1 - z) * n + z * h[i];
    h[i] = leak > 0 ? leak * h[i] + (1 - leak) * hRaw : hRaw;
  }
}

export function loadHeadCortex(w) {
  const IN = w.obs_dim, H = w.hidden, ACT = w.act_dim;
  const arch = w.arch || 'flat';

  if (arch === 'tectal_micro') {
    const unit2 = (x, y, minN = 0.05) => {
      const n = Math.max(minN, Math.sqrt(x * x + y * y + 1e-6));
      return [x / n, y / n];
    };
    return function createTectalMicro() {
      const h = new Float32Array(H), x1 = new Float32Array(H);
      const gi = new Float32Array(3 * H), gh = new Float32Array(3 * H);
      const sens = new Float32Array(14), inp = new Float32Array(17);
      const hoH = new Float32Array(16), hoS = new Float32Array(16), ho = new Float32Array(16);
      const vx = new Float32Array(10), vy = new Float32Array(10);
      const out = new Float32Array(ACT);
      return {
        reset() { h.fill(0); },
        step(obs) {
          const canOrb = obs[15] > 0.5 ? 1 : 0;
          const hasPad = obs[29] > 0.05 ? 1 : 0;
          const hasM0 = obs[30] > 0.5 ? 1 : 0;
          const hasM1 = obs[36] > 0.5 ? 1 : 0;
          const hasOpp = obs[42] > 0.5 ? 1 : 0;

          const orx = obs[16], ory = obs[17];
          const opx = obs[16] + 0.35 * obs[18], opy = obs[17] + 0.35 * obs[19];
          const arx = obs[20], ary = obs[21];
          const [gdx0, gdy0] = unit2(orx - arx, ory - ary, 1e-4);
          const gdx = gdx0 * canOrb, gdy = gdy0 * canOrb;
          const on = Math.sqrt(opx * opx + opy * opy + 1e-6);
          const alignDot = ((opx * gdx + opy * gdy) / Math.max(on, 1e-4)) * canOrb;
          const distOrb = Math.min(2.0, on) * canOrb;
          const lowFuel = obs[3] < 0.28 ? 1 : 0;
          const oppD = Math.min(2.0, Math.sqrt(obs[22] * obs[22] + obs[23] * obs[23] + 1e-6));

          sens[0] = canOrb; sens[1] = alignDot; sens[2] = distOrb; sens[3] = obs[3];
          sens[4] = lowFuel; sens[5] = hasPad; sens[6] = hasM0; sens[7] = hasM1;
          sens[8] = hasOpp; sens[9] = obs[9]; sens[10] = obs[12]; sens[11] = obs[14];
          sens[12] = oppD; sens[13] = obs[0];
          for (let i = 0; i < 14; i++) inp[i] = sens[i];
          inp[14] = obs[5]; inp[15] = obs[6]; inp[16] = obs[7];

          linTanh(w.w_fc1, w.b_fc1, inp, x1);
          gruStep(w.w_ih, w.b_ih, w.w_hh, w.b_hh, x1, h, gi, gh, H);
          linRaw(w.w_hhd, w.b_hhd, h, hoH);
          linRaw(w.w_hs, null, sens, hoS);
          const s0 = obs[5], s1 = obs[6], s2 = obs[7];
          for (let i = 0; i < 16; i++) {
            ho[i] = hoH[i] + hoS[i] + s0 * w.role_bias[0][i] + s1 * w.role_bias[1][i] + s2 * w.role_bias[2][i];
          }

          const cross = opx * gdy - opy * gdx;
          const side = cross >= 0 ? 1 : -1;
          const [ax, ay] = unit2(arx - 0.10 * gdx, ary - 0.10 * gdy, 0.05);
          const [sx, sy] = unit2(opx + 0.12 * gdx, opy + 0.12 * gdy, 0.05);
          const [wx, wy] = unit2(-0.70 * gdx + (-gdy) * side * 0.85, -0.70 * gdy + gdx * side * 0.85, 0.05);
          const [gx, gy] = unit2(obs[22], obs[23], 0.05);
          const [px, py] = unit2(obs[26], obs[27], 0.05);
          const [dx, dy] = unit2(obs[24], obs[25], 0.05);
          const [ex, ey] = unit2(obs[43], obs[44], 0.05);
          const [bx, by] = unit2(arx - 0.28 * gdx, ary - 0.28 * gdy, 0.05);

          vx[0] = ax * canOrb; vy[0] = ay * canOrb;
          vx[1] = sx * canOrb; vy[1] = sy * canOrb;
          vx[2] = wx * canOrb; vy[2] = wy * canOrb;
          vx[3] = gx;          vy[3] = gy;
          vx[4] = px * hasPad; vy[4] = py * hasPad;
          vx[5] = dx;          vy[5] = dy;
          vx[6] = obs[31] * hasM0; vy[6] = obs[32] * hasM0;
          vx[7] = obs[37] * hasM1; vy[7] = obs[38] * hasM1;
          vx[8] = -ex * hasOpp; vy[8] = -ey * hasOpp;
          vx[9] = bx * canOrb + dx * (1 - canOrb); vy[9] = by * canOrb + dy * (1 - canOrb);
          const vis = [canOrb, canOrb, canOrb, 1, hasPad, 1, hasM0, hasM1, hasOpp, 1];

          let bestI = 0, bestS = -1e9;
          for (let i = 0; i < 10; i++) {
            const sc = ho[i] - (1 - vis[i]) * 1e4;
            if (sc > bestS) { bestS = sc; bestI = i; }
          }
          out[0] = vx[bestI];
          out[1] = vy[bestI];
          for (let a = 0; a < 6; a++) out[2 + a] = Math.tanh(ho[10 + a]);
          return out;
        },
      };
    };
  }

  if (arch === 'tectal_cat') {
    const rIdx = w.reflex_idx;
    const R_IN = rIdx.length, R_H = w.b_ref1.length;
    const hasGeo = w.role_w[0][0].length === H + 3;
    const fc1HasGeo = w.w_fc1[0].length === IN + 3;
    const unit2 = (x, y, minN = 0.15) => {
      const n = Math.max(minN, Math.sqrt(x * x + y * y + 1e-6));
      return [x / n, y / n];
    };
    return function createTectalCat() {
      const h = new Float32Array(H), x1 = new Float32Array(H), x2 = new Float32Array(H);
      const obsAug = new Float32Array(fc1HasGeo ? IN + 3 : IN);
      const hin = new Float32Array(hasGeo ? H + 3 : H);
      const gi = new Float32Array(3 * H), gh = new Float32Array(3 * H);
      const rIn = new Float32Array(R_IN), rH = new Float32Array(R_H), rOut = new Float32Array(6);
      const o0 = new Float32Array(16), o1 = new Float32Array(16), o2 = new Float32Array(16), ho = new Float32Array(16);
      const vx = new Float32Array(10), vy = new Float32Array(10);
      const out = new Float32Array(ACT);
      return {
        reset() { h.fill(0); },
        step(obs) {
          const canOrb = obs[15] > 0.5 ? 1 : 0;
          const hasPad = obs[29] > 0.05 ? 1 : 0;
          const hasM0 = obs[30] > 0.5 ? 1 : 0;
          const hasM1 = obs[36] > 0.5 ? 1 : 0;
          const hasOpp = obs[42] > 0.5 ? 1 : 0;

          let vis, alignDot = 0, distOrb = 0, lowFuel = 0;
          if (hasGeo) {
            const orx = obs[16], ory = obs[17];
            const opx = obs[16] + 0.35 * obs[18], opy = obs[17] + 0.35 * obs[19];
            const arx = obs[20], ary = obs[21];
            const [gdx0, gdy0] = unit2(orx - arx, ory - ary, 1e-4);
            const gdx = gdx0 * canOrb, gdy = gdy0 * canOrb;
            const on = Math.sqrt(opx * opx + opy * opy + 1e-6);
            alignDot = ((opx * gdx + opy * gdy) / Math.max(on, 1e-4)) * canOrb;
            distOrb = Math.min(2.0, on) * canOrb;
            lowFuel = obs[3] < 0.25 ? 1 : 0;

            const cross = opx * gdy - opy * gdx;
            const side = cross >= 0 ? 1 : -1;
            const [ax, ay] = unit2(arx - 0.10 * gdx, ary - 0.10 * gdy, 0.05);
            const [sx, sy] = unit2(opx + 0.12 * gdx, opy + 0.12 * gdy, 0.05);
            const [wx, wy] = unit2(-0.70 * gdx + (-gdy) * side * 0.85, -0.70 * gdy + gdx * side * 0.85, 0.05);
            const [gx, gy] = unit2(obs[22], obs[23], 0.05);
            const [px, py] = unit2(obs[26], obs[27], 0.05);
            const [dx, dy] = unit2(obs[24], obs[25], 0.05);
            const [ex, ey] = unit2(obs[43], obs[44], 0.05);
            const [bx, by] = unit2(arx - 0.28 * gdx, ary - 0.28 * gdy, 0.05);

            vx[0] = ax * canOrb; vy[0] = ay * canOrb;
            vx[1] = sx * canOrb; vy[1] = sy * canOrb;
            vx[2] = wx * canOrb; vy[2] = wy * canOrb;
            vx[3] = gx;          vy[3] = gy;
            vx[4] = px * hasPad; vy[4] = py * hasPad;
            vx[5] = dx;          vy[5] = dy;
            vx[6] = obs[31] * hasM0; vy[6] = obs[32] * hasM0;
            vx[7] = obs[37] * hasM1; vy[7] = obs[38] * hasM1;
            vx[8] = -ex * hasOpp; vy[8] = -ey * hasOpp;
            vx[9] = bx * canOrb + dx * (1 - canOrb); vy[9] = by * canOrb + dy * (1 - canOrb);
            vis = [canOrb, canOrb, canOrb, 1, hasPad, 1, hasM0, hasM1, hasOpp, 1];
          } else {
            const [ax, ay] = unit2(obs[20], obs[21]);
            const [ox, oy] = unit2(obs[16] + 0.45 * obs[18], obs[17] + 0.45 * obs[19]);
            const [gx, gy] = unit2(obs[22], obs[23]);
            const [px, py] = unit2(obs[26], obs[27]);
            const [dx, dy] = unit2(obs[24], obs[25]);
            const [ex, ey] = unit2(obs[43], obs[44]);
            vx[0] = ax * canOrb; vy[0] = ay * canOrb;
            vx[1] = ox * canOrb; vy[1] = oy * canOrb;
            vx[2] = gx;          vy[2] = gy;
            vx[3] = px * hasPad; vy[3] = py * hasPad;
            vx[4] = dx;          vy[4] = dy;
            vx[5] = obs[31] * hasM0; vy[5] = obs[32] * hasM0;
            vx[6] = obs[37] * hasM1; vy[6] = obs[38] * hasM1;
            vx[7] = -ex * hasOpp; vy[7] = -ey * hasOpp;
            vx[8] = -gy;         vy[8] = gx;
            vx[9] = gy;          vy[9] = -gx;
            vis = [canOrb, canOrb, 1, hasPad, 1, hasM0, hasM1, hasOpp, 1, 1];
          }

          if (fc1HasGeo) {
            for (let i = 0; i < IN; i++) obsAug[i] = obs[i];
            obsAug[IN] = alignDot; obsAug[IN + 1] = distOrb; obsAug[IN + 2] = lowFuel;
            linTanh(w.w_fc1, w.b_fc1, obsAug, x1);
          } else {
            linTanh(w.w_fc1, w.b_fc1, obs, x1);
          }
          linTanh(w.w_fc2, w.b_fc2, x1, x2);
          gruStep(w.w_ih, w.b_ih, w.w_hh, w.b_hh, x2, h, gi, gh, H);

          for (let i = 0; i < H; i++) hin[i] = h[i];
          if (hasGeo) { hin[H] = alignDot; hin[H + 1] = distOrb; hin[H + 2] = lowFuel; }

          linRaw(w.role_w[0], w.role_b[0], hin, o0);
          linRaw(w.role_w[1], w.role_b[1], hin, o1);
          linRaw(w.role_w[2], w.role_b[2], hin, o2);
          const s0 = obs[5], s1 = obs[6], s2 = obs[7];
          for (let i = 0; i < 16; i++) ho[i] = s0 * o0[i] + s1 * o1[i] + s2 * o2[i];

          let bestI = 0, bestS = -1e9;
          for (let i = 0; i < 10; i++) {
            const sc = ho[i] - (1 - vis[i]) * 1e4;
            if (sc > bestS) { bestS = sc; bestI = i; }
          }

          for (let i = 0; i < R_IN; i++) rIn[i] = obs[rIdx[i]];
          linTanh(w.w_ref1, w.b_ref1, rIn, rH);
          linRaw(w.w_ref2, w.b_ref2, rH, rOut);

          out[0] = vx[bestI];
          out[1] = vy[bestI];
          for (let a = 0; a < 6; a++) out[2 + a] = Math.tanh(ho[10 + a] + rOut[a]);
          return out;
        },
      };
    };
  }

  if (arch === 'tectal') {
    const rIdx = w.reflex_idx;
    const R_IN = rIdx.length, R_H = w.b_ref1.length;
    const unit2 = (x, y) => {
      const n = Math.max(0.15, Math.sqrt(x * x + y * y + 1e-6));
      return [x / n, y / n];
    };
    const nRoleOut = w.role_b[0].length;
    const hasOpp = nRoleOut === 16;
    const nVec = hasOpp ? 8 : 7;
    return function createTectal() {
      const h = new Float32Array(H), x1 = new Float32Array(H), x2 = new Float32Array(H);
      const gi = new Float32Array(3 * H), gh = new Float32Array(3 * H);
      const rIn = new Float32Array(R_IN), rH = new Float32Array(R_H), rOut = new Float32Array(ACT);
      const o0 = new Float32Array(nRoleOut), o1 = new Float32Array(nRoleOut), o2 = new Float32Array(nRoleOut), ho = new Float32Array(nRoleOut);
      const sc = new Float32Array(nVec), vx = new Float32Array(nVec), vy = new Float32Array(nVec);
      const out = new Float32Array(ACT);
      return {
        reset() { h.fill(0); },
        step(obs) {
          linTanh(w.w_fc1, w.b_fc1, obs, x1);
          linTanh(w.w_fc2, w.b_fc2, x1, x2);
          gruStep(w.w_ih, w.b_ih, w.w_hh, w.b_hh, x2, h, gi, gh, H);
          linRaw(w.role_w[0], w.role_b[0], h, o0);
          linRaw(w.role_w[1], w.role_b[1], h, o1);
          linRaw(w.role_w[2], w.role_b[2], h, o2);
          const s0 = obs[5], s1 = obs[6], s2 = obs[7];
          for (let i = 0; i < nRoleOut; i++) ho[i] = s0 * o0[i] + s1 * o1[i] + s2 * o2[i];

          const canOrb = obs[15] > 0.5 ? 1 : 0;
          const hasPad = obs[29] > 0.05 ? 1 : 0;
          const hasM0 = obs[30] > 0.5 ? 1 : 0;
          const hasM1 = obs[36] > 0.5 ? 1 : 0;
          const [ax, ay] = unit2(obs[20], obs[21]);
          const [ox, oy] = unit2(obs[16] + 0.45 * obs[18], obs[17] + 0.45 * obs[19]);
          const [px, py] = unit2(obs[26], obs[27]);
          const [dx, dy] = unit2(obs[24], obs[25]);
          let vis;
          if (hasOpp) {
            const [gx, gy] = unit2(obs[22], obs[23]);
            vx[0] = ax * canOrb; vy[0] = ay * canOrb;
            vx[1] = ox * canOrb; vy[1] = oy * canOrb;
            vx[2] = gx;          vy[2] = gy;
            vx[3] = px * hasPad; vy[3] = py * hasPad;
            vx[4] = dx;          vy[4] = dy;
            vx[5] = obs[31] * hasM0; vy[5] = obs[32] * hasM0;
            vx[6] = obs[37] * hasM1; vy[6] = obs[38] * hasM1;
            vx[7] = Math.tanh(ho[8]); vy[7] = Math.tanh(ho[9]);
            vis = [canOrb, canOrb, 1, hasPad, 1, hasM0, hasM1, 1];
          } else {
            vx[0] = ax * canOrb; vy[0] = ay * canOrb;
            vx[1] = ox * canOrb; vy[1] = oy * canOrb;
            vx[2] = px * hasPad; vy[2] = py * hasPad;
            vx[3] = dx;          vy[3] = dy;
            vx[4] = obs[31] * hasM0; vy[4] = obs[32] * hasM0;
            vx[5] = obs[37] * hasM1; vy[5] = obs[38] * hasM1;
            vx[6] = Math.tanh(ho[7]); vy[6] = Math.tanh(ho[8]);
            vis = [canOrb, canOrb, hasPad, 1, hasM0, hasM1, 1];
          }

          let mx = -1e9;
          for (let i = 0; i < nVec; i++) {
            sc[i] = ho[i] * 3.0 - (1 - vis[i]) * 1e4;
            if (sc[i] > mx) mx = sc[i];
          }
          let sumE = 0;
          for (let i = 0; i < nVec; i++) { sc[i] = Math.exp(sc[i] - mx); sumE += sc[i]; }
          let sf = 0, sl = 0;
          for (let i = 0; i < nVec; i++) { const wt = sc[i] / sumE; sf += wt * vx[i]; sl += wt * vy[i]; }

          for (let i = 0; i < R_IN; i++) rIn[i] = obs[rIdx[i]];
          linTanh(w.w_ref1, w.b_ref1, rIn, rH);
          linRaw(w.w_ref2, w.b_ref2, rH, rOut);

          const restOff = nVec + 2;
          out[0] = Math.tanh(sf * 1.45 + rOut[0]);
          out[1] = Math.tanh(sl * 1.45 + rOut[1]);
          for (let a = 2; a < ACT; a++) out[a] = Math.tanh(ho[restOff + a - 2] + rOut[a]);
          return out;
        },
      };
    };
  }

  if (arch === 'rolesplit') {
    const rIdx = w.reflex_idx;
    const R_IN = rIdx.length, R_H = w.b_ref1.length;
    return function createRoleSplit() {
      const h = new Float32Array(H), x1 = new Float32Array(H), x2 = new Float32Array(H);
      const gi = new Float32Array(3 * H), gh = new Float32Array(3 * H);
      const rIn = new Float32Array(R_IN), rH = new Float32Array(R_H), rOut = new Float32Array(ACT);
      const o0 = new Float32Array(ACT), o1 = new Float32Array(ACT), o2 = new Float32Array(ACT);
      const out = new Float32Array(ACT);
      return {
        reset() { h.fill(0); },
        step(obs) {
          linTanh(w.w_fc1, w.b_fc1, obs, x1);
          linTanh(w.w_fc2, w.b_fc2, x1, x2);
          gruStep(w.w_ih, w.b_ih, w.w_hh, w.b_hh, x2, h, gi, gh, H);
          linRaw(w.role_w[0], w.role_b[0], h, o0);
          linRaw(w.role_w[1], w.role_b[1], h, o1);
          linRaw(w.role_w[2], w.role_b[2], h, o2);
          for (let i = 0; i < R_IN; i++) rIn[i] = obs[rIdx[i]];
          linTanh(w.w_ref1, w.b_ref1, rIn, rH);
          linRaw(w.w_ref2, w.b_ref2, rH, rOut);
          const s0 = obs[5], s1 = obs[6], s2 = obs[7];
          for (let a = 0; a < ACT; a++) out[a] = Math.tanh(s0 * o0[a] + s1 * o1[a] + s2 * o2[a] + rOut[a]);
          return out;
        },
      };
    };
  }

  if (arch === 'attn') {
    const D = w.d_emb, HD = D >> 1, invScale = 1 / Math.sqrt(HD);
    const sIdx = w.self_idx, rIdx = w.reflex_idx;
    const S_IN = sIdx.length, R_IN = rIdx.length, R_H = w.b_ref1.length;
    return function createEntityAttn() {
      const h = new Float32Array(H), gi = new Float32Array(3 * H), gh = new Float32Array(3 * H);
      const sIn = new Float32Array(S_IN), rIn = new Float32Array(R_IN), rH = new Float32Array(R_H);
      const tSelf = new Float32Array(D), tOrb = new Float32Array(D), tPad = new Float32Array(D);
      const tM0 = new Float32Array(D), tM1 = new Float32Array(D), tOpp = new Float32Array(D);
      const q = new Float32Array(D), ks = [new Float32Array(D), new Float32Array(D), new Float32Array(D), new Float32Array(D), new Float32Array(D)];
      const vs = [new Float32Array(D), new Float32Array(D), new Float32Array(D), new Float32Array(D), new Float32Array(D)];
      const ctx = new Float32Array(D), cat = new Float32Array(3 * D), x = new Float32Array(H);
      const aRaw = new Float32Array(ACT), rOut = new Float32Array(ACT), out = new Float32Array(ACT);
      const oOrb = new Float32Array(7), oPad = new Float32Array(4), oM0 = new Float32Array(6), oM1 = new Float32Array(6), oOpp = new Float32Array(5);
      const sc = new Float32Array(5);
      return {
        reset() { h.fill(0); },
        step(obs) {
          for (let i = 0; i < S_IN; i++) sIn[i] = obs[sIdx[i]];
          for (let i = 0; i < 7; i++) oOrb[i] = obs[15 + i];
          for (let i = 0; i < 4; i++) oPad[i] = obs[26 + i];
          for (let i = 0; i < 6; i++) { oM0[i] = obs[30 + i]; oM1[i] = obs[36 + i]; }
          for (let i = 0; i < 5; i++) oOpp[i] = obs[42 + i];
          linTanh(w.w_eself, w.b_eself, sIn, tSelf);
          linTanh(w.w_eorb, w.b_eorb, oOrb, tOrb);
          linTanh(w.w_epad, w.b_epad, oPad, tPad);
          linTanh(w.w_emate, w.b_emate, oM0, tM0);
          linTanh(w.w_emate, w.b_emate, oM1, tM1);
          linTanh(w.w_eopp, w.b_eopp, oOpp, tOpp);
          const ents = [tOrb, tPad, tM0, tM1, tOpp];
          linRaw(w.w_q, null, tSelf, q);
          for (let e = 0; e < 5; e++) {
            linRaw(w.w_k, null, ents[e], ks[e]);
            linRaw(w.w_v, null, ents[e], vs[e]);
          }
          ctx.fill(0);
          for (let head = 0; head < 2; head++) {
            const off = head * HD;
            let mx = -1e9;
            for (let e = 0; e < 5; e++) {
              let dot = 0;
              for (let j = 0; j < HD; j++) dot += q[off + j] * ks[e][off + j];
              sc[e] = dot * invScale;
              if (sc[e] > mx) mx = sc[e];
            }
            let sumE = 0;
            for (let e = 0; e < 5; e++) { sc[e] = Math.exp(sc[e] - mx); sumE += sc[e]; }
            for (let e = 0; e < 5; e++) {
              const wt = sc[e] / sumE;
              for (let j = 0; j < HD; j++) ctx[off + j] += wt * vs[e][off + j];
            }
          }
          for (let i = 0; i < D; i++) { cat[i] = tSelf[i]; cat[D + i] = ctx[i]; cat[2 * D + i] = tOrb[i]; }
          linTanh(w.w_fuse, w.b_fuse, cat, x);
          gruStep(w.w_ih, w.b_ih, w.w_hh, w.b_hh, x, h, gi, gh, H);
          linRaw(w.w_act, w.b_act, h, aRaw);
          for (let i = 0; i < R_IN; i++) rIn[i] = obs[rIdx[i]];
          linTanh(w.w_ref1, w.b_ref1, rIn, rH);
          linRaw(w.w_ref2, w.b_ref2, rH, rOut);
          for (let a = 0; a < ACT; a++) out[a] = Math.tanh(aRaw[a] + rOut[a]);
          return out;
        },
      };
    };
  }

  if (arch === 'dualstream') {
    return function createDualStream() {
      const h = new Float32Array(H), xs = new Float32Array(H), gi = new Float32Array(3 * H), gh = new Float32Array(3 * H);
      const xf1 = new Float32Array(H), xf2 = new Float32Array(H), gRaw = new Float32Array(H);
      const fused = new Float32Array(2 * H), aRaw = new Float32Array(ACT), out = new Float32Array(ACT);
      return {
        reset() { h.fill(0); },
        step(obs) {
          linTanh(w.w_sfc, w.b_sfc, obs, xs);
          gruStep(w.w_ih, w.b_ih, w.w_hh, w.b_hh, xs, h, gi, gh, H, 0.25);
          linTanh(w.w_ffc1, w.b_ffc1, obs, xf1);
          linTanh(w.w_ffc2, w.b_ffc2, xf1, xf2);
          linRaw(w.w_gate, w.b_gate, h, gRaw);
          for (let i = 0; i < H; i++) {
            const gate = 1 / (1 + Math.exp(-gRaw[i]));
            fused[i] = h[i];
            fused[H + i] = (xf2[i] + 0.5 * xf1[i]) * gate;
          }
          linRaw(w.w_act, w.b_act, fused, aRaw);
          for (let a = 0; a < ACT; a++) out[a] = Math.tanh(aRaw[a]);
          return out;
        },
      };
    };
  }

  // Default: 'flat' (v1 or v2)
  const isV2 = w.v === 2 || !!w.w_fc1;
  const wFc1 = isV2 ? w.w_fc1 : w.w_fc;
  const bFc1 = isV2 ? w.b_fc1 : w.b_fc;
  const wFc2 = isV2 ? w.w_fc2 : null;
  const bFc2 = isV2 ? w.b_fc2 : null;
  return function createFlat() {
    const h = new Float32Array(H), x1 = new Float32Array(H), x2 = new Float32Array(H);
    const gi = new Float32Array(3 * H), gh = new Float32Array(3 * H), aRaw = new Float32Array(ACT), out = new Float32Array(ACT);
    return {
      reset() { h.fill(0); },
      step(obs) {
        linTanh(wFc1, bFc1, obs, x1);
        let xIn = x1;
        if (wFc2) { linTanh(wFc2, bFc2, x1, x2); xIn = x2; }
        gruStep(w.w_ih, w.b_ih, w.w_hh, w.b_hh, xIn, h, gi, gh, H);
        linRaw(w.w_act, w.b_act, h, aRaw);
        for (let a = 0; a < ACT; a++) out[a] = Math.tanh(aRaw[a]);
        return out;
      },
    };
  };
}
