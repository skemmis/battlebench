// Zero-dependency 60 FPS browser inference for ALL BattleBench Fluid HeadCortex architectures!
// Supports V4: 'attn_v4' (TypedEntityAttnGRU), 'film_res_v4' (SpeciesFiLMResGRU) — 76D obs -> 11D act.
// Supports legacy v1/v2/v3: 'flat', 'rolesplit', 'attn', 'dualstream', 'tectal', 'tectal_cat', 'tectal_micro'.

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

// --- V4 Optimized Float64Array U4 Math Primitives (bundler-safe _cx prefix) ---

function _cxSilu(x) {
  if (x >= 0) return x / (1 + Math.exp(-x));
  const ex = Math.exp(x);
  return (x * ex) / (1 + ex);
}

function _cxFlatF64(m) {
  if (!Array.isArray(m) || !Array.isArray(m[0])) return Float64Array.from(m);
  const R = m.length, C = m[0].length;
  const out = new Float64Array(R * C);
  for (let i = 0; i < R; i++) {
    const row = m[i], off = i * C;
    for (let j = 0; j < C; j++) out[off + j] = row[j];
  }
  return out;
}

function _cxVecF64(a) {
  return a ? Float64Array.from(a) : null;
}

function _cxLinRawU4(W, b, x, xOff, inDim, out, oOff, outDim) {
  const c4 = inDim & ~3;
  for (let i = 0; i < outDim; i++) {
    let s0 = b ? b[i] : 0, s1 = 0, s2 = 0, s3 = 0;
    const r = i * inDim;
    let j = 0;
    for (; j < c4; j += 4) {
      s0 += W[r + j] * x[xOff + j];
      s1 += W[r + j + 1] * x[xOff + j + 1];
      s2 += W[r + j + 2] * x[xOff + j + 2];
      s3 += W[r + j + 3] * x[xOff + j + 3];
    }
    let s = s0 + s1 + s2 + s3;
    for (; j < inDim; j++) s += W[r + j] * x[xOff + j];
    out[oOff + i] = s;
  }
}

function _cxLinSiluU4(W, b, x, xOff, inDim, out, oOff, outDim) {
  const c4 = inDim & ~3;
  for (let i = 0; i < outDim; i++) {
    let s0 = b ? b[i] : 0, s1 = 0, s2 = 0, s3 = 0;
    const r = i * inDim;
    let j = 0;
    for (; j < c4; j += 4) {
      s0 += W[r + j] * x[xOff + j];
      s1 += W[r + j + 1] * x[xOff + j + 1];
      s2 += W[r + j + 2] * x[xOff + j + 2];
      s3 += W[r + j + 3] * x[xOff + j + 3];
    }
    let s = s0 + s1 + s2 + s3;
    for (; j < inDim; j++) s += W[r + j] * x[xOff + j];
    out[oOff + i] = _cxSilu(s);
  }
}

function _cxLinTanhU4(W, b, x, xOff, inDim, out, oOff, outDim) {
  const c4 = inDim & ~3;
  for (let i = 0; i < outDim; i++) {
    let s0 = b ? b[i] : 0, s1 = 0, s2 = 0, s3 = 0;
    const r = i * inDim;
    let j = 0;
    for (; j < c4; j += 4) {
      s0 += W[r + j] * x[xOff + j];
      s1 += W[r + j + 1] * x[xOff + j + 1];
      s2 += W[r + j + 2] * x[xOff + j + 2];
      s3 += W[r + j + 3] * x[xOff + j + 3];
    }
    let s = s0 + s1 + s2 + s3;
    for (; j < inDim; j++) s += W[r + j] * x[xOff + j];
    out[oOff + i] = Math.tanh(s);
  }
}

function _cxLayerNorm(x, xOff, w, b, out, oOff, dim) {
  let sum = 0;
  for (let i = 0; i < dim; i++) sum += x[xOff + i];
  const mean = sum / dim;
  let vSum = 0;
  for (let i = 0; i < dim; i++) {
    const d = x[xOff + i] - mean;
    vSum += d * d;
  }
  const invStd = 1 / Math.sqrt(vSum / dim + 1e-5);
  for (let i = 0; i < dim; i++) {
    out[oOff + i] = (x[xOff + i] - mean) * invStd * w[i] + b[i];
  }
}

function _cxGruStepU4(wIh, bIh, wHh, bHh, xIn, inDim, h, gi, gh, H) {
  const in4 = inDim & ~3, h4 = H & ~3, g3 = 3 * H;
  for (let g = 0; g < g3; g++) {
    let i0 = bIh[g], i1 = 0, i2 = 0, i3 = 0;
    const ri = g * inDim;
    let j = 0;
    for (; j < in4; j += 4) {
      i0 += wIh[ri + j] * xIn[j];
      i1 += wIh[ri + j + 1] * xIn[j + 1];
      i2 += wIh[ri + j + 2] * xIn[j + 2];
      i3 += wIh[ri + j + 3] * xIn[j + 3];
    }
    let si = i0 + i1 + i2 + i3;
    for (; j < inDim; j++) si += wIh[ri + j] * xIn[j];
    gi[g] = si;

    let h0 = bHh[g], h1 = 0, h2 = 0, h3 = 0;
    const rh = g * H;
    let k = 0;
    for (; k < h4; k += 4) {
      h0 += wHh[rh + k] * h[k];
      h1 += wHh[rh + k + 1] * h[k + 1];
      h2 += wHh[rh + k + 2] * h[k + 2];
      h3 += wHh[rh + k + 3] * h[k + 3];
    }
    let sh = h0 + h1 + h2 + h3;
    for (; k < H; k++) sh += wHh[rh + k] * h[k];
    gh[g] = sh;
  }
  for (let i = 0; i < H; i++) {
    const r = 1 / (1 + Math.exp(-(gi[i] + gh[i])));
    const z = 1 / (1 + Math.exp(-(gi[H + i] + gh[H + i])));
    const n = Math.tanh(gi[2 * H + i] + r * gh[2 * H + i]);
    h[i] = (1 - z) * n + z * h[i];
  }
}

function _cxIsValidArch(arch) {
  return (
    arch === 'flat' ||
    arch === 'rolesplit' ||
    arch === 'attn' ||
    arch === 'dualstream' ||
    arch === 'tectal' ||
    arch === 'tectal_cat' ||
    arch === 'tectal_micro' ||
    arch === 'attn_v4' ||
    arch === 'film_res_v4'
  );
}

function _cxWrapFactory(rawFactory, meta) {
  function createInstance() {
    const inst = rawFactory();
    inst.version = meta.version;
    inst.arch = meta.arch;
    inst.obsDim = meta.obsDim;
    inst.actDim = meta.actDim;
    inst.hidden = meta.hidden;
    return inst;
  }
  createInstance.version = meta.version;
  createInstance.arch = meta.arch;
  createInstance.obsDim = meta.obsDim;
  createInstance.actDim = meta.actDim;
  createInstance.hidden = meta.hidden;
  return createInstance;
}

function _cxBuildAttnV4(w, IN, H, ACT) {
  if (IN !== 76) throw new Error(`attn_v4 requires obs_dim === 76, got ${IN}`);
  if (ACT !== 11) throw new Error(`attn_v4 requires act_dim === 11, got ${ACT}`);
  if (!Number.isInteger(H) || H <= 0) throw new Error(`attn_v4 requires positive integer hidden, got ${H}`);
  const wt = w.weights;
  if (!wt || typeof wt !== 'object' || Array.isArray(wt)) throw new Error('attn_v4 requires weights object');
  if (!Array.isArray(wt.w_hh) || wt.w_hh.length !== 3 * H) {
    throw new Error(`attn_v4 weights.w_hh must have ${3 * H} rows, got ${Array.isArray(wt.w_hh) ? wt.w_hh.length : typeof wt.w_hh}`);
  }

  const D = w.d_emb ?? wt.type_emb[0].length;
  const NH = w.n_heads ?? 4;
  if (D % NH !== 0) throw new Error(`attn_v4 d_emb (${D}) must be divisible by n_heads (${NH})`);
  const DH = D / NH;
  const GRU_IN = w.gru_in ?? wt.w_ih[0].length;
  const invScale = 1 / Math.sqrt(DH);

  const wEself = _cxFlatF64(wt.w_eself), bEself = _cxVecF64(wt.b_eself);
  const wEball = _cxFlatF64(wt.w_eball), bEball = _cxVecF64(wt.b_eball);
  const wEoppg = _cxFlatF64(wt.w_eoppg), bEoppg = _cxVecF64(wt.b_eoppg);
  const wEowng = _cxFlatF64(wt.w_eowng), bEowng = _cxVecF64(wt.b_eowng);
  const wEmate = _cxFlatF64(wt.w_emate), bEmate = _cxVecF64(wt.b_emate);
  const wEopp = _cxFlatF64(wt.w_eopp), bEopp = _cxVecF64(wt.b_eopp);
  const wEpad = _cxFlatF64(wt.w_epad), bEpad = _cxVecF64(wt.b_epad);
  const typeEmb = _cxFlatF64(wt.type_emb);

  const lnAttnW = _cxVecF64(wt.ln_attn_w), lnAttnB = _cxVecF64(wt.ln_attn_b);
  const wQ = _cxFlatF64(wt.w_q), wK = _cxFlatF64(wt.w_k);
  const wV = _cxFlatF64(wt.w_v), wO = _cxFlatF64(wt.w_o);
  const lnPostW = _cxVecF64(wt.ln_post_w), lnPostB = _cxVecF64(wt.ln_post_b);

  const wFuse = _cxFlatF64(wt.w_fuse), bFuse = _cxVecF64(wt.b_fuse);
  const lnFuseW = _cxVecF64(wt.ln_fuse_w), lnFuseB = _cxVecF64(wt.ln_fuse_b);

  const wIh = _cxFlatF64(wt.w_ih), bIh = _cxVecF64(wt.b_ih);
  const wHh = _cxFlatF64(wt.w_hh), bHh = _cxVecF64(wt.b_hh);
  const wAct = _cxFlatF64(wt.w_act), bAct = _cxVecF64(wt.b_act);

  return function createAttnV4() {
    const h = new Float64Array(H);
    const gi = new Float64Array(3 * H), gh = new Float64Array(3 * H);
    const tokens = new Float64Array(8 * D);
    const tn = new Float64Array(8 * D);
    const Q = new Float64Array(8 * D), K = new Float64Array(8 * D), V = new Float64Array(8 * D);
    const ctx = new Float64Array(8 * D);
    const tRes = new Float64Array(8 * D), tPost = new Float64Array(8 * D);
    const sc = new Float64Array(8);
    const valid = new Uint8Array(8);
    const readout = new Float64Array(3 * D);
    const fRaw = new Float64Array(GRU_IN), xIn = new Float64Array(GRU_IN);
    const out = new Float32Array(ACT);

    return {
      reset() { h.fill(0); },
      step(obs) {
        if (!obs || obs.length !== IN) {
          throw new Error(`attn_v4 step(obs) expected length ${IN}, got ${obs ? obs.length : obs}`);
        }
        // 1. Validity mask (tokens 0..3 always valid -> count in [4, 8])
        valid[0] = 1; valid[1] = 1; valid[2] = 1; valid[3] = 1;
        valid[4] = obs[46] > 0.5 ? 1 : 0;
        valid[5] = obs[55] > 0.5 ? 1 : 0;
        valid[6] = obs[64] > 0.5 ? 1 : 0;
        valid[7] = obs[73] > 0.01 ? 1 : 0;

        // 2. Encode valid entity slices + add learned type embeddings (skip invalid completely!)
        _cxLinSiluU4(wEself, bEself, obs, 0, 28, tokens, 0, D);
        _cxLinSiluU4(wEball, bEball, obs, 28, 10, tokens, D, D);
        _cxLinSiluU4(wEoppg, bEoppg, obs, 38, 4, tokens, 2 * D, D);
        _cxLinSiluU4(wEowng, bEowng, obs, 42, 4, tokens, 3 * D, D);
        if (valid[4]) _cxLinSiluU4(wEmate, bEmate, obs, 46, 9, tokens, 4 * D, D);
        if (valid[5]) _cxLinSiluU4(wEopp, bEopp, obs, 55, 9, tokens, 5 * D, D);
        if (valid[6]) _cxLinSiluU4(wEopp, bEopp, obs, 64, 9, tokens, 6 * D, D);
        if (valid[7]) _cxLinSiluU4(wEpad, bEpad, obs, 73, 3, tokens, 7 * D, D);

        for (let ti = 0; ti < 8; ti++) {
          if (!valid[ti]) continue;
          const off = ti * D;
          for (let j = 0; j < D; j++) tokens[off + j] += typeEmb[off + j];
          // 3. Pre-LN + Q/K/V projections for valid tokens only
          _cxLayerNorm(tokens, off, lnAttnW, lnAttnB, tn, off, D);
          _cxLinRawU4(wQ, null, tn, off, D, Q, off, D);
          _cxLinRawU4(wK, null, tn, off, D, K, off, D);
          _cxLinRawU4(wV, null, tn, off, D, V, off, D);
        }

        // 4. Multi-head self-attention (skip invalid keys completely -> exact 0.0 masked weight)
        for (let qi = 0; qi < 8; qi++) {
          if (!valid[qi]) continue;
          const qOff = qi * D;
          for (let j = 0; j < D; j++) ctx[qOff + j] = 0;
          for (let hd = 0; hd < NH; hd++) {
            const hOff = hd * DH;
            const qBase = qOff + hOff;
            let mx = -Infinity;
            for (let ki = 0; ki < 8; ki++) {
              if (!valid[ki]) continue;
              const kBase = ki * D + hOff;
              let dot = 0;
              for (let j = 0; j < DH; j++) dot += Q[qBase + j] * K[kBase + j];
              const s = dot * invScale;
              sc[ki] = s;
              if (s > mx) mx = s;
            }
            let sumE = 0;
            for (let ki = 0; ki < 8; ki++) {
              if (!valid[ki]) continue;
              const e = Math.exp(sc[ki] - mx);
              sc[ki] = e;
              sumE += e;
            }
            const invSum = sumE > 0 ? 1 / sumE : 0;
            for (let ki = 0; ki < 8; ki++) {
              if (!valid[ki]) continue;
              const wtK = sc[ki] * invSum;
              const vBase = ki * D + hOff;
              for (let j = 0; j < DH; j++) ctx[qBase + j] += wtK * V[vBase + j];
            }
          }
          // 5. Output projection + residual + Post-LN
          _cxLinRawU4(wO, null, ctx, qOff, D, tRes, qOff, D);
          for (let j = 0; j < D; j++) tRes[qOff + j] += tokens[qOff + j];
          _cxLayerNorm(tRes, qOff, lnPostW, lnPostB, tPost, qOff, D);
        }

        // 6. Masked pool readout: [r_self, r_ball, r_pool] (3*D)
        const vCnt = 4 + valid[4] + valid[5] + valid[6] + valid[7];
        const invCnt = 1 / vCnt;
        const d2 = 2 * D;
        for (let j = 0; j < D; j++) {
          readout[j] = tPost[j];
          readout[D + j] = tPost[D + j];
          let acc = tPost[j] + tPost[D + j] + tPost[2 * D + j] + tPost[3 * D + j];
          if (valid[4]) acc += tPost[4 * D + j];
          if (valid[5]) acc += tPost[5 * D + j];
          if (valid[6]) acc += tPost[6 * D + j];
          if (valid[7]) acc += tPost[7 * D + j];
          readout[d2 + j] = acc * invCnt;
        }

        // 7. Fuse -> LN -> SiLU -> GRU -> 11D tanh action head
        _cxLinRawU4(wFuse, bFuse, readout, 0, 3 * D, fRaw, 0, GRU_IN);
        _cxLayerNorm(fRaw, 0, lnFuseW, lnFuseB, xIn, 0, GRU_IN);
        for (let i = 0; i < GRU_IN; i++) xIn[i] = _cxSilu(xIn[i]);
        _cxGruStepU4(wIh, bIh, wHh, bHh, xIn, GRU_IN, h, gi, gh, H);
        _cxLinTanhU4(wAct, bAct, h, 0, H, out, 0, ACT);
        return out;
      },
    };
  };
}

function _cxBuildFilmResV4(w, IN, H, ACT) {
  if (IN !== 76) throw new Error(`film_res_v4 requires obs_dim === 76, got ${IN}`);
  if (ACT !== 11) throw new Error(`film_res_v4 requires act_dim === 11, got ${ACT}`);
  if (!Number.isInteger(H) || H <= 0) throw new Error(`film_res_v4 requires positive integer hidden, got ${H}`);
  const wt = w.weights;
  if (!wt || typeof wt !== 'object' || Array.isArray(wt)) throw new Error('film_res_v4 requires weights object');
  if (!Array.isArray(wt.w_hh) || wt.w_hh.length !== 3 * H) {
    throw new Error(`film_res_v4 weights.w_hh must have ${3 * H} rows, got ${Array.isArray(wt.w_hh) ? wt.w_hh.length : typeof wt.w_hh}`);
  }

  const MH = w.mlp_hidden ?? wt.b_in.length;
  const BN = w.block_bottleneck ?? wt.w_down1.length;
  const GRU_IN = w.gru_in ?? wt.w_ih[0].length;

  const wIn = _cxFlatF64(wt.w_in), bIn = _cxVecF64(wt.b_in);
  const ln1W = _cxVecF64(wt.ln1_w), ln1B = _cxVecF64(wt.ln1_b);
  const wFilm1 = _cxFlatF64(wt.w_film1), bFilm1 = _cxVecF64(wt.b_film1);
  const wDown1 = _cxFlatF64(wt.w_down1);
  const wUp1 = _cxFlatF64(wt.w_up1), bUp1 = _cxVecF64(wt.b_up1);

  const ln2W = _cxVecF64(wt.ln2_w), ln2B = _cxVecF64(wt.ln2_b);
  const wFilm2 = _cxFlatF64(wt.w_film2), bFilm2 = _cxVecF64(wt.b_film2);
  const wDown2 = _cxFlatF64(wt.w_down2);
  const wUp2 = _cxFlatF64(wt.w_up2), bUp2 = _cxVecF64(wt.b_up2);

  const lnOutW = _cxVecF64(wt.ln_out_w), lnOutB = _cxVecF64(wt.ln_out_b);
  const wProjGru = _cxFlatF64(wt.w_proj_gru), bProjGru = _cxVecF64(wt.b_proj_gru);

  const wIh = _cxFlatF64(wt.w_ih), bIh = _cxVecF64(wt.b_ih);
  const wHh = _cxFlatF64(wt.w_hh), bHh = _cxVecF64(wt.b_hh);
  const wAct = _cxFlatF64(wt.w_act), bAct = _cxVecF64(wt.b_act);

  return function createFilmResV4() {
    const h = new Float64Array(H);
    const gi = new Float64Array(3 * H), gh = new Float64Array(3 * H);
    const cur = new Float64Array(MH);
    const lnBuf = new Float64Array(MH);
    const filmBuf = new Float64Array(2 * MH);
    const actBuf = new Float64Array(MH);
    const midBuf = new Float64Array(BN);
    const resBuf = new Float64Array(MH);
    const xIn = new Float64Array(GRU_IN);
    const out = new Float32Array(ACT);

    return {
      reset() { h.fill(0); },
      step(obs) {
        if (!obs || obs.length !== IN) {
          throw new Error(`film_res_v4 step(obs) expected length ${IN}, got ${obs ? obs.length : obs}`);
        }
        // Stem: in_proj(obs)
        _cxLinRawU4(wIn, bIn, obs, 0, IN, cur, 0, MH);

        // Residual Bottleneck Block 1 (Pre-LN + Species-FiLM on obs[5..11])
        _cxLayerNorm(cur, 0, ln1W, ln1B, lnBuf, 0, MH);
        _cxLinRawU4(wFilm1, bFilm1, obs, 5, 6, filmBuf, 0, 2 * MH);
        for (let i = 0; i < MH; i++) {
          actBuf[i] = _cxSilu((1 + filmBuf[i]) * lnBuf[i] + filmBuf[MH + i]);
        }
        _cxLinSiluU4(wDown1, null, actBuf, 0, MH, midBuf, 0, BN);
        _cxLinRawU4(wUp1, bUp1, midBuf, 0, BN, resBuf, 0, MH);
        for (let i = 0; i < MH; i++) cur[i] += resBuf[i];

        // Residual Bottleneck Block 2 (Pre-LN + Species-FiLM on obs[5..11])
        _cxLayerNorm(cur, 0, ln2W, ln2B, lnBuf, 0, MH);
        _cxLinRawU4(wFilm2, bFilm2, obs, 5, 6, filmBuf, 0, 2 * MH);
        for (let i = 0; i < MH; i++) {
          actBuf[i] = _cxSilu((1 + filmBuf[i]) * lnBuf[i] + filmBuf[MH + i]);
        }
        _cxLinSiluU4(wDown2, null, actBuf, 0, MH, midBuf, 0, BN);
        _cxLinRawU4(wUp2, bUp2, midBuf, 0, BN, resBuf, 0, MH);
        for (let i = 0; i < MH; i++) cur[i] += resBuf[i];

        // Output Norm -> SiLU -> proj_gru -> SiLU -> GRU -> 11D tanh action head
        _cxLayerNorm(cur, 0, lnOutW, lnOutB, lnBuf, 0, MH);
        for (let i = 0; i < MH; i++) actBuf[i] = _cxSilu(lnBuf[i]);
        _cxLinSiluU4(wProjGru, bProjGru, actBuf, 0, MH, xIn, 0, GRU_IN);
        _cxGruStepU4(wIh, bIh, wHh, bHh, xIn, GRU_IN, h, gi, gh, H);
        _cxLinTanhU4(wAct, bAct, h, 0, H, out, 0, ACT);
        return out;
      },
    };
  };
}

export function loadHeadCortex(w) {
  if (!w || typeof w !== 'object' || Array.isArray(w)) {
    throw new Error('Invalid cortex weights object');
  }
  const IN = w.obs_dim, H = w.hidden, ACT = w.act_dim;
  if (!Number.isInteger(IN) || IN <= 0) {
    throw new Error(`Invalid cortex obs_dim: expected positive integer, got ${IN}`);
  }
  if (!Number.isInteger(H) || H <= 0) {
    throw new Error(`Invalid cortex hidden: expected positive integer, got ${H}`);
  }
  if (!Number.isInteger(ACT) || ACT <= 0) {
    throw new Error(`Invalid cortex act_dim: expected positive integer, got ${ACT}`);
  }

  const hasExplicitArch = w.arch !== undefined && w.arch !== null;
  const arch = hasExplicitArch ? String(w.arch) : 'flat';
  const version = w.version ?? w.v ?? (ACT === 11 || IN === 76 ? 4 : 2);

  if (version === 4 && arch !== 'attn_v4' && arch !== 'film_res_v4') {
    throw new Error(`Unsupported v4 cortex arch: ${arch}`);
  }
  if (hasExplicitArch && !_cxIsValidArch(arch)) {
    throw new Error(`Unknown cortex arch: ${arch}`);
  }

  const meta = { version, arch, obsDim: IN, actDim: ACT, hidden: H };
  const rawFactory = _cxBuildFactory(w, IN, H, ACT, arch);
  return _cxWrapFactory(rawFactory, meta);
}

export function makeCortexNet(w) {
  return loadHeadCortex(w)();
}

function _cxBuildFactory(w, IN, H, ACT, arch) {
  if (arch === 'attn_v4') return _cxBuildAttnV4(w, IN, H, ACT);
  if (arch === 'film_res_v4') return _cxBuildFilmResV4(w, IN, H, ACT);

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
  if (!(w.w_fc1 || w.w_fc) || !wFc1 || !w.w_ih || !w.w_hh || !w.w_act) {
    throw new Error('Invalid flat cortex weights: missing required weight matrices');
  }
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
