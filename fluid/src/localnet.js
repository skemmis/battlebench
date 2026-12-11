// Zero-dependency browser inference for our Shared Local Neighbor-Signaling Segment Brain!
// Runs the EXACT same tiny GRU cell across all 24–28 cilia / fin / spine segments in parallel,
// passing 2-float neural wave messages to each segment's immediate upstream & downstream neighbors.
import { MAX_MOTORS, SEG_OBS_DIM } from './sim.js';

export function loadLocalPolicy(w) {
  const S = w.seg_obs_dim, D = w.msg_dim, H = w.seg_hidden, IN = S + 2 * D;
  const formatVersion = w.format_version ?? 1;
  const flatF32 = (m) => {
    if (Array.isArray(m[0])) {
      const rows = m.length, cols = m[0].length;
      const out = new Float32Array(rows * cols);
      for (let i = 0; i < rows; i++) {
        const r = m[i], off = i * cols;
        for (let j = 0; j < cols; j++) out[off + j] = r[j];
      }
      return out;
    }
    return Float32Array.from(m);
  };
  const wFc = flatF32(w.w_fc), bFc = Float32Array.from(w.b_fc);
  const wIh = flatF32(w.w_ih), bIh = Float32Array.from(w.b_ih);
  const wHh = flatF32(w.w_hh), bHh = Float32Array.from(w.b_hh);
  const wAct = Float32Array.from(Array.isArray(w.w_act[0]) ? w.w_act[0] : w.w_act);
  const bAct = Math.fround(Array.isArray(w.b_act) ? w.b_act[0] : w.b_act);
  const wMsg = flatF32(w.w_msg), bMsg = Float32Array.from(w.b_msg);

  function createInstance(topo) {
    const M = topo.M, upIdx = topo.upIdx, dnIdx = topo.dnIdx;
    const hSeg = new Float32Array(MAX_MOTORS * H);
    const msg = new Float32Array(MAX_MOTORS * D);
    const nextMsg = new Float32Array(MAX_MOTORS * D);
    const xIn = new Float32Array(IN);
    const xF = new Float32Array(H);
    const gi = new Float32Array(3 * H);
    const gh = new Float32Array(3 * H);
    const act = new Float32Array(MAX_MOTORS);

    return {
      formatVersion,
      segHidden: H,
      segObsDim: S,
      msgDim: D,
      reset() { hSeg.fill(0); msg.fill(0); nextMsg.fill(0); },
      step(segObs, outWaveBuf) {
        act.fill(0);
        for (let mi = 0; mi < M; mi++) {
          const ob = mi * SEG_OBS_DIM;
          for (let j = 0; j < S; j++) xIn[j] = segObs[ob + j];
          const ui = upIdx[mi], di = dnIdx[mi];
          for (let d = 0; d < D; d++) {
            xIn[S + d]     = ui >= 0 ? msg[ui * D + d] : 0;
            xIn[S + D + d] = di >= 0 ? msg[di * D + d] : 0;
          }
          // Shared local FC (f32 accumulation matching Rust LocalBrainWeights::step)
          for (let i = 0; i < H; i++) {
            let s = bFc[i];
            const row = i * IN;
            for (let j = 0; j < IN; j++) s = Math.fround(s + Math.fround(wFc[row + j] * xIn[j]));
            xF[i] = Math.tanh(s);
          }
          // Shared local GRUCell (PyTorch order: r, z, n)
          const hOff = mi * H;
          for (let g = 0; g < 3 * H; g++) {
            let si = bIh[g], sh = bHh[g];
            const row = g * H;
            for (let j = 0; j < H; j++) {
              si = Math.fround(si + Math.fround(wIh[row + j] * xF[j]));
              sh = Math.fround(sh + Math.fround(wHh[row + j] * hSeg[hOff + j]));
            }
            gi[g] = si; gh[g] = sh;
          }
          for (let i = 0; i < H; i++) {
            const r = Math.fround(1 / Math.fround(1 + Math.fround(Math.exp(Math.fround(-(gi[i] + gh[i]))))));
            const z = Math.fround(1 / Math.fround(1 + Math.fround(Math.exp(Math.fround(-(gi[H + i] + gh[H + i]))))));
            const n = Math.fround(Math.tanh(Math.fround(gi[2 * H + i] + Math.fround(r * gh[2 * H + i]))));
            hSeg[hOff + i] = Math.fround(Math.fround(1 - z) * n) + Math.fround(z * hSeg[hOff + i]);
          }
          // Action scalar + 2-float neighbor wave message
          let aSum = bAct;
          for (let j = 0; j < H; j++) aSum = Math.fround(aSum + Math.fround(wAct[j] * hSeg[hOff + j]));
          act[mi] = Math.tanh(aSum);

          for (let d = 0; d < D; d++) {
            let mSum = bMsg[d];
            const row = d * H;
            for (let j = 0; j < H; j++) mSum = Math.fround(mSum + Math.fround(wMsg[row + j] * hSeg[hOff + j]));
            const mv = Math.fround(Math.tanh(mSum));
            nextMsg[mi * D + d] = mv;
            if (outWaveBuf) outWaveBuf[mi * D + d] = mv;
          }
        }
        msg.set(nextMsg);
        return act;
      },
    };
  }
  createInstance.formatVersion = formatVersion;
  createInstance.segHidden = H;
  createInstance.segObsDim = S;
  createInstance.msgDim = D;
  return createInstance;
}
