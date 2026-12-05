// Zero-dependency browser inference for our Shared Local Neighbor-Signaling Segment Brain!
// Runs the EXACT same tiny GRU cell across all 24–28 cilia / fin / spine segments in parallel,
// passing 2-float neural wave messages to each segment's immediate upstream & downstream neighbors.
import { MAX_MOTORS, SEG_OBS_DIM } from './sim.js';

export function loadLocalPolicy(w) {
  const S = w.seg_obs_dim, D = w.msg_dim, H = w.seg_hidden, IN = S + 2 * D;
  const wFc = w.w_fc, bFc = w.b_fc;
  const wIh = w.w_ih, bIh = w.b_ih;
  const wHh = w.w_hh, bHh = w.b_hh;
  const wAct = w.w_act[0], bAct = w.b_act[0];
  const wMsg = w.w_msg, bMsg = w.b_msg;

  return function createInstance(topo) {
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
      reset() { hSeg.fill(0); msg.fill(0); },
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
          // Shared local FC
          for (let i = 0; i < H; i++) {
            let s = bFc[i];
            const row = wFc[i];
            for (let j = 0; j < IN; j++) s += row[j] * xIn[j];
            xF[i] = Math.tanh(s);
          }
          // Shared local GRUCell (PyTorch order: r, z, n)
          const hOff = mi * H;
          for (let g = 0; g < 3 * H; g++) {
            let si = bIh[g], sh = bHh[g];
            const ri = wIh[g], rh = wHh[g];
            for (let j = 0; j < H; j++) {
              si += ri[j] * xF[j];
              sh += rh[j] * hSeg[hOff + j];
            }
            gi[g] = si; gh[g] = sh;
          }
          for (let i = 0; i < H; i++) {
            const r = 1 / (1 + Math.exp(-(gi[i] + gh[i])));
            const z = 1 / (1 + Math.exp(-(gi[H + i] + gh[H + i])));
            const n = Math.tanh(gi[2 * H + i] + r * gh[2 * H + i]);
            hSeg[hOff + i] = (1 - z) * n + z * hSeg[hOff + i];
          }
          // Action scalar + 2-float neighbor wave message
          let aSum = bAct;
          for (let j = 0; j < H; j++) aSum += wAct[j] * hSeg[hOff + j];
          act[mi] = Math.tanh(aSum);

          for (let d = 0; d < D; d++) {
            let mSum = bMsg[d];
            const row = wMsg[d];
            for (let j = 0; j < H; j++) mSum += row[j] * hSeg[hOff + j];
            const mv = Math.tanh(mSum);
            nextMsg[mi * D + d] = mv;
            if (outWaveBuf) outWaveBuf[mi * D + d] = mv;
          }
        }
        msg.set(nextMsg);
        return act;
      },
    };
  };
}
