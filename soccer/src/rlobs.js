// Exact 1:1 JS mirror of Rust SoccerEnv::fill_obs (OBS_DIM = 134).
import { W, FLOOR_Y, GOAL_L_X, GOAL_R_X, clamp, wrap } from './sim.js';

export const OBS_DIM = 134;

export function buildObs(m, side) {
  const out = new Float32Array(OBS_DIM);
  const sg = side === 0 ? 1 : -1;
  const me = m.bots[side];
  const mc = me.core;
  const oppGoalX = side === 0 ? GOAL_R_X : GOAL_L_X;
  const ownGoalX = side === 0 ? GOAL_L_X : GOAL_R_X;

  let tx = 480, ty = 420, tvx = 0, tvy = 0;
  if (m.mode === 1 && m.target) {
    tx = m.target.x; ty = m.target.y;
  } else if (m.ball) {
    tx = m.ball.x; ty = m.ball.y; tvx = m.ball.vx; tvy = m.ball.vy;
  }

  let gCnt = 0;
  for (const b of me.bodies) if (b.grounded) gCnt++;
  const gFrac = gCnt / Math.max(1, me.bodies.length);
  const nb = me.bodies.length;

  // 0..16: Own state
  out[0] = ((mc.x - W * 0.5) * sg) / 400;
  out[1] = (FLOOR_Y - mc.y) / 220;
  out[2] = (mc.vx * sg) / 300;
  out[3] = mc.vy / 300;
  out[4] = Math.sin(mc.a * sg);
  out[5] = Math.cos(mc.a);
  out[6] = (mc.w * sg) / 8;
  out[7] = ((oppGoalX - mc.x) * sg) / 800;
  out[8] = ((mc.x - ownGoalX) * sg) / 800;
  out[9] = m.mode === 1 ? 0.0 : (m.mode === 2 ? 0.5 : 1.0);
  out[10] = gFrac;
  out[11] = (nb >= 2 && me.bodies[nb - 1].grounded) ? 1 : 0;
  out[12] = (nb >= 3 && me.bodies[nb - 2].grounded) ? 1 : 0;
  out[13] = m.mode === 0 ? clamp((m.score[side] - m.score[1 - side]) / 3, -1, 1) : 0;
  out[14] = Math.sin(2 * Math.PI * 1.5 * m.t);
  out[15] = Math.cos(2 * Math.PI * 1.5 * m.t);

  // 16..28: Target / Ball state
  const bdx = (tx - mc.x) * sg;
  const bdy = ty - mc.y;
  const bdist = Math.hypot(bdx, bdy);
  out[16] = clamp(bdx / 400, -2, 2);
  out[17] = clamp(bdy / 220, -2, 2);
  out[18] = clamp(bdist / 450, 0, 2.5);
  out[19] = bdx >= 0 ? 1 : -1;
  out[20] = clamp((tvx * sg) / 350, -2.5, 2.5);
  out[21] = clamp(tvy / 350, -2.5, 2.5);
  out[22] = ((oppGoalX - tx) * sg) / 800;
  out[23] = ((tx - ownGoalX) * sg) / 800;
  out[24] = (FLOOR_Y - ty) / 220;
  out[25] = Math.min(2.5, Math.hypot(tvx, tvy) / 400);
  out[26] = bdx > -10 ? 1 : -1;
  out[27] = (bdx > 0 && bdx < 160 && Math.abs(bdy) < 90) ? 1 : 0;

  // 28..38: Opponent state
  if (m.mode === 0 && m.bots[1 - side]) {
    const oc = m.bots[1 - side].core;
    const odx = (oc.x - mc.x) * sg, ody = oc.y - mc.y;
    out[28] = clamp(odx / 400, -2, 2);
    out[29] = clamp(ody / 220, -2, 2);
    out[30] = clamp(Math.hypot(odx, ody) / 450, 0, 2.5);
    out[31] = clamp((oc.vx * sg) / 300, -2, 2);
    out[32] = clamp(oc.vy / 300, -2, 2);
    out[33] = Math.sin(oc.a * sg);
    out[34] = Math.cos(oc.a);
    out[35] = clamp(Math.hypot(tx - oc.x, ty - oc.y) / 450, 0, 2.5);
    out[36] = (oc.x - tx) * sg > 0 ? 1 : -1;
    out[37] = 1;
  }

  // 38..134: 12 motors x 8 proprioception floats
  for (let mi = 0; mi < 12; mi++) {
    const base = 38 + mi * 8;
    if (mi < me.motorJoints.length) {
      const j = me.motorJoints[mi];
      const A = j.A, B = j.B;
      const relA = wrap((B.a - A.a) - j.refAngle) * sg;
      const relW = (B.w - A.w) * sg;
      out[base]     = 1;
      out[base + 1] = clamp(relA / Math.PI, -1, 1);
      out[base + 2] = clamp(relW / 10, -1.5, 1.5);
      out[base + 3] = me.prevAct[mi];
      out[base + 4] = clamp(((B.x - mc.x) * sg) / 100, -2, 2);
      out[base + 5] = clamp((B.y - mc.y) / 100, -2, 2);
      out[base + 6] = B.grounded ? 1 : 0;
      out[base + 7] = B.ballTouch ? 1 : 0;
    }
  }
  return out;
}
