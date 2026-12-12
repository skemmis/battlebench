//! BattleBench Fluid Team V4 Engine Extensions (F1–F8):
//! - Unified match rules (45s 2v2, 30s 1v1, 15s 1v0, 16s s1_agility), 5-goal mercy, 20 Hz cadence
//! - Strict Draws-as-Loss terminal payoff (Win +10, Loss -10, Draw -10 both teams) + ±2 goal anchor
//! - V4 76D typed full-field actor obs (bevel-aware wall normal, zero Enemy-2 aliasing) + 88D global state
//! - V4 11D residual-hybrid action bus (5% brake floor, ±0.40 propulsor residuals for ALL species)
//! - 4 curriculum modes + 7 tactical scenarios (0..6) + 16-float episode-cumulative stats
//! - Persistent Rayon thread pool + dual-brain mixed-protocol (Blue=v4 vs Red=v2) C ABI

use rayon::prelude::*;
use std::f64::consts::PI;

use crate::{
    clamp, make_orb, make_pads, wrap, CSegDef, LocalBrainWeights, Rng64, TeamFluidEnv, VecTeamEnv,
    BEVEL, CORTEX_OBS_DIM, DECIDE_EVERY, GOAL_HALF_H, H, HZ, MARGIN, MAX_AGENTS,
    MAX_MOTORS, MSG_DIM, NUM_PADS, SEG_OBS_DIM, SUB, W,
};

pub const CORTEX_V4_OBS_DIM: usize = 76;
pub const CORTEX_V4_ACT_DIM: usize = 11;
pub const GLOBAL_V4_DIM: usize = 88;
pub const STATS_V4_DIM: usize = 16;
pub const S1_HEAD_OBS_DIM: usize = 14;
pub const S1_TELEM_DIM: usize = 8;
pub const MAX_SEG_H: usize = 48;
pub const MERCY_GOALS: i32 = 5;
pub const GAMMA_SHAPING: f64 = 0.996;
pub const TIME_EPS: f64 = 1e-6;

pub const MODE_S1_AGILITY: i32 = 0;
pub const MODE_DRILL_1V0: i32 = 1;
pub const MODE_DUEL_1V1: i32 = 2;
pub const MODE_MATCH_2V2: i32 = 3;

pub const SCENARIO_STANDARD: i32 = 0;
pub const SCENARIO_CORNER_TRAP: i32 = 1;
pub const SCENARIO_BALL_BEHIND: i32 = 2;
pub const SCENARIO_CLUTCH_TIED: i32 = 3;
pub const SCENARIO_ASYMMETRIC_ENDGAME: i32 = 4;
pub const SCENARIO_BREAKAWAY_SAVE: i32 = 5;
pub const SCENARIO_LOW_FUEL: i32 = 6;

pub const PROTO_V2: u8 = 2;
pub const PROTO_V4: u8 = 4;

const INV_SQ2: f64 = 0.7071067811865476;

#[inline]
pub(crate) fn mode_max_t(mode: i32) -> f64 {
    match mode {
        MODE_S1_AGILITY => 16.0,
        MODE_DRILL_1V0 => 15.0,
        MODE_DUEL_1V1 => 30.0,
        _ => 45.0,
    }
}

#[inline]
pub(crate) fn mode_mercy(mode: i32) -> i32 {
    match mode {
        MODE_S1_AGILITY => 0,
        MODE_DRILL_1V0 => 1,
        _ => MERCY_GOALS,
    }
}

/// Exact 8-plane bevel-aware wall distance and inward unit normal (matches JS `nearestWallBevel` 1:1).
#[inline]
pub fn wall_dist_and_normal(x: f64, y: f64) -> (f64, f64, f64) {
    let planes: [(f64, f64, f64); 8] = [
        (x - MARGIN, 1.0, 0.0),
        ((W - MARGIN) - x, -1.0, 0.0),
        (y - MARGIN, 0.0, 1.0),
        ((H - MARGIN) - y, 0.0, -1.0),
        (((x - MARGIN) + (y - MARGIN) - BEVEL) * INV_SQ2, INV_SQ2, INV_SQ2),
        (((W - MARGIN - x) + (y - MARGIN) - BEVEL) * INV_SQ2, -INV_SQ2, INV_SQ2),
        (((x - MARGIN) + (H - MARGIN - y) - BEVEL) * INV_SQ2, INV_SQ2, -INV_SQ2),
        (((W - MARGIN - x) + (H - MARGIN - y) - BEVEL) * INV_SQ2, -INV_SQ2, -INV_SQ2),
    ];
    let mut best = planes[0];
    for &p in &planes[1..] {
        if p.0 < best.0 {
            best = p;
        }
    }
    best
}

#[inline]
pub(crate) fn safe_unit(fx: f64, fy: f64) -> (f64, f64) {
    let d = fx.hypot(fy);
    if d > 1e-6 {
        (fx / d, fy / d)
    } else {
        (0.0, 0.0)
    }
}

#[inline]
pub(crate) fn ball_phi(x: f64, y: f64) -> f64 {
    ((x - MARGIN).hypot(y - H * 0.5) - (x - (W - MARGIN)).hypot(y - H * 0.5)) / 1220.0
}

pub(crate) fn parse_builds_flat(
    n_bots: usize,
    part_counts: *const i32,
    parts_flat: *const CSegDef,
) -> Vec<Vec<CSegDef>> {
    let counts = unsafe { std::slice::from_raw_parts(part_counts, n_bots) };
    let total_p: usize = counts.iter().map(|&c| c as usize).sum();
    let flat_p = unsafe { std::slice::from_raw_parts(parts_flat, total_p) };
    let mut builds = Vec::with_capacity(n_bots);
    let mut off = 0;
    for &c in counts {
        builds.push(flat_p[off..off + (c as usize)].to_vec());
        off += c as usize;
    }
    builds
}

pub(crate) fn parse_brains_flat(
    n_bots: usize,
    seg_h: usize,
    w_flat: *const f32,
    w_stride: usize,
) -> Vec<LocalBrainWeights> {
    let h = seg_h;
    assert!(h > 0 && h <= MAX_SEG_H, "seg_h {} out of range 1..={}", h, MAX_SEG_H);
    let in_dim = SEG_OBS_DIM + 2 * MSG_DIM;
    let all_w = unsafe { std::slice::from_raw_parts(w_flat, n_bots * w_stride) };
    let mut brains = Vec::with_capacity(n_bots);
    for bi in 0..n_bots {
        let s = &all_w[bi * w_stride..(bi + 1) * w_stride];
        let mut p = 0;
        let w_fc = s[p..p + h * in_dim].to_vec(); p += h * in_dim;
        let b_fc = s[p..p + h].to_vec(); p += h;
        let w_ih = s[p..p + 3 * h * h].to_vec(); p += 3 * h * h;
        let b_ih = s[p..p + 3 * h].to_vec(); p += 3 * h;
        let w_hh = s[p..p + 3 * h * h].to_vec(); p += 3 * h * h;
        let b_hh = s[p..p + 3 * h].to_vec(); p += 3 * h;
        let w_act = s[p..p + h].to_vec(); p += h;
        let b_act = s[p]; p += 1;
        let w_msg = s[p..p + 2 * h].to_vec(); p += 2 * h;
        let b_msg = [s[p], s[p + 1]];
        brains.push(LocalBrainWeights {
            h, in_dim, w_fc, b_fc, w_ih, b_ih, w_hh, b_hh, w_act, b_act, w_msg, b_msg,
        });
    }
    brains
}

#[inline]
fn team_seg_hidden(
    brains_v4: &[LocalBrainWeights],
    brains_v2: Option<&[LocalBrainWeights]>,
    proto: u8,
) -> usize {
    if proto == PROTO_V2 {
        if let Some(b2) = brains_v2 {
            if !b2.is_empty() {
                return b2[0].h;
            }
        }
    }
    if !brains_v4.is_empty() {
        brains_v4[0].h
    } else {
        14
    }
}

#[inline]
fn safe_bot_id(bot_ids: &[usize], idx: usize, n_builds: usize) -> usize {
    let raw = bot_ids
        .get(idx)
        .copied()
        .or_else(|| bot_ids.first().copied())
        .unwrap_or(0);
    if n_builds == 0 { 0 } else { raw % n_builds }
}

fn sync_env_agent_hidden(
    env: &mut TeamFluidEnv,
    brains_v4: &[LocalBrainWeights],
    legacy_brains: Option<&[LocalBrainWeights]>,
) {
    for ag in env.agents.iter_mut() {
        let proto = env.team_protocol[ag.team];
        let bank = if proto == PROTO_V2 {
            legacy_brains.unwrap_or(brains_v4)
        } else {
            brains_v4
        };
        if let Some(brain) = bank.get(ag.bot_id) {
            let req = MAX_MOTORS * brain.h;
            if ag.h_seg.len() != req {
                ag.h_seg = vec![0.0; req];
                ag.msg.fill(0.0);
            }
        }
    }
}

impl TeamFluidEnv {
    pub(crate) fn reset_ep_stats(&mut self) {
        self.ep_fuel_pickups = 0;
        self.ep_limp_ticks = 0;
        self.ep_orb_hits = 0;
        self.ep_opp_hits = 0;
        self.ep_light_sum = 0.0;
        self.ep_wall_stuck = [0, 0];
        self.ep_shots_on_target = [0, 0];
        self.last_shot_step = [-100, -100];
        self.ep_spacing_sum = [0.0, 0.0];
        self.ep_role_depth_sum = [0.0, 0.0];
        self.ep_pass_chains = [0, 0];
        self.last_orb_touch_ag = -1;
        self.last_orb_touch_team = -1;
        self.last_orb_touch_step = -100;
        self.ep_orb_adv_ticks = [0, 0];
    }

    pub(crate) fn init_potential_baselines(&mut self) {
        self.last_orb_touch_ag = -1;
        self.last_orb_touch_team = -1;
        self.last_orb_touch_step = -100;
        if !self.has_orb {
            self.last_orb_x = W * 0.5;
            self.last_orb_y = H * 0.5;
            self.last_phi = 0.0;
            return;
        }
        let ox = self.bodies[self.orb_idx].x;
        let oy = self.bodies[self.orb_idx].y;
        self.last_orb_x = ox;
        self.last_orb_y = oy;
        self.last_phi = ball_phi(ox, oy);
        for ag in &mut self.agents {
            let c = &self.bodies[ag.core_idx];
            let gx = if ag.team == 0 { W - MARGIN } else { MARGIN };
            let tgx = gx - ox;
            let tgy = H * 0.5 - oy;
            let tgl = tgx.hypot(tgy).max(1.0);
            let atk_x = clamp(ox - (tgx / tgl) * 14.0, MARGIN + 30.0, W - MARGIN - 30.0);
            let atk_y = clamp(oy - (tgy / tgl) * 14.0, MARGIN + 30.0, H - MARGIN - 30.0);
            ag.prev_atk_dist = (atk_x - c.x).hypot(atk_y - c.y);
        }
    }

    /// Standard kickoff formation supporting per-team `seg_h` (NEVER wipes `ep_*` stats!).
    pub(crate) fn reset_kickoff_v4(
        &mut self,
        builds: &[Vec<CSegDef>],
        bot_ids: &[usize],
        team_seg_h: [usize; 2],
    ) {
        self.bodies.clear();
        self.joints.clear();
        self.agents.clear();
        self.pads = make_pads();

        let npt = self.n_per_team;
        for team in 0..2 {
            for slot in 0..npt {
                let ag_idx = team * npt + slot;
                let frac = if npt == 1 { 0.0 } else { (slot as f64) / ((npt - 1) as f64) - 0.5 };
                let x_off = if npt == 3 {
                    match slot { 0 => 475.0, 1 => 365.0, _ => 255.0 }
                } else if npt == 2 {
                    if slot == 0 { 455.0 } else { 290.0 }
                } else {
                    if slot == npt / 2 { 450.0 } else { 300.0 }
                };
                let sx = if team == 0 { x_off } else { W - x_off } + self.rng.range(-18.0, 18.0);
                let sy = H * 0.5 + frac * (H * 0.44) + self.rng.range(-22.0, 22.0);
                let hd = if team == 0 {
                    self.rng.range(-0.30, 0.30)
                } else {
                    wrap(PI + self.rng.range(-0.30, 0.30))
                };
                let bid = safe_bot_id(bot_ids, ag_idx, builds.len());
                self.spawn_agent(&builds[bid], bid, team, slot, ag_idx, sx, sy, hd, team_seg_h[team]);
            }
        }
        self.orb_idx = self.bodies.len();
        self.bodies.push(make_orb(
            W * 0.5 + self.rng.range(-25.0, 25.0),
            H * 0.5 + self.rng.range(-70.0, 70.0),
            self.rng.range(-18.0, 18.0),
            self.rng.range(-18.0, 18.0),
        ));
        self.init_potential_baselines();
    }

    /// Unified scenario reset for modes 1 (`drill_1v0`), 2 (`duel_1v1`), and 3 (`match_2v2`).
    /// RNG call order and coordinates are mirrored 1:1 in JS `team_sim.js:resetTeamScenario`.
    pub fn reset_scenario(
        &mut self,
        builds: &[Vec<CSegDef>],
        bot_ids: &[usize],
        scenario_id: i32,
        seed: u64,
        team_seg_h: [usize; 2],
    ) {
        if self.mode == MODE_S1_AGILITY {
            if let Some(&bid) = bot_ids.first() {
                self.reset_s1(builds, bid, scenario_id, seed);
            }
            return;
        }
        self.t = 0.0;
        self.max_t = mode_max_t(self.mode);
        self.mercy_goals = mode_mercy(self.mode);
        self.has_orb = self.mode != MODE_S1_AGILITY;
        self.has_pads = self.mode != MODE_S1_AGILITY;
        self.done = false;
        self.last_win = -1;
        self.score = [0, 0];
        self.step_cnt = 0;
        self.reset_ep_stats();
        self.rng = Rng64::new(seed);

        if self.mode == MODE_DRILL_1V0 {
            self.bodies.clear();
            self.joints.clear();
            self.agents.clear();
            self.pads = make_pads();

            let slice = if (0..=4).contains(&scenario_id) {
                scenario_id
            } else {
                (seed % 4) as i32
            };
            let (sx, sy, hd, ox, oy, ovx, ovy) = match slice {
                0 => {
                    // Slice 0: ball-behind
                    let sx = 620.0 + self.rng.range(-40.0, 40.0);
                    let sy = 360.0 + self.rng.range(-80.0, 80.0);
                    let hd = self.rng.range(-0.30, 0.30);
                    let ox = sx - self.rng.range(160.0, 240.0);
                    let oy = clamp(sy + self.rng.range(-70.0, 70.0), 140.0, H - 140.0);
                    (sx, sy, hd, ox, oy, 0.0, 0.0)
                }
                1 => {
                    // Slice 1: wall-pinned (facing directly into top/bottom wall)
                    let top = self.rng.range(0.0, 1.0) < 0.5;
                    let sx = self.rng.range(340.0, 740.0);
                    let sy = if top { MARGIN + 48.0 } else { H - MARGIN - 48.0 };
                    let hd = if top {
                        -PI * 0.5 + self.rng.range(-0.35, 0.35)
                    } else {
                        PI * 0.5 + self.rng.range(-0.35, 0.35)
                    };
                    let ox = self.rng.range(620.0, 900.0);
                    let oy = H * 0.5 + self.rng.range(-140.0, 140.0);
                    (sx, sy, hd, ox, oy, 0.0, 0.0)
                }
                2 => {
                    // Slice 2: corner-orb
                    let top = self.rng.range(0.0, 1.0) < 0.5;
                    let right = self.rng.range(0.0, 1.0) < 0.7;
                    let ox = if right {
                        W - MARGIN - BEVEL - 25.0 + self.rng.range(-15.0, 15.0)
                    } else {
                        MARGIN + BEVEL + 25.0 + self.rng.range(-15.0, 15.0)
                    };
                    let oy = if top {
                        MARGIN + 70.0 + self.rng.range(-10.0, 15.0)
                    } else {
                        H - MARGIN - 70.0 + self.rng.range(-15.0, 10.0)
                    };
                    let dir_x = if right { -1.0 } else { 1.0 };
                    let dir_y = if top { 1.0 } else { -1.0 };
                    let dist_b = self.rng.range(220.0, 300.0);
                    let sx = clamp(ox + dir_x * dist_b * 0.78, MARGIN + 120.0, W - MARGIN - 120.0);
                    let sy = clamp(oy + dir_y * dist_b * 0.62, MARGIN + 100.0, H - MARGIN - 100.0);
                    let hd = self.rng.range(-PI, PI);
                    (sx, sy, hd, ox, oy, 0.0, 0.0)
                }
                4 => {
                    // Slice 4 (DRILL_OPEN_SHOT): Stage-1 open-lane striker bootstrap slice
                    let sx = self.rng.range(620.0, 820.0);
                    let sy = H * 0.5 + self.rng.range(-120.0, 120.0);
                    let ox = clamp(sx + self.rng.range(130.0, 210.0), 760.0, W - MARGIN - 160.0);
                    let oy = clamp(sy + self.rng.range(-55.0, 55.0), H * 0.5 - 140.0, H * 0.5 + 140.0);
                    let hd = wrap((oy - sy).atan2(ox - sx) + self.rng.range(-0.45, 0.45));
                    (sx, sy, hd, ox, oy, 0.0, 0.0)
                }
                _ => {
                    // Slice 3: moving-orb
                    let sx = self.rng.range(360.0, 580.0);
                    let sy = H * 0.5 + self.rng.range(-130.0, 130.0);
                    let hd = self.rng.range(-PI, PI);
                    let ox = self.rng.range(620.0, 860.0);
                    let oy = H * 0.5 + self.rng.range(-150.0, 150.0);
                    let ovx = self.rng.range(-90.0, 90.0);
                    let vy_mag = self.rng.range(110.0, 190.0);
                    let vy_sign = if self.rng.range(0.0, 1.0) < 0.5 { 1.0 } else { -1.0 };
                    (sx, sy, hd, ox, oy, ovx, vy_mag * vy_sign)
                }
            };
            let bid = safe_bot_id(bot_ids, 0, builds.len());
            self.spawn_agent(&builds[bid], bid, 0, 0, 0, sx, sy, hd, team_seg_h[0]);
            self.agents[0].fuel = 1.0;
            self.orb_idx = self.bodies.len();
            self.bodies.push(make_orb(ox, oy, ovx, ovy));
            self.init_potential_baselines();
            return;
        }

        // Modes 2 (duel_1v1) & 3 (match_2v2): Scenarios 0..=6
        let sc = if (0..=6).contains(&scenario_id) { scenario_id } else { 0 };
        let npt = self.n_per_team;

        match sc {
            SCENARIO_STANDARD => {
                self.reset_kickoff_v4(builds, bot_ids, team_seg_h);
            }
            SCENARIO_CORNER_TRAP => {
                self.bodies.clear();
                self.joints.clear();
                self.agents.clear();
                self.pads = make_pads();

                let ci = (self.rng.range(0.0, 4.0) as i32).clamp(0, 3);
                let (bmx, bmy, onx, ony) = match ci {
                    0 => (MARGIN + 0.5 * BEVEL, MARGIN + 0.5 * BEVEL, -INV_SQ2, -INV_SQ2),
                    1 => (W - MARGIN - 0.5 * BEVEL, MARGIN + 0.5 * BEVEL, INV_SQ2, -INV_SQ2),
                    2 => (MARGIN + 0.5 * BEVEL, H - MARGIN - 0.5 * BEVEL, -INV_SQ2, INV_SQ2),
                    _ => (W - MARGIN - 0.5 * BEVEL, H - MARGIN - 0.5 * BEVEL, INV_SQ2, INV_SQ2),
                };
                let d_bevel = self.rng.range(44.0, 54.0);
                let b0x = bmx - onx * d_bevel;
                let b0y = bmy - ony * d_bevel;
                let b0h = wrap(ony.atan2(onx) + self.rng.range(-0.22, 0.22));

                let d_orb = self.rng.range(115.0, 145.0);
                let ox = bmx - onx * d_orb + self.rng.range(-20.0, 20.0);
                let oy = bmy - ony * d_orb + self.rng.range(-20.0, 20.0);

                let r0x = clamp(ox - onx * 130.0 + self.rng.range(-20.0, 20.0), MARGIN + 100.0, W - MARGIN - 100.0);
                let r0y = clamp(oy - ony * 130.0 + self.rng.range(-20.0, 20.0), MARGIN + 100.0, H - MARGIN - 100.0);
                let r0h = wrap((oy - r0y).atan2(ox - r0x) + self.rng.range(-0.25, 0.25));

                for team in 0..2 {
                    for slot in 0..npt {
                        let ag_idx = team * npt + slot;
                        let (sx, sy, hd) = if team == 0 && slot == 0 {
                            (b0x, b0y, b0h)
                        } else if team == 1 && slot == 0 {
                            (r0x, r0y, r0h)
                        } else {
                            let base_x = if team == 0 { W * 0.5 - 160.0 } else { W * 0.5 + 160.0 };
                            let sx = base_x + self.rng.range(-25.0, 25.0);
                            let sy = H * 0.5 + ((slot as f64) - 0.5) * 140.0 + self.rng.range(-20.0, 20.0);
                            let hd = wrap((oy - sy).atan2(ox - sx));
                            (sx, sy, hd)
                        };
                        let bid = safe_bot_id(bot_ids, ag_idx, builds.len());
                        self.spawn_agent(&builds[bid], bid, team, slot, ag_idx, sx, sy, hd, team_seg_h[team]);
                    }
                }
                self.orb_idx = self.bodies.len();
                self.bodies.push(make_orb(ox, oy, 0.0, 0.0));
                self.init_potential_baselines();
            }
            SCENARIO_BALL_BEHIND => {
                self.bodies.clear();
                self.joints.clear();
                self.agents.clear();
                self.pads = make_pads();

                let ox = W * 0.5 + self.rng.range(-100.0, 100.0);
                let oy = H * 0.5 + self.rng.range(-120.0, 120.0);
                let ovx = self.rng.range(-30.0, 30.0);
                let ovy = self.rng.range(-30.0, 30.0);

                for team in 0..2 {
                    for slot in 0..npt {
                        let ag_idx = team * npt + slot;
                        let frac = if npt == 1 { 0.0 } else { (slot as f64) / ((npt - 1) as f64) - 0.5 };
                        let x_off = if npt == 3 {
                            match slot { 0 => 475.0, 1 => 365.0, _ => 255.0 }
                        } else if npt == 2 {
                            if slot == 0 { 455.0 } else { 290.0 }
                        } else {
                            if slot == npt / 2 { 450.0 } else { 300.0 }
                        };
                        let sx = if team == 0 { x_off } else { W - x_off } + self.rng.range(-18.0, 18.0);
                        let sy = H * 0.5 + frac * (H * 0.44) + self.rng.range(-22.0, 22.0);
                        // Face directly AWAY from the ball to force a 180-degree U-turn!
                        let hd = wrap((oy - sy).atan2(ox - sx) + PI + self.rng.range(-0.30, 0.30));
                        let bid = safe_bot_id(bot_ids, ag_idx, builds.len());
                        self.spawn_agent(&builds[bid], bid, team, slot, ag_idx, sx, sy, hd, team_seg_h[team]);
                    }
                }
                self.orb_idx = self.bodies.len();
                self.bodies.push(make_orb(ox, oy, ovx, ovy));
                self.init_potential_baselines();
            }
            SCENARIO_CLUTCH_TIED => {
                self.reset_kickoff_v4(builds, bot_ids, team_seg_h);
                self.score = [0, 0];
                self.t = (self.max_t - 10.0).max(0.0);
                for ag in &mut self.agents {
                    ag.fuel = self.rng.range(0.45, 0.85);
                }
            }
            SCENARIO_ASYMMETRIC_ENDGAME => {
                self.reset_kickoff_v4(builds, bot_ids, team_seg_h);
                let blue_leads = self.rng.range(0.0, 1.0) < 0.5;
                self.score = if blue_leads { [1, 0] } else { [0, 1] };
                self.t = (self.max_t - 12.0).max(0.0);
                for ag in &mut self.agents {
                    ag.fuel = self.rng.range(0.45, 0.85);
                }
            }
            SCENARIO_BREAKAWAY_SAVE => {
                self.bodies.clear();
                self.joints.clear();
                self.agents.clear();
                self.pads = make_pads();

                let ox = MARGIN + self.rng.range(260.0, 330.0);
                let oy = H * 0.5 + self.rng.range(-60.0, 60.0);
                let ovx = -self.rng.range(155.0, 215.0);
                let ovy = self.rng.range(-25.0, 25.0);

                for team in 0..2 {
                    for slot in 0..npt {
                        let ag_idx = team * npt + slot;
                        let (sx, sy, hd) = if team == 0 && slot == 0 {
                            let sx = MARGIN + self.rng.range(110.0, 145.0);
                            let sy = clamp(oy + self.rng.range(-18.0, 18.0), MARGIN + 100.0, H - MARGIN - 100.0);
                            let hd = wrap((oy - sy).atan2(ox - sx) + self.rng.range(-0.15, 0.15));
                            (sx, sy, hd)
                        } else if team == 0 {
                            let sx = W * 0.5 + self.rng.range(-50.0, 50.0);
                            let sy = H * 0.5 + (if oy > H * 0.5 { -130.0 } else { 130.0 }) + self.rng.range(-30.0, 30.0);
                            let hd = wrap((oy - sy).atan2(ox - sx));
                            (sx, sy, hd)
                        } else if slot == 0 {
                            let sx = ox + self.rng.range(95.0, 130.0);
                            let sy = clamp(oy + self.rng.range(-35.0, 35.0), MARGIN + 100.0, H - MARGIN - 100.0);
                            let hd = wrap((oy - sy).atan2(ox - sx) + self.rng.range(-0.15, 0.15));
                            (sx, sy, hd)
                        } else {
                            let sx = W * 0.5 + 140.0 + self.rng.range(-40.0, 40.0);
                            let sy = H * 0.5 + (if oy > H * 0.5 { -110.0 } else { 110.0 }) + self.rng.range(-30.0, 30.0);
                            let hd = wrap((oy - sy).atan2(ox - sx));
                            (sx, sy, hd)
                        };
                        let bid = safe_bot_id(bot_ids, ag_idx, builds.len());
                        self.spawn_agent(&builds[bid], bid, team, slot, ag_idx, sx, sy, hd, team_seg_h[team]);
                    }
                }
                self.orb_idx = self.bodies.len();
                self.bodies.push(make_orb(ox, oy, ovx, ovy));
                self.init_potential_baselines();
            }
            SCENARIO_LOW_FUEL => {
                self.reset_kickoff_v4(builds, bot_ids, team_seg_h);
                for ag in &mut self.agents {
                    ag.fuel = self.rng.range(0.08, 0.20);
                }
            }
            _ => {
                self.reset_kickoff_v4(builds, bot_ids, team_seg_h);
            }
        }
    }

    /// Exact V4 76D Actor Observation (`PROJECT.md § 6.1`) — mirrored 1:1 in JS `buildCortexObsV4`.
    pub fn fill_cortex_obs_agent_v4(&self, ai: usize, out: &mut [f32]) {
        for x in out.iter_mut() { *x = 0.0; }
        let me = &self.agents[ai];
        let mc = &self.bodies[me.core_idx];
        let (sa, ca) = mc.a.sin_cos();
        let sg = if me.team == 0 { 1.0 } else { -1.0 };
        let n_ag = self.agents.len();

        let to_ego = |wx: f64, wy: f64| -> (f64, f64) {
            let dx = wx - mc.x;
            let dy = wy - mc.y;
            (dx * ca + dy * sa, -dx * sa + dy * ca)
        };
        let vel_ego = |vx: f64, vy: f64| -> (f64, f64) {
            (vx * ca + vy * sa, -vx * sa + vy * ca)
        };

        // 0..3: Self Velocity
        out[0] = clamp((mc.vx * ca + mc.vy * sa) / 200.0, -2.5, 2.5) as f32;
        out[1] = clamp((-mc.vx * sa + mc.vy * ca) / 200.0, -2.5, 2.5) as f32;
        out[2] = clamp(mc.w / 6.0, -2.5, 2.5) as f32;

        // 3..5: Self Fuel
        out[3] = clamp(me.fuel, 0.0, 1.0) as f32;
        out[4] = if me.fuel < 0.15 { 1.0 } else { 0.0 };

        // 5..11: Species & Role Conditioning
        out[5] = if me.slot == 0 { 1.0 } else { 0.0 };
        out[6] = if me.slot == 1 { 1.0 } else { 0.0 };
        out[7] = me.has_manip;
        out[8] = (me.prop_joints.len() as f64 / 28.0) as f32;
        out[9] = (me.manip_joints.len() as f64 / 8.0) as f32;
        out[10] = (me.bot_id as f64 / 20.0) as f32;

        // 11..14: Match Urgency (Draws-as-Loss)
        let sdiff = (self.score[me.team] - self.score[1 - me.team]) as f64;
        out[11] = clamp(sdiff / 3.0, -1.0, 1.0) as f32;
        out[12] = clamp(1.0 - self.t / self.max_t.max(1e-6), 0.0, 1.0) as f32;
        out[13] = if self.score[me.team] == self.score[1 - me.team] { 1.0 } else { 0.0 };

        // 14..18: Arena Position & Heading
        out[14] = clamp(sg * (mc.x - W * 0.5) / (W * 0.5), -1.2, 1.2) as f32;
        out[15] = clamp((mc.y - H * 0.5) / (H * 0.5), -1.2, 1.2) as f32;
        out[16] = (sg * ca) as f32;
        out[17] = (sg * sa) as f32;

        // 18..21: Bevel-Aware Wall Geometry
        let (dw, wnx, wny) = wall_dist_and_normal(mc.x, mc.y);
        out[18] = clamp(1.0 - dw / 120.0, 0.0, 1.0) as f32;
        out[19] = (wnx * ca + wny * sa) as f32;
        out[20] = (-wnx * sa + wny * ca) as f32;

        // 21..28: Tactile Contact
        out[21] = clamp(me.touch_orb_imp / 120.0, 0.0, 2.0) as f32;
        out[22] = clamp((me.touch_orb_fx * ca + me.touch_orb_fy * sa) / 45.0, -2.0, 2.0) as f32;
        out[23] = clamp((-me.touch_orb_fx * sa + me.touch_orb_fy * ca) / 45.0, -2.0, 2.0) as f32;
        out[24] = clamp(me.touch_opp_imp / 140.0, 0.0, 2.0) as f32;
        out[25] = clamp((me.touch_opp_fx * ca + me.touch_opp_fy * sa) / 45.0, -2.0, 2.0) as f32;
        out[26] = clamp((-me.touch_opp_fx * sa + me.touch_opp_fy * ca) / 45.0, -2.0, 2.0) as f32;
        out[27] = me.touch_wall as f32;

        let opp_gx = if me.team == 0 { W - MARGIN } else { MARGIN };
        let own_gx = if me.team == 0 { MARGIN } else { W - MARGIN };

        // 28..38: Ball Entity
        if self.has_orb {
            let ob = &self.bodies[self.orb_idx];
            let (of, ol) = to_ego(ob.x, ob.y);
            let od = of.hypot(ol);
            let (odf, odl) = safe_unit(of, ol);
            let (ovf, ovl) = vel_ego(ob.vx, ob.vy);
            let tgx = opp_gx - ob.x;
            let tgy = H * 0.5 - ob.y;
            let tgl_raw = tgx.hypot(tgy);
            let tgl = tgl_raw.max(1.0);
            let atk_x = clamp(ob.x - (tgx / tgl) * 38.0, MARGIN + 30.0, W - MARGIN - 30.0);
            let atk_y = clamp(ob.y - (tgy / tgl) * 38.0, MARGIN + 30.0, H - MARGIN - 30.0);
            let (af, al) = to_ego(atk_x, atk_y);

            out[28] = clamp(of / 400.0, -2.5, 2.5) as f32;
            out[29] = clamp(ol / 400.0, -2.5, 2.5) as f32;
            out[30] = odf as f32;
            out[31] = odl as f32;
            out[32] = clamp(od / 700.0, 0.0, 2.5) as f32;
            out[33] = clamp(ovf / 300.0, -2.5, 2.5) as f32;
            out[34] = clamp(ovl / 300.0, -2.5, 2.5) as f32;
            out[35] = clamp(af / 400.0, -2.5, 2.5) as f32;
            out[36] = clamp(al / 400.0, -2.5, 2.5) as f32;
            out[37] = clamp(tgl_raw / 1220.0, 0.0, 1.5) as f32;
        }

        // 38..46: Goals Entity
        let (gf, gl) = to_ego(opp_gx, H * 0.5);
        let (gdf, gdl) = safe_unit(gf, gl);
        let (df, dl) = to_ego(own_gx, H * 0.5);
        let (ddf, ddl) = safe_unit(df, dl);
        out[38] = clamp(gf / 650.0, -2.5, 2.5) as f32;
        out[39] = clamp(gl / 650.0, -2.5, 2.5) as f32;
        out[40] = gdf as f32;
        out[41] = gdl as f32;
        out[42] = clamp(df / 650.0, -2.5, 2.5) as f32;
        out[43] = clamp(dl / 650.0, -2.5, 2.5) as f32;
        out[44] = ddf as f32;
        out[45] = ddl as f32;

        // 46..73: Separated Teammate [46..55], Opp0 [55..64], Opp1 [64..73] (ZERO Enemy-2 aliasing!)
        let mut mates: [(f64, usize); MAX_AGENTS] = [(1e9, 0); MAX_AGENTS];
        let mut opps: [(f64, usize); MAX_AGENTS] = [(1e9, 0); MAX_AGENTS];
        let mut nm = 0usize;
        let mut no = 0usize;
        for oi in 0..n_ag {
            if oi == ai { continue; }
            let oc = &self.bodies[self.agents[oi].core_idx];
            if self.agents[oi].team == me.team {
                let d = (oc.x - mc.x).hypot(oc.y - mc.y);
                mates[nm] = (d, oi);
                nm += 1;
            } else {
                let d = if self.has_orb {
                    let ob = &self.bodies[self.orb_idx];
                    (oc.x - ob.x).hypot(oc.y - ob.y)
                } else {
                    (oc.x - mc.x).hypot(oc.y - mc.y)
                };
                opps[no] = (d, oi);
                no += 1;
            }
        }
        mates[..nm].sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
        opps[..no].sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));

        let write_ent = |out: &mut [f32], off: usize, oi: usize| {
            let o = &self.agents[oi];
            let oc = &self.bodies[o.core_idx];
            let (ef, el) = to_ego(oc.x, oc.y);
            let (udf, udl) = safe_unit(ef, el);
            let (evf, evl) = vel_ego(oc.vx, oc.vy);
            out[off]     = 1.0;
            out[off + 1] = clamp(ef / 500.0, -2.5, 2.5) as f32;
            out[off + 2] = clamp(el / 500.0, -2.5, 2.5) as f32;
            out[off + 3] = udf as f32;
            out[off + 4] = udl as f32;
            out[off + 5] = clamp(evf / 250.0, -2.5, 2.5) as f32;
            out[off + 6] = clamp(evl / 250.0, -2.5, 2.5) as f32;
            out[off + 7] = o.light[0];
            out[off + 8] = o.light[1];
        };

        if nm > 0 { write_ent(out, 46, mates[0].1); }
        if no > 0 { write_ent(out, 55, opps[0].1); }
        if no > 1 { write_ent(out, 64, opps[1].1); }

        // 73..76: Nearest Active Fuel Pad
        if self.has_pads {
            let mut best_pi: Option<usize> = None;
            let mut best_pd = 1e9_f64;
            for (pi, pad) in self.pads.iter().enumerate() {
                if pad.cooldown > 0.0 { continue; }
                let d = (pad.x - mc.x).hypot(pad.y - mc.y);
                if d < best_pd {
                    best_pd = d;
                    best_pi = Some(pi);
                }
            }
            if let Some(pi) = best_pi {
                let pad = &self.pads[pi];
                let (pf, pl) = to_ego(pad.x, pad.y);
                out[73] = pad.value as f32;
                out[74] = clamp(pf / 500.0, -2.5, 2.5) as f32;
                out[75] = clamp(pl / 500.0, -2.5, 2.5) as f32;
            }
        }
    }

    /// Fills fixed-stride `(n_agents * 76)` obs buffer supporting mixed-protocol `[blue_proto, red_proto]`.
    pub fn fill_cortex_obs_v4_all(&self, out: &mut [f32]) {
        for x in out.iter_mut() { *x = 0.0; }
        let n_ag = self.agents.len();
        for ai in 0..n_ag {
            let base = ai * CORTEX_V4_OBS_DIM;
            if self.team_protocol[self.agents[ai].team] == PROTO_V2 {
                self.fill_cortex_obs_agent_v2(ai, &mut out[base..base + CORTEX_OBS_DIM]);
            } else {
                self.fill_cortex_obs_agent_v4(ai, &mut out[base..base + CORTEX_V4_OBS_DIM]);
            }
        }
    }

    /// Exact V4 Centralized Critic Global State (`GLOBAL_V4_DIM = 88`, `PROJECT.md § 6.2`).
    pub fn fill_global_state_v4(&self, team_perspective: usize, out: &mut [f32]) {
        for x in out.iter_mut() { *x = 0.0; }
        let sg = if team_perspective == 0 { 1.0 } else { -1.0 };

        // 0..4: Orb
        if self.has_orb {
            let ob = &self.bodies[self.orb_idx];
            out[0] = clamp(sg * (ob.x - W * 0.5) / (W * 0.5), -1.2, 1.2) as f32;
            out[1] = clamp((ob.y - H * 0.5) / (H * 0.5), -1.2, 1.2) as f32;
            out[2] = clamp(sg * ob.vx / 400.0, -2.5, 2.5) as f32;
            out[3] = clamp(ob.vy / 400.0, -2.5, 2.5) as f32;
        }

        // 4..36: Up to 2 Allies x 16 floats; 36..68: Up to 2 Opponents x 16 floats
        let mut ally_pos: [Option<(f64, f64)>; 2] = [None, None];
        let mut opp_pos: [Option<(f64, f64)>; 2] = [None, None];

        for pass in 0..2 {
            let want_team = if pass == 0 { team_perspective } else { 1 - team_perspective };
            let base_off = if pass == 0 { 4 } else { 36 };
            let mut cnt = 0usize;
            for ag in &self.agents {
                if ag.team != want_team || cnt >= 2 { continue; }
                let c = &self.bodies[ag.core_idx];
                let (sa, ca) = c.a.sin_cos();
                let idx = base_off + cnt * 16;
                out[idx]      = 1.0;
                out[idx + 1]  = clamp(sg * (c.x - W * 0.5) / (W * 0.5), -1.2, 1.2) as f32;
                out[idx + 2]  = clamp((c.y - H * 0.5) / (H * 0.5), -1.2, 1.2) as f32;
                out[idx + 3]  = clamp(sg * c.vx / 250.0, -2.5, 2.5) as f32;
                out[idx + 4]  = clamp(c.vy / 250.0, -2.5, 2.5) as f32;
                out[idx + 5]  = (sg * ca) as f32;
                out[idx + 6]  = (sg * sa) as f32;
                out[idx + 7]  = clamp(c.w / 6.0, -2.5, 2.5) as f32;
                out[idx + 8]  = clamp(ag.fuel, 0.0, 1.0) as f32;
                out[idx + 9]  = ag.light[0];
                out[idx + 10] = ag.light[1];
                out[idx + 11] = clamp(ag.touch_orb_imp / 120.0, 0.0, 2.0) as f32;
                out[idx + 12] = clamp(ag.touch_opp_imp / 140.0, 0.0, 2.0) as f32;
                out[idx + 13] = ag.touch_wall as f32;
                out[idx + 14] = ag.has_manip;
                out[idx + 15] = (ag.bot_id as f64 / 20.0) as f32;
                if pass == 0 { ally_pos[cnt] = Some((c.x, c.y)); }
                else { opp_pos[cnt] = Some((c.x, c.y)); }
                cnt += 1;
            }
        }

        // 68..74: 6 pad readiness floats in team-symmetric order
        let pad_order: [usize; NUM_PADS] = if team_perspective == 0 {
            [0, 1, 2, 3, 4, 5]
        } else {
            [1, 0, 3, 2, 4, 5]
        };
        if self.has_pads {
            for (k, &pi) in pad_order.iter().enumerate() {
                let pad = &self.pads[pi];
                out[68 + k] = if pad.cooldown <= 0.0 {
                    1.0
                } else {
                    clamp(1.0 - pad.cooldown / pad.respawn_dur, 0.0, 1.0) as f32
                };
            }
        }

        // 74..78: Match state
        let sdiff = (self.score[team_perspective] - self.score[1 - team_perspective]) as f64;
        out[74] = clamp(sdiff / 3.0, -1.0, 1.0) as f32;
        out[75] = clamp(1.0 - self.t / self.max_t.max(1e-6), 0.0, 1.0) as f32;
        out[76] = if self.score[team_perspective] == self.score[1 - team_perspective] { 1.0 } else { 0.0 };
        out[77] = (self.mode as f64 / 3.0) as f32;

        // 78..88: Deterministic tactical summary floats
        if self.has_orb {
            let ob = &self.bodies[self.orb_idx];
            let mut min_ally = 1e9_f64;
            let mut min_opp = 1e9_f64;
            let mut n_a = 0usize;
            let mut n_o = 0usize;
            if let Some((x, y)) = ally_pos[0] {
                let d = (x - ob.x).hypot(y - ob.y);
                out[78] = (d / 1220.0) as f32;
                min_ally = min_ally.min(d);
                n_a += 1;
            }
            if let Some((x, y)) = ally_pos[1] {
                let d = (x - ob.x).hypot(y - ob.y);
                out[79] = (d / 1220.0) as f32;
                min_ally = min_ally.min(d);
                n_a += 1;
            }
            if let Some((x, y)) = opp_pos[0] {
                let d = (x - ob.x).hypot(y - ob.y);
                out[80] = (d / 1220.0) as f32;
                min_opp = min_opp.min(d);
                n_o += 1;
            }
            if let Some((x, y)) = opp_pos[1] {
                let d = (x - ob.x).hypot(y - ob.y);
                out[81] = (d / 1220.0) as f32;
                min_opp = min_opp.min(d);
                n_o += 1;
            }
            let opp_gx = if team_perspective == 0 { W - MARGIN } else { MARGIN };
            let own_gx = if team_perspective == 0 { MARGIN } else { W - MARGIN };
            out[84] = ((ob.x - opp_gx).hypot(ob.y - H * 0.5) / 1220.0) as f32;
            out[85] = ((ob.x - own_gx).hypot(ob.y - H * 0.5) / 1220.0) as f32;
            out[87] = if n_a > 0 && n_o > 0 && min_ally < min_opp { 1.0 } else { 0.0 };
        }
        if let (Some((x0, y0)), Some((x1, y1))) = (ally_pos[0], ally_pos[1]) {
            out[82] = ((x0 - x1).hypot(y0 - y1) / 1220.0) as f32;
            out[86] = clamp(sg * (x0 - x1) / 600.0, -2.0, 2.0) as f32;
        }
        if let (Some((x0, y0)), Some((x1, y1))) = (opp_pos[0], opp_pos[1]) {
            out[83] = ((x0 - x1).hypot(y0 - y1) / 1220.0) as f32;
        }
    }

    /// V4 20 Hz decision step supporting F1, F2, F4, F6, F7, F8 (including mixed-protocol Blue=v4 vs Red=v2).
    pub(crate) fn step_decision_v4(
        &mut self,
        builds: &[Vec<CSegDef>],
        brains_v4: &[LocalBrainWeights],
        brains_v2: Option<&[LocalBrainWeights]>,
        cortex_act: &[f32],
        shaping_w: f64,
        out_rew: &mut [f32],
    ) -> (bool, i32, bool) {
        let n_ag = self.agents.len();
        for r in out_rew[..n_ag].iter_mut() { *r = 0.0; }
        if self.done {
            return (true, self.last_win, false);
        }

        let mut bot_ids = [0usize; MAX_AGENTS];
        for ai in 0..n_ag { bot_ids[ai] = self.agents[ai].bot_id; }

        let team_seg_h = [
            team_seg_hidden(brains_v4, brains_v2, self.team_protocol[0]),
            team_seg_hidden(brains_v4, brains_v2, self.team_protocol[1]),
        ];

        let prev_orb_vx = if self.has_orb { self.bodies[self.orb_idx].vx } else { 0.0 };
        let decision_dt = (DECIDE_EVERY as f64) / HZ;
        let mut seg_obs = [0.0f32; MAX_MOTORS * SEG_OBS_DIM];
        let mut motor_act = [0.0f32; MAX_MOTORS];

        // 1) Translate HeadCortex actions (per-team V4 11D or legacy V2 8D)
        for ai in 0..n_ag {
            let ab = ai * CORTEX_V4_ACT_DIM;
            let proto = self.team_protocol[self.agents[ai].team];
            let nm = self.agents[ai].prop_joints.len().min(MAX_MOTORS);

            if proto == PROTO_V2 {
                // Legacy V2 8D handoff path (F8)
                let raw_fwd = clamp(cortex_act[ab] as f64, -1.0, 1.0);
                let raw_lat = clamp(cortex_act[ab + 1] as f64, -1.0, 1.0);
                let norm = raw_fwd.hypot(raw_lat).max(0.15);
                let cmd_fwd = (raw_fwd / norm) * 280.0;
                let cmd_lat = (raw_lat / norm) * 280.0;
                let cmd_dist = 280.0;
                let throttle = 0.22 + 0.78 * (0.5 * (clamp(cortex_act[ab + 2] as f64, -1.0, 1.0) + 1.0));
                let limb_a = clamp(cortex_act[ab + 3] as f64, -1.0, 1.0);
                let limb_b = clamp(cortex_act[ab + 4] as f64, -1.0, 1.0);
                let limb_c = clamp(cortex_act[ab + 5] as f64, -1.0, 1.0);
                let la = clamp(cortex_act[ab + 6] as f64, -1.0, 1.0) as f32;
                let lb = clamp(cortex_act[ab + 7] as f64, -1.0, 1.0) as f32;

                self.agents[ai].throttle = throttle;
                self.agents[ai].light = [la, lb];
                let lmag = la.hypot(lb) as f64;
                self.agents[ai].light_sum += lmag;
                self.ep_light_sum += lmag;

                let fuel = self.agents[ai].fuel;
                let fuel_power = if fuel >= 0.15 { 1.0 } else { 0.30 + 0.70 * (fuel / 0.15) };
                let eff_power = fuel_power * (0.55 + 0.45 * throttle);
                if fuel < 0.15 {
                    self.agents[ai].limp_ticks += 1;
                    self.ep_limp_ticks += 1;
                }

                let mc = &self.bodies[self.agents[ai].core_idx];
                let (sa, ca) = mc.a.sin_cos();
                let v_fwd = mc.vx * ca + mc.vy * sa;
                for x in seg_obs.iter_mut() { *x = 0.0; }
                for mi in 0..nm {
                    let jidx = self.agents[ai].prop_joints[mi];
                    let j = &self.joints[jidx];
                    let a = &self.bodies[j.a_idx];
                    let b = &self.bodies[j.b_idx];
                    let sym = if b.flank < 0.0 { -1.0 } else { 1.0 };
                    let rel_a = wrap((b.a - a.a) - j.ref_angle);
                    let rel_w = b.w - a.w;
                    let base = mi * SEG_OBS_DIM;
                    seg_obs[base]      = clamp((sym * rel_a) / PI, -1.0, 1.0) as f32;
                    seg_obs[base + 1]  = clamp((sym * rel_w) / 10.0, -1.5, 1.5) as f32;
                    seg_obs[base + 2]  = self.agents[ai].prev_prop[mi] as f32;
                    seg_obs[base + 3]  = clamp(b.v_par / 220.0, -2.0, 2.0) as f32;
                    seg_obs[base + 4]  = clamp((sym * b.v_perp) / 220.0, -2.0, 2.0) as f32;
                    seg_obs[base + 5]  = ((b.hw * 2.0) / 22.0) as f32;
                    seg_obs[base + 6]  = b.flank.abs() as f32;
                    seg_obs[base + 7]  = b.chain_pos as f32;
                    seg_obs[base + 8]  = b.row_pos as f32;
                    seg_obs[base + 9]  = b.depth as f32;
                    seg_obs[base + 10] = clamp(cmd_fwd / 320.0, -2.0, 2.0) as f32;
                    seg_obs[base + 11] = clamp((sym * cmd_lat) / 320.0, -2.0, 2.0) as f32;
                    seg_obs[base + 12] = clamp(cmd_dist / 450.0, 0.0, 2.5) as f32;
                    seg_obs[base + 13] = clamp(v_fwd / 220.0, -2.0, 2.0) as f32;
                    seg_obs[base + 18] = (2.0 * PI * 2.2 * self.t).sin() as f32;
                    seg_obs[base + 19] = (2.0 * PI * 2.2 * self.t).cos() as f32;
                }

                let bid = self.agents[ai].bot_id;
                let up_idx = self.agents[ai].up_idx;
                let dn_idx = self.agents[ai].dn_idx;
                let brain_bank = brains_v2.unwrap_or(brains_v4);
                motor_act.fill(0.0);
                if let Some(brain) = brain_bank.get(bid) {
                    let req_h = MAX_MOTORS * brain.h;
                    let ag = &mut self.agents[ai];
                    if ag.h_seg.len() != req_h {
                        ag.h_seg = vec![0.0; req_h];
                        ag.msg.fill(0.0);
                    }
                    brain.step(nm, &seg_obs, &up_idx, &dn_idx, &mut ag.h_seg, &mut ag.msg, &mut motor_act);
                }

                let mut act_mag = 0.0;
                let has_m = self.agents[ai].has_manip > 0.5;
                for mi in 0..nm {
                    let jidx = self.agents[ai].prop_joints[mi];
                    let b_flank = self.bodies[self.joints[jidx].b_idx].flank;
                    let sym = if b_flank < 0.0 { -1.0 } else { 1.0 };
                    let override_u = if !has_m {
                        if b_flank == 0.0 { 0.42 * limb_a } else if b_flank < 0.0 { 0.35 * limb_a } else { 0.35 * limb_b }
                    } else { 0.0 };
                    let raw = clamp(motor_act[mi] as f64 + override_u, -1.0, 1.0);
                    let prev = self.agents[ai].prev_prop[mi];
                    let tgt = prev + 0.62 * (raw - prev);
                    self.agents[ai].prev_prop[mi] = tgt;
                    act_mag += tgt.abs();
                    self.joints[jidx].input = sym * tgt;
                    self.joints[jidx].power_scale = eff_power;
                }

                let n_man = self.agents[ai].manip_joints.len();
                let mut manip_effort = 0.0;
                for ki in 0..n_man {
                    let jidx = self.agents[ai].manip_joints[ki];
                    let b = &self.bodies[self.joints[jidx].b_idx];
                    let cmd = if b.flank < 0.0 {
                        if b.depth < 0.5 { -limb_a } else { -limb_c }
                    } else if b.flank > 0.0 {
                        if b.depth < 0.5 { limb_b } else { limb_c }
                    } else {
                        if b.chain_pos <= 0.55 { limb_a } else { clamp(limb_b + 0.45 * limb_c, -1.0, 1.0) }
                    };
                    let prev = self.agents[ai].prev_manip[ki];
                    let tgt = prev + 0.75 * (cmd - prev);
                    self.agents[ai].prev_manip[ki] = tgt;
                    manip_effort += (tgt - prev).abs() * b.density;
                    self.joints[jidx].input = tgt;
                    self.joints[jidx].power_scale = fuel_power;
                }

                let mean_prop = if nm > 0 { act_mag / (nm as f64) } else { 0.0 };
                let dens_factor = 0.85 + 0.15 * self.agents[ai].mean_density;
                let burn = (0.008 + 0.048 * mean_prop * throttle * dens_factor + 0.012 * manip_effort) * decision_dt;
                let trickle = 0.014 * decision_dt;
                self.agents[ai].fuel = clamp(self.agents[ai].fuel - burn + trickle, 0.0, 1.0);
            } else {
                // V4 11D Residual-Hybrid Action Bus (F4)
                let v_fwd_cmd = clamp(cortex_act[ab] as f64, -1.0, 1.0);
                let yaw_cmd = clamp(cortex_act[ab + 1] as f64, -1.0, 1.0);
                let v_lat_cmd = clamp(cortex_act[ab + 2] as f64, -1.0, 1.0);
                let effort = 0.5 * (clamp(cortex_act[ab + 3] as f64, -1.0, 1.0) + 1.0);
                let res_asym = clamp(cortex_act[ab + 4] as f64, -1.0, 1.0);
                let res_curl = clamp(cortex_act[ab + 5] as f64, -1.0, 1.0);
                let limb_a = clamp(cortex_act[ab + 6] as f64, -1.0, 1.0);
                let limb_b = clamp(cortex_act[ab + 7] as f64, -1.0, 1.0);
                let limb_c = clamp(cortex_act[ab + 8] as f64, -1.0, 1.0);
                let la = clamp(cortex_act[ab + 9] as f64, -1.0, 1.0) as f32;
                let lb = clamp(cortex_act[ab + 10] as f64, -1.0, 1.0) as f32;

                self.agents[ai].throttle = effort;
                self.agents[ai].light = [la, lb];
                let lmag = la.hypot(lb) as f64;
                self.agents[ai].light_sum += lmag;
                self.ep_light_sum += lmag;

                let fuel = self.agents[ai].fuel;
                let fuel_power = if fuel >= 0.15 { 1.0 } else { 0.30 + 0.70 * (fuel / 0.15) };
                let power_frac = 0.05 + 0.95 * effort;
                let eff_power = fuel_power * power_frac;
                if fuel < 0.15 {
                    self.agents[ai].limp_ticks += 1;
                    self.ep_limp_ticks += 1;
                }

                let touch_wall_prev = self.agents[ai].touch_wall;
                let mc = &self.bodies[self.agents[ai].core_idx];
                let (sa, ca) = mc.a.sin_cos();
                let v_fwd = mc.vx * ca + mc.vy * sa;
                let (_, wnx, wny) = wall_dist_and_normal(mc.x, mc.y);
                let wn_fwd = wnx * ca + wny * sa;

                for x in seg_obs.iter_mut() { *x = 0.0; }
                for mi in 0..nm {
                    let jidx = self.agents[ai].prop_joints[mi];
                    let j = &self.joints[jidx];
                    let a = &self.bodies[j.a_idx];
                    let b = &self.bodies[j.b_idx];
                    let sym = if b.flank < 0.0 { -1.0 } else { 1.0 };
                    let rel_a = wrap((b.a - a.a) - j.ref_angle);
                    let rel_w = b.w - a.w;
                    let base = mi * SEG_OBS_DIM;
                    seg_obs[base]      = clamp((sym * rel_a) / PI, -1.0, 1.0) as f32;
                    seg_obs[base + 1]  = clamp((sym * rel_w) / 10.0, -1.5, 1.5) as f32;
                    seg_obs[base + 2]  = self.agents[ai].prev_prop[mi] as f32;
                    seg_obs[base + 3]  = clamp(b.v_par / 220.0, -2.0, 2.0) as f32;
                    seg_obs[base + 4]  = clamp((sym * b.v_perp) / 220.0, -2.0, 2.0) as f32;
                    seg_obs[base + 5]  = ((b.hw * 2.0) / 22.0) as f32;
                    seg_obs[base + 6]  = b.flank.abs() as f32;
                    seg_obs[base + 7]  = b.chain_pos as f32;
                    seg_obs[base + 8]  = b.row_pos as f32;
                    seg_obs[base + 9]  = b.depth as f32;
                    seg_obs[base + 10] = v_fwd_cmd as f32;
                    seg_obs[base + 11] = (sym * yaw_cmd) as f32;
                    seg_obs[base + 12] = (sym * v_lat_cmd) as f32;
                    seg_obs[base + 13] = clamp(v_fwd / 220.0, -2.0, 2.0) as f32;
                    seg_obs[base + 14] = effort as f32;
                    seg_obs[base + 15] = clamp((sym * mc.w) / 6.0, -2.0, 2.0) as f32;
                    seg_obs[base + 16] = touch_wall_prev as f32;
                    seg_obs[base + 17] = wn_fwd as f32;
                    seg_obs[base + 18] = (2.0 * PI * 2.2 * self.t).sin() as f32;
                    seg_obs[base + 19] = (2.0 * PI * 2.2 * self.t).cos() as f32;
                }

                let bid = self.agents[ai].bot_id;
                let up_idx = self.agents[ai].up_idx;
                let dn_idx = self.agents[ai].dn_idx;
                motor_act.fill(0.0);
                if let Some(brain) = brains_v4.get(bid) {
                    let req_h = MAX_MOTORS * brain.h;
                    let ag = &mut self.agents[ai];
                    if ag.h_seg.len() != req_h {
                        ag.h_seg = vec![0.0; req_h];
                        ag.msg.fill(0.0);
                    }
                    brain.step(nm, &seg_obs, &up_idx, &dn_idx, &mut ag.h_seg, &mut ag.msg, &mut motor_act);
                }

                // Bounded propulsor residuals (±0.40) enabled for ALL species including has_manip == 1!
                let mut act_mag = 0.0;
                for mi in 0..nm {
                    let jidx = self.agents[ai].prop_joints[mi];
                    let b_flank = self.bodies[self.joints[jidx].b_idx].flank;
                    let b_chain = self.bodies[self.joints[jidx].b_idx].chain_pos;
                    let sym = if b_flank < 0.0 { -1.0 } else { 1.0 };
                    let override_u = if b_flank != 0.0 {
                        0.40 * (sym * res_asym + (b_chain - 0.5) * res_curl)
                    } else {
                        0.40 * (res_asym + (b_chain - 0.5) * res_curl)
                    };
                    let raw = clamp(motor_act[mi] as f64 + override_u, -1.0, 1.0);
                    let prev = self.agents[ai].prev_prop[mi];
                    let tgt = prev + 0.62 * (raw - prev);
                    self.agents[ai].prev_prop[mi] = tgt;
                    act_mag += tgt.abs();
                    self.joints[jidx].input = sym * tgt;
                    self.joints[jidx].power_scale = eff_power;
                }

                // Direct manipulators (role 1)
                let n_man = self.agents[ai].manip_joints.len();
                let mut manip_effort = 0.0;
                for ki in 0..n_man {
                    let jidx = self.agents[ai].manip_joints[ki];
                    let b = &self.bodies[self.joints[jidx].b_idx];
                    let cmd = if b.flank < 0.0 {
                        if b.depth < 0.5 { -limb_a } else { -limb_c }
                    } else if b.flank > 0.0 {
                        if b.depth < 0.5 { limb_b } else { limb_c }
                    } else {
                        if b.chain_pos <= 0.55 { limb_a } else { clamp(limb_b + 0.45 * limb_c, -1.0, 1.0) }
                    };
                    let prev = self.agents[ai].prev_manip[ki];
                    let tgt = prev + 0.75 * (cmd - prev);
                    self.agents[ai].prev_manip[ki] = tgt;
                    manip_effort += (tgt - prev).abs() * b.density;
                    self.joints[jidx].input = tgt;
                    self.joints[jidx].power_scale = fuel_power;
                }

                let mean_prop = if nm > 0 { act_mag / (nm as f64) } else { 0.0 };
                let dens_factor = 0.85 + 0.15 * self.agents[ai].mean_density;
                let burn = (0.008 + 0.048 * mean_prop * power_frac * dens_factor + 0.012 * manip_effort) * decision_dt;
                let trickle = 0.014 * decision_dt;
                self.agents[ai].fuel = clamp(self.agents[ai].fuel - burn + trickle, 0.0, 1.0);
            }

            // Reset tactile contact accumulators before stepping physics
            self.agents[ai].touch_orb_imp = 0.0;
            self.agents[ai].touch_orb_fx = 0.0;
            self.agents[ai].touch_orb_fy = 0.0;
            self.agents[ai].touch_opp_imp = 0.0;
            self.agents[ai].touch_opp_fx = 0.0;
            self.agents[ai].touch_opp_fy = 0.0;
            self.agents[ai].touch_wall = 0.0;
        }

        // 2) Step fluid physics (3 frames x 3 substeps = 0.05s at 20 Hz)
        for _ in 0..DECIDE_EVERY {
            for _ in 0..SUB { self.step_sub(); }
            self.t += 1.0 / HZ;
        }
        self.step_cnt += 1;

        // 3) Episode-cumulative telemetry (survives kickoffs!)
        let (orb_x, orb_y, orb_vx, orb_vy) = if self.has_orb {
            let ob = &self.bodies[self.orb_idx];
            (ob.x, ob.y, ob.vx, ob.vy)
        } else {
            (W * 0.5, H * 0.5, 0.0, 0.0)
        };

        let mut min_team_orb_d = [1e9_f64; 2];
        let mut team_has_ag = [false; 2];
        for ai in 0..n_ag {
            let team = self.agents[ai].team;
            team_has_ag[team] = true;
            let c = &self.bodies[self.agents[ai].core_idx];
            let spd = c.vx.hypot(c.vy);
            if self.agents[ai].touch_wall > 0.5 && spd < 30.0 {
                self.ep_wall_stuck[team] += 1;
            }
            if self.agents[ai].touch_orb_imp > 15.0 {
                self.agents[ai].orb_hits_cnt += 1;
                self.ep_orb_hits += 1;
                // Pass chain detection: distinct teammate touched orb within 40 steps (2.0s)
                if self.last_orb_touch_team == (team as i32)
                    && self.last_orb_touch_ag != (ai as i32)
                    && self.step_cnt - self.last_orb_touch_step <= 40
                {
                    self.ep_pass_chains[team] += 1;
                }
                self.last_orb_touch_ag = ai as i32;
                self.last_orb_touch_team = team as i32;
                self.last_orb_touch_step = self.step_cnt;

                // Shots on target detection
                let sg = if team == 0 { 1.0 } else { -1.0 };
                let opp_gx = if team == 0 { W - MARGIN } else { MARGIN };
                if orb_vx * sg > 80.0 && self.step_cnt - self.last_shot_step[team] >= 10 {
                    let t_to_goal = (opp_gx - orb_x) / orb_vx;
                    if t_to_goal >= 0.0 {
                        let proj_y = orb_y + orb_vy * t_to_goal;
                        if (proj_y - H * 0.5).abs() <= GOAL_HALF_H {
                            self.ep_shots_on_target[team] += 1;
                            self.last_shot_step[team] = self.step_cnt;
                        }
                    }
                }
            }
            if self.agents[ai].touch_opp_imp > 20.0 {
                self.agents[ai].opp_hits_cnt += 1;
                self.ep_opp_hits += 1;
            }
            if self.has_orb {
                let d_orb = (c.x - orb_x).hypot(c.y - orb_y);
                if d_orb < min_team_orb_d[team] {
                    min_team_orb_d[team] = d_orb;
                }
            }
        }
        // Spacing & role depth diff for 2+ agent teams
        for team in 0..2 {
            let mut first: Option<(f64, f64)> = None;
            let mut second: Option<(f64, f64)> = None;
            for ag in &self.agents {
                if ag.team != team { continue; }
                let c = &self.bodies[ag.core_idx];
                if first.is_none() { first = Some((c.x, c.y)); }
                else if second.is_none() { second = Some((c.x, c.y)); break; }
            }
            if let (Some((x0, y0)), Some((x1, y1))) = (first, second) {
                self.ep_spacing_sum[team] += (x0 - x1).hypot(y0 - y1);
                self.ep_role_depth_sum[team] += (x0 - x1).abs();
            }
        }
        // Orb possession/proximity advantage
        if self.has_orb {
            if team_has_ag[0] && team_has_ag[1] {
                if min_team_orb_d[0] < min_team_orb_d[1] {
                    self.ep_orb_adv_ticks[0] += 1;
                } else if min_team_orb_d[1] < min_team_orb_d[0] {
                    self.ep_orb_adv_ticks[1] += 1;
                }
            } else if self.mode == MODE_DRILL_1V0 && orb_x > W * 0.5 {
                self.ep_orb_adv_ticks[0] += 1;
            }
        }

        // 4) 20 Hz Nutrient fuel pad respawns & pickups
        let mut fuel_bonus = [0.0f64; MAX_AGENTS];
        if self.has_pads {
            for pad in &mut self.pads {
                if pad.cooldown > 0.0 {
                    pad.cooldown = (pad.cooldown - decision_dt).max(0.0);
                    continue;
                }
                for ai in 0..n_ag {
                    let c = &self.bodies[self.agents[ai].core_idx];
                    if (c.x - pad.x).hypot(c.y - pad.y) < c.r + pad.r + 14.0 {
                        let prev_f = self.agents[ai].fuel;
                        self.agents[ai].fuel = (prev_f + pad.value).min(1.0);
                        self.agents[ai].fuel_pickups += 1;
                        self.ep_fuel_pickups += 1;
                        pad.cooldown = pad.respawn_dur;
                        if prev_f < 0.55 {
                            let need = (0.60 - prev_f).max(0.0);
                            fuel_bonus[ai] += 0.20 * need * (pad.value / 0.5);
                        }
                        break;
                    }
                }
            }
        }

        // 5) F6 Potential-based & anti-clumping/unstuck shaping (ALL terms scaled by shaping_w!)
        if self.has_orb {
            let prev_phi = self.last_phi;
            let cur_phi = ball_phi(orb_x, orb_y);
            self.last_orb_x = orb_x;
            self.last_orb_y = orb_y;
            self.last_phi = cur_phi;

            // Precompute current attacking pocket distance and closest ally per team
            let mut cur_d_atk = [0.0f64; MAX_AGENTS];
            let mut closest_ag: [Option<usize>; 2] = [None, None];
            let mut closest_d = [1e9_f64; 2];
            for ai in 0..n_ag {
                let team = self.agents[ai].team;
                let c = &self.bodies[self.agents[ai].core_idx];
                let gx = if team == 0 { W - MARGIN } else { MARGIN };
                let to_gx = gx - orb_x;
                let to_gy = H * 0.5 - orb_y;
                let glen = to_gx.hypot(to_gy).max(1.0);
                let atk_x = clamp(orb_x - (to_gx / glen) * 14.0, MARGIN + 30.0, W - MARGIN - 30.0);
                let atk_y = clamp(orb_y - (to_gy / glen) * 14.0, MARGIN + 30.0, H - MARGIN - 30.0);
                let d_atk = (atk_x - c.x).hypot(atk_y - c.y);
                cur_d_atk[ai] = d_atk;
                if d_atk < closest_d[team] {
                    closest_d[team] = d_atk;
                    closest_ag[team] = Some(ai);
                }
            }

            for ai in 0..n_ag {
                let team = self.agents[ai].team;
                let sg = if team == 0 { 1.0 } else { -1.0 };
                let own_gx = if team == 0 { MARGIN } else { W - MARGIN };
                let c = &self.bodies[self.agents[ai].core_idx];

                let prev_atk_dist = self.agents[ai].prev_atk_dist;
                self.agents[ai].prev_atk_dist = cur_d_atk[ai];

                if shaping_w == 0.0 {
                    out_rew[ai] = 0.0;
                    continue;
                }

                let mut r = 0.0;
                // 5a. Pure-delta ball goal progress (zero standing-still drift; vanishes at shaping_w == 0.0)
                let r_ball = 5.0 * clamp((cur_phi - prev_phi) * sg, -0.15, 0.15);
                r += r_ball;

                let ob_dx = orb_x - c.x;
                let ob_dy = orb_y - c.y;
                let ob_d = ob_dx.hypot(ob_dy);

                // 5b. Closest-ally-only approach progress + velocity-gated facing (ZERO standing-still hover & ZERO 55px cliff!)
                if closest_ag[team] == Some(ai) {
                    let d_atk_prog = clamp((prev_atk_dist - cur_d_atk[ai]) / 1220.0, -0.04, 0.04);
                    let r_app = 2.5 * d_atk_prog;
                    let (sa_c, ca_c) = c.a.sin_cos();
                    let orb_dir_fwd = if ob_d > 1e-6 {
                        (ob_dx * ca_c + ob_dy * sa_c) / ob_d
                    } else {
                        0.0
                    };
                    let v_toward_orb = if ob_d > 1e-6 {
                        (c.vx * ob_dx + c.vy * ob_dy) / ob_d
                    } else {
                        0.0
                    };
                    let r_face = 0.006 * clamp(v_toward_orb / 120.0, 0.0, 1.0) * orb_dir_fwd.max(0.0);
                    r += r_app + r_face;
                }

                // 5c. Anti-clumping teammate spacing penalty
                for oi in 0..n_ag {
                    if oi != ai && self.agents[oi].team == team {
                        let oc = &self.bodies[self.agents[oi].core_idx];
                        let dm = (oc.x - c.x).hypot(oc.y - c.y);
                        if dm < 140.0 {
                            r -= 0.020 * ((140.0 - dm) / 140.0);
                        }
                    }
                }

                // 5d. Orb contact, forward strike & defensive save credit (NO anti-save penalty!)
                if self.agents[ai].touch_orb_imp > 15.0 {
                    r += 0.15 * (self.agents[ai].touch_orb_imp.min(150.0) / 150.0);
                    if orb_vx * sg > 40.0 && (cur_phi - prev_phi) * sg > 0.0 {
                        r += 0.35 * (self.agents[ai].touch_orb_imp.min(200.0) / 200.0);
                    }
                    if (orb_x - own_gx).abs() < 360.0
                        && prev_orb_vx * sg < -40.0
                        && orb_vx * sg > prev_orb_vx * sg + 60.0
                    {
                        r += 0.50;
                    }
                }

                // 5e. Wall-stuck penalty (exempt when actively contesting a ball right next to the wall!)
                if self.agents[ai].touch_wall > 0.5 && c.vx.hypot(c.vy) < 30.0 && ob_d > 65.0 {
                    r -= 0.06;
                }

                // 5f. Fuel pickup & limp (both scaled by shaping_w!)
                r += fuel_bonus[ai];
                if self.agents[ai].fuel < 0.15 {
                    r -= 0.015;
                }

                out_rew[ai] = (shaping_w * r) as f32;
            }
        }

        // 6) 20 Hz Goal, Mercy, and Regulation Timeout (F1 & F2)
        let mut scored: i32 = -1;
        if self.has_orb {
            if orb_x > W - MARGIN + 6.0 {
                scored = 0;
            } else if orb_x < MARGIN - 6.0 {
                scored = 1;
            }
        }
        let mut kickoff = false;
        let time_up = self.t >= self.max_t - TIME_EPS;

        if scored >= 0 {
            let sc = scored as usize;
            self.score[sc] += 1;
            for ai in 0..n_ag {
                if self.agents[ai].team == sc {
                    out_rew[ai] += 2.0;
                } else {
                    out_rew[ai] -= 2.0;
                }
            }
            let mercy_hit = self.mercy_goals > 0 && self.score[sc] >= self.mercy_goals;
            if mercy_hit || time_up {
                self.done = true;
            } else {
                self.reset_kickoff_v4(builds, &bot_ids[..n_ag], team_seg_h);
                kickoff = true;
            }
        }

        if !self.done && time_up {
            self.done = true;
        }

        if self.done {
            let win = if self.score[0] > self.score[1] {
                0
            } else if self.score[1] > self.score[0] {
                1
            } else {
                -1
            };
            for ai in 0..n_ag {
                if win == -1 {
                    if self.mode == MODE_DRILL_1V0 && shaping_w > 0.0 {
                        let sw_c = clamp(shaping_w, 0.0, 1.0);
                        out_rew[ai] -= (10.0 * (1.0 - 0.80 * sw_c)) as f32;
                    } else {
                        out_rew[ai] -= 10.0; // STRICT DRAW = LOSS FOR BOTH TEAMS!
                    }
                } else if self.agents[ai].team == (win as usize) {
                    out_rew[ai] += 10.0;
                } else {
                    out_rew[ai] -= 10.0;
                }
            }
            self.last_win = win;
            return (true, win, false);
        }

        (false, -1, kickoff)
    }

    /// Writes 16-float V4 episode-cumulative statistics (`PROJECT.md § 6.4`).
    pub fn write_stats_v4(&self, out: &mut [f32]) {
        let nag = self.agents.len().max(1) as f32;
        let sc = self.step_cnt.max(1) as f32;
        let n_b = self.agents.iter().filter(|a| a.team == 0).count().max(1) as f32;
        let n_r = self.agents.iter().filter(|a| a.team == 1).count().max(1) as f32;
        let fmean: f64 = self.agents.iter().map(|a| a.fuel).sum();

        out[0]  = self.score[0] as f32;
        out[1]  = self.score[1] as f32;
        out[2]  = self.ep_fuel_pickups as f32;
        out[3]  = (self.ep_limp_ticks as f32) / (nag * sc);
        out[4]  = (self.ep_light_sum as f32) / (nag * sc);
        out[5]  = self.ep_orb_hits as f32;
        out[6]  = self.ep_opp_hits as f32;
        out[7]  = (fmean as f32) / nag;
        out[8]  = (self.ep_wall_stuck[0] as f32) / (n_b * sc);
        out[9]  = (self.ep_wall_stuck[1] as f32) / (n_r * sc);
        out[10] = self.ep_shots_on_target[0] as f32;
        out[11] = self.ep_shots_on_target[1] as f32;
        out[12] = (self.ep_spacing_sum[0] as f32) / sc;
        out[13] = (self.ep_role_depth_sum[0] as f32) / sc;
        out[14] = self.ep_pass_chains[0] as f32;
        out[15] = (self.ep_orb_adv_ticks[0] as f32) / sc;
    }

    // ==================== MODE 0: STAGE-1 AGILITY DRILL (F5 / M2) ====================

    pub(crate) fn sample_s1_cmd(&mut self) {
        let prim = (self.rng.range(0.0, 6.0) as i32).clamp(0, 5);
        self.s1_cmd = match prim {
            0 => [1.0, 0.0, 0.0, self.rng.range(0.65, 1.0)],
            1 => [self.rng.range(-0.15, 0.15), 1.0, 0.0, self.rng.range(0.75, 1.0)],
            2 => [self.rng.range(-0.15, 0.15), -1.0, 0.0, self.rng.range(0.75, 1.0)],
            3 => [0.0, 0.0, 0.0, 0.0],
            4 => [-1.0, 0.0, 0.0, self.rng.range(0.75, 1.0)],
            _ => [
                self.rng.range(-1.0, 1.0),
                self.rng.range(-1.0, 1.0),
                self.rng.range(-1.0, 1.0),
                self.rng.range(0.25, 1.0),
            ],
        };
        self.s1_cmd_timer = self.rng.range(2.2, 3.2);
    }

    pub fn reset_s1(&mut self, builds: &[Vec<CSegDef>], bot_id: usize, task_id: i32, seed: u64) {
        self.mode = MODE_S1_AGILITY;
        self.n_per_team = 1;
        self.n_agents = 1;
        self.mercy_goals = 0;
        self.has_orb = false;
        self.has_pads = false;
        self.t = 0.0;
        self.max_t = mode_max_t(MODE_S1_AGILITY);
        self.done = false;
        self.last_win = -1;
        self.score = [0, 0];
        self.step_cnt = 0;
        self.reset_ep_stats();
        self.rng = Rng64::new(seed);

        self.bodies.clear();
        self.joints.clear();
        self.agents.clear();

        let (sx, sy, hd, wall_drill) = match task_id {
            1 => {
                // Deterministic open-water center spawn (ideal for certification & parity tests)
                self.s1_cmd = [1.0, 0.0, 0.0, 1.0];
                self.s1_cmd_timer = 16.0;
                (W * 0.5, H * 0.5, 0.0, false)
            }
            2 => {
                // Corner bevel wall-pin spawn (d_wall_bevel ~ 48 < 60, facing INTO corner bevel)
                let ci = (self.rng.range(0.0, 4.0) as i32).clamp(0, 3);
                let (bmx, bmy, onx, ony) = match ci {
                    0 => (MARGIN + 0.5 * BEVEL, MARGIN + 0.5 * BEVEL, -INV_SQ2, -INV_SQ2),
                    1 => (W - MARGIN - 0.5 * BEVEL, MARGIN + 0.5 * BEVEL, INV_SQ2, -INV_SQ2),
                    2 => (MARGIN + 0.5 * BEVEL, H - MARGIN - 0.5 * BEVEL, -INV_SQ2, INV_SQ2),
                    _ => (W - MARGIN - 0.5 * BEVEL, H - MARGIN - 0.5 * BEVEL, INV_SQ2, INV_SQ2),
                };
                let d_b = self.rng.range(44.0, 52.0);
                let sx = bmx - onx * d_b;
                let sy = bmy - ony * d_b;
                let hd = wrap(ony.atan2(onx) + self.rng.range(-0.20, 0.20));
                if self.rng.range(0.0, 1.0) < 0.5 {
                    self.s1_cmd = [-1.0, 0.0, 0.0, 1.0];
                } else {
                    let ydir = if self.rng.range(0.0, 1.0) < 0.5 { 1.0 } else { -1.0 };
                    self.s1_cmd = [0.0, ydir, 0.0, 1.0];
                }
                self.s1_cmd_timer = self.rng.range(2.2, 3.2);
                (sx, sy, hd, true)
            }
            _ => {
                // task_id == 0: multi-phase random drill (75% open-water, 15% straight-wall, 10% bevel-corner)
                let u = self.rng.range(0.0, 1.0);
                if u < 0.75 {
                    let sx = self.rng.range(240.0, W - 240.0);
                    let sy = self.rng.range(180.0, H - 180.0);
                    let hd = self.rng.range(-PI, PI);
                    self.sample_s1_cmd();
                    (sx, sy, hd, false)
                } else if u < 0.90 {
                    let side = (self.rng.range(0.0, 4.0) as i32).clamp(0, 3);
                    let (sx, sy, in_ang) = match side {
                        0 => (MARGIN + 52.0, self.rng.range(180.0, H - 180.0), 0.0),
                        1 => (W - MARGIN - 52.0, self.rng.range(180.0, H - 180.0), PI),
                        2 => (self.rng.range(240.0, W - 240.0), MARGIN + 52.0, PI * 0.5),
                        _ => (self.rng.range(240.0, W - 240.0), H - MARGIN - 52.0, -PI * 0.5),
                    };
                    let hd = wrap(in_ang + PI + self.rng.range(-0.30, 0.30));
                    if self.rng.range(0.0, 1.0) < 0.5 {
                        self.s1_cmd = [-1.0, 0.0, 0.0, 1.0];
                    } else {
                        let ydir = if self.rng.range(0.0, 1.0) < 0.5 { 1.0 } else { -1.0 };
                        self.s1_cmd = [0.0, ydir, 0.0, 1.0];
                    }
                    self.s1_cmd_timer = self.rng.range(2.2, 3.2);
                    (sx, sy, hd, true)
                } else {
                    let ci = (self.rng.range(0.0, 4.0) as i32).clamp(0, 3);
                    let (bmx, bmy, onx, ony) = match ci {
                        0 => (MARGIN + 0.5 * BEVEL, MARGIN + 0.5 * BEVEL, -INV_SQ2, -INV_SQ2),
                        1 => (W - MARGIN - 0.5 * BEVEL, MARGIN + 0.5 * BEVEL, INV_SQ2, -INV_SQ2),
                        2 => (MARGIN + 0.5 * BEVEL, H - MARGIN - 0.5 * BEVEL, -INV_SQ2, INV_SQ2),
                        _ => (W - MARGIN - 0.5 * BEVEL, H - MARGIN - 0.5 * BEVEL, INV_SQ2, INV_SQ2),
                    };
                    let d_b = self.rng.range(48.0, 56.0);
                    let sx = bmx - onx * d_b;
                    let sy = bmy - ony * d_b;
                    let hd = wrap(ony.atan2(onx) + self.rng.range(-0.25, 0.25));
                    if self.rng.range(0.0, 1.0) < 0.5 {
                        self.s1_cmd = [-1.0, 0.0, 0.0, 1.0];
                    } else {
                        let ydir = if self.rng.range(0.0, 1.0) < 0.5 { 1.0 } else { -1.0 };
                        self.s1_cmd = [0.0, ydir, 0.0, 1.0];
                    }
                    self.s1_cmd_timer = self.rng.range(2.2, 3.2);
                    (sx, sy, hd, true)
                }
            }
        };

        let bid = if builds.is_empty() { 0 } else { bot_id % builds.len() };
        self.orb_idx = 0;
        self.spawn_agent(&builds[bid], bid, 0, 0, 0, sx, sy, hd, 14);
        self.agents[0].fuel = 1.0;
        self.s1_wall_drill = wall_drill;
        let (dw, _, _) = wall_dist_and_normal(sx, sy);
        self.s1_prev_wall_d = dw;
    }

    pub fn fill_s1_obs(&self, out_seg: &mut [f32], out_head: &mut [f32]) {
        for x in out_seg.iter_mut() { *x = 0.0; }
        for x in out_head.iter_mut() { *x = 0.0; }
        let ag = &self.agents[0];
        let mc = &self.bodies[ag.core_idx];
        let (sa, ca) = mc.a.sin_cos();
        let v_fwd = mc.vx * ca + mc.vy * sa;
        let v_lat = -mc.vx * sa + mc.vy * ca;
        let spd = mc.vx.hypot(mc.vy);
        let (dw, wnx, wny) = wall_dist_and_normal(mc.x, mc.y);
        let wn_fwd = wnx * ca + wny * sa;
        let wn_lat = -wnx * sa + wny * ca;

        let [v_fwd_cmd, yaw_cmd, v_lat_cmd, effort] = self.s1_cmd;
        let nm = ag.prop_joints.len().min(MAX_MOTORS);
        for mi in 0..nm {
            let jidx = ag.prop_joints[mi];
            let j = &self.joints[jidx];
            let a = &self.bodies[j.a_idx];
            let b = &self.bodies[j.b_idx];
            let sym = if b.flank < 0.0 { -1.0 } else { 1.0 };
            let rel_a = wrap((b.a - a.a) - j.ref_angle);
            let rel_w = b.w - a.w;
            let base = mi * SEG_OBS_DIM;
            out_seg[base]      = clamp((sym * rel_a) / PI, -1.0, 1.0) as f32;
            out_seg[base + 1]  = clamp((sym * rel_w) / 10.0, -1.5, 1.5) as f32;
            out_seg[base + 2]  = ag.prev_prop[mi] as f32;
            out_seg[base + 3]  = clamp(b.v_par / 220.0, -2.0, 2.0) as f32;
            out_seg[base + 4]  = clamp((sym * b.v_perp) / 220.0, -2.0, 2.0) as f32;
            out_seg[base + 5]  = ((b.hw * 2.0) / 22.0) as f32;
            out_seg[base + 6]  = b.flank.abs() as f32;
            out_seg[base + 7]  = b.chain_pos as f32;
            out_seg[base + 8]  = b.row_pos as f32;
            out_seg[base + 9]  = b.depth as f32;
            out_seg[base + 10] = v_fwd_cmd as f32;
            out_seg[base + 11] = (sym * yaw_cmd) as f32;
            out_seg[base + 12] = (sym * v_lat_cmd) as f32;
            out_seg[base + 13] = clamp(v_fwd / 220.0, -2.0, 2.0) as f32;
            out_seg[base + 14] = effort as f32;
            out_seg[base + 15] = clamp((sym * mc.w) / 6.0, -2.0, 2.0) as f32;
            out_seg[base + 16] = ag.touch_wall as f32;
            out_seg[base + 17] = wn_fwd as f32;
            out_seg[base + 18] = (2.0 * PI * 2.2 * self.t).sin() as f32;
            out_seg[base + 19] = (2.0 * PI * 2.2 * self.t).cos() as f32;
        }

        out_head[0]  = v_fwd_cmd as f32;
        out_head[1]  = yaw_cmd as f32;
        out_head[2]  = v_lat_cmd as f32;
        out_head[3]  = effort as f32;
        out_head[4]  = clamp(v_fwd / 220.0, -2.5, 2.5) as f32;
        out_head[5]  = clamp(v_lat / 220.0, -2.5, 2.5) as f32;
        out_head[6]  = clamp(mc.w / 6.0, -2.5, 2.5) as f32;
        out_head[7]  = clamp(1.0 - dw / 120.0, 0.0, 1.0) as f32;
        out_head[8]  = wn_fwd as f32;
        out_head[9]  = wn_lat as f32;
        out_head[10] = ag.touch_wall as f32;
        out_head[11] = (2.0 * PI * 2.2 * self.t).sin() as f32;
        out_head[12] = (2.0 * PI * 2.2 * self.t).cos() as f32;
        out_head[13] = clamp(spd / 220.0, 0.0, 2.5) as f32;
    }

    pub fn fill_s1_telem(&self, out_telem: &mut [f32]) {
        let mc = &self.bodies[self.agents[0].core_idx];
        let (sa, ca) = mc.a.sin_cos();
        let v_fwd = mc.vx * ca + mc.vy * sa;
        let v_lat = -mc.vx * sa + mc.vy * ca;
        let spd = mc.vx.hypot(mc.vy);
        let (dw, _, _) = wall_dist_and_normal(mc.x, mc.y);
        out_telem[0] = mc.x as f32;
        out_telem[1] = mc.y as f32;
        out_telem[2] = mc.a as f32;
        out_telem[3] = v_fwd as f32;
        out_telem[4] = v_lat as f32;
        out_telem[5] = mc.w as f32;
        out_telem[6] = dw as f32;
        out_telem[7] = spd as f32;
    }

    pub fn step_decision_s1(&mut self, motor_acts: &[f32], ext_cmd: Option<&[f32]>) -> (f32, bool) {
        if self.done {
            return (0.0, true);
        }
        if let Some(ec) = ext_cmd {
            self.s1_cmd = [
                clamp(ec[0] as f64, -1.0, 1.0),
                clamp(ec[1] as f64, -1.0, 1.0),
                clamp(ec[2] as f64, -1.0, 1.0),
                clamp(ec[3] as f64, 0.0, 1.0),
            ];
        }

        let decision_dt = (DECIDE_EVERY as f64) / HZ;
        let effort = self.s1_cmd[3];
        let eff_power = 0.05 + 0.95 * effort;

        let nm = self.agents[0].prop_joints.len().min(MAX_MOTORS);
        let mut diff_sq = 0.0;
        for mi in 0..nm {
            let jidx = self.agents[0].prop_joints[mi];
            let b_flank = self.bodies[self.joints[jidx].b_idx].flank;
            let sym = if b_flank < 0.0 { -1.0 } else { 1.0 };
            let raw = clamp(motor_acts[mi] as f64, -1.0, 1.0);
            let prev = self.agents[0].prev_prop[mi];
            let tgt = prev + 0.62 * (raw - prev);
            diff_sq += (tgt - prev) * (tgt - prev);
            self.agents[0].prev_prop[mi] = tgt;
            self.joints[jidx].input = sym * tgt;
            self.joints[jidx].power_scale = eff_power;
        }
        for &jidx in &self.agents[0].manip_joints {
            self.joints[jidx].input = 0.0;
            self.joints[jidx].power_scale = 0.5;
        }

        self.agents[0].touch_wall = 0.0;
        for _ in 0..DECIDE_EVERY {
            for _ in 0..SUB { self.step_sub(); }
            self.t += 1.0 / HZ;
        }
        self.step_cnt += 1;

        // Signed agility reward (positive forward & canonical +yaw -> +w!)
        let mc = &self.bodies[self.agents[0].core_idx];
        let (sa, ca) = mc.a.sin_cos();
        let v_fwd = mc.vx * ca + mc.vy * sa;
        let v_lat = -mc.vx * sa + mc.vy * ca;
        let spd = mc.vx.hypot(mc.vy);
        let (dw, wnx, wny) = wall_dist_and_normal(mc.x, mc.y);
        let wn_fwd = wnx * ca + wny * sa;
        let [cmd_vf, cmd_yw, cmd_vl, eff] = self.s1_cmd;

        let mut rew = if eff < 0.12 {
            0.40 * (-spd / 35.0).exp() - 0.008 * spd - 0.05 * mc.w.abs()
        } else {
            let tgt_vfwd = cmd_vf * 140.0 * eff;
            let tgt_w = cmd_yw * 4.5 * eff;
            let tgt_vlat = cmd_vl * 60.0 * eff;
            let r_fwd = 0.60 * (-(v_fwd - tgt_vfwd).powi(2) / (65.0 * 65.0)).exp()
                + if cmd_vf.abs() > 0.3 { 0.004 * clamp(v_fwd * cmd_vf.signum(), -80.0, 180.0) } else { 0.0 };
            let r_yaw = 0.55 * (-(mc.w - tgt_w).powi(2) / (2.2 * 2.2)).exp()
                + if cmd_yw.abs() > 0.3 { 0.08 * clamp(mc.w * cmd_yw.signum(), -4.0, 6.0) } else { 0.0 };
            let r_lat = 0.15 * (-(v_lat - tgt_vlat).powi(2) / (50.0 * 50.0)).exp();
            r_fwd + r_yaw + r_lat
        };

        if self.s1_wall_drill || dw < 95.0 {
            rew += 0.03 * clamp(dw - self.s1_prev_wall_d, -15.0, 15.0);
            if self.agents[0].touch_wall > 0.5 && v_fwd * (-wn_fwd) > 5.0 {
                rew -= 0.10;
            }
        }
        self.s1_prev_wall_d = dw;

        let mean_diff_sq = if nm > 0 { diff_sq / (nm as f64) } else { 0.0 };
        rew -= 0.015 * mean_diff_sq;

        // Auto-cycle command when running internal agility schedule
        if ext_cmd.is_none() {
            self.s1_cmd_timer -= decision_dt;
            if self.s1_cmd_timer <= 0.0 {
                self.sample_s1_cmd();
            }
        }

        if self.t >= self.max_t - TIME_EPS {
            self.done = true;
        }
        (rew as f32, self.done)
    }
}

// ==================== V4 & STAGE-1 C ABI EXPORTS ====================

#[no_mangle]
pub extern "C" fn tvec_create_v4(
    n_envs: i32,
    n_per_team: i32,
    mode: i32,
    blue_proto: i32,
    red_proto: i32,
    n_bots: i32,
    part_counts: *const i32,
    parts_flat: *const CSegDef,
    seg_h_v4: i32,
    w_flat_v4: *const f32,
    w_stride_v4: i32,
    seg_h_v2: i32,
    w_flat_v2: *const f32,
    w_stride_v2: i32,
) -> *mut VecTeamEnv {
    let builds = parse_builds_flat(n_bots as usize, part_counts, parts_flat);
    let brains = if !w_flat_v4.is_null() && seg_h_v4 > 0 {
        parse_brains_flat(n_bots as usize, seg_h_v4 as usize, w_flat_v4, w_stride_v4 as usize)
    } else {
        Vec::new()
    };
    let legacy_brains = if !w_flat_v2.is_null() && seg_h_v2 > 0 {
        Some(parse_brains_flat(n_bots as usize, seg_h_v2 as usize, w_flat_v2, w_stride_v2 as usize))
    } else {
        None
    };

    let bp = if blue_proto == 2 { PROTO_V2 } else { PROTO_V4 };
    let rp = if red_proto == 2 { PROTO_V2 } else { PROTO_V4 };
    let eff_npt = match mode {
        MODE_S1_AGILITY | MODE_DRILL_1V0 | MODE_DUEL_1V1 => 1usize,
        _ => (n_per_team.max(1)) as usize,
    };
    let n_agents = match mode {
        MODE_S1_AGILITY | MODE_DRILL_1V0 => 1usize,
        MODE_DUEL_1V1 => 2usize,
        _ => eff_npt * 2,
    };
    let envs = (0..n_envs)
        .map(|_| TeamFluidEnv::new_with_mode(eff_npt, mode, bp, rp))
        .collect();

    Box::into_raw(Box::new(VecTeamEnv {
        builds,
        brains,
        legacy_brains,
        envs,
        n_per_team: eff_npt,
        n_agents,
        mode,
    }))
}

#[no_mangle]
pub extern "C" fn tvec_set_team_protocol(
    ptr: *mut VecTeamEnv,
    env_i: i32,
    blue_proto: i32,
    red_proto: i32,
) {
    let v = unsafe { &mut *ptr };
    let bp = if blue_proto == 2 { PROTO_V2 } else { PROTO_V4 };
    let rp = if red_proto == 2 { PROTO_V2 } else { PROTO_V4 };
    let legacy = v.legacy_brains.as_deref();
    if env_i < 0 {
        for e in &mut v.envs {
            e.team_protocol = [bp, rp];
            sync_env_agent_hidden(e, &v.brains, legacy);
        }
    } else if (env_i as usize) < v.envs.len() {
        let e = &mut v.envs[env_i as usize];
        e.team_protocol = [bp, rp];
        sync_env_agent_hidden(e, &v.brains, legacy);
    }
}

#[no_mangle]
pub extern "C" fn tvec_reset_scenario(
    ptr: *mut VecTeamEnv,
    env_i: i32,
    bot_ids_ptr: *const i32,
    scenario_id: i32,
    seed: u64,
    out_obs: *mut f32,
    out_global: *mut f32,
) {
    let v = unsafe { &mut *ptr };
    let n_ag = v.n_agents;
    let raw_ids = unsafe { std::slice::from_raw_parts(bot_ids_ptr, n_ag) };
    let bot_ids: Vec<usize> = raw_ids.iter().map(|&x| x as usize).collect();
    let env = &mut v.envs[env_i as usize];
    let team_seg_h = [
        team_seg_hidden(&v.brains, v.legacy_brains.as_deref(), env.team_protocol[0]),
        team_seg_hidden(&v.brains, v.legacy_brains.as_deref(), env.team_protocol[1]),
    ];
    env.reset_scenario(&v.builds, &bot_ids, scenario_id, seed, team_seg_h);
    if !out_obs.is_null() {
        let obs = unsafe { std::slice::from_raw_parts_mut(out_obs, n_ag * CORTEX_V4_OBS_DIM) };
        env.fill_cortex_obs_v4_all(obs);
    }
    if !out_global.is_null() {
        let g_st = unsafe { std::slice::from_raw_parts_mut(out_global, 2 * GLOBAL_V4_DIM) };
        env.fill_global_state_v4(0, &mut g_st[..GLOBAL_V4_DIM]);
        env.fill_global_state_v4(1, &mut g_st[GLOBAL_V4_DIM..2 * GLOBAL_V4_DIM]);
    }
}

#[no_mangle]
pub extern "C" fn tvec_step_v4(
    ptr: *mut VecTeamEnv,
    acts_ptr: *const f32,
    shaping_w: f32,
    out_obs: *mut f32,
    out_global: *mut f32,
    out_rew: *mut f32,
    out_done: *mut i32,
    out_win: *mut i32,
    out_kickoff: *mut i32,
) {
    let v = unsafe { &mut *ptr };
    let n = v.envs.len();
    let n_ag = v.n_agents;
    let act_stride = n_ag * CORTEX_V4_ACT_DIM;
    let obs_stride = n_ag * CORTEX_V4_OBS_DIM;
    let g_stride = 2 * GLOBAL_V4_DIM;

    let acts = unsafe { std::slice::from_raw_parts(acts_ptr, n * act_stride) };
    let obs = unsafe { std::slice::from_raw_parts_mut(out_obs, n * obs_stride) };
    let g_st = unsafe { std::slice::from_raw_parts_mut(out_global, n * g_stride) };
    let rews = unsafe { std::slice::from_raw_parts_mut(out_rew, n * n_ag) };
    let dones = unsafe { std::slice::from_raw_parts_mut(out_done, n) };
    let wins = unsafe { std::slice::from_raw_parts_mut(out_win, n) };
    let mut ko_dummy = if out_kickoff.is_null() { vec![0i32; n] } else { Vec::new() };
    let kickoffs: &mut [i32] = if out_kickoff.is_null() {
        &mut ko_dummy
    } else {
        unsafe { std::slice::from_raw_parts_mut(out_kickoff, n) }
    };

    let builds = &v.builds;
    let brains_v4 = &v.brains;
    let brains_v2 = v.legacy_brains.as_deref();
    let sw = if shaping_w.is_finite() { shaping_w as f64 } else { 0.0 };

    if n < 4 {
        for i in 0..n {
            let a_sl = &acts[i * act_stride..(i + 1) * act_stride];
            let r_sl = &mut rews[i * n_ag..(i + 1) * n_ag];
            let (done, win, ko) = v.envs[i].step_decision_v4(builds, brains_v4, brains_v2, a_sl, sw, r_sl);
            v.envs[i].fill_cortex_obs_v4_all(&mut obs[i * obs_stride..(i + 1) * obs_stride]);
            v.envs[i].fill_global_state_v4(0, &mut g_st[i * g_stride..i * g_stride + GLOBAL_V4_DIM]);
            v.envs[i].fill_global_state_v4(1, &mut g_st[i * g_stride + GLOBAL_V4_DIM..(i + 1) * g_stride]);
            dones[i] = if done { 1 } else { 0 };
            wins[i] = win;
            kickoffs[i] = if ko { 1 } else { 0 };
        }
    } else {
        v.envs
            .par_iter_mut()
            .zip(acts.par_chunks_exact(act_stride))
            .zip(obs.par_chunks_exact_mut(obs_stride))
            .zip(g_st.par_chunks_exact_mut(g_stride))
            .zip(rews.par_chunks_exact_mut(n_ag))
            .zip(dones.par_iter_mut())
            .zip(wins.par_iter_mut())
            .zip(kickoffs.par_iter_mut())
            .for_each(|(((((((env, a_sl), o_sl), g_sl), r_sl), d_out), w_out), k_out)| {
                let (done, win, ko) = env.step_decision_v4(builds, brains_v4, brains_v2, a_sl, sw, r_sl);
                env.fill_cortex_obs_v4_all(o_sl);
                env.fill_global_state_v4(0, &mut g_sl[..GLOBAL_V4_DIM]);
                env.fill_global_state_v4(1, &mut g_sl[GLOBAL_V4_DIM..2 * GLOBAL_V4_DIM]);
                *d_out = if done { 1 } else { 0 };
                *w_out = win;
                *k_out = if ko { 1 } else { 0 };
            });
    }
}

#[no_mangle]
pub extern "C" fn tvec_stats_v4(ptr: *mut VecTeamEnv, out_stats: *mut f32) {
    let v = unsafe { &*ptr };
    let n = v.envs.len();
    let out = unsafe { std::slice::from_raw_parts_mut(out_stats, n * STATS_V4_DIM) };
    for i in 0..n {
        let b = i * STATS_V4_DIM;
        v.envs[i].write_stats_v4(&mut out[b..b + STATS_V4_DIM]);
    }
}

// ==================== MODE 0 STAGE-1 AGILITY C ABI ====================

#[no_mangle]
pub extern "C" fn tvec_s1_create(
    n_envs: i32,
    n_bots: i32,
    part_counts: *const i32,
    parts_flat: *const CSegDef,
) -> *mut VecTeamEnv {
    let builds = parse_builds_flat(n_bots as usize, part_counts, parts_flat);
    let envs = (0..n_envs)
        .map(|_| TeamFluidEnv::new_with_mode(1, MODE_S1_AGILITY, PROTO_V4, PROTO_V4))
        .collect();
    Box::into_raw(Box::new(VecTeamEnv {
        builds,
        brains: Vec::new(),
        legacy_brains: None,
        envs,
        n_per_team: 1,
        n_agents: 1,
        mode: MODE_S1_AGILITY,
    }))
}

#[no_mangle]
pub extern "C" fn tvec_s1_free(ptr: *mut VecTeamEnv) {
    if !ptr.is_null() {
        unsafe { drop(Box::from_raw(ptr)); }
    }
}

#[no_mangle]
pub extern "C" fn tvec_s1_reset_one(
    ptr: *mut VecTeamEnv,
    env_i: i32,
    bot_id: i32,
    task_id: i32,
    seed: u64,
    out_seg_obs: *mut f32,
    out_head_obs: *mut f32,
) {
    let v = unsafe { &mut *ptr };
    let env = &mut v.envs[env_i as usize];
    env.reset_s1(&v.builds, bot_id as usize, task_id, seed);
    let seg_sl = unsafe { std::slice::from_raw_parts_mut(out_seg_obs, MAX_MOTORS * SEG_OBS_DIM) };
    let head_sl = unsafe { std::slice::from_raw_parts_mut(out_head_obs, S1_HEAD_OBS_DIM) };
    env.fill_s1_obs(seg_sl, head_sl);
}

#[no_mangle]
pub extern "C" fn tvec_s1_step(
    ptr: *mut VecTeamEnv,
    motor_acts_ptr: *const f32,
    ext_cmds_ptr: *const f32,
    out_seg_obs: *mut f32,
    out_head_obs: *mut f32,
    out_rew: *mut f32,
    out_done: *mut i32,
    out_telem: *mut f32,
) {
    let v = unsafe { &mut *ptr };
    let n = v.envs.len();
    let seg_stride = MAX_MOTORS * SEG_OBS_DIM;

    let acts = unsafe { std::slice::from_raw_parts(motor_acts_ptr, n * MAX_MOTORS) };
    let cmds_opt = if ext_cmds_ptr.is_null() {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts(ext_cmds_ptr, n * 4) })
    };
    let segs = unsafe { std::slice::from_raw_parts_mut(out_seg_obs, n * seg_stride) };
    let heads = unsafe { std::slice::from_raw_parts_mut(out_head_obs, n * S1_HEAD_OBS_DIM) };
    let rews = unsafe { std::slice::from_raw_parts_mut(out_rew, n) };
    let dones = unsafe { std::slice::from_raw_parts_mut(out_done, n) };
    let mut telem_dummy = if out_telem.is_null() { vec![0.0f32; n * S1_TELEM_DIM] } else { Vec::new() };
    let telems: &mut [f32] = if out_telem.is_null() {
        &mut telem_dummy
    } else {
        unsafe { std::slice::from_raw_parts_mut(out_telem, n * S1_TELEM_DIM) }
    };

    if n < 4 {
        for i in 0..n {
            let ma = &acts[i * MAX_MOTORS..(i + 1) * MAX_MOTORS];
            let ec = cmds_opt.map(|c| &c[i * 4..(i + 1) * 4]);
            let (r, d) = v.envs[i].step_decision_s1(ma, ec);
            v.envs[i].fill_s1_obs(
                &mut segs[i * seg_stride..(i + 1) * seg_stride],
                &mut heads[i * S1_HEAD_OBS_DIM..(i + 1) * S1_HEAD_OBS_DIM],
            );
            v.envs[i].fill_s1_telem(&mut telems[i * S1_TELEM_DIM..(i + 1) * S1_TELEM_DIM]);
            rews[i] = r;
            dones[i] = if d { 1 } else { 0 };
        }
    } else {
        v.envs
            .par_iter_mut()
            .enumerate()
            .zip(acts.par_chunks_exact(MAX_MOTORS))
            .zip(segs.par_chunks_exact_mut(seg_stride))
            .zip(heads.par_chunks_exact_mut(S1_HEAD_OBS_DIM))
            .zip(rews.par_iter_mut())
            .zip(dones.par_iter_mut())
            .zip(telems.par_chunks_exact_mut(S1_TELEM_DIM))
            .for_each(|(((((((i, env), ma), s_sl), h_sl), r_out), d_out), t_sl)| {
                let ec = cmds_opt.map(|c| &c[i * 4..(i + 1) * 4]);
                let (r, d) = env.step_decision_s1(ma, ec);
                env.fill_s1_obs(s_sl, h_sl);
                env.fill_s1_telem(t_sl);
                *r_out = r;
                *d_out = if d { 1 } else { 0 };
            });
    }
}
