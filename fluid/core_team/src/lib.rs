//! BattleBench Fluid Team v2 — 3v3 / 5v5 Interactive Top-Down Fluid Soccer Engine
//! Features:
//!  - Real per-part density, bounce, tangential contact grip, and manipulator roles (pincers, whip-tails, shields!)
//!  - Live per-part tactile contact sensing (orb touch, opponent body-check touch, wall touch)
//!  - Rocket-League-style respawning nutrient fuel pads + metabolic effort burn + limp-home mode
//!  - Realistic Limited Local Vision (420px) + Whole-Dish Long-Range Bioluminescent Light Signaling (1500px!)
//!  - Unfrozen Head->Limb control (8-float HeadCortex actions: swim, throttle, 3 limb/whip/clamp channels, 2 lights)
//!  - Full Bird's-Eye Global State (68 floats) for Centralized Team Critic (MAPPO) training!

use rayon::prelude::*;
use std::f64::consts::PI;

pub mod v4;
pub use v4::*;

#[cfg(test)]
mod tests;

pub const W: f64 = 1280.0;
pub const H: f64 = 720.0;
pub const MARGIN: f64 = 30.0;
pub const BEVEL: f64 = 110.0;
pub const GOAL_HALF_H: f64 = 130.0;
pub const ORB_R: f64 = 20.0;

pub const VISION_R: f64 = 520.0;  // Local vision radius (~40% of pitch width — still blind across dish!)
pub const PAD_SCENT_R: f64 = 540.0; // Local nutrient scent radius
pub const LIGHT_THRESH: f32 = 0.10; // Bioluminescent flashes pierce the ENTIRE dark dish!

pub const HZ: f64 = 60.0;
pub const SUB: usize = 3;
pub const DT: f64 = 1.0 / (HZ * (SUB as f64));
pub const ITER: usize = 8;
pub const POS_ITER: usize = 2;
pub const DECIDE_EVERY: usize = 3; // 20 Hz decisions

pub const MAX_MOTORS: usize = 28;
pub const SEG_OBS_DIM: usize = 20;
pub const MSG_DIM: usize = 2;
pub const MAX_AGENTS: usize = 10;
pub const CORTEX_OBS_DIM: usize = 48;
pub const CORTEX_ACT_DIM: usize = 8; // cmd_fwd, cmd_lat, throttle, limb_a, limb_b, limb_c, light_a, light_b
pub const GLOBAL_STATE_DIM: usize = 68; // Bird's-eye coach state (4 orb + 6*9 agents + 6 pads + 4 meta)
pub const NUM_PADS: usize = 6;

#[inline]
fn clamp(v: f64, lo: f64, hi: f64) -> f64 {
    if v.is_nan() {
        if 0.0 < lo { lo } else if 0.0 > hi { hi } else { 0.0 }
    } else if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

#[inline]
fn wrap(mut a: f64) -> f64 {
    while a > PI { a -= 2.0 * PI; }
    while a < -PI { a += 2.0 * PI; }
    a
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[derive(Clone)]
struct Rng64(u64);
impl Rng64 {
    fn new(seed: u64) -> Self { Self(seed.wrapping_add(0x9E3779B97F4A7C15)) }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    #[inline]
    fn f64(&mut self) -> f64 { (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64) }
    #[inline]
    fn range(&mut self, lo: f64, hi: f64) -> f64 { lo + (hi - lo) * self.f64() }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CSegDef {
    pub shape: i32,
    pub parent_idx: i32,
    pub jtype: i32,
    pub role: i32, // 0 = propulsor swimmer, 1 = direct manipulator (pincer / whip-tail / bumper-shield)
    pub w: f32, pub h: f32, pub r: f32,
    pub ax: f32, pub ay: f32, pub bx: f32, pub by: f32,
    pub angle_deg: f32, pub min_deg: f32, pub max_deg: f32,
    pub torque: f32, pub speed: f32,
    pub density: f32, pub bounce: f32, pub grip: f32,
    pub flank: f32, pub chain_pos: f32, pub row_pos: f32, pub depth: f32,
    pub up_mi: i32, pub dn_mi: i32,
}

#[derive(Clone)]
pub(crate) struct LocalBrainWeights {
    pub(crate) h: usize,
    pub(crate) in_dim: usize,
    pub(crate) w_fc: Vec<f32>, pub(crate) b_fc: Vec<f32>,
    pub(crate) w_ih: Vec<f32>, pub(crate) b_ih: Vec<f32>,
    pub(crate) w_hh: Vec<f32>, pub(crate) b_hh: Vec<f32>,
    pub(crate) w_act: Vec<f32>, pub(crate) b_act: f32,
    pub(crate) w_msg: Vec<f32>, pub(crate) b_msg: [f32; 2],
}

impl LocalBrainWeights {
    pub(crate) fn step(
        &self,
        n_mot: usize,
        seg_obs: &[f32],
        up_idx: &[i32; MAX_MOTORS],
        dn_idx: &[i32; MAX_MOTORS],
        h_seg: &mut [f32],
        msg: &mut [f32; MAX_MOTORS * MSG_DIM],
        out_act: &mut [f32; MAX_MOTORS],
    ) {
        let h = self.h;
        debug_assert!(h <= MAX_SEG_H, "seg_hidden {} exceeds MAX_SEG_H {}", h, MAX_SEG_H);
        let in_dim = self.in_dim;
        let mut next_msg = [0.0f32; MAX_MOTORS * MSG_DIM];
        let mut x_in = [0.0f32; SEG_OBS_DIM + 2 * MSG_DIM];
        let mut x_f = [0.0f32; MAX_SEG_H];
        let mut gi = [0.0f32; 3 * MAX_SEG_H];
        let mut gh = [0.0f32; 3 * MAX_SEG_H];

        for mi in 0..n_mot {
            let ob = mi * SEG_OBS_DIM;
            for j in 0..SEG_OBS_DIM { x_in[j] = seg_obs[ob + j]; }
            let ui = up_idx[mi];
            let di = dn_idx[mi];
            for d in 0..MSG_DIM {
                x_in[SEG_OBS_DIM + d] = if ui >= 0 { msg[(ui as usize) * MSG_DIM + d] } else { 0.0 };
                x_in[SEG_OBS_DIM + MSG_DIM + d] = if di >= 0 { msg[(di as usize) * MSG_DIM + d] } else { 0.0 };
            }
            for i in 0..h {
                let mut s = self.b_fc[i];
                let row = i * in_dim;
                for j in 0..in_dim { s += self.w_fc[row + j] * x_in[j]; }
                x_f[i] = s.tanh();
            }
            let h_off = mi * h;
            for g in 0..(3 * h) {
                let mut si = self.b_ih[g];
                let mut sh = self.b_hh[g];
                let row = g * h;
                for j in 0..h {
                    si += self.w_ih[row + j] * x_f[j];
                    sh += self.w_hh[row + j] * h_seg[h_off + j];
                }
                gi[g] = si;
                gh[g] = sh;
            }
            for i in 0..h {
                let r = sigmoid_f32(gi[i] + gh[i]);
                let z = sigmoid_f32(gi[h + i] + gh[h + i]);
                let n = (gi[2 * h + i] + r * gh[2 * h + i]).tanh();
                h_seg[h_off + i] = (1.0 - z) * n + z * h_seg[h_off + i];
            }
            let mut a_sum = self.b_act;
            for j in 0..h { a_sum += self.w_act[j] * h_seg[h_off + j]; }
            out_act[mi] = a_sum.tanh();

            for d in 0..MSG_DIM {
                let mut m_sum = self.b_msg[d];
                let row = d * h;
                for j in 0..h { m_sum += self.w_msg[row + j] * h_seg[h_off + j]; }
                next_msg[mi * MSG_DIM + d] = m_sum.tanh();
            }
        }
        *msg = next_msg;
    }
}

#[derive(Clone)]
struct Body {
    is_circle: bool,
    is_orb: bool,
    #[allow(dead_code)]
    role: i32,
    x: f64, y: f64, vx: f64, vy: f64, a: f64, w: f64,
    inv_m: f64, inv_i: f64,
    hw: f64, hh: f64, r: f64,
    density: f64, bounce: f64, grip: f64,
    agent_id: i32,
    v_par: f64, v_perp: f64,
    flank: f64, chain_pos: f64, row_pos: f64, depth: f64,
}

impl Body {
    #[inline]
    fn to_world(&self, lx: f64, ly: f64) -> (f64, f64) {
        let (s, c) = self.a.sin_cos();
        (self.x + lx * c - ly * s, self.y + lx * s + ly * c)
    }
    #[inline]
    fn apply_impulse(&mut self, jx: f64, jy: f64, rx: f64, ry: f64) {
        if self.inv_m == 0.0 { return; }
        self.vx += jx * self.inv_m;
        self.vy += jy * self.inv_m;
        self.w += (rx * jy - ry * jx) * self.inv_i;
    }
}

#[derive(Clone)]
struct Joint {
    jtype: i32,
    #[allow(dead_code)]
    role: i32,
    a_idx: usize, b_idx: usize,
    ax: f64, ay: f64, bx: f64, by: f64,
    ref_angle: f64, min_a: f64, max_a: f64,
    max_torque: f64, max_speed: f64,
    input: f64, power_scale: f64,
    j_mot: f64, j_lim: f64,
}

#[derive(Clone)]
struct NutrientPad {
    x: f64, y: f64,
    value: f64,
    respawn_dur: f64,
    cooldown: f64,
    r: f64,
}

#[derive(Clone)]
struct AgentState {
    bot_id: usize,
    team: usize,
    slot: usize, // 0, 1, 2 (role specialization identity!)
    core_idx: usize,
    body_start: usize,
    body_end: usize,
    prop_joints: Vec<usize>, // role 0 swimming segments
    manip_joints: Vec<usize>, // role 1 manipulator appendages (pincers / whip-tail / shields)
    up_idx: [i32; MAX_MOTORS],
    dn_idx: [i32; MAX_MOTORS],
    prev_prop: [f64; MAX_MOTORS],
    prev_manip: [f64; 12],
    h_seg: Vec<f32>,
    msg: [f32; MAX_MOTORS * MSG_DIM],
    fuel: f64,
    throttle: f64,
    light: [f32; 2],
    mean_density: f64,
    has_manip: f32,
    // Live tactile contact sensors (reset each decision step!)
    touch_orb_imp: f64,
    touch_orb_fx: f64,
    touch_orb_fy: f64,
    touch_opp_imp: f64,
    touch_opp_fx: f64,
    touch_opp_fy: f64,
    touch_wall: f64,
    prev_atk_dist: f64,
    fuel_pickups: i32,
    limp_ticks: i32,
    orb_hits_cnt: i32,
    opp_hits_cnt: i32,
    light_sum: f64,
}

fn make_orb(x: f64, y: f64, vx: f64, vy: f64) -> Body {
    let m = 1.55;
    let r = ORB_R;
    let inertia = 0.5 * m * r * r;
    Body {
        is_circle: true, is_orb: true, role: 0,
        x, y, vx, vy, a: 0.0, w: 0.0,
        inv_m: 1.0 / m, inv_i: 1.0 / inertia,
        hw: r, hh: r, r, density: 1.0, bounce: 0.90, grip: 0.25,
        agent_id: -1,
        v_par: 0.0, v_perp: 0.0, flank: 0.0, chain_pos: 0.0, row_pos: 0.0, depth: 0.0,
    }
}

fn make_pads() -> [NutrientPad; NUM_PADS] {
    [
        NutrientPad { x: 195.0,       y: 145.0,       value: 0.65, respawn_dur: 9.0, cooldown: 0.0, r: 15.0 },
        NutrientPad { x: W - 195.0,   y: 145.0,       value: 0.65, respawn_dur: 9.0, cooldown: 0.0, r: 15.0 },
        NutrientPad { x: 195.0,       y: H - 145.0,   value: 0.65, respawn_dur: 9.0, cooldown: 0.0, r: 15.0 },
        NutrientPad { x: W - 195.0,   y: H - 145.0,   value: 0.65, respawn_dur: 9.0, cooldown: 0.0, r: 15.0 },
        NutrientPad { x: W * 0.5,     y: 118.0,       value: 0.40, respawn_dur: 6.0, cooldown: 0.0, r: 11.5 },
        NutrientPad { x: W * 0.5,     y: H - 118.0,   value: 0.40, respawn_dur: 6.0, cooldown: 0.0, r: 11.5 },
    ]
}

fn solve_joint_vel(j: &mut Joint, bodies: &mut [Body]) {
    let (ai, bi) = (j.a_idx, j.b_idx);
    let (pax, pay) = bodies[ai].to_world(j.ax, j.ay);
    let (pbx, pby) = bodies[bi].to_world(j.bx, j.by);
    let (rax, ray) = (pax - bodies[ai].x, pay - bodies[ai].y);
    let (rbx, rby) = (pbx - bodies[bi].x, pby - bodies[bi].y);
    let (inv_ma, inv_ia) = (bodies[ai].inv_m, bodies[ai].inv_i);
    let (inv_mb, inv_ib) = (bodies[bi].inv_m, bodies[bi].inv_i);

    let k11 = inv_ma + inv_mb + ray * ray * inv_ia + rby * rby * inv_ib;
    let k12 = -rax * ray * inv_ia - rbx * rby * inv_ib;
    let k22 = inv_ma + inv_mb + rax * rax * inv_ia + rbx * rbx * inv_ib;
    let det = k11 * k22 - k12 * k12;
    if det > 1e-12 {
        let vax = bodies[ai].vx - bodies[ai].w * ray;
        let vay = bodies[ai].vy + bodies[ai].w * rax;
        let vbx = bodies[bi].vx - bodies[bi].w * rby;
        let vby = bodies[bi].vy + bodies[bi].w * rbx;
        let ex = clamp((pbx - pax) * 0.08 / DT, -32.0, 32.0);
        let ey = clamp((pby - pay) * 0.08 / DT, -32.0, 32.0);
        let rx = -(vbx - vax + ex);
        let ry = -(vby - vay + ey);
        let jx = (k22 * rx - k12 * ry) / det;
        let jy = (-k12 * rx + k11 * ry) / det;
        bodies[ai].apply_impulse(-jx, -jy, rax, ray);
        bodies[bi].apply_impulse(jx, jy, rbx, rby);
    }

    let k_ang = inv_ia + inv_ib;
    if k_ang <= 0.0 { return; }
    let rel = wrap((bodies[bi].a - bodies[ai].a) - j.ref_angle);
    if j.jtype == 1 {
        let a_bias = clamp(0.08 * rel / DT, -1.6, 1.6);
        let j_ang = -((bodies[bi].w - bodies[ai].w) + a_bias) / k_ang;
        bodies[ai].w -= j_ang * inv_ia;
        bodies[bi].w += j_ang * inv_ib;
    } else if j.jtype == 2 {
        let u = clamp(j.input, -1.0, 1.0);
        let eff_torque = j.max_torque * j.power_scale;
        let eff_speed = j.max_speed * (0.45 + 0.55 * j.power_scale);
        if eff_torque > 0.0 {
            let max_imp = eff_torque * DT;
            let target_rel = 0.5 * (j.min_a + j.max_a) + 0.5 * (j.max_a - j.min_a) * u;
            let err = wrap(target_rel - rel);
            let target_w = clamp(err * 16.0, -eff_speed, eff_speed);
            let old = j.j_mot;
            j.j_mot = clamp(old + (target_w - (bodies[bi].w - bodies[ai].w)) / k_ang, -max_imp, max_imp);
            let dj = j.j_mot - old;
            bodies[ai].w -= dj * inv_ia;
            bodies[bi].w += dj * inv_ib;
        }
        if rel < j.min_a || rel > j.max_a {
            let err = if rel < j.min_a { rel - j.min_a } else { rel - j.max_a };
            let raw = -((bodies[bi].w - bodies[ai].w) + clamp(0.06 * err / DT, -1.0, 1.0)) / k_ang;
            let old = j.j_lim;
            j.j_lim = if rel < j.min_a { (old + raw).max(0.0) } else { (old + raw).min(0.0) };
            let dj = j.j_lim - old;
            bodies[ai].w -= dj * inv_ia;
            bodies[bi].w += dj * inv_ib;
        }
    }
}

fn solve_positions(bodies: &mut [Body], joints: &[Joint]) {
    for j in joints {
        let (ai, bi) = (j.a_idx, j.b_idx);
        let (pax, pay) = bodies[ai].to_world(j.ax, j.ay);
        let (pbx, pby) = bodies[bi].to_world(j.bx, j.by);
        let dx = clamp(pbx - pax, -6.0, 6.0) * 0.72;
        let dy = clamp(pby - pay, -6.0, 6.0) * 0.72;
        let (rax, ray) = (pax - bodies[ai].x, pay - bodies[ai].y);
        let (rbx, rby) = (pbx - bodies[bi].x, pby - bodies[bi].y);
        let (inv_ma, inv_ia) = (bodies[ai].inv_m, bodies[ai].inv_i);
        let (inv_mb, inv_ib) = (bodies[bi].inv_m, bodies[bi].inv_i);
        let k11 = inv_ma + inv_mb + ray * ray * inv_ia + rby * rby * inv_ib;
        let k12 = -rax * ray * inv_ia - rbx * rby * inv_ib;
        let k22 = inv_ma + inv_mb + rax * rax * inv_ia + rbx * rbx * inv_ib;
        let det = k11 * k22 - k12 * k12;
        if det > 1e-12 {
            let lx = (k22 * dx - k12 * dy) / det;
            let ly = (-k12 * dx + k11 * dy) / det;
            if inv_ma > 0.0 { bodies[ai].x += lx * inv_ma; bodies[ai].y += ly * inv_ma; bodies[ai].a = wrap(bodies[ai].a + (rax * ly - ray * lx) * inv_ia); }
            if inv_mb > 0.0 { bodies[bi].x -= lx * inv_mb; bodies[bi].y -= ly * inv_mb; bodies[bi].a = wrap(bodies[bi].a - (rbx * ly - rby * lx) * inv_ib); }
        }
        let k_ang = inv_ia + inv_ib;
        if k_ang > 0.0 {
            let rel = wrap((bodies[bi].a - bodies[ai].a) - j.ref_angle);
            if j.jtype == 1 {
                let c = clamp(rel, -0.25, 0.25) * 0.75 / k_ang;
                if inv_ia > 0.0 { bodies[ai].a = wrap(bodies[ai].a + c * inv_ia); }
                if inv_ib > 0.0 { bodies[bi].a = wrap(bodies[bi].a - c * inv_ib); }
            } else if rel < j.min_a || rel > j.max_a {
                let a_err = if rel < j.min_a { rel - j.min_a } else { rel - j.max_a };
                let c = clamp(a_err, -0.25, 0.25) * 0.65 / k_ang;
                if inv_ia > 0.0 { bodies[ai].a = wrap(bodies[ai].a + c * inv_ia); }
                if inv_ib > 0.0 { bodies[bi].a = wrap(bodies[bi].a - c * inv_ib); }
            }
        }
    }
}

fn apply_fluid_drag(b: &mut Body) {
    if b.is_orb {
        let sp = b.vx.hypot(b.vy);
        let drag = (0.22 + 0.0014 * sp) * DT;
        let k = (1.0 - drag).max(0.75);
        b.vx *= k; b.vy *= k; b.w *= 0.992;
        return;
    }
    if b.is_circle {
        let sp = b.vx.hypot(b.vy);
        let area = b.r / 14.0;
        let damp = ((0.42 * area + 0.0032 * area * sp) * b.inv_m * DT).min(0.45);
        b.vx *= 1.0 - damp; b.vy *= 1.0 - damp;
        b.w *= 1.0 - (1.5 * area * DT).min(0.35);
        let (sa, ca) = b.a.sin_cos();
        b.v_par = b.vx * ca + b.vy * sa;
        b.v_perp = -b.vx * sa + b.vy * ca;
        return;
    }
    let (sa, ca) = b.a.sin_cos();
    let (tx, ty) = (ca, sa);
    let (nx, ny) = (-sa, ca);
    let len = b.hw * 2.0;
    let thk = b.hh * 2.0;
    let area_par = thk / 20.0;
    let area_perp = len / 20.0;
    b.v_par = b.vx * tx + b.vy * ty;
    b.v_perp = b.vx * nx + b.vy * ny;

    let mut fx_tot = 0.0;
    let mut fy_tot = 0.0;
    let mut tau_tot = 0.0;
    for &off in &[-0.36 * len, 0.0, 0.36 * len] {
        let vxp = b.vx + b.w * off * nx;
        let vyp = b.vy + b.w * off * ny;
        let vp = vxp * tx + vyp * ty;
        let vn = vxp * nx + vyp * ny;
        let fp = -(0.18 * vp + 0.0018 * vp.abs() * vp) * area_par / 3.0;
        let fn_ = -(3.10 * vn + 0.056 * vn.abs() * vn) * area_perp / 3.0;
        fx_tot += fp * tx + fn_ * nx;
        fy_tot += fp * ty + fn_ * ny;
        tau_tot += off * fn_;
    }
    let dvx = fx_tot * b.inv_m * DT;
    let dvy = fy_tot * b.inv_m * DT;
    let max_dv = b.vx.hypot(b.vy) * 0.65 + 45.0;
    let mag = dvx.hypot(dvy);
    if mag > max_dv && mag > 1e-6 {
        let sc = max_dv / mag;
        b.vx += dvx * sc; b.vy += dvy * sc;
    } else {
        b.vx += dvx; b.vy += dvy;
    }
    let max_dw = b.w.abs() * 0.65 + 4.0;
    b.w += clamp(tau_tot * b.inv_i * DT, -max_dw, max_dw);
}

#[inline]
fn closest_on_rod(b: &Body, px: f64, py: f64) -> (f64, f64, f64) {
    if b.is_circle { return (b.x, b.y, b.r); }
    let (sa, ca) = b.a.sin_cos();
    let dx = px - b.x; let dy = py - b.y;
    let proj = clamp(dx * ca + dy * sa, -b.hw, b.hw);
    (b.x + proj * ca, b.y + proj * sa, b.hh + 1.5)
}

fn resolve_pair(bodies: &mut [Body], agents: &mut [AgentState], i: usize, j: usize) {
    let a_orb = bodies[i].is_orb;
    let b_orb = bodies[j].is_orb;
    let a_ag = bodies[i].agent_id;
    let b_ag = bodies[j].agent_id;
    let (cax, cay, _ra) = closest_on_rod(&bodies[i], bodies[j].x, bodies[j].y);
    let (cbx, cby, rb) = closest_on_rod(&bodies[j], cax, cay);
    let (cax, cay, ra) = closest_on_rod(&bodies[i], cbx, cby);

    let dx = cbx - cax; let dy = cby - cay;
    let rsum = ra + rb;
    let d2 = dx * dx + dy * dy;
    if d2 >= rsum * rsum { return; }
    let d = d2.sqrt();
    let (nx, ny) = if d > 1e-6 { (dx / d, dy / d) } else { (1.0, 0.0) };
    let pen = rsum - d;
    let inv_ma = bodies[i].inv_m; let inv_mb = bodies[j].inv_m;
    let inv_ia = bodies[i].inv_i; let inv_ib = bodies[j].inv_i;
    let msum = inv_ma + inv_mb;
    if msum <= 0.0 { return; }

    let corr = (pen - 0.22).max(0.0) * 0.70 / msum;
    bodies[i].x -= nx * corr * inv_ma; bodies[i].y -= ny * corr * inv_ma;
    bodies[j].x += nx * corr * inv_mb; bodies[j].y += ny * corr * inv_mb;

    let cx = cax + nx * ra;
    let cy = cay + ny * ra;
    let (rax, ray) = (cx - bodies[i].x, cy - bodies[i].y);
    let (rbx, rby) = (cbx - nx * rb - bodies[j].x, cby - ny * rb - bodies[j].y);
    let vax = bodies[i].vx - bodies[i].w * ray; let vay = bodies[i].vy + bodies[i].w * rax;
    let vbx = bodies[j].vx - bodies[j].w * rby; let vby = bodies[j].vy + bodies[j].w * rbx;
    let rvx = vbx - vax; let rvy = vby - vay;
    let vn = rvx * nx + rvy * ny;
    if vn >= 0.0 { return; }

    // Per-part bounce & grip! (Grippy low-bounce pincers cradle; bouncy dense whip-tails launch rockets!)
    let e = if a_orb {
        bodies[j].bounce
    } else if b_orb {
        bodies[i].bounce
    } else {
        0.5 * (bodies[i].bounce + bodies[j].bounce)
    };
    let rn_a = rax * ny - ray * nx; let rn_b = rbx * ny - rby * nx;
    let kn = msum + rn_a * rn_a * inv_ia + rn_b * rn_b * inv_ib;
    let jn = -(1.0 + e) * vn / kn;

    // Tangential contact friction (grip!) so pincers/cradles can physically carry & steer the orb or shove rivals!
    let (tx, ty) = (-ny, nx);
    let vt = rvx * tx + rvy * ty;
    let rt_a = rax * ty - ray * tx; let rt_b = rbx * ty - rby * tx;
    let kt = msum + rt_a * rt_a * inv_ia + rt_b * rt_b * inv_ib;
    let mu = bodies[i].grip.max(bodies[j].grip);
    let jt = clamp(-vt / kt, -jn * mu, jn * mu);

    let jx = jn * nx + jt * tx;
    let jy = jn * ny + jt * ty;
    bodies[i].apply_impulse(-jx, -jy, rax, ray);
    bodies[j].apply_impulse(jx, jy, rbx, rby);

    // Record live tactile touch sensors on the agents!
    let imp = jn.abs();
    if a_orb && b_ag >= 0 {
        let ag = &mut agents[b_ag as usize];
        ag.touch_orb_imp += imp;
        ag.touch_orb_fx += cx - bodies[ag.core_idx].x;
        ag.touch_orb_fy += cy - bodies[ag.core_idx].y;
    } else if b_orb && a_ag >= 0 {
        let ag = &mut agents[a_ag as usize];
        ag.touch_orb_imp += imp;
        ag.touch_orb_fx += cx - bodies[ag.core_idx].x;
        ag.touch_orb_fy += cy - bodies[ag.core_idx].y;
    } else if a_ag >= 0 && b_ag >= 0 && a_ag != b_ag {
        let ta = agents[a_ag as usize].team;
        let tb = agents[b_ag as usize].team;
        if ta != tb {
            let ca_x = bodies[agents[a_ag as usize].core_idx].x;
            let ca_y = bodies[agents[a_ag as usize].core_idx].y;
            let cb_x = bodies[agents[b_ag as usize].core_idx].x;
            let cb_y = bodies[agents[b_ag as usize].core_idx].y;
            agents[a_ag as usize].touch_opp_imp += imp;
            agents[a_ag as usize].touch_opp_fx += cx - ca_x;
            agents[a_ag as usize].touch_opp_fy += cy - ca_y;
            agents[b_ag as usize].touch_opp_imp += imp;
            agents[b_ag as usize].touch_opp_fx += cx - cb_x;
            agents[b_ag as usize].touch_opp_fy += cy - cb_y;
        }
    }
}

pub struct TeamFluidEnv {
    pub(crate) n_per_team: usize,
    pub(crate) n_agents: usize,
    pub(crate) mode: i32,
    pub(crate) mercy_goals: i32,
    pub(crate) team_protocol: [u8; 2],
    pub(crate) has_orb: bool,
    pub(crate) has_pads: bool,
    pub(crate) t: f64,
    pub(crate) max_t: f64,
    pub(crate) done: bool,
    pub(crate) last_win: i32,
    pub(crate) score: [i32; 2],
    pub(crate) rng: Rng64,
    pub(crate) bodies: Vec<Body>,
    pub(crate) joints: Vec<Joint>,
    pub(crate) agents: Vec<AgentState>,
    pub(crate) orb_idx: usize,
    pub(crate) last_orb_x: f64,
    pub(crate) last_orb_y: f64,
    pub(crate) last_phi: f64,
    pub(crate) pads: [NutrientPad; NUM_PADS],
    pub(crate) step_cnt: i32,
    // Episode-cumulative stats (NEVER wiped on mid-match kickoffs!)
    pub(crate) ep_fuel_pickups: i32,
    pub(crate) ep_limp_ticks: i32,
    pub(crate) ep_orb_hits: i32,
    pub(crate) ep_opp_hits: i32,
    pub(crate) ep_light_sum: f64,
    pub(crate) ep_wall_stuck: [i32; 2],
    pub(crate) ep_shots_on_target: [i32; 2],
    pub(crate) last_shot_step: [i32; 2],
    pub(crate) ep_spacing_sum: [f64; 2],
    pub(crate) ep_role_depth_sum: [f64; 2],
    pub(crate) ep_pass_chains: [i32; 2],
    pub(crate) last_orb_touch_ag: i32,
    pub(crate) last_orb_touch_team: i32,
    pub(crate) last_orb_touch_step: i32,
    pub(crate) ep_orb_adv_ticks: [i32; 2],
    // Mode-0 Stage-1 agility drill state
    pub(crate) s1_cmd: [f64; 4],
    pub(crate) s1_cmd_timer: f64,
    pub(crate) s1_wall_drill: bool,
    pub(crate) s1_prev_wall_d: f64,
}

impl TeamFluidEnv {
    pub(crate) fn new(n_per_team: usize) -> Self {
        Self::new_with_mode(n_per_team, MODE_MATCH_2V2, PROTO_V2, PROTO_V2)
    }

    pub(crate) fn new_with_mode(n_per_team: usize, mode: i32, blue_proto: u8, red_proto: u8) -> Self {
        let n_agents = match mode {
            MODE_S1_AGILITY | MODE_DRILL_1V0 => 1,
            MODE_DUEL_1V1 => 2,
            _ => n_per_team * 2,
        };
        let eff_npt = match mode {
            MODE_S1_AGILITY | MODE_DRILL_1V0 | MODE_DUEL_1V1 => 1,
            _ => n_per_team,
        };
        Self {
            n_per_team: eff_npt,
            n_agents,
            mode,
            mercy_goals: mode_mercy(mode),
            team_protocol: [blue_proto, red_proto],
            has_orb: mode != MODE_S1_AGILITY,
            has_pads: mode != MODE_S1_AGILITY,
            t: 0.0,
            max_t: mode_max_t(mode),
            done: false,
            last_win: -1,
            score: [0, 0],
            rng: Rng64::new(1),
            bodies: Vec::with_capacity(280),
            joints: Vec::with_capacity(280),
            agents: Vec::with_capacity(MAX_AGENTS),
            orb_idx: 0,
            last_orb_x: W * 0.5,
            last_orb_y: H * 0.5,
            last_phi: 0.0,
            pads: make_pads(),
            step_cnt: 0,
            ep_fuel_pickups: 0,
            ep_limp_ticks: 0,
            ep_orb_hits: 0,
            ep_opp_hits: 0,
            ep_light_sum: 0.0,
            ep_wall_stuck: [0, 0],
            ep_shots_on_target: [0, 0],
            last_shot_step: [-100, -100],
            ep_spacing_sum: [0.0, 0.0],
            ep_role_depth_sum: [0.0, 0.0],
            ep_pass_chains: [0, 0],
            last_orb_touch_ag: -1,
            last_orb_touch_team: -1,
            last_orb_touch_step: -100,
            ep_orb_adv_ticks: [0, 0],
            s1_cmd: [1.0, 0.0, 0.0, 1.0],
            s1_cmd_timer: 2.5,
            s1_wall_drill: false,
            s1_prev_wall_d: 200.0,
        }
    }

    fn spawn_agent(&mut self, def: &[CSegDef], bot_id: usize, team: usize, slot: usize, ag_idx: usize, sx: f64, sy: f64, heading: f64, seg_h: usize) {
        let base_idx = self.bodies.len();
        let mut prop_joints = Vec::with_capacity(MAX_MOTORS);
        let mut manip_joints = Vec::with_capacity(12);
        let mut up_idx = [-1i32; MAX_MOTORS];
        let mut dn_idx = [-1i32; MAX_MOTORS];
        let mut dens_sum = 0.0;

        for d in def {
            let is_circle = d.shape == 0;
            let dens = (d.density as f64).max(0.5);
            dens_sum += dens;
            let (m, hw, hh, r, inertia) = if is_circle {
                let r = (d.r as f64).max(6.0);
                let m = (PI * r * r * 0.0055 * dens).max(1.2);
                (m, r, r, r, (0.5 * m * r * r).max(35.0))
            } else {
                let w = (d.w as f64).max(6.0);
                let h = (d.h as f64).max(2.0);
                let m = (w * h * 0.0075 * dens).max(0.32);
                (m, w * 0.5, h * 0.5, 0.0, (m * (w * w + h * h) / 12.0).max(12.0))
            };
            let mut b = Body {
                is_circle, is_orb: false, role: d.role,
                x: sx, y: sy, vx: 0.0, vy: 0.0, a: wrap(heading), w: 0.0,
                inv_m: 1.0 / m, inv_i: 1.0 / inertia,
                hw, hh, r,
                density: dens,
                bounce: clamp(d.bounce as f64, 0.05, 1.25),
                grip: clamp(d.grip as f64, 0.05, 0.95),
                agent_id: ag_idx as i32,
                v_par: 0.0, v_perp: 0.0,
                flank: d.flank as f64, chain_pos: d.chain_pos as f64, row_pos: d.row_pos as f64, depth: d.depth as f64,
            };
            let my_idx = self.bodies.len();
            if d.parent_idx >= 0 {
                let p_idx = base_idx + (d.parent_idx as usize);
                let rel_a = (d.angle_deg as f64) * PI / 180.0;
                b.a = wrap(self.bodies[p_idx].a + rel_a);
                let (wax, way) = self.bodies[p_idx].to_world(d.ax as f64, d.ay as f64);
                let (sb, cb) = b.a.sin_cos();
                b.x = wax - ((d.bx as f64) * cb - (d.by as f64) * sb);
                b.y = way - ((d.bx as f64) * sb + (d.by as f64) * cb);
                let j_idx = self.joints.len();
                self.joints.push(Joint {
                    jtype: d.jtype, role: d.role, a_idx: p_idx, b_idx: my_idx,
                    ax: d.ax as f64, ay: d.ay as f64, bx: d.bx as f64, by: d.by as f64,
                    ref_angle: rel_a,
                    min_a: (d.min_deg as f64) * PI / 180.0,
                    max_a: (d.max_deg as f64) * PI / 180.0,
                    max_torque: (d.torque as f64) * 125000.0,
                    max_speed: (d.speed as f64) * 9.5,
                    input: 0.0, power_scale: 1.0, j_mot: 0.0, j_lim: 0.0,
                });
                if d.jtype == 2 {
                    if d.role == 1 && manip_joints.len() < 12 {
                        manip_joints.push(j_idx);
                    } else if d.role == 0 && prop_joints.len() < MAX_MOTORS {
                        let mi = prop_joints.len();
                        up_idx[mi] = d.up_mi;
                        dn_idx[mi] = d.dn_mi;
                        prop_joints.push(j_idx);
                    }
                }
            }
            self.bodies.push(b);
        }
        let body_end = self.bodies.len();
        let mean_density = dens_sum / (def.len().max(1) as f64);
        let has_manip = if manip_joints.is_empty() { 0.0 } else { 1.0 };
        self.agents.push(AgentState {
            bot_id, team, slot, core_idx: base_idx, body_start: base_idx, body_end,
            prop_joints, manip_joints, up_idx, dn_idx,
            prev_prop: [0.0; MAX_MOTORS],
            prev_manip: [0.0; 12],
            h_seg: vec![0.0f32; MAX_MOTORS * seg_h],
            msg: [0.0f32; MAX_MOTORS * MSG_DIM],
            fuel: 0.85, throttle: 1.0, light: [0.0, 0.0],
            mean_density, has_manip,
            touch_orb_imp: 0.0, touch_orb_fx: 0.0, touch_orb_fy: 0.0,
            touch_opp_imp: 0.0, touch_opp_fx: 0.0, touch_opp_fy: 0.0,
            touch_wall: 0.0,
            prev_atk_dist: 300.0,
            fuel_pickups: 0, limp_ticks: 0, orb_hits_cnt: 0, opp_hits_cnt: 0, light_sum: 0.0,
        });
    }

    fn reset_kickoff(&mut self, builds: &[Vec<CSegDef>], bot_ids: &[usize], seg_h: usize) {
        self.bodies.clear();
        self.joints.clear();
        self.agents.clear();
        self.pads = make_pads();

        let npt = self.n_per_team;
        for team in 0..2 {
            for slot in 0..npt {
                let ag_idx = team * npt + slot;
                let frac = if npt == 1 { 0.0 } else { (slot as f64) / ((npt - 1) as f64) - 0.5 };
                // Role formation: slot 0 = forward striker, slot 1 = support/wing, slot 2 = sweeper!
                let x_off = if npt == 3 {
                    match slot { 0 => 475.0, 1 => 365.0, _ => 255.0 }
                } else if npt == 2 {
                    if slot == 0 { 455.0 } else { 290.0 }
                } else {
                    if slot == npt / 2 { 450.0 } else { 300.0 }
                };
                let sx = if team == 0 { x_off } else { W - x_off } + self.rng.range(-18.0, 18.0);
                let sy = H * 0.5 + frac * (H * 0.44) + self.rng.range(-22.0, 22.0);
                let hd = if team == 0 { self.rng.range(-0.30, 0.30) } else { wrap(PI + self.rng.range(-0.30, 0.30)) };
                let bid = bot_ids[ag_idx];
                self.spawn_agent(&builds[bid], bid, team, slot, ag_idx, sx, sy, hd, seg_h);
            }
        }
        self.orb_idx = self.bodies.len();
        self.bodies.push(make_orb(
            W * 0.5 + self.rng.range(-25.0, 25.0),
            H * 0.5 + self.rng.range(-70.0, 70.0),
            self.rng.range(-18.0, 18.0),
            self.rng.range(-18.0, 18.0),
        ));
        self.last_orb_x = self.bodies[self.orb_idx].x;
        self.last_orb_y = self.bodies[self.orb_idx].y;
        let ox = self.bodies[self.orb_idx].x;
        let oy = self.bodies[self.orb_idx].y;
        for ag in &mut self.agents {
            let c = &self.bodies[ag.core_idx];
            ag.prev_atk_dist = (ox - c.x).hypot(oy - c.y);
        }
    }

    pub fn reset(&mut self, builds: &[Vec<CSegDef>], bot_ids: &[usize], n_per_team: usize, seed: u64, seg_h: usize) {
        self.n_per_team = n_per_team;
        self.n_agents = n_per_team * 2;
        self.mode = MODE_MATCH_2V2;
        self.has_orb = true;
        self.has_pads = true;
        self.t = 0.0;
        self.max_t = 45.0;
        self.done = false;
        self.last_win = -1;
        self.score = [0, 0];
        self.step_cnt = 0;
        self.reset_ep_stats();
        self.rng = Rng64::new(seed);
        self.reset_kickoff(builds, bot_ids, seg_h);
    }

    fn step_sub(&mut self) {
        for b in &mut self.bodies { apply_fluid_drag(b); }
        for j in &mut self.joints { j.j_mot = 0.0; j.j_lim = 0.0; }
        for _ in 0..ITER {
            for ji in 0..self.joints.len() { solve_joint_vel(&mut self.joints[ji], &mut self.bodies); }
        }

        let g_top = H * 0.5 - GOAL_HALF_H;
        let g_bot = H * 0.5 + GOAL_HALF_H;
        const INV_SQ2: f64 = 0.7071067811865476;
        for b in &mut self.bodies {
            let sp = b.vx.hypot(b.vy);
            let cap = if b.is_orb { 740.0 } else { 420.0 };
            if sp > cap { let sc = cap / sp; b.vx *= sc; b.vy *= sc; }
            b.w = clamp(b.w, -22.0, 22.0);
            b.x += b.vx * DT; b.y += b.vy * DT; b.a = wrap(b.a + b.w * DT);

            let rad = if b.is_circle { b.r } else { b.hh + 2.0 };
            let in_goal_y = b.is_orb && b.y > g_top + rad * 0.5 && b.y < g_bot - rad * 0.5;
            let mut hit_w = false;
            if !in_goal_y {
                if b.x < MARGIN + rad { b.x = MARGIN + rad; if b.vx < 0.0 { b.vx *= -0.78; } hit_w = true; }
                if b.x > W - MARGIN - rad { b.x = W - MARGIN - rad; if b.vx > 0.0 { b.vx *= -0.78; } hit_w = true; }
            }
            if b.y < MARGIN + rad { b.y = MARGIN + rad; if b.vy < 0.0 { b.vy *= -0.78; } hit_w = true; }
            if b.y > H - MARGIN - rad { b.y = H - MARGIN - rad; if b.vy > 0.0 { b.vy *= -0.78; } hit_w = true; }

            let th = BEVEL + rad * 1.41421356;
            let corners = [
                ((b.x - MARGIN) + (b.y - MARGIN),  INV_SQ2,  INV_SQ2),
                ((W - MARGIN - b.x) + (b.y - MARGIN), -INV_SQ2,  INV_SQ2),
                ((b.x - MARGIN) + (H - MARGIN - b.y),  INV_SQ2, -INV_SQ2),
                ((W - MARGIN - b.x) + (H - MARGIN - b.y), -INV_SQ2, -INV_SQ2),
            ];
            for (u, nx, ny) in corners {
                if u < th {
                    let push = (th - u) * INV_SQ2;
                    b.x += nx * push; b.y += ny * push;
                    let vn = b.vx * nx + b.vy * ny;
                    if vn < 0.0 {
                        b.vx -= 1.78 * vn * nx;
                        b.vy -= 1.78 * vn * ny;
                    }
                    hit_w = true;
                }
            }
            if hit_w && b.agent_id >= 0 {
                self.agents[b.agent_id as usize].touch_wall = 1.0;
            }
        }

        // Broad-phase collisions with tactile touch recording!
        let (ox, oy) = if self.has_orb {
            (self.bodies[self.orb_idx].x, self.bodies[self.orb_idx].y)
        } else {
            (0.0, 0.0)
        };
        let n_ag = self.agents.len();
        let mut ag_pos = [(0.0f64, 0.0f64); MAX_AGENTS];
        for ai in 0..n_ag {
            let c = &self.bodies[self.agents[ai].core_idx];
            ag_pos[ai] = (c.x, c.y);
            if self.has_orb && (c.x - ox).hypot(c.y - oy) < 150.0 {
                let s = self.agents[ai].body_start;
                let e = self.agents[ai].body_end;
                for bi in s..e {
                    resolve_pair(&mut self.bodies, &mut self.agents, bi, self.orb_idx);
                }
            }
        }
        for a in 0..n_ag {
            for b in (a + 1)..n_ag {
                let d2 = (ag_pos[a].0 - ag_pos[b].0).powi(2) + (ag_pos[a].1 - ag_pos[b].1).powi(2);
                if d2 < 185.0 * 185.0 {
                    let sa = self.agents[a].body_start; let ea = self.agents[a].body_end;
                    let sb = self.agents[b].body_start; let eb = self.agents[b].body_end;
                    for i in sa..ea {
                        for j in sb..eb {
                            resolve_pair(&mut self.bodies, &mut self.agents, i, j);
                        }
                    }
                }
            }
        }
        for _ in 0..POS_ITER { solve_positions(&mut self.bodies, &self.joints); }
    }

    pub fn fill_cortex_obs(&self, out: &mut [f32]) {
        for x in out.iter_mut() { *x = 0.0; }
        let n_ag = self.agents.len();
        for ai in 0..n_ag {
            let base = ai * CORTEX_OBS_DIM;
            self.fill_cortex_obs_agent_v2(ai, &mut out[base..base + CORTEX_OBS_DIM]);
        }
    }

    pub(crate) fn fill_cortex_obs_agent_v2(&self, ai: usize, out: &mut [f32]) {
        for x in out.iter_mut() { *x = 0.0; }
        let n_ag = self.agents.len();
        {
            let me = &self.agents[ai];
            let mc = &self.bodies[me.core_idx];
            let (sa, ca) = mc.a.sin_cos();
            let base = 0usize;

            let to_ego = |wx: f64, wy: f64| -> (f64, f64) {
                let dx = wx - mc.x; let dy = wy - mc.y;
                (dx * ca + dy * sa, -dx * sa + dy * ca)
            };

            // 0..9: Self kinematics + fuel + limp-home + role slot one-hot (0,1,2) + has_manip
            out[base]     = clamp((mc.vx * ca + mc.vy * sa) / 180.0, -2.0, 2.0) as f32;
            out[base + 1] = clamp((-mc.vx * sa + mc.vy * ca) / 180.0, -2.0, 2.0) as f32;
            out[base + 2] = clamp(mc.w / 6.0, -2.0, 2.0) as f32;
            out[base + 3] = me.fuel as f32;
            out[base + 4] = if me.fuel < 0.15 { 1.0 } else { 0.0 };
            out[base + 5] = if me.slot == 0 { 1.0 } else { 0.0 };
            out[base + 6] = if me.slot == 1 { 1.0 } else { 0.0 };
            out[base + 7] = if me.slot >= 2 { 1.0 } else { 0.0 };
            out[base + 8] = me.has_manip;

            // 9..15: LIVE TACTILE TOUCH SENSORS (orb contact pos, opponent body-check, wall)
            let orb_t = clamp(me.touch_orb_imp / 120.0, 0.0, 1.5);
            let ot_fwd = (me.touch_orb_fx * ca + me.touch_orb_fy * sa) / 45.0;
            let ot_lat = (-me.touch_orb_fx * sa + me.touch_orb_fy * ca) / 45.0;
            let opp_t = clamp(me.touch_opp_imp / 140.0, 0.0, 1.5);
            let op_lat = (-me.touch_opp_fx * sa + me.touch_opp_fy * ca) / 45.0;
            out[base + 9]  = orb_t as f32;
            out[base + 10] = clamp(ot_fwd, -1.5, 1.5) as f32;
            out[base + 11] = clamp(ot_lat, -1.5, 1.5) as f32;
            out[base + 12] = opp_t as f32;
            out[base + 13] = clamp(op_lat, -1.5, 1.5) as f32;
            out[base + 14] = me.touch_wall as f32;

            // 15..22: FULL-FIELD ORB + ATTACKING POCKET (always visible across entire dish!)
            let opp_gx = if me.team == 0 { W - MARGIN } else { MARGIN };
            let own_gx = if me.team == 0 { MARGIN } else { W - MARGIN };
            if self.has_orb && self.orb_idx < self.bodies.len() {
                let ob = &self.bodies[self.orb_idx];
                let (of, ol) = to_ego(ob.x, ob.y);
                let ovf = ob.vx * ca + ob.vy * sa;
                let ovl = -ob.vx * sa + ob.vy * ca;
                let tgx = opp_gx - ob.x; let tgy = H * 0.5 - ob.y;
                let tgl = tgx.hypot(tgy).max(1.0);
                let atk_x = clamp(ob.x - (tgx / tgl) * 38.0, MARGIN + 30.0, W - MARGIN - 30.0);
                let atk_y = clamp(ob.y - (tgy / tgl) * 38.0, MARGIN + 30.0, H - MARGIN - 30.0);
                let (af, al) = to_ego(atk_x, atk_y);
                out[base + 15] = 1.0; // full-field orb always visible
                out[base + 16] = clamp(of / 360.0, -3.5, 3.5) as f32;
                out[base + 17] = clamp(ol / 360.0, -3.5, 3.5) as f32;
                out[base + 18] = clamp(ovf / 260.0, -2.5, 2.5) as f32;
                out[base + 19] = clamp(ovl / 260.0, -2.5, 2.5) as f32;
                out[base + 20] = clamp(af / 360.0, -3.5, 3.5) as f32;
                out[base + 21] = clamp(al / 360.0, -3.5, 3.5) as f32;
            }

            // 22..26: Goals (always known!)
            let (gf, gl) = to_ego(opp_gx, H * 0.5);
            let (df, dl) = to_ego(own_gx, H * 0.5);
            out[base + 22] = clamp(gf / 600.0, -2.5, 2.5) as f32;
            out[base + 23] = clamp(gl / 600.0, -2.5, 2.5) as f32;
            out[base + 24] = clamp(df / 600.0, -2.5, 2.5) as f32;
            out[base + 25] = clamp(dl / 600.0, -2.5, 2.5) as f32;

            // 26..30: Nearest ACTIVE nutrient fuel pad anywhere on the dish (full-field!)
            let mut best_pi: Option<usize> = None;
            let mut best_pd = 1e9_f64;
            for (pi, pad) in self.pads.iter().enumerate() {
                if pad.cooldown > 0.0 { continue; }
                let d = (pad.x - mc.x).hypot(pad.y - mc.y);
                if d < best_pd { best_pd = d; best_pi = Some(pi); }
            }
            if let Some(pi) = best_pi {
                let pad = &self.pads[pi];
                let (pf, pl) = to_ego(pad.x, pad.y);
                out[base + 26] = clamp(pf / 400.0, -3.2, 3.2) as f32;
                out[base + 27] = clamp(pl / 400.0, -3.2, 3.2) as f32;
                out[base + 28] = clamp(best_pd / 600.0, 0.0, 2.5) as f32;
                out[base + 29] = pad.value as f32;
            }

            // 30..47: Full-field teammates & opponents (always visible across the entire dish!)
            // In 2v2 (n_per_team == 2): 30..36 = teammate, 36..42 = 2nd opponent, 42..47 = nearest opponent -> 100% of all 4 players!
            let mut mates: [(f64, usize); MAX_AGENTS] = [(1e9, 0); MAX_AGENTS];
            let mut opps: [(f64, usize); MAX_AGENTS] = [(1e9, 0); MAX_AGENTS];
            let mut nm = 0;
            let mut no = 0;
            for oi in 0..n_ag {
                if oi == ai { continue; }
                let oc = &self.bodies[self.agents[oi].core_idx];
                let d = (oc.x - mc.x).hypot(oc.y - mc.y);
                if self.agents[oi].team == me.team {
                    mates[nm] = (d, oi); nm += 1;
                } else {
                    opps[no] = (d, oi); no += 1;
                }
            }
            mates[..nm].sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            opps[..no].sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

            for slot in 0..2 {
                let pick = if slot < nm {
                    Some(mates[slot])
                } else if self.n_per_team <= 2 && slot == 1 && no >= 2 {
                    Some(opps[1]) // In 2v2, expose 2nd opponent so all 4 players are fully sensed!
                } else {
                    None
                };
                if let Some((d, oi)) = pick {
                    let oc = &self.bodies[self.agents[oi].core_idx];
                    let (mf, ml) = to_ego(oc.x, oc.y);
                    let dl = mf.hypot(ml).max(1.0);
                    let off = base + 30 + slot * 6;
                    out[off]     = 1.0;
                    out[off + 1] = (mf / dl) as f32;
                    out[off + 2] = (ml / dl) as f32;
                    out[off + 3] = clamp(d / 600.0, 0.0, 2.4) as f32;
                    out[off + 4] = self.agents[oi].light[0];
                    out[off + 5] = self.agents[oi].light[1];
                }
            }

            // 42..47: Nearest opponent (always visible!)
            if no > 0 {
                let (best_opp_d, oi) = opps[0];
                let oc = &self.bodies[self.agents[oi].core_idx];
                let (ef, el) = to_ego(oc.x, oc.y);
                let dl = ef.hypot(el).max(1.0);
                out[base + 42] = 1.0;
                out[base + 43] = (ef / dl) as f32;
                out[base + 44] = (el / dl) as f32;
                out[base + 45] = clamp(best_opp_d / 600.0, 0.0, 2.4) as f32;
                out[base + 46] = self.agents[oi].light[0];
            }

            // 47: Wall proximity
            let wd = (mc.x - MARGIN).min(W - MARGIN - mc.x).min(mc.y - MARGIN).min(H - MARGIN - mc.y);
            out[base + 47] = clamp(1.0 - wd / 95.0, 0.0, 1.0) as f32;
        }
    }

    /// Omniscient Bird's-Eye Team Coach State (68 floats) — used ONLY by the centralized critic during training!
    pub fn fill_global_state(&self, team_perspective: usize, out: &mut [f32]) {
        for x in out.iter_mut() { *x = 0.0; }
        let sg = if team_perspective == 0 { 1.0 } else { -1.0 };
        let ob = &self.bodies[self.orb_idx];
        out[0] = (((ob.x - W * 0.5) / (W * 0.5)) * sg) as f32;
        out[1] = ((ob.y - H * 0.5) / (H * 0.5)) as f32;
        out[2] = clamp((ob.vx * sg) / 350.0, -2.0, 2.0) as f32;
        out[3] = clamp(ob.vy / 350.0, -2.0, 2.0) as f32;

        // First 3 slots = allies, next 3 slots = opponents (up to 6 agents in global state!)
        let mut idx = 4;
        for pass in 0..2 {
            let want_team = if pass == 0 { team_perspective } else { 1 - team_perspective };
            let mut cnt = 0;
            for ag in &self.agents {
                if ag.team != want_team || cnt >= 3 { continue; }
                let c = &self.bodies[ag.core_idx];
                out[idx]     = (((c.x - W * 0.5) / (W * 0.5)) * sg) as f32;
                out[idx + 1] = ((c.y - H * 0.5) / (H * 0.5)) as f32;
                out[idx + 2] = clamp((c.vx * sg) / 220.0, -2.0, 2.0) as f32;
                out[idx + 3] = clamp(c.vy / 220.0, -2.0, 2.0) as f32;
                out[idx + 4] = ag.fuel as f32;
                out[idx + 5] = ag.light[0];
                out[idx + 6] = ag.light[1];
                out[idx + 7] = clamp(ag.touch_orb_imp / 100.0, 0.0, 1.5) as f32;
                out[idx + 8] = clamp(ag.touch_opp_imp / 120.0, 0.0, 1.5) as f32;
                idx += 9;
                cnt += 1;
            }
            idx = 4 + (pass + 1) * 27;
        }
        // 58..64: 6 nutrient pad availability flags
        for (pi, pad) in self.pads.iter().enumerate() {
            out[58 + pi] = if pad.cooldown <= 0.0 { 1.0 } else { 0.0 };
        }
        // 64..68: Score diff & match time
        out[64] = clamp(((self.score[team_perspective] - self.score[1 - team_perspective]) as f64) / 3.0, -2.0, 2.0) as f32;
        out[65] = (self.t / self.max_t) as f32;
    }

    pub(crate) fn step_decision(
        &mut self,
        builds: &[Vec<CSegDef>],
        brains: &[LocalBrainWeights],
        cortex_act: &[f32],
        shaping_w: f64,
        out_rew: &mut [f32],
    ) -> (bool, i32) {
        if self.done { return (true, -1); }
        let n_ag = self.agents.len();
        let seg_h = brains[0].h;
        let mut bot_ids = [0usize; MAX_AGENTS];
        for ai in 0..n_ag { bot_ids[ai] = self.agents[ai].bot_id; }

        let decision_dt = (DECIDE_EVERY as f64) / HZ;
        let mut seg_obs = [0.0f32; MAX_MOTORS * SEG_OBS_DIM];
        let mut motor_act = [0.0f32; MAX_MOTORS];

        // 1) Translate HeadCortex 8-float output -> propulsor segments (role 0) + direct manipulators (role 1)!
        for ai in 0..n_ag {
            let ab = ai * CORTEX_ACT_DIM;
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

            // Limp-home mode: full power above 15% fuel, smooth ramp to 30% floor at 0%!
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
            let nm = self.agents[ai].prop_joints.len().min(MAX_MOTORS);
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
                seg_obs[base]     = clamp((sym * rel_a) / PI, -1.0, 1.0) as f32;
                seg_obs[base + 1] = clamp((sym * rel_w) / 10.0, -1.5, 1.5) as f32;
                seg_obs[base + 2] = self.agents[ai].prev_prop[mi] as f32;
                seg_obs[base + 3] = clamp(b.v_par / 220.0, -2.0, 2.0) as f32;
                seg_obs[base + 4] = clamp((sym * b.v_perp) / 220.0, -2.0, 2.0) as f32;
                seg_obs[base + 5] = ((b.hw * 2.0) / 22.0) as f32;
                seg_obs[base + 6] = b.flank.abs() as f32;
                seg_obs[base + 7] = b.chain_pos as f32;
                seg_obs[base + 8] = b.row_pos as f32;
                seg_obs[base + 9] = b.depth as f32;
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
            let ag = &mut self.agents[ai];
            let req_h = MAX_MOTORS * brains[bid].h;
            if ag.h_seg.len() != req_h {
                ag.h_seg = vec![0.0; req_h];
                ag.msg.fill(0.0);
            }
            brains[bid].step(
                nm, &seg_obs, &up_idx, &dn_idx,
                &mut ag.h_seg, &mut ag.msg, &mut motor_act,
            );

            // Apply propulsor outputs + subtle unfrozen Head->Limb body-whip/flare override!
            let mut act_mag = 0.0;
            let has_m = self.agents[ai].has_manip > 0.5;
            for mi in 0..nm {
                let jidx = self.agents[ai].prop_joints[mi];
                let b_flank = self.bodies[self.joints[jidx].b_idx].flank;
                let sym = if b_flank < 0.0 { -1.0 } else { 1.0 };
                let override_u = if !has_m {
                    // For pure swimmers (Serpent/Paramecium/Flatworm/Jellyfish), allow HeadCortex to whip/flare body!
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

            // Apply DIRECT HeadCortex control to Manipulator Appendages (Mantis pincers, Thresher whip-tail, Bulwark shields!)
            let n_man = self.agents[ai].manip_joints.len();
            let mut manip_effort = 0.0;
            for ki in 0..n_man {
                let jidx = self.agents[ai].manip_joints[ki];
                let b = &self.bodies[self.joints[jidx].b_idx];
                let cmd = if b.flank < 0.0 {
                    // Left pincer / left bumper-shield: base = limb_a, tip = limb_c
                    if b.depth < 0.5 { -limb_a } else { -limb_c }
                } else if b.flank > 0.0 {
                    // Right pincer / right bumper-shield: base = limb_b, tip = limb_c
                    if b.depth < 0.5 { limb_b } else { limb_c }
                } else {
                    // Central whip-tail (Thresher!): base half = limb_a, tip half = limb_b + whip snap limb_c
                    if b.chain_pos <= 0.55 { limb_a } else { clamp(limb_b + 0.45 * limb_c, -1.0, 1.0) }
                };
                let prev = self.agents[ai].prev_manip[ki];
                let tgt = prev + 0.75 * (cmd - prev);
                self.agents[ai].prev_manip[ki] = tgt;
                manip_effort += (tgt - prev).abs() * b.density;
                self.joints[jidx].input = tgt;
                self.joints[jidx].power_scale = fuel_power; // Full crisp strike power unless fuel-starved!
            }

            let mean_prop = if nm > 0 { act_mag / (nm as f64) } else { 0.0 };
            let dens_factor = 0.85 + 0.15 * self.agents[ai].mean_density;
            let burn = (0.008 + 0.048 * mean_prop * throttle * dens_factor + 0.012 * manip_effort) * decision_dt;
            let trickle = 0.014 * decision_dt;
            self.agents[ai].fuel = clamp(self.agents[ai].fuel - burn + trickle, 0.0, 1.0);

            // Reset tactile contact accumulators before stepping physics
            self.agents[ai].touch_orb_imp = 0.0;
            self.agents[ai].touch_orb_fx = 0.0;
            self.agents[ai].touch_orb_fy = 0.0;
            self.agents[ai].touch_opp_imp = 0.0;
            self.agents[ai].touch_opp_fx = 0.0;
            self.agents[ai].touch_opp_fy = 0.0;
            self.agents[ai].touch_wall = 0.0;
        }

        // 2) Step fluid physics
        for _ in 0..DECIDE_EVERY {
            for _ in 0..SUB { self.step_sub(); }
            self.t += 1.0 / HZ;
        }
        self.step_cnt += 1;

        for ag in &mut self.agents {
            if ag.touch_orb_imp > 15.0 { ag.orb_hits_cnt += 1; self.ep_orb_hits += 1; }
            if ag.touch_opp_imp > 20.0 { ag.opp_hits_cnt += 1; self.ep_opp_hits += 1; }
        }

        // 3) Nutrient fuel pad respawns & pickups
        let mut fuel_bonus = [0.0f64; MAX_AGENTS];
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
                    let need = (0.60 - prev_f).max(0.0);
                    if prev_f < 0.55 {
                        fuel_bonus[ai] += 0.55 * need * (pad.value / 0.5);
                    }
                    break;
                }
            }
        }

        // 4) Team & tactical rewards (ZERO reward on lights -> 100% unforced emergent signaling!)
        let orb_x = self.bodies[self.orb_idx].x;
        let orb_y = self.bodies[self.orb_idx].y;
        let prev_phi = (self.last_orb_x - MARGIN).hypot(self.last_orb_y - H * 0.5)
            - (self.last_orb_x - (W - MARGIN)).hypot(self.last_orb_y - H * 0.5);
        let cur_phi = (orb_x - MARGIN).hypot(orb_y - H * 0.5)
            - (orb_x - (W - MARGIN)).hypot(orb_y - H * 0.5);
        let d_phi = clamp(cur_phi - prev_phi, -110.0, 110.0);
        self.last_orb_x = orb_x;
        self.last_orb_y = orb_y;

        for ai in 0..n_ag {
            let team = self.agents[ai].team;
            let sg = if team == 0 { 1.0 } else { -1.0 };
            let c = &self.bodies[self.agents[ai].core_idx];
            let gx = if team == 0 { W - MARGIN } else { MARGIN };
            let to_gx = gx - orb_x; let to_gy = H * 0.5 - orb_y;
            let glen = to_gx.hypot(to_gy).max(1.0);
            let atk_x = clamp(orb_x - (to_gx / glen) * 38.0, MARGIN + 30.0, W - MARGIN - 30.0);
            let atk_y = clamp(orb_y - (to_gy / glen) * 38.0, MARGIN + 30.0, H - MARGIN - 30.0);
            let d_atk = (atk_x - c.x).hypot(atk_y - c.y);
            let d_app = clamp(self.agents[ai].prev_atk_dist - d_atk, -25.0, 25.0);
            self.agents[ai].prev_atk_dist = d_atk;

            let mut clump_pen = 0.0;
            for oi in 0..n_ag {
                if oi != ai && self.agents[oi].team == team {
                    let oc = &self.bodies[self.agents[oi].core_idx];
                    let dm = (oc.x - c.x).hypot(oc.y - c.y);
                    if dm < 130.0 { clump_pen += (130.0 - dm) / 130.0 * 0.024; }
                }
            }

            let goal_prog = d_phi * sg;
            let imp = self.agents[ai].touch_orb_imp.min(350.0);
            let mut r = 0.0;
            r += shaping_w * 0.16 * goal_prog;                                        // True goal-mouth progress (rewards centering from corners too!)
            r += shaping_w * 0.055 * d_app;                                           // Hunt the attacking pocket behind orb!
            r += shaping_w * (if goal_prog > 0.0 { 0.045 } else { -0.012 }) * imp;    // Reward forward strikes only; penalize backward/own-goal hits!
            r += shaping_w * fuel_bonus[ai];                                          // Smart refueling
            if self.agents[ai].fuel < 0.15 { r -= 0.022; }                            // Limp-home drag
            r -= shaping_w * clump_pen;
            out_rew[ai] = r as f32;
        }

        // 5) Goals!
        let mut scored: i32 = -1;
        if orb_x > W - MARGIN + 6.0 { scored = 0; }
        else if orb_x < MARGIN - 6.0 { scored = 1; }
        if scored >= 0 {
            let sc = scored as usize;
            self.score[sc] += 1;
            for ai in 0..n_ag {
                if self.agents[ai].team == sc { out_rew[ai] += 90.0; }
                else { out_rew[ai] -= 90.0; }
            }
            self.reset_kickoff(builds, &bot_ids[..n_ag], seg_h);
        }

        if self.t >= self.max_t {
            self.done = true;
            let w = if self.score[0] > self.score[1] { 0 } else if self.score[1] > self.score[0] { 1 } else { -1 };
            return (true, w);
        }
        (false, -1)
    }
}

pub struct VecTeamEnv {
    pub(crate) builds: Vec<Vec<CSegDef>>,
    pub(crate) brains: Vec<LocalBrainWeights>,
    pub(crate) legacy_brains: Option<Vec<LocalBrainWeights>>,
    pub(crate) envs: Vec<TeamFluidEnv>,
    pub(crate) n_per_team: usize,
    pub(crate) n_agents: usize,
    #[allow(dead_code)]
    pub(crate) mode: i32,
}

#[no_mangle]
pub extern "C" fn tvec_create(
    n_envs: i32,
    n_per_team: i32,
    n_bots: i32,
    part_counts: *const i32,
    parts_flat: *const CSegDef,
    seg_h: i32,
    w_flat: *const f32,
    w_stride: i32,
) -> *mut VecTeamEnv {
    let builds = parse_builds_flat(n_bots as usize, part_counts, parts_flat);
    let brains = parse_brains_flat(n_bots as usize, seg_h as usize, w_flat, w_stride as usize);
    let npt = n_per_team as usize;
    let envs = (0..n_envs).map(|_| TeamFluidEnv::new(npt)).collect();
    Box::into_raw(Box::new(VecTeamEnv {
        builds,
        brains,
        legacy_brains: None,
        envs,
        n_per_team: npt,
        n_agents: npt * 2,
        mode: MODE_MATCH_2V2,
    }))
}

#[no_mangle]
pub extern "C" fn tvec_free(ptr: *mut VecTeamEnv) {
    if !ptr.is_null() { unsafe { drop(Box::from_raw(ptr)); } }
}

#[no_mangle]
pub extern "C" fn tvec_reset_one(
    ptr: *mut VecTeamEnv,
    env_i: i32,
    bot_ids_ptr: *const i32,
    seed: u64,
    out_obs: *mut f32,
    out_global: *mut f32,
) {
    let v = unsafe { &mut *ptr };
    let n_ag = v.n_per_team * 2;
    let raw_ids = unsafe { std::slice::from_raw_parts(bot_ids_ptr, n_ag) };
    let bot_ids: Vec<usize> = raw_ids.iter().map(|&x| x as usize).collect();
    let seg_h = v.brains[0].h;
    let env = &mut v.envs[env_i as usize];
    env.reset(&v.builds, &bot_ids, v.n_per_team, seed, seg_h);
    let obs = unsafe { std::slice::from_raw_parts_mut(out_obs, n_ag * CORTEX_OBS_DIM) };
    let g_st = unsafe { std::slice::from_raw_parts_mut(out_global, 2 * GLOBAL_STATE_DIM) };
    env.fill_cortex_obs(obs);
    env.fill_global_state(0, &mut g_st[..GLOBAL_STATE_DIM]);
    env.fill_global_state(1, &mut g_st[GLOBAL_STATE_DIM..2 * GLOBAL_STATE_DIM]);
}

#[no_mangle]
pub extern "C" fn tvec_step(
    ptr: *mut VecTeamEnv,
    acts_ptr: *const f32,
    shaping_w: f32,
    out_obs: *mut f32,
    out_global: *mut f32,
    out_rew: *mut f32,
    out_done: *mut i32,
    out_win: *mut i32,
) {
    let v = unsafe { &mut *ptr };
    let n = v.envs.len();
    let n_ag = v.n_per_team * 2;
    let act_stride = n_ag * CORTEX_ACT_DIM;
    let obs_stride = n_ag * CORTEX_OBS_DIM;
    let g_stride = 2 * GLOBAL_STATE_DIM;

    let acts = unsafe { std::slice::from_raw_parts(acts_ptr, n * act_stride) };
    let obs = unsafe { std::slice::from_raw_parts_mut(out_obs, n * obs_stride) };
    let g_st = unsafe { std::slice::from_raw_parts_mut(out_global, n * g_stride) };
    let rews = unsafe { std::slice::from_raw_parts_mut(out_rew, n * n_ag) };
    let dones = unsafe { std::slice::from_raw_parts_mut(out_done, n) };
    let wins = unsafe { std::slice::from_raw_parts_mut(out_win, n) };

    let builds = &v.builds;
    let brains = &v.brains;
    let sw = if shaping_w.is_finite() { shaping_w as f64 } else { 0.0 };

    if n < 4 {
        for i in 0..n {
            let a_slice = &acts[i * act_stride..(i + 1) * act_stride];
            let r_slice = &mut rews[i * n_ag..(i + 1) * n_ag];
            let (done, win) = v.envs[i].step_decision(builds, brains, a_slice, sw, r_slice);
            v.envs[i].fill_cortex_obs(&mut obs[i * obs_stride..(i + 1) * obs_stride]);
            v.envs[i].fill_global_state(0, &mut g_st[i * g_stride..i * g_stride + GLOBAL_STATE_DIM]);
            v.envs[i].fill_global_state(1, &mut g_st[i * g_stride + GLOBAL_STATE_DIM..(i + 1) * g_stride]);
            dones[i] = if done { 1 } else { 0 };
            wins[i] = win;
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
            .for_each(|((((((env, a_sl), o_sl), g_sl), r_sl), d_out), w_out)| {
                let (done, win) = env.step_decision(builds, brains, a_sl, sw, r_sl);
                env.fill_cortex_obs(o_sl);
                env.fill_global_state(0, &mut g_sl[..GLOBAL_STATE_DIM]);
                env.fill_global_state(1, &mut g_sl[GLOBAL_STATE_DIM..2 * GLOBAL_STATE_DIM]);
                *d_out = if done { 1 } else { 0 };
                *w_out = win;
            });
    }
}

#[no_mangle]
pub extern "C" fn tvec_stats(ptr: *mut VecTeamEnv, out_stats: *mut f32) {
    // Per env (8 floats): [score_blue, score_red, fuel_pickups, limp_frac, mean_light, orb_hits, opp_hits, mean_fuel]
    let v = unsafe { &*ptr };
    let n = v.envs.len();
    let out = unsafe { std::slice::from_raw_parts_mut(out_stats, n * 8) };
    for i in 0..n {
        let e = &v.envs[i];
        let nag = e.agents.len().max(1) as f32;
        let sc = e.step_cnt.max(1) as f32;
        let fmean: f64 = e.agents.iter().map(|a| a.fuel).sum();
        let b = i * 8;
        out[b]     = e.score[0] as f32;
        out[b + 1] = e.score[1] as f32;
        out[b + 2] = e.ep_fuel_pickups as f32;
        out[b + 3] = (e.ep_limp_ticks as f32) / (nag * sc);
        out[b + 4] = (e.ep_light_sum as f32) / (nag * sc);
        out[b + 5] = e.ep_orb_hits as f32;
        out[b + 6] = e.ep_opp_hits as f32;
        out[b + 7] = (fmean as f32) / nag;
    }
}
