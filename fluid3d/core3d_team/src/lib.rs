//! BattleBench Fluid 3D Team — Full 2v2 3D Underwater Soccer Arena
//!
//! Zero free lunches:
//!   - 4 full articulated 3D marine creatures simultaneously (2 Blue vs 2 Red)
//!   - Exact 3D rigid-body dynamics, twist-swing joints, Lighthill anisotropic fluid drag
//!   - Full 3D creature-vs-creature collisions + creature-vs-spinning-3D-soccer-ball collisions
//!   - 6 floating 3D Nutrient Boost Pods across floor/mid/surface depths + real mechanical work
//!     energy drain + smooth limp-home torque floor (42%)
//!   - 2-channel bioluminescent light signaling per creature
//!   - Strict Draws-as-Loss terminal match scoring (Win +10, Draw -10, Loss -10)
//!   - Zero-hover-bug V4 tactical rewards (14px behind-ball attack target, velocity-gated alignment)
//!   - Multi-core parallel stepping via rayon!

use rayon::prelude::*;
use std::f64::consts::PI;

pub const TANK_X: f64 = 960.0; // [-480, +480] (Blue goal at -480, Red goal at +480)
pub const TANK_Y: f64 = 420.0; // [0, 420]     (Floor at 0, Surface at 420)
pub const TANK_Z: f64 = 560.0; // [-280, +280]
pub const HALF_X: f64 = TANK_X * 0.5;
pub const HALF_Z: f64 = TANK_Z * 0.5;
pub const GOAL_HALF_Y: f64 = 130.0;
pub const GOAL_HALF_Z: f64 = 165.0;
pub const BALL_R: f64 = 23.0;

pub const HZ: f64 = 60.0;
pub const SUB: usize = 3;
pub const DT: f64 = 1.0 / (HZ * (SUB as f64));
pub const ITER: usize = 7;
pub const DECIDE_EVERY: usize = 3; // 20 Hz control

pub const N_AGENTS: usize = 4;     // 0,1 = Blue (+X attack); 2,3 = Red (-X attack)
pub const N_PODS: usize = 6;       // 6 floating 3D Nutrient Boost Pods
pub const MAX_PARTS_PER: usize = 16;
pub const MAX_MOTORS_PER: usize = 12;
pub const MOTOR_OBS_DIM: usize = 28;
pub const TEAM_OBS_DIM: usize = 72; // 68 canonical + [tank_z, wall_prox, touch_wall, scenario_norm]

pub const BEVEL: f64 = 88.0;        // Rocket-League 45-deg beveled 3D corners (eliminates 90-deg dead-ball traps!)
pub const SCENARIO_2V2_STD: i32 = 0;
pub const SCENARIO_1V0_EASY: i32 = 1;
pub const SCENARIO_1V0_HARD: i32 = 2;
pub const SCENARIO_1V1_DUEL: i32 = 3;
pub const SCENARIO_2V2_CORNER: i32 = 4;
pub const SCENARIO_2V2_SAVE: i32 = 5;
pub const SCENARIO_2V2_LOW_E: i32 = 6;

pub const MAX_ENERGY: f64 = 100.0;
pub const POD_RADIUS: f64 = 38.0;
pub const POD_RESPAWN_T: f64 = 7.5;
pub const POD_REFILL: f64 = 55.0;

#[inline]
fn clamp(v: f64, lo: f64, hi: f64) -> f64 {
    if v < lo { lo } else if v > hi { hi } else { v }
}

#[inline]
fn wrap(mut a: f64) -> f64 {
    while a > PI { a -= 2.0 * PI; }
    while a < -PI { a += 2.0 * PI; }
    a
}

#[derive(Clone, Copy, Default, Debug)]
pub struct V3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl V3 {
    #[inline] pub const fn new(x: f64, y: f64, z: f64) -> Self { Self { x, y, z } }
    #[inline] pub const fn zero() -> Self { Self { x: 0.0, y: 0.0, z: 0.0 } }
    #[inline] pub fn add(self, o: V3) -> V3 { V3::new(self.x + o.x, self.y + o.y, self.z + o.z) }
    #[inline] pub fn sub(self, o: V3) -> V3 { V3::new(self.x - o.x, self.y - o.y, self.z - o.z) }
    #[inline] pub fn scale(self, s: f64) -> V3 { V3::new(self.x * s, self.y * s, self.z * s) }
    #[inline] pub fn dot(self, o: V3) -> f64 { self.x * o.x + self.y * o.y + self.z * o.z }
    #[inline]
    pub fn cross(self, o: V3) -> V3 {
        V3::new(self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x)
    }
    #[inline] pub fn len2(self) -> f64 { self.dot(self) }
    #[inline] pub fn len(self) -> f64 { self.len2().sqrt() }
    #[inline]
    pub fn norm(self) -> V3 {
        let l = self.len();
        if l > 1e-9 { self.scale(1.0 / l) } else { V3::new(1.0, 0.0, 0.0) }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Quat {
    pub w: f64,
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Quat {
    #[inline] pub const fn id() -> Self { Self { w: 1.0, x: 0.0, y: 0.0, z: 0.0 } }
    #[inline]
    pub fn norm(self) -> Self {
        let l = (self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z).sqrt();
        if l > 1e-12 {
            let il = 1.0 / l;
            Self { w: self.w * il, x: self.x * il, y: self.y * il, z: self.z * il }
        } else {
            Self::id()
        }
    }
    #[inline] pub fn conj(self) -> Self { Self { w: self.w, x: -self.x, y: -self.y, z: -self.z } }
    #[inline]
    pub fn mul(self, o: Quat) -> Quat {
        Quat {
            w: self.w * o.w - self.x * o.x - self.y * o.y - self.z * o.z,
            x: self.w * o.x + self.x * o.w + self.y * o.z - self.z * o.y,
            y: self.w * o.y - self.x * o.z + self.y * o.w + self.z * o.x,
            z: self.w * o.z + self.x * o.y - self.y * o.x + self.z * o.w,
        }
    }
    #[inline]
    pub fn from_axis_angle(axis: V3, angle: f64) -> Quat {
        let u = axis.norm();
        let half = 0.5 * angle;
        let (s, c) = half.sin_cos();
        Quat { w: c, x: u.x * s, y: u.y * s, z: u.z * s }.norm()
    }
    #[inline]
    pub fn rot(self, v: V3) -> V3 {
        let qv = V3::new(self.x, self.y, self.z);
        let t = qv.cross(v).scale(2.0);
        v.add(t.scale(self.w)).add(qv.cross(t))
    }
    #[inline]
    pub fn inv_rot(self, v: V3) -> V3 {
        self.conj().rot(v)
    }
    #[inline]
    pub fn integrate(self, w: V3, dt: f64) -> Quat {
        let dq = Quat { w: 0.0, x: w.x, y: w.y, z: w.z }.mul(self);
        Quat {
            w: self.w + 0.5 * dt * dq.w,
            x: self.x + 0.5 * dt * dq.x,
            y: self.y + 0.5 * dt * dq.y,
            z: self.z + 0.5 * dt * dq.z,
        }.norm()
    }
}

#[derive(Clone, Copy, Default)]
struct Mat3 {
    m: [[f64; 3]; 3],
}

impl Mat3 {
    fn from_quat_diag(q: Quat, d: V3) -> Self {
        let x2 = q.x + q.x; let y2 = q.y + q.y; let z2 = q.z + q.z;
        let xx = q.x * x2; let xy = q.x * y2; let xz = q.x * z2;
        let yy = q.y * y2; let yz = q.y * z2; let zz = q.z * z2;
        let wx = q.w * x2; let wy = q.w * y2; let wz = q.w * z2;
        let r = [
            [1.0 - (yy + zz), xy - wz, xz + wy],
            [xy + wz, 1.0 - (xx + zz), yz - wx],
            [xz - wy, yz + wx, 1.0 - (xx + yy)],
        ];
        let dv = [d.x, d.y, d.z];
        let mut out = [[0.0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                out[i][j] = r[i][0] * dv[0] * r[j][0] + r[i][1] * dv[1] * r[j][1] + r[i][2] * dv[2] * r[j][2];
            }
        }
        Self { m: out }
    }
    #[inline]
    fn mul_v3(&self, v: V3) -> V3 {
        V3::new(
            self.m[0][0] * v.x + self.m[0][1] * v.y + self.m[0][2] * v.z,
            self.m[1][0] * v.x + self.m[1][1] * v.y + self.m[1][2] * v.z,
            self.m[2][0] * v.x + self.m[2][1] * v.y + self.m[2][2] * v.z,
        )
    }
    fn solve(&self, b: V3) -> V3 {
        let a = &self.m;
        let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
            - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
        if det.abs() < 1e-12 { return V3::zero(); }
        let id = 1.0 / det;
        let c00 =  (a[1][1] * a[2][2] - a[1][2] * a[2][1]) * id;
        let c01 = -(a[0][1] * a[2][2] - a[0][2] * a[2][1]) * id;
        let c02 =  (a[0][1] * a[1][2] - a[0][2] * a[1][1]) * id;
        let c10 = -(a[1][0] * a[2][2] - a[1][2] * a[2][0]) * id;
        let c11 =  (a[0][0] * a[2][2] - a[0][2] * a[2][0]) * id;
        let c12 = -(a[0][0] * a[1][2] - a[0][2] * a[1][0]) * id;
        let c20 =  (a[1][0] * a[2][1] - a[1][1] * a[2][0]) * id;
        let c21 = -(a[0][0] * a[2][1] - a[0][1] * a[2][0]) * id;
        let c22 =  (a[0][0] * a[1][1] - a[0][1] * a[1][0]) * id;
        V3::new(
            c00 * b.x + c01 * b.y + c02 * b.z,
            c10 * b.x + c11 * b.y + c12 * b.z,
            c20 * b.x + c21 * b.y + c22 * b.z,
        )
    }
}

#[inline]
fn skew_inv_i_skew(r: V3, inv_i: Mat3) -> [[f64; 3]; 3] {
    let e = [V3::new(1.0, 0.0, 0.0), V3::new(0.0, 1.0, 0.0), V3::new(0.0, 0.0, 1.0)];
    let mut out = [[0.0f64; 3]; 3];
    for j in 0..3 {
        let col = inv_i.mul_v3(r.cross(e[j])).cross(r);
        out[0][j] = col.x;
        out[1][j] = col.y;
        out[2][j] = col.z;
    }
    out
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
    #[inline] fn f64(&mut self) -> f64 { (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64) }
    #[inline] fn range(&mut self, lo: f64, hi: f64) -> f64 { lo + (hi - lo) * self.f64() }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CPart3D {
    pub shape: i32,
    pub parent_idx: i32,
    pub jtype: i32,
    pub lx: f32,
    pub ly: f32,
    pub lz: f32,
    pub r: f32,
    pub ax: f32, pub ay: f32, pub az: f32,
    pub bx: f32, pub by: f32, pub bz: f32,
    pub ux: f32, pub uy: f32, pub uz: f32,
    pub ref_deg: f32,
    pub min_deg: f32,
    pub max_deg: f32,
    pub torque: f32,
    pub speed: f32,
    pub density: f32,
    pub bounce: f32,
}

#[derive(Clone)]
struct Body3D {
    is_sphere: bool,
    is_ball: bool,
    owner: i32, // 0..3 for creatures, -1 for ball
    p: V3,
    v: V3,
    q: Quat,
    w: V3,
    inv_m: f64,
    inv_i_local: V3,
    inv_i_world: Mat3,
    hx: f64, hy: f64, hz: f64,
    r: f64,
    bounce: f64,
    area_x: f64, area_y: f64, area_z: f64,
}

impl Body3D {
    #[inline] fn update_world_inertia(&mut self) { self.inv_i_world = Mat3::from_quat_diag(self.q, self.inv_i_local); }
    #[inline] fn to_world(&self, local: V3) -> V3 { self.p.add(self.q.rot(local)) }
    #[inline]
    fn apply_impulse(&mut self, j: V3, r: V3) {
        if self.inv_m <= 0.0 { return; }
        self.v = self.v.add(j.scale(self.inv_m));
        self.w = self.w.add(self.inv_i_world.mul_v3(r.cross(j)));
    }
    #[inline]
    fn apply_ang_impulse(&mut self, tau: V3) {
        if self.inv_m <= 0.0 { return; }
        self.w = self.w.add(self.inv_i_world.mul_v3(tau));
    }
}

#[derive(Clone)]
struct Joint3D {
    jtype: i32,
    a_idx: usize,
    b_idx: usize,
    anchor_a: V3,
    anchor_b: V3,
    axis_local: V3,
    q_ref: Quat,
    min_a: f64,
    max_a: f64,
    max_torque: f64,
    max_speed: f64,
    input: f64,
    torque_scale: f64, // 1.0 normal, 0.42 limp-home mode!
    j_mot: f64,
    j_lim: f64,
}

fn apply_fluid_drag_3d(b: &mut Body3D) {
    if b.is_ball {
        let sp = b.v.len();
        let drag_scale = (0.26 + 0.00050 * sp) * DT;
        let k = (1.0 - drag_scale).max(0.92);
        b.v = b.v.scale(k);
        b.w = b.w.scale((1.0 - 0.65 * DT).max(0.90));
        return;
    }
    // Identical Lighthill streamlined-chord 3D anisotropic drag law as Stage-1 core3d!
    let v_loc = b.q.inv_rot(b.v);
    let cd_n = 0.00068;
    let cd_x = if b.is_sphere { cd_n * 0.24 } else { cd_n * 0.14 };
    let cd_yz = if b.is_sphere { cd_n * 0.24 } else { cd_n };
    let cd_l = 0.00035;
    let f_loc = V3::new(
        -(cd_x * b.area_x * v_loc.x.abs() + cd_l * (b.area_x + 0.015 * (b.area_y + b.area_z))) * v_loc.x,
        -(cd_yz * b.area_y * v_loc.y.abs() + cd_l * (b.area_y + 0.015 * (b.area_x + b.area_z))) * v_loc.y,
        -(cd_yz * b.area_z * v_loc.z.abs() + cd_l * (b.area_z + 0.015 * (b.area_x + b.area_y))) * v_loc.z,
    );
    b.v = b.v.add(b.q.rot(f_loc).scale(b.inv_m * DT));

    let w_loc = b.q.inv_rot(b.w);
    let shape_rot = if b.is_sphere { 0.28 } else { 1.0 };
    let l2x = b.hy * b.hy + b.hz * b.hz;
    let l2y = b.hx * b.hx + b.hz * b.hz;
    let l2z = b.hx * b.hx + b.hy * b.hy;
    let tau_loc = V3::new(
        -(0.00095 * shape_rot * (b.area_y + b.area_z) * l2x * (0.20 + w_loc.x.abs())) * w_loc.x,
        -(0.00095 * shape_rot * (b.area_x + b.area_z) * l2y * (0.20 + w_loc.y.abs())) * w_loc.y,
        -(0.00095 * shape_rot * (b.area_x + b.area_y) * l2z * (0.20 + w_loc.z.abs())) * w_loc.z,
    );
    b.w = b.w.add(b.inv_i_world.mul_v3(b.q.rot(tau_loc)).scale(DT));
}

fn solve_joint_vel_3d(j: &mut Joint3D, bodies: &mut [Body3D]) {
    let (a, b) = if j.a_idx < j.b_idx {
        let (left, right) = bodies.split_at_mut(j.b_idx);
        (&mut left[j.a_idx], &mut right[0])
    } else {
        let (left, right) = bodies.split_at_mut(j.a_idx);
        (&mut right[0], &mut left[j.b_idx])
    };

    let ra = a.q.rot(j.anchor_a);
    let rb = b.q.rot(j.anchor_b);
    let pos_err = b.p.add(rb).sub(a.p.add(ra));
    let rv = b.v.add(b.w.cross(rb)).sub(a.v.add(a.w.cross(ra))).add(pos_err.scale(0.18 / DT));
    let ka = skew_inv_i_skew(ra, a.inv_i_world);
    let kb = skew_inv_i_skew(rb, b.inv_i_world);
    let msum = a.inv_m + b.inv_m;
    let mut k = [[0.0f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            k[r][c] = ka[r][c] + kb[r][c] + if r == c { msum + 1e-6 } else { 0.0 };
        }
    }
    let j_lin = Mat3 { m: k }.solve(rv.scale(-1.0));
    a.apply_impulse(j_lin.scale(-1.0), ra);
    b.apply_impulse(j_lin, rb);

    let q_rel = a.q.conj().mul(b.q);
    let mut q_err = j.q_ref.conj().mul(q_rel);
    if q_err.w < 0.0 { q_err = Quat { w: -q_err.w, x: -q_err.x, y: -q_err.y, z: -q_err.z }; }
    let err_vec_local = V3::new(q_err.x, q_err.y, q_err.z);
    let dw_world = b.w.sub(a.w);

    if j.jtype == 1 {
        let ang_err_w = a.q.rot(err_vec_local.scale(2.0));
        let rhs = dw_world.add(ang_err_w.scale(0.20 / DT)).scale(-1.0);
        let mut ki = [[0.0f64; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                ki[r][c] = a.inv_i_world.m[r][c] + b.inv_i_world.m[r][c] + if r == c { 1e-6 } else { 0.0 };
            }
        }
        let tau = Mat3 { m: ki }.solve(rhs);
        a.apply_ang_impulse(tau.scale(-1.0));
        b.apply_ang_impulse(tau);
        return;
    }

    let u_loc = j.axis_local;
    let u_w = a.q.rot(u_loc).norm();
    let twist_proj = err_vec_local.dot(u_loc);
    let rel_a = wrap(2.0 * twist_proj.atan2(q_err.w));

    let swing_loc = err_vec_local.sub(u_loc.scale(twist_proj));
    let swing_w = a.q.rot(swing_loc.scale(2.0));
    let dw_perp = dw_world.sub(u_w.scale(dw_world.dot(u_w)));
    let swing_rhs = dw_perp.add(swing_w.scale(0.22 / DT));
    let mut ki = [[0.0f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            ki[r][c] = a.inv_i_world.m[r][c] + b.inv_i_world.m[r][c] + if r == c { 1e-6 } else { 0.0 };
        }
    }
    let tau_sw_raw = Mat3 { m: ki }.solve(swing_rhs.scale(-1.0));
    let tau_sw = tau_sw_raw.sub(u_w.scale(tau_sw_raw.dot(u_w)));
    a.apply_ang_impulse(tau_sw.scale(-1.0));
    b.apply_ang_impulse(tau_sw);

    let k_u = u_w.dot(a.inv_i_world.mul_v3(u_w)) + u_w.dot(b.inv_i_world.mul_v3(u_w));
    if k_u <= 1e-9 { return; }

    let tgt_a = 0.5 * (j.min_a + j.max_a) + 0.5 * (j.max_a - j.min_a) * clamp(j.input, -1.0, 1.0);
    let w_rel = b.w.sub(a.w).dot(u_w);
    let desired_w = clamp((tgt_a - rel_a) * 14.0, -j.max_speed, j.max_speed);
    let dj = (desired_w - w_rel) / k_u;
    let max_j = j.max_torque * j.torque_scale * DT;
    let prev = j.j_mot;
    j.j_mot = clamp(prev + dj, -max_j, max_j);
    let step_j = j.j_mot - prev;
    let tau_m = u_w.scale(step_j);
    a.apply_ang_impulse(tau_m.scale(-1.0));
    b.apply_ang_impulse(tau_m);

    if rel_a <= j.min_a {
        let w_now = b.w.sub(a.w).dot(u_w);
        let bias = ((j.min_a - rel_a) * 0.25) / DT;
        let dl = (bias - w_now) / k_u;
        let prev_l = j.j_lim;
        j.j_lim = (prev_l + dl).max(0.0);
        let tau_l = u_w.scale(j.j_lim - prev_l);
        a.apply_ang_impulse(tau_l.scale(-1.0));
        b.apply_ang_impulse(tau_l);
    } else if rel_a >= j.max_a {
        let w_now = b.w.sub(a.w).dot(u_w);
        let bias = ((j.max_a - rel_a) * 0.25) / DT;
        let dl = (bias - w_now) / k_u;
        let prev_l = j.j_lim;
        j.j_lim = (prev_l + dl).min(0.0);
        let tau_l = u_w.scale(j.j_lim - prev_l);
        a.apply_ang_impulse(tau_l.scale(-1.0));
        b.apply_ang_impulse(tau_l);
    }
}

fn resolve_body_vs_sphere_3d(part: &mut Body3D, sph: &mut Body3D, min_bounce: f64) -> f64 {
    let d_loc = part.q.inv_rot(sph.p.sub(part.p));
    let (closest_loc, eff_r) = if part.is_sphere {
        (V3::zero(), part.r)
    } else {
        (
            V3::new(
                clamp(d_loc.x, -part.hx, part.hx),
                clamp(d_loc.y, -part.hy, part.hy),
                clamp(d_loc.z, -part.hz, part.hz),
            ),
            2.2,
        )
    };
    let closest_w = part.to_world(closest_loc);
    let diff = sph.p.sub(closest_w);
    let dist2 = diff.len2();
    let rsum = eff_r + sph.r;
    if dist2 >= rsum * rsum { return 0.0; }
    let dist = dist2.sqrt();
    let n = if dist > 1e-6 { diff.scale(1.0 / dist) } else { V3::new(1.0, 0.0, 0.0) };
    let msum = part.inv_m + sph.inv_m;
    if msum <= 0.0 { return 0.0; }

    let corr = ((rsum - dist) * 0.72) / msum;
    part.p = part.p.sub(n.scale(corr * part.inv_m));
    sph.p = sph.p.add(n.scale(corr * sph.inv_m));

    let cp = closest_w.add(n.scale(eff_r));
    let ra = cp.sub(part.p);
    let rb = cp.sub(sph.p);
    let va = part.v.add(part.w.cross(ra));
    let vb = sph.v.add(sph.w.cross(rb));
    let rv = vb.sub(va);
    let vn = rv.dot(n);
    if vn >= 0.0 { return 0.0; }

    let rn_a = ra.cross(n);
    let rn_b = rb.cross(n);
    let kn = msum + rn_a.dot(part.inv_i_world.mul_v3(rn_a)) + rn_b.dot(sph.inv_i_world.mul_v3(rn_b));
    let e = part.bounce.max(min_bounce);
    let jn = -(1.0 + e) * vn / kn;

    let vt_vec = rv.sub(n.scale(vn));
    let vt = vt_vec.len();
    let j_vec = if vt > 1e-5 {
        let t = vt_vec.scale(1.0 / vt);
        let rt_a = ra.cross(t);
        let rt_b = rb.cross(t);
        let kt = msum + rt_a.dot(part.inv_i_world.mul_v3(rt_a)) + rt_b.dot(sph.inv_i_world.mul_v3(rt_b));
        let jt = clamp(-vt / kt, -jn * 0.35, jn * 0.35);
        n.scale(jn).add(t.scale(jt))
    } else {
        n.scale(jn)
    };
    part.apply_impulse(j_vec.scale(-1.0), ra);
    sph.apply_impulse(j_vec, rb);
    jn.abs()
}

#[derive(Clone)]
struct Pod3D {
    p: V3,
    cooldown: f64, // 0.0 = active, >0 = respawning
}

#[derive(Clone)]
struct Agent3D {
    team: i32, // 0 = Blue (+X goal attack), 1 = Red (-X goal attack)
    body_start: usize,
    body_count: usize,
    motor_joints: Vec<usize>,
    prev_act: [f64; MAX_MOTORS_PER],
    cmd: [f64; 4],
    lights: [f64; 2],
    energy: f64,
    limp_steps: i32,
    pods_grabbed: i32,
    touch_ball_imp: f64,
    touch_wall: f64,
    prev_atk_d: f64,
}

pub struct Team3DEnv {
    t: f64,
    max_t: f64,
    done: bool,
    score_blue: i32,
    score_red: i32,
    goal_pause: f64,
    last_scorer_team: i32, // -1 none, 0 blue, 1 red
    scenario: i32,         // 0=2v2 std, 1=1v0 easy, 2=1v0 hard, 3=1v1 duel, 4=corner, 5=save, 6=low-E
    rng: Rng64,
    bodies: Vec<Body3D>,
    joints: Vec<Joint3D>,
    agents: Vec<Agent3D>,
    ball_idx: usize,
    pods: [Pod3D; N_PODS],
    prev_ball_x: f64,
    steps: i32,
}

fn default_pods() -> [Pod3D; N_PODS] {
    [
        // Low-floor defensive/mid boost pods
        Pod3D { p: V3::new(-230.0,  85.0, -165.0), cooldown: 0.0 },
        Pod3D { p: V3::new( 230.0,  85.0,  165.0), cooldown: 0.0 },
        // Mid-water midfield flanks
        Pod3D { p: V3::new(   0.0, 210.0, -210.0), cooldown: 0.0 },
        Pod3D { p: V3::new(   0.0, 210.0,  210.0), cooldown: 0.0 },
        // Upper aerial pods (rewards climbing!)
        Pod3D { p: V3::new(-230.0, 335.0,  165.0), cooldown: 0.0 },
        Pod3D { p: V3::new( 230.0, 335.0, -165.0), cooldown: 0.0 },
    ]
}

impl Team3DEnv {
    fn new() -> Self {
        Self {
            t: 0.0,
            max_t: 45.0,
            done: false,
            score_blue: 0,
            score_red: 0,
            goal_pause: 0.0,
            last_scorer_team: -1,
            scenario: SCENARIO_2V2_STD,
            rng: Rng64::new(1),
            bodies: Vec::with_capacity(64),
            joints: Vec::with_capacity(64),
            agents: Vec::with_capacity(N_AGENTS),
            ball_idx: 0,
            pods: default_pods(),
            prev_ball_x: 0.0,
            steps: 0,
        }
    }

    fn spawn_creature(&mut self, team: i32, owner: i32, parts: &[CPart3D], p0: V3, q0: Quat) -> Agent3D {
        let body_start = self.bodies.len();
        let mut motor_joints = Vec::with_capacity(MAX_MOTORS_PER);

        for d in parts.iter().take(MAX_PARTS_PER) {
            let is_sphere = d.shape == 0;
            let dens = (d.density as f64).max(0.4);
            let (m, hx, hy, hz, r, ix, iy, iz, ax, ay, az) = if is_sphere {
                let r = (d.r as f64).max(6.0);
                let vol = (4.0 / 3.0) * PI * r * r * r;
                let m = (vol * 0.00035 * dens).max(1.2);
                let i = (0.4 * m * r * r).max(60.0);
                let a = PI * r * r;
                (m, r, r, r, r, i, i, i, a, a, a)
            } else {
                let lx = (d.lx as f64).max(4.0);
                let ly = (d.ly as f64).max(2.0);
                let lz = (d.lz as f64).max(2.0);
                let m = (lx * ly * lz * 0.00045 * dens).max(0.28);
                let ix = (m * (ly * ly + lz * lz) / 12.0).max(18.0);
                let iy = (m * (lx * lx + lz * lz) / 12.0).max(18.0);
                let iz = (m * (lx * lx + ly * ly) / 12.0).max(18.0);
                (m, lx * 0.5, ly * 0.5, lz * 0.5, 0.0, ix, iy, iz, ly * lz, lx * lz, lx * ly)
            };

            let mut b = Body3D {
                is_sphere,
                is_ball: false,
                owner,
                p: p0,
                v: V3::zero(),
                q: q0.norm(),
                w: V3::zero(),
                inv_m: 1.0 / m,
                inv_i_local: V3::new(1.0 / ix, 1.0 / iy, 1.0 / iz),
                inv_i_world: Mat3::default(),
                hx, hy, hz, r,
                bounce: clamp(d.bounce as f64, 0.2, 1.2),
                area_x: ax, area_y: ay, area_z: az,
            };

            let my_idx = self.bodies.len();
            if d.parent_idx >= 0 {
                let pi = body_start + (d.parent_idx as usize);
                let pa = &self.bodies[pi];
                let axis = V3::new(d.ux as f64, d.uy as f64, d.uz as f64).norm();
                let q_ref = Quat::from_axis_angle(axis, (d.ref_deg as f64) * PI / 180.0);
                b.q = pa.q.mul(q_ref).norm();
                let anchor_a = V3::new(d.ax as f64, d.ay as f64, d.az as f64);
                let anchor_b = V3::new(d.bx as f64, d.by as f64, d.bz as f64);
                b.p = pa.to_world(anchor_a).sub(b.q.rot(anchor_b));

                let j_idx = self.joints.len();
                self.joints.push(Joint3D {
                    jtype: d.jtype,
                    a_idx: pi,
                    b_idx: my_idx,
                    anchor_a,
                    anchor_b,
                    axis_local: axis,
                    q_ref,
                    min_a: (d.min_deg as f64) * PI / 180.0,
                    max_a: (d.max_deg as f64) * PI / 180.0,
                    max_torque: (d.torque as f64) * 180000.0,
                    max_speed: (d.speed as f64) * 9.0,
                    input: 0.0,
                    torque_scale: 1.0,
                    j_mot: 0.0,
                    j_lim: 0.0,
                });
                if d.jtype == 2 && motor_joints.len() < MAX_MOTORS_PER {
                    motor_joints.push(j_idx);
                }
            }
            b.update_world_inertia();
            self.bodies.push(b);
        }

        let body_count = self.bodies.len() - body_start;
        Agent3D {
            team,
            body_start,
            body_count,
            motor_joints,
            prev_act: [0.0; MAX_MOTORS_PER],
            cmd: [1.0, 0.0, 0.0, 1.0],
            lights: [0.0, 0.0],
            energy: MAX_ENERGY,
            limp_steps: 0,
            pods_grabbed: 0,
            touch_ball_imp: 0.0,
            touch_wall: 0.0,
            prev_atk_d: 350.0,
        }
    }

    fn reset_positions(&mut self, roster: &[Vec<CPart3D>; N_AGENTS]) {
        self.bodies.clear();
        self.joints.clear();
        self.agents.clear();

        let sc = self.scenario;
        let (spawns, bp, bv, init_e) = if sc == SCENARIO_1V0_EASY {
            // Stage 1A: Open-field 3D shot setup — ball cleanly ahead of Blue toward Red goal
            let bz = self.rng.range(-95.0, 95.0);
            let by = TANK_Y * 0.5 + self.rng.range(-70.0, 70.0);
            let bx = self.rng.range(40.0, 210.0);
            let sp = [
                (0, V3::new(bx - self.rng.range(130.0, 210.0), by + self.rng.range(-45.0, 45.0), bz + self.rng.range(-55.0, 55.0)), self.rng.range(-0.35, 0.35)),
                (0, V3::new(-320.0, 120.0, -160.0), 0.0),
                (1, V3::new(-380.0, 340.0,  180.0), PI),
                (1, V3::new(-380.0,  80.0,  180.0), PI),
            ];
            (sp, V3::new(bx, by, bz), V3::new(self.rng.range(-20.0, 20.0), self.rng.range(-15.0, 15.0), self.rng.range(-20.0, 20.0)), MAX_ENERGY)
        } else if sc == SCENARIO_1V0_HARD {
            // Stage 1B: 360-deg, aerial, and corner striker setups (forces turning & wall-peels!)
            let corner_pick = self.rng.f64() < 0.40;
            let (bx, by, bz) = if corner_pick {
                let sz = if self.rng.f64() < 0.5 { 1.0 } else { -1.0 };
                (self.rng.range(240.0, 360.0), self.rng.range(90.0, 330.0), sz * self.rng.range(140.0, 210.0))
            } else {
                (self.rng.range(-220.0, 220.0), self.rng.range(70.0, 350.0), self.rng.range(-180.0, 180.0))
            };
            let sp = [
                (0, V3::new(self.rng.range(-260.0, 180.0), self.rng.range(80.0, 340.0), self.rng.range(-170.0, 170.0)), self.rng.range(-PI, PI)),
                (0, V3::new(-340.0, 110.0, -160.0), 0.0),
                (1, V3::new(-380.0, 340.0,  180.0), PI),
                (1, V3::new(-380.0,  80.0,  180.0), PI),
            ];
            (sp, V3::new(bx, by, bz), V3::new(self.rng.range(-45.0, 45.0), self.rng.range(-35.0, 35.0), self.rng.range(-45.0, 45.0)), self.rng.range(40.0, 100.0))
        } else if sc == SCENARIO_1V1_DUEL {
            // Stage 2: 1v1 Duel & Boost Economy (Blue 0 vs Red 2; wings parked back; varied energy)
            let sp = [
                (0, V3::new(-220.0 + self.rng.range(-40.0, 40.0), 210.0 + self.rng.range(-80.0, 80.0), self.rng.range(-100.0, 100.0)), self.rng.range(-0.4, 0.4)),
                (0, V3::new(-380.0, 90.0, -175.0), 0.0),
                (1, V3::new( 220.0 + self.rng.range(-40.0, 40.0), 210.0 + self.rng.range(-80.0, 80.0), self.rng.range(-100.0, 100.0)), PI + self.rng.range(-0.4, 0.4)),
                (1, V3::new( 380.0, 90.0,  175.0), PI),
            ];
            let b = V3::new(self.rng.range(-80.0, 80.0), TANK_Y * 0.5 + self.rng.range(-80.0, 80.0), self.rng.range(-100.0, 100.0));
            (sp, b, V3::new(self.rng.range(-30.0, 30.0), self.rng.range(-25.0, 25.0), self.rng.range(-30.0, 30.0)), self.rng.range(32.0, 95.0))
        } else if sc == SCENARIO_2V2_CORNER {
            // Stage 3 Tactical Drill: Beveled Corner Rescue & Centering
            let sz = if self.rng.f64() < 0.5 { 1.0 } else { -1.0 };
            let sx = if self.rng.f64() < 0.5 { 1.0 } else { -1.0 };
            let b = V3::new(sx * self.rng.range(250.0, 350.0), self.rng.range(110.0, 310.0), sz * self.rng.range(140.0, 200.0));
            let sp = [
                (0, V3::new(b.x - 140.0, clamp(b.y + 40.0, 70.0, 350.0), clamp(b.z - sz * 80.0, -200.0, 200.0)), 0.0),
                (0, V3::new(b.x - 240.0, TANK_Y * 0.5, -sz * 60.0), 0.0),
                (1, V3::new(clamp(b.x + 110.0, -370.0, 370.0), clamp(b.y - 30.0, 70.0, 350.0), clamp(b.z - sz * 70.0, -200.0, 200.0)), PI),
                (1, V3::new(clamp(b.x + 200.0, -370.0, 370.0), TANK_Y * 0.5, sz * 40.0), PI),
            ];
            (sp, b, V3::new(-sx * 35.0, self.rng.range(-20.0, 20.0), -sz * 45.0), MAX_ENERGY)
        } else if sc == SCENARIO_2V2_SAVE {
            // Stage 3 Tactical Drill: Defensive Save & Counter-Attack
            let b = V3::new(self.rng.range(-260.0, -120.0), TANK_Y * 0.5 + self.rng.range(-70.0, 70.0), self.rng.range(-90.0, 90.0));
            let sp = [
                (0, V3::new(-360.0, TANK_Y * 0.5 + self.rng.range(-40.0, 40.0), self.rng.range(-60.0, 60.0)), 0.0),
                (0, V3::new(-210.0, 240.0, self.rng.range(-120.0, 120.0)), 0.0),
                (1, V3::new(-60.0, 230.0, self.rng.range(-80.0, 80.0)), PI),
                (1, V3::new( 90.0, 180.0, self.rng.range(-100.0, 100.0)), PI),
            ];
            (sp, b, V3::new(self.rng.range(-140.0, -70.0), self.rng.range(-25.0, 25.0), self.rng.range(-30.0, 30.0)), MAX_ENERGY)
        } else {
            // Standard 2v2 (or Low-Energy Scramble if sc == SCENARIO_2V2_LOW_E)
            let sp = [
                (0, V3::new(-260.0 + self.rng.range(-25.0, 25.0), 265.0 + self.rng.range(-30.0, 30.0), -110.0 + self.rng.range(-20.0, 20.0)), self.rng.range(-0.22, 0.22)),
                (0, V3::new(-290.0 + self.rng.range(-25.0, 25.0), 155.0 + self.rng.range(-30.0, 30.0),  110.0 + self.rng.range(-20.0, 20.0)), self.rng.range(-0.22, 0.22)),
                (1, V3::new( 260.0 + self.rng.range(-25.0, 25.0), 265.0 + self.rng.range(-30.0, 30.0),  110.0 + self.rng.range(-20.0, 20.0)), PI + self.rng.range(-0.22, 0.22)),
                (1, V3::new( 290.0 + self.rng.range(-25.0, 25.0), 155.0 + self.rng.range(-30.0, 30.0), -110.0 + self.rng.range(-20.0, 20.0)), PI + self.rng.range(-0.22, 0.22)),
            ];
            let b = V3::new(self.rng.range(-35.0, 35.0), TANK_Y * 0.5 + self.rng.range(-55.0, 55.0), self.rng.range(-45.0, 45.0));
            let v = V3::new(self.rng.range(-15.0, 15.0), self.rng.range(-15.0, 15.0), self.rng.range(-15.0, 15.0));
            let e0 = if sc == SCENARIO_2V2_LOW_E { 26.0 } else { MAX_ENERGY };
            (sp, b, v, e0)
        };

        for (ai, (team, p0, yaw)) in spawns.iter().enumerate() {
            let q0 = Quat::from_axis_angle(V3::new(0.0, 1.0, 0.0), *yaw);
            let mut ag = self.spawn_creature(*team, ai as i32, &roster[ai], *p0, q0);
            ag.energy = init_e;
            self.agents.push(ag);
        }

        let m = 2.0;
        let i = 0.4 * m * BALL_R * BALL_R;
        let a = PI * BALL_R * BALL_R;
        let mut ball = Body3D {
            is_sphere: true, is_ball: true, owner: -1,
            p: bp, v: bv, q: Quat::id(), w: V3::new(0.2, 0.5, -0.3),
            inv_m: 1.0 / m, inv_i_local: V3::new(1.0 / i, 1.0 / i, 1.0 / i),
            inv_i_world: Mat3::default(),
            hx: BALL_R, hy: BALL_R, hz: BALL_R, r: BALL_R,
            bounce: 0.88, area_x: a, area_y: a, area_z: a,
        };
        ball.update_world_inertia();
        self.ball_idx = self.bodies.len();
        self.bodies.push(ball);
        self.prev_ball_x = bp.x;
        for ai in 0..N_AGENTS {
            let hp = self.bodies[self.agents[ai].body_start].p;
            let gx = if self.agents[ai].team == 0 { HALF_X } else { -HALF_X };
            let to_g = V3::new(gx, TANK_Y * 0.5, 0.0).sub(bp).norm();
            let atk = bp.sub(to_g.scale(14.0));
            self.agents[ai].prev_atk_d = atk.sub(hp).len();
        }
    }

    pub fn reset(&mut self, roster: &[Vec<CPart3D>; N_AGENTS], seed: u64, max_t: f64) {
        self.t = 0.0;
        self.max_t = max_t;
        self.done = false;
        self.score_blue = 0;
        self.score_red = 0;
        self.goal_pause = 0.0;
        self.last_scorer_team = -1;
        self.steps = 0;
        self.rng = Rng64::new(seed);
        self.pods = default_pods();
        self.reset_positions(roster);
    }

    fn step_sub(&mut self) {
        for b in &mut self.bodies {
            b.update_world_inertia();
            apply_fluid_drag_3d(b);
        }
        // Passive swim-bladder upright stability on each creature's root head
        for ag in &self.agents {
            let head = &mut self.bodies[ag.body_start];
            let local_up_w = head.q.rot(V3::new(0.0, 1.0, 0.0));
            let corr = local_up_w.cross(V3::new(0.0, 1.0, 0.0));
            head.w = head.w.add(corr.scale(1.6 * DT));
        }
        for j in &mut self.joints { j.j_mot = 0.0; j.j_lim = 0.0; }
        for _ in 0..ITER {
            for ji in 0..self.joints.len() {
                solve_joint_vel_3d(&mut self.joints[ji], &mut self.bodies);
            }
        }
        // Metabolic energy burn proportional to real mechanical motor work!
        for ag in &mut self.agents {
            let mut work = 0.0;
            for &jidx in &ag.motor_joints {
                let j = &self.joints[jidx];
                let a = &self.bodies[j.a_idx];
                let b = &self.bodies[j.b_idx];
                let w_rel = b.w.sub(a.w).dot(a.q.rot(j.axis_local));
                work += (j.j_mot * w_rel).abs();
            }
            // Calibrated so high-burn sharks/dolphins drain ~6.5/s (~15s full sprint per tank),
            // while ultra-efficient Mantas/Plesiosaurs drain ~2.5/s (~40s per tank)!
            let drain = (work * 2.8e-6) + 0.35 * DT;
            ag.energy = (ag.energy - drain).max(0.0);
        }

        // Integrate & enforce 3D aquarium walls + BOTH 3D goals!
        for (bi, b) in self.bodies.iter_mut().enumerate() {
            let sp = b.v.len();
            let cap = if b.is_ball { 680.0 } else { 360.0 };
            if sp > cap { b.v = b.v.scale(cap / sp); }
            let wsp = b.w.len();
            if wsp > 16.0 { b.w = b.w.scale(16.0 / wsp); }
            b.p = b.p.add(b.v.scale(DT));
            b.q = b.q.integrate(b.w, DT);
            b.update_world_inertia();

            let rad = if b.is_sphere { b.r } else { b.hy.min(b.hz).max(3.0) + 1.5 };
            let in_goal_mouth = b.is_ball
                && (b.p.y - TANK_Y * 0.5).abs() < GOAL_HALF_Y - rad * 0.35
                && b.p.z.abs() < GOAL_HALF_Z - rad * 0.35;
            let mut hit_w = false;
            let rest = if b.is_ball { 0.84 } else { 0.65 };
            if !in_goal_mouth {
                if b.p.x < -HALF_X + rad { b.p.x = -HALF_X + rad; if b.v.x < 0.0 { b.v.x *= -rest; } hit_w = true; }
                if b.p.x >  HALF_X - rad { b.p.x =  HALF_X - rad; if b.v.x > 0.0 { b.v.x *= -rest; } hit_w = true; }
            }
            if b.p.y < rad { b.p.y = rad; if b.v.y < 0.0 { b.v.y *= -rest; } hit_w = true; }
            if b.p.y > TANK_Y - rad { b.p.y = TANK_Y - rad; if b.v.y > 0.0 { b.v.y *= -rest; } hit_w = true; }
            if b.p.z < -HALF_Z + rad { b.p.z = -HALF_Z + rad; if b.v.z < 0.0 { b.v.z *= -rest; } hit_w = true; }
            if b.p.z >  HALF_Z - rad { b.p.z =  HALF_Z - rad; if b.v.z > 0.0 { b.v.z *= -rest; } hit_w = true; }

            // Rocket-League 45-degree beveled 3D corners: deflects balls & swimmers smoothly back into play!
            if !in_goal_mouth {
                let s2 = std::f64::consts::FRAC_1_SQRT_2;
                // 1) Vertical X-Z corners (all 4 corners of the aquarium)
                let lim_xz = HALF_X + HALF_Z - BEVEL - rad * 1.414;
                let sum_xz = b.p.x.abs() + b.p.z.abs();
                if sum_xz > lim_xz {
                    let sx = if b.p.x >= 0.0 { 1.0 } else { -1.0 };
                    let sz = if b.p.z >= 0.0 { 1.0 } else { -1.0 };
                    let nx = -sx * s2;
                    let nz = -sz * s2;
                    let pen = (sum_xz - lim_xz) * s2;
                    b.p.x += nx * pen;
                    b.p.z += nz * pen;
                    let vn = b.v.x * nx + b.v.z * nz;
                    if vn < 0.0 {
                        b.v.x -= (1.0 + rest) * vn * nx;
                        b.v.z -= (1.0 + rest) * vn * nz;
                    }
                    hit_w = true;
                }
                // 2) Floor/ceiling-to-side-wall Z-Y bevels
                let yc = b.p.y - TANK_Y * 0.5;
                let lim_zy = HALF_Z + TANK_Y * 0.5 - BEVEL * 0.80 - rad * 1.414;
                let sum_zy = b.p.z.abs() + yc.abs();
                if sum_zy > lim_zy {
                    let sz = if b.p.z >= 0.0 { 1.0 } else { -1.0 };
                    let sy = if yc >= 0.0 { 1.0 } else { -1.0 };
                    let nz = -sz * s2;
                    let ny = -sy * s2;
                    let pen = (sum_zy - lim_zy) * s2;
                    b.p.z += nz * pen;
                    b.p.y += ny * pen;
                    let vn = b.v.z * nz + b.v.y * ny;
                    if vn < 0.0 {
                        b.v.z -= (1.0 + rest) * vn * nz;
                        b.v.y -= (1.0 + rest) * vn * ny;
                    }
                    hit_w = true;
                }
                // 3) Floor/ceiling-to-end-wall X-Y bevels (outside goal mouth)
                let lim_xy = HALF_X + TANK_Y * 0.5 - BEVEL * 0.72 - rad * 1.414;
                let sum_xy = b.p.x.abs() + yc.abs();
                if sum_xy > lim_xy {
                    let sx = if b.p.x >= 0.0 { 1.0 } else { -1.0 };
                    let sy = if yc >= 0.0 { 1.0 } else { -1.0 };
                    let nx = -sx * s2;
                    let ny = -sy * s2;
                    let pen = (sum_xy - lim_xy) * s2;
                    b.p.x += nx * pen;
                    b.p.y += ny * pen;
                    let vn = b.v.x * nx + b.v.y * ny;
                    if vn < 0.0 {
                        b.v.x -= (1.0 + rest) * vn * nx;
                        b.v.y -= (1.0 + rest) * vn * ny;
                    }
                    hit_w = true;
                }
            }

            if hit_w && b.owner >= 0 {
                let oi = b.owner as usize;
                if oi < self.agents.len() && bi == self.agents[oi].body_start {
                    self.agents[oi].touch_wall = 1.0;
                }
            }
        }

        // 1) All creature parts vs 3D Soccer Ball
        let bi = self.ball_idx;
        for pi in 0..bi {
            let owner = self.bodies[pi].owner;
            let (left, right) = self.bodies.split_at_mut(bi);
            let imp = resolve_body_vs_sphere_3d(&mut left[pi], &mut right[0], 0.72);
            if imp > 0.0 && owner >= 0 {
                self.agents[owner as usize].touch_ball_imp += imp;
            }
        }

        // 2) Creature-vs-Creature 3D body collisions (each creature's head vs other creatures' bodies!)
        let head_indices: [usize; N_AGENTS] = [
            self.agents[0].body_start,
            self.agents[1].body_start,
            self.agents[2].body_start,
            self.agents[3].body_start,
        ];
        for ai in 0..N_AGENTS {
            let hi = head_indices[ai];
            for pi in 0..bi {
                if self.bodies[pi].owner == ai as i32 { continue; }
                if pi < hi {
                    let (left, right) = self.bodies.split_at_mut(hi);
                    resolve_body_vs_sphere_3d(&mut left[pi], &mut right[0], 0.55);
                } else if pi > hi {
                    let (left, right) = self.bodies.split_at_mut(pi);
                    resolve_body_vs_sphere_3d(&mut right[0], &mut left[hi], 0.55);
                }
            }
        }
    }

    pub fn fill_motor_obs(&self, ai: usize, out: &mut [f32]) {
        for x in out.iter_mut() { *x = 0.0; }
        let ag = &self.agents[ai];
        let head = &self.bodies[ag.body_start];
        let v_loc = head.q.inv_rot(head.v);
        let w_loc = head.q.inv_rot(head.w);
        let up_loc = head.q.inv_rot(V3::new(0.0, 1.0, 0.0));
        out[0] = clamp(v_loc.x / 160.0, -2.5, 2.5) as f32;
        out[1] = clamp(v_loc.y / 160.0, -2.5, 2.5) as f32;
        out[2] = clamp(v_loc.z / 160.0, -2.5, 2.5) as f32;
        out[3] = clamp(w_loc.x / 6.0, -2.5, 2.5) as f32;
        out[4] = clamp(w_loc.y / 6.0, -2.5, 2.5) as f32;
        out[5] = clamp(w_loc.z / 6.0, -2.5, 2.5) as f32;
        out[6] = up_loc.x as f32;
        out[7] = up_loc.y as f32;
        out[8] = up_loc.z as f32;
        out[9] = clamp(ag.cmd[0], -1.0, 1.0) as f32;
        out[10] = clamp(ag.cmd[1], -1.0, 1.0) as f32;
        out[11] = clamp(ag.cmd[2], -1.0, 1.0) as f32;
        out[12] = clamp(ag.cmd[3], 0.0, 1.0) as f32;
        out[13] = (2.0 * PI * 1.6 * self.t).sin() as f32;
        out[14] = (2.0 * PI * 1.6 * self.t).cos() as f32;
        out[15] = (2.0 * PI * 2.4 * self.t).sin() as f32;
        out[16] = (2.0 * PI * 2.4 * self.t).cos() as f32;
        for (mi, &jidx) in ag.motor_joints.iter().take(10).enumerate() {
            let j = &self.joints[jidx];
            let a = &self.bodies[j.a_idx];
            let b = &self.bodies[j.b_idx];
            let q_rel = a.q.conj().mul(b.q);
            let mut q_err = j.q_ref.conj().mul(q_rel);
            if q_err.w < 0.0 { q_err = Quat { w: -q_err.w, x: -q_err.x, y: -q_err.y, z: -q_err.z }; }
            let tp = V3::new(q_err.x, q_err.y, q_err.z).dot(j.axis_local);
            let rel_a = wrap(2.0 * tp.atan2(q_err.w));
            out[17 + mi] = clamp(rel_a / (PI * 0.5), -1.5, 1.5) as f32;
        }
        out[27] = ag.touch_wall as f32;
    }

    pub fn fill_team_obs(&self, ai: usize, out: &mut [f32]) {
        for x in out.iter_mut() { *x = 0.0; }
        let ag = &self.agents[ai];
        let head = &self.bodies[ag.body_start];
        let ball = &self.bodies[self.ball_idx];
        let attack_sign = if ag.team == 0 { 1.0 } else { -1.0 };

        let v_loc = head.q.inv_rot(head.v);
        let w_loc = head.q.inv_rot(head.w);
        let up_loc = head.q.inv_rot(V3::new(0.0, 1.0, 0.0));
        let fwd_w = head.q.rot(V3::new(1.0, 0.0, 0.0));

        // 0..15: Self 3D ego kinematics + tank coords (team-canonical X) + energy + limp + impact
        out[0] = clamp(v_loc.x / 180.0, -2.5, 2.5) as f32;
        out[1] = clamp(v_loc.y / 180.0, -2.5, 2.5) as f32;
        out[2] = clamp(v_loc.z / 180.0, -2.5, 2.5) as f32;
        out[3] = clamp(w_loc.x / 6.0, -2.5, 2.5) as f32;
        out[4] = clamp(w_loc.y / 6.0, -2.5, 2.5) as f32;
        out[5] = clamp(w_loc.z / 6.0, -2.5, 2.5) as f32;
        out[6] = up_loc.x as f32;
        out[7] = up_loc.y as f32;
        out[8] = up_loc.z as f32;
        out[9] = (fwd_w.x * attack_sign) as f32;
        out[10] = fwd_w.y as f32;
        out[11] = clamp((head.p.x * attack_sign) / HALF_X, -1.0, 1.0) as f32;
        out[12] = clamp((head.p.y - TANK_Y * 0.5) / (TANK_Y * 0.5), -1.0, 1.0) as f32;
        out[13] = (ag.energy / MAX_ENERGY) as f32;
        out[14] = if ag.energy < 15.0 { 1.0 } else { 0.0 };

        // 15..25: 3D Soccer Ball (ego unit dir, dist, ego vel, 14px-behind-ball attack dir)
        let b_loc = head.q.inv_rot(ball.p.sub(head.p));
        let bd = b_loc.len();
        let ub = if bd > 1e-6 { b_loc.scale(1.0 / bd) } else { V3::new(1.0, 0.0, 0.0) };
        let bv_loc = head.q.inv_rot(ball.v);
        out[15] = ub.x as f32; out[16] = ub.y as f32; out[17] = ub.z as f32;
        out[18] = clamp(bd / 500.0, 0.0, 2.5) as f32;
        out[19] = clamp(bv_loc.x / 250.0, -2.5, 2.5) as f32;
        out[20] = clamp(bv_loc.y / 250.0, -2.5, 2.5) as f32;
        out[21] = clamp(bv_loc.z / 250.0, -2.5, 2.5) as f32;

        let enemy_goal = V3::new(attack_sign * HALF_X, TANK_Y * 0.5, 0.0);
        let own_goal = V3::new(-attack_sign * HALF_X, TANK_Y * 0.5, 0.0);
        let to_g = enemy_goal.sub(ball.p).norm();
        let atk = ball.p.sub(to_g.scale(14.0));
        let a_loc = head.q.inv_rot(atk.sub(head.p));
        let ua = a_loc.norm();
        out[22] = ua.x as f32; out[23] = ua.y as f32; out[24] = ua.z as f32;

        // 25..33: Enemy Goal & Own Goal (ego unit dir + dist)
        let eg_loc = head.q.inv_rot(enemy_goal.sub(head.p));
        let egd = eg_loc.len();
        let ueg = eg_loc.norm();
        out[25] = ueg.x as f32; out[26] = ueg.y as f32; out[27] = ueg.z as f32;
        out[28] = clamp(egd / 800.0, 0.0, 2.0) as f32;

        let og_loc = head.q.inv_rot(own_goal.sub(head.p));
        let ogd = og_loc.len();
        let uog = og_loc.norm();
        out[29] = uog.x as f32; out[30] = uog.y as f32; out[31] = uog.z as f32;
        out[32] = clamp(ogd / 800.0, 0.0, 2.0) as f32;

        // 33..43: Teammate (ego dir, dist, ego vel, energy, 2 bioluminescent light channels!)
        let mate_i = ai ^ 1;
        let mate = &self.agents[mate_i];
        let mh = &self.bodies[mate.body_start];
        let ml = head.q.inv_rot(mh.p.sub(head.p));
        let md = ml.len();
        let um = ml.norm();
        let mv = head.q.inv_rot(mh.v);
        out[33] = um.x as f32; out[34] = um.y as f32; out[35] = um.z as f32;
        out[36] = clamp(md / 600.0, 0.0, 2.0) as f32;
        out[37] = clamp(mv.x / 180.0, -2.5, 2.5) as f32;
        out[38] = clamp(mv.y / 180.0, -2.5, 2.5) as f32;
        out[39] = clamp(mv.z / 180.0, -2.5, 2.5) as f32;
        out[40] = (mate.energy / MAX_ENERGY) as f32;
        out[41] = mate.lights[0] as f32;
        out[42] = mate.lights[1] as f32;

        // 43..59: 2 Opponents (2 x 8: ego dir, dist, vel_x/y, energy, light_0)
        let opp_base = if ag.team == 0 { 2 } else { 0 };
        for k in 0..2 {
            let oi = opp_base + k;
            let op = &self.agents[oi];
            let oh = &self.bodies[op.body_start];
            let ol = head.q.inv_rot(oh.p.sub(head.p));
            let od = ol.len();
            let uo = ol.norm();
            let ov = head.q.inv_rot(oh.v);
            let base = 43 + k * 8;
            out[base] = uo.x as f32; out[base + 1] = uo.y as f32; out[base + 2] = uo.z as f32;
            out[base + 3] = clamp(od / 600.0, 0.0, 2.0) as f32;
            out[base + 4] = clamp(ov.x / 180.0, -2.5, 2.5) as f32;
            out[base + 5] = clamp(ov.y / 180.0, -2.5, 2.5) as f32;
            out[base + 6] = (op.energy / MAX_ENERGY) as f32;
            out[base + 7] = op.lights[0] as f32;
        }

        // 59..64: Nearest active 3D Nutrient Boost Pod (ego dir, dist, active flag)
        let mut best_d = 1e9;
        let mut best_p = V3::zero();
        let mut found = 0.0f32;
        for pod in &self.pods {
            if pod.cooldown <= 0.0 {
                let d = pod.p.sub(head.p).len();
                if d < best_d { best_d = d; best_p = pod.p; found = 1.0; }
            }
        }
        if found > 0.5 {
            let pl = head.q.inv_rot(best_p.sub(head.p));
            let up = pl.norm();
            out[59] = up.x as f32; out[60] = up.y as f32; out[61] = up.z as f32;
            out[62] = clamp(best_d / 600.0, 0.0, 2.0) as f32;
            out[63] = 1.0;
        }

        // 64..68: Score diff, time left, self lights
        let my_sc = if ag.team == 0 { self.score_blue - self.score_red } else { self.score_red - self.score_blue };
        out[64] = clamp((my_sc as f64) / 3.0, -1.5, 1.5) as f32;
        out[65] = clamp((self.max_t - self.t) / self.max_t, 0.0, 1.0) as f32;
        out[66] = ag.lights[0] as f32;
        out[67] = ag.lights[1] as f32;

        // 68..72: Full 3D side-wall awareness! [tank_z, nearest_wall_prox (0..1), touch_wall, scenario_norm]
        let dx_w = (HALF_X - head.p.x.abs()).max(0.0);
        let dy_w = head.p.y.min(TANK_Y - head.p.y).max(0.0);
        let dz_w = (HALF_Z - head.p.z.abs()).max(0.0);
        let min_w = dx_w.min(dy_w).min(dz_w);
        out[68] = clamp((head.p.z * attack_sign) / HALF_Z, -1.0, 1.0) as f32;
        out[69] = clamp(1.0 - min_w / 110.0, 0.0, 1.0) as f32;
        out[70] = ag.touch_wall as f32;
        out[71] = (self.scenario as f32) / 6.0;
    }

    pub fn step(&mut self, roster: &[Vec<CPart3D>; N_AGENTS], motor_acts: &[f32; N_AGENTS * MAX_MOTORS_PER], shaping_w: f64) -> ([f32; N_AGENTS], bool) {
        let mut rews = [0.0f32; N_AGENTS];
        if self.done { return (rews, true); }

        // Handle short post-goal celebration freeze before kickoff reset
        if self.goal_pause > 0.0 {
            self.goal_pause -= (DECIDE_EVERY as f64) / HZ;
            if self.goal_pause <= 0.0 {
                self.last_scorer_team = -1;
                self.reset_positions(roster);
            }
            return (rews, self.done);
        }

        // Apply motor inputs + sharper limp-home torque floor (0.28) when energy < 15 so boost economy matters!
        for ai in 0..N_AGENTS {
            let ag = &mut self.agents[ai];
            let limp = ag.energy < 15.0;
            if limp { ag.limp_steps += 1; }
            let tscale = if limp { 0.28 } else { 1.0 };
            ag.touch_ball_imp = 0.0;
            ag.touch_wall = 0.0;
            let base = ai * MAX_MOTORS_PER;
            for (mi, &jidx) in ag.motor_joints.iter().enumerate() {
                let raw = clamp(motor_acts[base + mi] as f64, -1.0, 1.0);
                let prev = ag.prev_act[mi];
                let tgt = prev + 0.60 * (raw - prev);
                ag.prev_act[mi] = tgt;
                self.joints[jidx].input = tgt;
                self.joints[jidx].torque_scale = tscale;
            }
        }

        for _ in 0..DECIDE_EVERY {
            for _ in 0..SUB { self.step_sub(); }
            self.t += 1.0 / HZ;
        }
        self.steps += 1;

        // Update 3D Nutrient Boost Pods & pickups (stronger low-energy reward to cure Exhausted-Shark Paradox!)
        let dt_dec = (DECIDE_EVERY as f64) / HZ;
        for pod in &mut self.pods {
            if pod.cooldown > 0.0 {
                pod.cooldown = (pod.cooldown - dt_dec).max(0.0);
                continue;
            }
            for ai in 0..N_AGENTS {
                let hp = self.bodies[self.agents[ai].body_start].p;
                if hp.sub(pod.p).len() < POD_RADIUS {
                    let ag = &mut self.agents[ai];
                    let need = (MAX_ENERGY - ag.energy) / MAX_ENERGY;
                    ag.energy = (ag.energy + POD_REFILL).min(MAX_ENERGY);
                    ag.pods_grabbed += 1;
                    pod.cooldown = POD_RESPAWN_T;
                    let pod_w = shaping_w.max(0.35);
                    rews[ai] += (pod_w * (0.45 + 2.10 * need)) as f32;
                    break;
                }
            }
        }

        // V4 Zero-Forcefield Shaping (annealable via shaping_w) + 3D Goal Detection!
        let bp = self.bodies[self.ball_idx].p;
        let bv = self.bodies[self.ball_idx].v;
        let ball_spd = bv.len();
        let ball_dx = clamp(bp.x - self.prev_ball_x, -90.0, 90.0);
        self.prev_ball_x = bp.x;

        if shaping_w > 1e-6 {
            for ai in 0..N_AGENTS {
                let ag = &mut self.agents[ai];
                let attack_sign = if ag.team == 0 { 1.0 } else { -1.0 };
                let hp = self.bodies[ag.body_start].p;
                let hv = self.bodies[ag.body_start].v;
                let hq = self.bodies[ag.body_start].q;
                let enemy_goal = V3::new(attack_sign * HALF_X, TANK_Y * 0.5, 0.0);
                let to_g = enemy_goal.sub(bp).norm();
                let atk = bp.sub(to_g.scale(14.0));
                let d_atk = atk.sub(hp).len();
                let app_prog = clamp(ag.prev_atk_d - d_atk, -35.0, 35.0);
                ag.prev_atk_d = d_atk;

                let bdir = bp.sub(hp).norm();
                let v_to_b = hv.dot(bdir);
                let nose_to_b = hq.rot(V3::new(1.0, 0.0, 0.0)).dot(bdir);

                let mut r = 0.0;
                r += 0.025 * (ball_dx * attack_sign);
                r += 0.008 * app_prog;
                r += 0.004 * clamp(v_to_b / 130.0, 0.0, 1.5) * nose_to_b.max(0.0);
                if ag.energy < 15.0 {
                    r -= 0.006; // gentle metabolic exhaustion pressure
                }
                // Gentle anti-wall-scraping & corner-jam feedback (teaches clean wall peels!)
                if ag.touch_wall > 0.5 {
                    let hspd = hv.len();
                    r -= if hspd < 38.0 { 0.032 } else { 0.014 };
                }
                if ag.touch_ball_imp > 10.0 {
                    let imp_f = ag.touch_ball_imp.min(200.0) / 200.0;
                    let bv_to_g = bv.dot(to_g);
                    let shot_align = if ball_spd > 10.0 { bv_to_g / ball_spd } else { 0.0 };
                    r += 0.08 * imp_f;
                    if bv_to_g > 30.0 {
                        r += 0.85 * imp_f * shot_align.max(0.0);
                    } else if bv_to_g < -40.0 {
                        r -= 0.25 * imp_f * (-shot_align).max(0.0);
                    }
                    if bv_to_g > 115.0 && shot_align > 0.65 {
                        r += 0.60;
                    }
                }
                rews[ai] += (shaping_w * r) as f32;
            }
        }

        // Goal check (+X Red goal -> Blue scores; -X Blue goal -> Red scores)
        let mut scored_now = false;
        if bp.x > HALF_X + 6.0 {
            self.score_blue += 1;
            self.last_scorer_team = 0;
            self.goal_pause = 1.25;
            rews[0] += 15.0; rews[1] += 15.0;
            rews[2] -= 15.0; rews[3] -= 15.0;
            scored_now = true;
        } else if bp.x < -HALF_X - 6.0 {
            self.score_red += 1;
            self.last_scorer_team = 1;
            self.goal_pause = 1.25;
            rews[2] += 15.0; rews[3] += 15.0;
            rews[0] -= 15.0; rews[1] -= 15.0;
            scored_now = true;
        }

        // Solo 1v0 striker drills end immediately on a scored goal for rapid curriculum cycling!
        let is_solo = self.scenario == SCENARIO_1V0_EASY || self.scenario == SCENARIO_1V0_HARD;
        let ot_cap = if is_solo { self.max_t } else { self.max_t + 25.0 };
        let in_ot = self.t >= self.max_t;
        let end_now = (is_solo && scored_now)
            || (in_ot && self.score_blue != self.score_red)
            || (in_ot && scored_now)
            || (self.t >= ot_cap);
        if end_now {
            self.done = true;
            let b_win = self.score_blue > self.score_red;
            let r_win = self.score_red > self.score_blue;
            rews[0] += if b_win { 10.0 } else { -10.0 };
            rews[1] += if b_win { 10.0 } else { -10.0 };
            rews[2] += if r_win { 10.0 } else { -10.0 };
            rews[3] += if r_win { 10.0 } else { -10.0 };
        }
        (rews, self.done)
    }

    pub fn write_render_state(&self, out: &mut [f32]) -> usize {
        // Layout:
        //   [bodies_count * 7: px,py,pz,qw,qx,qy,qz] (creatures 0..3 + ball at ball_idx)
        //   [N_PODS * 4: px,py,pz,active(0/1)]
        //   [N_AGENTS * 3: energy_frac, light0, light1]
        //   [4: score_blue, score_red, last_scorer_team, t]
        let mut idx = 0;
        for b in &self.bodies {
            out[idx] = b.p.x as f32; out[idx + 1] = b.p.y as f32; out[idx + 2] = b.p.z as f32;
            out[idx + 3] = b.q.w as f32; out[idx + 4] = b.q.x as f32; out[idx + 5] = b.q.y as f32; out[idx + 6] = b.q.z as f32;
            idx += 7;
        }
        for pod in &self.pods {
            out[idx] = pod.p.x as f32; out[idx + 1] = pod.p.y as f32; out[idx + 2] = pod.p.z as f32;
            out[idx + 3] = if pod.cooldown <= 0.0 { 1.0 } else { 0.0 };
            idx += 4;
        }
        for ag in &self.agents {
            out[idx] = (ag.energy / MAX_ENERGY) as f32;
            out[idx + 1] = ag.lights[0] as f32;
            out[idx + 2] = ag.lights[1] as f32;
            idx += 3;
        }
        out[idx] = self.score_blue as f32;
        out[idx + 1] = self.score_red as f32;
        out[idx + 2] = self.last_scorer_team as f32;
        out[idx + 3] = self.t as f32;
        idx + 4
    }
}

pub struct VecTeam3D {
    roster: [Vec<CPart3D>; N_AGENTS],
    envs: Vec<Team3DEnv>,
    max_t: f64,
    shaping_w: f64,
}

#[no_mangle]
pub extern "C" fn t3d_create(
    n_envs: i32,
    max_t: f32,
    n_parts_ptr: *const i32,
    parts_flat: *const CPart3D,
) -> *mut VecTeam3D {
    let counts = unsafe { std::slice::from_raw_parts(n_parts_ptr, N_AGENTS) };
    let total: usize = counts.iter().map(|&c| c as usize).sum();
    let flat = unsafe { std::slice::from_raw_parts(parts_flat, total) };
    let mut off = 0;
    let mut rvec: Vec<Vec<CPart3D>> = Vec::with_capacity(N_AGENTS);
    for &c in counts {
        let cu = c as usize;
        rvec.push(flat[off..off + cu].to_vec());
        off += cu;
    }
    let roster: [Vec<CPart3D>; N_AGENTS] = rvec.try_into().ok().unwrap();
    let mut envs = Vec::with_capacity(n_envs as usize);
    for i in 0..(n_envs as usize) {
        let mut e = Team3DEnv::new();
        e.reset(&roster, (i as u64) + 1, max_t as f64);
        envs.push(e);
    }
    Box::into_raw(Box::new(VecTeam3D { roster, envs, max_t: max_t as f64, shaping_w: 1.0 }))
}

#[no_mangle]
pub extern "C" fn t3d_destroy(ptr: *mut VecTeam3D) {
    if !ptr.is_null() { unsafe { drop(Box::from_raw(ptr)); } }
}

#[no_mangle]
pub extern "C" fn t3d_set_shaping_weight(ptr: *mut VecTeam3D, w: f32) {
    let v = unsafe { &mut *ptr };
    v.shaping_w = (w as f64).clamp(0.0, 2.0);
}

#[no_mangle]
pub extern "C" fn t3d_set_scenario(ptr: *mut VecTeam3D, env_i: i32, scenario: i32) {
    let v = unsafe { &mut *ptr };
    if env_i < 0 {
        for e in &mut v.envs { e.scenario = scenario; }
    } else if (env_i as usize) < v.envs.len() {
        v.envs[env_i as usize].scenario = scenario;
    }
}

#[no_mangle]
pub extern "C" fn t3d_reset_all(ptr: *mut VecTeam3D, seed_base: u64, obs_out: *mut f32) {
    let v = unsafe { &mut *ptr };
    let n = v.envs.len();
    let roster = &v.roster;
    let max_t = v.max_t;
    let obs_all = unsafe { std::slice::from_raw_parts_mut(obs_out, n * N_AGENTS * TEAM_OBS_DIM) };
    v.envs.par_iter_mut().zip(obs_all.par_chunks_mut(N_AGENTS * TEAM_OBS_DIM)).enumerate().for_each(|(i, (e, o))| {
        e.reset(roster, seed_base + (i as u64) * 37 + 1, max_t);
        for ai in 0..N_AGENTS {
            e.fill_team_obs(ai, &mut o[ai * TEAM_OBS_DIM..(ai + 1) * TEAM_OBS_DIM]);
        }
    });
}

#[no_mangle]
pub extern "C" fn t3d_reset_one(ptr: *mut VecTeam3D, env_i: i32, seed: u64, obs_out: *mut f32) {
    let v = unsafe { &mut *ptr };
    let ei = env_i as usize;
    if ei >= v.envs.len() { return; }
    let max_t = v.max_t;
    v.envs[ei].reset(&v.roster, seed, max_t);
    let o = unsafe { std::slice::from_raw_parts_mut(obs_out, N_AGENTS * TEAM_OBS_DIM) };
    for ai in 0..N_AGENTS {
        v.envs[ei].fill_team_obs(ai, &mut o[ai * TEAM_OBS_DIM..(ai + 1) * TEAM_OBS_DIM]);
    }
}

#[no_mangle]
pub extern "C" fn t3d_stagger_clocks(ptr: *mut VecTeam3D, obs_out: *mut f32) {
    let v = unsafe { &mut *ptr };
    let n = v.envs.len();
    let max_t = v.max_t;
    let obs_all = unsafe { std::slice::from_raw_parts_mut(obs_out, n * N_AGENTS * TEAM_OBS_DIM) };
    for (i, e) in v.envs.iter_mut().enumerate() {
        // Stagger initial match clocks across [0, 0.75 * max_t) so terminal match rewards
        // arrive smoothly on every PPO rollout instead of all at once!
        e.t = max_t * 0.75 * ((i as f64) / (n.max(1) as f64));
        let base = i * N_AGENTS * TEAM_OBS_DIM;
        for ai in 0..N_AGENTS {
            e.fill_team_obs(ai, &mut obs_all[base + ai * TEAM_OBS_DIM..base + (ai + 1) * TEAM_OBS_DIM]);
        }
    }
}

#[no_mangle]
pub extern "C" fn t3d_set_cmds_lights(ptr: *mut VecTeam3D, cmds_in: *const f32, lights_in: *const f32) {
    let v = unsafe { &mut *ptr };
    let n = v.envs.len();
    let cmds = unsafe { std::slice::from_raw_parts(cmds_in, n * N_AGENTS * 4) };
    let lights = unsafe { std::slice::from_raw_parts(lights_in, n * N_AGENTS * 2) };
    for (ei, e) in v.envs.iter_mut().enumerate() {
        for ai in 0..N_AGENTS {
            let cb = (ei * N_AGENTS + ai) * 4;
            let lb = (ei * N_AGENTS + ai) * 2;
            e.agents[ai].cmd = [cmds[cb] as f64, cmds[cb + 1] as f64, cmds[cb + 2] as f64, cmds[cb + 3] as f64];
            e.agents[ai].lights = [clamp(lights[lb] as f64, -1.0, 1.0), clamp(lights[lb + 1] as f64, -1.0, 1.0)];
        }
    }
}

#[no_mangle]
pub extern "C" fn t3d_motor_obs_all(ptr: *const VecTeam3D, out: *mut f32) {
    let v = unsafe { &*ptr };
    let n = v.envs.len();
    let buf = unsafe { std::slice::from_raw_parts_mut(out, n * N_AGENTS * MOTOR_OBS_DIM) };
    v.envs.par_iter().zip(buf.par_chunks_mut(N_AGENTS * MOTOR_OBS_DIM)).for_each(|(e, o)| {
        for ai in 0..N_AGENTS {
            e.fill_motor_obs(ai, &mut o[ai * MOTOR_OBS_DIM..(ai + 1) * MOTOR_OBS_DIM]);
        }
    });
}

#[no_mangle]
pub extern "C" fn t3d_step_all(
    ptr: *mut VecTeam3D,
    motor_acts_in: *const f32,
    obs_out: *mut f32,
    rew_out: *mut f32,
    done_out: *mut i32,
) {
    let v = unsafe { &mut *ptr };
    let n = v.envs.len();
    let roster = &v.roster;
    let shaping_w = v.shaping_w;
    let acts = unsafe { std::slice::from_raw_parts(motor_acts_in, n * N_AGENTS * MAX_MOTORS_PER) };
    let obs_all = unsafe { std::slice::from_raw_parts_mut(obs_out, n * N_AGENTS * TEAM_OBS_DIM) };
    let rews_all = unsafe { std::slice::from_raw_parts_mut(rew_out, n * N_AGENTS) };
    let dones = unsafe { std::slice::from_raw_parts_mut(done_out, n) };

    v.envs.par_iter_mut()
        .zip(obs_all.par_chunks_mut(N_AGENTS * TEAM_OBS_DIM))
        .zip(rews_all.par_chunks_mut(N_AGENTS))
        .zip(dones.par_iter_mut())
        .enumerate()
        .for_each(|(ei, (((e, o), r), d))| {
            let mut a_arr = [0.0f32; N_AGENTS * MAX_MOTORS_PER];
            let ab = ei * N_AGENTS * MAX_MOTORS_PER;
            a_arr.copy_from_slice(&acts[ab..ab + N_AGENTS * MAX_MOTORS_PER]);
            let (rw, dn) = e.step(roster, &a_arr, shaping_w);
            r.copy_from_slice(&rw);
            *d = if dn { 1 } else { 0 };
            for ai in 0..N_AGENTS {
                e.fill_team_obs(ai, &mut o[ai * TEAM_OBS_DIM..(ai + 1) * TEAM_OBS_DIM]);
            }
        });
}

#[no_mangle]
pub extern "C" fn t3d_render_state(ptr: *const VecTeam3D, env_i: i32, out: *mut f32) -> i32 {
    let v = unsafe { &*ptr };
    let e = &v.envs[env_i as usize];
    let cap = e.bodies.len() * 7 + N_PODS * 4 + N_AGENTS * 3 + 4;
    let buf = unsafe { std::slice::from_raw_parts_mut(out, cap) };
    e.write_render_state(buf) as i32
}

#[no_mangle]
pub extern "C" fn t3d_match_stats(ptr: *const VecTeam3D, out: *mut f32) {
    // Per env (6 floats): [score_blue, score_red, blue_pods, red_pods, mean_limp_frac, t]
    let v = unsafe { &*ptr };
    let s = unsafe { std::slice::from_raw_parts_mut(out, v.envs.len() * 6) };
    for (i, e) in v.envs.iter().enumerate() {
        let b = i * 6;
        s[b] = e.score_blue as f32;
        s[b + 1] = e.score_red as f32;
        s[b + 2] = (e.agents[0].pods_grabbed + e.agents[1].pods_grabbed) as f32;
        s[b + 3] = (e.agents[2].pods_grabbed + e.agents[3].pods_grabbed) as f32;
        let limp: i32 = e.agents.iter().map(|a| a.limp_steps).sum();
        s[b + 4] = (limp as f32) / ((e.steps.max(1) * (N_AGENTS as i32)) as f32);
        s[b + 5] = e.t as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mini_swimmer() -> Vec<CPart3D> {
        let mut p = Vec::new();
        p.push(CPart3D {
            shape: 0, parent_idx: -1, jtype: 0, lx: 24.0, ly: 24.0, lz: 24.0, r: 12.0,
            ax: 0.0, ay: 0.0, az: 0.0, bx: 0.0, by: 0.0, bz: 0.0,
            ux: 0.0, uy: 1.0, uz: 0.0, ref_deg: 0.0, min_deg: 0.0, max_deg: 0.0,
            torque: 0.0, speed: 0.0, density: 1.3, bounce: 1.0,
        });
        for i in 0..4 {
            p.push(CPart3D {
                shape: 1, parent_idx: i as i32, jtype: 2, lx: 20.0, ly: 15.0 + (i as f32) * 2.0, lz: 3.5, r: 0.0,
                ax: if i == 0 { -12.0 } else { -10.0 }, ay: 0.0, az: 0.0, bx: 10.0, by: 0.0, bz: 0.0,
                ux: 0.0, uy: 1.0, uz: 0.0, ref_deg: 0.0, min_deg: -48.0, max_deg: 48.0,
                torque: 3.5, speed: 6.0, density: 0.85, bounce: 0.9,
            });
        }
        p
    }

    #[test]
    fn test_2v2_3d_match_stability_and_energy() {
        let s = mini_swimmer();
        let roster = [s.clone(), s.clone(), s.clone(), s];
        let mut env = Team3DEnv::new();
        env.reset(&roster, 42, 45.0);
        let mut acts = [0.0f32; N_AGENTS * MAX_MOTORS_PER];
        let mut obs = [0.0f32; TEAM_OBS_DIM];
        let mut mobs = [0.0f32; MOTOR_OBS_DIM];
        for step in 0..100 {
            let t = (step as f64) * 0.05;
            for ai in 0..N_AGENTS {
                for k in 0..4 {
                    acts[ai * MAX_MOTORS_PER + k] = (2.0 * PI * 1.6 * t - (k as f64) * 0.8).sin() as f32;
                }
            }
            let (r, _) = env.step(&roster, &acts, 1.0);
            for x in r { assert!(x.is_finite()); }
            for ai in 0..N_AGENTS {
                env.fill_team_obs(ai, &mut obs);
                env.fill_motor_obs(ai, &mut mobs);
                for x in obs { assert!(x.is_finite()); }
                for x in mobs { assert!(x.is_finite()); }
            }
        }
        assert!(env.agents[0].energy < MAX_ENERGY, "Swimming should burn real mechanical energy");
        for b in &env.bodies {
            assert!(b.p.x.is_finite() && b.p.y.is_finite() && b.p.z.is_finite());
        }
    }
}
