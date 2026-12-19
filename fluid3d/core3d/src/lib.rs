//! BattleBench Fluid 3D — Articulated 3D Hydrodynamic Swimming & Underwater Soccer Prototype
//! Zero free lunches:
//!   - True 3D rigid bodies (Vec3 pos/vel/ang_vel, Quat orientation, full 3x3 world inertia tensor)
//!   - Exact 3D twist-swing hinge joints (rigid welds + motorized 1-axis hinges around any 3D axis)
//!   - True 3D anisotropic fluid drag proportional to each segment's 3 projected face areas (Ax, Ay, Az)
//!   - 3D aquarium tank (X=length 900, Y=height 420, Z=width 540) with 3D goals & spinning 3D soccer ball
//!   - Multi-core parallel stepping via rayon for fast 3D swimming + 3D soccer training!

use rayon::prelude::*;
use std::f64::consts::PI;

pub const TANK_X: f64 = 900.0; // [-450, +450] (Blue goal at -450, Red goal at +450)
pub const TANK_Y: f64 = 420.0; // [0, 420]     (Floor at 0, Surface at 420)
pub const TANK_Z: f64 = 540.0; // [-270, +270] (Left/Right walls)
pub const HALF_X: f64 = TANK_X * 0.5;
pub const HALF_Z: f64 = TANK_Z * 0.5;
pub const GOAL_HALF_Y: f64 = 105.0; // Goal centered at y = TANK_Y * 0.5 = 210
pub const GOAL_HALF_Z: f64 = 125.0;
pub const BALL_R: f64 = 22.0;

pub const HZ: f64 = 60.0;
pub const SUB: usize = 3;
pub const DT: f64 = 1.0 / (HZ * (SUB as f64));
pub const ITER: usize = 8;
pub const DECIDE_EVERY: usize = 3; // 20 Hz control

pub const MAX_PARTS: usize = 32;
pub const MAX_MOTORS: usize = 24;
pub const OBS_DIM: usize = 42;       // High-level 3D tactical obs (kinematics, target/ball, goal, walls, joints)
pub const MOTOR_OBS_DIM: usize = 28; // Stage-1 3D Motor Cortex obs (ego kinematics, up, 4D cmd, dual clocks, 10 joints, wall)

pub const MODE_SWIM_3D: i32 = 0;    // 3D 360-deg target-chasing & omnidirectional swimming
pub const MODE_DRILL_3D: i32 = 1;   // 1v0 3D soccer ball striking & goal scoring!
pub const MODE_SPRINT_3D: i32 = 2;  // 3D forward-cone sprint + climb/dive discovery stage
pub const MODE_AGILITY_3D: i32 = 3; // Stage-1 command-conditioned open-ocean 3D agility training & certification!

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
    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self { Self { x, y, z } }
    #[inline]
    pub const fn zero() -> Self { Self { x: 0.0, y: 0.0, z: 0.0 } }
    #[inline]
    pub fn add(self, o: V3) -> V3 { V3::new(self.x + o.x, self.y + o.y, self.z + o.z) }
    #[inline]
    pub fn sub(self, o: V3) -> V3 { V3::new(self.x - o.x, self.y - o.y, self.z - o.z) }
    #[inline]
    pub fn scale(self, s: f64) -> V3 { V3::new(self.x * s, self.y * s, self.z * s) }
    #[inline]
    pub fn dot(self, o: V3) -> f64 { self.x * o.x + self.y * o.y + self.z * o.z }
    #[inline]
    pub fn cross(self, o: V3) -> V3 {
        V3::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    #[inline]
    pub fn len2(self) -> f64 { self.dot(self) }
    #[inline]
    pub fn len(self) -> f64 { self.len2().sqrt() }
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
    #[inline]
    pub const fn id() -> Self { Self { w: 1.0, x: 0.0, y: 0.0, z: 0.0 } }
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
    #[inline]
    pub fn conj(self) -> Self { Self { w: self.w, x: -self.x, y: -self.y, z: -self.z } }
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
        Quat { w: c, x: u.x * s, y: u.y * s, z: u.z * s }
    }
    #[inline]
    pub fn rot(self, v: V3) -> V3 {
        // q * (0, v) * q^-1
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
        let dq = Quat {
            w: 0.5 * (-self.x * w.x - self.y * w.y - self.z * w.z),
            x: 0.5 * ( self.w * w.x + self.y * w.z - self.z * w.y),
            y: 0.5 * ( self.w * w.y - self.x * w.z + self.z * w.x),
            z: 0.5 * ( self.w * w.z + self.x * w.y - self.y * w.x),
        };
        Quat {
            w: self.w + dq.w * dt,
            x: self.x + dq.x * dt,
            y: self.y + dq.y * dt,
            z: self.z + dq.z * dt,
        }.norm()
    }
}

#[derive(Clone, Copy, Default)]
pub struct Mat3 {
    pub m: [[f64; 3]; 3],
}

impl Mat3 {
    #[inline]
    pub fn mul_v3(self, v: V3) -> V3 {
        V3::new(
            self.m[0][0] * v.x + self.m[0][1] * v.y + self.m[0][2] * v.z,
            self.m[1][0] * v.x + self.m[1][1] * v.y + self.m[1][2] * v.z,
            self.m[2][0] * v.x + self.m[2][1] * v.y + self.m[2][2] * v.z,
        )
    }
    #[inline]
    pub fn from_quat_diag(q: Quat, d: V3) -> Mat3 {
        // R * diag(d) * R^T
        let c0 = q.rot(V3::new(1.0, 0.0, 0.0));
        let c1 = q.rot(V3::new(0.0, 1.0, 0.0));
        let c2 = q.rot(V3::new(0.0, 0.0, 1.0));
        let cols = [c0, c1, c2];
        let dv = [d.x, d.y, d.z];
        let mut out = [[0.0f64; 3]; 3];
        for r in 0..3 {
            let rv = [
                match r { 0 => cols[0].x, 1 => cols[0].y, _ => cols[0].z },
                match r { 0 => cols[1].x, 1 => cols[1].y, _ => cols[1].z },
                match r { 0 => cols[2].x, 1 => cols[2].y, _ => cols[2].z },
            ];
            for c in 0..3 {
                let cv = [
                    match c { 0 => cols[0].x, 1 => cols[0].y, _ => cols[0].z },
                    match c { 0 => cols[1].x, 1 => cols[1].y, _ => cols[1].z },
                    match c { 0 => cols[2].x, 1 => cols[2].y, _ => cols[2].z },
                ];
                out[r][c] = rv[0] * dv[0] * cv[0] + rv[1] * dv[1] * cv[1] + rv[2] * dv[2] * cv[2];
            }
        }
        Mat3 { m: out }
    }
    #[inline]
    pub fn solve(self, b: V3) -> V3 {
        // Cramer's rule for 3x3 SPD effective mass matrix
        let a = self.m;
        let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
                - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
        if det.abs() < 1e-12 {
            return V3::zero();
        }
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
    // Computes -[r]_x * inv_i * [r]_x (which is positive semi-definite!)
    // Since [r]_x v = r x v, column j of (-[r]_x * inv_i * [r]_x) is:
    // -(r x (inv_i * (r x e_j))) = (inv_i * (r x e_j)) x r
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
    #[inline]
    fn f64(&mut self) -> f64 { (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64) }
    #[inline]
    fn range(&mut self, lo: f64, hi: f64) -> f64 { lo + (hi - lo) * self.f64() }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CPart3D {
    pub shape: i32,       // 0 = sphere, 1 = box/fin
    pub parent_idx: i32,  // -1 for root head core
    pub jtype: i32,       // 1 = rigid weld, 2 = motorized 1-axis hinge
    pub lx: f32,          // box full length along local X (or diameter if sphere)
    pub ly: f32,          // box full height along local Y
    pub lz: f32,          // box full width along local Z
    pub r: f32,           // sphere radius
    pub ax: f32, pub ay: f32, pub az: f32, // anchor in parent local frame
    pub bx: f32, pub by: f32, pub bz: f32, // anchor in child local frame
    pub ux: f32, pub uy: f32, pub uz: f32, // hinge axis in parent/child local frame
    pub ref_deg: f32,     // spawn hinge angle around axis (degrees)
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
    p: V3,
    v: V3,
    q: Quat,
    w: V3,
    inv_m: f64,
    inv_i_local: V3,
    inv_i_world: Mat3,
    hx: f64, hy: f64, hz: f64, // half-extents (or r, r, r for sphere)
    r: f64,
    bounce: f64,
    area_x: f64, area_y: f64, area_z: f64,
}

impl Body3D {
    #[inline]
    fn update_world_inertia(&mut self) {
        self.inv_i_world = Mat3::from_quat_diag(self.q, self.inv_i_local);
    }
    #[inline]
    fn to_world(&self, local: V3) -> V3 {
        self.p.add(self.q.rot(local))
    }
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
    axis_local: V3, // unit hinge axis in A's local frame
    q_ref: Quat,    // initial relative orientation q_a^-1 * q_b
    min_a: f64,
    max_a: f64,
    max_torque: f64,
    max_speed: f64,
    input: f64,
    j_mot: f64,
    j_lim: f64,
}

fn apply_fluid_drag_3d(b: &mut Body3D) {
    if b.is_ball {
        let sp = b.v.len();
        let drag_scale = (0.28 + 0.00055 * sp) * DT;
        let k = (1.0 - drag_scale).max(0.92);
        b.v = b.v.scale(k);
        b.w = b.w.scale((1.0 - 0.65 * DT).max(0.90));
        return;
    }
    // True 3D anisotropic hydrodynamic drag (Lighthill slender-body / lifting-plate physics):
    // Broad normal fin faces (local Y, Z) bite the water with full quadratic pressure drag (Cd_n),
    // while streamlined chordwise flow (local X) has realistic low form drag (0.14 * Cd_n)
    // instead of fake flat-brick drag on internal spine joints. Exact same law for every creature!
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
    let f_world = b.q.rot(f_loc);
    b.v = b.v.add(f_world.scale(b.inv_m * DT));

    // Rotational fluid damping proportional to face sweep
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
    let tau_world = b.q.rot(tau_loc);
    b.w = b.w.add(b.inv_i_world.mul_v3(tau_world).scale(DT));
}

fn solve_joint_vel_3d(j: &mut Joint3D, bodies: &mut [Body3D]) {
    let (a, b) = if j.a_idx < j.b_idx {
        let (left, right) = bodies.split_at_mut(j.b_idx);
        (&mut left[j.a_idx], &mut right[0])
    } else {
        let (left, right) = bodies.split_at_mut(j.a_idx);
        (&mut right[0], &mut left[j.b_idx])
    };

    // 1) 3D Point-to-point ball anchor constraint (exact 3x3 effective mass)
    let ra = a.q.rot(j.anchor_a);
    let rb = b.q.rot(j.anchor_b);
    let pa = a.p.add(ra);
    let pb = b.p.add(rb);
    let pos_err = pb.sub(pa);
    let va = a.v.add(a.w.cross(ra));
    let vb = b.v.add(b.w.cross(rb));
    let rv = vb.sub(va).add(pos_err.scale(0.18 / DT)); // Baumgarte stabilization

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

    // 2) Rotational twist-swing constraint
    let q_rel = a.q.conj().mul(b.q);
    let mut q_err = j.q_ref.conj().mul(q_rel);
    if q_err.w < 0.0 {
        q_err = Quat { w: -q_err.w, x: -q_err.x, y: -q_err.y, z: -q_err.z };
    }
    let err_vec_local = V3::new(q_err.x, q_err.y, q_err.z);
    let dw_world = b.w.sub(a.w);

    if j.jtype == 1 {
        // Rigid 3D weld: lock all 3 angular DOFs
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

    // Motorized 1-axis hinge:
    let u_loc = j.axis_local;
    let u_w = a.q.rot(u_loc).norm();
    let twist_proj = err_vec_local.dot(u_loc);
    let rel_a = wrap(2.0 * twist_proj.atan2(q_err.w));

    // Lock the 2 swing axes perpendicular to u_loc!
    let swing_loc = err_vec_local.sub(u_loc.scale(twist_proj));
    let swing_w = a.q.rot(swing_loc.scale(2.0));
    let dw_perp = dw_world.sub(u_w.scale(dw_world.dot(u_w)));
    let swing_rhs = dw_perp.add(swing_w.scale(0.22 / DT));
    // Project 3x3 inverse inertia onto perpendicular subspace cleanly
    let mut ki = [[0.0f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            ki[r][c] = a.inv_i_world.m[r][c] + b.inv_i_world.m[r][c] + if r == c { 1e-6 } else { 0.0 };
        }
    }
    let tau_sw_raw = Mat3 { m: ki }.solve(swing_rhs.scale(-1.0));
    let tau_sw = tau_sw_raw.sub(u_w.scale(tau_sw_raw.dot(u_w))); // strictly perpendicular to hinge axis!
    a.apply_ang_impulse(tau_sw.scale(-1.0));
    b.apply_ang_impulse(tau_sw);

    // 1D effective rotational inertia along u_w
    let k_u = u_w.dot(a.inv_i_world.mul_v3(u_w)) + u_w.dot(b.inv_i_world.mul_v3(u_w));
    if k_u <= 1e-9 { return; }

    // Motor drive (PD position target inside [min_a, max_a])
    let tgt_a = 0.5 * (j.min_a + j.max_a) + 0.5 * (j.max_a - j.min_a) * clamp(j.input, -1.0, 1.0);
    let w_rel = b.w.sub(a.w).dot(u_w);
    let desired_w = clamp((tgt_a - rel_a) * 14.0, -j.max_speed, j.max_speed);
    let dj = (desired_w - w_rel) / k_u;
    let max_j = j.max_torque * DT;
    let prev = j.j_mot;
    j.j_mot = clamp(prev + dj, -max_j, max_j);
    let step_j = j.j_mot - prev;
    let tau_m = u_w.scale(step_j);
    a.apply_ang_impulse(tau_m.scale(-1.0));
    b.apply_ang_impulse(tau_m);

    // Hard angle limit
    if rel_a <= j.min_a {
        let w_now = b.w.sub(a.w).dot(u_w);
        let bias = ((j.min_a - rel_a) * 0.25) / DT;
        let dl = (bias - w_now) / k_u;
        let prev_l = j.j_lim;
        j.j_lim = (prev_l + dl).max(0.0);
        let step_l = j.j_lim - prev_l;
        let tau_l = u_w.scale(step_l);
        a.apply_ang_impulse(tau_l.scale(-1.0));
        b.apply_ang_impulse(tau_l);
    } else if rel_a >= j.max_a {
        let w_now = b.w.sub(a.w).dot(u_w);
        let bias = ((j.max_a - rel_a) * 0.25) / DT;
        let dl = (bias - w_now) / k_u;
        let prev_l = j.j_lim;
        j.j_lim = (prev_l + dl).min(0.0);
        let step_l = j.j_lim - prev_l;
        let tau_l = u_w.scale(step_l);
        a.apply_ang_impulse(tau_l.scale(-1.0));
        b.apply_ang_impulse(tau_l);
    }
}

fn resolve_body_vs_ball_3d(part: &mut Body3D, ball: &mut Body3D) -> f64 {
    // Closest point on oriented 3D box (or sphere) to ball center
    let d_loc = part.q.inv_rot(ball.p.sub(part.p));
    let (closest_loc, eff_r) = if part.is_sphere {
        (V3::zero(), part.r)
    } else {
        (
            V3::new(
                clamp(d_loc.x, -part.hx, part.hx),
                clamp(d_loc.y, -part.hy, part.hy),
                clamp(d_loc.z, -part.hz, part.hz),
            ),
            2.0,
        )
    };
    let closest_w = part.to_world(closest_loc);
    let diff = ball.p.sub(closest_w);
    let dist2 = diff.len2();
    let rsum = eff_r + ball.r;
    if dist2 >= rsum * rsum {
        return 0.0;
    }
    let dist = dist2.sqrt();
    let n = if dist > 1e-6 { diff.scale(1.0 / dist) } else { V3::new(1.0, 0.0, 0.0) };
    let msum = part.inv_m + ball.inv_m;
    if msum <= 0.0 { return 0.0; }

    let corr = ((rsum - dist) * 0.75) / msum;
    part.p = part.p.sub(n.scale(corr * part.inv_m));
    ball.p = ball.p.add(n.scale(corr * ball.inv_m));

    let cp = closest_w.add(n.scale(eff_r));
    let ra = cp.sub(part.p);
    let rb = cp.sub(ball.p);
    let va = part.v.add(part.w.cross(ra));
    let vb = ball.v.add(ball.w.cross(rb));
    let rv = vb.sub(va);
    let vn = rv.dot(n);
    if vn >= 0.0 { return 0.0; }

    let rn_a = ra.cross(n);
    let rn_b = rb.cross(n);
    let kn = msum + rn_a.dot(part.inv_i_world.mul_v3(rn_a)) + rn_b.dot(ball.inv_i_world.mul_v3(rn_b));
    let e = part.bounce.max(0.72);
    let jn = -(1.0 + e) * vn / kn;

    // Tangential friction so spinning strikes curve the 3D soccer ball!
    let vt_vec = rv.sub(n.scale(vn));
    let vt = vt_vec.len();
    let j_vec = if vt > 1e-5 {
        let t = vt_vec.scale(1.0 / vt);
        let rt_a = ra.cross(t);
        let rt_b = rb.cross(t);
        let kt = msum + rt_a.dot(part.inv_i_world.mul_v3(rt_a)) + rt_b.dot(ball.inv_i_world.mul_v3(rt_b));
        let jt = clamp(-vt / kt, -jn * 0.35, jn * 0.35);
        n.scale(jn).add(t.scale(jt))
    } else {
        n.scale(jn)
    };
    part.apply_impulse(j_vec.scale(-1.0), ra);
    ball.apply_impulse(j_vec, rb);
    jn.abs()
}

pub struct Fluid3DEnv {
    mode: i32,
    t: f64,
    max_t: f64,
    done: bool,
    score: i32,
    targets_hit: i32,
    rng: Rng64,
    bodies: Vec<Body3D>,
    joints: Vec<Joint3D>,
    motor_joints: Vec<usize>,
    ball_idx: Option<usize>,
    target: V3,
    prev_dist: f64,
    prev_ball_goal_d: f64,
    touch_ball_imp: f64,
    touch_wall: f64,
    speed_sum: f64,
    steps: i32,
    prev_act: [f64; MAX_MOTORS],
    cmd: [f64; 4], // [fwd (-1..1), yaw (-1..1), pitch (-1..1), effort (0..1)]
    use_external_cmd: bool,
    energy_used: f64,
    agility_sign: f64,
}

impl Fluid3DEnv {
    fn new(mode: i32) -> Self {
        Self {
            mode,
            t: 0.0,
            max_t: if mode == MODE_SWIM_3D { 22.0 } else { 18.0 },
            done: false,
            score: 0,
            targets_hit: 0,
            rng: Rng64::new(1),
            bodies: Vec::with_capacity(MAX_PARTS + 2),
            joints: Vec::with_capacity(MAX_PARTS),
            motor_joints: Vec::with_capacity(MAX_MOTORS),
            ball_idx: None,
            target: V3::new(180.0, TANK_Y * 0.5, 0.0),
            prev_dist: 180.0,
            prev_ball_goal_d: 450.0,
            touch_ball_imp: 0.0,
            touch_wall: 0.0,
            speed_sum: 0.0,
            steps: 0,
            prev_act: [0.0; MAX_MOTORS],
            cmd: [1.0, 0.0, 0.0, 1.0],
            use_external_cmd: false,
            energy_used: 0.0,
            agility_sign: 1.0,
        }
    }

    fn spawn_creature(&mut self, parts: &[CPart3D], p0: V3, q0: Quat) {
        self.bodies.clear();
        self.joints.clear();
        self.motor_joints.clear();
        self.prev_act = [0.0; MAX_MOTORS];

        for d in parts.iter().take(MAX_PARTS) {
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
                let pi = d.parent_idx as usize;
                let pa = &self.bodies[pi];
                let axis = V3::new(d.ux as f64, d.uy as f64, d.uz as f64).norm();
                let q_ref = Quat::from_axis_angle(axis, (d.ref_deg as f64) * PI / 180.0);
                b.q = pa.q.mul(q_ref).norm();
                let anchor_a = V3::new(d.ax as f64, d.ay as f64, d.az as f64);
                let anchor_b = V3::new(d.bx as f64, d.by as f64, d.bz as f64);
                let wa = pa.to_world(anchor_a);
                b.p = wa.sub(b.q.rot(anchor_b));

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
                    j_mot: 0.0,
                    j_lim: 0.0,
                });
                if d.jtype == 2 && self.motor_joints.len() < MAX_MOTORS {
                    self.motor_joints.push(j_idx);
                }
            }
            b.update_world_inertia();
            self.bodies.push(b);
        }
    }

    fn spawn_ball(&mut self, p: V3, v: V3) {
        let m = 2.6;
        let i = 0.4 * m * BALL_R * BALL_R;
        let a = PI * BALL_R * BALL_R;
        let mut b = Body3D {
            is_sphere: true,
            is_ball: true,
            p, v,
            q: Quat::id(),
            w: V3::zero(),
            inv_m: 1.0 / m,
            inv_i_local: V3::new(1.0 / i, 1.0 / i, 1.0 / i),
            inv_i_world: Mat3::default(),
            hx: BALL_R, hy: BALL_R, hz: BALL_R, r: BALL_R,
            bounce: 0.92,
            area_x: a, area_y: a, area_z: a,
        };
        b.update_world_inertia();
        self.ball_idx = Some(self.bodies.len());
        self.bodies.push(b);
    }

    fn pick_new_target(&mut self) {
        let head = self.bodies[0].p;
        for _ in 0..8 {
            let tx = self.rng.range(-HALF_X + 110.0, HALF_X - 110.0);
            let ty = self.rng.range(75.0, TANK_Y - 75.0);
            let tz = self.rng.range(-HALF_Z + 95.0, HALF_Z - 95.0);
            let cand = V3::new(tx, ty, tz);
            if cand.sub(head).len() > 190.0 {
                self.target = cand;
                return;
            }
        }
        self.target = V3::new(180.0, TANK_Y * 0.5, 0.0);
    }

    pub fn reset(&mut self, parts: &[CPart3D], mode: i32, seed: u64) {
        self.mode = mode;
        self.t = 0.0;
        self.max_t = if mode == MODE_SWIM_3D { 22.0 } else if mode == MODE_AGILITY_3D { 16.0 } else { 18.0 };
        self.done = false;
        self.score = 0;
        self.targets_hit = 0;
        self.steps = 0;
        self.speed_sum = 0.0;
        self.touch_ball_imp = 0.0;
        self.touch_wall = 0.0;
        self.energy_used = 0.0;
        self.use_external_cmd = false;
        self.cmd = [1.0, 0.0, 0.0, 1.0];
        self.agility_sign = if (seed & 1) == 0 { 1.0 } else { -1.0 };
        self.rng = Rng64::new(seed);
        self.ball_idx = None;

        if mode == MODE_SWIM_3D {
            let p0 = V3::new(self.rng.range(-120.0, 120.0), self.rng.range(130.0, TANK_Y - 130.0), self.rng.range(-90.0, 90.0));
            let yaw = self.rng.range(-PI, PI);
            let pitch = self.rng.range(-0.35, 0.35);
            let q0 = Quat::from_axis_angle(V3::new(0.0, 1.0, 0.0), yaw)
                .mul(Quat::from_axis_angle(V3::new(0.0, 0.0, 1.0), pitch));
            self.spawn_creature(parts, p0, q0);
            self.pick_new_target();
            self.prev_dist = self.target.sub(self.bodies[0].p).len();
        } else if mode == MODE_SPRINT_3D {
            // Stage 1A: Creature faces +X; glowing target spawns ahead in a 3D cone
            let p0 = V3::new(self.rng.range(-330.0, -240.0), self.rng.range(130.0, TANK_Y - 130.0), self.rng.range(-110.0, 110.0));
            let yaw = self.rng.range(-0.30, 0.30);
            let pitch = self.rng.range(-0.18, 0.18);
            let q0 = Quat::from_axis_angle(V3::new(0.0, 1.0, 0.0), yaw)
                .mul(Quat::from_axis_angle(V3::new(0.0, 0.0, 1.0), pitch));
            self.spawn_creature(parts, p0, q0);
            let tx = self.rng.range(120.0, 360.0);
            let ty = self.rng.range(85.0, TANK_Y - 85.0);
            let tz = self.rng.range(-175.0, 175.0);
            self.target = V3::new(tx, ty, tz);
            self.prev_dist = self.target.sub(self.bodies[0].p).len();
        } else if mode == MODE_AGILITY_3D {
            // Stage-1 Command-Conditioned Open-Ocean 3D Agility!
            let p0 = V3::new(0.0, TANK_Y * 0.5, 0.0);
            let yaw = self.rng.range(-0.12, 0.12);
            let pitch = self.rng.range(-0.08, 0.08);
            let q0 = Quat::from_axis_angle(V3::new(0.0, 1.0, 0.0), yaw)
                .mul(Quat::from_axis_angle(V3::new(0.0, 0.0, 1.0), pitch));
            self.spawn_creature(parts, p0, q0);
            self.update_agility_cmd();
        } else {
            // 1v0 3D Soccer Striker Drill! Creature starts on Blue half, 3D ball spawns in varied 3D heights & angles
            let sx = self.rng.range(-280.0, -140.0);
            let sy = self.rng.range(115.0, TANK_Y - 115.0);
            let sz = self.rng.range(-130.0, 130.0);
            let yaw = self.rng.range(-0.55, 0.55);
            let pitch = self.rng.range(-0.25, 0.25);
            let q0 = Quat::from_axis_angle(V3::new(0.0, 1.0, 0.0), yaw)
                .mul(Quat::from_axis_angle(V3::new(0.0, 0.0, 1.0), pitch));
            self.spawn_creature(parts, V3::new(sx, sy, sz), q0);

            let bx = self.rng.range(-60.0, 150.0);
            let by = self.rng.range(95.0, TANK_Y - 95.0);
            let bz = self.rng.range(-130.0, 130.0);
            let bv = V3::new(self.rng.range(-25.0, 25.0), self.rng.range(-20.0, 20.0), self.rng.range(-25.0, 25.0));
            self.spawn_ball(V3::new(bx, by, bz), bv);
            let goal_c = V3::new(HALF_X, TANK_Y * 0.5, 0.0);
            self.prev_ball_goal_d = goal_c.sub(V3::new(bx, by, bz)).len();
            // Attack point 14px behind ball center (strictly inside contact radius -> ZERO recoil hover bug!)
            let to_g = goal_c.sub(V3::new(bx, by, bz)).norm();
            let atk = V3::new(bx, by, bz).sub(to_g.scale(14.0));
            self.prev_dist = atk.sub(self.bodies[0].p).len();
        }
    }

    fn update_agility_cmd(&mut self) {
        if self.use_external_cmd || self.mode != MODE_AGILITY_3D {
            return;
        }
        let s = self.agility_sign;
        self.cmd = if self.t < 4.0 {
            [1.0, 0.0, 0.0, 1.0]        // Phase A: Pure full-speed level sprint
        } else if self.t < 7.0 {
            [0.80, s * 1.0, 0.0, 1.0]   // Phase B: Sharp 3D yaw turn (left or right)
        } else if self.t < 10.0 {
            [0.85, 0.0, s * 1.0, 1.0]   // Phase C: Steep climb or dive
        } else if self.t < 13.0 {
            [0.85, 0.0, -s * 1.0, 1.0]  // Phase D: Opposite steep dive or climb
        } else {
            [0.80, -s * 0.85, s * 0.65, 1.0] // Phase E: Combined banked turn + vertical maneuver
        };
    }

    fn step_sub(&mut self) {
        for b in &mut self.bodies {
            b.update_world_inertia();
            apply_fluid_drag_3d(b);
        }
        // Gentle passive upright swim-bladder stability ONLY on root head (weak, physical, like real fish!)
        if let Some(head) = self.bodies.first_mut() {
            let local_up_w = head.q.rot(V3::new(0.0, 1.0, 0.0));
            let corr = local_up_w.cross(V3::new(0.0, 1.0, 0.0));
            head.w = head.w.add(corr.scale(1.6 * DT));
        }
        for j in &mut self.joints {
            j.j_mot = 0.0;
            j.j_lim = 0.0;
        }
        for _ in 0..ITER {
            for ji in 0..self.joints.len() {
                solve_joint_vel_3d(&mut self.joints[ji], &mut self.bodies);
            }
        }
        // Accumulate true mechanical motor work for hydrodynamic efficiency accounting
        let mut work = 0.0;
        for &jidx in &self.motor_joints {
            let j = &self.joints[jidx];
            let a = &self.bodies[j.a_idx];
            let b = &self.bodies[j.b_idx];
            let u_w = a.q.rot(j.axis_local);
            let w_rel = b.w.sub(a.w).dot(u_w);
            work += (j.j_mot * w_rel).abs();
        }
        self.energy_used += work * 1e-4;

        // Integrate & enforce 3D aquarium walls (or wide open-ocean bounds in MODE_AGILITY_3D!)
        let is_open_ocean = self.mode == MODE_AGILITY_3D;
        let bx_lim = if is_open_ocean { 2400.0 } else { HALF_X };
        let by_lo = if is_open_ocean { -1200.0 } else { 0.0 };
        let by_hi = if is_open_ocean { 1600.0 } else { TANK_Y };
        let bz_lim = if is_open_ocean { 2400.0 } else { HALF_Z };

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
            let in_red_goal = !is_open_ocean
                && b.is_ball
                && b.p.x > 0.0
                && (b.p.y - TANK_Y * 0.5).abs() < GOAL_HALF_Y - rad * 0.35
                && b.p.z.abs() < GOAL_HALF_Z - rad * 0.35;
            let mut hit_w = false;
            if b.p.x < -bx_lim + rad { b.p.x = -bx_lim + rad; if b.v.x < 0.0 { b.v.x *= -0.78; } hit_w = true; }
            if !in_red_goal {
                if b.p.x > bx_lim - rad { b.p.x = bx_lim - rad; if b.v.x > 0.0 { b.v.x *= -0.78; } hit_w = true; }
            }
            if b.p.y < by_lo + rad { b.p.y = by_lo + rad; if b.v.y < 0.0 { b.v.y *= -0.78; } hit_w = true; }
            if b.p.y > by_hi - rad { b.p.y = by_hi - rad; if b.v.y > 0.0 { b.v.y *= -0.78; } hit_w = true; }
            if b.p.z < -bz_lim + rad { b.p.z = -bz_lim + rad; if b.v.z < 0.0 { b.v.z *= -0.78; } hit_w = true; }
            if b.p.z >  bz_lim - rad { b.p.z =  bz_lim - rad; if b.v.z > 0.0 { b.v.z *= -0.78; } hit_w = true; }
            if hit_w && bi == 0 {
                self.touch_wall = 1.0;
            }
        }

        // Resolve all creature parts vs 3D soccer ball
        if let Some(ball_i) = self.ball_idx {
            for pi in 0..ball_i {
                let (left, right) = self.bodies.split_at_mut(ball_i);
                let imp = resolve_body_vs_ball_3d(&mut left[pi], &mut right[0]);
                if imp > 0.0 {
                    self.touch_ball_imp += imp;
                }
            }
        }
    }

    pub fn fill_obs(&self, out: &mut [f32]) {
        for x in out.iter_mut() { *x = 0.0; }
        let head = &self.bodies[0];
        let v_loc = head.q.inv_rot(head.v);
        let w_loc = head.q.inv_rot(head.w);
        let up_loc = head.q.inv_rot(V3::new(0.0, 1.0, 0.0));
        let fwd_world = head.q.rot(V3::new(1.0, 0.0, 0.0));

        // 0..12: Head 3D ego velocity, angular velocity, world-up in ego frame, world-forward
        out[0] = clamp(v_loc.x / 180.0, -2.5, 2.5) as f32;
        out[1] = clamp(v_loc.y / 180.0, -2.5, 2.5) as f32;
        out[2] = clamp(v_loc.z / 180.0, -2.5, 2.5) as f32;
        out[3] = clamp(w_loc.x / 6.0, -2.5, 2.5) as f32;
        out[4] = clamp(w_loc.y / 6.0, -2.5, 2.5) as f32;
        out[5] = clamp(w_loc.z / 6.0, -2.5, 2.5) as f32;
        out[6] = up_loc.x as f32;
        out[7] = up_loc.y as f32;
        out[8] = up_loc.z as f32;
        out[9] = fwd_world.x as f32;
        out[10] = fwd_world.y as f32;
        out[11] = fwd_world.z as f32;

        // 12..18: Target / Ball 3D ego unit direction, distance, velocity
        let goal_c = V3::new(HALF_X, TANK_Y * 0.5, 0.0);
        let (tgt_p, tgt_v) = if let Some(bi) = self.ball_idx {
            (self.bodies[bi].p, self.bodies[bi].v)
        } else {
            (self.target, V3::zero())
        };
        let rel_loc = head.q.inv_rot(tgt_p.sub(head.p));
        let d = rel_loc.len();
        let u_rel = if d > 1e-6 { rel_loc.scale(1.0 / d) } else { V3::new(1.0, 0.0, 0.0) };
        let tv_loc = head.q.inv_rot(tgt_v);
        out[12] = u_rel.x as f32;
        out[13] = u_rel.y as f32;
        out[14] = u_rel.z as f32;
        out[15] = clamp(d / 450.0, 0.0, 2.5) as f32;
        out[16] = clamp(tv_loc.x / 250.0, -2.5, 2.5) as f32;
        out[17] = clamp(tv_loc.y / 250.0, -2.5, 2.5) as f32;
        out[18] = clamp(tv_loc.z / 250.0, -2.5, 2.5) as f32;

        // 19..26: Enemy 3D goal ego direction + attack point (14px behind ball)
        let g_loc = head.q.inv_rot(goal_c.sub(head.p));
        let gd = g_loc.len();
        let ug = if gd > 1e-6 { g_loc.scale(1.0 / gd) } else { V3::new(1.0, 0.0, 0.0) };
        out[19] = ug.x as f32;
        out[20] = ug.y as f32;
        out[21] = ug.z as f32;
        out[22] = clamp(gd / 700.0, 0.0, 2.0) as f32;

        if self.ball_idx.is_some() {
            let to_g = goal_c.sub(tgt_p).norm();
            let atk = tgt_p.sub(to_g.scale(14.0));
            let a_loc = head.q.inv_rot(atk.sub(head.p));
            let ad = a_loc.len();
            let ua = if ad > 1e-6 { a_loc.scale(1.0 / ad) } else { V3::new(1.0, 0.0, 0.0) };
            out[23] = ua.x as f32;
            out[24] = ua.y as f32;
            out[25] = ua.z as f32;
        } else {
            out[23] = u_rel.x as f32;
            out[24] = u_rel.y as f32;
            out[25] = u_rel.z as f32;
        }

        // 26..30: 3D Tank wall proximities + tactile contact + phase clock
        out[26] = clamp(head.p.x / HALF_X, -1.0, 1.0) as f32;
        out[27] = clamp((head.p.y - TANK_Y * 0.5) / (TANK_Y * 0.5), -1.0, 1.0) as f32;
        out[28] = clamp(head.p.z / HALF_Z, -1.0, 1.0) as f32;
        out[29] = clamp(self.touch_ball_imp / 120.0, 0.0, 2.0) as f32;
        out[30] = (2.0 * PI * 1.6 * self.t).sin() as f32;
        out[31] = (2.0 * PI * 1.6 * self.t).cos() as f32;

        // 32..40: First 8 motor hinge normalized angles (proprioception!)
        for (mi, &jidx) in self.motor_joints.iter().take(8).enumerate() {
            let j = &self.joints[jidx];
            let a = &self.bodies[j.a_idx];
            let b = &self.bodies[j.b_idx];
            let q_rel = a.q.conj().mul(b.q);
            let mut q_err = j.q_ref.conj().mul(q_rel);
            if q_err.w < 0.0 { q_err = Quat { w: -q_err.w, x: -q_err.x, y: -q_err.y, z: -q_err.z }; }
            let tp = V3::new(q_err.x, q_err.y, q_err.z).dot(j.axis_local);
            let rel_a = wrap(2.0 * tp.atan2(q_err.w));
            out[32 + mi] = clamp(rel_a / (PI * 0.5), -1.5, 1.5) as f32;
        }
        // 40..42: Faster 2.4Hz sensory pacemaker harmonic (great for rapid wing flapping!)
        out[40] = (2.0 * PI * 2.4 * self.t).sin() as f32;
        out[41] = (2.0 * PI * 2.4 * self.t).cos() as f32;
    }

    pub fn fill_motor_obs(&self, out: &mut [f32]) {
        for x in out.iter_mut() { *x = 0.0; }
        let head = &self.bodies[0];
        let v_loc = head.q.inv_rot(head.v);
        let w_loc = head.q.inv_rot(head.w);
        let up_loc = head.q.inv_rot(V3::new(0.0, 1.0, 0.0));
        // 0..9: 3D head ego vel, angvel, world-up
        out[0] = clamp(v_loc.x / 160.0, -2.5, 2.5) as f32;
        out[1] = clamp(v_loc.y / 160.0, -2.5, 2.5) as f32;
        out[2] = clamp(v_loc.z / 160.0, -2.5, 2.5) as f32;
        out[3] = clamp(w_loc.x / 6.0, -2.5, 2.5) as f32;
        out[4] = clamp(w_loc.y / 6.0, -2.5, 2.5) as f32;
        out[5] = clamp(w_loc.z / 6.0, -2.5, 2.5) as f32;
        out[6] = up_loc.x as f32;
        out[7] = up_loc.y as f32;
        out[8] = up_loc.z as f32;
        // 9..13: External 3D movement command [fwd, yaw, pitch, effort]
        out[9] = clamp(self.cmd[0], -1.0, 1.0) as f32;
        out[10] = clamp(self.cmd[1], -1.0, 1.0) as f32;
        out[11] = clamp(self.cmd[2], -1.0, 1.0) as f32;
        out[12] = clamp(self.cmd[3], 0.0, 1.0) as f32;
        // 13..17: Dual sensory CPG pacemaker clocks (1.6Hz & 2.4Hz)
        out[13] = (2.0 * PI * 1.6 * self.t).sin() as f32;
        out[14] = (2.0 * PI * 1.6 * self.t).cos() as f32;
        out[15] = (2.0 * PI * 2.4 * self.t).sin() as f32;
        out[16] = (2.0 * PI * 2.4 * self.t).cos() as f32;
        // 17..27: Up to 10 motor hinge normalized angles (proprioception!)
        for (mi, &jidx) in self.motor_joints.iter().take(10).enumerate() {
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
        // 27: Wall tactile indicator
        out[27] = self.touch_wall as f32;
    }

    pub fn step(&mut self, actions: &[f32]) -> (f32, bool) {
        if self.done { return (0.0, true); }
        self.update_agility_cmd();
        let nm = self.motor_joints.len();
        let mut act_smooth_pen = 0.0;
        let mut act_l2 = 0.0;
        for mi in 0..nm {
            let raw = clamp(actions[mi] as f64, -1.0, 1.0);
            let prev = self.prev_act[mi];
            let tgt = prev + 0.60 * (raw - prev);
            self.prev_act[mi] = tgt;
            act_smooth_pen += (tgt - prev).abs();
            act_l2 += tgt * tgt;
            self.joints[self.motor_joints[mi]].input = tgt;
        }
        self.touch_ball_imp = 0.0;
        self.touch_wall = 0.0;

        for _ in 0..DECIDE_EVERY {
            for _ in 0..SUB { self.step_sub(); }
            self.t += 1.0 / HZ;
        }
        self.steps += 1;

        let head_p = self.bodies[0].p;
        let head_v = self.bodies[0].v;
        let head_w = self.bodies[0].w;
        let head_q = self.bodies[0].q;
        let v_loc = head_q.inv_rot(head_v);
        let w_loc = head_q.inv_rot(head_w);
        self.speed_sum += v_loc.x.max(0.0);

        let mut rew = -0.002 * (act_smooth_pen / (nm.max(1) as f64));
        // Gentle upright posture bonus (encourages clean level swimming without forbidding dives/rolls)
        let up_y = head_q.rot(V3::new(0.0, 1.0, 0.0)).y;
        rew += 0.012 * (up_y - 0.5);

        if self.mode == MODE_AGILITY_3D {
            // Stage-1 Command-Conditioned 3D Agility Tracking Reward!
            let c_fwd = self.cmd[0];
            let c_yaw = self.cmd[1];
            let c_pit = self.cmd[2];
            let c_eff = self.cmd[3];
            let fwd_w = head_q.rot(V3::new(1.0, 0.0, 0.0));

            // 1) Forward speed tracking (up to 150 px/s; eased slightly during sharp yaw turns)
            let v_des = 135.0 * c_fwd * c_eff;
            let fwd_wt = if c_yaw.abs() > 0.5 { 0.55 } else { 1.0 };
            let r_fwd = fwd_wt * if c_fwd > 0.15 {
                let err = ((v_loc.x - v_des) / 90.0).abs();
                1.15 * (v_loc.x / 120.0).tanh() - 0.35 * err.min(1.5)
            } else if c_fwd < -0.15 {
                1.0 * (-v_loc.x / 80.0).tanh()
            } else {
                // Coast / brake cleanly
                0.6 * (1.0 - (v_loc.x.abs() / 60.0).min(1.0)) - 0.12 * (act_l2 / (nm.max(1) as f64))
            };

            // 2) Yaw rate tracking around local Y (+1 = left, -1 = right)
            let wy_des = 2.0 * c_yaw * c_eff;
            let r_yaw = if c_yaw.abs() > 0.15 {
                let align = (w_loc.y * c_yaw.signum() / 1.8).tanh();
                2.25 * align - 0.25 * ((w_loc.y - wy_des).abs() / 2.0).min(1.2)
            } else {
                // Hold straight heading when yaw_cmd == 0
                0.35 - 0.30 * (w_loc.y.abs() / 1.5).min(1.2)
            };

            // 3) Climb / Dive tracking (world vertical velocity vy + nose pitch fwd_w.y!)
            let r_pit = if c_pit.abs() > 0.15 {
                let s = c_pit.signum();
                let climb_vel = (head_v.y * s / 70.0).tanh();
                let pitch_ang = (fwd_w.y * s / 0.55).tanh();
                1.35 * climb_vel + 0.55 * pitch_ang
            } else {
                // Hold level depth when pitch_cmd == 0
                0.35 - 0.35 * (head_v.y.abs() / 55.0).min(1.2) - 0.20 * (fwd_w.y.abs() / 0.45).min(1.0)
            };

            // 4) Keep roll upright without preventing banked turns
            let r_up = 0.28 * (up_y - 0.35);
            rew = r_fwd + r_yaw + r_pit + r_up - 0.008 * (act_smooth_pen / (nm.max(1) as f64));
        } else if self.mode == MODE_SWIM_3D || self.mode == MODE_SPRINT_3D {
            let d = self.target.sub(head_p).len();
            let prog = clamp(self.prev_dist - d, -35.0, 35.0);
            self.prev_dist = d;
            // Nose-first 3D velocity toward target (ZERO standing-still hover!)
            let dir = self.target.sub(head_p).norm();
            let v_toward = head_v.dot(dir);
            let nose_align = head_q.rot(V3::new(1.0, 0.0, 0.0)).dot(dir);
            rew += 0.16 * prog + 0.025 * clamp(v_toward / 100.0, -0.4, 2.0) * nose_align.max(0.0);
            if self.mode == MODE_SPRINT_3D {
                rew += 0.022 * clamp(v_loc.x / 100.0, -0.2, 2.0);
            }
            if d < 46.0 {
                rew += 30.0;
                self.targets_hit += 1;
                self.pick_new_target();
                self.prev_dist = self.target.sub(head_p).len();
            }
        } else if let Some(bi) = self.ball_idx {
            let bp = self.bodies[bi].p;
            let bv = self.bodies[bi].v;
            let goal_c = V3::new(HALF_X, TANK_Y * 0.5, 0.0);
            let ball_gd = goal_c.sub(bp).len();
            let ball_prog = clamp(self.prev_ball_goal_d - ball_gd, -80.0, 80.0);
            self.prev_ball_goal_d = ball_gd;

            // Attack point 14px behind ball center (inside contact -> NO recoil hover!)
            let to_g = goal_c.sub(bp).norm();
            let atk = bp.sub(to_g.scale(14.0));
            let d_atk = atk.sub(head_p).len();
            let app_prog = clamp(self.prev_dist - d_atk, -35.0, 35.0);
            self.prev_dist = d_atk;

            let to_ball = bp.sub(head_p);
            let bd = to_ball.len().max(1e-6);
            let bdir = to_ball.scale(1.0 / bd);
            let v_to_ball = head_v.dot(bdir);
            let nose_to_ball = head_q.rot(V3::new(1.0, 0.0, 0.0)).dot(bdir);

            rew += 0.25 * ball_prog;
            rew += 0.09 * app_prog;
            rew += 0.008 * clamp(v_to_ball / 120.0, 0.0, 1.5) * nose_to_ball.max(0.0);
            if self.touch_ball_imp > 10.0 {
                rew += 0.45 * (self.touch_ball_imp.min(180.0) / 180.0);
                if bv.x > 30.0 && ball_prog > 0.0 {
                    rew += 0.90 * (self.touch_ball_imp.min(200.0) / 200.0);
                }
            }
            if bp.x > HALF_X + 4.0 {
                self.score += 1;
                rew += 45.0;
                self.done = true;
            }
        }

        if !self.done && self.t >= self.max_t {
            self.done = true;
        }
        (rew as f32, self.done)
    }

    pub fn write_render_state(&self, out: &mut [f32]) -> usize {
        // Packs [px, py, pz, qw, qx, qy, qz] for every body (plus target xyz at end)
        let mut idx = 0;
        for b in &self.bodies {
            out[idx] = b.p.x as f32;
            out[idx + 1] = b.p.y as f32;
            out[idx + 2] = b.p.z as f32;
            out[idx + 3] = b.q.w as f32;
            out[idx + 4] = b.q.x as f32;
            out[idx + 5] = b.q.y as f32;
            out[idx + 6] = b.q.z as f32;
            idx += 7;
        }
        out[idx] = self.target.x as f32;
        out[idx + 1] = self.target.y as f32;
        out[idx + 2] = self.target.z as f32;
        idx + 3
    }
}

pub struct VecFluid3D {
    parts: Vec<CPart3D>,
    envs: Vec<Fluid3DEnv>,
    n_motors: usize,
}

#[no_mangle]
pub extern "C" fn f3d_create(n_envs: i32, mode: i32, n_parts: i32, parts_ptr: *const CPart3D) -> *mut VecFluid3D {
    let parts = unsafe { std::slice::from_raw_parts(parts_ptr, n_parts as usize) }.to_vec();
    let mut envs = Vec::with_capacity(n_envs as usize);
    for i in 0..(n_envs as usize) {
        let mut e = Fluid3DEnv::new(mode);
        e.reset(&parts, mode, (i as u64) + 1);
        envs.push(e);
    }
    let n_motors = envs.first().map(|e| e.motor_joints.len()).unwrap_or(0);
    Box::into_raw(Box::new(VecFluid3D { parts, envs, n_motors }))
}

#[no_mangle]
pub extern "C" fn f3d_destroy(ptr: *mut VecFluid3D) {
    if !ptr.is_null() {
        unsafe { drop(Box::from_raw(ptr)); }
    }
}

#[no_mangle]
pub extern "C" fn f3d_num_motors(ptr: *const VecFluid3D) -> i32 {
    let v = unsafe { &*ptr };
    v.n_motors as i32
}

#[no_mangle]
pub extern "C" fn f3d_reset(ptr: *mut VecFluid3D, env_i: i32, mode: i32, seed: u64, obs_out: *mut f32) {
    let v = unsafe { &mut *ptr };
    let e = &mut v.envs[env_i as usize];
    e.reset(&v.parts, mode, seed);
    let obs = unsafe { std::slice::from_raw_parts_mut(obs_out, OBS_DIM) };
    e.fill_obs(obs);
}

#[no_mangle]
pub extern "C" fn f3d_reset_all(ptr: *mut VecFluid3D, mode: i32, seed_base: u64, obs_out: *mut f32) {
    let v = unsafe { &mut *ptr };
    let n = v.envs.len();
    let parts = &v.parts;
    let obs_all = unsafe { std::slice::from_raw_parts_mut(obs_out, n * OBS_DIM) };
    v.envs.par_iter_mut().zip(obs_all.par_chunks_mut(OBS_DIM)).enumerate().for_each(|(i, (e, o))| {
        e.reset(parts, mode, seed_base + (i as u64) * 31 + 1);
        e.fill_obs(o);
    });
}

#[no_mangle]
pub extern "C" fn f3d_set_cmds(ptr: *mut VecFluid3D, cmds_in: *const f32) {
    let v = unsafe { &mut *ptr };
    let n = v.envs.len();
    let cmds = unsafe { std::slice::from_raw_parts(cmds_in, n * 4) };
    for (i, e) in v.envs.iter_mut().enumerate() {
        let b = i * 4;
        e.cmd = [cmds[b] as f64, cmds[b + 1] as f64, cmds[b + 2] as f64, cmds[b + 3] as f64];
        e.use_external_cmd = true;
    }
}

#[no_mangle]
pub extern "C" fn f3d_motor_obs_all(ptr: *const VecFluid3D, out: *mut f32) {
    let v = unsafe { &*ptr };
    let n = v.envs.len();
    let buf = unsafe { std::slice::from_raw_parts_mut(out, n * MOTOR_OBS_DIM) };
    v.envs.par_iter().zip(buf.par_chunks_mut(MOTOR_OBS_DIM)).for_each(|(e, o)| {
        e.fill_motor_obs(o);
    });
}

#[no_mangle]
pub extern "C" fn f3d_step_all(
    ptr: *mut VecFluid3D,
    acts_in: *const f32,
    obs_out: *mut f32,
    rew_out: *mut f32,
    done_out: *mut i32,
) {
    let v = unsafe { &mut *ptr };
    let n = v.envs.len();
    let nm = v.n_motors.max(1);
    let acts = unsafe { std::slice::from_raw_parts(acts_in, n * nm) };
    let obs_all = unsafe { std::slice::from_raw_parts_mut(obs_out, n * OBS_DIM) };
    let rews = unsafe { std::slice::from_raw_parts_mut(rew_out, n) };
    let dones = unsafe { std::slice::from_raw_parts_mut(done_out, n) };

    v.envs.par_iter_mut()
        .zip(obs_all.par_chunks_mut(OBS_DIM))
        .zip(rews.par_iter_mut())
        .zip(dones.par_iter_mut())
        .enumerate()
        .for_each(|(i, (((e, o), r), d))| {
            let (rw, dn) = e.step(&acts[i * nm..(i + 1) * nm]);
            *r = rw;
            *d = if dn { 1 } else { 0 };
            e.fill_obs(o);
        });
}

#[no_mangle]
pub extern "C" fn f3d_stats(ptr: *const VecFluid3D, out: *mut f32) {
    // Per env: [score, targets_hit, mean_fwd_speed, head_x, head_y, head_z, energy_used, head_vy]
    let v = unsafe { &*ptr };
    let n = v.envs.len();
    let s = unsafe { std::slice::from_raw_parts_mut(out, n * 6) };
    for (i, e) in v.envs.iter().enumerate() {
        let base = i * 6;
        s[base] = e.score as f32;
        s[base + 1] = e.targets_hit as f32;
        s[base + 2] = (e.speed_sum / (e.steps.max(1) as f64)) as f32;
        s[base + 3] = e.bodies[0].p.x as f32;
        s[base + 4] = e.bodies[0].p.y as f32;
        s[base + 5] = e.bodies[0].p.z as f32;
    }
}

#[no_mangle]
pub extern "C" fn f3d_energy_all(ptr: *const VecFluid3D, out: *mut f32) {
    let v = unsafe { &*ptr };
    let s = unsafe { std::slice::from_raw_parts_mut(out, v.envs.len()) };
    for (i, e) in v.envs.iter().enumerate() {
        s[i] = e.energy_used as f32;
    }
}

#[no_mangle]
pub extern "C" fn f3d_render_state(ptr: *const VecFluid3D, env_i: i32, out: *mut f32) -> i32 {
    let v = unsafe { &*ptr };
    let e = &v.envs[env_i as usize];
    let cap = e.bodies.len() * 7 + 3;
    let buf = unsafe { std::slice::from_raw_parts_mut(out, cap) };
    e.write_render_state(buf) as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_shark_parts() -> Vec<CPart3D> {
        let mut p = Vec::new();
        // 0: Head sphere
        p.push(CPart3D {
            shape: 0, parent_idx: -1, jtype: 0,
            lx: 24.0, ly: 24.0, lz: 24.0, r: 12.0,
            ax: 0.0, ay: 0.0, az: 0.0, bx: 0.0, by: 0.0, bz: 0.0,
            ux: 0.0, uy: 1.0, uz: 0.0, ref_deg: 0.0, min_deg: 0.0, max_deg: 0.0,
            torque: 0.0, speed: 0.0, density: 1.3, bounce: 1.0,
        });
        // 1..7: Vertical-blade S-wave spine (yaw around Y!)
        for i in 0..6 {
            let parent = i as i32;
            let ax = if i == 0 { -12.0 } else { -11.0 };
            let ly = 13.0 + (i as f32) * 1.4;
            p.push(CPart3D {
                shape: 1, parent_idx: parent, jtype: 2,
                lx: 22.0, ly, lz: 3.5, r: 0.0,
                ax, ay: 0.0, az: 0.0, bx: 11.0, by: 0.0, bz: 0.0,
                ux: 0.0, uy: 1.0, uz: 0.0, ref_deg: 0.0, min_deg: -48.0, max_deg: 48.0,
                torque: 3.2, speed: 5.5, density: 0.9, bounce: 0.9,
            });
        }
        p
    }

    #[test]
    fn test_3d_undulation_generates_real_forward_thrust() {
        let parts = test_shark_parts();
        let mut env = Fluid3DEnv::new(MODE_SWIM_3D);
        env.reset(&parts, MODE_SWIM_3D, 1);
        let p0 = env.bodies[0].p;
        let q0 = env.bodies[0].q;
        let fwd0 = q0.rot(V3::new(1.0, 0.0, 0.0));
        // Drive a simple traveling S-wave down the 6 yaw joints!
        for step in 0..120 {
            let t = (step as f64) * 0.05;
            let mut act = [0.0f32; 6];
            for mi in 0..6 {
                act[mi] = (2.0 * PI * 2.1 * t - (mi as f64) * 0.75).sin() as f32;
            }
            let (r, _) = env.step(&act);
            assert!(r.is_finite());
        }
        let disp = env.bodies[0].p.sub(p0).dot(fwd0);
        assert!(disp > 120.0, "3D traveling S-wave should generate strong forward thrust, got disp={disp:.1}");
        for b in &env.bodies {
            assert!(b.p.x.is_finite() && b.p.y.is_finite() && b.p.z.is_finite());
        }
    }

    #[test]
    fn test_3d_ball_drill_stability_and_obs() {
        let parts = test_shark_parts();
        let mut env = Fluid3DEnv::new(MODE_DRILL_3D);
        env.reset(&parts, MODE_DRILL_3D, 7);
        let mut obs = [0.0f32; OBS_DIM];
        for _ in 0..80 {
            let act = [0.2f32; 6];
            let (r, _) = env.step(&act);
            env.fill_obs(&mut obs);
            assert!(r.is_finite());
            for x in obs { assert!(x.is_finite()); }
        }
    }
}
