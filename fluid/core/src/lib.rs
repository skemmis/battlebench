use rayon::prelude::*;
use std::f64::consts::PI;

pub const W: f64 = 960.0;
pub const H: f64 = 540.0;
pub const MARGIN: f64 = 26.0;
pub const GOAL_HALF_H: f64 = 105.0; // 210 px tall top-down goal mouth on left & right walls!
pub const ORB_R: f64 = 18.0;

pub const HZ: f64 = 60.0;
pub const SUB: usize = 4;
pub const DT: f64 = 1.0 / (HZ * SUB as f64);
pub const ITER: usize = 10;
pub const POS_ITER: usize = 3;
pub const DECIDE_EVERY: usize = 3; // 20 Hz neural updates

pub const MAX_MOTORS: usize = 28;
pub const SEG_OBS_DIM: usize = 20;
pub const HEAD_OBS_DIM: usize = 14;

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

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CSegDef {
    pub parent_idx: i32,
    pub shape: i32, // 0=cell (circle), 1=rod (capsule/box)
    pub joint: i32, // 0=none, 1=fixed, 2=servo
    pub role: i32,  // 0=propulsor (Stage 1 trained), 1=manipulator (passive dead-weight in Stage 1!)
    pub r: f64,
    pub w: f64,
    pub h: f64,
    pub ax: f64,
    pub ay: f64,
    pub bx: f64,
    pub by: f64,
    pub angle_deg: f64,
    pub min_a_deg: f64,
    pub max_a_deg: f64,
    pub torque: f64,
    pub speed: f64,
    pub density: f64,
    pub flank: f64,
    pub chain_pos: f64,
    pub row_pos: f64,
    pub depth: f64,
}

#[derive(Clone)]
struct Body {
    is_circle: bool,
    is_orb: bool,
    x: f64, y: f64, vx: f64, vy: f64, a: f64, w: f64,
    m: f64, inv_m: f64, inv_i: f64,
    hw: f64, hh: f64, r: f64,
    side: i32, // -1=orb, 0=Blue, 1=Red
    tree_id: i32,
    v_par: f64,
    v_perp: f64,
    flank: f64,
    chain_pos: f64,
    row_pos: f64,
    depth: f64,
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
    jtype: i32, // 1=fixed, 2=servo
    a_idx: usize, b_idx: usize,
    ax: f64, ay: f64, bx: f64, by: f64,
    ref_angle: f64,
    min_a: f64, max_a: f64,
    max_torque: f64, max_speed: f64,
    input: f64,
    j_mot: f64, j_lim: f64,
}

#[derive(Clone)]
struct OrgState {
    core_idx: usize,
    body_indices: Vec<usize>,
    motor_joints: Vec<usize>,
    prev_act: [f64; MAX_MOTORS],
}

fn make_orb(x: f64, y: f64, vx: f64, vy: f64) -> Body {
    let m = 1.9;
    let r = ORB_R;
    let inertia = 0.5 * m * r * r;
    Body {
        is_circle: true, is_orb: true,
        x, y, vx, vy, a: 0.0, w: 0.0,
        m, inv_m: 1.0 / m, inv_i: 1.0 / inertia,
        hw: r, hh: r, r, side: -1, tree_id: 0,
        v_par: 0.0, v_perp: 0.0, flank: 0.0, chain_pos: 0.0, row_pos: 0.0, depth: 0.0,
    }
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
        if j.max_torque > 0.0 {
            let max_imp = j.max_torque * DT;
            let target_rel = 0.5 * (j.min_a + j.max_a) + 0.5 * (j.max_a - j.min_a) * u;
            let err = wrap(target_rel - rel);
            let target_w = clamp(err * 16.0, -j.max_speed, j.max_speed);
            let old = j.j_mot;
            j.j_mot = clamp(old + (target_w - (bodies[bi].w - bodies[ai].w)) / k_ang, -max_imp, max_imp);
            let dj = j.j_mot - old;
            bodies[ai].w -= dj * inv_ia;
            bodies[bi].w += dj * inv_ib;
        }
        if rel < j.min_a || rel > j.max_a {
            let err = if rel < j.min_a { rel - j.min_a } else { rel - j.max_a };
            let c_bias = clamp(0.06 * err / DT, -1.0, 1.0);
            let raw = -((bodies[bi].w - bodies[ai].w) + c_bias) / k_ang;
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

/// Universal Anisotropic Hydrodynamic Drag (Resistive Force Theory — ZERO free lunches!).
/// Every segment experiences ordinary fluid drag proportional strictly to projected area:
/// edge-on area ~ thickness (h), broadside area ~ length (L).
fn apply_fluid_drag(b: &mut Body) {
    if b.is_orb {
        let sp = b.vx.hypot(b.vy);
        let drag = (0.24 + 0.0015 * sp) * DT;
        let k = (1.0 - drag).max(0.75);
        b.vx *= k; b.vy *= k; b.w *= 0.992;
        return;
    }
    if b.is_circle {
        // Round cell body: 100% isotropic drag (same in every direction!)
        let sp = b.vx.hypot(b.vy);
        let area = b.r / 14.0;
        let f_lin = 0.42 * area;
        let f_quad = 0.0032 * area * sp;
        let damp = ((f_lin + f_quad) * b.inv_m * DT).min(0.45);
        b.vx *= 1.0 - damp;
        b.vy *= 1.0 - damp;
        let wdamp = (1.5 * area * DT).min(0.35);
        b.w *= 1.0 - wdamp;
        let (s, c) = b.a.sin_cos();
        b.v_par = b.vx * c + b.vy * s;
        b.v_perp = -b.vx * s + b.vy * c;
        return;
    }
    // Slim rod segment: integrate directional fluid resistance at 3 points along its length [-0.36L, 0, +0.36L]
    let (s, c) = b.a.sin_cos();
    let tx = c; let ty = s;
    let nx = -s; let ny = c;
    let len = b.hw * 2.0;
    let thk = b.hh * 2.0;
    let area_par = thk / 20.0;
    let area_perp = len / 20.0;

    // Store center local fluid velocities for proprioception
    b.v_par = b.vx * tx + b.vy * ty;
    b.v_perp = b.vx * nx + b.vy * ny;

    let mut fx_tot = 0.0;
    let mut fy_tot = 0.0;
    let mut tau_tot = 0.0;
    let offsets = [-0.36 * len, 0.0, 0.36 * len];
    for &off in &offsets {
        // Point velocity at offset along rod axis: v + w x (off * t) = v + w * off * n
        let vx_p = b.vx + b.w * off * nx;
        let vy_p = b.vy + b.w * off * ny;
        let vp = vx_p * tx + vy_p * ty;
        let vn = vx_p * nx + vy_p * ny;
        // Pure linear Stokes + quadratic form drag proportional strictly to edge thickness vs broadside length!
        let fp = -(0.18 * vp + 0.0018 * vp.abs() * vp) * area_par / 3.0;
        let fn_ = -(3.10 * vn + 0.056 * vn.abs() * vn) * area_perp / 3.0;
        let fx = fp * tx + fn_ * nx;
        let fy = fp * ty + fn_ * ny;
        fx_tot += fx;
        fy_tot += fy;
        tau_tot += off * fn_; // (off * t) x (fn * n) = off * fn
    }
    // Unconditionally stable impulse clamp so fluid drag can never overshoot velocity sign
    let dvx = fx_tot * b.inv_m * DT;
    let dvy = fy_tot * b.inv_m * DT;
    let max_dv = b.vx.hypot(b.vy) * 0.65 + 45.0;
    let dv_mag = dvx.hypot(dvy);
    if dv_mag > max_dv && dv_mag > 1e-6 {
        let sc = max_dv / dv_mag;
        b.vx += dvx * sc; b.vy += dvy * sc;
    } else {
        b.vx += dvx; b.vy += dvy;
    }
    let dw = clamp(tau_tot * b.inv_i * DT, -b.w.abs() * 0.65 - 4.0, b.w.abs() * 0.65 + 4.0);
    b.w += dw;
}

/// Capsule/circle soft-elastic collision between different trees (organism vs orb, organism vs organism).
fn resolve_pair_collision(bodies: &mut [Body], i: usize, j: usize, orb_hit_imp: &mut [f64; 2]) {
    let (ax, ay, ar, a_orb, a_side) = {
        let a = &bodies[i];
        let r = if a.is_circle { a.r } else { a.hh + 2.0 };
        (a.x, a.y, r, a.is_orb, a.side)
    };
    let (bx, by, br, b_orb, b_side) = {
        let b = &bodies[j];
        let r = if b.is_circle { b.r } else { b.hh + 2.0 };
        (b.x, b.y, r, b.is_orb, b.side)
    };
    // Fast closest-point check for rods vs circles (approximated cleanly by capsule segment)
    let (pa_x, pa_y, pb_x, pb_y) = {
        let a = &bodies[i]; let b = &bodies[j];
        let (ax0, ay0) = if !a.is_circle {
            let (s, c) = a.a.sin_cos();
            let t = clamp((b.x - a.x) * c + (b.y - a.y) * s, -a.hw, a.hw);
            (a.x + t * c, a.y + t * s)
        } else { (a.x, a.y) };
        let (bx0, by0) = if !b.is_circle {
            let (s, c) = b.a.sin_cos();
            let t = clamp((ax0 - b.x) * c + (ay0 - b.y) * s, -b.hw, b.hw);
            (b.x + t * c, b.y + t * s)
        } else { (b.x, b.y) };
        (ax0, ay0, bx0, by0)
    };
    let dx = pb_x - pa_x; let dy = pb_y - pa_y;
    let min_d = ar + br;
    let d2 = dx * dx + dy * dy;
    if d2 >= min_d * min_d { return; }
    let d = d2.sqrt().max(1e-5);
    let nx = dx / d; let ny = dy / d;
    let pen = min_d - d;

    let inv_ma = bodies[i].inv_m; let inv_mb = bodies[j].inv_m;
    let inv_sum = inv_ma + inv_mb;
    if inv_sum <= 0.0 { return; }
    let corr = pen * 0.55 / inv_sum;
    bodies[i].x -= nx * corr * inv_ma; bodies[i].y -= ny * corr * inv_ma;
    bodies[j].x += nx * corr * inv_mb; bodies[j].y += ny * corr * inv_mb;

    let rax = pa_x - bodies[i].x; let ray = pa_y - bodies[i].y;
    let rbx = pb_x - bodies[j].x; let rby = pb_y - bodies[j].y;
    let vax = bodies[i].vx - bodies[i].w * ray; let vay = bodies[i].vy + bodies[i].w * rax;
    let vbx = bodies[j].vx - bodies[j].w * rby; let vby = bodies[j].vy + bodies[j].w * rbx;
    let vn = (vbx - vax) * nx + (vby - vay) * ny;
    if vn >= 0.0 { return; }

    let ran = rax * ny - ray * nx;
    let rbn = rbx * ny - rby * nx;
    let k = inv_ma + inv_mb + ran * ran * bodies[i].inv_i + rbn * rbn * bodies[j].inv_i;
    let e = if a_orb || b_orb { 0.82 } else { 0.35 };
    let jn = -(1.0 + e) * vn / k.max(1e-9);
    bodies[i].apply_impulse(-jn * nx, -jn * ny, rax, ray);
    bodies[j].apply_impulse(jn * nx, jn * ny, rbx, rby);

    if a_orb && b_side >= 0 {
        let s = b_side as usize;
        let sg = if s == 0 { 1.0 } else { -1.0 };
        let jx_orb = -jn * nx;
        if jx_orb * sg > 0.0 { orb_hit_imp[s] += jx_orb * sg; }
    } else if b_orb && a_side >= 0 {
        let s = a_side as usize;
        let sg = if s == 0 { 1.0 } else { -1.0 };
        let jx_orb = jn * nx;
        if jx_orb * sg > 0.0 { orb_hit_imp[s] += jx_orb * sg; }
    }
}

struct Rng64(u64);
impl Rng64 {
    fn new(seed: u64) -> Self { Self(seed.wrapping_add(0x9E3779B97F4A7C15)) }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn f64(&mut self) -> f64 { (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64) }
    fn range(&mut self, lo: f64, hi: f64) -> f64 { lo + (hi - lo) * self.f64() }
}

pub struct FluidEnv {
    bodies: Vec<Body>,
    joints: Vec<Joint>,
    orgs: [OrgState; 2],
    orb_idx: usize,
    bot_ids: [usize; 2],
    mode: i32, // 1=Stage 1 Emergent Foraging (solo 360 deg), 2=Stage 2 1v1 Fluid Soccer
    t: f64,
    max_t: f64,
    done: bool,
    target_x: f64,
    target_y: f64,
    target_spawn_t: f64,
    nutrients: i32,
    score: [i32; 2],
    prev_dist: [f64; 2],
    last_orb_x: f64,
    orb_hit_imp: [f64; 2],
    speed_sum: f64,
    speed_cnt: i32,
    rng: Rng64,
}

impl FluidEnv {
    fn new() -> Self {
        let empty = OrgState { core_idx: 0, body_indices: Vec::new(), motor_joints: Vec::new(), prev_act: [0.0; MAX_MOTORS] };
        Self {
            bodies: Vec::new(), joints: Vec::new(), orgs: [empty.clone(), empty],
            orb_idx: 0, bot_ids: [0, 0], mode: 1, t: 0.0, max_t: 25.0, done: false,
            target_x: 600.0, target_y: 270.0, target_spawn_t: 0.0, nutrients: 0,
            score: [0, 0], prev_dist: [200.0, 200.0], last_orb_x: W * 0.5,
            orb_hit_imp: [0.0, 0.0], speed_sum: 0.0, speed_cnt: 0, rng: Rng64::new(7),
        }
    }

    fn spawn_org(&mut self, parts: &[CSegDef], side: usize, sx: f64, sy: f64, heading: f64) {
        let tree_id = (side + 1) as i32;
        let base_idx = self.bodies.len();
        let mut body_indices = Vec::with_capacity(parts.len());
        let mut motor_joints = Vec::new();

        for (pi, def) in parts.iter().enumerate() {
            let is_circle = def.shape == 0;
            let dens = if def.density > 0.05 { def.density } else { 1.0 };
            let (m, hw, hh, r, inertia) = if is_circle {
                let rad = def.r.max(6.0);
                let mass = (PI * rad * rad * 0.0055 * dens).max(1.2);
                (mass, rad, rad, rad, (0.5 * mass * rad * rad).max(35.0))
            } else {
                let w = def.w.max(6.0); let h = def.h.max(2.0);
                let mass = (w * h * 0.0075 * dens).max(0.32);
                let inrt = (mass * (w * w + h * h) / 12.0).max(12.0);
                (mass, w * 0.5, h * 0.5, 0.0, inrt)
            };
            let mut body = Body {
                is_circle, is_orb: false,
                x: sx, y: sy, vx: 0.0, vy: 0.0, a: wrap(heading), w: 0.0,
                m, inv_m: 1.0 / m, inv_i: 1.0 / inertia, hw, hh, r,
                side: side as i32, tree_id,
                v_par: 0.0, v_perp: 0.0,
                flank: def.flank, chain_pos: def.chain_pos, row_pos: def.row_pos, depth: def.depth,
            };
            let bidx = base_idx + pi;
            if def.parent_idx >= 0 {
                let pidx = base_idx + def.parent_idx as usize;
                let parent = &self.bodies[pidx];
                let rel_ang = def.angle_deg * PI / 180.0;
                body.a = wrap(parent.a + rel_ang);
                let (wax, way) = parent.to_world(def.ax, def.ay);
                let (s, c) = body.a.sin_cos();
                body.x = wax - (def.bx * c - def.by * s);
                body.y = way - (def.bx * s + def.by * c);

                let jidx = self.joints.len();
                self.joints.push(Joint {
                    jtype: def.joint, a_idx: pidx, b_idx: bidx,
                    ax: def.ax, ay: def.ay, bx: def.bx, by: def.by,
                    ref_angle: rel_ang,
                    min_a: def.min_a_deg * PI / 180.0,
                    max_a: def.max_a_deg * PI / 180.0,
                    max_torque: (if def.torque > 0.0 { def.torque } else { 1.0 }) * 125000.0,
                    max_speed: (if def.speed > 0.0 { def.speed } else { 2.0 }) * 9.5,
                    input: 0.0, j_mot: 0.0, j_lim: 0.0,
                });
                if def.joint == 2 && def.role == 0 { motor_joints.push(jidx); }
            }
            self.bodies.push(body);
            body_indices.push(bidx);
        }
        self.orgs[side] = OrgState { core_idx: base_idx, body_indices, motor_joints, prev_act: [0.0; MAX_MOTORS] };
    }

    fn spawn_nutrient(&mut self) {
        let c = &self.bodies[self.orgs[0].core_idx];
        let mut tx = W * 0.5; let mut ty = H * 0.5;
        for _ in 0..10 {
            let cx = self.rng.range(MARGIN + 85.0, W - MARGIN - 85.0);
            let cy = self.rng.range(MARGIN + 65.0, H - MARGIN - 65.0);
            let d = (cx - c.x).hypot(cy - c.y);
            tx = cx; ty = cy;
            if d > 190.0 && d < 520.0 { break; }
        }
        self.target_x = tx; self.target_y = ty;
        self.target_spawn_t = self.t;
    }

    fn reset_soccer_kickoff(&mut self, builds: &[Vec<CSegDef>]) {
        self.bodies.clear();
        self.joints.clear();
        let y0 = H * 0.5 + self.rng.range(-70.0, 70.0);
        let y1 = H * 0.5 + self.rng.range(-70.0, 70.0);
        let h0 = self.rng.range(-0.35, 0.35);
        let h1 = wrap(PI + self.rng.range(-0.35, 0.35));
        self.spawn_org(&builds[self.bot_ids[0]], 0, 230.0, y0, h0);
        self.spawn_org(&builds[self.bot_ids[1]], 1, W - 230.0, y1, h1);
        self.orb_idx = self.bodies.len();
        self.bodies.push(make_orb(
            W * 0.5 + self.rng.range(-18.0, 18.0),
            H * 0.5 + self.rng.range(-55.0, 55.0),
            self.rng.range(-20.0, 20.0),
            self.rng.range(-20.0, 20.0),
        ));
        self.last_orb_x = self.bodies[self.orb_idx].x;
        for s in 0..2 {
            let c = &self.bodies[self.orgs[s].core_idx];
            self.prev_dist[s] = (self.bodies[self.orb_idx].x - c.x).hypot(self.bodies[self.orb_idx].y - c.y);
        }
    }

    pub fn reset(&mut self, builds: &[Vec<CSegDef>], bot_a: usize, bot_b: usize, mode: i32, seed: u64) {
        self.bot_ids = [bot_a, bot_b];
        self.mode = mode;
        self.t = 0.0;
        self.max_t = if mode == 1 { 24.0 } else { 36.0 };
        self.done = false;
        self.nutrients = 0;
        self.score = [0, 0];
        self.speed_sum = 0.0;
        self.speed_cnt = 0;
        self.rng = Rng64::new(seed);
        self.bodies.clear();
        self.joints.clear();

        if mode == 1 {
            let sx = self.rng.range(240.0, W - 240.0);
            let sy = self.rng.range(150.0, H - 150.0);
            let hd = self.rng.range(-PI, PI);
            self.spawn_org(&builds[bot_a], 0, sx, sy, hd);
            self.spawn_nutrient();
            let c = &self.bodies[self.orgs[0].core_idx];
            self.prev_dist[0] = (self.target_x - c.x).hypot(self.target_y - c.y);
        } else {
            self.reset_soccer_kickoff(builds);
        }
    }

    fn step_sub(&mut self) {
        for b in &mut self.bodies { apply_fluid_drag(b); }
        for j in &mut self.joints { j.j_mot = 0.0; j.j_lim = 0.0; }
        for _ in 0..ITER {
            for ji in 0..self.joints.len() { solve_joint_vel(&mut self.joints[ji], &mut self.bodies); }
        }
        // Soft dish walls (with top-down goal pockets on left/right walls in Mode 2!)
        let g_top = H * 0.5 - GOAL_HALF_H;
        let g_bot = H * 0.5 + GOAL_HALF_H;
        for b in &mut self.bodies {
            let sp = b.vx.hypot(b.vy);
            let cap = if b.is_orb { 620.0 } else { 420.0 };
            if sp > cap { let sc = cap / sp; b.vx *= sc; b.vy *= sc; }
            b.w = clamp(b.w, -20.0, 20.0);
            b.x += b.vx * DT; b.y += b.vy * DT; b.a = wrap(b.a + b.w * DT);

            let rad = if b.is_circle { b.r } else { b.hh + 2.0 };
            let in_goal_y = self.mode == 2 && b.is_orb && b.y > g_top + rad * 0.5 && b.y < g_bot - rad * 0.5;
            if !in_goal_y {
                if b.x < MARGIN + rad { b.x = MARGIN + rad; if b.vx < 0.0 { b.vx *= -0.78; } }
                if b.x > W - MARGIN - rad { b.x = W - MARGIN - rad; if b.vx > 0.0 { b.vx *= -0.78; } }
            }
            if b.y < MARGIN + rad { b.y = MARGIN + rad; if b.vy < 0.0 { b.vy *= -0.78; } }
            if b.y > H - MARGIN - rad { b.y = H - MARGIN - rad; if b.vy > 0.0 { b.vy *= -0.78; } }

            // Smooth 45-degree beveled petri-dish corners (prevents dead-corner orb traps!)
            const BV: f64 = 88.0;
            const INV_SQ2: f64 = 0.7071067811865476;
            let th = BV + rad * 1.41421356;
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
                }
            }
        }
        // Cross-tree collisions (organism vs orb & organism vs organism)
        let nb = self.bodies.len();
        for i in 0..nb {
            for j in (i + 1)..nb {
                let ta = self.bodies[i].tree_id;
                let tb = self.bodies[j].tree_id;
                if ta > 0 && ta == tb { continue; }
                resolve_pair_collision(&mut self.bodies, i, j, &mut self.orb_hit_imp);
            }
        }
        for _ in 0..POS_ITER { solve_positions(&mut self.bodies, &self.joints); }
    }

    pub fn fill_obs(&self, side: usize, out_seg: &mut [f32], out_head: &mut [f32]) {
        for x in out_seg.iter_mut() { *x = 0.0; }
        for x in out_head.iter_mut() { *x = 0.0; }
        let me = &self.orgs[side];
        let mc = &self.bodies[me.core_idx];
        let (sa, ca) = mc.a.sin_cos(); // head forward unit = (ca, sa), head right = (-sa, ca)

        // Target in head-egocentric frame (nutrient in Stage 1, live orb in Stage 2!)
        let (tx, ty, tvx, tvy) = if self.mode == 1 {
            (self.target_x, self.target_y, 0.0, 0.0)
        } else {
            let ob = &self.bodies[self.orb_idx];
            (ob.x, ob.y, ob.vx, ob.vy)
        };
        let dx = tx - mc.x; let dy = ty - mc.y;
        let t_fwd = dx * ca + dy * sa;
        let t_lat = -dx * sa + dy * ca;
        let t_dist = dx.hypot(dy);
        let v_fwd = mc.vx * ca + mc.vy * sa;
        let v_lat = -mc.vx * sa + mc.vy * ca;
        let tv_fwd = tvx * ca + tvy * sa;
        let tv_lat = -tvx * sa + tvy * ca;

        // Goal / opponent direction in head-egocentric frame (zeroed cleanly in Stage 1!)
        let (g_fwd, g_lat, o_fwd, o_lat) = if self.mode == 2 {
            let gx = if side == 0 { W - MARGIN } else { MARGIN };
            let gy = H * 0.5;
            let gdx = gx - mc.x; let gdy = gy - mc.y;
            let oc = &self.bodies[self.orgs[1 - side].core_idx];
            let odx = oc.x - mc.x; let ody = oc.y - mc.y;
            (
                (gdx * ca + gdy * sa) / 500.0,
                (-gdx * sa + gdy * ca) / 500.0,
                (odx * ca + ody * sa) / 400.0,
                (-odx * sa + ody * ca) / 400.0,
            )
        } else { (0.0, 0.0, 0.0, 0.0) };

        let wall_d = (mc.x - MARGIN).min(W - MARGIN - mc.x).min(mc.y - MARGIN).min(H - MARGIN - mc.y);
        let wall_prox = clamp(1.0 - wall_d / 90.0, 0.0, 1.0);

        // Head observation (14 floats for centralized critic)
        out_head[0] = clamp(t_fwd / 320.0, -2.0, 2.0) as f32;
        out_head[1] = clamp(t_lat / 320.0, -2.0, 2.0) as f32;
        out_head[2] = clamp(t_dist / 450.0, 0.0, 2.5) as f32;
        out_head[3] = clamp(v_fwd / 220.0, -2.0, 2.0) as f32;
        out_head[4] = clamp(v_lat / 220.0, -2.0, 2.0) as f32;
        out_head[5] = clamp(mc.w / 8.0, -2.0, 2.0) as f32;
        out_head[6] = clamp(tv_fwd / 300.0, -2.0, 2.0) as f32;
        out_head[7] = clamp(tv_lat / 300.0, -2.0, 2.0) as f32;
        out_head[8] = clamp(g_fwd, -2.0, 2.0) as f32;
        out_head[9] = clamp(g_lat, -2.0, 2.0) as f32;
        out_head[10] = clamp(o_fwd, -2.0, 2.0) as f32;
        out_head[11] = clamp(o_lat, -2.0, 2.0) as f32;
        out_head[12] = wall_prox as f32;
        out_head[13] = if self.mode == 1 { 0.0 } else { 1.0 };

        // Per-segment local observations (M x 20 floats — EVERY segment runs the same shared brain!)
        for (mi, &jidx) in me.motor_joints.iter().enumerate().take(MAX_MOTORS) {
            let j = &self.joints[jidx];
            let a = &self.bodies[j.a_idx];
            let b = &self.bodies[j.b_idx];
            let sym = if b.flank < 0.0 { -1.0 } else { 1.0 };
            let rel_a = wrap((b.a - a.a) - j.ref_angle);
            let rel_w = b.w - a.w;
            let base = mi * SEG_OBS_DIM;
            // 0..6: local proprioception + local fluid resistance (bilaterally mirrored across flanks)
            out_seg[base]     = clamp((sym * rel_a) / PI, -1.0, 1.0) as f32;
            out_seg[base + 1] = clamp((sym * rel_w) / 10.0, -1.5, 1.5) as f32;
            out_seg[base + 2] = me.prev_act[mi] as f32;
            out_seg[base + 3] = clamp(b.v_par / 220.0, -2.0, 2.0) as f32;
            out_seg[base + 4] = clamp((sym * b.v_perp) / 220.0, -2.0, 2.0) as f32;
            out_seg[base + 5] = ((b.hw * 2.0) / 22.0) as f32;
            // 6..10: structural body-plan coordinates
            out_seg[base + 6] = b.flank.abs() as f32;
            out_seg[base + 7] = b.chain_pos as f32;
            out_seg[base + 8] = b.row_pos as f32;
            out_seg[base + 9] = b.depth as f32;
            // 10..14: head steering gradient (target / orb direction in anatomical side-relative frame)
            out_seg[base + 10] = clamp(t_fwd / 320.0, -2.0, 2.0) as f32;
            out_seg[base + 11] = clamp((sym * t_lat) / 320.0, -2.0, 2.0) as f32;
            out_seg[base + 12] = clamp(t_dist / 450.0, 0.0, 2.5) as f32;
            out_seg[base + 13] = clamp(v_fwd / 220.0, -2.0, 2.0) as f32;
            // 14..18: goal / opponent steering cues (0 in Stage 1, live in Stage 2!)
            out_seg[base + 14] = clamp(g_fwd, -2.0, 2.0) as f32;
            out_seg[base + 15] = clamp(sym * g_lat, -2.0, 2.0) as f32;
            out_seg[base + 16] = clamp(sym * o_lat, -2.0, 2.0) as f32;
            out_seg[base + 17] = if self.mode == 1 { 0.0 } else { 1.0 };
            // 18..20: raw 2.2 Hz metabolic heartbeat (zero prescribed stroke or phase lag!)
            out_seg[base + 18] = (2.0 * PI * 2.2 * self.t).sin() as f32;
            out_seg[base + 19] = (2.0 * PI * 2.2 * self.t).cos() as f32;
        }
    }

    pub fn step_decision(&mut self, builds: &[Vec<CSegDef>], act_a: &[f32], act_b: &[f32], shaping_w: f64) -> (f32, f32, bool, i32) {
        if self.done { return (0.0, 0.0, true, -1); }
        let n_sides = if self.mode == 1 { 1 } else { 2 };
        let mut energy = [0.0_f64; 2];

        for side in 0..n_sides {
            let act = if side == 0 { act_a } else { act_b };
            let nm = self.orgs[side].motor_joints.len().min(MAX_MOTORS);
            let mut da2 = 0.0;
            for mi in 0..nm {
                let raw = clamp(act[mi] as f64, -1.0, 1.0);
                let prev = self.orgs[side].prev_act[mi];
                let tgt = prev + 0.62 * (raw - prev);
                let d = tgt - prev;
                da2 += d * d;
                self.orgs[side].prev_act[mi] = tgt;
                let jidx = self.orgs[side].motor_joints[mi];
                let sym = if self.bodies[self.joints[jidx].b_idx].flank < 0.0 { -1.0 } else { 1.0 };
                self.joints[jidx].input = sym * tgt;
            }
            energy[side] = if nm > 0 { da2 / (nm as f64) } else { 0.0 };
        }

        self.orb_hit_imp = [0.0, 0.0];
        for _ in 0..DECIDE_EVERY {
            for _ in 0..SUB { self.step_sub(); }
            self.t += 1.0 / HZ;
        }

        let mut rew = [0.0_f64; 2];

        // --- STAGE 1: EMERGENT 360-DEGREE FLUID SWIMMING & NUTRIENT FORAGING ---
        if self.mode == 1 {
            let c = &self.bodies[self.orgs[0].core_idx];
            let (sa, ca) = c.a.sin_cos();
            let dx = self.target_x - c.x; let dy = self.target_y - c.y;
            let dist = dx.hypot(dy);
            let prog = clamp(self.prev_dist[0] - dist, -25.0, 25.0);
            self.prev_dist[0] = dist;

            let sp = c.vx.hypot(c.vy);
            self.speed_sum += sp;
            self.speed_cnt += 1;

            // Head alignment toward target encourages natural forward-facing swimming
            let dir_x = dx / dist.max(1.0); let dir_y = dy / dist.max(1.0);
            let align = ca * dir_x + sa * dir_y;

            rew[0] += 0.075 * prog;
            rew[0] += 0.012 * align;
            rew[0] -= 0.002 * energy[0];

            // Check nutrient collection by head/body cells
            let mut hit = dist < 34.0;
            if !hit {
                for &bi in &self.orgs[0].body_indices {
                    let b = &self.bodies[bi];
                    if b.is_circle && (b.x - self.target_x).hypot(b.y - self.target_y) < b.r + 16.0 {
                        hit = true; break;
                    }
                }
            }
            if hit {
                self.nutrients += 1;
                let dt_n = (self.t - self.target_spawn_t).max(0.15);
                let spd_bonus = clamp(1.0 - (dt_n - 0.8) / 5.0, 0.0, 1.0);
                rew[0] += 7.0 + 6.0 * spd_bonus;
                self.spawn_nutrient();
                let c2 = &self.bodies[self.orgs[0].core_idx];
                self.prev_dist[0] = (self.target_x - c2.x).hypot(self.target_y - c2.y);
            }
            if self.t >= self.max_t { self.done = true; }
            return (rew[0] as f32, 0.0, self.done, self.nutrients);
        }

        // --- STAGE 2: LIVE 1v1 TOP-DOWN FLUID SOCCER (360° FLANKING, CIRCLING, PASSING!) ---
        let orb_x = self.bodies[self.orb_idx].x;
        let orb_y = self.bodies[self.orb_idx].y;
        let d_orb_x = clamp(orb_x - self.last_orb_x, -55.0, 55.0);
        self.last_orb_x = orb_x;

        for s in 0..2 {
            let sg = if s == 0 { 1.0 } else { -1.0 };
            let c = &self.bodies[self.orgs[s].core_idx];
            // Ideal 360-degree attacking point right BEHIND the orb along the line from opponent's goal!
            let gx = if s == 0 { W - MARGIN } else { MARGIN };
            let gy = H * 0.5;
            let to_gx = gx - orb_x; let to_gy = gy - orb_y;
            let glen = to_gx.hypot(to_gy).max(1.0);
            let atk_x = clamp(orb_x - (to_gx / glen) * 32.0, MARGIN + 25.0, W - MARGIN - 25.0);
            let atk_y = clamp(orb_y - (to_gy / glen) * 32.0, MARGIN + 25.0, H - MARGIN - 25.0);
            let d_atk = (atk_x - c.x).hypot(atk_y - c.y);
            let d_app = clamp(self.prev_dist[s] - d_atk, -25.0, 25.0);
            self.prev_dist[s] = d_atk;

            rew[s] += shaping_w * 0.042 * (d_orb_x * sg);
            rew[s] += shaping_w * 0.022 * d_app;
            rew[s] += shaping_w * 0.005 * self.orb_hit_imp[s].min(300.0);
            rew[s] -= 0.012 * energy[s];
        }

        let mut scored: i32 = -1;
        if orb_x > W - MARGIN + 6.0 { scored = 0; }
        else if orb_x < MARGIN - 6.0 { scored = 1; }

        if scored >= 0 {
            let sc = scored as usize;
            self.score[sc] += 1;
            rew[sc] += 20.0;
            rew[1 - sc] -= 20.0;
            self.reset_soccer_kickoff(builds);
        }

        if self.t >= self.max_t {
            self.done = true;
            let w = if self.score[0] > self.score[1] { 0 } else if self.score[1] > self.score[0] { 1 } else { -1 };
            return (rew[0] as f32, rew[1] as f32, true, w);
        }
        (rew[0] as f32, rew[1] as f32, false, -1)
    }
}

pub struct VecFluidEnv {
    builds: Vec<Vec<CSegDef>>,
    envs: Vec<FluidEnv>,
}

#[no_mangle]
pub extern "C" fn fvec_create(n_envs: i32, n_bots: i32, part_counts: *const i32, parts_flat: *const CSegDef) -> *mut VecFluidEnv {
    let counts = unsafe { std::slice::from_raw_parts(part_counts, n_bots as usize) };
    let total: usize = counts.iter().map(|&c| c as usize).sum();
    let flat = unsafe { std::slice::from_raw_parts(parts_flat, total) };
    let mut builds = Vec::with_capacity(n_bots as usize);
    let mut off = 0;
    for &c in counts {
        builds.push(flat[off..off + c as usize].to_vec());
        off += c as usize;
    }
    let envs = (0..n_envs as usize).map(|_| FluidEnv::new()).collect();
    Box::into_raw(Box::new(VecFluidEnv { builds, envs }))
}

#[no_mangle]
pub extern "C" fn fvec_destroy(ptr: *mut VecFluidEnv) {
    if !ptr.is_null() { unsafe { drop(Box::from_raw(ptr)); } }
}

#[no_mangle]
pub extern "C" fn fvec_reset_one(
    ptr: *mut VecFluidEnv, env_i: i32, bot_a: i32, bot_b: i32, mode: i32, seed: u64,
    out_seg_a: *mut f32, out_head_a: *mut f32,
    out_seg_b: *mut f32, out_head_b: *mut f32,
) {
    let v = unsafe { &mut *ptr };
    let env = &mut v.envs[env_i as usize];
    env.reset(&v.builds, bot_a as usize, bot_b as usize, mode, seed);
    let sa = unsafe { std::slice::from_raw_parts_mut(out_seg_a, MAX_MOTORS * SEG_OBS_DIM) };
    let ha = unsafe { std::slice::from_raw_parts_mut(out_head_a, HEAD_OBS_DIM) };
    env.fill_obs(0, sa, ha);
    if !out_seg_b.is_null() && !out_head_b.is_null() {
        let sb = unsafe { std::slice::from_raw_parts_mut(out_seg_b, MAX_MOTORS * SEG_OBS_DIM) };
        let hb = unsafe { std::slice::from_raw_parts_mut(out_head_b, HEAD_OBS_DIM) };
        if mode == 2 { env.fill_obs(1, sb, hb); } else { for x in sb { *x = 0.0; } for x in hb { *x = 0.0; } }
    }
}

#[no_mangle]
pub extern "C" fn fvec_step(
    ptr: *mut VecFluidEnv,
    act_a: *const f32, act_b: *const f32, shaping_w: f32,
    out_seg_a: *mut f32, out_head_a: *mut f32,
    out_seg_b: *mut f32, out_head_b: *mut f32,
    out_rew_a: *mut f32, out_rew_b: *mut f32,
    out_done: *mut u8, out_winner: *mut i32,
) {
    let v = unsafe { &mut *ptr };
    let n = v.envs.len();
    let aa = unsafe { std::slice::from_raw_parts(act_a, n * MAX_MOTORS) };
    let ab = unsafe { std::slice::from_raw_parts(act_b, n * MAX_MOTORS) };
    let sa = unsafe { std::slice::from_raw_parts_mut(out_seg_a, n * MAX_MOTORS * SEG_OBS_DIM) };
    let ha = unsafe { std::slice::from_raw_parts_mut(out_head_a, n * HEAD_OBS_DIM) };
    let sb = unsafe { std::slice::from_raw_parts_mut(out_seg_b, n * MAX_MOTORS * SEG_OBS_DIM) };
    let hb = unsafe { std::slice::from_raw_parts_mut(out_head_b, n * HEAD_OBS_DIM) };
    let ra = unsafe { std::slice::from_raw_parts_mut(out_rew_a, n) };
    let rb = unsafe { std::slice::from_raw_parts_mut(out_rew_b, n) };
    let dn = unsafe { std::slice::from_raw_parts_mut(out_done, n) };
    let wn = unsafe { std::slice::from_raw_parts_mut(out_winner, n) };
    let builds = &v.builds;

    v.envs.par_iter_mut()
        .zip(sa.par_chunks_mut(MAX_MOTORS * SEG_OBS_DIM))
        .zip(ha.par_chunks_mut(HEAD_OBS_DIM))
        .zip(sb.par_chunks_mut(MAX_MOTORS * SEG_OBS_DIM))
        .zip(hb.par_chunks_mut(HEAD_OBS_DIM))
        .zip(ra.par_iter_mut())
        .zip(rb.par_iter_mut())
        .zip(dn.par_iter_mut())
        .zip(wn.par_iter_mut())
        .enumerate()
        .for_each(|(i, ((((((((env, sai), hai), sbi), hbi), rai), rbi), dni), wni))| {
            let (r0, r1, done, win) = env.step_decision(
                builds,
                &aa[i * MAX_MOTORS..(i + 1) * MAX_MOTORS],
                &ab[i * MAX_MOTORS..(i + 1) * MAX_MOTORS],
                shaping_w as f64,
            );
            *rai = r0; *rbi = r1;
            *dni = if done { 1 } else { 0 };
            *wni = win;
            env.fill_obs(0, sai, hai);
            if env.mode == 2 { env.fill_obs(1, sbi, hbi); }
        });
}

#[no_mangle]
pub extern "C" fn fvec_stats(ptr: *mut VecFluidEnv, out_stats: *mut f32) {
    // 4 floats per env: [nutrients / score_a, score_b, mean_speed, head_x]
    let v = unsafe { &*ptr };
    let n = v.envs.len();
    let out = unsafe { std::slice::from_raw_parts_mut(out_stats, n * 4) };
    for (i, env) in v.envs.iter().enumerate() {
        let base = i * 4;
        out[base]     = if env.mode == 1 { env.nutrients as f32 } else { env.score[0] as f32 };
        out[base + 1] = env.score[1] as f32;
        out[base + 2] = (env.speed_sum / env.speed_cnt.max(1) as f64) as f32;
        out[base + 3] = env.bodies[env.orgs[0].core_idx].x as f32;
    }
}
