use rayon::prelude::*;
use std::f64::consts::PI;

pub const W: f64 = 960.0;
pub const H: f64 = 540.0;
pub const FLOOR_Y: f64 = 460.0;
pub const CEIL_Y: f64 = 24.0;
pub const GOAL_L_X: f64 = 84.0;
pub const GOAL_R_X: f64 = 876.0;
pub const CROSSBAR_Y: f64 = 326.0;
pub const BALL_R: f64 = 18.0;

pub const HZ: f64 = 60.0;
pub const SUB: usize = 5;
pub const DT: f64 = 1.0 / (HZ * SUB as f64);
pub const ITER: usize = 8;
pub const POS_ITER: usize = 3;
pub const GRAV: f64 = 760.0;
pub const DECIDE_EVERY: usize = 3;

pub const MAX_MOTORS: usize = 12;
pub const OBS_DIM: usize = 134; // 16 own + 12 ball/target + 10 opp + 12*8 motors
pub const ACT_DIM: usize = 12;  // 12 continuous servo position targets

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

#[derive(Clone, Copy)]
struct MatProps { dens: f64, mu: f64, e: f64 }
const MATS: [MatProps; 3] = [
    MatProps { dens: 0.0085, mu: 0.72, e: 0.14 }, // 0 wood
    MatProps { dens: 0.0175, mu: 0.62, e: 0.12 }, // 1 iron
    MatProps { dens: 0.0095, mu: 1.48, e: 0.14 }, // 2 rubber (high-grip planted cleats!)
];

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CPartDef {
    pub parent_idx: i32,
    pub shape: i32, // 0=core, 1=beam, 2=block, 3=wedge
    pub mat: i32,   // 0=wood, 1=iron, 2=rubber
    pub joint: i32, // 0=fixed, 1=servo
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
}

#[derive(Clone)]
struct Body {
    is_static: bool,
    is_circle: bool,
    is_ball: bool,
    x: f64, y: f64, vx: f64, vy: f64, a: f64, w: f64,
    m: f64, inv_m: f64, inv_i: f64,
    hw: f64, hh: f64, r: f64,
    mu: f64, e: f64,
    side: i32,    // -1=stage/ball, 0=Blue, 1=Red
    tree_id: i32, // same-bot parts don't self-collide
    grounded: bool,
    ball_touch: bool,
    lv: [[f64; 2]; 4],
    nv: usize,
    wv: [[f64; 2]; 4],
    min_x: f64, max_x: f64, min_y: f64, max_y: f64,
}

impl Body {
    #[inline]
    fn to_world(&self, lx: f64, ly: f64) -> (f64, f64) {
        let (s, c) = self.a.sin_cos();
        (self.x + lx * c - ly * s, self.y + lx * s + ly * c)
    }

    #[inline]
    fn compute_bounds(&mut self) {
        if self.is_circle {
            self.min_x = self.x - self.r; self.max_x = self.x + self.r;
            self.min_y = self.y - self.r; self.max_y = self.y + self.r;
            return;
        }
        let (s, c) = self.a.sin_cos();
        let (mut x0, mut x1, mut y0, mut y1) = (1e9_f64, -1e9_f64, 1e9_f64, -1e9_f64);
        for i in 0..self.nv {
            let lx = self.lv[i][0]; let ly = self.lv[i][1];
            let wx = self.x + lx * c - ly * s;
            let wy = self.y + lx * s + ly * c;
            self.wv[i] = [wx, wy];
            if wx < x0 { x0 = wx; } if wx > x1 { x1 = wx; }
            if wy < y0 { y0 = wy; } if wy > y1 { y1 = wy; }
        }
        self.min_x = x0; self.max_x = x1; self.min_y = y0; self.max_y = y1;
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
    jtype: i32, // 0=fixed, 1=servo
    a_idx: usize, b_idx: usize,
    ax: f64, ay: f64, bx: f64, by: f64,
    ref_angle: f64,
    min_a: f64, max_a: f64,
    max_torque: f64, max_speed: f64,
    input: f64,
    j_mot: f64, j_lim: f64,
}

#[derive(Clone, Copy)]
struct Contact {
    a_idx: usize, b_idx: usize,
    px: f64, py: f64, nx: f64, ny: f64, depth: f64,
    rax: f64, ray: f64, rbx: f64, rby: f64,
    k_n: f64, k_t: f64, mu: f64, bias: f64,
    jn: f64, jt: f64,
}

#[derive(Clone)]
struct BotState {
    core_idx: usize,
    body_indices: Vec<usize>,
    motor_joints: Vec<usize>,
    prev_act: [f64; ACT_DIM],
}

fn make_box_lv(hw: f64, hh: f64) -> [[f64; 2]; 4] {
    [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]]
}

fn make_wedge_lv(hw: f64, hh: f64, mirror: bool) -> [[f64; 2]; 4] {
    if mirror {
        [[-hw, hh], [hw, hh], [hw, -hh], [0.0, 0.0]]
    } else {
        [[-hw, hh], [hw, hh], [-hw, -hh], [0.0, 0.0]]
    }
}

fn make_static_box(x: f64, y: f64, hw: f64, hh: f64, a: f64, mu: f64, e: f64) -> Body {
    let mut b = Body {
        is_static: true, is_circle: false, is_ball: false,
        x, y, vx: 0.0, vy: 0.0, a, w: 0.0,
        m: 0.0, inv_m: 0.0, inv_i: 0.0, hw, hh, r: 0.0, mu, e,
        side: -1, tree_id: 0, grounded: false, ball_touch: false,
        lv: make_box_lv(hw, hh), nv: 4, wv: [[0.0; 2]; 4],
        min_x: 0.0, max_x: 0.0, min_y: 0.0, max_y: 0.0,
    };
    b.compute_bounds();
    b
}

fn make_ball(x: f64, y: f64, vx: f64, vy: f64) -> Body {
    let m = 2.0;
    let r = BALL_R;
    let inertia = 0.5 * m * r * r;
    let mut b = Body {
        is_static: false, is_circle: true, is_ball: true,
        x, y, vx, vy, a: 0.0, w: 0.0,
        m, inv_m: 1.0 / m, inv_i: 1.0 / inertia,
        hw: r, hh: r, r, mu: 0.50, e: 0.80,
        side: -1, tree_id: 0, grounded: false, ball_touch: false,
        lv: [[0.0; 2]; 4], nv: 0, wv: [[0.0; 2]; 4],
        min_x: x - r, max_x: x + r, min_y: y - r, max_y: y + r,
    };
    b.compute_bounds();
    b
}

fn part_mass(p: &CPartDef) -> f64 {
    if p.shape == 0 { return 12.0; }
    let mat = MATS[clamp(p.mat as f64, 0.0, 2.0) as usize];
    let w = clamp(if p.w > 0.0 { p.w } else { 36.0 }, 10.0, 120.0);
    let h = clamp(if p.h > 0.0 { p.h } else { 10.0 }, 6.0, 52.0);
    let area = if p.shape == 3 { w * h * 0.5 } else { w * h };
    (area * mat.dens).max(0.8)
}

#[inline]
fn poly_project(wv: &[[f64; 2]; 4], n: usize, ax: f64, ay: f64) -> (f64, f64) {
    let mut lo = wv[0][0] * ax + wv[0][1] * ay;
    let mut hi = lo;
    for i in 1..n {
        let p = wv[i][0] * ax + wv[i][1] * ay;
        if p < lo { lo = p; }
        if p > hi { hi = p; }
    }
    (lo, hi)
}

fn circle_poly_contact(c: &Body, p: &Body, c_idx: usize, p_idx: usize) -> Option<Contact> {
    let mut best_d = 1e9_f64;
    let mut cx = c.x; let mut cy = c.y;
    let mut inside = true;
    for i in 0..p.nv {
        let a = p.wv[i];
        let b = p.wv[(i + 1) % p.nv];
        let ex = b[0] - a[0]; let ey = b[1] - a[1];
        let len2 = ex * ex + ey * ey;
        let len = len2.sqrt().max(1e-9);
        let nx = ey / len; let ny = -ex / len;
        if (c.x - a[0]) * nx + (c.y - a[1]) * ny > 0.0 { inside = false; }
        let t = clamp(((c.x - a[0]) * ex + (c.y - a[1]) * ey) / len2.max(1e-9), 0.0, 1.0);
        let qx = a[0] + t * ex; let qy = a[1] + t * ey;
        let d2 = (c.x - qx) * (c.x - qx) + (c.y - qy) * (c.y - qy);
        if d2 < best_d { best_d = d2; cx = qx; cy = qy; }
    }
    let dist = best_d.sqrt();
    if !inside && dist >= c.r { return None; }
    let (nx, ny, depth) = if dist > 1e-6 {
        let s = if inside { -1.0 } else { 1.0 };
        ((c.x - cx) / dist * s, (c.y - cy) / dist * s, if inside { c.r + dist } else { c.r - dist })
    } else {
        (0.0, -1.0, c.r)
    };
    Some(Contact {
        a_idx: p_idx, b_idx: c_idx, px: cx, py: cy, nx, ny, depth,
        rax: 0.0, ray: 0.0, rbx: 0.0, rby: 0.0, k_n: 0.0, k_t: 0.0, mu: 0.0, bias: 0.0, jn: 0.0, jt: 0.0,
    })
}

fn sat_poly_poly(a: &Body, b: &Body, a_idx: usize, b_idx: usize) -> Option<(Contact, Option<Contact>)> {
    let mut min_ov = 1e9_f64;
    let mut best_nx = 0.0_f64; let mut best_ny = 0.0_f64;
    for side in 0..2 {
        let poly = if side == 0 { a } else { b };
        for i in 0..poly.nv {
            let p1 = poly.wv[i]; let p2 = poly.wv[(i + 1) % poly.nv];
            let ex = p2[0] - p1[0]; let ey = p2[1] - p1[1];
            let len = ex.hypot(ey);
            if len < 1e-6 { continue; }
            let ax = -ey / len; let ay = ex / len;
            let (a0, a1) = poly_project(&a.wv, a.nv, ax, ay);
            let (b0, b1) = poly_project(&b.wv, b.nv, ax, ay);
            let ov = a1.min(b1) - a0.max(b0);
            if ov <= 0.0 { return None; }
            if ov < min_ov { min_ov = ov; best_nx = ax; best_ny = ay; }
        }
    }
    if (b.x - a.x) * best_nx + (b.y - a.y) * best_ny < 0.0 {
        best_nx = -best_nx; best_ny = -best_ny;
    }
    let mut b_min = 1e9_f64;
    for i in 0..b.nv {
        let p = b.wv[i][0] * best_nx + b.wv[i][1] * best_ny;
        if p < b_min { b_min = p; }
    }
    let mut a_max = -1e9_f64;
    for i in 0..a.nv {
        let p = a.wv[i][0] * best_nx + a.wv[i][1] * best_ny;
        if p > a_max { a_max = p; }
    }
    let tx = -best_ny; let ty = best_nx;
    let (ta0, ta1) = poly_project(&a.wv, a.nv, tx, ty);
    let (tb0, tb1) = poly_project(&b.wv, b.nv, tx, ty);
    let t_ov0 = ta0.max(tb0) - 2.0;
    let t_ov1 = ta1.min(tb1) + 2.0;
    let mut pts = [[0.0_f64; 2]; 4];
    let mut npts = 0usize;
    for i in 0..b.nv {
        let p = b.wv[i][0] * best_nx + b.wv[i][1] * best_ny;
        let t = b.wv[i][0] * tx + b.wv[i][1] * ty;
        if p <= b_min + 2.5 && p <= a_max + 2.0 && t >= t_ov0 && t <= t_ov1 && npts < 4 { pts[npts] = b.wv[i]; npts += 1; }
    }
    for i in 0..a.nv {
        let p = a.wv[i][0] * best_nx + a.wv[i][1] * best_ny;
        let t = a.wv[i][0] * tx + a.wv[i][1] * ty;
        if p >= a_max - 2.5 && p >= b_min - 2.0 && t >= t_ov0 && t <= t_ov1 && npts < 4 { pts[npts] = a.wv[i]; npts += 1; }
    }
    if npts == 0 {
        let t_mid = 0.5 * (ta0.max(tb0) + ta1.min(tb1));
        let p_mid = 0.5 * (a_max + b_min);
        pts[0] = [t_mid * tx + p_mid * best_nx, t_mid * ty + p_mid * best_ny];
        npts = 1;
    }
    let mut lo_i = 0; let mut hi_i = 0;
    let mut lo_t = pts[0][0] * tx + pts[0][1] * ty;
    let mut hi_t = lo_t;
    for i in 1..npts {
        let t = pts[i][0] * tx + pts[i][1] * ty;
        if t < lo_t { lo_t = t; lo_i = i; }
        if t > hi_t { hi_t = t; hi_i = i; }
    }
    let mk = |pt: [f64; 2]| Contact {
        a_idx, b_idx, px: pt[0], py: pt[1], nx: best_nx, ny: best_ny, depth: min_ov,
        rax: 0.0, ray: 0.0, rbx: 0.0, rby: 0.0, k_n: 0.0, k_t: 0.0, mu: 0.0, bias: 0.0, jn: 0.0, jt: 0.0,
    };
    let c1 = mk(pts[lo_i]);
    let c2 = if hi_i != lo_i && (hi_t - lo_t) > 1.5 { Some(mk(pts[hi_i])) } else { None };
    Some((c1, c2))
}

fn prep_contact(ct: &mut Contact, bodies: &[Body]) {
    let a = &bodies[ct.a_idx];
    let b = &bodies[ct.b_idx];
    ct.rax = ct.px - a.x; ct.ray = ct.py - a.y;
    ct.rbx = ct.px - b.x; ct.rby = ct.py - b.y;
    let ran = ct.rax * ct.ny - ct.ray * ct.nx;
    let rbn = ct.rbx * ct.ny - ct.rby * ct.nx;
    ct.k_n = a.inv_m + b.inv_m + ran * ran * a.inv_i + rbn * rbn * b.inv_i;
    let tx = -ct.ny; let ty = ct.nx;
    let rat = ct.rax * ty - ct.ray * tx;
    let rbt = ct.rbx * ty - ct.rby * tx;
    ct.k_t = a.inv_m + b.inv_m + rat * rat * a.inv_i + rbt * rbt * b.inv_i;
    ct.mu = (a.mu * b.mu).sqrt();
    let vax = a.vx - a.w * ct.ray; let vay = a.vy + a.w * ct.rax;
    let vbx = b.vx - b.w * ct.rby; let vby = b.vy + b.w * ct.rbx;
    let vn0 = (vbx - vax) * ct.nx + (vby - vay) * ct.ny;
    let e = if a.is_ball || b.is_ball {
        if vn0 < -35.0 { a.e.max(b.e) } else { 0.0 }
    } else if vn0 < -85.0 {
        a.e.min(b.e)
    } else {
        0.0
    };
    ct.bias = -e * vn0;
    ct.jn = 0.0; ct.jt = 0.0;
}

fn solve_contact_vel(ct: &mut Contact, bodies: &mut [Body]) {
    let (ai, bi) = (ct.a_idx, ct.b_idx);
    let (vax, vay, vbx, vby) = {
        let a = &bodies[ai]; let b = &bodies[bi];
        (a.vx - a.w * ct.ray, a.vy + a.w * ct.rax, b.vx - b.w * ct.rby, b.vy + b.w * ct.rbx)
    };
    let rvx = vbx - vax; let rvy = vby - vay;
    let vn = rvx * ct.nx + rvy * ct.ny;
    let mut djn = (ct.bias - vn) / ct.k_n.max(1e-9);
    let old_jn = ct.jn;
    ct.jn = (old_jn + djn).max(0.0);
    djn = ct.jn - old_jn;
    let jnx = djn * ct.nx; let jny = djn * ct.ny;
    bodies[ai].apply_impulse(-jnx, -jny, ct.rax, ct.ray);
    bodies[bi].apply_impulse(jnx, jny, ct.rbx, ct.rby);

    let (vax2, vay2, vbx2, vby2) = {
        let a = &bodies[ai]; let b = &bodies[bi];
        (a.vx - a.w * ct.ray, a.vy + a.w * ct.rax, b.vx - b.w * ct.rby, b.vy + b.w * ct.rbx)
    };
    let tx = -ct.ny; let ty = ct.nx;
    let vt = (vbx2 - vax2) * tx + (vby2 - vay2) * ty;
    let mut djt = -vt / ct.k_t.max(1e-9);
    let max_f = ct.mu * ct.jn;
    let old_jt = ct.jt;
    ct.jt = clamp(old_jt + djt, -max_f, max_f);
    djt = ct.jt - old_jt;
    let jtx = djt * tx; let jty = djt * ty;
    bodies[ai].apply_impulse(-jtx, -jty, ct.rax, ct.ray);
    bodies[bi].apply_impulse(jtx, jty, ct.rbx, ct.rby);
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
        let ex = clamp((pbx - pax) * 0.06 / DT, -28.0, 28.0);
        let ey = clamp((pby - pay) * 0.06 / DT, -28.0, 28.0);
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
    if j.jtype == 0 {
        let a_bias = clamp(0.06 * rel / DT, -1.2, 1.2);
        let j_ang = -((bodies[bi].w - bodies[ai].w) + a_bias) / k_ang;
        bodies[ai].w -= j_ang * inv_ia;
        bodies[bi].w += j_ang * inv_ib;
    } else {
        let u = clamp(j.input, -1.0, 1.0);
        if j.max_torque > 0.0 {
            let max_imp = j.max_torque * DT;
            let lo = j.min_a; let hi = j.max_a;
            let target_rel = 0.5 * (lo + hi) + 0.5 * (hi - lo) * u;
            let err = wrap(target_rel - rel);
            let target_w = clamp(err * 14.0, -j.max_speed, j.max_speed);
            let old = j.j_mot;
            j.j_mot = clamp(old + (target_w - (bodies[bi].w - bodies[ai].w)) / k_ang, -max_imp, max_imp);
            let dj = j.j_mot - old;
            bodies[ai].w -= dj * inv_ia;
            bodies[bi].w += dj * inv_ib;
        }
        if rel < j.min_a || rel > j.max_a {
            let err = if rel < j.min_a { rel - j.min_a } else { rel - j.max_a };
            let c_bias = clamp(0.05 * err / DT, -0.8, 0.8);
            let raw = -((bodies[bi].w - bodies[ai].w) + c_bias) / k_ang;
            let old = j.j_lim;
            j.j_lim = if rel < j.min_a { (old + raw).max(0.0) } else { (old + raw).min(0.0) };
            let dj = j.j_lim - old;
            bodies[ai].w -= dj * inv_ia;
            bodies[bi].w += dj * inv_ib;
        }
    }
}

fn solve_positions(bodies: &mut [Body], joints: &[Joint], contacts: &[Contact]) {
    for ct in contacts {
        let (ai, bi) = (ct.a_idx, ct.b_idx);
        let inv_sum = bodies[ai].inv_m + bodies[bi].inv_m;
        if inv_sum <= 0.0 { continue; }
        let pen = (ct.depth - 0.15).max(0.0);
        if pen <= 0.0 { continue; }
        let corr = pen.min(4.0) * 0.48 / inv_sum;
        let cx = ct.nx * corr; let cy = ct.ny * corr;
        if bodies[ai].inv_m > 0.0 { let im = bodies[ai].inv_m; bodies[ai].x -= cx * im; bodies[ai].y -= cy * im; }
        if bodies[bi].inv_m > 0.0 { let im = bodies[bi].inv_m; bodies[bi].x += cx * im; bodies[bi].y += cy * im; }
    }
    for j in joints {
        let (ai, bi) = (j.a_idx, j.b_idx);
        let (pax, pay) = bodies[ai].to_world(j.ax, j.ay);
        let (pbx, pby) = bodies[bi].to_world(j.bx, j.by);
        let dx = clamp(pbx - pax, -6.0, 6.0) * 0.78;
        let dy = clamp(pby - pay, -6.0, 6.0) * 0.78;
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
            if j.jtype == 0 {
                let a_err = clamp(rel, -0.25, 0.25) * 0.75;
                let c = a_err / k_ang;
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

pub struct SoccerEnv {
    bodies: Vec<Body>,
    joints: Vec<Joint>,
    n_stage: usize,
    ball_idx: usize,
    bots: [BotState; 2],
    pitch: i32,
    mode: i32, // 0=Stage 3 1v1 Soccer, 1=Stage 1 Pitch Sprint, 2=Stage 2 Solo Shooting
    bot_ids: [usize; 2],
    t: f64,
    max_t: f64,
    done: bool,
    score: [i32; 2],
    own_goals: i32,
    target_x: f64,
    target_y: f64,
    target_spawn_t: f64,
    targets_hit: i32,
    upright_ticks: [i32; 2],
    total_ticks: i32,
    ball_kick_fwd: [f64; 2],
    ball_save_bonus: [f64; 2],
    last_ball_x: f64,
    prev_ball_vx: f64,
    prev_dist_ball: [f64; 2],
    stuck_t: f64,
    rng: Rng64,
}

impl SoccerEnv {
    fn new() -> Self {
        let empty = BotState { core_idx: 0, body_indices: Vec::new(), motor_joints: Vec::new(), prev_act: [0.0; ACT_DIM] };
        Self {
            bodies: Vec::new(), joints: Vec::new(), n_stage: 0, ball_idx: 0,
            bots: [empty.clone(), empty], pitch: 0, mode: 0, bot_ids: [0, 0],
            t: 0.0, max_t: 35.0, done: false, score: [0, 0], own_goals: 0,
            target_x: 480.0, target_y: 420.0, target_spawn_t: 0.0, targets_hit: 0,
            upright_ticks: [0, 0], total_ticks: 0,
            ball_kick_fwd: [0.0, 0.0], ball_save_bonus: [0.0, 0.0],
            last_ball_x: 480.0, prev_ball_vx: 0.0, prev_dist_ball: [200.0, 200.0],
            stuck_t: 0.0, rng: Rng64::new(7),
        }
    }

    fn build_stadium(&mut self, pitch: i32) {
        self.bodies.clear();
        self.joints.clear();
        // Enclosed Stadium: flat turf floor, ceiling, upper side walls, crossbars, back net walls, top corner bevels
        self.bodies.push(make_static_box(W * 0.5, FLOOR_Y + 36.0, W * 0.5, 36.0, 0.0, 0.92, 0.55));
        self.bodies.push(make_static_box(W * 0.5, 10.0, W * 0.5, 14.0, 0.0, 0.55, 0.65));
        // Left & right upper walls above crossbars
        self.bodies.push(make_static_box(GOAL_L_X - 8.0, 175.0, 8.0, 151.0, 0.0, 0.55, 0.72));
        self.bodies.push(make_static_box(GOAL_R_X + 8.0, 175.0, 8.0, 151.0, 0.0, 0.55, 0.72));
        // Goal crossbar roofs
        self.bodies.push(make_static_box(GOAL_L_X * 0.5, CROSSBAR_Y - 6.0, GOAL_L_X * 0.5, 6.0, 0.0, 0.55, 0.75));
        self.bodies.push(make_static_box((GOAL_R_X + W) * 0.5, CROSSBAR_Y - 6.0, (W - GOAL_R_X) * 0.5, 6.0, 0.0, 0.55, 0.75));
        // Back net walls
        self.bodies.push(make_static_box(6.0, (CROSSBAR_Y + FLOOR_Y) * 0.5, 6.0, (FLOOR_Y - CROSSBAR_Y) * 0.5, 0.0, 0.6, 0.25));
        self.bodies.push(make_static_box(W - 6.0, (CROSSBAR_Y + FLOOR_Y) * 0.5, 6.0, (FLOOR_Y - CROSSBAR_Y) * 0.5, 0.0, 0.6, 0.25));
        // Upper corner 45-deg bevels so ball never traps overhead
        self.bodies.push(make_static_box(GOAL_L_X + 20.0, CEIL_Y + 20.0, 34.0, 8.0, -0.7854, 0.5, 0.75));
        self.bodies.push(make_static_box(GOAL_R_X - 20.0, CEIL_Y + 20.0, 34.0, 8.0, 0.7854, 0.5, 0.75));

        if pitch == 1 {
            // Pitch 1 · Midfield Mound (flush, smooth symmetrical turf crest at center)
            self.bodies.push(make_static_box(420.0, FLOOR_Y + 4.0, 68.0, 12.0, -0.16, 0.92, 0.55));
            self.bodies.push(make_static_box(540.0, FLOOR_Y + 4.0, 68.0, 12.0, 0.16, 0.92, 0.55));
        } else if pitch == 2 {
            // Pitch 2 · Wing Kick-Ramps (flush, smooth symmetrical launch mounds on both wings)
            self.bodies.push(make_static_box(275.0, FLOOR_Y + 4.0, 56.0, 11.0, -0.15, 0.92, 0.55));
            self.bodies.push(make_static_box(365.0, FLOOR_Y + 4.0, 56.0, 11.0, 0.15, 0.92, 0.55));
            self.bodies.push(make_static_box(595.0, FLOOR_Y + 4.0, 56.0, 11.0, -0.15, 0.92, 0.55));
            self.bodies.push(make_static_box(685.0, FLOOR_Y + 4.0, 56.0, 11.0, 0.15, 0.92, 0.55));
        }
        self.n_stage = self.bodies.len();
    }

    fn floor_y_at(&self, x: f64) -> f64 {
        let mut best = FLOOR_Y;
        for s in &self.bodies[..self.n_stage] {
            if s.y > 380.0 && x >= s.min_x && x <= s.max_x && s.a.abs() < 0.5 {
                let top = s.y + s.a.tan() * (x - s.x) - s.hh / s.a.cos().max(0.5);
                if top < best { best = top; }
            }
        }
        best
    }

    fn spawn_bot(&mut self, parts: &[CPartDef], side: usize, sx: f64) {
        let sg = if side == 0 { 1.0 } else { -1.0 };
        let tree_id = (side + 1) as i32;
        let base_idx = self.bodies.len();
        let mut body_indices = Vec::with_capacity(parts.len());
        let mut motor_joints = Vec::new();

        for (pi, def) in parts.iter().enumerate() {
            let mat_i = clamp(def.mat as f64, 0.0, 2.0) as usize;
            let mat = MATS[mat_i];
            let m = part_mass(def);
            let (hw, hh) = match def.shape {
                0 => (16.0, 16.0),
                _ => (clamp(if def.w > 0.0 { def.w } else { 36.0 }, 10.0, 120.0) * 0.5,
                      clamp(if def.h > 0.0 { def.h } else { 10.0 }, 6.0, 52.0) * 0.5),
            };
            let inertia = (m * (hw * hw * 4.0 + hh * hh * 4.0) / 12.0).max(60.0);
            let (lv, nv) = if def.shape == 3 { (make_wedge_lv(hw, hh, side == 1), 3) } else { (make_box_lv(hw, hh), 4) };
            let mut body = Body {
                is_static: false, is_circle: false, is_ball: false,
                x: 0.0, y: 0.0, vx: 0.0, vy: 0.0, a: 0.0, w: 0.0,
                m, inv_m: 1.0 / m, inv_i: 1.0 / inertia, hw, hh, r: 0.0,
                mu: mat.mu, e: mat.e, side: side as i32, tree_id,
                grounded: false, ball_touch: false,
                lv, nv, wv: [[0.0; 2]; 4],
                min_x: 0.0, max_x: 0.0, min_y: 0.0, max_y: 0.0,
            };
            let bidx = base_idx + pi;
            if def.parent_idx >= 0 {
                let pidx = base_idx + def.parent_idx as usize;
                let parent = &self.bodies[pidx];
                let pax = sg * def.ax; let pay = def.ay;
                let bax = sg * def.bx; let bay = def.by;
                let rel_ang = sg * (def.angle_deg * PI / 180.0);
                body.a = wrap(parent.a + rel_ang);
                let (wax, way) = parent.to_world(pax, pay);
                let (s, c) = body.a.sin_cos();
                body.x = wax - (bax * c - bay * s);
                body.y = way - (bax * s + bay * c);

                let lo_deg = if side == 1 { -def.max_a_deg } else { def.min_a_deg };
                let hi_deg = if side == 1 { -def.min_a_deg } else { def.max_a_deg };
                let jtype = if def.joint == 1 { 1 } else { 0 };
                let jidx = self.joints.len();
                self.joints.push(Joint {
                    jtype, a_idx: pidx, b_idx: bidx,
                    ax: pax, ay: pay, bx: bax, by: bay,
                    ref_angle: rel_ang,
                    min_a: lo_deg * PI / 180.0,
                    max_a: hi_deg * PI / 180.0,
                    max_torque: (if def.torque > 0.0 { def.torque } else { 2.0 }) * 260000.0,
                    max_speed: (if def.speed > 0.0 { def.speed } else { 1.4 }) * 9.0,
                    input: 0.0, j_mot: 0.0, j_lim: 0.0,
                });
                if jtype == 1 { motor_joints.push(jidx); }
            }
            self.bodies.push(body);
            body_indices.push(bidx);
        }

        let mut low_y = -1e9_f64;
        for &bi in &body_indices {
            self.bodies[bi].compute_bounds();
            if self.bodies[bi].max_y > low_y { low_y = self.bodies[bi].max_y; }
        }
        let cx = clamp(sx, GOAL_L_X + 60.0, GOAL_R_X - 60.0);
        let gy = self.floor_y_at(cx);
        let dy = gy - low_y - 2.0;
        for &bi in &body_indices {
            self.bodies[bi].x += cx;
            self.bodies[bi].y += dy;
            self.bodies[bi].compute_bounds();
        }
        self.bots[side] = BotState { core_idx: base_idx, body_indices, motor_joints, prev_act: [0.0; ACT_DIM] };
    }

    fn spawn_next_target(&mut self) {
        let bx = self.bodies[self.bots[0].core_idx].x;
        let mut tx = bx;
        for _ in 0..8 {
            let cand = self.rng.range(GOAL_L_X + 75.0, GOAL_R_X - 75.0);
            if (cand - bx).abs() > 160.0 { tx = cand; break; }
            tx = cand;
        }
        let gy = self.floor_y_at(tx);
        let h_off = if self.rng.f64() < 0.30 { self.rng.range(45.0, 72.0) } else { self.rng.range(24.0, 44.0) };
        self.target_x = tx;
        self.target_y = gy - h_off;
        self.target_spawn_t = self.t;
    }

    fn respawn_drill_ball(&mut self, first: bool) {
        let bx = self.bodies[self.bots[0].core_idx].x;
        let (x, y, vx) = if first {
            let x = clamp(self.rng.range(360.0, 620.0), GOAL_L_X + 120.0, GOAL_R_X - 120.0);
            (x, self.rng.range(290.0, 410.0), self.rng.range(-45.0, 45.0))
        } else {
            // Mix ahead-of-bot balls (70%) and behind-bot recovery balls (30%) so they learn to turn & attack!
            let cand = if self.rng.f64() < 0.70 {
                clamp(bx + self.rng.range(90.0, 260.0), GOAL_L_X + 120.0, GOAL_R_X - 110.0)
            } else {
                self.rng.range(GOAL_L_X + 140.0, GOAL_R_X - 160.0)
            };
            (cand, self.rng.range(270.0, 400.0), self.rng.range(-55.0, 55.0))
        };
        let b = &mut self.bodies[self.ball_idx];
        b.x = x; b.y = y; b.vx = vx; b.vy = 0.0; b.a = 0.0; b.w = 0.0;
        b.compute_bounds();
        self.last_ball_x = x;
        self.prev_ball_vx = vx;
        self.target_spawn_t = self.t;
        self.stuck_t = 0.0;
    }

    fn reset_kickoff(&mut self, all_builds: &[Vec<CPartDef>]) {
        let pitch = self.pitch;
        self.build_stadium(pitch);
        let dx0 = self.rng.range(-25.0, 25.0);
        let dx1 = self.rng.range(-25.0, 25.0);
        self.spawn_bot(&all_builds[self.bot_ids[0]], 0, 255.0 + dx0);
        self.spawn_bot(&all_builds[self.bot_ids[1]], 1, 705.0 + dx1);
        let bvx = self.rng.range(-28.0, 28.0);
        let by = self.rng.range(250.0, 310.0);
        self.ball_idx = self.bodies.len();
        self.bodies.push(make_ball(W * 0.5 + self.rng.range(-12.0, 12.0), by, bvx, 0.0));
        self.last_ball_x = self.bodies[self.ball_idx].x;
        self.prev_ball_vx = bvx;
        self.stuck_t = 0.0;
        for s in 0..2 {
            let c = &self.bodies[self.bots[s].core_idx];
            self.prev_dist_ball[s] = (self.bodies[self.ball_idx].x - c.x).hypot(self.bodies[self.ball_idx].y - c.y);
        }
    }

    pub fn reset(&mut self, all_builds: &[Vec<CPartDef>], bot_a: usize, bot_b: usize, pitch: i32, mode: i32, seed: u64) {
        self.pitch = pitch;
        self.mode = mode;
        self.bot_ids = [bot_a, bot_b];
        self.t = 0.0;
        self.max_t = if mode == 0 { 35.0 } else { 25.0 };
        self.done = false;
        self.score = [0, 0];
        self.own_goals = 0;
        self.targets_hit = 0;
        self.upright_ticks = [0, 0];
        self.total_ticks = 0;
        self.ball_kick_fwd = [0.0, 0.0];
        self.ball_save_bonus = [0.0, 0.0];
        self.stuck_t = 0.0;
        self.rng = Rng64::new(seed);

        self.build_stadium(pitch);
        if mode == 1 {
            // Stage 1 · Pitch Sprint (solo, no ball)
            let sx = self.rng.range(240.0, 720.0);
            self.spawn_bot(&all_builds[bot_a], 0, sx);
            self.ball_idx = 0;
            self.spawn_next_target();
            let c = &self.bodies[self.bots[0].core_idx];
            self.prev_dist_ball[0] = (self.target_x - c.x).hypot(self.target_y - c.y);
        } else if mode == 2 {
            // Stage 2 · Solo Shooting Drills (Blue bot + live soccer ball)
            let sx = self.rng.range(200.0, 420.0);
            self.spawn_bot(&all_builds[bot_a], 0, sx);
            self.ball_idx = self.bodies.len();
            self.bodies.push(make_ball(480.0, 320.0, 0.0, 0.0));
            self.respawn_drill_ball(true);
            let c = &self.bodies[self.bots[0].core_idx];
            self.prev_dist_ball[0] = (self.bodies[self.ball_idx].x - c.x).hypot(self.bodies[self.ball_idx].y - c.y);
        } else {
            // Stage 3 · Live 1v1 Soccer
            self.reset_kickoff(all_builds);
        }
    }

    fn step_sub(&mut self) {
        for b in &mut self.bodies {
            if b.is_static { continue; }
            b.vy += (if b.is_ball { 480.0 } else { GRAV }) * DT;
            let drag = if b.is_ball { 0.9990 } else { 0.9992 };
            b.vx *= drag; b.vy *= drag; b.w *= if b.is_ball { 0.996 } else { 0.997 };
            b.grounded = false;
            b.ball_touch = false;
        }
        for ji in 0..self.joints.len() {
            self.joints[ji].j_mot = 0.0;
            self.joints[ji].j_lim = 0.0;
        }
        for b in &mut self.bodies { if !b.is_static { b.compute_bounds(); } }

        let mut contacts: Vec<Contact> = Vec::with_capacity(64);
        let nb = self.bodies.len();
        for i in 0..nb {
            for j in (i + 1)..nb {
                let a = &self.bodies[i]; let b = &self.bodies[j];
                if a.is_static && b.is_static { continue; }
                if a.tree_id > 0 && a.tree_id == b.tree_id { continue; }
                if a.max_x < b.min_x || a.min_x > b.max_x || a.max_y < b.min_y || a.min_y > b.max_y { continue; }
                if a.is_circle && !b.is_circle {
                    if let Some(ct) = circle_poly_contact(a, b, i, j) { contacts.push(ct); }
                } else if !a.is_circle && b.is_circle {
                    if let Some(ct) = circle_poly_contact(b, a, j, i) { contacts.push(ct); }
                } else if !a.is_circle && !b.is_circle {
                    if let Some((c1, c2)) = sat_poly_poly(a, b, i, j) {
                        contacts.push(c1);
                        if let Some(c) = c2 { contacts.push(c); }
                    }
                }
            }
        }
        for ct in &mut contacts { prep_contact(ct, &self.bodies); }

        for _ in 0..ITER {
            for ct in &mut contacts { solve_contact_vel(ct, &mut self.bodies); }
            for ji in 0..self.joints.len() { solve_joint_vel(&mut self.joints[ji], &mut self.bodies); }
        }

        // Ground sensors + soccer ball strike tracking + 50/50 tackle pinch-pop
        let mut touch_side = [false; 2];
        for ct in &contacts {
            if ct.jn <= 0.0 { continue; }
            let (ai, bi) = (ct.a_idx, ct.b_idx);
            if self.bodies[ai].is_static && !self.bodies[bi].is_static { self.bodies[bi].grounded = true; }
            if self.bodies[bi].is_static && !self.bodies[ai].is_static { self.bodies[ai].grounded = true; }
            if self.bodies[ai].is_ball && self.bodies[bi].side >= 0 {
                let s = self.bodies[bi].side as usize;
                let sg = if s == 0 { 1.0 } else { -1.0 };
                self.bodies[bi].ball_touch = true;
                touch_side[s] = true;
                let jx_ball = -ct.jn * ct.nx;
                let jy_ball = -ct.jn * ct.ny;
                if jx_ball * sg > 0.0 { self.ball_kick_fwd[s] += jx_ball * sg; }
                if jy_ball < -20.0 && self.bodies[ai].vx * sg > 55.0 { self.ball_kick_fwd[s] += (-jy_ball) * 1.1; }
                if self.prev_ball_vx * sg < -120.0 && self.bodies[ai].vx * sg > -20.0 {
                    self.ball_save_bonus[s] = 1.0;
                }
            } else if self.bodies[bi].is_ball && self.bodies[ai].side >= 0 {
                let s = self.bodies[ai].side as usize;
                let sg = if s == 0 { 1.0 } else { -1.0 };
                self.bodies[ai].ball_touch = true;
                touch_side[s] = true;
                let jx_ball = ct.jn * ct.nx;
                let jy_ball = ct.jn * ct.ny;
                if jx_ball * sg > 0.0 { self.ball_kick_fwd[s] += jx_ball * sg; }
                if jy_ball < -20.0 && self.bodies[bi].vx * sg > 55.0 { self.ball_kick_fwd[s] += (-jy_ball) * 1.1; }
                if self.prev_ball_vx * sg < -120.0 && self.bodies[bi].vx * sg > -20.0 {
                    self.ball_save_bonus[s] = 1.0;
                }
            }
        }
        // Physical 50/50 pinch-pop: when both players squeeze the inflated ball simultaneously, it pops up into an aerial play!
        if self.mode == 0 && touch_side[0] && touch_side[1] {
            let v0 = self.bodies[self.bots[0].core_idx].vx;
            let v1 = self.bodies[self.bots[1].core_idx].vx;
            let ball = &mut self.bodies[self.ball_idx];
            if ball.vy > -180.0 {
                ball.vy = (ball.vy - 175.0).min(-235.0);
                ball.vx += clamp((v0 + v1) * 0.85, -180.0, 180.0);
            }
        }

        for b in &mut self.bodies {
            if b.is_static { continue; }
            let cap = if b.is_ball { 780.0 } else { 580.0 };
            let sp = b.vx.hypot(b.vy);
            if sp > cap { let s = cap / sp; b.vx *= s; b.vy *= s; }
            b.w = clamp(b.w, -24.0, 24.0);
            b.x += b.vx * DT; b.y += b.vy * DT; b.a = wrap(b.a + b.w * DT);
        }

        for _ in 0..POS_ITER { solve_positions(&mut self.bodies, &self.joints, &contacts); }
        for b in &mut self.bodies { if !b.is_static { b.compute_bounds(); } }
    }

    pub fn fill_obs(&self, side: usize, out: &mut [f32]) {
        for v in out.iter_mut() { *v = 0.0; }
        let sg = if side == 0 { 1.0 } else { -1.0 };
        let me = &self.bots[side];
        let mc = &self.bodies[me.core_idx];
        let opp_goal_x = if side == 0 { GOAL_R_X } else { GOAL_L_X };
        let own_goal_x = if side == 0 { GOAL_L_X } else { GOAL_R_X };

        let (tx, ty, tvx, tvy) = if self.mode == 1 {
            (self.target_x, self.target_y, 0.0, 0.0)
        } else {
            let b = &self.bodies[self.ball_idx];
            (b.x, b.y, b.vx, b.vy)
        };

        let mut g_cnt = 0.0;
        for &bi in &me.body_indices { if self.bodies[bi].grounded { g_cnt += 1.0; } }
        let g_frac = g_cnt / (me.body_indices.len().max(1) as f64);

        // 0..16: Own state
        out[0] = ((mc.x - W * 0.5) * sg / 400.0) as f32;
        out[1] = ((FLOOR_Y - mc.y) / 220.0) as f32;
        out[2] = (mc.vx * sg / 300.0) as f32;
        out[3] = (mc.vy / 300.0) as f32;
        out[4] = (mc.a * sg).sin() as f32;
        out[5] = mc.a.cos() as f32;
        out[6] = (mc.w * sg / 8.0) as f32;
        out[7] = ((opp_goal_x - mc.x) * sg / 800.0) as f32;
        out[8] = ((mc.x - own_goal_x) * sg / 800.0) as f32;
        out[9] = match self.mode { 1 => 0.0, 2 => 0.5, _ => 1.0 };
        out[10] = g_frac as f32;
        out[11] = if me.body_indices.len() >= 2 && self.bodies[*me.body_indices.last().unwrap()].grounded { 1.0 } else { 0.0 };
        out[12] = if me.body_indices.len() >= 3 && self.bodies[me.body_indices[me.body_indices.len() - 2]].grounded { 1.0 } else { 0.0 };
        out[13] = if self.mode == 0 { clamp((self.score[side] - self.score[1 - side]) as f64 / 3.0, -1.0, 1.0) as f32 } else { 0.0 };
        out[14] = (2.0 * PI * 1.5 * self.t).sin() as f32;
        out[15] = (2.0 * PI * 1.5 * self.t).cos() as f32;

        // 16..28: Target / Ball state (unified across all 3 stages!)
        let bdx = (tx - mc.x) * sg;
        let bdy = ty - mc.y;
        let bdist = bdx.hypot(bdy);
        out[16] = clamp(bdx / 400.0, -2.0, 2.0) as f32;
        out[17] = clamp(bdy / 220.0, -2.0, 2.0) as f32;
        out[18] = clamp(bdist / 450.0, 0.0, 2.5) as f32;
        out[19] = if bdx >= 0.0 { 1.0 } else { -1.0 };
        out[20] = clamp(tvx * sg / 350.0, -2.5, 2.5) as f32;
        out[21] = clamp(tvy / 350.0, -2.5, 2.5) as f32;
        out[22] = ((opp_goal_x - tx) * sg / 800.0) as f32;
        out[23] = ((tx - own_goal_x) * sg / 800.0) as f32;
        out[24] = ((FLOOR_Y - ty) / 220.0) as f32;
        out[25] = (tvx.hypot(tvy) / 400.0).min(2.5) as f32;
        // Is bot on the attacking side of the ball (between own goal & ball)?
        out[26] = if bdx > -10.0 { 1.0 } else { -1.0 };
        // Goal alignment (1.0 when ball is straight ahead toward opp goal and within kicking range!)
        out[27] = if bdx > 0.0 && bdx < 160.0 && bdy.abs() < 90.0 { 1.0 } else { 0.0 };

        // 28..38: Opponent state (zero in Stage 1 & Stage 2, live in Stage 3)
        if self.mode == 0 {
            let opp = &self.bots[1 - side];
            let oc = &self.bodies[opp.core_idx];
            let odx = (oc.x - mc.x) * sg;
            let ody = oc.y - mc.y;
            out[28] = clamp(odx / 400.0, -2.0, 2.0) as f32;
            out[29] = clamp(ody / 220.0, -2.0, 2.0) as f32;
            out[30] = clamp(odx.hypot(ody) / 450.0, 0.0, 2.5) as f32;
            out[31] = clamp(oc.vx * sg / 300.0, -2.0, 2.0) as f32;
            out[32] = clamp(oc.vy / 300.0, -2.0, 2.0) as f32;
            out[33] = (oc.a * sg).sin() as f32;
            out[34] = oc.a.cos() as f32;
            out[35] = clamp((tx - oc.x).hypot(ty - oc.y) / 450.0, 0.0, 2.5) as f32;
            out[36] = if (oc.x - tx) * sg > 0.0 { 1.0 } else { -1.0 };
            out[37] = 1.0;
        }

        // 38..134: 12 motors x 8 proprioception floats
        for mi in 0..MAX_MOTORS {
            let base = 38 + mi * 8;
            if mi < me.motor_joints.len() {
                let j = &self.joints[me.motor_joints[mi]];
                let a = &self.bodies[j.a_idx]; let b = &self.bodies[j.b_idx];
                let rel_a = wrap((b.a - a.a) - j.ref_angle) * sg;
                let rel_w = (b.w - a.w) * sg;
                out[base]     = 1.0;
                out[base + 1] = clamp(rel_a / PI, -1.0, 1.0) as f32;
                out[base + 2] = clamp(rel_w / 10.0, -1.5, 1.5) as f32;
                out[base + 3] = me.prev_act[mi] as f32;
                out[base + 4] = clamp((b.x - mc.x) * sg / 100.0, -2.0, 2.0) as f32;
                out[base + 5] = clamp((b.y - mc.y) / 100.0, -2.0, 2.0) as f32;
                out[base + 6] = if b.grounded { 1.0 } else { 0.0 };
                out[base + 7] = if b.ball_touch { 1.0 } else { 0.0 };
            }
        }
    }

    pub fn step_decision(&mut self, all_builds: &[Vec<CPartDef>], act_a: &[f32], act_b: &[f32], shaping_w: f64) -> (f32, f32, bool, i32) {
        if self.done { return (0.0, 0.0, true, -1); }
        let mut smooth_pen = [0.0_f64; 2];
        let n_sides = if self.mode == 0 { 2 } else { 1 };

        for side in 0..n_sides {
            let act = if side == 0 { act_a } else { act_b };
            let sg = if side == 0 { 1.0 } else { -1.0 };
            let nm = self.bots[side].motor_joints.len();
            let mut da2 = 0.0;
            for mi in 0..nm.min(ACT_DIM) {
                let raw = clamp(act[mi] as f64, -1.0, 1.0);
                let prev = self.bots[side].prev_act[mi];
                let target = prev + 0.58 * (raw - prev); // crisp, responsive athletic servo tracking
                let d = target - prev;
                da2 += d * d;
                self.bots[side].prev_act[mi] = target;
                let jidx = self.bots[side].motor_joints[mi];
                self.joints[jidx].input = sg * target;
            }
            smooth_pen[side] = if nm > 0 { da2 / (nm as f64) } else { 0.0 };
        }

        self.ball_kick_fwd = [0.0, 0.0];
        self.ball_save_bonus = [0.0, 0.0];
        if self.mode != 1 {
            self.prev_ball_vx = self.bodies[self.ball_idx].vx;
        }

        for _ in 0..DECIDE_EVERY {
            for _ in 0..SUB { self.step_sub(); }
            self.t += 1.0 / HZ;
            self.total_ticks += 1;
            for s in 0..n_sides {
                if self.bodies[self.bots[s].core_idx].a.abs() < 0.65 {
                    self.upright_ticks[s] += 1;
                }
            }
        }

        let mut rew = [0.0_f64; 2];

        // --- STAGE 1: PITCH SPRINT & AGILITY ---
        if self.mode == 1 {
            let c = &self.bodies[self.bots[0].core_idx];
            let up = c.a.cos();
            let up_mult = clamp((up - 0.15) / 0.85, 0.0, 1.0);
            let dist = (self.target_x - c.x).hypot(self.target_y - c.y);
            let prog = clamp(self.prev_dist_ball[0] - dist, -28.0, 28.0);
            self.prev_dist_ball[0] = dist;

            rew[0] += 0.048 * prog * (0.20 + 0.80 * up_mult);
            rew[0] += 0.005 * up - 0.10 * (0.70 - up).max(0.0);
            rew[0] -= 0.020 * smooth_pen[0];
            if c.a.abs() > 1.20 { rew[0] -= 0.14; }

            let mut touched = dist < 44.0;
            if !touched {
                for &bi in &self.bots[0].body_indices {
                    let b = &self.bodies[bi];
                    if (b.x - self.target_x).hypot(b.y - self.target_y) < 34.0 { touched = true; break; }
                }
            }
            if touched {
                self.targets_hit += 1;
                let dt_hit = (self.t - self.target_spawn_t).max(0.15);
                let spd_bonus = clamp(1.0 - (dt_hit - 0.5) / 4.2, 0.0, 1.0);
                rew[0] += (6.5 + 5.5 * spd_bonus) * (0.25 + 0.75 * up_mult);
                self.spawn_next_target();
                let c2 = &self.bodies[self.bots[0].core_idx];
                self.prev_dist_ball[0] = (self.target_x - c2.x).hypot(self.target_y - c2.y);
            }
            if self.t >= self.max_t { self.done = true; }
            return (rew[0] as f32, 0.0, self.done, self.targets_hit);
        }

        // --- STAGE 2: SOLO SHOOTING & DRIBBLING DRILLS ---
        if self.mode == 2 {
            let c = &self.bodies[self.bots[0].core_idx];
            let ball = &self.bodies[self.ball_idx];
            let up = c.a.cos();
            let up_mult = clamp((up - 0.15) / 0.85, 0.0, 1.0);

            // Attacking target point slightly behind the ball so bot naturally drives it RIGHT toward Red's goal!
            let atk_x = clamp(ball.x - 30.0, GOAL_L_X + 35.0, GOAL_R_X - 25.0);
            let dist_atk = (atk_x - c.x).hypot((ball.y - c.y) * 0.5);
            let d_approach = clamp(self.prev_dist_ball[0] - dist_atk, -25.0, 25.0);
            self.prev_dist_ball[0] = dist_atk;

            let d_ball_x = clamp(ball.x - self.last_ball_x, -60.0, 60.0);
            self.last_ball_x = ball.x;

            rew[0] += 0.042 * d_ball_x;
            rew[0] += 0.018 * d_approach * (0.25 + 0.75 * up_mult);
            rew[0] += 0.0028 * self.ball_kick_fwd[0].min(350.0) * (0.4 + 0.6 * up_mult);
            rew[0] += 0.004 * up - 0.09 * (0.65 - up).max(0.0);
            rew[0] -= 0.018 * smooth_pen[0];
            if c.a.abs() > 1.25 { rew[0] -= 0.10; }

            // Check goal scored in Red's net (RIGHT) vs accidental own-goal in Blue's net (LEFT)
            let bx = self.bodies[self.ball_idx].x;
            let by = self.bodies[self.ball_idx].y;
            if bx > GOAL_R_X + 6.0 && by > CROSSBAR_Y {
                self.score[0] += 1;
                let dt_g = (self.t - self.target_spawn_t).max(0.2);
                let spd_bonus = clamp(1.0 - (dt_g - 1.0) / 6.5, 0.0, 1.0);
                rew[0] += (15.0 + 7.0 * spd_bonus) * (0.4 + 0.6 * up_mult);
                self.respawn_drill_ball(false);
                let c2 = &self.bodies[self.bots[0].core_idx];
                let b2 = &self.bodies[self.ball_idx];
                self.prev_dist_ball[0] = (b2.x - 30.0 - c2.x).hypot((b2.y - c2.y) * 0.5);
            } else if bx < GOAL_L_X - 6.0 && by > CROSSBAR_Y {
                self.own_goals += 1;
                rew[0] -= 10.0;
                self.respawn_drill_ball(false);
                let c2 = &self.bodies[self.bots[0].core_idx];
                let b2 = &self.bodies[self.ball_idx];
                self.prev_dist_ball[0] = (b2.x - 30.0 - c2.x).hypot((b2.y - c2.y) * 0.5);
            } else {
                // Anti-stall if ball sits dead in a corner
                let bsp = self.bodies[self.ball_idx].vx.hypot(self.bodies[self.ball_idx].vy);
                if bsp < 12.0 && (bx < GOAL_L_X + 22.0 || bx > GOAL_R_X - 22.0) {
                    self.stuck_t += DECIDE_EVERY as f64 / HZ;
                    if self.stuck_t > 2.2 {
                        self.bodies[self.ball_idx].vx += if bx < W * 0.5 { 110.0 } else { -110.0 };
                        self.bodies[self.ball_idx].vy -= 90.0;
                        self.stuck_t = 0.0;
                    }
                } else {
                    self.stuck_t = 0.0;
                }
            }
            if self.t >= self.max_t { self.done = true; }
            return (rew[0] as f32, 0.0, self.done, self.score[0]);
        }

        // --- STAGE 3: LIVE 1v1 ARTICULATED PHYSICS SOCCER ---
        let ball_x = self.bodies[self.ball_idx].x;
        let ball_y = self.bodies[self.ball_idx].y;
        let d_ball_x = clamp(ball_x - self.last_ball_x, -60.0, 60.0);
        self.last_ball_x = ball_x;

        for s in 0..2 {
            let sg = if s == 0 { 1.0 } else { -1.0 };
            let c = &self.bodies[self.bots[s].core_idx];
            let up = c.a.cos();
            let up_mult = clamp((up - 0.15) / 0.85, 0.0, 1.0);
            let atk_x = clamp(ball_x - 28.0 * sg, GOAL_L_X + 35.0, GOAL_R_X - 35.0);
            let dist_atk = (atk_x - c.x).hypot((ball_y - c.y) * 0.5);
            let d_app = clamp(self.prev_dist_ball[s] - dist_atk, -25.0, 25.0);
            self.prev_dist_ball[s] = dist_atk;

            rew[s] += shaping_w * 0.036 * (d_ball_x * sg);
            rew[s] += shaping_w * 0.012 * d_app * (0.3 + 0.7 * up_mult);
            rew[s] += shaping_w * 0.0038 * self.ball_kick_fwd[s].min(380.0) * (0.4 + 0.6 * up_mult);
            rew[s] += shaping_w * 1.5 * self.ball_save_bonus[s];
            rew[s] += 0.004 * up - 0.08 * (0.65 - up).max(0.0);
            rew[s] -= 0.014 * smooth_pen[s];
            if c.a.abs() > 1.3 { rew[s] -= 0.08; }
        }

        let mut scored: i32 = -1;
        if ball_x > GOAL_R_X + 6.0 && ball_y > CROSSBAR_Y {
            scored = 0; // Blue scores!
        } else if ball_x < GOAL_L_X - 6.0 && ball_y > CROSSBAR_Y {
            scored = 1; // Red scores!
        }

        if scored >= 0 {
            let sc = scored as usize;
            self.score[sc] += 1;
            rew[sc] += 20.0;
            rew[1 - sc] -= 20.0;
            self.reset_kickoff(all_builds);
        } else {
            let bsp = self.bodies[self.ball_idx].vx.hypot(self.bodies[self.ball_idx].vy);
            if bsp < 10.0 && (ball_x < GOAL_L_X + 20.0 || ball_x > GOAL_R_X - 20.0) {
                self.stuck_t += DECIDE_EVERY as f64 / HZ;
                if self.stuck_t > 2.5 {
                    self.bodies[self.ball_idx].vx += if ball_x < W * 0.5 { 120.0 } else { -120.0 };
                    self.bodies[self.ball_idx].vy -= 100.0;
                    self.stuck_t = 0.0;
                }
            } else {
                self.stuck_t = 0.0;
            }
        }

        if self.t >= self.max_t {
            self.done = true;
            let winner = if self.score[0] > self.score[1] { 0 } else if self.score[1] > self.score[0] { 1 } else { -1 };
            return (rew[0] as f32, rew[1] as f32, true, winner);
        }
        (rew[0] as f32, rew[1] as f32, false, -1)
    }
}

pub struct VecSoccerEnv {
    builds: Vec<Vec<CPartDef>>,
    envs: Vec<SoccerEnv>,
}

#[no_mangle]
pub extern "C" fn svec_create(n_envs: i32, n_bots: i32, part_counts: *const i32, parts_flat: *const CPartDef) -> *mut VecSoccerEnv {
    let counts = unsafe { std::slice::from_raw_parts(part_counts, n_bots as usize) };
    let total_parts: usize = counts.iter().map(|&c| c as usize).sum();
    let flat = unsafe { std::slice::from_raw_parts(parts_flat, total_parts) };
    let mut builds = Vec::with_capacity(n_bots as usize);
    let mut off = 0;
    for &c in counts {
        builds.push(flat[off..off + c as usize].to_vec());
        off += c as usize;
    }
    let envs = (0..n_envs as usize).map(|_| SoccerEnv::new()).collect();
    Box::into_raw(Box::new(VecSoccerEnv { builds, envs }))
}

#[no_mangle]
pub extern "C" fn svec_destroy(ptr: *mut VecSoccerEnv) {
    if !ptr.is_null() { unsafe { drop(Box::from_raw(ptr)); } }
}

#[no_mangle]
pub extern "C" fn svec_reset_one(
    ptr: *mut VecSoccerEnv, env_i: i32, bot_a: i32, bot_b: i32, pitch: i32, mode: i32, seed: u64,
    out_obs_a: *mut f32, out_obs_b: *mut f32,
) {
    let v = unsafe { &mut *ptr };
    let env = &mut v.envs[env_i as usize];
    env.reset(&v.builds, bot_a as usize, bot_b as usize, pitch, mode, seed);
    let oa = unsafe { std::slice::from_raw_parts_mut(out_obs_a, OBS_DIM) };
    env.fill_obs(0, oa);
    if !out_obs_b.is_null() {
        let ob = unsafe { std::slice::from_raw_parts_mut(out_obs_b, OBS_DIM) };
        if mode == 0 { env.fill_obs(1, ob); } else { for x in ob.iter_mut() { *x = 0.0; } }
    }
}

#[no_mangle]
pub extern "C" fn svec_step(
    ptr: *mut VecSoccerEnv,
    act_a: *const f32, act_b: *const f32, shaping_w: f32,
    out_obs_a: *mut f32, out_obs_b: *mut f32,
    out_rew_a: *mut f32, out_rew_b: *mut f32,
    out_done: *mut u8, out_winner: *mut i32,
) {
    let v = unsafe { &mut *ptr };
    let n = v.envs.len();
    let aa = unsafe { std::slice::from_raw_parts(act_a, n * ACT_DIM) };
    let ab = unsafe { std::slice::from_raw_parts(act_b, n * ACT_DIM) };
    let oa = unsafe { std::slice::from_raw_parts_mut(out_obs_a, n * OBS_DIM) };
    let ob = unsafe { std::slice::from_raw_parts_mut(out_obs_b, n * OBS_DIM) };
    let ra = unsafe { std::slice::from_raw_parts_mut(out_rew_a, n) };
    let rb = unsafe { std::slice::from_raw_parts_mut(out_rew_b, n) };
    let dn = unsafe { std::slice::from_raw_parts_mut(out_done, n) };
    let wn = unsafe { std::slice::from_raw_parts_mut(out_winner, n) };
    let builds = &v.builds;

    v.envs.par_iter_mut()
        .zip(oa.par_chunks_mut(OBS_DIM))
        .zip(ob.par_chunks_mut(OBS_DIM))
        .zip(ra.par_iter_mut())
        .zip(rb.par_iter_mut())
        .zip(dn.par_iter_mut())
        .zip(wn.par_iter_mut())
        .enumerate()
        .for_each(|(i, ((((((env, oai), obi), rai), rbi), dni), wni))| {
            let (r0, r1, done, win) = env.step_decision(
                builds,
                &aa[i * ACT_DIM..(i + 1) * ACT_DIM],
                &ab[i * ACT_DIM..(i + 1) * ACT_DIM],
                shaping_w as f64,
            );
            *rai = r0; *rbi = r1;
            *dni = if done { 1 } else { 0 };
            *wni = win;
            env.fill_obs(0, oai);
            if env.mode == 0 { env.fill_obs(1, obi); }
        });
}

#[no_mangle]
pub extern "C" fn svec_stats(ptr: *mut VecSoccerEnv, out_stats: *mut f32) {
    // 6 floats per env: [score_a/targets, score_b, own_goals, upright_a, upright_b, ball_x]
    let v = unsafe { &*ptr };
    let n = v.envs.len();
    let out = unsafe { std::slice::from_raw_parts_mut(out_stats, n * 6) };
    for (i, env) in v.envs.iter().enumerate() {
        let base = i * 6;
        let tot = env.total_ticks.max(1) as f32;
        out[base]     = if env.mode == 1 { env.targets_hit as f32 } else { env.score[0] as f32 };
        out[base + 1] = env.score[1] as f32;
        out[base + 2] = env.own_goals as f32;
        out[base + 3] = env.upright_ticks[0] as f32 / tot;
        out[base + 4] = env.upright_ticks[1] as f32 / tot;
        out[base + 5] = if env.mode == 1 { env.target_x as f32 } else { env.bodies[env.ball_idx].x as f32 };
    }
}
