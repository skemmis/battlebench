// BattleBench Contraptions — High-Speed Rust Articulated Physics & Multi-Threaded Vectorized RL Core.
// 1:1 port of contraptions/src/sim.js + contraptions/src/rlobs.js with zero external dependencies.
// Exposes a clean C ABI (cdylib) for Python/PyTorch PPO training on Apple Silicon (Mac Mini), Linux CPU, or CUDA GPU.

use std::f64::consts::PI;

pub const W: f64 = 800.0;
pub const H: f64 = 450.0;
pub const HZ: f64 = 60.0;
pub const SUBSTEPS: usize = 4;
pub const DT: f64 = 1.0 / (HZ * SUBSTEPS as f64);
pub const GRAV: f64 = 420.0;
pub const DECIDE_EVERY: usize = 3;
pub const ITER: usize = 16;
pub const POS_ITER: usize = 8;
pub const MAX_PARTS: usize = 24;
pub const MAX_MOTORS: usize = 12;
pub const MAX_CLAMPS: usize = 4;
pub const OBS_DIM: usize = 200;
pub const ACT_DIM: usize = MAX_MOTORS + MAX_CLAMPS; // 16
const TAU: f64 = PI * 2.0;

#[inline]
fn wrap(mut a: f64) -> f64 {
    while a > PI { a -= TAU; }
    while a < -PI { a += TAU; }
    a
}

#[inline]
fn clamp(v: f64, lo: f64, hi: f64) -> f64 {
    if v < lo { lo } else if v > hi { hi } else { v }
}

// ----- Flat C-ABI Part Definition (matches JSON build schema 1:1) -----
// shape: 0=core, 1=beam, 2=block, 3=wedge, 4=clamp
// mat:   0=wood, 1=iron, 2=rubber
// joint: 0=fixed, 1=hinge, 2=piston, 3=spring, 4=servo
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CPartDef {
    pub parent_idx: i32, // -1 for core; topological index of parent part otherwise
    pub shape: i32,
    pub mat: i32,
    pub joint: i32,
    pub carry_boulder: i32,
    pub has_limits: i32,
    pub w: f64,
    pub h: f64,
    pub ax: f64,
    pub ay: f64,
    pub bx: f64,
    pub by: f64,
    pub angle_deg: f64,
    pub axis_deg: f64,
    pub min_a_deg: f64,
    pub max_a_deg: f64,
    pub min_len: f64,
    pub max_len: f64,
    pub rest_offset_deg: f64,
    pub k: f64,
    pub damp: f64,
    pub torque: f64,
    pub force: f64,
    pub speed: f64,
    pub strength: f64,
}

#[derive(Clone, Copy)]
struct MatSpec { density: f64, mu: f64, e: f64, strength: f64 }

const MATS: [MatSpec; 3] = [
    MatSpec { density: 0.0085, mu: 0.78, e: 0.12, strength: 1.00 }, // wood
    MatSpec { density: 0.0250, mu: 0.65, e: 0.08, strength: 1.75 }, // iron
    MatSpec { density: 0.0115, mu: 2.60, e: 0.28, strength: 0.95 }, // rubber
];

#[derive(Clone, Copy)]
struct JointSpec { break_f: f64, break_t: f64, controllable: bool, max_torque: f64, max_force: f64, max_speed: f64, k: f64, damp: f64 }

const JSPECS: [JointSpec; 5] = [
    JointSpec { break_f: 90000.0, break_t: 1850000.0, controllable: false, max_torque: 0.0, max_force: 0.0, max_speed: 0.0, k: 0.0, damp: 0.0 },
    JointSpec { break_f: 80000.0, break_t: 1650000.0, controllable: true,  max_torque: 210000.0, max_force: 0.0, max_speed: 9.0, k: 0.0, damp: 0.0 },
    JointSpec { break_f: 90000.0, break_t: 1850000.0, controllable: true,  max_torque: 0.0, max_force: 24000.0, max_speed: 155.0, k: 0.0, damp: 0.0 },
    JointSpec { break_f: 80000.0, break_t: 1650000.0, controllable: true,  max_torque: 205000.0, max_force: 0.0, max_speed: 13.5, k: 155000.0, damp: 6500.0 },
    JointSpec { break_f: 95000.0, break_t: 1950000.0, controllable: true,  max_torque: 260000.0, max_force: 0.0, max_speed: 9.0, k: 0.0, damp: 0.0 },
];

#[derive(Clone)]
struct Body {
    is_static: bool,
    is_circle: bool,
    is_boulder: bool,
    is_plank: bool,
    is_fulcrum: bool,
    is_clamp: bool,
    mat: usize,
    x: f64, y: f64, vx: f64, vy: f64, a: f64, w: f64,
    m: f64, inv_m: f64, inv_i: f64,
    hw: f64, hh: f64, r: f64, mu: f64, e: f64,
    side: i32,    // 0, 1, or -1
    tree_id: i32,
    detached: bool,
    clamped_joint: Option<usize>,
    clamp_on: bool,
    regrab_cd: f64,
    impact_heat: f64,
    impact_peak: f64,
    grounded: bool,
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
    jtype: i32, // 0=fixed, 1=hinge, 2=piston, 3=spring, 4=clamp, 5=servo
    a_idx: usize,
    b_idx: usize,
    side: i32,
    ax: f64, ay: f64, bx: f64, by: f64,
    ref_angle: f64, rest_angle: f64,
    axis_x: f64, axis_y: f64,
    has_limits: bool,
    min_a: f64, max_a: f64,
    min_len: f64, max_len: f64,
    k: f64, damp: f64,
    max_torque: f64, max_force: f64, max_speed: f64,
    break_f: f64, break_t: f64,
    wear: f64, stress: f64, broken: bool, input: f64, target_input: f64,
    sum_jx: f64, sum_jy: f64, sum_jt: f64, j_mot: f64, j_lim: f64,
}

#[derive(Clone, Copy)]
struct Contact {
    a_idx: usize, b_idx: usize,
    nx: f64, ny: f64, depth: f64, px: f64, py: f64,
    ra_x: f64, ra_y: f64, rb_x: f64, rb_y: f64,
    k_n: f64, k_t: f64, mu: f64, bias: f64, jn: f64, jt: f64, vn0: f64,
}

#[derive(Clone)]
struct BotState {
    core_idx: usize,
    body_indices: Vec<usize>,
    joint_indices: Vec<usize>,
    motor_joints: Vec<usize>, // up to MAX_MOTORS controllable joints
    clamp_bodies: Vec<usize>, // up to MAX_CLAMPS clamp bodies
    init_mass: f64,
    alive: bool,
    ring_out: bool,
    still_t: f64,
    anchor_x: f64,
    anchor_y: f64,
    hit_t: f64,
    last_snap_t: f64,
    clamp_cmds: [bool; MAX_CLAMPS],
    prev_act: [f32; ACT_DIM],
    script_mem: [f64; 4],
}

#[derive(Clone)]
pub struct Fight {
    pub tier: i32,
    pub solo: bool,
    pub coin_mode: bool,
    pub crate_mode: bool,
    pub coin_rng: u32,
    pub coin_x: f64,
    pub coin_y: f64,
    pub coin_spawn_t: f64,
    pub coin_speed_bonus: f64,
    pub coins: i32,
    pub coins_this_step: i32,
    pub reached_top_step: bool,
    pub upright_ticks: i32,
    pub total_ticks: i32,
    pub total_snaps_a: i32,
    pub script_b: i32, // -1 = neural act_b, 0..6 = built-in Rust scripted sparring bot
    pub tick: usize,
    pub t: f64,
    pub goo_y: f64,
    pub flood_at: f64,
    pub max_t: f64,
    pub stage_edges: [f64; 2],
    pub spawn_x: [f64; 2],
    n_stage: usize, // first n_stage bodies are static stage boxes
    bodies: Vec<Body>,
    joints: Vec<Joint>,
    bots: [BotState; 2],
    next_debris_id: i32,
    pub done: bool,
    pub winner: i32, // -1 draw, 0 blue, 1 red
    pub snaps_this_step: [i32; 2],
    pub strike_imp: [f64; 2],
}

fn make_box_lv(hw: f64, hh: f64) -> [[f64; 2]; 4] {
    [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]]
}

fn make_wedge_lv(hw: f64, hh: f64, flip_x: bool) -> [[f64; 2]; 4] {
    if !flip_x { [[-hw, -hh], [hw, hh], [-hw, hh], [0.0, 0.0]] }
    else { [[hw, -hh], [hw, hh], [-hw, hh], [0.0, 0.0]] }
}

fn make_static_box(x: f64, y: f64, w: f64, h: f64, a: f64, is_fulcrum: bool) -> Body {
    let hw = w * 0.5; let hh = h * 0.5;
    let mut b = Body {
        is_static: true, is_circle: false, is_boulder: false, is_plank: false, is_fulcrum, is_clamp: false,
        mat: 0, x, y, vx: 0.0, vy: 0.0, a, w: 0.0, m: 0.0, inv_m: 0.0, inv_i: 0.0,
        hw, hh, r: 0.0, mu: 1.25, e: 0.10, side: -1, tree_id: -1, detached: false,
        clamped_joint: None, clamp_on: false, regrab_cd: 0.0, impact_heat: 0.0, impact_peak: 0.0, grounded: false,
        lv: make_box_lv(hw, hh), nv: 4, wv: [[0.0; 2]; 4], min_x: 0.0, max_x: 0.0, min_y: 0.0, max_y: 0.0,
    };
    b.compute_bounds();
    b
}

fn make_boulder(x: f64, y: f64, r: f64) -> Body {
    let m = PI * r * r * 0.022;
    let inertia = 0.5 * m * r * r;
    let mut b = Body {
        is_static: false, is_circle: true, is_boulder: true, is_plank: false, is_fulcrum: false, is_clamp: false,
        mat: 1, x, y, vx: 0.0, vy: 0.0, a: 0.0, w: 0.0, m, inv_m: 1.0 / m, inv_i: 1.0 / inertia,
        hw: r, hh: r, r, mu: 0.65, e: 0.22, side: -1, tree_id: -2, detached: false,
        clamped_joint: None, clamp_on: false, regrab_cd: 0.0, impact_heat: 0.0, impact_peak: 0.0, grounded: false,
        lv: [[0.0; 2]; 4], nv: 0, wv: [[0.0; 2]; 4], min_x: 0.0, max_x: 0.0, min_y: 0.0, max_y: 0.0,
    };
    b.compute_bounds();
    b
}

fn part_mass(p: &CPartDef) -> f64 {
    let mat = MATS[clamp(p.mat as f64, 0.0, 2.0) as usize];
    if p.shape == 0 { return 14.0; }
    if p.shape == 4 { return 2.8; }
    let w = clamp(if p.w > 0.0 { p.w } else { 36.0 }, 10.0, 120.0);
    let h = clamp(if p.h > 0.0 { p.h } else { 10.0 }, 6.0, 48.0);
    let area = if p.shape == 3 { w * h * 0.55 } else { w * h };
    (area * mat.density).max(1.2)
}

fn empty_bot() -> BotState {
    BotState {
        core_idx: 0, body_indices: Vec::new(), joint_indices: Vec::new(),
        motor_joints: Vec::new(), clamp_bodies: Vec::new(), init_mass: 1.0,
        alive: true, ring_out: false, still_t: 0.0, anchor_x: 0.0, anchor_y: 0.0, hit_t: -9.0,
        last_snap_t: -9.0, clamp_cmds: [false; MAX_CLAMPS],
        prev_act: [0.0; ACT_DIM], script_mem: [0.0; 4],
    }
}

impl Fight {
    pub fn new(build_a: &[CPartDef], build_b: &[CPartDef], tier: i32, solo_mode: i32, script_b: i32, dx0: f64, ang0: f64, dx1: f64) -> Self {
        let solo = solo_mode != 0;
        let coin_mode = solo_mode == 2;
        let crate_mode = solo_mode == 3;
        let coin_seed = if (coin_mode || crate_mode) && script_b >= 0 { script_b as u32 } else { 7 };
        let coin_rng = coin_seed.wrapping_mul(2654435761) ^ ((tier as u32).wrapping_mul(997).wrapping_add(17));
        let mut f = Fight {
            tier, solo, coin_mode, crate_mode, coin_rng, coin_x: W * 0.5, coin_y: 280.0,
            coin_spawn_t: 0.0, coin_speed_bonus: 0.0,
            coins: 0, coins_this_step: 0, reached_top_step: false, upright_ticks: 0, total_ticks: 0, total_snaps_a: 0,
            script_b: if coin_mode || crate_mode { -1 } else { script_b }, tick: 0, t: 0.0, goo_y: H - 16.0,
            flood_at: if coin_mode || crate_mode { 9999.0 } else { 32.0 },
            max_t: if crate_mode { 25.0 } else if coin_mode { 20.0 } else if solo { 14.0 } else { 60.0 },
            stage_edges: [95.0, W - 95.0], spawn_x: [250.0, W - 250.0],
            n_stage: 0, bodies: Vec::with_capacity(64), joints: Vec::with_capacity(64),
            bots: [empty_bot(), empty_bot()], next_debris_id: 1, done: false, winner: -1,
            snaps_this_step: [0, 0], strike_imp: [0.0, 0.0],
        };
        f.build_stage(tier);
        f.spawn_bot(build_a, 0, dx0, ang0);
        if !solo {
            f.spawn_bot(build_b, 1, dx1, 0.0);
        } else {
            let dummy = [CPartDef {
                parent_idx: -1, shape: 0, mat: 0, joint: 0, carry_boulder: 0, has_limits: 0,
                w: 32.0, h: 32.0, ax: 0.0, ay: 0.0, bx: 0.0, by: 0.0, angle_deg: 0.0, axis_deg: 0.0,
                min_a_deg: 0.0, max_a_deg: 0.0, min_len: -24.0, max_len: 28.0, rest_offset_deg: 0.0,
                k: 0.0, damp: 0.0, torque: 1.0, force: 1.0, speed: 1.0, strength: 1.0,
            }];
            f.spawn_bot(&dummy, 1, 0.0, 0.0);
            let idx = f.bots[1].core_idx;
            if crate_mode {
                // Turn bots[1].core into a tall, pushable dynamic Sumo Crate (40x54, 30 kg) so walkers shove instead of climbing over it!
                let hw = 20.0; let hh = 27.0; let m = 30.0;
                let inertia = m * (40.0 * 40.0 + 54.0 * 54.0) / 12.0;
                f.bodies[idx].is_static = false;
                f.bodies[idx].is_circle = false;
                f.bodies[idx].hw = hw; f.bodies[idx].hh = hh;
                f.bodies[idx].lv = make_box_lv(hw, hh); f.bodies[idx].nv = 4;
                f.bodies[idx].m = m; f.bodies[idx].inv_m = 1.0 / m; f.bodies[idx].inv_i = 1.0 / inertia;
                f.bodies[idx].mu = 0.22; f.bodies[idx].e = 0.14;
                f.bodies[idx].side = 1; f.bodies[idx].tree_id = -3;
                f.bots[1].init_mass = m;
                f.spawn_next_crate();
            } else {
                f.bodies[idx].is_static = true;
                f.bodies[idx].inv_m = 0.0;
                f.bodies[idx].inv_i = 0.0;
                f.bodies[idx].x = W + 500.0;
                f.bodies[idx].y = -500.0;
                f.bodies[idx].compute_bounds();
            }
        }
        if coin_mode {
            f.spawn_next_coin();
        }
        f
    }

    fn next_coin_u32(&mut self) -> u32 {
        self.coin_rng = self.coin_rng.wrapping_mul(1664525).wrapping_add(1013904223);
        self.coin_rng
    }

    fn spawn_next_coin(&mut self) {
        const S0: [f64; 6] = [155.0, 250.0, 345.0, 455.0, 550.0, 645.0];
        const S1: [f64; 7] = [150.0, 255.0, 345.0, 400.0, 455.0, 545.0, 650.0];
        const S2: [f64; 7] = [140.0, 255.0, 365.0, 400.0, 435.0, 545.0, 660.0];
        const S3: [f64; 6] = [155.0, 260.0, 355.0, 445.0, 540.0, 645.0];
        const S4: [f64; 6] = [195.0, 285.0, 365.0, 435.0, 515.0, 605.0];
        const S5: [f64; 5] = [160.0, 250.0, 400.0, 550.0, 640.0];
        const S6: [f64; 5] = [175.0, 275.0, 400.0, 525.0, 625.0];
        let spots: &[f64] = match self.tier {
            0 => &S0, 1 => &S1, 2 => &S2, 3 => &S3, 4 => &S4, 5 => &S5, _ => &S6,
        };
        let me_x = self.bodies[self.bots[0].core_idx].x;
        let mut cands = [0.0_f64; 8];
        let mut nc = 0usize;
        for &sx in spots {
            if (sx - me_x).abs() >= 150.0 {
                cands[nc] = sx; nc += 1;
            }
        }
        let r = self.next_coin_u32() as usize;
        let cx = if nc > 0 { cands[r % nc] } else { spots[r % spots.len()] };
        let sy = self.surface_y_at(cx);
        self.coin_x = cx;
        self.coin_y = sy.min(H - 60.0) - 28.0;
        self.coin_spawn_t = self.t;
    }

    fn spawn_next_crate(&mut self) {
        const S0: [f64; 4] = [210.0, 340.0, 460.0, 590.0];
        const S1: [f64; 5] = [200.0, 320.0, 400.0, 480.0, 600.0];
        const S2: [f64; 5] = [195.0, 365.0, 400.0, 435.0, 605.0];
        const S3: [f64; 4] = [205.0, 350.0, 450.0, 595.0];
        const S4: [f64; 4] = [240.0, 355.0, 445.0, 560.0];
        let spots: &[f64] = match self.tier {
            0 => &S0, 1 => &S1, 2 => &S2, 3 => &S3, _ => &S4,
        };
        let me_x = self.bodies[self.bots[0].core_idx].x;
        let mut cands = [0.0_f64; 6];
        let mut nc = 0usize;
        for &sx in spots {
            if (sx - me_x).abs() >= 145.0 {
                cands[nc] = sx; nc += 1;
            }
        }
        let r = self.next_coin_u32() as usize;
        let cx = if nc > 0 { cands[r % nc] } else { spots[r % spots.len()] };
        let sy = self.surface_y_at(cx);
        let idx = self.bots[1].core_idx;
        let b = &mut self.bodies[idx];
        b.x = cx;
        b.y = sy.min(H - 60.0) - 29.0;
        b.vx = 0.0; b.vy = 0.0; b.a = 0.0; b.w = 0.0;
        b.compute_bounds();
        self.bots[1].alive = true;
        self.bots[1].still_t = 0.0;
        self.coin_spawn_t = self.t;
    }

    fn build_stage(&mut self, tier: i32) {
        let mut dyn_bodies: Vec<Body> = Vec::new();
        let mut seesaw_fulcrum: Option<usize> = None;
        match tier {
            0 => {
                self.bodies.push(make_static_box(W / 2.0, 348.0, 610.0, 56.0, 0.0, false));
                self.stage_edges = [W / 2.0 - 305.0, W / 2.0 + 305.0];
                self.spawn_x = [if self.solo && !self.coin_mode { 180.0 } else { 255.0 }, W - 255.0];
            }
            1 => {
                self.bodies.push(make_static_box(W / 2.0, 355.0, 620.0, 50.0, 0.0, false));
                self.bodies.push(make_static_box(W / 2.0 - 75.0, 326.0, 170.0, 22.0, -0.14, false));
                self.bodies.push(make_static_box(W / 2.0 + 75.0, 326.0, 170.0, 22.0, 0.14, false));
                self.stage_edges = [W / 2.0 - 310.0, W / 2.0 + 310.0];
                self.spawn_x = [220.0, W - 220.0];
            }
            2 => {
                self.bodies.push(make_static_box(W / 2.0, 360.0, 630.0, 44.0, 0.0, false));
                self.bodies.push(make_static_box(W / 2.0, 330.0, 380.0, 26.0, 0.0, false));
                self.bodies.push(make_static_box(W / 2.0, 304.0, 170.0, 26.0, 0.0, false));
                self.bodies.push(make_static_box(W / 2.0 - 220.0, 336.0, 75.0, 14.0, -0.26, false));
                self.bodies.push(make_static_box(W / 2.0 + 220.0, 336.0, 75.0, 14.0, 0.26, false));
                self.stage_edges = [W / 2.0 - 315.0, W / 2.0 + 315.0];
                self.spawn_x = [175.0, W - 175.0];
            }
            3 => {
                self.bodies.push(make_static_box(W / 2.0, 354.0, 620.0, 50.0, 0.0, false));
                self.bodies.push(make_static_box(W / 2.0 - 245.0, 330.0, 140.0, 20.0, 0.12, false));
                self.bodies.push(make_static_box(W / 2.0 + 245.0, 330.0, 140.0, 20.0, -0.12, false));
                self.stage_edges = [W / 2.0 - 310.0, W / 2.0 + 310.0];
                self.spawn_x = [235.0, W - 235.0];
                dyn_bodies.push(make_boulder(W / 2.0, 305.0, 13.0));
                dyn_bodies.push(make_boulder(W / 2.0 - 72.0, 308.0, 10.0));
                dyn_bodies.push(make_boulder(W / 2.0 + 72.0, 308.0, 10.0));
            }
            4 => {
                seesaw_fulcrum = Some(self.bodies.len());
                self.bodies.push(make_static_box(W / 2.0, 374.0, 46.0, 54.0, 0.0, true));
                let pw = 540.0; let ph = 22.0; let m = 155.0;
                let inertia = m * (pw * pw + ph * ph) / 12.0;
                let mut plank = Body {
                    is_static: false, is_circle: false, is_boulder: false, is_plank: true, is_fulcrum: false, is_clamp: false,
                    mat: 0, x: W / 2.0, y: 332.0, vx: 0.0, vy: 0.0, a: 0.0, w: 0.0,
                    m, inv_m: 1.0 / m, inv_i: 1.0 / inertia, hw: pw * 0.5, hh: ph * 0.5, r: 0.0,
                    mu: 1.30, e: 0.08, side: -1, tree_id: -3, detached: false,
                    clamped_joint: None, clamp_on: false, regrab_cd: 0.0, impact_heat: 0.0, impact_peak: 0.0, grounded: false,
                    lv: make_box_lv(pw * 0.5, ph * 0.5), nv: 4, wv: [[0.0; 2]; 4], min_x: 0.0, max_x: 0.0, min_y: 0.0, max_y: 0.0,
                };
                plank.compute_bounds();
                dyn_bodies.push(plank);
                self.stage_edges = [W / 2.0 - 268.0, W / 2.0 + 268.0];
                self.spawn_x = [255.0, W - 255.0];
            }
            5 => {
                self.bodies.push(make_static_box(215.0, 344.0, 224.0, 46.0, 0.0, false));
                self.bodies.push(make_static_box(W - 215.0, 344.0, 224.0, 46.0, 0.0, false));
                self.bodies.push(make_static_box(W / 2.0, 340.0, 86.0, 36.0, 0.0, false));
                self.stage_edges = [103.0, W - 103.0];
                self.spawn_x = [220.0, W - 220.0];
                dyn_bodies.push(make_boulder(W / 2.0, 306.0, 12.0));
            }
            _ => {
                self.bodies.push(make_static_box(W / 2.0, 366.0, 620.0, 40.0, 0.0, false));
                self.bodies.push(make_static_box(W / 2.0 - 275.0, 314.0, 150.0, 24.0, 0.56, false));
                self.bodies.push(make_static_box(W / 2.0 + 275.0, 314.0, 150.0, 24.0, -0.56, false));
                self.bodies.push(make_static_box(W / 2.0, 340.0, 144.0, 22.0, 0.0, false));
                self.bodies.push(make_static_box(W / 2.0 - 102.0, 344.0, 82.0, 14.0, -0.15, false));
                self.bodies.push(make_static_box(W / 2.0 + 102.0, 344.0, 82.0, 14.0, 0.15, false));
                self.stage_edges = [110.0, W - 110.0];
                self.spawn_x = [230.0, W - 230.0];
                dyn_bodies.push(make_boulder(W / 2.0 - 36.0, 314.0, 11.0));
                dyn_bodies.push(make_boulder(W / 2.0 + 36.0, 314.0, 11.0));
            }
        }
        self.n_stage = self.bodies.len();
        for b in dyn_bodies {
            let is_plank = b.is_plank;
            let idx = self.bodies.len();
            self.bodies.push(b);
            if is_plank {
                if let Some(fidx) = seesaw_fulcrum {
                    self.joints.push(Joint {
                        jtype: 3, a_idx: fidx, b_idx: idx, side: -1,
                        ax: 0.0, ay: -42.0, bx: 0.0, by: 0.0, ref_angle: 0.0, rest_angle: 0.0,
                        axis_x: 1.0, axis_y: 0.0, has_limits: true, min_a: -0.28, max_a: 0.28,
                        min_len: -24.0, max_len: 28.0, k: 680000.0, damp: 160000.0,
                        max_torque: 0.0, max_force: 0.0, max_speed: 0.0,
                        break_f: 1e12, break_t: 1e12, wear: 0.0, stress: 0.0, broken: false, input: 0.0, target_input: 0.0,
                        sum_jx: 0.0, sum_jy: 0.0, sum_jt: 0.0, j_mot: 0.0, j_lim: 0.0,
                    });
                }
            }
        }
    }

    fn stage_top_y(&self, x: f64) -> f64 {
        let mut best = 322.0;
        for b in &self.bodies {
            if (b.is_static || b.is_plank) && x >= b.min_x && x <= b.max_x && b.min_y < best {
                best = b.min_y;
            }
        }
        best
    }

    fn spawn_bot(&mut self, parts: &[CPartDef], side: usize, dx: f64, init_angle: f64) {
        let sg = if side == 0 { 1.0 } else { -1.0 };
        let tree_id = side as i32 + 1;
        let base_idx = self.bodies.len();
        let mut body_indices = Vec::with_capacity(parts.len());
        let mut joint_indices = Vec::new();
        let mut motor_joints = Vec::new();
        let mut clamp_bodies = Vec::new();
        let mut carry_clamps: Vec<usize> = Vec::new();
        let mut init_mass = 0.0;

        for (pi, def) in parts.iter().enumerate() {
            let mat_i = clamp(def.mat as f64, 0.0, 2.0) as usize;
            let mat = MATS[mat_i];
            let m = part_mass(def);
            init_mass += m;
            let (hw, hh) = match def.shape {
                0 => (16.0, 16.0),
                4 => (11.0, 8.0),
                _ => (clamp(if def.w > 0.0 { def.w } else { 36.0 }, 10.0, 120.0) * 0.5,
                      clamp(if def.h > 0.0 { def.h } else { 10.0 }, 6.0, 48.0) * 0.5),
            };
            let inertia = (m * (hw * hw * 4.0 + hh * hh * 4.0) / 12.0).max(60.0);
            let (lv, nv) = if def.shape == 3 { (make_wedge_lv(hw, hh, side == 1), 3) } else { (make_box_lv(hw, hh), 4) };
            let mut body = Body {
                is_static: false, is_circle: false, is_boulder: false, is_plank: false, is_fulcrum: false,
                is_clamp: def.shape == 4, mat: mat_i,
                x: 0.0, y: 0.0, vx: 0.0, vy: 0.0, a: if def.parent_idx < 0 { wrap(init_angle) } else { 0.0 }, w: 0.0,
                m, inv_m: 1.0 / m, inv_i: 1.0 / inertia, hw, hh, r: 0.0, mu: mat.mu, e: mat.e,
                side: side as i32, tree_id, detached: false, clamped_joint: None, clamp_on: false,
                regrab_cd: 0.0, impact_heat: 0.0, impact_peak: 0.0, grounded: false,
                lv, nv, wv: [[0.0; 2]; 4], min_x: 0.0, max_x: 0.0, min_y: 0.0, max_y: 0.0,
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

                let jspec_idx = clamp(def.joint as f64, 0.0, 4.0) as usize;
                let jtype = if jspec_idx == 4 { 5 } else { jspec_idx as i32 };
                let jspec = JSPECS[jspec_idx];
                let str_mult = MATS[parent.mat].strength.min(mat.strength) * (if def.strength > 0.0 { def.strength } else { 1.0 });
                let axis_rad = def.axis_deg * PI / 180.0;
                let (min_a, max_a) = if sg > 0.0 {
                    (def.min_a_deg * PI / 180.0, def.max_a_deg * PI / 180.0)
                } else {
                    (-def.max_a_deg * PI / 180.0, -def.min_a_deg * PI / 180.0)
                };
                let jidx = self.joints.len();
                self.joints.push(Joint {
                    jtype, a_idx: pidx, b_idx: bidx, side: side as i32,
                    ax: pax, ay: pay, bx: bax, by: bay,
                    ref_angle: rel_ang,
                    rest_angle: rel_ang + sg * (def.rest_offset_deg * PI / 180.0),
                    axis_x: sg * axis_rad.cos(), axis_y: axis_rad.sin(),
                    has_limits: def.has_limits != 0, min_a, max_a,
                    min_len: def.min_len, max_len: def.max_len,
                    k: if def.k > 0.0 { def.k } else { jspec.k },
                    damp: if def.damp > 0.0 { def.damp } else { jspec.damp },
                    max_torque: (if def.torque > 0.0 { def.torque } else { 1.0 }) * jspec.max_torque,
                    max_force: (if def.force > 0.0 { def.force } else { 1.0 }) * jspec.max_force,
                    max_speed: (if def.speed > 0.0 { def.speed } else { 1.0 }) * jspec.max_speed,
                    break_f: jspec.break_f * str_mult, break_t: jspec.break_t * str_mult,
                    wear: 0.0, stress: 0.0, broken: false, input: 0.0, target_input: 0.0,
                    sum_jx: 0.0, sum_jy: 0.0, sum_jt: 0.0, j_mot: 0.0, j_lim: 0.0,
                });
                joint_indices.push(jidx);
                if jspec.controllable && motor_joints.len() < MAX_MOTORS {
                    motor_joints.push(jidx);
                }
            }
            if def.shape == 4 && clamp_bodies.len() < MAX_CLAMPS {
                clamp_bodies.push(bidx);
                if def.carry_boulder != 0 { carry_clamps.push(bidx); }
            }
            self.bodies.push(body);
            body_indices.push(bidx);
        }

        let mut low_y = -1e9_f64;
        for &bi in &body_indices {
            self.bodies[bi].compute_bounds();
            if self.bodies[bi].max_y > low_y { low_y = self.bodies[bi].max_y; }
        }
        let sx = clamp(self.spawn_x[side] + dx, self.stage_edges[0] + 45.0, self.stage_edges[1] - 45.0);
        let gy = self.stage_top_y(sx);
        let dy = gy - low_y - 2.0;
        for &bi in &body_indices {
            self.bodies[bi].x += sx;
            self.bodies[bi].y += dy;
            self.bodies[bi].compute_bounds();
        }
        for cidx in carry_clamps {
            let (cx, cy) = self.bodies[cidx].to_world(sg * 12.0, 0.0);
            let bld_idx = self.bodies.len();
            self.bodies.push(make_boulder(cx, cy, 11.0));
            let jidx = self.make_clamp_joint(cidx, bld_idx);
            self.bodies[cidx].clamped_joint = Some(jidx);
            self.bodies[cidx].clamp_on = true;
        }
        let core_idx = body_indices[0];
        let (ax, ay) = (self.bodies[core_idx].x, self.bodies[core_idx].y);
        self.bots[side] = BotState {
            core_idx, body_indices, joint_indices, motor_joints, clamp_bodies,
            init_mass, alive: true, ring_out: false, still_t: 0.0, anchor_x: ax, anchor_y: ay,
            hit_t: -9.0, last_snap_t: -9.0, clamp_cmds: [false; MAX_CLAMPS],
            prev_act: [0.0; ACT_DIM], script_mem: [0.0; 4],
        };
    }

    fn make_clamp_joint(&mut self, cl_idx: usize, tgt_idx: usize) -> usize {
        let cl = &self.bodies[cl_idx];
        let tgt = &self.bodies[tgt_idx];
        let (s, c) = (-tgt.a).sin_cos();
        let dx = cl.x - tgt.x; let dy = cl.y - tgt.y;
        let bx = dx * c - dy * s; let by = dx * s + dy * c;
        let ref_angle = wrap(tgt.a - cl.a);
        let side = cl.side;
        let jidx = self.joints.len();
        self.joints.push(Joint {
            jtype: 4, a_idx: cl_idx, b_idx: tgt_idx, side,
            ax: 0.0, ay: 0.0, bx, by, ref_angle, rest_angle: 0.0,
            axis_x: 1.0, axis_y: 0.0, has_limits: false, min_a: 0.0, max_a: 0.0,
            min_len: 0.0, max_len: 0.0, k: 0.0, damp: 0.0,
            max_torque: 0.0, max_force: 0.0, max_speed: 0.0,
            break_f: 48000.0, break_t: 1400000.0, wear: 0.0, stress: 0.0, broken: false, input: 0.0, target_input: 0.0,
            sum_jx: 0.0, sum_jy: 0.0, sum_jt: 0.0, j_mot: 0.0, j_lim: 0.0,
        });
        jidx
    }

    fn update_detached(&mut self, side: usize) {
        let core = self.bots[side].core_idx;
        let mut reach = vec![false; self.bodies.len()];
        reach[core] = true;
        let mut changed = true;
        while changed {
            changed = false;
            for &ji in &self.bots[side].joint_indices {
                let j = &self.joints[ji];
                if j.broken { continue; }
                if reach[j.a_idx] && !reach[j.b_idx] { reach[j.b_idx] = true; changed = true; }
                else if reach[j.b_idx] && !reach[j.a_idx] { reach[j.a_idx] = true; changed = true; }
            }
        }
        let body_ids = self.bots[side].body_indices.clone();
        for bi in body_ids {
            if !reach[bi] && !self.bodies[bi].detached {
                self.bodies[bi].detached = true;
                self.bodies[bi].tree_id = -(100 + self.next_debris_id);
                self.next_debris_id += 1;
                if let Some(cj) = self.bodies[bi].clamped_joint.take() {
                    self.joints[cj].broken = true;
                }
            }
        }
    }

    fn update_clamps(&mut self) {
        let dt_frame = 1.0 / HZ;
        let nb = self.bodies.len();
        for side in 0..2 {
            if self.solo && side == 1 { continue; }
            let clamps = self.bots[side].clamp_bodies.clone();
            let cmds = self.bots[side].clamp_cmds;
            for (ci, cl_idx) in clamps.into_iter().enumerate() {
                if self.bodies[cl_idx].regrab_cd > 0.0 { self.bodies[cl_idx].regrab_cd -= dt_frame; }
                if self.bodies[cl_idx].detached { continue; }
                let want = cmds[ci];
                self.bodies[cl_idx].clamp_on = want;
                let cur_cj = self.bodies[cl_idx].clamped_joint;
                if !want {
                    if let Some(cj) = cur_cj {
                        if !self.joints[cj].broken {
                            let bidx = self.joints[cj].b_idx;
                            let is_terr = self.bodies[bidx].is_static || self.bodies[bidx].is_plank;
                            self.joints[cj].broken = true;
                            self.bodies[cl_idx].clamped_joint = None;
                            self.bodies[cl_idx].regrab_cd = if is_terr { 0.08 } else { 0.35 };
                        }
                    }
                } else if self.bodies[cl_idx].regrab_cd <= 0.0 && cur_cj.map_or(true, |cj| self.joints[cj].broken) {
                    let (clx, cly, cl_tree) = (self.bodies[cl_idx].x, self.bodies[cl_idx].y, self.bodies[cl_idx].tree_id);
                    let mut best: Option<usize> = None;
                    let mut bd = 24.0;
                    for cand_i in self.n_stage..nb {
                        if cand_i == cl_idx { continue; }
                        let cand = &self.bodies[cand_i];
                        if cand.is_plank || (cand.tree_id > 0 && cand.tree_id == cl_tree) { continue; }
                        let rad = if cand.is_circle { cand.r } else { cand.hw.hypot(cand.hh) };
                        let d = (cand.x - clx).hypot(cand.y - cly) - rad;
                        if d < bd { bd = d; best = Some(cand_i); }
                    }
                    if best.is_none() {
                        for st_i in 0..nb {
                            let st = &self.bodies[st_i];
                            if !st.is_static && !st.is_plank { continue; }
                            let (s, c) = (-st.a).sin_cos();
                            let dx = clx - st.x; let dy = cly - st.y;
                            let lx = dx * c - dy * s; let ly = dx * s + dy * c;
                            let cx = clamp(lx, -st.hw, st.hw); let cy = clamp(ly, -st.hh, st.hh);
                            if (lx - cx).hypot(ly - cy) < 14.0 { best = Some(st_i); break; }
                        }
                    }
                    if let Some(tgt_i) = best {
                        let gj = self.make_clamp_joint(cl_idx, tgt_i);
                        self.bodies[cl_idx].clamped_joint = Some(gj);
                    }
                }
            }
        }
    }

    fn step_sub(&mut self) {
        for b in &mut self.bodies {
            if b.is_static { continue; }
            b.vy += GRAV * DT;
            b.vx *= 0.9992; b.vy *= 0.9992; b.w *= 0.997;
            b.impact_heat *= 0.96; b.impact_peak = 0.0;
            b.grounded = false;
        }
        for ji in 0..self.joints.len() {
            if self.joints[ji].broken { continue; }
            self.joints[ji].sum_jx = 0.0; self.joints[ji].sum_jy = 0.0; self.joints[ji].sum_jt = 0.0;
            self.joints[ji].j_mot = 0.0; self.joints[ji].j_lim = 0.0;
            if self.joints[ji].jtype == 3 {
                let (ai, bi) = (self.joints[ji].a_idx, self.joints[ji].b_idx);
                if !self.bodies[ai].detached && !self.bodies[bi].detached {
                    let rel_a = wrap((self.bodies[bi].a - self.bodies[ai].a) - self.joints[ji].rest_angle);
                    let rel_w = self.bodies[bi].w - self.bodies[ai].w;
                    let lim = if self.joints[ji].max_torque > 0.0 { self.joints[ji].max_torque * 1.6 } else { 2500000.0 };
                    let tau = clamp(-self.joints[ji].k * rel_a - self.joints[ji].damp * rel_w, -lim, lim);
                    let inv_ia = self.bodies[ai].inv_i; let inv_ib = self.bodies[bi].inv_i;
                    self.bodies[ai].w -= tau * DT * inv_ia;
                    self.bodies[bi].w += tau * DT * inv_ib;
                }
            }
        }
        for b in &mut self.bodies { b.compute_bounds(); }

        let mut contacts: Vec<Contact> = Vec::with_capacity(64);
        let nb = self.bodies.len();
        for i in self.n_stage..nb {
            for s in 0..self.n_stage {
                if self.bodies[i].is_plank && self.bodies[s].is_fulcrum { continue; }
                detect_collision(&self.bodies[i], &self.bodies[s], i, s, &mut contacts);
            }
            for k in (i + 1)..nb {
                let a = &self.bodies[i]; let b = &self.bodies[k];
                if a.tree_id > 0 && a.tree_id == b.tree_id { continue; }
                if let Some(cj) = a.clamped_joint { if !self.joints[cj].broken && self.joints[cj].b_idx == k { continue; } }
                if let Some(cj) = b.clamped_joint { if !self.joints[cj].broken && self.joints[cj].b_idx == i { continue; } }
                detect_collision(a, b, i, k, &mut contacts);
            }
        }

        // Prep contacts
        for ct in &mut contacts {
            let a = &self.bodies[ct.a_idx]; let b = &self.bodies[ct.b_idx];
            let ra_x = ct.px - a.x; let ra_y = ct.py - a.y;
            let rb_x = ct.px - b.x; let rb_y = ct.py - b.y;
            let rvx = (b.vx - b.w * rb_y) - (a.vx - a.w * ra_y);
            let rvy = (b.vy + b.w * rb_x) - (a.vy + a.w * ra_x);
            let vn0 = rvx * ct.nx + rvy * ct.ny;
            let rn_a = ra_x * ct.ny - ra_y * ct.nx;
            let rn_b = rb_x * ct.ny - rb_y * ct.nx;
            let tx = -ct.ny; let ty = ct.nx;
            let rt_a = ra_x * ty - ra_y * tx;
            let rt_b = rb_x * ty - rb_y * tx;
            ct.ra_x = ra_x; ct.ra_y = ra_y; ct.rb_x = rb_x; ct.rb_y = rb_y;
            ct.k_n = a.inv_m + b.inv_m + rn_a * rn_a * a.inv_i + rn_b * rn_b * b.inv_i;
            ct.k_t = a.inv_m + b.inv_m + rt_a * rt_a * a.inv_i + rt_b * rt_b * b.inv_i;
            ct.mu = (a.mu * b.mu).sqrt();
            ct.bias = if vn0 < -65.0 { -a.e.min(b.e) * vn0 } else { 0.0 };
            ct.jn = 0.0; ct.jt = 0.0; ct.vn0 = vn0;
            if vn0 < -55.0 && a.side != b.side && ((!a.is_static && !b.is_static) || vn0 < -150.0) {
                if a.side >= 0 { self.bots[a.side as usize].hit_t = self.t; }
                if b.side >= 0 { self.bots[b.side as usize].hit_t = self.t; }
            }
        }

        // Sequential impulse velocity iterations
        for _ in 0..ITER {
            for ct in &mut contacts {
                if ct.k_n <= 1e-12 { continue; }
                let (ai, bi) = (ct.a_idx, ct.b_idx);
                let (rvx, rvy) = {
                    let a = &self.bodies[ai]; let b = &self.bodies[bi];
                    ((b.vx - b.w * ct.rb_y) - (a.vx - a.w * ct.ra_y),
                     (b.vy + b.w * ct.rb_x) - (a.vy + a.w * ct.ra_x))
                };
                let vn = rvx * ct.nx + rvy * ct.ny;
                let old_jn = ct.jn;
                ct.jn = (old_jn + (-vn + ct.bias) / ct.k_n).max(0.0);
                let djn = ct.jn - old_jn;
                if djn != 0.0 {
                    self.bodies[ai].apply_impulse(-djn * ct.nx, -djn * ct.ny, ct.ra_x, ct.ra_y);
                    self.bodies[bi].apply_impulse(djn * ct.nx, djn * ct.ny, ct.rb_x, ct.rb_y);
                }
                if ct.k_t <= 1e-12 { continue; }
                let (tx, ty) = (-ct.ny, ct.nx);
                let (rvx2, rvy2) = {
                    let a = &self.bodies[ai]; let b = &self.bodies[bi];
                    ((b.vx - b.w * ct.rb_y) - (a.vx - a.w * ct.ra_y),
                     (b.vy + b.w * ct.rb_x) - (a.vy + a.w * ct.ra_x))
                };
                let vt = rvx2 * tx + rvy2 * ty;
                let static_grip = if vt.abs() < 28.0 { 1.35 } else { 1.0 };
                let max_f = ct.mu * static_grip * ct.jn;
                let old_jt = ct.jt;
                ct.jt = clamp(old_jt - vt / ct.k_t, -max_f, max_f);
                let djt = ct.jt - old_jt;
                if djt != 0.0 {
                    self.bodies[ai].apply_impulse(-djt * tx, -djt * ty, ct.ra_x, ct.ra_y);
                    self.bodies[bi].apply_impulse(djt * tx, djt * ty, ct.rb_x, ct.rb_y);
                }
            }
            for ji in 0..self.joints.len() {
                if self.joints[ji].broken { continue; }
                solve_joint_vel(&mut self.joints[ji], &mut self.bodies);
            }
        }

        // Ground-contact sensors + localized impact heat
        for ct in &contacts {
            if ct.jn <= 0.0 { continue; }
            let (ai, bi) = (ct.a_idx, ct.b_idx);
            if self.bodies[ai].is_static || self.bodies[ai].is_plank {
                if !self.bodies[bi].is_static { self.bodies[bi].grounded = true; }
            }
            if self.bodies[bi].is_static || self.bodies[bi].is_plank {
                if !self.bodies[ai].is_static { self.bodies[ai].grounded = true; }
            }
            if self.bodies[ai].side == self.bodies[bi].side { continue; }
            let is_bot_clash = !self.coin_mode && !self.crate_mode && self.bodies[ai].side >= 0 && self.bodies[bi].side >= 0;
            let hard_clash = is_bot_clash && ct.vn0 < -110.0;
            let enemy_or_b = !self.bodies[ai].is_static && !self.bodies[bi].is_static && !self.bodies[ai].is_plank && !self.bodies[bi].is_plank;
            let hard_g = (self.bodies[ai].is_static || self.bodies[bi].is_static || self.bodies[ai].is_plank || self.bodies[bi].is_plank) && ct.vn0 < -310.0;
            if !enemy_or_b && !hard_g { continue; }
            if ct.jn > 55.0 {
                if !self.bodies[ai].is_static && !self.bodies[ai].is_plank {
                    self.bodies[ai].impact_heat = (self.bodies[ai].impact_heat + ct.jn / 750.0).min(1.0);
                    if hard_clash && ct.jn > self.bodies[ai].impact_peak { self.bodies[ai].impact_peak = ct.jn; }
                }
                if !self.bodies[bi].is_static && !self.bodies[bi].is_plank {
                    self.bodies[bi].impact_heat = (self.bodies[bi].impact_heat + ct.jn / 750.0).min(1.0);
                    if hard_clash && ct.jn > self.bodies[bi].impact_peak { self.bodies[bi].impact_peak = ct.jn; }
                }
                if hard_clash && ct.jn > 140.0 {
                    let sa = self.bodies[ai].side;
                    let sb = self.bodies[bi].side;
                    let spd_a = self.bodies[ai].vx.hypot(self.bodies[ai].vy);
                    let spd_b = self.bodies[bi].vx.hypot(self.bodies[bi].vy);
                    if spd_a >= spd_b { self.strike_imp[sa as usize] += ct.jn; }
                    else { self.strike_imp[sb as usize] += ct.jn; }
                }
            }
        }

        // Integrate positions
        for b in &mut self.bodies {
            if b.is_static { continue; }
            let sp = b.vx.hypot(b.vy);
            if sp > 620.0 { let s = 620.0 / sp; b.vx *= s; b.vy *= s; }
            b.w = clamp(b.w, -22.0, 22.0);
            b.x += b.vx * DT; b.y += b.vy * DT; b.a = wrap(b.a + b.w * DT);
        }

        // Direct positional projection
        for _ in 0..POS_ITER {
            for ct in &mut contacts {
                let corr = ((ct.depth - 0.35).max(0.0) * 0.28).min(2.2);
                if corr <= 0.0 { continue; }
                let (ai, bi) = (ct.a_idx, ct.b_idx);
                let inv_sum = self.bodies[ai].inv_m + self.bodies[bi].inv_m;
                if inv_sum <= 1e-12 { continue; }
                let s = corr / inv_sum;
                let ma = self.bodies[ai].inv_m; let mb = self.bodies[bi].inv_m;
                self.bodies[ai].x -= ct.nx * s * ma; self.bodies[ai].y -= ct.ny * s * ma;
                self.bodies[bi].x += ct.nx * s * mb; self.bodies[bi].y += ct.ny * s * mb;
                ct.depth = (ct.depth - corr).max(0.0);
            }
            for ji in 0..self.joints.len() {
                if self.joints[ji].broken { continue; }
                solve_joint_pos(&self.joints[ji], &mut self.bodies);
            }
        }

        // Joint wear & mechanical-fuse snapping
        if self.t > 0.8 {
            let mut snapped = false;
            for ji in 0..self.joints.len() {
                if self.joints[ji].broken { continue; }
                let (ai, bi, jtype, side) = (self.joints[ji].a_idx, self.joints[ji].b_idx, self.joints[ji].jtype, self.joints[ji].side);
                if jtype == 4 {
                    let (pax, pay) = self.bodies[ai].to_world(self.joints[ji].ax, self.joints[ji].ay);
                    let (pbx, pby) = self.bodies[bi].to_world(self.joints[ji].bx, self.joints[ji].by);
                    if (pbx - pax).hypot(pby - pay) > 16.0 {
                        self.joints[ji].broken = true;
                        self.bodies[ai].clamped_joint = None;
                        self.bodies[ai].regrab_cd = 0.35;
                        continue;
                    }
                }
                let local_heat = self.bodies[ai].impact_heat.max(self.bodies[bi].impact_heat);
                let local_peak = self.bodies[ai].impact_peak.max(self.bodies[bi].impact_peak);
                let net_f = self.joints[ji].sum_jx.hypot(self.joints[ji].sum_jy) / DT;
                let net_t = self.joints[ji].sum_jt.abs() / DT;
                let load = (net_f / self.joints[ji].break_f).max(net_t / self.joints[ji].break_t);
                let shocked = local_heat > 0.18 || (jtype == 4 && load > 1.5);
                self.joints[ji].stress = (self.joints[ji].stress * 0.92).max(if shocked { load.min(1.5) } else { load * 0.12 });
                let can_wear = shocked && (side < 0 || self.t - self.bots[side as usize].last_snap_t > 0.55);
                if can_wear {
                    let mut dw = 0.0_f64;
                    if load > 1.15 {
                        let boost = if local_peak > 260.0 { 1.5 } else { 1.0 };
                        dw += ((load - 1.15) * 7.0 * boost * DT).min(0.08);
                    }
                    if local_peak > 190.0 && jtype != 0 {
                        let str_scale = 240000.0 / self.joints[ji].break_f.max(80000.0);
                        dw += (((local_peak - 190.0) / 1400.0) * str_scale).min(0.16);
                    }
                    if dw > 0.0 {
                        self.joints[ji].wear = (self.joints[ji].wear + dw).min(1.0);
                    }
                }
                if self.joints[ji].wear >= 1.0 {
                    self.joints[ji].broken = true;
                    snapped = true;
                    if side >= 0 {
                        self.bots[side as usize].last_snap_t = self.t;
                        self.snaps_this_step[side as usize] += 1;
                        if side == 0 { self.total_snaps_a += 1; }
                    }
                    if jtype == 4 { self.bodies[ai].clamped_joint = None; }
                }
            }
            if snapped {
                self.update_detached(0);
                if !self.solo { self.update_detached(1); }
            }
        }
    }

    pub fn set_action(&mut self, side: usize, act: &[f32]) -> f64 {
        let sg = if side == 0 { 1.0 } else { -1.0 };
        let mjs = self.bots[side].motor_joints.clone();
        let mut jerk = 0.0_f64;
        let mut n_active = 0.0_f64;
        for (i, ji) in mjs.into_iter().enumerate() {
            let raw = clamp(act[i] as f64, -1.0, 1.0);
            let d = raw - self.bots[side].prev_act[i] as f64;
            jerk += d * d;
            n_active += 1.0;
            self.bots[side].prev_act[i] = raw as f32;
            if !self.joints[ji].broken {
                let target = if self.joints[ji].jtype == 2 { raw } else { sg * raw };
                if self.joints[ji].jtype == 5 {
                    self.joints[ji].target_input = target;
                } else {
                    self.joints[ji].input = target;
                }
            }
        }
        let nc = self.bots[side].clamp_bodies.len().min(MAX_CLAMPS);
        for c in 0..nc {
            let v = clamp(act[MAX_MOTORS + c] as f64, -1.0, 1.0) as f32;
            self.bots[side].prev_act[MAX_MOTORS + c] = v;
            self.bots[side].clamp_cmds[c] = v > 0.0;
        }
        if n_active > 0.0 { jerk / n_active } else { 0.0 }
    }

    // Native Rust port of the 7 hand-crafted starter scripts (for fast scripted sparring + live eval!)
    pub fn compute_script_act(&mut self, side: usize, sid: i32) -> [f32; ACT_DIM] {
        let mut act = [0.0_f32; ACT_DIM];
        let sg = if side == 0 { 1.0 } else { -1.0 };
        let me_c = &self.bodies[self.bots[side].core_idx];
        let foe_c = &self.bodies[self.bots[1 - side].core_idx];
        let (mx, my, ma, fx, fy) = (me_c.x, me_c.y, me_c.a, foe_c.x, foe_c.y);
        let [e0, e1] = self.stage_edges;
        let steer = |target_x: f64, margin: f64| -> f64 {
            if mx < e0 + margin { return if sg > 0.0 { 1.0 } else { -1.0 }; }
            if mx > e1 - margin { return if sg > 0.0 { -1.0 } else { 1.0 }; }
            let dx = target_x - mx;
            if dx.abs() < 18.0 { 0.0 } else { (if dx > 0.0 { 1.0 } else { -1.0 }) * sg }
        };
        let dist = (fx - mx).abs();
        let flipped = ma.abs() > 1.18;
        let t = self.t;

        match sid {
            0 => {
                // Starfish: 4 radial pistons p0..p3
                let w = steer(fx, 58.0);
                let want = if w == 0.0 { 1.0 } else { w };
                let dir = want * sg;
                let still = self.bots[side].still_t;
                for i in 0..4 {
                    if let Some(&ji) = self.bots[side].motor_joints.get(i) {
                        let p = &self.bodies[self.joints[ji].b_idx];
                        let dx = p.x - mx; let dy = p.y - my;
                        let v = if still > 1.5 {
                            if (t * 3.0).fract() < 0.45 { 1.0 } else { -1.0 }
                        } else if dy > -2.0 && dx * dir < 4.0 { 1.0 }
                        else if dx * dir > 8.0 && dy.abs() < 28.0 && dist < 95.0 { 1.0 }
                        else { -1.0 };
                        act[i] = v as f32;
                    }
                }
            }
            1 => {
                // Inchworm: motor 0=spine, 1=fin; clamp 0=footB, 1=footF
                let w = steer(fx, 54.0);
                let want = if w == 0.0 { 1.0 } else { w };
                let cyc = (t * 2.7).fract();
                let (mut spine, mut cb, mut cf) = (0.0, false, false);
                if want > 0.0 {
                    if cyc < 0.44 { cb = true; cf = false; spine = 1.0; }
                    else if cyc < 0.50 { cb = true; cf = true; spine = 0.0; }
                    else if cyc < 0.94 { cb = false; cf = true; spine = -1.0; }
                    else { cb = true; cf = true; spine = 0.0; }
                } else {
                    if cyc < 0.44 { cf = true; cb = false; spine = 1.0; }
                    else if cyc < 0.50 { cb = true; cf = true; spine = 0.0; }
                    else if cyc < 0.94 { cf = false; cb = true; spine = -1.0; }
                    else { cb = true; cf = true; spine = 0.0; }
                }
                let holding_f = self.bots[side].clamp_bodies.get(1).map_or(false, |&ci| {
                    self.bodies[ci].clamped_joint.map_or(false, |cj| {
                        !self.joints[cj].broken && !self.bodies[self.joints[cj].b_idx].is_static && !self.bodies[self.joints[cj].b_idx].is_plank
                    })
                });
                if holding_f { cb = true; cf = cyc < 0.55; spine = if cyc < 0.65 { 1.0 } else { -1.0 }; }
                let fin = if flipped { if (t * 7.0).sin() > 0.0 { 1.0 } else { -1.0 } }
                    else if dist < 120.0 { if cyc < 0.45 { 1.0 } else { -0.7 } } else { -0.35 };
                act[0] = spine as f32; act[1] = fin as f32;
                act[MAX_MOTORS] = if cb { 1.0 } else { -1.0 };
                act[MAX_MOTORS + 1] = if cf { 1.0 } else { -1.0 };
            }
            2 => {
                // Hopper: motor 0=pogo, 1=horn
                let w = steer(fx, 66.0);
                let want = if w == 0.0 { 1.0 } else { w };
                let cyc = (t * 1.9).fract();
                let mut pogo = if cyc < 0.36 { 1.0 } else { -0.95 };
                let mut horn = if dist < 130.0 { if cyc < 0.45 { 1.0 } else { -0.8 } } else { -0.45 };
                if ma.abs() > 1.05 {
                    horn = if (t * 7.5).sin() > 0.0 { 1.0 } else { -1.0 };
                    pogo = if (t * 7.5).cos() > 0.0 { 1.0 } else { -1.0 };
                } else if want < 0.0 {
                    horn = if cyc < 0.45 { 1.0 } else { -0.95 };
                    pogo = -0.9;
                }
                act[0] = pogo as f32; act[1] = horn as f32;
            }
            3 => {
                // Crab: motors 0..3=legs, 4=upper, 5=fore; clamp 0=claw
                let mut want = steer(fx - sg * 56.0, 56.0);
                let holding = self.bots[side].clamp_bodies.get(0).map_or(false, |&ci| {
                    self.bodies[ci].clamped_joint.map_or(false, |cj| {
                        !self.joints[cj].broken && !self.bodies[self.joints[cj].b_idx].is_static && !self.bodies[self.joints[cj].b_idx].is_plank
                    })
                });
                let (up, fr, grab);
                if flipped {
                    up = if (t * 6.0).sin() > 0.0 { 1.0 } else { -1.0 }; fr = -up; grab = false; want = 1.0;
                } else if holding {
                    self.bots[side].script_mem[0] += 1.0;
                    up = -1.0; fr = -0.8;
                    want = if (mx - e0) < (e1 - mx) { -sg } else { sg };
                    if self.bots[side].script_mem[0] > 28.0 { grab = false; self.bots[side].script_mem[0] = 0.0; } else { grab = true; }
                } else {
                    self.bots[side].script_mem[0] = 0.0;
                    let ua = self.bots[side].motor_joints.get(4).map_or(0.0, |&ji| {
                        let j = &self.joints[ji];
                        sg * wrap((self.bodies[j.b_idx].a - self.bodies[j.a_idx].a) - j.ref_angle)
                    });
                    let fa = self.bots[side].motor_joints.get(5).map_or(0.0, |&ji| {
                        let j = &self.joints[ji];
                        sg * wrap((self.bodies[j.b_idx].a - self.bodies[j.a_idx].a) - j.ref_angle)
                    });
                    up = if ua < 0.25 { 0.6 } else { -0.35 };
                    fr = if fa > -0.1 { -0.45 } else { 0.35 };
                    grab = dist < 135.0;
                }
                for i in 0..4 { act[i] = want as f32; }
                act[4] = up as f32; act[5] = fr as f32;
                act[MAX_MOTORS] = if grab { 1.0 } else { -1.0 };
            }
            4 => {
                // Hammerhead: motors 0..3=legs, 4=arm
                let want = steer(fx - sg * 68.0, 56.0);
                let mut swing = 0.0;
                if let Some(&ji) = self.bots[side].motor_joints.get(4) {
                    if !self.joints[ji].broken {
                        if flipped { swing = if (t * 6.5).sin() > 0.0 { 1.0 } else { -1.0 }; }
                        else {
                            let j = &self.joints[ji];
                            let rel = sg * wrap((self.bodies[j.b_idx].a - self.bodies[j.a_idx].a) - j.ref_angle);
                            if dist < 145.0 {
                                if self.bots[side].script_mem[0] == 0.0 && rel < -0.05 { self.bots[side].script_mem[0] = 1.0; }
                                if self.bots[side].script_mem[0] > 0.0 && rel > 1.35 { self.bots[side].script_mem[0] = 0.0; }
                                swing = if self.bots[side].script_mem[0] > 0.0 { 1.0 } else { -0.8 };
                            } else {
                                self.bots[side].script_mem[0] = 0.0;
                                swing = if rel > -0.05 { -0.55 } else { 0.0 };
                            }
                        }
                    }
                }
                for i in 0..4 { act[i] = want as f32; }
                act[4] = swing as f32;
            }
            5 => {
                // Flipfrog: motor 0=kick, 1=lifter
                let dx = (fx - mx) * sg;
                let want = steer(fx - sg * 24.0, 56.0);
                let cyc = (t * 2.1).fract();
                let mut kick = if want >= 0.0 { if cyc < 0.42 { 1.0 } else { -0.95 } } else { -0.8 };
                let mut lift = -0.7;
                if flipped {
                    lift = if cyc < 0.5 { 1.0 } else { -1.0 };
                    kick = if cyc < 0.5 { -1.0 } else { 1.0 };
                } else if dx > -10.0 && dx < 102.0 && (fy - my).abs() < 82.0 {
                    self.bots[side].script_mem[0] += 1.0;
                    lift = if (self.bots[side].script_mem[0] as i32 % 16) < 8 { 1.0 } else { -1.0 };
                } else {
                    self.bots[side].script_mem[0] = 0.0;
                }
                act[0] = kick as f32; act[1] = lift as f32;
            }
            _ => {
                // Scorpion: motors 0..3=legs, 4=tail; clamp 0=cup
                let holding = self.bots[side].clamp_bodies.get(0).map_or(false, |&ci| {
                    self.bodies[ci].clamped_joint.map_or(false, |cj| {
                        !self.joints[cj].broken && !self.bodies[self.joints[cj].b_idx].is_static && !self.bodies[self.joints[cj].b_idx].is_plank
                    })
                });
                let rel = self.bots[side].motor_joints.get(4).map_or(0.0, |&ji| {
                    let j = &self.joints[ji];
                    sg * wrap((self.bodies[j.b_idx].a - self.bodies[j.a_idx].a) - j.ref_angle)
                });
                let want = if holding { 0.0 } else { steer(fx - sg * 68.0, 56.0) };
                let (motor, mut grab) = (if holding {
                    if t < 0.45 { -0.25 } else { 1.0 }
                } else {
                    if self.bots[side].script_mem[0] == 0.0 && rel < 0.05 { self.bots[side].script_mem[0] = 1.0; }
                    if self.bots[side].script_mem[0] > 0.0 && rel > 1.35 { self.bots[side].script_mem[0] = 0.0; }
                    if dist < 145.0 { if self.bots[side].script_mem[0] > 0.0 { 1.0 } else { -0.8 } } else { -0.4 }
                }, holding);
                if holding && t >= 0.45 && rel > 1.02 { grab = false; }
                for i in 0..4 { act[i] = want as f32; }
                act[4] = motor as f32;
                act[MAX_MOTORS] = if grab { 1.0 } else { -1.0 };
            }
        }
        act
    }

    pub fn step_frame(&mut self) {
        if self.done { return; }
        self.snaps_this_step = [0, 0];
        self.strike_imp = [0.0, 0.0];
        self.coins_this_step = 0;
        self.coin_speed_bonus = 0.0;
        self.tick += 1;
        let dt_frame = 1.0 / HZ;
        self.t = self.tick as f64 * dt_frame;
        if !self.solo && self.t > self.flood_at { self.goo_y -= 8.5 * dt_frame; }
        for j in &mut self.joints {
            if !j.broken && j.jtype == 5 {
                j.input += 0.26 * (j.target_input - j.input);
            }
        }
        self.update_clamps();
        for _ in 0..SUBSTEPS { self.step_sub(); }
        for b in &mut self.bodies {
            if b.detached && b.y > H + 120.0 { b.vx = 0.0; b.vy = 0.0; b.w = 0.0; }
        }
        let n_bots = if self.solo { 1 } else { 2 };
        for side in 0..n_bots {
            if !self.bots[side].alive { continue; }
            let ci = self.bots[side].core_idx;
            let (cx, cy) = (self.bodies[ci].x, self.bodies[ci].y);
            if cy > self.goo_y || cx < -40.0 || cx > W + 40.0 || cy > H + 40.0 {
                self.bots[side].alive = false;
                self.bots[side].ring_out = true;
                continue;
            }
            if (cx - self.bots[side].anchor_x).hypot(cy - self.bots[side].anchor_y) > 18.0 {
                self.bots[side].anchor_x = cx;
                self.bots[side].anchor_y = cy;
                self.bots[side].still_t = 0.0;
            } else {
                self.bots[side].still_t += dt_frame;
            }
            if !self.coin_mode && !self.crate_mode && self.bots[side].still_t >= 8.0 {
                self.bots[side].alive = false;
            }
        }
        if self.coin_mode || self.crate_mode {
            if self.bots[0].alive {
                let ci = self.bots[0].core_idx;
                let (cx, cy, ca) = (self.bodies[ci].x, self.bodies[ci].y, self.bodies[ci].a);
                self.total_ticks += 1;
                if ca.abs() < 0.65 { self.upright_ticks += 1; }
                if self.tier == 2 && cx >= 315.0 && cx <= 485.0 && cy <= 285.0 {
                    self.reached_top_step = true;
                }
                if self.coin_mode {
                    let mut hit = (cx - self.coin_x).hypot(cy - self.coin_y) < 42.0;
                    if !hit {
                        for &bi in self.bots[0].body_indices.iter().skip(1) {
                            let p = &self.bodies[bi];
                            if !p.detached && (p.x - self.coin_x).hypot(p.y - self.coin_y) < 28.0 {
                                hit = true; break;
                            }
                        }
                    }
                    if hit {
                        let elapsed = (self.t - self.coin_spawn_t).max(0.0);
                        self.coin_speed_bonus += clamp(1.0 - elapsed / 5.0, 0.0, 1.0);
                        self.coins += 1;
                        self.coins_this_step += 1;
                        self.spawn_next_coin();
                    }
                } else {
                    // Stage 2a Crate Push: check if the Sumo Crate fell into the goo!
                    let cri = self.bots[1].core_idx;
                    let (crx, cry) = (self.bodies[cri].x, self.bodies[cri].y);
                    if cry > self.goo_y || crx < -40.0 || crx > W + 40.0 || cry > H + 40.0 {
                        let elapsed = (self.t - self.coin_spawn_t).max(0.0);
                        self.coin_speed_bonus += clamp(1.0 - elapsed / 8.0, 0.0, 1.0);
                        self.coins += 1;
                        self.coins_this_step += 1;
                        self.spawn_next_crate();
                    }
                }
            }
            if !self.bots[0].alive || self.t >= self.max_t {
                self.done = true;
                self.winner = if self.bots[0].alive { self.coins } else { -1 };
            }
            return;
        }
        if self.solo {
            if !self.bots[0].alive || self.t >= self.max_t {
                self.done = true;
                self.winner = if self.bots[0].alive { 0 } else { -1 };
            }
        } else if !self.bots[0].alive || !self.bots[1].alive {
            self.done = true;
            self.winner = if self.bots[0].alive { 0 } else if self.bots[1].alive { 1 } else { -1 };
        } else if self.t >= self.max_t {
            let ma = self.intact_frac(0);
            let mb = self.intact_frac(1);
            let d = ma - mb;
            self.done = true;
            self.winner = if d.abs() < 0.04 { -1 } else if d > 0.0 { 0 } else { 1 };
        }
    }

    pub fn intact_frac(&self, side: usize) -> f64 {
        let m: f64 = self.bots[side].body_indices.iter()
            .filter(|&&bi| !self.bodies[bi].detached)
            .map(|&bi| self.bodies[bi].m).sum();
        m / self.bots[side].init_mass
    }

    fn limb_grounded(&self, side: usize, b_idx: usize) -> f32 {
        if self.bodies[b_idx].grounded { return 1.0; }
        for &ji in &self.bots[side].joint_indices {
            let ch = &self.joints[ji];
            if !ch.broken && ch.a_idx == b_idx && ch.jtype == 0 && self.bodies[ch.b_idx].grounded {
                return 1.0;
            }
        }
        0.0
    }

    fn surface_y_at(&self, x: f64) -> f64 {
        let mut best = H + 60.0;
        for b in &self.bodies {
            if (b.is_static || b.is_plank) && x >= b.min_x && x <= b.max_x {
                let dy = b.a.tan() * (x - b.x);
                let top_y = b.y + dy - b.hh / b.a.cos().max(0.5);
                if top_y < best { best = top_y; }
            }
        }
        best
    }

    pub fn write_obs(&self, side: usize, out: &mut [f32]) {
        for v in out.iter_mut().take(OBS_DIM) { *v = 0.0; }
        let sg = if side == 0 { 1.0 } else { -1.0 };
        let me = &self.bots[side];
        let foe = &self.bots[1 - side];
        let c = &self.bodies[me.core_idx];
        let fc = &self.bodies[foe.core_idx];
        let intact = self.intact_frac(side);
        let [e0, e1] = self.stage_edges;
        let edge_back = if sg > 0.0 { c.x - e0 } else { e1 - c.x };
        let edge_front = if sg > 0.0 { e1 - c.x } else { c.x - e0 };

        let mut k = 0;
        out[k] = (((c.x - W * 0.5) / (W * 0.5)) * sg) as f32; k += 1;
        out[k] = ((c.y - 280.0) / 160.0) as f32; k += 1;
        out[k] = ((c.vx * sg) / 300.0) as f32; k += 1;
        out[k] = (c.vy / 300.0) as f32; k += 1;
        out[k] = (c.a * sg).sin() as f32; k += 1;
        out[k] = c.a.cos() as f32; k += 1;
        out[k] = ((c.w * sg) / 12.0) as f32; k += 1;
        out[k] = (me.still_t / 8.0) as f32; k += 1;
        out[k] = intact as f32; k += 1;
        out[k] = (self.t / self.max_t) as f32; k += 1;
        out[k] = clamp(edge_back / 300.0, -1.0, 2.0) as f32; k += 1;
        out[k] = clamp(edge_front / 300.0, -1.0, 2.0) as f32; k += 1;
        out[k] = clamp((self.goo_y - c.y) / 200.0, -1.0, 2.0) as f32; k += 1;
        out[k] = (self.tier as f64 / 6.0) as f32; k += 1;
        out[k] = if !self.solo { 1.0 } else if self.crate_mode { 0.5 } else { 0.0 }; k += 1;

        const PROBES: [f64; 7] = [-120.0, -70.0, -30.0, 0.0, 30.0, 70.0, 120.0];
        for &off in &PROBES {
            let sy = self.surface_y_at(c.x + sg * off);
            out[k] = if sy > H { 1.5 } else { clamp((sy - c.y) / 120.0, -1.5, 1.5) as f32 };
            k += 1;
        }
        // 22..32: UNIFIED target senses across Stage 1 (Coin), Stage 2a (Crate), and Stage 2b (1v1 Rival)!
        // Exact same [dx, dy, dist, dir_x] in 22..25 and zero-at-rest [vx, vy, sin_a, 1-cos_a, 1-intact, edge] in 26..31!
        if !self.solo || self.crate_mode {
            let f_intact = if self.crate_mode { 1.0 } else { self.intact_frac(1 - side) };
            let f_edge = (fc.x - e0).min(e1 - fc.x);
            let tdx = (fc.x - c.x) * sg;
            let tdy = fc.y - c.y;
            let tdist = tdx.hypot(tdy);
            out[k] = clamp(tdx / 300.0, -2.5, 2.5) as f32; k += 1;
            out[k] = clamp(tdy / 160.0, -2.0, 2.0) as f32; k += 1;
            out[k] = clamp(tdist / 300.0, 0.0, 3.0) as f32; k += 1;
            out[k] = (if tdx > 8.0 { 1.0 } else if tdx < -8.0 { -1.0 } else { tdx / 8.0 }) as f32; k += 1;
            out[k] = ((fc.vx * sg) / 300.0) as f32; k += 1;
            out[k] = (fc.vy / 300.0) as f32; k += 1;
            out[k] = (fc.a * sg).sin() as f32; k += 1;
            out[k] = (1.0 - fc.a.cos()) as f32; k += 1;
            out[k] = (1.0 - f_intact) as f32; k += 1;
            out[k] = clamp(f_edge / 300.0, -1.0, 2.0) as f32; k += 1;
        } else if self.coin_mode {
            let cdx = (self.coin_x - c.x) * sg;
            let cdy = self.coin_y - c.y;
            let cdist = cdx.hypot(cdy);
            let c_edge = (self.coin_x - e0).min(e1 - self.coin_x);
            out[k] = clamp(cdx / 300.0, -2.5, 2.5) as f32; k += 1;
            out[k] = clamp(cdy / 160.0, -2.0, 2.0) as f32; k += 1;
            out[k] = clamp(cdist / 300.0, 0.0, 3.0) as f32; k += 1;
            out[k] = (if cdx > 8.0 { 1.0 } else if cdx < -8.0 { -1.0 } else { cdx / 8.0 }) as f32; k += 1;
            k += 5; // vx, vy, sin_a, 1-cos_a, 1-intact are all 0 for upright stationary coin
            out[k] = clamp(c_edge / 300.0, -1.0, 2.0) as f32; k += 1;
        } else {
            k += 10;
        }

        let mut best_b: Option<&Body> = None;
        let mut best_d = 1e9_f64;
        for b in &self.bodies {
            if b.is_boulder || b.detached {
                let d = (b.x - c.x).hypot(b.y - c.y);
                if d < best_d { best_d = d; best_b = Some(b); }
            }
        }
        if let Some(bb) = best_b {
            out[k] = clamp(((bb.x - c.x) * sg) / 300.0, -2.0, 2.0) as f32; k += 1;
            out[k] = clamp((bb.y - c.y) / 160.0, -2.0, 2.0) as f32; k += 1;
            out[k] = ((bb.vx * sg) / 300.0) as f32; k += 1;
            out[k] = 1.0; k += 1;
        } else {
            k += 4;
        }

        for i in 0..MAX_MOTORS {
            if let Some(&ji) = me.motor_joints.get(i) {
                let j = &self.joints[ji];
                let a = &self.bodies[j.a_idx]; let b = &self.bodies[j.b_idx];
                out[k] = 1.0; k += 1;
                out[k] = if j.jtype == 1 { 0.25 } else if j.jtype == 2 { 0.50 } else if j.jtype == 3 { 0.75 } else { 1.0 }; k += 1;
                if j.jtype == 2 {
                    let (sa, ca) = a.a.sin_cos();
                    let ux = j.axis_x * ca - j.axis_y * sa;
                    let uy = j.axis_x * sa + j.axis_y * ca;
                    let ax_pos = (b.x - a.x) * ux + (b.y - a.y) * uy;
                    let vu = (b.vx - a.vx) * ux + (b.vy - a.vy) * uy;
                    out[k] = clamp(ax_pos / 50.0, -2.0, 2.0) as f32; k += 1;
                    out[k] = clamp(vu / 150.0, -2.0, 2.0) as f32; k += 1;
                } else {
                    out[k] = ((wrap((b.a - a.a) - j.ref_angle) * sg) / PI) as f32; k += 1;
                    out[k] = (((b.w - a.w) * sg) / 12.0) as f32; k += 1;
                }
                out[k] = j.wear as f32; k += 1;
                out[k] = if j.broken { -1.0 } else { self.limb_grounded(side, j.b_idx) }; k += 1;
                out[k] = clamp(((b.x - c.x) * sg) / 100.0, -2.0, 2.0) as f32; k += 1;
                out[k] = clamp((b.y - c.y) / 100.0, -2.0, 2.0) as f32; k += 1;
            } else {
                k += 8;
            }
        }

        for i in 0..MAX_CLAMPS {
            if let Some(&ci) = me.clamp_bodies.get(i) {
                let cl = &self.bodies[ci];
                if !cl.detached {
                    let held = cl.clamped_joint.and_then(|cj| if !self.joints[cj].broken { Some(&self.bodies[self.joints[cj].b_idx]) } else { None });
                    let held_terr = held.map_or(false, |h| h.is_static || h.is_plank);
                    out[k] = 1.0; k += 1;
                    out[k] = if held_terr { 1.0 } else { 0.0 }; k += 1;
                    out[k] = if held.is_some() && !held_terr { 1.0 } else { 0.0 }; k += 1;
                    out[k] = clamp(((cl.x - c.x) * sg) / 100.0, -2.0, 2.0) as f32; k += 1;
                } else { k += 4; }
            } else { k += 4; }
        }

        // 148..154: 3-frequency internal rhythm clock
        const RHYTHM: [f64; 3] = [0.75, 1.5, 2.8];
        for &hz in &RHYTHM {
            let ph = TAU * hz * self.t;
            out[k] = ph.sin() as f32; k += 1;
            out[k] = ph.cos() as f32; k += 1;
        }

        // 154..170: Previous action feedback
        for i in 0..ACT_DIM {
            out[k] = me.prev_act[i]; k += 1;
        }

        // 170..200: Enemy 6 closest intact non-Core limbs
        if !self.solo {
            let mut limbs: Vec<(f64, usize, usize)> = Vec::with_capacity(foe.body_indices.len());
            for (ord, &bi) in foe.body_indices.iter().enumerate().skip(1) {
                let p = &self.bodies[bi];
                if p.detached { continue; }
                let d2 = (p.x - c.x) * (p.x - c.x) + (p.y - c.y) * (p.y - c.y);
                limbs.push((d2, ord, bi));
            }
            limbs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            for i in 0..6 {
                if let Some(&(_, _, bi)) = limbs.get(i) {
                    let p = &self.bodies[bi];
                    out[k] = clamp(((p.x - c.x) * sg) / 200.0, -2.5, 2.5) as f32; k += 1;
                    out[k] = clamp((p.y - c.y) / 140.0, -2.0, 2.0) as f32; k += 1;
                    out[k] = clamp((p.vx * sg) / 300.0, -2.5, 2.5) as f32; k += 1;
                    out[k] = clamp(p.vy / 300.0, -2.5, 2.5) as f32; k += 1;
                    out[k] = if p.is_clamp { 0.5 } else if p.mat == 1 { 1.0 } else if p.mat == 2 { -0.5 } else { 0.2 }; k += 1;
                } else {
                    k += 5;
                }
            }
        }
    }
}

// ----- Collision Detection (Circle-Circle, Circle-Poly, Clipped SAT Poly-Poly) -----
fn detect_collision(a: &Body, b: &Body, ai: usize, bi: usize, out: &mut Vec<Contact>) {
    if a.max_x < b.min_x || b.max_x < a.min_x || a.max_y < b.min_y || b.max_y < a.min_y { return; }
    match (a.is_circle, b.is_circle) {
        (true, true) => {
            let dx = b.x - a.x; let dy = b.y - a.y; let rsum = a.r + b.r;
            let d2 = dx * dx + dy * dy;
            if d2 >= rsum * rsum { return; }
            let d = d2.sqrt();
            let (nx, ny) = if d > 1e-6 { (dx / d, dy / d) } else { (1.0, 0.0) };
            out.push(make_ct(ai, bi, nx, ny, rsum - d, a.x + nx * a.r, a.y + ny * a.r));
        }
        (true, false) => collide_circle_poly(a, b, ai, bi, false, out),
        (false, true) => collide_circle_poly(b, a, ai, bi, true, out),
        (false, false) => collide_poly_poly(a, b, ai, bi, out),
    }
}

#[inline]
fn make_ct(a_idx: usize, b_idx: usize, nx: f64, ny: f64, depth: f64, px: f64, py: f64) -> Contact {
    Contact { a_idx, b_idx, nx, ny, depth, px, py, ra_x: 0.0, ra_y: 0.0, rb_x: 0.0, rb_y: 0.0, k_n: 0.0, k_t: 0.0, mu: 0.0, bias: 0.0, jn: 0.0, jt: 0.0, vn0: 0.0 }
}

fn collide_circle_poly(c: &Body, p: &Body, ai: usize, bi: usize, flip: bool, out: &mut Vec<Contact>) {
    let mut best_dist = -1e9_f64;
    let mut best_nx = 0.0; let mut best_ny = 0.0; let mut inside = true;
    let mut min_d2 = 1e18_f64; let mut cpx = 0.0; let mut cpy = 0.0;
    for i in 0..p.nv {
        let va = p.wv[i]; let vb = p.wv[(i + 1) % p.nv];
        let ex = vb[0] - va[0]; let ey = vb[1] - va[1];
        let len = ex.hypot(ey).max(1e-9);
        let nx = ey / len; let ny = -ex / len;
        let dist = (c.x - va[0]) * nx + (c.y - va[1]) * ny;
        if dist > c.r { return; }
        if dist > 0.0 { inside = false; }
        if dist > best_dist { best_dist = dist; best_nx = nx; best_ny = ny; }
        let t = clamp(((c.x - va[0]) * ex + (c.y - va[1]) * ey) / (len * len), 0.0, 1.0);
        let qx = va[0] + ex * t; let qy = va[1] + ey * t;
        let d2 = (c.x - qx) * (c.x - qx) + (c.y - qy) * (c.y - qy);
        if d2 < min_d2 { min_d2 = d2; cpx = qx; cpy = qy; }
    }
    let (mut nx, mut ny, depth, px, py) = if inside {
        let nx = -best_nx; let ny = -best_ny;
        (nx, ny, c.r - best_dist, c.x + nx * c.r, c.y + ny * c.r)
    } else {
        let d = min_d2.sqrt();
        if d >= c.r { return; }
        let (nx, ny) = if d > 1e-6 { ((cpx - c.x) / d, (cpy - c.y) / d) } else { (-best_nx, -best_ny) };
        (nx, ny, c.r - d, cpx, cpy)
    };
    if flip { nx = -nx; ny = -ny; }
    out.push(make_ct(ai, bi, nx, ny, depth, px, py));
}

#[inline]
fn project(vs: &[[f64; 2]; 4], n: usize, ax: f64, ay: f64) -> (f64, f64) {
    let mut lo = 1e18_f64; let mut hi = -1e18_f64;
    for i in 0..n {
        let p = vs[i][0] * ax + vs[i][1] * ay;
        if p < lo { lo = p; } if p > hi { hi = p; }
    }
    (lo, hi)
}

fn clip_seg(pts: &[[f64; 2]; 2], len: usize, nx: f64, ny: f64, off: f64) -> ([[f64; 2]; 2], usize) {
    if len < 2 { return (*pts, len); }
    let mut out = [[0.0; 2]; 2]; let mut n = 0;
    let d0 = pts[0][0] * nx + pts[0][1] * ny - off;
    let d1 = pts[1][0] * nx + pts[1][1] * ny - off;
    if d0 <= 0.0 { out[n] = pts[0]; n += 1; }
    if d1 <= 0.0 && n < 2 { out[n] = pts[1]; n += 1; }
    if ((d0 < 0.0 && d1 > 0.0) || (d0 > 0.0 && d1 < 0.0)) && n < 2 {
        let t = d0 / (d0 - d1);
        out[n] = [pts[0][0] + t * (pts[1][0] - pts[0][0]), pts[0][1] + t * (pts[1][1] - pts[0][1])];
        n += 1;
    }
    (out, n)
}

fn collide_poly_poly(a: &Body, b: &Body, ai: usize, bi: usize, out: &mut Vec<Contact>) {
    let mut min_ov = 1e18_f64;
    let mut best_nx = 0.0; let mut best_ny = 0.0; let mut ref_is_a = true;
    for i in 0..a.nv {
        let p1 = a.wv[i]; let p2 = a.wv[(i + 1) % a.nv];
        let ex = p2[0] - p1[0]; let ey = p2[1] - p1[1]; let l = ex.hypot(ey).max(1e-9);
        let ax = ey / l; let ay = -ex / l;
        let (a0, a1) = project(&a.wv, a.nv, ax, ay);
        let (b0, b1) = project(&b.wv, b.nv, ax, ay);
        let ov = a1.min(b1) - a0.max(b0);
        if ov <= 0.0 { return; }
        if ov < min_ov { min_ov = ov; best_nx = ax; best_ny = ay; ref_is_a = true; }
    }
    for i in 0..b.nv {
        let p1 = b.wv[i]; let p2 = b.wv[(i + 1) % b.nv];
        let ex = p2[0] - p1[0]; let ey = p2[1] - p1[1]; let l = ex.hypot(ey).max(1e-9);
        let ax = ey / l; let ay = -ex / l;
        let (a0, a1) = project(&a.wv, a.nv, ax, ay);
        let (b0, b1) = project(&b.wv, b.nv, ax, ay);
        let ov = a1.min(b1) - a0.max(b0);
        if ov <= 0.0 { return; }
        if ov < min_ov { min_ov = ov; best_nx = ax; best_ny = ay; ref_is_a = false; }
    }
    let (mut nx, mut ny) = (best_nx, best_ny);
    if (b.x - a.x) * nx + (b.y - a.y) * ny < 0.0 { nx = -nx; ny = -ny; }
    let (ref_v, ref_n, inc_v, inc_n, rnx, rny) = if ref_is_a {
        (&a.wv, a.nv, &b.wv, b.nv, nx, ny)
    } else {
        (&b.wv, b.nv, &a.wv, a.nv, -nx, -ny)
    };
    let mut ref_idx = 0; let mut max_dot = -1e9_f64;
    for i in 0..ref_n {
        let p1 = ref_v[i]; let p2 = ref_v[(i + 1) % ref_n];
        let ex = p2[0] - p1[0]; let ey = p2[1] - p1[1]; let l = ex.hypot(ey).max(1e-9);
        let dot = (ey / l) * rnx + (-ex / l) * rny;
        if dot > max_dot { max_dot = dot; ref_idx = i; }
    }
    let r1 = ref_v[ref_idx]; let r2 = ref_v[(ref_idx + 1) % ref_n];
    let rlen = (r2[0] - r1[0]).hypot(r2[1] - r1[1]).max(1e-9);
    let rx = (r2[0] - r1[0]) / rlen; let ry = (r2[1] - r1[1]) / rlen;

    let mut inc_idx = 0; let mut min_dot = 1e9_f64;
    for i in 0..inc_n {
        let q1 = inc_v[i]; let q2 = inc_v[(i + 1) % inc_n];
        let qx = q2[0] - q1[0]; let qy = q2[1] - q1[1]; let ql = qx.hypot(qy).max(1e-9);
        let dot = (qy / ql) * rnx + (-qx / ql) * rny;
        if dot < min_dot { min_dot = dot; inc_idx = i; }
    }
    let seg0 = [inc_v[inc_idx], inc_v[(inc_idx + 1) % inc_n]];
    let side1 = r1[0] * rx + r1[1] * ry;
    let side2 = r2[0] * rx + r2[1] * ry;
    let (seg1, n1) = clip_seg(&seg0, 2, -rx, -ry, -side1);
    let (seg2, n2) = clip_seg(&seg1, n1, rx, ry, side2);
    if n2 == 0 { return; }

    let ref_off = r1[0] * rnx + r1[1] * rny;
    let mut pushed = 0;
    for i in 0..n2 {
        let p = seg2[i];
        let sep = (p[0] * rnx + p[1] * rny) - ref_off;
        if sep <= 0.35 {
            out.push(make_ct(ai, bi, nx, ny, (-sep).max(0.01), p[0], p[1]));
            pushed += 1;
        }
    }
    if pushed == 0 {
        let m = if n2 == 2 { [(seg2[0][0] + seg2[1][0]) * 0.5, (seg2[0][1] + seg2[1][1]) * 0.5] } else { seg2[0] };
        out.push(make_ct(ai, bi, nx, ny, min_ov, m[0], m[1]));
    }
}

// ----- Joint Velocity & Position Solvers -----
fn solve_joint_vel(j: &mut Joint, bodies: &mut [Body]) {
    let (ai, bi) = (j.a_idx, j.b_idx);
    let (pax, pay) = bodies[ai].to_world(j.ax, j.ay);
    let (pbx, pby) = bodies[bi].to_world(j.bx, j.by);
    let ra_x = pax - bodies[ai].x; let ra_y = pay - bodies[ai].y;
    let rb_x = pbx - bodies[bi].x; let rb_y = pby - bodies[bi].y;
    let (inv_ma, inv_ia, aa, det_a) = (bodies[ai].inv_m, bodies[ai].inv_i, bodies[ai].a, bodies[ai].detached);
    let (inv_mb, inv_ib, ab, det_b) = (bodies[bi].inv_m, bodies[bi].inv_i, bodies[bi].a, bodies[bi].detached);

    if j.jtype == 2 {
        let (sa, ca) = aa.sin_cos();
        let ux = j.axis_x * ca - j.axis_y * sa; let uy = j.axis_x * sa + j.axis_y * ca;
        let px = -uy; let py = ux;
        let dx = pbx - pax; let dy = pby - pay;
        let ax_pos = dx * ux + dy * uy;
        let rp_a = ra_x * py - ra_y * px; let rp_b = rb_x * py - rb_y * px;
        let k_p = inv_ma + inv_mb + rp_a * rp_a * inv_ia + rp_b * rp_b * inv_ib;
        if k_p > 1e-12 {
            let rvx = (bodies[bi].vx - bodies[bi].w * rb_y) - (bodies[ai].vx - bodies[ai].w * ra_y);
            let rvy = (bodies[bi].vy + bodies[bi].w * rb_x) - (bodies[ai].vy + bodies[ai].w * ra_x);
            let vp = rvx * px + rvy * py;
            let bias = clamp(0.06 * (dx * px + dy * py) / DT, -25.0, 25.0);
            let jp = -(vp + bias) / k_p;
            bodies[ai].apply_impulse(-jp * px, -jp * py, ra_x, ra_y);
            bodies[bi].apply_impulse(jp * px, jp * py, rb_x, rb_y);
            j.sum_jx += jp * px; j.sum_jy += jp * py;
        }
        let ru_a = ra_x * uy - ra_y * ux; let ru_b = rb_x * uy - rb_y * ux;
        let k_u = inv_ma + inv_mb + ru_a * ru_a * inv_ia + ru_b * ru_b * inv_ib;
        if k_u > 1e-12 {
            let u = clamp(j.input, -1.0, 1.0);
            if u != 0.0 && !det_a && !det_b {
                let rvx = (bodies[bi].vx - bodies[bi].w * rb_y) - (bodies[ai].vx - bodies[ai].w * ra_y);
                let rvy = (bodies[bi].vy + bodies[bi].w * rb_x) - (bodies[ai].vy + bodies[ai].w * ra_x);
                let vu = rvx * ux + rvy * uy;
                let max_imp = u.abs() * j.max_force * DT;
                let old = j.j_mot;
                j.j_mot = clamp(old + (u * j.max_speed - vu) / k_u, -max_imp, max_imp);
                let djm = j.j_mot - old;
                bodies[ai].apply_impulse(-djm * ux, -djm * uy, ra_x, ra_y);
                bodies[bi].apply_impulse(djm * ux, djm * uy, rb_x, rb_y);
            }
            if ax_pos < j.min_len || ax_pos > j.max_len {
                let rvx = (bodies[bi].vx - bodies[bi].w * rb_y) - (bodies[ai].vx - bodies[ai].w * ra_y);
                let rvy = (bodies[bi].vy + bodies[bi].w * rb_x) - (bodies[ai].vy + bodies[ai].w * ra_x);
                let vu = rvx * ux + rvy * uy;
                let old = j.j_lim;
                j.j_lim = if ax_pos < j.min_len { (old - vu / k_u).max(0.0) } else { (old - vu / k_u).min(0.0) };
                let apply = j.j_lim - old;
                if apply != 0.0 {
                    bodies[ai].apply_impulse(-apply * ux, -apply * uy, ra_x, ra_y);
                    bodies[bi].apply_impulse(apply * ux, apply * uy, rb_x, rb_y);
                    j.sum_jx += apply * ux; j.sum_jy += apply * uy;
                }
            }
        }
        let k_ang = inv_ia + inv_ib;
        if k_ang > 1e-12 {
            let a_err = wrap((ab - aa) - j.ref_angle);
            let j_ang = -((bodies[bi].w - bodies[ai].w) + clamp(0.06 * a_err / DT, -1.2, 1.2)) / k_ang;
            bodies[ai].w -= j_ang * inv_ia; bodies[bi].w += j_ang * inv_ib;
            j.sum_jt += j_ang;
        }
        return;
    }

    let k11 = inv_ma + inv_mb + ra_y * ra_y * inv_ia + rb_y * rb_y * inv_ib;
    let k22 = inv_ma + inv_mb + ra_x * ra_x * inv_ia + rb_x * rb_x * inv_ib;
    let k12 = -ra_x * ra_y * inv_ia - rb_x * rb_y * inv_ib;
    let det = k11 * k22 - k12 * k12;
    if det > 1e-12 {
        let rvx = (bodies[bi].vx - bodies[bi].w * rb_y) - (bodies[ai].vx - bodies[ai].w * ra_y);
        let rvy = (bodies[bi].vy + bodies[bi].w * rb_x) - (bodies[ai].vy + bodies[ai].w * ra_x);
        let cap = if j.jtype == 4 { 18.0 } else { 26.0 };
        let ex = clamp((pbx - pax) * 0.06 / DT, -cap, cap);
        let ey = clamp((pby - pay) * 0.06 / DT, -cap, cap);
        let bx_ = -(rvx + ex); let by_ = -(rvy + ey);
        let mut jx = (k22 * bx_ - k12 * by_) / det;
        let mut jy = (-k12 * bx_ + k11 * by_) / det;
        if j.jtype == 4 {
            let lim = 55000.0 * DT;
            let mag = jx.hypot(jy);
            if mag > lim { jx *= lim / mag; jy *= lim / mag; }
        }
        bodies[ai].apply_impulse(-jx, -jy, ra_x, ra_y);
        bodies[bi].apply_impulse(jx, jy, rb_x, rb_y);
        j.sum_jx += jx; j.sum_jy += jy;
    }

    let k_ang = inv_ia + inv_ib;
    if k_ang > 1e-12 {
        let rel = wrap((ab - aa) - j.ref_angle);
        if j.jtype == 0 || j.jtype == 4 {
            let mut j_ang = -((bodies[bi].w - bodies[ai].w) + clamp(0.06 * rel / DT, -1.2, 1.2)) / k_ang;
            if j.jtype == 4 { j_ang = clamp(j_ang, -900000.0 * DT, 900000.0 * DT); }
            bodies[ai].w -= j_ang * inv_ia; bodies[bi].w += j_ang * inv_ib;
            j.sum_jt += j_ang;
        } else {
            let u = clamp(j.input, -1.0, 1.0);
            if j.jtype == 5 {
                if !det_a && !det_b {
                    let lo = if j.has_limits { j.min_a } else { -PI * 0.5 };
                    let hi = if j.has_limits { j.max_a } else { PI * 0.5 };
                    let target_a = 0.5 * (lo + hi) + u * 0.5 * (hi - lo);
                    let err = wrap(target_a - rel);
                    let target_w = clamp(err * 14.0, -j.max_speed, j.max_speed);
                    let max_imp = j.max_torque * DT;
                    let old = j.j_mot;
                    j.j_mot = clamp(old + (target_w - (bodies[bi].w - bodies[ai].w)) / k_ang, -max_imp, max_imp);
                    let djm = j.j_mot - old;
                    bodies[ai].w -= djm * inv_ia; bodies[bi].w += djm * inv_ib;
                }
            } else if !det_a && !det_b && u != 0.0 {
                let max_imp = u.abs() * j.max_torque * DT;
                let old = j.j_mot;
                j.j_mot = clamp(old + (u * j.max_speed - (bodies[bi].w - bodies[ai].w)) / k_ang, -max_imp, max_imp);
                let djm = j.j_mot - old;
                bodies[ai].w -= djm * inv_ia; bodies[bi].w += djm * inv_ib;
            }
            if j.has_limits {
                if rel < j.min_a {
                    let old = j.j_lim;
                    j.j_lim = (old - (bodies[bi].w - bodies[ai].w) / k_ang).max(0.0);
                    let apply = j.j_lim - old;
                    if apply != 0.0 { bodies[ai].w -= apply * inv_ia; bodies[bi].w += apply * inv_ib; j.sum_jt += apply; }
                } else if rel > j.max_a {
                    let old = j.j_lim;
                    j.j_lim = (old - (bodies[bi].w - bodies[ai].w) / k_ang).min(0.0);
                    let apply = j.j_lim - old;
                    if apply != 0.0 { bodies[ai].w -= apply * inv_ia; bodies[bi].w += apply * inv_ib; j.sum_jt += apply; }
                }
            }
        }
    }
}

fn solve_joint_pos(j: &Joint, bodies: &mut [Body]) {
    let (ai, bi) = (j.a_idx, j.b_idx);
    let (pax, pay) = bodies[ai].to_world(j.ax, j.ay);
    let (pbx, pby) = bodies[bi].to_world(j.bx, j.by);
    let (inv_ma, inv_ia) = (bodies[ai].inv_m, bodies[ai].inv_i);
    let (inv_mb, inv_ib) = (bodies[bi].inv_m, bodies[bi].inv_i);
    let inv_sum = inv_ma + inv_mb;

    if j.jtype == 2 {
        let (sa, ca) = bodies[ai].a.sin_cos();
        let ux = j.axis_x * ca - j.axis_y * sa; let uy = j.axis_x * sa + j.axis_y * ca;
        let px = -uy; let py = ux;
        let dx = pbx - pax; let dy = pby - pay;
        if inv_sum > 1e-12 {
            let s = clamp(dx * px + dy * py, -4.0, 4.0) * 0.65 / inv_sum;
            bodies[ai].x += px * s * inv_ma; bodies[ai].y += py * s * inv_ma;
            bodies[bi].x -= px * s * inv_mb; bodies[bi].y -= py * s * inv_mb;
            let ax_pos = dx * ux + dy * uy;
            let ax_err = if ax_pos < j.min_len { ax_pos - j.min_len } else if ax_pos > j.max_len { ax_pos - j.max_len } else { 0.0 };
            if ax_err != 0.0 {
                let su = clamp(ax_err, -4.0, 4.0) * 0.6 / inv_sum;
                bodies[ai].x += ux * su * inv_ma; bodies[ai].y += uy * su * inv_ma;
                bodies[bi].x -= ux * su * inv_mb; bodies[bi].y -= uy * su * inv_mb;
            }
        }
        let k_ang = inv_ia + inv_ib;
        if k_ang > 1e-12 {
            let a_err = clamp(wrap((bodies[bi].a - bodies[ai].a) - j.ref_angle), -0.25, 0.25) * 0.65;
            bodies[ai].a = wrap(bodies[ai].a + a_err * inv_ia / k_ang);
            bodies[bi].a = wrap(bodies[bi].a - a_err * inv_ib / k_ang);
        }
        return;
    }

    let gain = if j.jtype == 4 { 0.35 } else { 0.78 };
    let dx = clamp(pbx - pax, -6.0, 6.0) * gain;
    let dy = clamp(pby - pay, -6.0, 6.0) * gain;
    if inv_sum > 1e-12 {
        let ra_x = pax - bodies[ai].x; let ra_y = pay - bodies[ai].y;
        let rb_x = pbx - bodies[bi].x; let rb_y = pby - bodies[bi].y;
        let k11 = inv_ma + inv_mb + ra_y * ra_y * inv_ia + rb_y * rb_y * inv_ib;
        let k22 = inv_ma + inv_mb + ra_x * ra_x * inv_ia + rb_x * rb_x * inv_ib;
        let k12 = -ra_x * ra_y * inv_ia - rb_x * rb_y * inv_ib;
        let det = k11 * k22 - k12 * k12;
        if det > 1e-12 {
            let lx = (k22 * dx - k12 * dy) / det;
            let ly = (-k12 * dx + k11 * dy) / det;
            bodies[ai].x += lx * inv_ma; bodies[ai].y += ly * inv_ma; bodies[ai].a = wrap(bodies[ai].a + (ra_x * ly - ra_y * lx) * inv_ia);
            bodies[bi].x -= lx * inv_mb; bodies[bi].y -= ly * inv_mb; bodies[bi].a = wrap(bodies[bi].a - (rb_x * ly - rb_y * lx) * inv_ib);
        }
    }
    let k_ang = inv_ia + inv_ib;
    if k_ang > 1e-12 {
        let rel = wrap((bodies[bi].a - bodies[ai].a) - j.ref_angle);
        if j.jtype == 0 || j.jtype == 4 {
            let a_err = clamp(rel, -0.25, 0.25) * (if j.jtype == 4 { 0.3 } else { 0.75 });
            bodies[ai].a = wrap(bodies[ai].a + a_err * inv_ia / k_ang);
            bodies[bi].a = wrap(bodies[bi].a - a_err * inv_ib / k_ang);
        } else if j.has_limits {
            let a_err = if rel < j.min_a { rel - j.min_a } else if rel > j.max_a { rel - j.max_a } else { 0.0 };
            if a_err != 0.0 {
                let c = clamp(a_err, -0.25, 0.25) * 0.65;
                bodies[ai].a = wrap(bodies[ai].a + c * inv_ia / k_ang);
                bodies[bi].a = wrap(bodies[bi].a - c * inv_ib / k_ang);
            }
        }
    }
}

// ----- Vectorized Multi-Threaded Batch Environment for Python/PyTorch RL -----
pub struct VecEnv {
    builds: Vec<Vec<CPartDef>>,
    fights: Vec<Fight>,
    prev_x: Vec<[f64; 2]>,
    prev_dist: Vec<f64>,
}

#[no_mangle]
pub extern "C" fn bb_obs_dim() -> i32 { OBS_DIM as i32 }
#[no_mangle]
pub extern "C" fn bb_act_dim() -> i32 { ACT_DIM as i32 }

#[no_mangle]
pub extern "C" fn bb_env_create(n_envs: i32) -> *mut VecEnv {
    let n = n_envs.max(1) as usize;
    let env = Box::new(VecEnv {
        builds: Vec::new(),
        fights: Vec::with_capacity(n),
        prev_x: vec![[0.0; 2]; n],
        prev_dist: vec![0.0; n],
    });
    Box::into_raw(env)
}

#[no_mangle]
pub unsafe extern "C" fn bb_env_free(ptr: *mut VecEnv) {
    if !ptr.is_null() { drop(Box::from_raw(ptr)); }
}

#[no_mangle]
pub unsafe extern "C" fn bb_env_add_build(ptr: *mut VecEnv, parts: *const CPartDef, n_parts: i32) -> i32 {
    let env = &mut *ptr;
    let slice = std::slice::from_raw_parts(parts, n_parts as usize);
    let id = env.builds.len() as i32;
    env.builds.push(slice.to_vec());
    id
}

#[no_mangle]
pub unsafe extern "C" fn bb_env_reset(
    ptr: *mut VecEnv,
    env_idx: i32,
    build_a: i32,
    build_b: i32,
    tier: i32,
    solo: i32,
    script_b: i32,
    dx0: f32,
    ang0: f32,
    dx1: f32,
    obs_a_out: *mut f32,
    obs_b_out: *mut f32,
) {
    let env = &mut *ptr;
    let i = env_idx as usize;
    let ba = &env.builds[build_a as usize];
    let bb = &env.builds[build_b as usize];
    let f = Fight::new(ba, bb, tier, solo, script_b, dx0 as f64, ang0 as f64, dx1 as f64);
    let x0 = f.bodies[f.bots[0].core_idx].x;
    let y0 = f.bodies[f.bots[0].core_idx].y;
    let x1 = f.bodies[f.bots[1].core_idx].x;
    let y1 = f.bodies[f.bots[1].core_idx].y;
    let init_dist = if f.coin_mode { (f.coin_x - x0).hypot(f.coin_y - y0) }
        else if f.crate_mode { (x1 - x0).hypot(y1 - y0) }
        else { (x1 - x0).abs() };
    if i >= env.fights.len() {
        env.fights.resize_with(i + 1, || f.clone());
    } else {
        env.fights[i] = f;
    }
    env.prev_x[i] = [x0, x1];
    env.prev_dist[i] = init_dist;
    if !obs_a_out.is_null() {
        env.fights[i].write_obs(0, std::slice::from_raw_parts_mut(obs_a_out, OBS_DIM));
    }
    if !obs_b_out.is_null() {
        env.fights[i].write_obs(1, std::slice::from_raw_parts_mut(obs_b_out, OBS_DIM));
    }
}

#[no_mangle]
pub unsafe extern "C" fn bb_env_coin_stats(
    ptr: *mut VecEnv,
    out_stats: *mut f32, // n_envs * 5: [coins, upright_frac, snaps, reached_top, alive]
) {
    let env = &*ptr;
    let n = env.fights.len();
    let out = std::slice::from_raw_parts_mut(out_stats, n * 5);
    for (i, f) in env.fights.iter().enumerate() {
        let base = i * 5;
        out[base] = f.coins as f32;
        out[base + 1] = if f.total_ticks > 0 { f.upright_ticks as f32 / f.total_ticks as f32 } else { 1.0 };
        out[base + 2] = f.total_snaps_a as f32;
        out[base + 3] = if f.reached_top_step { 1.0 } else { 0.0 };
        out[base + 4] = if f.bots[0].alive { 1.0 } else { 0.0 };
    }
}

#[no_mangle]
pub unsafe extern "C" fn bb_env_script_batch(
    ptr: *mut VecEnv,
    side: i32,
    script_ids: *const i32,
    act_out: *mut f32,
) {
    let env = &mut *ptr;
    let n = env.fights.len();
    let sids = std::slice::from_raw_parts(script_ids, n);
    let out = std::slice::from_raw_parts_mut(act_out, n * ACT_DIM);
    let s = (side as usize).min(1);
    for i in 0..n {
        let a = env.fights[i].compute_script_act(s, sids[i]);
        out[i * ACT_DIM..(i + 1) * ACT_DIM].copy_from_slice(&a);
    }
}

// Steps ALL n_envs in parallel across CPU cores!
// Each step advances DECIDE_EVERY=3 physics frames (= 20 Hz decision step).
// shaping_w: annealed shaping weight [0..1] (decays to 0 for pure win/loss late in training!)
#[no_mangle]
pub unsafe extern "C" fn bb_env_step_batch(
    ptr: *mut VecEnv,
    act_a: *const f32,      // n_envs * ACT_DIM
    act_b: *const f32,      // n_envs * ACT_DIM (ignored for envs with script_b >= 0)
    shaping_w: f32,
    obs_a_out: *mut f32,    // n_envs * OBS_DIM
    obs_b_out: *mut f32,    // n_envs * OBS_DIM
    rew_a_out: *mut f32,    // n_envs
    rew_b_out: *mut f32,    // n_envs
    done_out: *mut i32,     // n_envs
    winner_out: *mut i32,   // n_envs
) {
    let env = &mut *ptr;
    let n = env.fights.len();
    let aa = std::slice::from_raw_parts(act_a, n * ACT_DIM);
    let ab = std::slice::from_raw_parts(act_b, n * ACT_DIM);
    let oa = std::slice::from_raw_parts_mut(obs_a_out, n * OBS_DIM);
    let ob = std::slice::from_raw_parts_mut(obs_b_out, n * OBS_DIM);
    let ra = std::slice::from_raw_parts_mut(rew_a_out, n);
    let rb = std::slice::from_raw_parts_mut(rew_b_out, n);
    let dones = std::slice::from_raw_parts_mut(done_out, n);
    let winners = std::slice::from_raw_parts_mut(winner_out, n);

    let threads = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(1).min(n.max(1));
    let chunk = (n + threads - 1) / threads;
    let sw = shaping_w as f64;

    std::thread::scope(|s| {
        let mut fights_rest = env.fights.as_mut_slice();
        let mut px_rest = env.prev_x.as_mut_slice();
        let mut pd_rest = env.prev_dist.as_mut_slice();
        let mut oa_rest = oa;
        let mut ob_rest = ob;
        let mut ra_rest = ra;
        let mut rb_rest = rb;
        let mut dn_rest = dones;
        let mut wn_rest = winners;

        for t_id in 0..threads {
            let start = t_id * chunk;
            if start >= n { break; }
            let len = (n - start).min(chunk);
            let (f_ch, f_r) = fights_rest.split_at_mut(len); fights_rest = f_r;
            let (px_ch, px_r) = px_rest.split_at_mut(len); px_rest = px_r;
            let (pd_ch, pd_r) = pd_rest.split_at_mut(len); pd_rest = pd_r;
            let (oa_ch, oa_r) = oa_rest.split_at_mut(len * OBS_DIM); oa_rest = oa_r;
            let (ob_ch, ob_r) = ob_rest.split_at_mut(len * OBS_DIM); ob_rest = ob_r;
            let (ra_ch, ra_r) = ra_rest.split_at_mut(len); ra_rest = ra_r;
            let (rb_ch, rb_r) = rb_rest.split_at_mut(len); rb_rest = rb_r;
            let (dn_ch, dn_r) = dn_rest.split_at_mut(len); dn_rest = dn_r;
            let (wn_ch, wn_r) = wn_rest.split_at_mut(len); wn_rest = wn_r;
            let aa_ch = &aa[start * ACT_DIM..(start + len) * ACT_DIM];
            let ab_ch = &ab[start * ACT_DIM..(start + len) * ACT_DIM];

            s.spawn(move || {
                for j in 0..len {
                    let f = &mut f_ch[j];
                    let jerk_a = f.set_action(0, &aa_ch[j * ACT_DIM..(j + 1) * ACT_DIM]);
                    let jerk_b = if f.solo {
                        0.0
                    } else if f.script_b >= 0 {
                        let s_act = f.compute_script_act(1, f.script_b);
                        f.set_action(1, &s_act)
                    } else {
                        f.set_action(1, &ab_ch[j * ACT_DIM..(j + 1) * ACT_DIM])
                    };
                    let mut snaps_a = 0; let mut snaps_b = 0; let mut coins_got = 0; let mut speed_bonus = 0.0_f64;
                    let mut strike_a = 0.0_f64; let mut strike_b = 0.0_f64;
                    for _ in 0..DECIDE_EVERY {
                        if !f.done {
                            f.step_frame();
                            snaps_a += f.snaps_this_step[0];
                            snaps_b += f.snaps_this_step[1];
                            coins_got += f.coins_this_step;
                            speed_bonus += f.coin_speed_bonus;
                            strike_a += f.strike_imp[0];
                            strike_b += f.strike_imp[1];
                        }
                    }
                    let hold_a = f.bots[0].clamp_bodies.iter().any(|&ci| {
                        f.bodies[ci].clamped_joint.map_or(false, |cj| {
                            !f.joints[cj].broken && !f.bodies[f.joints[cj].b_idx].is_static && !f.bodies[f.joints[cj].b_idx].is_plank
                        })
                    });
                    let hold_b = f.bots[1].clamp_bodies.iter().any(|&ci| {
                        f.bodies[ci].clamped_joint.map_or(false, |cj| {
                            !f.joints[cj].broken && !f.bodies[f.joints[cj].b_idx].is_static && !f.bodies[f.joints[cj].b_idx].is_plank
                        })
                    });
                    let c0 = &f.bodies[f.bots[0].core_idx];
                    let c1 = &f.bodies[f.bots[1].core_idx];
                    let (x0, y0, a0, w0, vx0) = (c0.x, c0.y, c0.a, c0.w, c0.vx);
                    let (x1, y1, a1, w1, vx1) = (c1.x, c1.y, c1.a, c1.w, c1.vx);
                    let turtle0 = a0.abs() > 1.25 && w0.abs() < 1.2 && vx0.abs() < 22.0;
                    let turtle1 = a1.abs() > 1.25 && w1.abs() < 1.2 && vx1.abs() < 22.0;
                    let mut r0 = 0.0_f64;
                    let mut r1 = 0.0_f64;
                    if f.coin_mode {
                        // Stage 1 Coin-Course Locomotion + Speed Bonus!
                        // Gate positive coin, speed bonus & approach rewards by uprightness so bipeds stay proudly upright!
                        let cos_a = a0.cos();
                        let up_mult = clamp((cos_a - 0.65) / 0.35, 0.0, 1.0);
                        let cur_dist = (f.coin_x - x0).hypot(f.coin_y - y0);
                        if coins_got > 0 {
                            r0 += (0.5 + 7.5 * up_mult) * coins_got as f64 + 5.5 * speed_bonus * up_mult;
                        } else {
                            let prog = clamp(pd_ch[j] - cur_dist, -30.0, 30.0);
                            if prog > 0.0 {
                                r0 += prog * 0.095 * up_mult;
                            } else {
                                r0 += prog * 0.045;
                            }
                        }
                        pd_ch[j] = cur_dist;
                        // Urgency pressure if dawdling > 2.5s on one coin
                        if f.t - f.coin_spawn_t > 2.5 { r0 -= 0.008; }
                        // Stay proudly upright (gentle standing bonus, strong tilt/crawl penalty)
                        if a0.abs() < 0.45 {
                            r0 += 0.008 * cos_a;
                        } else if a0.abs() > 0.65 {
                            r0 -= 0.065 * (1.0 - cos_a);
                        }
                        if f.bots[0].still_t > 0.9 { r0 -= 0.025; }
                        // Gentle anti-jitter + zero self-snaps + strong stay-on-stage incentive
                        r0 -= jerk_a * 0.003;
                        if snaps_a > 0 { r0 -= 3.0 * snaps_a as f64; }
                        if !f.bots[0].alive { r0 -= 14.0; }
                    } else if f.crate_mode {
                        // Stage 2a Heavy Crate Push: sprint to crate, brace/scoop/grapple, shove it off the arena edge!
                        let cos_a = a0.cos();
                        let up_mult = clamp((cos_a - 0.60) / 0.40, 0.0, 1.0);
                        let cur_dist = (x1 - x0).hypot(y1 - y0);
                        let [e0, e1] = f.stage_edges;
                        let cr_edge = (x1 - e0).min(e1 - x1);
                        let prev_cr_edge = (px_ch[j][1] - e0).min(e1 - px_ch[j][1]);
                        if coins_got > 0 {
                            r0 += (4.0 + 14.0 * up_mult) * coins_got as f64 + 10.0 * speed_bonus * up_mult;
                        } else {
                            if cur_dist > 46.0 {
                                let prog = clamp(pd_ch[j] - cur_dist, -30.0, 30.0);
                                r0 += prog * if prog > 0.0 { 0.065 * up_mult } else { 0.025 };
                            }
                            if cur_dist < 135.0 {
                                let push_e = clamp(prev_cr_edge - cr_edge, -25.0, 25.0);
                                r0 += push_e * if push_e > 0.0 { 0.22 * up_mult } else { 0.05 };
                            }
                        }
                        if hold_a && up_mult > 0.3 { r0 += 0.015; }
                        pd_ch[j] = cur_dist;
                        if f.t - f.coin_spawn_t > 4.0 { r0 -= 0.006; }
                        if a0.abs() < 0.50 {
                            r0 += 0.006 * cos_a;
                        } else if a0.abs() > 0.72 {
                            r0 -= 0.055 * (1.0 - cos_a);
                        }
                        if f.bots[0].still_t > 1.0 { r0 -= 0.022; }
                        // Brake before diving off the cliff right behind the crate!
                        if (x0 < e0 + 38.0 && vx0 < -10.0) || (x0 > e1 - 38.0 && vx0 > 10.0) { r0 -= 0.09; }
                        r0 -= jerk_a * 0.0025;
                        if snaps_a > 0 { r0 -= 3.0 * snaps_a as f64; }
                        if !f.bots[0].alive { r0 -= 22.0; }
                    } else if f.solo {
                        // Legacy solo locomotion
                        let dx = x0 - px_ch[j][0];
                        r0 += dx * 0.035 - jerk_a * 0.00025;
                        if x0 > f.stage_edges[1] - 80.0 { r0 += 0.08; }
                        if turtle0 { r0 -= 0.012; }
                        if f.bots[0].still_t < 0.5 { r0 += 0.005; }
                        else if f.bots[0].still_t > 2.0 { r0 -= 0.006; }
                        if !f.bots[0].alive { r0 -= 2.5; }
                    } else {
                        // Stage 3 Full Combat: Sumo Ring-Outs + Hard Weapon Strikes + Enemy Limb Disassembly + Grappling!
                        let dist = (x1 - x0).abs();
                        let [e0, e1] = f.stage_edges;
                        let close_w = if dist > 120.0 { 0.022 } else { 0.009 };
                        let d_close = (pd_ch[j] - dist) * close_w;
                        let push_edge = ((x1 - px_ch[j][1]) + (x0 - px_ch[j][0])) * 0.012;
                        let snap_r0 = snaps_b as f64 * 3.2 - snaps_a as f64 * 2.2;
                        let snap_r1 = snaps_a as f64 * 3.2 - snaps_b as f64 * 2.2;
                        let hit_r0 = (strike_a.min(600.0) * 0.0018) - (strike_b.min(600.0) * 0.0008);
                        let hit_r1 = (strike_b.min(600.0) * 0.0018) - (strike_a.min(600.0) * 0.0008);
                        let grab_r0 = if hold_a && a0.abs() < 0.7 { 0.014 } else { 0.0 };
                        let grab_r1 = if hold_b && a1.abs() < 0.7 { 0.014 } else { 0.0 };
                        let cos0 = a0.cos(); let cos1 = a1.cos();
                        let up0 = if a0.abs() < 0.55 { 0.005 * cos0 } else if a0.abs() > 0.78 { -0.035 * (1.0 - cos0) } else { 0.0 };
                        let up1 = if a1.abs() < 0.55 { 0.005 * cos1 } else if a1.abs() > 0.78 { -0.035 * (1.0 - cos1) } else { 0.0 };
                        let edge0 = if (x0 < e0 + 36.0 && vx0 < -10.0) || (x0 > e1 - 36.0 && vx0 > 10.0) { -0.05 } else { 0.0 };
                        let edge1 = if (x1 < e0 + 36.0 && vx1 < -10.0) || (x1 > e1 - 36.0 && vx1 > 10.0) { -0.05 } else { 0.0 };
                        r0 = sw * (push_edge + d_close) + snap_r0 + hit_r0 + grab_r0 + up0 + edge0 - jerk_a * 0.0020;
                        r1 = sw * (-push_edge + d_close) + snap_r1 + hit_r1 + grab_r1 + up1 + edge1 - jerk_b * 0.0020;
                        if turtle0 { r0 -= 0.018; r1 += 0.006; }
                        if turtle1 { r1 -= 0.018; r0 += 0.006; }
                        if f.bots[0].still_t > 1.8 { r0 -= 0.008; }
                        if f.bots[1].still_t > 1.8 { r1 -= 0.008; }
                        if f.done {
                            if f.winner == 0 {
                                let ko = if f.bots[1].ring_out { 3.0 } else { 0.0 };
                                r0 += 7.0 + ko; r1 -= 7.0 + ko;
                            } else if f.winner == 1 {
                                let ko = if f.bots[0].ring_out { 3.0 } else { 0.0 };
                                r0 -= 7.0 + ko; r1 += 7.0 + ko;
                            }
                        }
                        pd_ch[j] = dist;
                    }
                    px_ch[j] = [x0, x1];
                    f.write_obs(0, &mut oa_ch[j * OBS_DIM..(j + 1) * OBS_DIM]);
                    f.write_obs(1, &mut ob_ch[j * OBS_DIM..(j + 1) * OBS_DIM]);
                    ra_ch[j] = r0 as f32;
                    rb_ch[j] = r1 as f32;
                    dn_ch[j] = if f.done { 1 } else { 0 };
                    wn_ch[j] = f.winner;
                }
            });
        }
    });
}
