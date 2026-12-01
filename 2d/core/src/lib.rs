//! BattleBench 2D sim core in Rust. A line-for-line port of src/sim.js, plus a batched
//! environment for training (observations, actions, rewards) behind a small C interface.
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]
mod parts;
pub mod env;
use parts::*;

pub const W: i32 = 640;
pub const H: i32 = 360;
pub const CELL: f64 = 6.0;
pub const PR: f64 = 3.0;
pub const HZ: u32 = 60;
pub const DT: f64 = 1.0 / 60.0;
pub const GRAV: f64 = 220.0;
pub const PI: f64 = std::f64::consts::PI;
pub const TAU: f64 = PI * 2.0;

pub const MAXP: usize = 45;
pub const SWING: f64 = 0.45;
const NONE: usize = usize::MAX;

pub fn wrap(mut a: f64) -> f64 { while a > PI { a -= TAU; } while a < -PI { a += TAU; } a }
fn clamp(v: f64, lo: f64, hi: f64) -> f64 { if v < lo { lo } else if v > hi { hi } else { v } }
fn trunc(v: f64) -> i32 { v as i32 } // JS `v | 0`
fn hyp(x: f64, y: f64) -> f64 { (x * x + y * y).sqrt() }

pub struct Rng(pub u32);
impl Rng {
    pub fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6D2B79F5);
        let mut t = self.0;
        t = (t ^ (t >> 15)).wrapping_mul(t | 1);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
        ((t ^ (t >> 14)) as f64) / 4294967296.0
    }
}

#[derive(Clone, Copy, Default)]
pub struct Body { pub x: f64, pub y: f64, pub vx: f64, pub vy: f64, pub a: f64, pub w: f64, pub m: f64, pub i: f64 }
fn imp(b: &mut Body, jx: f64, jy: f64, px: f64, py: f64) { b.vx += jx / b.m; b.vy += jy / b.m; b.w += ((px - b.x) * jy - (py - b.y) * jx) / b.i; }

/// One grid cell of a bot. A bigger part is a root cell plus extra cells that point back at it (`root`) and share its health.
#[derive(Clone, Copy)]
pub struct Part { pub t: u8, pub root: usize, pub mass: f64, pub gx: i32, pub gy: i32, pub dir: f64, pub hp: f64, pub cd: f64, pub hit: f64, pub touch: i32, pub on: bool, pub alive: bool,
    pub lx: f64, pub ly: f64, pub wx: f64, pub wy: f64, pub sx: f64, pub sy: f64, pub n: u8, bl: f64, dn: bool }
#[derive(Clone, Copy)]
pub struct Use { pub on: bool, pub aim: f64, pub power: f64 }
#[derive(Clone)]
pub struct Act { pub drive: f64, pub jump: bool, pub tilt: f64, pub uses: [Use; MAXP] }
impl Default for Act { fn default() -> Self { Act { drive: 0.0, jump: false, tilt: 0.0, uses: [Use { on: false, aim: f64::NAN, power: f64::NAN }; MAXP] } } }

pub struct Bot {
    pub side: usize, pub parts: Vec<Part>, pub roots: usize, pub core: usize, pub b: Body, pub m0: f64, pub i0: f64, pub rad: f64, pub cx: f64, pub cy: f64,
    pub energy: f64, pub energy_max: f64, pub regen: f64, pub wheels: i32, pub legs: i32, pub picked: i32, pub shield: f64, pub shield_max: f64, pub shield_on: bool, pub shield_t: f64, shield_busy: bool, pub grounded: bool,
    pub jump_cd: f64, pub coyote: i32, pub boosts: i32, pub boost_t: f64, land_t: f64, pub alive: bool, pub cause: u8, pub dirty: bool, shield_want: bool, pub act: Act, pub fired: u32,
}
#[derive(Clone, Copy)]
pub struct Prop { pub kind: u8, pub b: Body, pub r: f64, pub hp: f64, pub alive: bool } // kind 0 keg, 1 boulder
#[derive(Clone, Copy)]
pub struct Shell { pub kind: u8, pub x: f64, pub y: f64, pub vx: f64, pub vy: f64, pub owner: i32, pub age: f64, pub fuse: f64, src: usize }
pub const S_SHELL: u8 = 0; pub const S_GRENADE: u8 = 1; pub const S_HOOK: u8 = 2;
#[derive(Clone, Copy)]
pub struct Mine { pub x: f64, pub y: f64, pub owner: i32, pub age: f64, pub dead: bool }
#[derive(Clone, Copy)]
pub struct Crate { pub x: f64, pub y: f64, pub kind: u8, pub drop: bool, pub dead: bool, pub id: u32 } // kind 0 health, 1 energy
#[derive(Clone, Copy)]
pub struct Station { pub x: f64, pub kind: u8, pub next: f64, pub crate_id: Option<u32> }
#[derive(Clone, Copy)]
pub struct Fan { pub x0: f64, pub x1: f64, pub y0: f64, pub y1: f64, pub ax: f64 }
#[derive(Clone, Copy)]
pub struct Vent { pub x: f64, pub y: f64, pub period: f64, pub phase: f64, pub on: bool }
#[derive(Clone, Copy)]
struct Boom { x: f64, y: f64, r: f64, d: f64, k: f64, owner: i32, delay: f64 }
#[derive(Clone, Copy)]
pub struct BuildPart { pub t: u8, pub x: i32, pub y: i32, pub dir_deg: f64 }

pub struct Fight {
    pub r: Rng, pub tick: u32, pub t: f64, pub terrain: Vec<u8>, pub goo_y: f64, pub wind: f64, pub map_type: u8, pub hazard: u8, pub bots: Vec<Bot>,
    pub shells: Vec<Shell>, pub mines: Vec<Mine>, pub props: Vec<Prop>, pub crates: Vec<Crate>, pub fans: Vec<Fan>, pub vents: Vec<Vent>,
    booms: Vec<Boom>, pub storm: bool, pub result: Option<(i32, u8)>, pub max_t: f64, pub flood_at: f64, pub stations: Vec<Station>, pub dmg: [f64; 2],
    air: f64, pub spawn_x: [f64; 2], pub island: [f64; 2], next_crate: u32, dxs: [f64; 8], dys: [f64; 8],
}

/// Grid cells a part fills, as offsets from where it is placed (bot drawn facing right). Mirrors cellsOf in sim.js.
pub fn cells_of(t: u8, dir_deg: f64) -> Vec<(i32, i32)> {
    let sh = PARTS[t as usize].shape;
    if sh == 0 { return vec![(0, 0)]; }
    if sh == 1 { return vec![(0, 0), (1, 0), (0, -1), (1, -1)]; }
    if sh == 4 { return vec![(0, 0), (0, 1)]; }
    let d = dir_deg * PI / 180.0; let (c, s) = (d.cos(), d.sin());
    let (ux, uy) = if c.abs() >= s.abs() - 1e-9 { (if c >= 0.0 { 1 } else { -1 }, 0) } else { (0, if s > 0.0 { 1 } else { -1 }) };
    if sh == 2 { vec![(0, 0), (ux, uy)] } else { vec![(0, 0), if ux != 0 { (0, -1) } else { (1, 0) }] }
}

#[inline]
pub fn sol(t: &[u8], x: f64, y: f64) -> bool { let x = x.floor(); let y = y.floor(); x >= 0.0 && x < W as f64 && y >= 0.0 && y < H as f64 && t[(y as i32 * W + x as i32) as usize] != 0 }
pub fn floor_at(t: &[u8], x: f64, y: f64) -> f64 {
    let x = x.floor(); if x < 0.0 || x >= W as f64 { return (H + 100) as f64; }
    let x = x as i32; let mut yy = (y.floor().max(0.0)) as i32;
    while yy < H { if t[(yy * W + x) as usize] != 0 { return yy as f64; } yy += 1; }
    (H + 100) as f64
}
pub fn ray(t: &[u8], x: f64, y: f64, a: f64, max: f64) -> f64 { let (c, s) = (a.cos(), a.sin()); let mut d = 0.0; while d < max { if sol(t, x + c * d, y + s * d) { return d; } d += 1.5; } max }
fn carve(t: &mut [u8], cx: f64, cy: f64, r: f64) {
    let x0 = ((cx - r).floor() as i32).max(0); let x1 = ((cx + r).ceil() as i32).min(W - 1);
    let y0 = ((cy - r).floor() as i32).max(0); let y1 = ((cy + r).ceil() as i32).min(H - 1); let r2 = r * r;
    for y in y0..=y1 { for x in x0..=x1 { let i = (y * W + x) as usize; let (dx, dy) = (x as f64 - cx, y as f64 - cy); if t[i] != 0 && t[i] != 2 && dx * dx + dy * dy <= r2 { t[i] = 0; } } }
}
fn col(t: &mut [u8], x: f64, y0: f64, y1: f64, v: u8) { let x = trunc(x); if x < 0 || x >= W { return; } let a = trunc(y0).max(0); let b = trunc(y1).min(H); let mut y = a; while y < b { t[(y * W + x) as usize] = v; y += 1; } }
fn plank(t: &mut [u8], xa: i32, ya: f64, xb: i32, yb: f64, th: f64) { let mut x = xa; while x <= xb { let y = ya + (yb - ya) * (x - xa) as f64 / (1.max(xb - xa)) as f64; col(t, x as f64, y, y + th, 1); x += 1; } }
fn metal(t: &mut [u8], cx: f64, cy: f64, hw: f64) { let mut x = cx - hw; while x < cx + hw { col(t, x, cy, cy + 4.0, 2); x += 1.0; } }
fn crater(t: &mut [u8], cx: f64, cy: f64, r: f64) {
    let ry = r * 0.42; let x0 = ((cx - r).floor() as i32).max(0); let x1 = ((cx + r).ceil() as i32).min(W - 1);
    let y0 = ((cy - ry).floor() as i32).max(0); let y1 = ((cy + ry).ceil() as i32).min(H - 1);
    for y in y0..=y1 { for x in x0..=x1 { let i = (y * W + x) as usize; let (ex, ey) = ((x as f64 - cx) / r, (y as f64 - cy) / ry); if t[i] != 0 && t[i] != 2 && ex * ex + ey * ey <= 1.0 { t[i] = 0; } } }
}

impl Fight {
    pub fn new(a: &[BuildPart], b: &[BuildPart], seed: u32, map: i32, no_hazards: bool) -> Fight {
        let mut dxs = [0.0; 8]; let mut dys = [0.0; 8];
        for k in 0..8 { dxs[k] = (k as f64 * TAU / 8.0).cos(); dys[k] = (k as f64 * TAU / 8.0).sin(); }
        let mut f = Fight { r: Rng(seed), tick: 0, t: 0.0, terrain: vec![0u8; (W * H) as usize], goo_y: (H - 14) as f64, wind: 0.0, map_type: 0, hazard: 0, bots: Vec::new(),
            shells: Vec::new(), mines: Vec::new(), props: Vec::new(), crates: Vec::new(), fans: Vec::new(), vents: Vec::new(), booms: Vec::new(),
            storm: false, result: None, max_t: 55.0, flood_at: 25.0, stations: Vec::new(), dmg: [0.0; 2], air: 0.0, spawn_x: [0.0; 2], island: [0.0; 2], next_crate: 1, dxs, dys };
        f.gen_map(map, no_hazards);
        let b0 = f.make_bot(a, 0); f.bots.push(b0);
        let b1 = f.make_bot(b, 1); f.bots.push(b1);
        f
    }
    fn surf(&self, x: f64) -> f64 { floor_at(&self.terrain, x, self.air) }

    fn gen_map(&mut self, force: i32, no_hazards: bool) {
        let ty = if force >= 0 { force as usize } else { trunc(self.r.next() * 7.0) as usize };
        self.map_type = ty as u8;
        let p1 = self.r.next() * TAU; let p2 = self.r.next() * TAU; let f1 = 1.0 + self.r.next() * 1.5; let f2 = 3.0 + self.r.next() * 2.0;
        let wob = move |x: f64, amp: f64| amp * (x / 520.0 * TAU * f1 + p1).sin() + amp * 0.5 * (x / 520.0 * TAU * f2 + p2).sin();
        let mut spawn = [0.22, 0.78];
        let mut x0 = (50 + trunc(self.r.next() * 25.0)) as f64; let mut x1 = (W - 50 - trunc(self.r.next() * 25.0)) as f64;
        let wf = W as f64; let hf = H as f64;
        match ty {
            0 => { // island
                let sub = trunc(self.r.next() * 4.0); let span = x1 - x0; let mut x = x0;
                while x <= x1 {
                    let u = (x - x0) / span; let bump = |c: f64, wd: f64| (-(((u - c) / wd).powi(2))).exp();
                    let mut y = 215.0 + wob(x, 3.0);
                    if sub == 0 { y += 18.0 * bump(0.5, 0.12) - 42.0 * (bump(0.24, 0.1) + bump(0.76, 0.1)); }
                    if sub == 1 { y += 14.0 - 46.0 * ((u - 0.5).abs() * 2.0).powi(2); }
                    if sub == 2 { y -= 46.0 * bump(0.5, 0.15); }
                    if sub == 3 { y -= 22.0 * bump(0.5, 0.3); }
                    let e = u.min(1.0 - u); col(&mut self.terrain, x, y, y + 20.0 + 120.0 * (1f64.min(e * 3.5)).sqrt(), 1); x += 1.0;
                }
                if self.r.next() < 0.6 { let mx = trunc(x0 + (0.34 + self.r.next() * 0.32) * span) as f64; let my = trunc(112.0 + self.r.next() * 45.0) as f64; metal(&mut self.terrain, mx, my, 22.0); }
            }
            1 => { // towers
                let tops = [205.0 + self.r.next() * 20.0, 170.0 + self.r.next() * 30.0, 205.0 + self.r.next() * 20.0];
                let xs = [[x0, x0 + 135.0], [wf / 2.0 - 50.0, wf / 2.0 + 50.0], [x1 - 135.0, x1]];
                for i in 0..3 { let mut x = xs[i][0]; while x <= xs[i][1] { col(&mut self.terrain, x, tops[i] + wob(x, 1.5), hf, 1); x += 1.0; } }
                plank(&mut self.terrain, (xs[0][1] - 4.0) as i32, tops[0], (xs[1][0] + 4.0) as i32, tops[1], 4.0);
                plank(&mut self.terrain, (xs[1][1] - 4.0) as i32, tops[1], (xs[2][0] + 4.0) as i32, tops[2], 4.0);
                spawn = [0.14, 0.86];
            }
            2 => { // cavern
                x0 = 40.0; x1 = wf - 40.0; let span = x1 - x0; let mut x = x0;
                while x <= x1 {
                    let u = (x - x0) / span; let e = u.min(1.0 - u);
                    col(&mut self.terrain, x, 250.0 + wob(x, 3.0) - 30.0 * (-(((u - 0.5) / 0.12).powi(2))).exp(), hf, 1);
                    let st = (0f64.max((x * 0.11 + p1).sin() * (x * 0.043 + p2).sin())).powi(3) * 55.0;
                    if e > 0.04 { col(&mut self.terrain, x, 70.0 - 14.0 * (1f64.min(e * 6.0)).sqrt(), 128.0 + wob(x, 6.0) + st, 1); }
                    x += 1.0;
                }
                let mut x = wf / 2.0 - 28.0; while x < wf / 2.0 + 28.0 { col(&mut self.terrain, x, 0.0, 200.0, 0); x += 1.0; }
            }
            3 => { // ziggurat
                let (steps, sw, ramp, base) = (3.0, 46.0, 44.0, 262.0); let span = x1 - x0; let mut x = x0;
                while x <= x1 {
                    let d = (x - wf / 2.0).abs(); let from = span / 2.0 - d; let lvl = from / (sw + ramp); let fl = lvl.floor(); let fr = (lvl - fl) * (sw + ramp);
                    let h = fl.min(steps) * 30.0 + if fl < steps { 0f64.max(fr - sw) / ramp * 30.0 } else { 0.0 };
                    col(&mut self.terrain, x, base - h + wob(x, 2.0), hf, 1); x += 1.0;
                }
                metal(&mut self.terrain, x0 + 70.0, 150.0, 26.0); metal(&mut self.terrain, x1 - 70.0, 150.0, 26.0);
                spawn = [0.08, 0.92];
            }
            4 => { // islets
                let n = 5usize; let span = x1 - x0; let mut cs = [[0.0f64; 2]; 5];
                for i in 0..n {
                    let cx = x0 + 45.0 + i as f64 * (span - 90.0) / (n as f64 - 1.0); let cy = if i == 0 || i == n - 1 { 225.0 } else { 175.0 + self.r.next() * 75.0 }; cs[i] = [cx, cy];
                    let mut x = cx - 44.0; while x <= cx + 44.0 { let k = (0f64.max(1.0 - ((x - cx) / 44.0).powi(2))).sqrt(); col(&mut self.terrain, x, cy - 6.0 * k + wob(x, 2.0), cy + 30.0 * k, 1); x += 1.0; }
                }
                for i in 0..n - 1 { if i == 0 || i == n - 2 || self.r.next() < 0.6 { plank(&mut self.terrain, trunc(cs[i][0] + 38.0), cs[i][1] - 4.0, trunc(cs[i + 1][0] - 38.0), cs[i + 1][1] - 4.0, 3.0); } }
                spawn = [0.08, 0.92];
            }
            5 => { // bridge
                let span = x1 - x0;
                let mut x = x0; while x <= x0 + 125.0 { col(&mut self.terrain, x, 200.0 + wob(x, 2.0), hf, 1); x += 1.0; }
                let mut x = x1 - 125.0; while x <= x1 { col(&mut self.terrain, x, 200.0 + wob(x, 2.0), hf, 1); x += 1.0; }
                let mut x = x0 + 120.0; while x <= x1 - 120.0 { let u = (x - x0 - 120.0) / (span - 240.0); let y = 201.0 + 26.0 * (u * PI).sin(); col(&mut self.terrain, x, y, y + 5.0, 1); x += 1.0; }
                metal(&mut self.terrain, wf / 2.0 - 80.0, 130.0, 24.0); metal(&mut self.terrain, wf / 2.0 + 80.0, 130.0, 24.0);
                spawn = [0.1, 0.9];
            }
            _ => { // mountain
                let peak = 110.0 + self.r.next() * 25.0; let px = wf / 2.0 + (self.r.next() - 0.5) * 60.0; let span = x1 - x0; let mut x = x0;
                while x <= x1 { let d = (x - px).abs(); let y = peak.max(238f64.min(peak + (d - 10.0) * 0.6)) + wob(x, 3.0); let u = (x - x0) / span; let e = u.min(1.0 - u); col(&mut self.terrain, x, y, y + 20.0 + 200.0 * (1f64.min(e * 3.5)).sqrt(), 1); x += 1.0; }
                spawn = [0.1, 0.9];
            }
        }
        let span = x1 - x0; let at = |u: f64| x0 + u * span;
        self.air = if ty == 2 { 205.0 } else { 0.0 };
        // One headline condition per arena: 0 calm, 1 wind, 2 kegs, 3 boulder, 4 mines, 5 fan, 6 vent, 7 storm.
        let pick = trunc(self.r.next() * 8.0) as u8; let wsign = if self.r.next() < 0.5 { -1.0 } else { 1.0 }; let wmag = 30.0 + self.r.next() * 25.0;
        let hz = if no_hazards { 0 } else { pick }; self.hazard = hz;
        self.wind = if hz == 1 { (wsign * wmag + 0.5).floor() } else { 0.0 };
        match hz {
            2 => for _ in 0..4 { let x = self.spot(x0, span, spawn); self.add_prop(0, x); },
            3 => for _ in 0..2 { let x = self.spot(x0, span, spawn); self.add_prop(1, x); },
            4 => for _ in 0..3 { let x = self.spot(x0, span, spawn); let y = self.surf(x) - 2.0; self.mines.push(Mine { x, y, owner: -1, age: 9.0, dead: false }); },
            5 => { let x = at(0.3 + self.r.next() * 0.4); let ax = if self.r.next() < 0.5 { -150.0 } else { 150.0 }; self.fans.push(Fan { x0: x - 30.0, x1: x + 30.0, y0: 30.0, y1: 300.0, ax }); }
            6 => for _ in 0..2 { let x = self.spot(x0, span, spawn); let y = self.surf(x); let phase = self.r.next() * 4.0; self.vents.push(Vent { x, y, period: 4.0, phase, on: false }); },
            7 => self.storm = true,
            _ => {}
        }
        { let x = trunc(at(0.42 + self.r.next() * 0.16)) as f64; let kind = if self.r.next() < 0.5 { 0 } else { 1 }; self.stations.push(Station { x, kind, next: 5.0, crate_id: None }); }
        self.spawn_x = [at(spawn[0]), at(spawn[1])]; self.island = [x0, x1];
    }
    fn spot(&mut self, x0: f64, span: f64, spawn: [f64; 2]) -> f64 {
        for _ in 0..20 { let u = 0.08 + self.r.next() * 0.84; let x = trunc(x0 + u * span) as f64; if (u - spawn[0]).abs() > 0.07 && (u - spawn[1]).abs() > 0.07 && self.surf(x) < (H - 20) as f64 { return x; } }
        trunc(x0 + 0.5 * span) as f64
    }
    fn add_prop(&mut self, kind: u8, x: f64) {
        let (r, m, hp) = if kind == 0 { (4.5, 5.0, 8.0) } else { (7.0, 14.0, 1e9) };
        let y = self.surf(x) - r - 1.0;
        self.props.push(Prop { kind, b: Body { x, y, vx: 0.0, vy: 0.0, a: 0.0, w: 0.0, m, i: m * r * r / 2.0 }, r, hp, alive: true });
    }

    fn make_bot(&mut self, build: &[BuildPart], side: usize) -> Bot {
        let mk = |p: &BuildPart, x: i32, y: i32, root: usize, mass: f64| { let def = &PARTS[p.t as usize]; let d = p.dir_deg * PI / 180.0;
            Part { t: p.t, root, mass, gx: if side == 1 { -x } else { x }, gy: y, dir: if side == 1 { PI - d } else { d }, hp: def.hp, cd: 0.0, hit: 0.0, touch: 0, on: false, alive: true, lx: 0.0, ly: 0.0, wx: 0.0, wy: 0.0, sx: 0.0, sy: 0.0, n: 1, bl: 0.0, dn: false } };
        let mut parts: Vec<Part> = Vec::with_capacity(MAXP);
        for p in build { let cs = cells_of(p.t, p.dir_deg); let n = cs.len() as f64; let mut root = mk(p, p.x, p.y, NONE, PARTS[p.t as usize].mass / n); root.n = cs.len() as u8;
            for (ox, oy) in &cs { root.sx += (if side == 1 { -*ox } else { *ox }) as f64 * CELL / n; root.sy += *oy as f64 * CELL / n; } parts.push(root); }
        for (i, p) in build.iter().enumerate() { let cs = cells_of(p.t, p.dir_deg); for k in 1..cs.len() { let m = parts[i].mass; parts.push(mk(p, p.x + cs[k].0, p.y + cs[k].1, i, m)); } }
        let core = parts.iter().position(|p| p.t == CORE).unwrap_or(0);
        let mut b = Bot { side, parts, roots: build.len(), core, b: Body { m: 1.0, i: 1.0, ..Default::default() }, m0: 1.0, i0: 1.0, rad: 1.0, cx: 0.0, cy: 0.0, energy: 0.0, energy_max: 50.0, regen: 8.0, wheels: 0, legs: 0, picked: 0, shield: 0.0, shield_max: 0.0,
            shield_on: false, shield_t: 0.0, shield_busy: false, grounded: false, jump_cd: 0.0, coyote: 0, boosts: 2, boost_t: 0.0, land_t: -9.0, alive: true, cause: 0, dirty: false, shield_want: false, act: Act::default(), fired: 0 };
        recompute(&mut b, true); b.shield = b.shield_max; b.energy = b.energy_max;
        let mut low = 0.0f64; for p in &b.parts { low = low.max(p.ly); }
        b.b.x = self.spawn_x[side]; b.b.y = self.surf(b.b.x) - low - PR - 3.0;
        parts_world(&mut b); b
    }
}

fn recompute(b: &mut Bot, first: bool) {
    let mut grid = [NONE; 45]; let key = |gx: i32, gy: i32| ((gy + 2) * 9 + gx + 4) as usize;
    for (i, p) in b.parts.iter().enumerate() { if p.alive { grid[key(p.gx, p.gy)] = i; } }
    if b.parts[b.core].alive {
        let mut reach = [false; MAXP + 1]; let mut stack = vec![b.core];
        while let Some(i) = stack.pop() { if reach[i] { continue; } reach[i] = true; let (gx, gy) = (b.parts[i].gx, b.parts[i].gy);
            for (ax, ay) in [(1, 0), (-1, 0), (0, 1), (0, -1)] { let (nx, ny) = (gx + ax, gy + ay); if nx.abs() <= 4 && ny.abs() <= 2 { let q = grid[key(nx, ny)]; if q != NONE { stack.push(q); } } } }
        for i in 0..b.parts.len() { if b.parts[i].alive && !reach[i] { b.parts[i].alive = false; } }
    }
    let (mut m, mut cx, mut cy, mut sh) = (0.0, 0.0, 0.0, 0.0); let (mut bat, mut wh, mut lg) = (0, 0, 0);
    for p in &b.parts { if p.alive { m += p.mass; cx += p.mass * p.gx as f64 * CELL; cy += p.mass * p.gy as f64 * CELL; if p.t == BUBBLE { sh += 40.0; } if p.t == BATTERY { bat += 1; } if p.t == WHEEL { wh += 1; } if p.t == LEG && p.root == NONE { lg += 1; } } }
    if m <= 0.0 { m = 1.0; }
    cx /= m; cy /= m;
    if !first { let (ox, oy) = (cx - b.cx, cy - b.cy); let (c, s) = (b.b.a.cos(), b.b.a.sin()); let (wx, wy) = (ox * c - oy * s, ox * s + oy * c); b.b.vx -= b.b.w * wy; b.b.vy += b.b.w * wx; b.b.x += wx; b.b.y += wy; }
    b.cx = cx; b.cy = cy;
    let (mut i, mut rad) = (0.0, 0.0f64);
    for p in b.parts.iter_mut() { if p.alive { p.lx = p.gx as f64 * CELL - cx; p.ly = p.gy as f64 * CELL - cy; let d2 = p.lx * p.lx + p.ly * p.ly; i += p.mass * (d2 + PR * PR / 2.0); rad = rad.max(d2.sqrt()); } }
    b.m0 = m; b.b.m = m; b.i0 = i.max(1.0); b.b.i = b.i0; b.rad = rad + PR; b.shield_max = sh; b.shield = b.shield.min(sh); b.dirty = false;
    b.energy_max = 50.0 + 50.0 * bat as f64; b.regen = 8.0 + 3.0 * bat as f64; b.energy = b.energy.min(b.energy_max); b.wheels = wh; b.legs = lg;
}
fn parts_world(b: &mut Bot) { let (c, s) = (b.b.a.cos(), b.b.a.sin()); let (x, y) = (b.b.x, b.b.y); for p in b.parts.iter_mut() { if p.alive { p.wx = x + p.lx * c - p.ly * s; p.wy = y + p.lx * s + p.ly * c; } } }

fn damage(f: &mut Fight, bi: usize, pi: usize, mut d: f64, from: i32) {
    let b = &mut f.bots[bi]; let mut pi = pi;
    if b.parts[pi].root != NONE { pi = b.parts[pi].root; }
    // Armor, plates, and balloons take hits themselves until they break/pop. Hits on other limbs transfer 0.7x to the core; direct core hits deal 1.0x.
    if b.parts[pi].t != ARMOR && b.parts[pi].t != PLATE && b.parts[pi].t != BALLOON { if b.parts[pi].t != CORE { d *= 0.7; } pi = b.core; }
    if !b.parts[pi].alive || d <= 0.0 || !b.alive { return; }
    if b.shield_on && b.shield > 0.0 { let a = b.shield.min(d); b.shield -= a; d -= a; if d <= 0.0 { return; } }
    b.parts[pi].hp -= d; if from >= 0 && from as usize != b.side { f.dmg[from as usize] += d; }
    if b.parts[pi].hp <= 0.0 {
        b.parts[pi].alive = false; b.dirty = true;
        if b.parts[pi].n > 1 { for q in b.parts.iter_mut() { if q.root == pi { q.alive = false; } } }
        if b.parts[pi].t == CORE { b.alive = false; b.cause = 1; }
    }
}

// One circle of a body against the terrain. Returns (contact, fall damage).
fn hit_terrain(t: &[u8], dxs: &[f64; 8], dys: &[f64; 8], b: &mut Body, cx: f64, cy: f64, rad: f64, mu: f64, drive: f64) -> (bool, f64) {
    let (mut nx, mut ny, mut c) = (0.0, 0.0, 0); let mut mu = mu;
    for k in 0..8 { if sol(t, cx + dxs[k] * rad, cy + dys[k] * rad) { nx -= dxs[k]; ny -= dys[k]; c += 1; } }
    let cs = sol(t, cx, cy);
    if c == 0 && !cs { return (false, 0.0); }
    let l = hyp(nx, ny);
    if l < 1e-3 { nx = 0.0; ny = -1.0; } else { nx /= l; ny /= l; }
    let mut tt = 0.0; let depth;
    if cs { while tt < 14.0 && sol(t, cx + nx * tt, cy + ny * tt) { tt += 1.0; } depth = rad + tt; }
    else { while tt < rad && !sol(t, cx - nx * tt, cy - ny * tt) { tt += 0.5; } depth = rad - tt; }
    if depth <= 0.0 { return (false, 0.0); }
    let corr = 0f64.max(depth - 0.15) * 0.4; b.x += nx * corr; b.y += ny * corr;
    let (px, py) = (cx - nx * rad, cy - ny * rad); let (rx, ry) = (px - b.x, py - b.y);
    let (mut vpx, mut vpy) = (b.vx - b.w * ry, b.vy + b.w * rx);
    let vn = vpx * nx + vpy * ny; let rn = rx * ny - ry * nx; let kn = 1.0 / b.m + rn * rn / b.i;
    let mut j = 0.0; let mut dmg = 0.0;
    if vn < 0.0 { j = -(1.0 + if vn < -70.0 { 0.3 } else { 0.0 }) * vn / kn; if vn < -150.0 { dmg = (-vn - 150.0) * 0.1; } }
    if j != 0.0 { b.vx += j * nx / b.m; b.vy += j * ny / b.m; b.w += rn * j / b.i; }
    let (tx, ty) = (-ny, nx); vpx = b.vx - b.w * ry; vpy = b.vy + b.w * rx;
    let vt = vpx * tx + vpy * ty - drive; let rt = rx * ty - ry * tx; let kt = 1.0 / b.m + rt * rt / b.i;
    let iy = clamp(cy - ny * (rad + 1.0), 0.0, (H - 1) as f64).floor() as i32; let ix = clamp(cx - nx * (rad + 1.0), 0.0, (W - 1) as f64).floor() as i32;
    if t[(iy * W + ix) as usize] == 4 { mu *= 0.2; } // ice
    let mx = mu * (j + b.m * GRAV * DT * 0.5); let jt = clamp(-vt / kt, -mx, mx);
    b.vx += jt * tx / b.m; b.vy += jt * ty / b.m; b.w += rt * jt / b.i;
    (true, dmg)
}

#[derive(Clone, Copy, PartialEq)]
enum Ref { Bot(usize), Prop(usize) }
fn body(f: &mut Fight, r: Ref) -> &mut Body { match r { Ref::Bot(i) => &mut f.bots[i].b, Ref::Prop(i) => &mut f.props[i].b } }
const T_KEG: u8 = 100; const T_BOULDER: u8 = 101;

// Two circles of two bodies (bot parts or props). n points from B to A.
fn circle_hit(f: &mut Fight, ra: Ref, pa: Option<usize>, rb: Ref, pb: Option<usize>, nx: f64, ny: f64, depth: f64, px: f64, py: f64) {
    let mut a = *body(f, ra); let mut b = *body(f, rb);
    let wa = (1.0 / a.m) / (1.0 / a.m + 1.0 / b.m); let c = depth * 0.5;
    a.x += nx * c * wa; a.y += ny * c * wa; b.x -= nx * c * (1.0 - wa); b.y -= ny * c * (1.0 - wa);
    let (rax, ray_, rbx, rby) = (px - a.x, py - a.y, px - b.x, py - b.y);
    let vn = ((a.vx - a.w * ray_) - (b.vx - b.w * rby)) * nx + ((a.vy + a.w * rax) - (b.vy + b.w * rbx)) * ny;
    if vn >= 0.0 { *body(f, ra) = a; *body(f, rb) = b; return; }
    let ca = rax * ny - ray_ * nx; let cb = rbx * ny - rby * nx; let k = 1.0 / a.m + ca * ca / a.i + 1.0 / b.m + cb * cb / b.i;
    let ty = |f: &Fight, r: Ref, p: Option<usize>| match (r, p) { (Ref::Bot(i), Some(pi)) => f.bots[i].parts[pi].t, (Ref::Prop(i), _) => if f.props[i].kind == 0 { T_KEG } else { T_BOULDER }, _ => 255 };
    let (ta, tb) = (ty(f, ra, pa), ty(f, rb, pb)); let closing = -vn;
    let j = 1.2 * closing / k;
    imp(&mut a, j * nx, j * ny, px, py); imp(&mut b, -j * nx, -j * ny, px, py);
    *body(f, ra) = a; *body(f, rb) = b;
    special(f, ra, pa, rb, pb, -nx, -ny, ta, closing, px, py);
    special(f, rb, pb, ra, pa, nx, ny, tb, closing, px, py);
}
fn special(f: &mut Fight, x: Ref, xp: Option<usize>, y: Ref, yp: Option<usize>, sx: f64, _sy: f64, tx: u8, closing: f64, px: f64, py: f64) {
    if let (Ref::Bot(yi), Some(ypi)) = (y, yp) {
        if tx == SPIKE && closing > 25.0 { if let (Ref::Bot(xi), Some(xpi)) = (x, xp) { if f.bots[xi].parts[xpi].hit <= 0.0 { f.bots[xi].parts[xpi].hit = 0.35; let side = f.bots[xi].side as i32; damage(f, yi, ypi, 40f64.min(8.0 + (closing - 25.0) * 0.5), side); } } }
        if tx == T_BOULDER && closing > 40.0 { damage(f, yi, ypi, (closing - 40.0) * 0.5, -1); }
        if tx == DRILL { if let (Ref::Bot(xi), Some(xpi)) = (x, xp) { let r = f.bots[xi].parts[xpi].root; let on = if r != NONE { f.bots[xi].parts[r].on } else { f.bots[xi].parts[xpi].on }; if on { let side = f.bots[xi].side as i32; damage(f, yi, ypi, 30.0 * DT, side); } } }
    }
    if let (Ref::Bot(xi), Some(xpi)) = (x, xp) {
        if f.bots[xi].parts[xpi].hit <= 0.0 && closing > 8.0 && tx == SCOOP { f.bots[xi].parts[xpi].hit = 0.6; imp(body(f, y), sx * 800.0, -3200.0, px, py); }
    }
    if tx == T_KEG && closing > 110.0 { if let Ref::Prop(i) = x { if f.props[i].alive { f.props[i].alive = false; let (bx, by) = (f.props[i].b.x, f.props[i].b.y); f.booms.push(Boom { x: bx, y: by, r: 20.0, d: 22.0, k: 2000.0, owner: -1, delay: 0.0 }); } } }
}

// How much of a blast at (x, y) reaches part pi: armor and plates in the way block most of it, anything else a little.
fn shade(b: &Bot, pi: usize, x: f64, y: f64) -> f64 {
    let p = &b.parts[pi]; let (dx, dy) = (p.wx - x, p.wy - y); let l2 = dx * dx + dy * dy; if l2 < 1.0 { return 1.0; }
    let me = if p.root != NONE { p.root } else { pi }; let mut k = 1.0;
    for (i, q) in b.parts.iter().enumerate() { if !q.alive || i == me || q.root == me { continue; }
        let t = ((q.wx - x) * dx + (q.wy - y) * dy) / l2; if t <= 0.0 || t >= 1.0 { continue; }
        let (ex, ey) = (x + dx * t - q.wx, y + dy * t - q.wy); if ex * ex + ey * ey < 7.0 { if q.t == ARMOR || q.t == PLATE { return 0.3; } k = 0.7; } }
    k
}

fn explode(f: &mut Fight, x: f64, y: f64, r: f64, d: f64, k: f64, owner: i32) {
    crater(&mut f.terrain, x, y, r * 0.8);
    for bi in 0..2 {
        if !f.bots[bi].alive || hyp(f.bots[bi].b.x - x, f.bots[bi].b.y - y) > r + f.bots[bi].rad + PR { continue; }
        let (mut best, mut bp) = (0.0, NONE);
        for pi in 0..f.bots[bi].parts.len() {
            let p = f.bots[bi].parts[pi]; if !p.alive { continue; }
            let fall = 1.0 - hyp(p.wx - x, p.wy - y) / (r + PR); if fall <= 0.0 { continue; }
            if fall > best { best = fall; bp = pi; }
            let b = &mut f.bots[bi]; let rt = if p.root != NONE { p.root } else { pi }; let kk = fall * shade(b, pi, x, y);
            let soak = if b.parts[rt].t == ARMOR || b.parts[rt].t == PLATE || b.parts[rt].t == BALLOON { rt } else { b.core }; if kk > b.parts[soak].bl { b.parts[soak].bl = kk; }
        }
        for pi in 0..f.bots[bi].parts.len() { let kk = f.bots[bi].parts[pi].bl; if kk > 0.0 { f.bots[bi].parts[pi].bl = 0.0; damage(f, bi, pi, d * kk, owner); } }
        if bp != NONE {
            let b = &mut f.bots[bi]; let (mut nx, mut ny) = (b.b.x - x, b.b.y - y); let mut l = hyp(nx, ny); if l == 0.0 { l = 1.0; } nx /= l; ny = ny / l - 0.4; let mut l2 = hyp(nx, ny); if l2 == 0.0 { l2 = 1.0; }
            let (qx, qy) = ((b.parts[bp].wx + b.b.x) / 2.0, (b.parts[bp].wy + b.b.y) / 2.0); imp(&mut b.b, nx / l2 * k * best, ny / l2 * k * best, qx, qy);
        }
    }
    for i in 0..f.props.len() {
        if !f.props[i].alive { continue; }
        let q = &mut f.props[i]; let dd = hyp(q.b.x - x, q.b.y - y); let fall = 1.0 - dd / (r + q.r); if fall <= 0.0 { continue; }
        let l = if dd == 0.0 { 1.0 } else { dd }; let (qx, qy) = (q.b.x, q.b.y); imp(&mut q.b, (qx - x) / l * k * 0.25 * fall, ((qy - y) / l - 0.4) * k * 0.25 * fall, qx, qy);
        if q.kind == 0 { q.hp -= d * fall; if q.hp <= 0.0 { q.alive = false; f.booms.push(Boom { x: qx, y: qy, r: 20.0, d: 22.0, k: 2000.0, owner, delay: 0.12 }); } }
    }
    for i in 0..f.mines.len() { let m = f.mines[i]; if !m.dead && hyp(m.x - x, m.y - y) < r { f.mines[i].dead = true; f.booms.push(Boom { x: m.x, y: m.y, r: 16.0, d: 28.0, k: 1800.0, owner: m.owner, delay: 0.1 }); } }
}

pub fn lob_speed(pw: f64) -> f64 { 60.0 + 270.0 * pw }
/// The working end of a part: the far cell of a long part, else the part itself.
pub fn tip(b: &Bot, pi: usize) -> (f64, f64) { let p = &b.parts[pi]; if PARTS[p.t as usize].shape != 2 { return (p.wx, p.wy); } let (c, s) = (b.b.a.cos(), b.b.a.sin()); (p.wx + 2.0 * (p.sx * c - p.sy * s), p.wy + 2.0 * (p.sx * s + p.sy * c)) }

fn fire(f: &mut Fight, bi: usize, pi: usize, ang: f64, pw: f64, u: Use) -> bool {
    let fi = 1 - bi; let (c, s) = (ang.cos(), ang.sin()); let p = f.bots[bi].parts[pi]; let (ox, oy) = tip(&f.bots[bi], pi); let (mx, my) = (ox + c * 5.0, oy + s * 5.0); let side = f.bots[bi].side as i32;
    let shell = |f: &mut Fight, kind: u8, speed: f64, fuse: f64| { let b = &mut f.bots[bi]; let sh = Shell { kind, x: mx, y: my, vx: b.b.vx + c * speed, vy: b.b.vy + s * speed, owner: side, age: 0.0, fuse, src: pi };
        let kick = if p.t == LOBBER { 250.0 + 450.0 * pw } else { 300.0 }; imp(&mut b.b, -c * kick, -s * kick, p.wx, p.wy); f.shells.push(sh); };
    match p.t {
        LOBBER => shell(f, S_SHELL, lob_speed(pw), 0.0),
        GRENADE => shell(f, S_GRENADE, lob_speed(pw), 2.5),
        HOOK => shell(f, S_HOOK, 380.0, 0.0),
        ICER => {
            let a = if u.aim.is_finite() { u.aim } else if side == 1 { PI } else { 0.0 }; let d = 16.0 + 24.0 * pw; let b = &f.bots[bi];
            let gx = (b.b.x + a.cos() * (b.rad + d) + 0.5).floor() as i32; let gy = (b.b.y + a.sin() * (b.rad + d) + 0.5).floor() as i32; let mut made = 0;
            let base = floor_at(&f.terrain, gx as f64, (gy - 15) as f64) as i32;
            if a.sin() > 0.35 && base - gy < 110 {
                for x in gx - 16..gx + 16 {
                    let fy = floor_at(&f.terrain, x as f64, (base - 16) as f64) as i32; if fy >= H { continue; }
                    for y in fy - 2..fy + 4 {
                        if x < 0 || x >= W || y < 0 || y >= H { continue; }
                        let t = f.terrain[(y * W + x) as usize]; if t == 2 || t == 4 { continue; }
                        let mut free = true; let (xf, yf) = (x as f64, y as f64);
                        for o in &f.bots { if o.alive && (o.b.x - xf).abs() < o.rad + 2.0 && (o.b.y - yf).abs() < o.rad + 2.0 { for q in &o.parts { if q.alive && (q.wx - xf).abs() < PR + 1.0 && (q.wy - yf).abs() < PR + 1.0 { free = false; break; } } } }
                        if free && (t == 1 || t == 3 || y >= fy - 1) { f.terrain[(y * W + x) as usize] = 4; made += 1; }
                    }
                }
            } else {
                let top = if base - gy < 110 { base - 28 } else { gy - 14 };
                for x in gx - 4..gx + 4 { for y in top..top + 28 {
                    if x < 0 || x >= W || y < 0 || y >= H || f.terrain[(y * W + x) as usize] != 0 { continue; }
                    let mut free = true; let (xf, yf) = (x as f64, y as f64);
                    for o in &f.bots { if o.alive && (o.b.x - xf).abs() < o.rad + 2.0 && (o.b.y - yf).abs() < o.rad + 2.0 { for q in &o.parts { if q.alive && (q.wx - xf).abs() < PR + 1.0 && (q.wy - yf).abs() < PR + 1.0 { free = false; break; } } } }
                    if free { f.terrain[(y * W + x) as usize] = 4; made += 1; }
                } }
            }
            if made == 0 { return false; }
        }
        GLOVE => {
            for (qi, q) in f.bots[bi].parts.iter().enumerate() { if q.alive && qi != pi && hyp(q.wx - (p.wx + c * 6.0), q.wy - (p.wy + s * 6.0)) < 3.5 { return true; } } // its own part is in the way
            let (qx, qy) = (mx + c * 8.0, my + s * 8.0); let mut hit = false;
            if f.bots[fi].alive { for qi in 0..f.bots[fi].parts.len() { let q = f.bots[fi].parts[qi]; if q.alive && hyp(q.wx - qx, q.wy - qy) < 11.0 { imp(&mut f.bots[fi].b, c * 5000.0, s * 5000.0 - 1300.0, q.wx, q.wy); damage(f, fi, qi, 14.0, side); hit = true; break; } } }
            for q in f.props.iter_mut() { if q.alive && hyp(q.b.x - qx, q.b.y - qy) < 9.0 + q.r { let (x, y) = (q.b.x, q.b.y); imp(&mut q.b, c * 2500.0, s * 2500.0 - 600.0, x, y); hit = true; } }
            let k = if hit { 1500.0 } else { 400.0 }; imp(&mut f.bots[bi].b, -c * k, -s * k, p.wx, p.wy);
        }
        GIRDER => {
            let a = if u.aim.is_finite() { u.aim } else if side == 1 { PI } else { 0.0 };
            let gx = (f.bots[bi].b.x + a.cos() * 30.0 + 0.5).floor() as i32; let gy = (f.bots[bi].b.y + a.sin() * 30.0 + 0.5).floor() as i32;
            let ba = if a.sin() < -0.35 { a + PI / 2.0 } else { let ca = if a.cos() >= 0.0 { a } else { wrap(a - PI) }; clamp(ca, -0.55, 0.55) };
            let (bc, bs) = (ba.cos(), ba.sin());
            for ui in -36..=36 { for vi in -3..=3 {
                let (u_, v_) = (ui as f64 * 0.5, vi as f64 * 0.5);
                let x = (gx as f64 + u_ * bc - v_ * bs + 0.5).floor() as i32;
                let y = (gy as f64 + u_ * bs + v_ * bc + 0.5).floor() as i32;
                if x < 0 || x >= W || y < 0 || y >= H || f.terrain[(y * W + x) as usize] != 0 { continue; }
                let mut free = true; for o in &f.bots { if o.alive { for q in &o.parts { if q.alive && (q.wx - x as f64).abs() < PR + 1.0 && (q.wy - y as f64).abs() < PR + 1.0 { free = false; } } } }
                if free { f.terrain[(y * W + x) as usize] = 3; }
            } }
        }
        _ => {}
    }
    true
}

fn hold(f: &mut Fight, bi: usize, pi: usize, ang: f64) {
    let fi = 1 - bi; let (c, s) = (ang.cos(), ang.sin()); let p = f.bots[bi].parts[pi]; let side = f.bots[bi].side as i32;
    let (fx, fy) = tip(&f.bots[bi], pi); let in_cone = |x: f64, y: f64, range: f64, half: f64| -> f64 { let (dx, dy) = (x - fx, y - fy); let d = hyp(dx, dy); if d < range && d > 0.01 && (dx * c + dy * s) / d > half.cos() { d } else { -1.0 } };
    match p.t {
        THRUSTER => { let b = &mut f.bots[bi]; imp(&mut b.b, c * 4000.0 * DT, s * 4000.0 * DT, p.wx, p.wy); }
        BUBBLE => f.bots[bi].shield_want = true,
        FLAMER => {
            let (mut best, mut bd) = (NONE, 1e9); if f.bots[fi].alive { for (qi, q) in f.bots[fi].parts.iter().enumerate() { if q.alive { let d = in_cone(q.wx, q.wy, 38.0, 0.4); if d >= 0.0 && d < bd { bd = d; best = qi; } } } }
            if best != NONE { let dps = if f.bots[fi].parts[best].t == BALLOON { 56.0 } else { 28.0 }; damage(f, fi, best, dps * DT, side); }
            let mut own = NONE; for (qi, q) in f.bots[bi].parts.iter().enumerate() { if q.alive && qi != pi && q.root != pi && in_cone(q.wx, q.wy, 38.0, 0.4) >= 0.0 { own = qi; break; } }
            if own != NONE { damage(f, bi, own, 14.0 * DT, -1); } // its own part is in the flame
            for i in 0..f.props.len() { let q = f.props[i]; if q.alive && q.kind == 0 && in_cone(q.b.x, q.b.y, 38.0, 0.4) >= 0.0 { f.props[i].hp -= 20.0 * DT; if f.props[i].hp <= 0.0 { f.props[i].alive = false; f.booms.push(Boom { x: q.b.x, y: q.b.y, r: 20.0, d: 22.0, k: 2000.0, owner: side, delay: 0.0 }); } } }
            if f.tick % 4 == 0 { let mut t = 6.0; while t < 38.0 { let (x, y) = ((fx + c * t).floor() as i32, (fy + s * t).floor() as i32);
                if x >= 1 && x < W - 1 && y >= 1 && y < H - 1 { let tr = &mut f.terrain; let i = (y * W + x) as usize; let w = W as usize;
                    if tr[i] == 4 || tr[i + 1] == 4 || tr[i - 1] == 4 || tr[i + w] == 4 || tr[i - w] == 4 { for yy in y - 2..=y + 2 { for xx in x - 2..=x + 2 { let k = (yy * W + xx) as usize; if tr[k] == 4 { tr[k] = 0; } } } break; }
                    if tr[i] != 0 { break; } }
                t += 3.0; } }
        }
        DRILL => { let (ox, oy) = tip(&f.bots[bi], pi); let (x, y) = (ox + c * 5.0, oy + s * 5.0); if sol(&f.terrain, x, y) { carve(&mut f.terrain, x, y, 4.5); }
            if f.bots[fi].alive { for qi in 0..f.bots[fi].parts.len() { let q = f.bots[fi].parts[qi]; if q.alive && hyp(q.wx - x, q.wy - y) < 6.0 { damage(f, fi, qi, 30.0 * DT, side); } } } }
        _ => {}
    }
}

fn zone(f: &Fight, x: f64, y: f64, vx: &mut f64, vy: &mut f64, k: f64) {
    for z in &f.fans { if x > z.x0 && x < z.x1 && y > z.y0 && y < z.y1 { *vx += z.ax * k * DT; } }
    for v in &f.vents { if v.on && (x - v.x).abs() < 11.0 && y < v.y + 4.0 && y > v.y - 110.0 { *vy -= 620.0 * k * DT; } }
}

fn step_bot(f: &mut Fight, bi: usize) {
    { let b = &mut f.bots[bi]; b.shield_want = false; if b.jump_cd > 0.0 { b.jump_cd -= DT; } }
    let (mut gyros, mut legs_down) = (0, 0); let wind = f.wind;
    for pi in 0..f.bots[bi].parts.len() {
        if !f.bots[bi].parts[pi].alive { continue; }
        let u;
        { let b = &mut f.bots[bi];
          { let p = &mut b.parts[pi]; if p.cd > 0.0 { p.cd -= DT; } if p.hit > 0.0 { p.hit -= DT; } }
          if b.parts[pi].touch > 0 { b.parts[pi].touch -= 1; if b.parts[pi].t == LEG { let r = if b.parts[pi].root != NONE { b.parts[pi].root } else { pi }; if !b.parts[r].dn { b.parts[r].dn = true; legs_down += 1; } } }
          let p = b.parts[pi];
          if p.t == BALLOON { let fade = clamp((p.wy - 85.0) / 65.0, 0.0, 1.0); imp(&mut b.b, wind * 1.2 * DT, -3.75 * GRAV * fade * DT, p.wx, p.wy); }
          if p.root != NONE { continue; }
          if p.t == GYRO { gyros += 1; }
          b.parts[pi].on = false; u = b.act.uses[pi]; }
        if !u.on { continue; }
        let p = f.bots[bi].parts[pi]; let def = PARTS[p.t as usize]; let md = f.bots[bi].b.a + p.dir; let mut ang = md; let mut pw = 1.0;
        if def.aim && u.aim.is_finite() { ang = md + clamp(wrap(u.aim - md), -SWING, SWING); } if u.power.is_finite() { pw = clamp(u.power, 0.0, 1.0); }
        if f.bots[bi].shield_busy && (def.group == 3 || def.group == 4) { continue; }
        // every active part draws on the one shared battery
        if def.mode == 1 { let need = def.drain * DT; if f.bots[bi].energy >= need { f.bots[bi].energy -= need; f.bots[bi].parts[pi].on = true; hold(f, bi, pi, ang); } }
        else if def.mode == 2 && p.cd <= 0.0 && f.bots[bi].energy >= def.energy && fire(f, bi, pi, ang, pw, u) { let b = &mut f.bots[bi]; b.parts[pi].cd = def.cd; b.energy -= def.energy; b.fired += 1; }
    }
    let drive; let lite;
    { let b = &mut f.bots[bi];
      for p in b.parts.iter_mut() { p.dn = false; }
      b.energy = b.energy_max.min(b.energy + b.regen * DT);
      b.shield_t = if b.shield_want { b.shield_t + DT } else { 0.0 }; b.shield_busy = b.shield_want;
      b.shield_on = b.shield_t >= 0.7 && b.shield > 0.0;
      b.shield = if b.shield_on { b.shield - 4.0 * DT } else if b.shield_want { b.shield } else { b.shield_max.min(b.shield + 4.0 * DT) };
      b.b.vy += GRAV * DT;
      if gyros > 0 { let tgt = if b.act.tilt.is_finite() { b.act.tilt } else { 0.0 }; let want = 60.0 * wrap(tgt - b.b.a) - 10.0 * b.b.w; let g = gyros as f64; b.b.w += clamp(want * b.i0, -g * 150000.0, g * 150000.0) / b.b.i * DT; }
      else { let want = 60.0 * wrap(-b.b.a) - 10.0 * b.b.w; b.b.w += clamp(want * b.i0, -30000.0, 30000.0) / b.b.i * DT; }
      drive = clamp(if b.act.drive.is_finite() { b.act.drive } else { 0.0 }, -1.0, 1.0);
      if b.grounded { b.coyote = 9; } else if b.coyote > 0 { b.coyote -= 1; }
      lite = clamp((20.0 / b.m0).sqrt(), 0.5, 1.1);
      if b.act.jump && (legs_down > 0 || b.coyote > 0) && b.jump_cd <= 0.0 { b.coyote = 0; let j = 170f64.min(1400.0 * legs_down as f64 / b.b.m); b.b.vx += b.b.a.sin() * j + drive * 55.0 * lite; b.b.vy -= b.b.a.cos() * j + if legs_down > 0 { 0.0 } else { 125.0 * lite }; b.jump_cd = 0.5; }
      else if b.act.jump && b.jump_cd <= 0.0 && b.boosts > 0 && b.energy >= 10.0 { b.boosts -= 1; b.energy -= 10.0; b.jump_cd = 0.45; b.b.vy = b.b.vy.min(40.0) - 150.0 * lite; b.b.vx += drive * 60.0 * lite; b.b.w = -4.0 * wrap(b.b.a); }
      if b.grounded && b.boosts < 2 { b.boost_t += DT; if b.boost_t >= 1.5 { b.boosts += 1; b.boost_t = 0.0; } }
      if !b.grounded && b.coyote <= 0 && drive != 0.0 && b.b.vx * drive < 70.0 { b.b.vx += drive * 150.0 * lite * DT; } }
    { let (x, y) = (f.bots[bi].b.x, f.bots[bi].b.y); let (mut vx, mut vy) = (f.bots[bi].b.vx, f.bots[bi].b.vy); zone(f, x, y, &mut vx, &mut vy, 0.3); f.bots[bi].b.vx = vx; f.bots[bi].b.vy = vy; }
    let (wsp, lsp);
    { let b = &mut f.bots[bi];
      b.b.vx *= 0.998; b.b.vy *= 0.999; b.b.w *= 0.985;
      b.b.x += b.b.vx * DT; b.b.y += b.b.vy * DT; b.b.a = wrap(b.b.a + b.b.w * DT); parts_world(b); b.grounded = false;
      wsp = 105.0 * clamp((b.wheels as f64 * 9.0 / b.m0).sqrt(), 0.35, 1.2); lsp = 60.0 * clamp((b.legs as f64 * 9.0 / b.m0).sqrt(), 0.35, 1.2); }
    for _ in 0..2 {
        for pi in 0..f.bots[bi].parts.len() {
            let p = f.bots[bi].parts[pi]; if !p.alive { continue; }
            let mu = if p.t == WHEEL { 1.8 } else if p.t == LEG { 1.4 } else if p.t == SCOOP { 0.12 } else { 0.35 };
            let dv = if p.t == WHEEL { drive * wsp } else if p.t == LEG { drive * lsp } else { 0.0 };
            let (hit, dmg) = hit_terrain(&f.terrain, &f.dxs, &f.dys, &mut f.bots[bi].b, p.wx, p.wy, PR, mu, dv);
            if dmg > 0.0 && f.t - f.bots[bi].land_t > 0.3 { f.bots[bi].land_t = f.t; damage(f, bi, pi, dmg, -1); }
            if hit { f.bots[bi].parts[pi].touch = 4; f.bots[bi].grounded = true; }
        }
        parts_world(&mut f.bots[bi]);
    }
}

fn step_shells(f: &mut Fight) {
    let shells = std::mem::take(&mut f.shells); let mut out: Vec<Shell> = Vec::with_capacity(shells.len() + 8);
    for mut q in shells {
        q.age += DT; let mut dead = false;
        if q.kind != S_HOOK { q.vx += f.wind * DT; q.vy += GRAV * DT; let (mut vx, mut vy) = (q.vx, q.vy); zone(f, q.x, q.y, &mut vx, &mut vy, 1.0); q.vx = vx; q.vy = vy; }
        else if q.age > 0.5 { continue; }
        if q.kind == S_GRENADE && q.age > q.fuse { explode(f, q.x, q.y, 18.0, 48.0, 1500.0, q.owner); continue; }
        let sp = hyp(q.vx, q.vy); let n = 1.max((sp * DT / 2.0).ceil() as i32); let mut i = 0;
        while i < n && !dead {
            i += 1;
            let (ox, oy) = (q.x, q.y); q.x += q.vx * DT / n as f64; q.y += q.vy * DT / n as f64;
            if q.x < -60.0 || q.x > (W + 60) as f64 || q.y > f.goo_y { dead = true; break; }
            let (mut hit_bot, mut hit_part) = (NONE, 0usize); let mut hit_prop = NONE;
            for bi in 0..2 {
                let b = &f.bots[bi];
                if !b.alive || (q.kind == S_HOOK && b.side as i32 == q.owner) { continue; }
                let own = b.side as i32 == q.owner && q.age < 0.3;
                let (dx, dy) = (q.x - b.b.x, q.y - b.b.y); if dx * dx + dy * dy > (b.rad + 8.0) * (b.rad + 8.0) { continue; }
                for (pi, p) in b.parts.iter().enumerate() {
                    if !p.alive || (own && (pi == q.src || p.root == q.src)) { continue; } let (ex, ey) = (q.x - p.wx, q.y - p.wy); let d2 = ex * ex + ey * ey;
                    if p.t == PLATE && d2 < 64.0 && q.owner != b.side as i32 {
                        let pn = b.b.a + p.dir; let (cx, cy) = (pn.cos(), pn.sin()); let vn = q.vx * cx + q.vy * cy;
                        if vn < 0.0 { q.vx = (q.vx - 2.0 * vn * cx) * 0.9; q.vy = (q.vy - 2.0 * vn * cy) * 0.9; q.owner = b.side as i32; q.age = 0.1; hit_bot = NONE; break; }
                    }
                    if d2 < (PR + 1.0) * (PR + 1.0) { hit_bot = bi; hit_part = pi; }
                }
                if hit_bot != NONE { break; }
            }
            if q.kind == S_HOOK && hit_bot == NONE { let me = q.owner as usize; let (mx, my) = (f.bots[me].b.x, f.bots[me].b.y);
                for c in f.crates.iter_mut() { if !c.dead && hyp(q.x - c.x, q.y - c.y) < 8.0 { c.x = mx; c.y = my; c.drop = false; dead = true; break; } } }
            if dead { break; }
            if hit_bot == NONE { for (oi, o) in f.props.iter().enumerate() { if o.alive && hyp(q.x - o.b.x, q.y - o.b.y) < o.r { hit_prop = oi; break; } } }
            let hb = hit_bot != NONE; let hp_ = hit_prop != NONE; let gr = !hb && !hp_ && sol(&f.terrain, q.x, q.y);
            if !hb && !hp_ && !gr { continue; }
            match q.kind {
                S_SHELL => { explode(f, q.x, q.y, 14.0, 36.0, 1000.0, q.owner); dead = true; }
                S_GRENADE => {
                    if hb || hp_ { explode(f, q.x, q.y, 18.0, 48.0, 1500.0, q.owner); dead = true; }
                    else { let (mut nx, mut ny) = (0.0, 0.0); for k in 0..8 { if sol(&f.terrain, q.x + f.dxs[k] * 2.5, q.y + f.dys[k] * 2.5) { nx -= f.dxs[k]; ny -= f.dys[k]; } }
                        let l = hyp(nx, ny); if l < 1e-3 { nx = 0.0; ny = -1.0; } else { nx /= l; ny /= l; }
                        let vn = q.vx * nx + q.vy * ny; q.x = ox; q.y = oy; if vn < 0.0 { q.vx = (q.vx - 1.5 * vn * nx) * 0.75; q.vy = (q.vy - 1.5 * vn * ny) * 0.75; } i = n; }
                }
                _ => { // hook
                    let me = q.owner as usize;
                    if hb { let (mut dx, mut dy) = (f.bots[me].b.x - f.bots[hit_bot].b.x, f.bots[me].b.y - f.bots[hit_bot].b.y); let mut d = hyp(dx, dy); if d == 0.0 { d = 1.0; } dx /= d; dy /= d;
                        let hp = f.bots[hit_bot].parts[hit_part]; imp(&mut f.bots[hit_bot].b, dx * 4500.0, dy * 4500.0 - 1500.0, hp.wx, hp.wy);
                        let (mx, my) = (f.bots[me].b.x, f.bots[me].b.y); imp(&mut f.bots[me].b, -dx * 1500.0, -dy * 1500.0, mx, my); damage(f, hit_bot, hit_part, 6.0, q.owner); }
                    else { let (mut dx, mut dy) = (f.bots[me].b.x - q.x, f.bots[me].b.y - q.y); let mut d = hyp(dx, dy); if d == 0.0 { d = 1.0; } dx /= d; dy /= d;
                        if hp_ { let o = &mut f.props[hit_prop]; let (x, y) = (o.b.x, o.b.y); imp(&mut o.b, dx * 1500.0, dy * 1500.0 - 500.0, x, y); }
                        else if f.bots[me].alive { let (mx, my) = (f.bots[me].b.x, f.bots[me].b.y); imp(&mut f.bots[me].b, -dx * 3200.0, -dy * 3200.0 - 900.0, mx, my); } }
                    dead = true;
                }
            }
        }
        if !dead { out.push(q); }
    }
    f.shells = out;
}

fn step_props(f: &mut Fight) {
    for qi in 0..f.props.len() {
        if !f.props[qi].alive { continue; }
        { let (x, y) = (f.props[qi].b.x, f.props[qi].b.y); let (mut vx, mut vy) = (f.props[qi].b.vx, f.props[qi].b.vy + GRAV * DT); zone(f, x, y, &mut vx, &mut vy, 1.0);
          let q = &mut f.props[qi]; q.b.vx = vx * 0.998; q.b.vy = vy; q.b.w *= 0.995; q.b.x += q.b.vx * DT; q.b.y += q.b.vy * DT; q.b.a += q.b.w * DT; }
        for _ in 0..2 { let q = f.props[qi]; hit_terrain(&f.terrain, &f.dxs, &f.dys, &mut f.props[qi].b, q.b.x, q.b.y, q.r, if q.kind == 1 { 0.4 } else { 0.5 }, 0.0); }
        { let q = &mut f.props[qi]; if q.b.y > f.goo_y || q.b.x < -40.0 || q.b.x > (W + 40) as f64 { q.alive = false; } }
        for bi in 0..2 {
            let q = f.props[qi];
            if !f.bots[bi].alive || hyp(f.bots[bi].b.x - q.b.x, f.bots[bi].b.y - q.b.y) > f.bots[bi].rad + q.r { continue; }
            for pi in 0..f.bots[bi].parts.len() {
                let p = f.bots[bi].parts[pi]; let q = f.props[qi]; if !p.alive || !q.alive { continue; }
                let (dx, dy) = (p.wx - q.b.x, p.wy - q.b.y); let d = hyp(dx, dy); let rr = PR + q.r;
                if d < rr && d > 1e-3 { circle_hit(f, Ref::Bot(bi), Some(pi), Ref::Prop(qi), None, dx / d, dy / d, rr - d, q.b.x + dx / d * q.r, q.b.y + dy / d * q.r); }
            }
        }
    }
}

fn bot_bot(f: &mut Fight) {
    let r = f.bots[0].rad + f.bots[1].rad; if (f.bots[0].b.x - f.bots[1].b.x).powi(2) + (f.bots[0].b.y - f.bots[1].b.y).powi(2) > r * r { return; }
    for ai in 0..f.bots[0].parts.len() {
        if !f.bots[0].parts[ai].alive { continue; }
        for bi in 0..f.bots[1].parts.len() {
            let (pa, pb) = (f.bots[0].parts[ai], f.bots[1].parts[bi]); if !pb.alive { continue; }
            let (dx, dy) = (pa.wx - pb.wx, pa.wy - pb.wy); let d2 = dx * dx + dy * dy; if d2 >= 36.0 || d2 < 1e-6 { continue; }
            let d = d2.sqrt(); circle_hit(f, Ref::Bot(0), Some(ai), Ref::Bot(1), Some(bi), dx / d, dy / d, 6.0 - d, (pa.wx + pb.wx) / 2.0, (pa.wy + pb.wy) / 2.0);
        }
    }
}

pub fn step(f: &mut Fight) {
    if f.result.is_some() { return; }
    f.tick += 1; let t = f.tick as f64 * DT; f.t = t;
    if t > f.flood_at { f.goo_y -= 6.5 * DT; }
    for i in 0..f.vents.len() { let v = f.vents[i]; f.vents[i].on = ((t + v.phase) % v.period) < 0.6; if !sol(&f.terrain, v.x, v.y + 2.0) { f.vents[i].y = floor_at(&f.terrain, v.x, v.y - 4.0).min(H as f64); } }
    if f.storm && f.tick % (6 * HZ) == 0 {
        let mut top = usize::MAX; for bi in 0..2 { if f.bots[bi].alive && (top == usize::MAX || f.bots[bi].parts[f.bots[bi].core].wy < f.bots[top].parts[f.bots[top].core].wy) { top = bi; } }
        if top != usize::MAX { let mut p = usize::MAX; for (qi, q) in f.bots[top].parts.iter().enumerate() { if q.alive && (p == usize::MAX || q.wy < f.bots[top].parts[p].wy) { p = qi; } } if p != usize::MAX { damage(f, top, p, 18.0, -1); } }
    }
    if f.tick % (10 * HZ) == 6 * HZ { let x = f.island[0] + 30.0 + f.r.next() * (f.island[1] - f.island[0] - 60.0); let kind = if f.r.next() < 0.5 { 0 } else { 1 }; let id = f.next_crate; f.next_crate += 1; f.crates.push(Crate { x, y: -5.0, kind, drop: true, dead: false, id }); }
    for si in 0..f.stations.len() {
        let st = f.stations[si];
        if let Some(id) = st.crate_id { if !f.crates.iter().any(|c| c.id == id && !c.dead) { f.stations[si].crate_id = None; f.stations[si].next = t + 10.0; } }
        let st = f.stations[si];
        if st.crate_id.is_none() && t >= st.next { let y = f.surf(st.x); if y < f.goo_y - 6.0 { let id = f.next_crate; f.next_crate += 1; f.crates.push(Crate { x: st.x, y: y - 5.0, kind: st.kind, drop: false, dead: false, id }); f.stations[si].crate_id = Some(id); } else { f.stations[si].next = 1e9; } }
    }
    for bi in 0..2 { if f.bots[bi].alive { step_bot(f, bi); } }
    step_props(f);
    if f.bots[0].alive && f.bots[1].alive { bot_bot(f); parts_world(&mut f.bots[0]); parts_world(&mut f.bots[1]); }
    step_shells(f);
    for mi in 0..f.mines.len() {
        if f.mines[mi].dead { continue; } f.mines[mi].age += DT;
        let m = f.mines[mi]; if !sol(&f.terrain, m.x, m.y + 2.0) { f.mines[mi].y += 70.0 * DT; } if f.mines[mi].y > f.goo_y { f.mines[mi].dead = true; continue; }
        let m = f.mines[mi]; if m.age < 1.0 { continue; }
        for bi in 0..2 {
            let b = &f.bots[bi]; if !b.alive || b.side as i32 == m.owner || hyp(b.b.x - m.x, b.b.y - m.y) > b.rad + 10.0 { continue; }
            if b.parts.iter().any(|p| p.alive && hyp(p.wx - m.x, p.wy - m.y) < 9.0) { f.mines[mi].dead = true; f.booms.push(Boom { x: m.x, y: m.y, r: 16.0, d: 28.0, k: 1800.0, owner: m.owner, delay: 0.0 }); break; }
        }
    }
    for ci in 0..f.crates.len() {
        if f.crates[ci].dead { continue; }
        let c = f.crates[ci]; if !sol(&f.terrain, c.x, c.y + 4.0) { f.crates[ci].y += if c.drop { 35.0 } else { 90.0 } * DT; } if f.crates[ci].y > f.goo_y { f.crates[ci].dead = true; continue; }
        let c = f.crates[ci];
        for bi in 0..2 { let b = &mut f.bots[bi]; if b.alive && hyp(b.b.x - c.x, b.b.y - c.y) < b.rad + 6.0 {
            f.crates[ci].dead = true; b.picked += 1; let core = b.core;
            match c.kind {
                0 => { b.parts[core].hp = PARTS[CORE as usize].hp.min(b.parts[core].hp + 45.0); for (i, p) in b.parts.iter_mut().enumerate() { if p.alive && i != core { p.hp = PARTS[p.t as usize].hp.min(p.hp + 15.0); } } }
                _ => { b.energy = b.energy_max; b.boosts = 2; }
            }
            break; } }
    }
    if !f.booms.is_empty() { let cur = std::mem::take(&mut f.booms); for mut bm in cur { bm.delay -= DT; if bm.delay <= 0.0 { explode(f, bm.x, bm.y, bm.r, bm.d, bm.k, bm.owner); } else { f.booms.push(bm); } } }
    if f.tick % 30 == 0 { f.mines.retain(|m| !m.dead); f.crates.retain(|c| !c.dead); f.props.retain(|p| p.alive); }
    for bi in 0..2 {
        if !f.bots[bi].alive { continue; }
        let c = f.bots[bi].parts[f.bots[bi].core];
        if c.wy > f.goo_y || c.wx < -30.0 || c.wx > (W + 30) as f64 || c.wy > (H + 30) as f64 { f.bots[bi].alive = false; f.bots[bi].cause = 2; }
        if f.bots[bi].alive && f.bots[bi].dirty { recompute(&mut f.bots[bi], false); parts_world(&mut f.bots[bi]); }
    }
    let (a, b) = (f.bots[0].alive, f.bots[1].alive);
    if !a || !b { f.result = Some((if a { 0 } else if b { 1 } else { -1 }, if a { f.bots[1].cause } else { f.bots[0].cause })); }
    else if t >= f.max_t { let d = f.bots[0].parts[f.bots[0].core].hp - f.bots[1].parts[f.bots[1].core].hp; f.result = Some((if d.abs() < 1.0 { -1 } else if d > 0.0 { 0 } else { 1 }, 3)); }
}
