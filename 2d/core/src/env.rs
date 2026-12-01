//! Batched training environment over the sim, behind a C interface (driven from Python with ctypes).
//! Every observation and action is mirrored for side 1, so a policy always sees itself facing right.
use crate::parts::*;
use crate::*;

pub const G: usize = 90; // global features (86 base + storm phase + station x/kind/ready)
pub const OWN_F: usize = 13;
pub const FOE_F: usize = 8;
pub const MAX_OBJ: usize = 24;
pub const OBJ_F: usize = 7;
pub const MAP_C: usize = 4; // dirt, metal, girder, ice
pub const MAP_H: usize = 18;
pub const MAP_W: usize = 32;
pub const PRIV: usize = 12; // privileged critic features (training-only)
pub const ACT: usize = 3 + MAXP * 3; // drive, jump, tilt, then per part: gate, aim bin, power bin
pub const AIM_BINS: i32 = 11;
pub const POW_BINS: i32 = 4;
pub const SKIP: u32 = 6;
pub const REW: usize = 4; // terminal, damage dealt, damage taken, pickups

pub struct Slot { pub f: Option<Fight>, prev_dmg: [f64; 2], prev_pick: [i32; 2] }
pub struct Envs { pub slots: Vec<Slot>, pub builds: Vec<Vec<BuildPart>> }

/// Turn one agent's discrete action row into the sim's action for that bot.
pub fn decode(f: &mut Fight, side: usize, a: &[i8]) {
    let sg = if side == 0 { 1.0 } else { -1.0 };
    let b = &mut f.bots[side];
    b.act.drive = sg * (a[0] as f64 - 1.0);
    b.act.jump = a[1] > 0;
    b.act.tilt = sg * (a[2] as f64 - 2.0) * 0.3;
    for i in 0..MAXP {
        if i >= b.roots { break; }
        let p = b.parts[i]; let (g, ab, pb) = (a[3 + i * 3], a[4 + i * 3] as f64, a[5 + i * 3] as f64);
        let mut u = Use { on: g > 0, aim: f64::NAN, power: f64::NAN };
        if u.on {
            let def = &PARTS[p.t as usize];
            if def.aim {
                // Parameterize directly across the physical turret swing cone [md - SWING, md + SWING].
                // Zero wasted/clamped bins, and hooks can aim freely at terrain, crates, kegs, or foes.
                let md = b.b.a + p.dir;
                u.aim = md + sg * ((ab - 5.0) / 5.0) * SWING;
                u.power = (pb + 1.0) / POW_BINS as f64;
            } else if p.t == ICER || p.t == GIRDER {
                let m = -PI + ab * TAU / AIM_BINS as f64; u.aim = if side == 0 { m } else { PI - m };
                u.power = (pb + 1.0) / POW_BINS as f64;
            }
        }
        b.act.uses[i] = u;
    }
}

fn c1(v: f64) -> f32 { clamp1(v, -1.0, 1.0) }
fn clamp1(v: f64, lo: f64, hi: f64) -> f32 { (if v < lo { lo } else if v > hi { hi } else { v }) as f32 }

fn part_ready(b: &Bot, p: &Part) -> bool {
    let def = &PARTS[p.t as usize];
    if b.shield_busy && (def.group == 3 || def.group == 4) { return false; }
    if def.mode == 2 { p.cd <= 0.0 && b.energy >= def.energy }
    else if def.mode == 1 { b.energy >= def.drain * DT }
    else { false }
}

pub fn observe(
    f: &Fight, side: usize,
    glob: &mut [f32], own: &mut [f32], own_m: &mut [u8],
    foe: &mut [f32], foe_m: &mut [u8], obj: &mut [f32], obj_m: &mut [u8],
    map: &mut [f32], priv_out: &mut [f32],
) {
    let sg = if side == 0 { 1.0 } else { -1.0 };
    let (me, en) = (&f.bots[side], &f.bots[1 - side]);
    let mx = |x: f64| if side == 0 { x } else { W as f64 - x };
    let core_max = PARTS[CORE as usize].hp;
    let mut k = 0; let mut put = |v: f32| { glob[k] = v; k += 1; };
    put((f.t / f.max_t) as f32); put(clamp1((f.flood_at - f.t) / 25.0, -1.0, 1.0)); put((f.goo_y / H as f64) as f32); put((sg * f.wind / 50.0) as f32); put(f.storm as u8 as f32);
    for m in 0..7 { put((f.map_type == m) as u8 as f32); }
    for (i, b) in [me, en].into_iter().enumerate() {
        let alive = b.parts.iter().filter(|p| p.alive).count() as f64 / b.parts.len().max(1) as f64;
        put((mx(b.b.x) / W as f64) as f32); put((b.b.y / H as f64) as f32); put(c1(sg * b.b.vx / 200.0)); put(c1(b.b.vy / 200.0));
        put((sg * b.b.a).sin() as f32); put(b.b.a.cos() as f32); put(c1(sg * b.b.w / 5.0));
        put((b.parts[b.core].hp.max(0.0) / core_max) as f32); put(clamp1(b.m0 / 100.0, 0.0, 2.0)); put((b.energy / 150.0) as f32); put((b.shield / 40.0) as f32); put((b.energy_max / 150.0) as f32); put(clamp1(b.shield_t / 0.7, 0.0, 1.0));
        put(b.grounded as u8 as f32); put(b.shield_on as u8 as f32); put((b.jump_cd.max(0.0) * 2.0) as f32); put(b.boosts as f32 / 2.0); put(alive as f32);
        if i == 1 { put(c1(sg * (b.b.x - me.b.x) / 300.0)); put(c1((b.b.y - me.b.y) / 200.0)); }
    }
    let probe = |x: f64, y: f64, ry: f64| clamp1((floor_at(&f.terrain, x, y - 30.0) - ry) / 100.0, -1.0, 2.5);
    for i in 0..16 { put(probe(me.b.x + sg * (-120.0 + 15.0 * i as f64), me.b.y, me.b.y)); }
    for i in 0..8 { put(probe(en.b.x + sg * (-56.0 + 16.0 * i as f64), en.b.y, en.b.y)); }
    let c = me.parts[me.core];
    for i in 0..8 { let a = i as f64 * TAU / 8.0; put((ray(&f.terrain, c.wx, c.wy, if side == 0 { a } else { PI - a }, 120.0) / 120.0) as f32); }
    let (e0, e1) = if side == 0 { (f.island[0], f.island[1]) } else { (W as f64 - f.island[1], W as f64 - f.island[0]) };
    put(c1((e0 - mx(me.b.x)) / 300.0)); put(c1((e1 - mx(me.b.x)) / 300.0));
    put(clamp1((f.goo_y - me.b.y) / 200.0, -1.0, 2.0)); put(clamp1((f.goo_y - en.b.y) / 200.0, -1.0, 2.0));
    // Storm countdown phase + central power-up station location & timer
    put(if f.storm { ((f.tick % (6 * HZ)) as f32) / (6 * HZ) as f32 } else { 0.0 });
    if let Some(st) = f.stations.first() {
        put(c1(sg * (st.x - me.b.x) / 300.0));
        put(if st.kind == 0 { 1.0 } else { -1.0 });
        put(if st.crate_id.is_some() { 1.0 } else if st.next > 1e8 { 0.0 } else { clamp1(1.0 - (st.next - f.t) / 10.0, 0.0, 1.0) });
    } else {
        put(0.0); put(0.0); put(0.0);
    }
    debug_assert_eq!(k, G);

    for i in 0..MAXP {
        let o = &mut own[i * OWN_F..(i + 1) * OWN_F]; o.fill(0.0); own_m[i] = 0;
        if i >= me.roots || !me.parts[i].alive { continue; }
        let p = &me.parts[i]; let def = &PARTS[p.t as usize]; let d = me.b.a + p.dir; own_m[i] = 1;
        o[0] = p.t as f32 + 1.0; o[1] = (sg * (p.lx + p.sx) / 24.0) as f32; o[2] = ((p.ly + p.sy) / 12.0) as f32; o[3] = c1(sg * (p.wx - me.b.x) / 20.0); o[4] = c1((p.wy - me.b.y) / 20.0);
        o[5] = d.sin() as f32; o[6] = (sg * d.cos()) as f32; o[7] = (p.hp.max(0.0) / def.hp) as f32; o[8] = if def.cd > 0.0 { clamp1(p.cd / def.cd, 0.0, 1.0) } else { 0.0 };
        o[9] = p.n as f32 / 4.0; o[10] = part_ready(me, p) as u8 as f32; o[11] = (p.touch > 0) as u8 as f32; o[12] = p.on as u8 as f32;
    }
    for i in 0..MAXP {
        let o = &mut foe[i * FOE_F..(i + 1) * FOE_F]; o.fill(0.0); foe_m[i] = 0;
        if i >= en.parts.len() || !en.parts[i].alive || !en.alive { continue; }
        let p = &en.parts[i]; let rp = if p.root != usize::MAX { &en.parts[p.root] } else { p }; let def = &PARTS[p.t as usize]; let d = en.b.a + p.dir; foe_m[i] = 1;
        o[0] = p.t as f32 + 1.0; o[1] = clamp1(sg * (p.wx - me.b.x) / 150.0, -2.0, 2.0); o[2] = clamp1((p.wy - me.b.y) / 150.0, -2.0, 2.0); o[3] = d.sin() as f32; o[4] = (sg * d.cos()) as f32;
        o[5] = (rp.hp.max(0.0) / def.hp) as f32; o[6] = part_ready(en, rp) as u8 as f32; o[7] = rp.on as u8 as f32;
    }
    // Loose things in the arena, nearest first.
    let mut cc: Vec<(f64, [f32; OBJ_F])> = Vec::with_capacity(32);
    let mut add = |kind: u8, x: f64, y: f64, vx: f64, vy: f64, owner: i32, extra: f64| {
        let (dx, dy) = (sg * (x - me.b.x), y - me.b.y);
        let own_f = if owner < 0 { 0.0 } else if owner as usize == side { 1.0 } else { -1.0 };
        cc.push((dx * dx + dy * dy, [kind as f32, clamp1(dx / 150.0, -3.0, 3.0), clamp1(dy / 150.0, -3.0, 3.0), c1(sg * vx / 300.0), c1(vy / 300.0), own_f, extra as f32]));
    };
    for q in &f.shells { add(1 + q.kind, q.x, q.y, q.vx, q.vy, q.owner, if q.kind == S_GRENADE { (q.fuse - q.age) / 2.5 } else { 0.0 }); }
    for m in &f.mines { if !m.dead { add(8, m.x, m.y, 0.0, 0.0, m.owner, (m.age < 1.0) as u8 as f64); } }
    for p in &f.props { if p.alive { add(9 + p.kind, p.b.x, p.b.y, p.b.vx, p.b.vy, -1, 0.0); } }
    for q in &f.crates { if !q.dead { add(11 + q.kind, q.x, q.y, 0.0, if q.drop { 35.0 } else { 0.0 }, -1, 0.0); } }
    for z in &f.fans { add(15, (z.x0 + z.x1) / 2.0, me.b.y, 0.0, 0.0, -1, sg * z.ax.signum()); }
    for v in &f.vents { add(16, v.x, v.y, 0.0, 0.0, -1, v.on as u8 as f64); }
    cc.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    for i in 0..MAX_OBJ { let o = &mut obj[i * OBJ_F..(i + 1) * OBJ_F]; if i < cc.len() { o.copy_from_slice(&cc[i].1); obj_m[i] = 1; } else { o.fill(0.0); obj_m[i] = 0; } }

    // 2D coarse terrain vision: [4, 18, 32] = fraction of [dirt, metal, girder, ice] per 20x20 block (sampled every 2px).
    map.fill(0.0);
    let plane = MAP_H * MAP_W;
    for my in 0..MAP_H {
        for mx_i in 0..MAP_W {
            let mut cnt = [0u16; 4];
            for dy in 0..10 {
                let y = (my * 20 + dy * 2) as usize;
                let row = y * W as usize;
                for dx in 0..10 {
                    let rx = mx_i * 20 + dx * 2;
                    let x = if side == 0 { rx } else { (W as usize - 1) - rx };
                    let tv = f.terrain[row + x];
                    if (1..=4).contains(&tv) { cnt[(tv - 1) as usize] += 1; }
                }
            }
            let idx = my * MAP_W + mx_i;
            for ch in 0..4 { map[ch * plane + idx] = cnt[ch] as f32 * 0.01; }
        }
    }

    // Privileged critic-only features (zero runtime cost at export/inference)
    priv_out.fill(0.0);
    let (mut en_weaps, mut en_ready) = (0, 0);
    let (mut me_bal, mut en_bal) = (0, 0);
    let (mut me_arm, mut en_arm) = (0.0, 0.0);
    for i in 0..me.roots {
        let p = &me.parts[i]; if !p.alive { continue; }
        if p.t == BALLOON { me_bal += 1; }
        if p.t == ARMOR || p.t == PLATE { me_arm += p.hp.max(0.0); }
    }
    for i in 0..en.roots {
        let p = &en.parts[i]; if !p.alive { continue; }
        let def = &PARTS[p.t as usize];
        if def.group == 3 || def.group == 4 { en_weaps += 1; if part_ready(en, p) { en_ready += 1; } }
        if p.t == BALLOON { en_bal += 1; }
        if p.t == ARMOR || p.t == PLATE { en_arm += p.hp.max(0.0); }
    }
    priv_out[0] = en_ready as f32 / en_weaps.max(1) as f32;
    priv_out[1] = en.shield_busy as u8 as f32;
    priv_out[2] = clamp1(en.boost_t / 1.5, 0.0, 1.0);
    priv_out[3] = clamp1(me.boost_t / 1.5, 0.0, 1.0);
    priv_out[4] = clamp1(me.m0 / 50.0, 0.0, 2.0);
    priv_out[5] = clamp1(en.m0 / 50.0, 0.0, 2.0);
    priv_out[6] = clamp1(me_bal as f64 / 2.0, 0.0, 2.0);
    priv_out[7] = clamp1(en_bal as f64 / 2.0, 0.0, 2.0);
    priv_out[8] = clamp1(me_arm / 200.0, 0.0, 2.0);
    priv_out[9] = clamp1(en_arm / 200.0, 0.0, 2.0);
    priv_out[10] = c1((me.parts[me.core].hp - en.parts[en.core].hp) / core_max);
    priv_out[11] = c1((en.b.y - me.b.y) / 200.0);
}

#[derive(Clone, Copy)]
struct P<T>(*mut T);
unsafe impl<T> Send for P<T> {}
unsafe impl<T> Sync for P<T> {}
impl<T> P<T> { unsafe fn sl<'a>(self, off: usize, n: usize) -> &'a mut [T] { std::slice::from_raw_parts_mut(self.0.add(off), n) } }

fn par<F: Fn(usize, &mut Slot) + Sync>(e: &mut Envs, threads: i32, fun: F) {
    let n = e.slots.len(); let th = (threads.max(1) as usize).min(n.max(1));
    if th <= 1 { for (i, s) in e.slots.iter_mut().enumerate() { fun(i, s); } return; }
    let per = n.div_ceil(th); let fun = &fun;
    std::thread::scope(|sc| { for (ci, chunk) in e.slots.chunks_mut(per).enumerate() { sc.spawn(move || { for (j, s) in chunk.iter_mut().enumerate() { fun(ci * per + j, s); } }); } });
}

#[no_mangle]
pub extern "C" fn bb_dims(out: *mut i32) {
    let d = [G, MAXP, OWN_F, FOE_F, MAX_OBJ, OBJ_F, ACT, AIM_BINS as usize, POW_BINS as usize, REW, N_PARTS, SKIP as usize, MAP_C, MAP_H, MAP_W, PRIV];
    unsafe { for (i, v) in d.iter().enumerate() { *out.add(i) = *v as i32; } }
}
#[no_mangle]
pub extern "C" fn bb_new(n: i32) -> *mut Envs {
    Box::into_raw(Box::new(Envs { slots: (0..n).map(|_| Slot { f: None, prev_dmg: [0.0; 2], prev_pick: [0; 2] }).collect(), builds: Vec::new() }))
}
/// # Safety
/// `e` must come from `bb_new` and not be used again.
#[no_mangle]
pub unsafe extern "C" fn bb_free(e: *mut Envs) { drop(Box::from_raw(e)); }
/// # Safety
/// The arrays must each hold `n` entries.
#[no_mangle]
pub unsafe extern "C" fn bb_add_build(e: *mut Envs, t: *const u8, x: *const i8, y: *const i8, dir: *const f32, n: i32) -> i32 {
    let e = &mut *e; let v = (0..n as usize).map(|i| BuildPart { t: *t.add(i), x: *x.add(i) as i32, y: *y.add(i) as i32, dir_deg: *dir.add(i) as f64 }).collect();
    e.builds.push(v); e.builds.len() as i32 - 1
}
/// Reset `k` environments. Each row of `cfg` is [env, build A, build B, seed, map (-1 random), no hazards].
/// # Safety
/// `cfg` must hold `k * 6` entries.
#[no_mangle]
pub unsafe extern "C" fn bb_reset(e: *mut Envs, cfg: *const i64, k: i32) {
    let e = &mut *e;
    for r in 0..k as usize { let c = std::slice::from_raw_parts(cfg.add(r * 6), 6);
        let f = Fight::new(&e.builds[c[1] as usize], &e.builds[c[2] as usize], c[3] as u32, c[4] as i32, c[5] != 0);
        e.slots[c[0] as usize] = Slot { f: Some(f), prev_dmg: [0.0; 2], prev_pick: [0; 2] }; }
}
/// Advance every environment by one decision (6 ticks). `actions` is [N,2,ACT] i8; `rewards` [N,2,REW] f32;
/// `dones` [N] u8; `info` [N,4] f32 = winner (-1 draw, 0, 1), cause (1 destroyed, 2 ring-out, 3 time), ticks, map.
/// # Safety
/// The arrays must have the shapes above.
#[no_mangle]
pub unsafe extern "C" fn bb_step(e: *mut Envs, actions: *const i8, rewards: *mut f32, dones: *mut u8, info: *mut f32, threads: i32) {
    let e = &mut *e; let (a, r, d, inf) = (P(actions as *mut i8), P(rewards), P(dones), P(info));
    let core_max = PARTS[CORE as usize].hp;
    par(e, threads, move |i, s| {
        let (a, r, d, inf) = (a, r, d, inf);
        let act = a.sl(i * 2 * ACT, 2 * ACT); let rew = r.sl(i * 2 * REW, 2 * REW); let done = d.sl(i, 1); let info = inf.sl(i * 4, 4);
        rew.fill(0.0); done[0] = 0;
        let Some(f) = s.f.as_mut() else { done[0] = 1; return; };
        if f.result.is_none() { for sd in 0..2 { if f.bots[sd].alive { decode(f, sd, &act[sd * ACT..(sd + 1) * ACT]); } } for _ in 0..SKIP { step(f); if f.result.is_some() { break; } } }
        for sd in 0..2 {
            rew[sd * REW + 1] = ((f.dmg[sd] - s.prev_dmg[sd]) / core_max) as f32; rew[(1 - sd) * REW + 2] = ((f.dmg[sd] - s.prev_dmg[sd]) / core_max) as f32;
            rew[sd * REW + 3] = (f.bots[sd].picked - s.prev_pick[sd]) as f32; s.prev_dmg[sd] = f.dmg[sd]; s.prev_pick[sd] = f.bots[sd].picked;
        }
        if let Some((w, cause)) = f.result {
            done[0] = 1; if w >= 0 { rew[w as usize * REW] = 1.0; rew[(1 - w as usize) * REW] = -1.0; }
            info[0] = w as f32; info[1] = cause as f32; info[2] = f.tick as f32; info[3] = f.map_type as f32;
        }
    });
}
/// Write observations for both sides of every environment.
/// # Safety
/// glob [N,2,G], own [N,2,MAXP,OWN_F], own_m [N,2,MAXP], foe [N,2,MAXP,FOE_F], foe_m [N,2,MAXP],
/// obj [N,2,MAX_OBJ,OBJ_F], obj_m [N,2,MAX_OBJ], map [N,2,MAP_C,MAP_H,MAP_W], priv_out [N,2,PRIV].
#[no_mangle]
pub unsafe extern "C" fn bb_observe(
    e: *mut Envs,
    glob: *mut f32, own: *mut f32, own_m: *mut u8,
    foe: *mut f32, foe_m: *mut u8, obj: *mut f32, obj_m: *mut u8,
    map: *mut f32, priv_out: *mut f32, threads: i32,
) {
    let e = &mut *e;
    let (g, o, om, fo, fm, ob, obm, mp, pv) = (P(glob), P(own), P(own_m), P(foe), P(foe_m), P(obj), P(obj_m), P(map), P(priv_out));
    let map_sz = MAP_C * MAP_H * MAP_W;
    par(e, threads, move |i, s| {
        let (g, o, om, fo, fm, ob, obm, mp, pv) = (g, o, om, fo, fm, ob, obm, mp, pv);
        let Some(f) = s.f.as_ref() else { return; };
        for sd in 0..2 { let j = i * 2 + sd;
            observe(
                f, sd,
                g.sl(j * G, G), o.sl(j * MAXP * OWN_F, MAXP * OWN_F), om.sl(j * MAXP, MAXP),
                fo.sl(j * MAXP * FOE_F, MAXP * FOE_F), fm.sl(j * MAXP, MAXP),
                ob.sl(j * MAX_OBJ * OBJ_F, MAX_OBJ * OBJ_F), obm.sl(j * MAX_OBJ, MAX_OBJ),
                mp.sl(j * map_sz, map_sz), pv.sl(j * PRIV, PRIV),
            );
        }
    });
}
/// Compact state of one fight for cross-checking against the JS sim: tick, goo, then per bot x, y, vx, vy, a, w, core hp, alive; then counts.
/// # Safety
/// `out` must hold 22 doubles.
#[no_mangle]
pub unsafe extern "C" fn bb_state(e: *mut Envs, env: i32, out: *mut f64) {
    let e = &*e; let o = std::slice::from_raw_parts_mut(out, 22); o.fill(0.0);
    let Some(f) = e.slots[env as usize].f.as_ref() else { return; };
    o[0] = f.tick as f64; o[1] = f.goo_y;
    for s in 0..2 { let b = &f.bots[s]; let k = 2 + s * 8; o[k] = b.b.x; o[k + 1] = b.b.y; o[k + 2] = b.b.vx; o[k + 3] = b.b.vy; o[k + 4] = b.b.a; o[k + 5] = b.b.w; o[k + 6] = b.parts[b.core].hp; o[k + 7] = b.alive as u8 as f64; }
    o[18] = f.shells.len() as f64; o[19] = f.props.iter().filter(|p| p.alive).count() as f64; o[20] = f.mines.iter().filter(|m| !m.dead).count() as f64; o[21] = f.crates.iter().filter(|c| !c.dead).count() as f64;
}
/// # Safety
/// `out` must hold W*H bytes.
#[no_mangle]
pub unsafe extern "C" fn bb_terrain(e: *mut Envs, env: i32, out: *mut u8) {
    let e = &*e; if let Some(f) = e.slots[env as usize].f.as_ref() { std::ptr::copy_nonoverlapping(f.terrain.as_ptr(), out, f.terrain.len()); }
}
