use super::*;

fn make_test_creature(armed: bool) -> Vec<CSegDef> {
    let mut parts = Vec::new();
    // 0: core circle
    parts.push(CSegDef {
        shape: 0, parent_idx: -1, jtype: 0, role: 0,
        w: 0.0, h: 0.0, r: 12.0,
        ax: 0.0, ay: 0.0, bx: 0.0, by: 0.0,
        angle_deg: 0.0, min_deg: 0.0, max_deg: 0.0,
        torque: 1.0, speed: 2.0, density: 1.1, bounce: 0.55, grip: 0.30,
        flank: 0.0, chain_pos: 0.0, row_pos: 0.0, depth: 0.0,
        up_mi: -1, dn_mi: -1,
    });
    // 1..=2: left & right propulsor fins (role 0)
    parts.push(CSegDef {
        shape: 1, parent_idx: 0, jtype: 2, role: 0,
        w: 18.0, h: 4.0, r: 0.0,
        ax: -4.0, ay: -10.0, bx: -9.0, by: 0.0,
        angle_deg: -110.0, min_deg: -65.0, max_deg: 65.0,
        torque: 1.1, speed: 2.4, density: 0.95, bounce: 0.50, grip: 0.30,
        flank: -1.0, chain_pos: 0.25, row_pos: 0.0, depth: 0.0,
        up_mi: -1, dn_mi: 2,
    });
    parts.push(CSegDef {
        shape: 1, parent_idx: 0, jtype: 2, role: 0,
        w: 18.0, h: 4.0, r: 0.0,
        ax: -4.0, ay: 10.0, bx: -9.0, by: 0.0,
        angle_deg: 110.0, min_deg: -65.0, max_deg: 65.0,
        torque: 1.1, speed: 2.4, density: 0.95, bounce: 0.50, grip: 0.30,
        flank: 1.0, chain_pos: 0.75, row_pos: 0.0, depth: 0.0,
        up_mi: -1, dn_mi: 3,
    });
    // 3..=4: centerline tail segments (role 0)
    parts.push(CSegDef {
        shape: 1, parent_idx: 0, jtype: 2, role: 0,
        w: 20.0, h: 4.5, r: 0.0,
        ax: -11.0, ay: 0.0, bx: 10.0, by: 0.0,
        angle_deg: 0.0, min_deg: -55.0, max_deg: 55.0,
        torque: 1.2, speed: 2.6, density: 1.0, bounce: 0.55, grip: 0.30,
        flank: 0.0, chain_pos: 0.3, row_pos: 0.0, depth: 0.0,
        up_mi: -1, dn_mi: 3,
    });
    parts.push(CSegDef {
        shape: 1, parent_idx: 3, jtype: 2, role: 0,
        w: 18.0, h: 4.0, r: 0.0,
        ax: -10.0, ay: 0.0, bx: 9.0, by: 0.0,
        angle_deg: 0.0, min_deg: -60.0, max_deg: 60.0,
        torque: 1.0, speed: 2.8, density: 0.9, bounce: 0.55, grip: 0.30,
        flank: 0.0, chain_pos: 0.9, row_pos: 0.0, depth: 0.5,
        up_mi: 2, dn_mi: -1,
    });
    if armed {
        // 5..=6: front pincers (role 1)
        parts.push(CSegDef {
            shape: 1, parent_idx: 0, jtype: 2, role: 1,
            w: 20.0, h: 5.0, r: 0.0,
            ax: 10.0, ay: -7.0, bx: -10.0, by: 0.0,
            angle_deg: -20.0, min_deg: -50.0, max_deg: 50.0,
            torque: 1.4, speed: 2.2, density: 1.5, bounce: 0.75, grip: 0.65,
            flank: -1.0, chain_pos: 0.0, row_pos: 0.0, depth: 0.0,
            up_mi: -1, dn_mi: -1,
        });
        parts.push(CSegDef {
            shape: 1, parent_idx: 0, jtype: 2, role: 1,
            w: 20.0, h: 5.0, r: 0.0,
            ax: 10.0, ay: 7.0, bx: -10.0, by: 0.0,
            angle_deg: 20.0, min_deg: -50.0, max_deg: 50.0,
            torque: 1.4, speed: 2.2, density: 1.5, bounce: 0.75, grip: 0.65,
            flank: 1.0, chain_pos: 0.0, row_pos: 0.0, depth: 0.0,
            up_mi: -1, dn_mi: -1,
        });
    }
    parts
}

fn make_synth_brain(h: usize, bias_act: f32) -> LocalBrainWeights {
    let in_dim = SEG_OBS_DIM + 2 * MSG_DIM;
    let mut w_fc = vec![0.0f32; h * in_dim];
    // Give slight sensitivity to obs[10] (v_fwd_cmd) and obs[18] (oscillator)
    for i in 0..h {
        w_fc[i * in_dim + 10] = if i % 2 == 0 { 0.45 } else { -0.25 };
        w_fc[i * in_dim + 18] = 0.35;
    }
    let mut w_ih = vec![0.0f32; 3 * h * h];
    for i in 0..h {
        w_ih[(2 * h + i) * h + i] = 0.6;
    }
    let mut w_act = vec![0.0f32; h];
    for i in 0..h {
        w_act[i] = if i % 2 == 0 { 0.2 } else { -0.1 };
    }
    LocalBrainWeights {
        h,
        in_dim,
        w_fc,
        b_fc: vec![0.0; h],
        w_ih,
        b_ih: vec![0.0; 3 * h],
        w_hh: vec![0.0; 3 * h * h],
        b_hh: vec![0.0; 3 * h],
        w_act,
        b_act: bias_act,
        w_msg: vec![0.0; 2 * h],
        b_msg: [0.0, 0.0],
    }
}

fn pack_brain_flat(b: &LocalBrainWeights) -> Vec<f32> {
    let mut v = Vec::new();
    v.extend_from_slice(&b.w_fc);
    v.extend_from_slice(&b.b_fc);
    v.extend_from_slice(&b.w_ih);
    v.extend_from_slice(&b.b_ih);
    v.extend_from_slice(&b.w_hh);
    v.extend_from_slice(&b.b_hh);
    v.extend_from_slice(&b.w_act);
    v.push(b.b_act);
    v.extend_from_slice(&b.w_msg);
    v.extend_from_slice(&b.b_msg);
    v
}

fn make_builds_and_brains() -> (Vec<Vec<CSegDef>>, Vec<LocalBrainWeights>) {
    let builds = vec![make_test_creature(false), make_test_creature(true)];
    let brains = vec![make_synth_brain(14, 0.25), make_synth_brain(14, 0.30)];
    (builds, brains)
}

#[test]
fn test_bevel_wall_dist_and_normal() {
    // 4 straight walls
    let (d, nx, ny) = wall_dist_and_normal(MARGIN + 25.0, H * 0.5);
    assert!((d - 25.0).abs() < 1e-9);
    assert!((nx - 1.0).abs() < 1e-9 && ny.abs() < 1e-9);

    let (d, nx, ny) = wall_dist_and_normal(W - MARGIN - 18.0, H * 0.5);
    assert!((d - 18.0).abs() < 1e-9);
    assert!((nx + 1.0).abs() < 1e-9 && ny.abs() < 1e-9);

    let (d, nx, ny) = wall_dist_and_normal(W * 0.5, MARGIN + 33.0);
    assert!((d - 33.0).abs() < 1e-9);
    assert!(nx.abs() < 1e-9 && (ny - 1.0).abs() < 1e-9);

    let (d, nx, ny) = wall_dist_and_normal(W * 0.5, H - MARGIN - 12.0);
    assert!((d - 12.0).abs() < 1e-9);
    assert!(nx.abs() < 1e-9 && (ny + 1.0).abs() < 1e-9);

    // All 4 45-degree corner bevels
    let inv_sq2 = 0.7071067811865476;
    let corners = [
        (MARGIN + 55.0 + 10.0 * inv_sq2, MARGIN + 55.0 + 10.0 * inv_sq2, inv_sq2, inv_sq2),
        (W - MARGIN - 55.0 - 10.0 * inv_sq2, MARGIN + 55.0 + 10.0 * inv_sq2, -inv_sq2, inv_sq2),
        (MARGIN + 55.0 + 10.0 * inv_sq2, H - MARGIN - 55.0 - 10.0 * inv_sq2, inv_sq2, -inv_sq2),
        (W - MARGIN - 55.0 - 10.0 * inv_sq2, H - MARGIN - 55.0 - 10.0 * inv_sq2, -inv_sq2, -inv_sq2),
    ];
    for &(x, y, enx, eny) in &corners {
        let (d, nx, ny) = wall_dist_and_normal(x, y);
        assert!((d - 10.0).abs() < 1e-6, "corner d={} expected 10.0", d);
        assert!((nx - enx).abs() < 1e-9 && (ny - eny).abs() < 1e-9);
        // Ego rotation preserves unit norm
        let a: f64 = 1.234;
        let (sa, ca) = a.sin_cos();
        let wn_fwd = nx * ca + ny * sa;
        let wn_lat = -nx * sa + ny * ca;
        assert!((wn_fwd.hypot(wn_lat) - 1.0).abs() < 1e-12);
    }
}

#[test]
fn test_v4_obs_76_and_global_88_no_aliasing() {
    let (builds, _) = make_builds_and_brains();

    // 1v0: no teammate, no opps
    let mut e10 = TeamFluidEnv::new_with_mode(1, MODE_DRILL_1V0, PROTO_V4, PROTO_V4);
    e10.reset_scenario(&builds, &[1], 0, 11, [14, 14]);
    let mut obs10 = [0.0f32; CORTEX_V4_OBS_DIM];
    e10.fill_cortex_obs_v4_all(&mut obs10);
    assert!(obs10.iter().all(|v| v.is_finite()));
    for k in 46..73 {
        assert_eq!(obs10[k], 0.0, "1v0 slot {} must be 0", k);
    }

    // 1v1: no teammate, 1 opp
    let mut e11 = TeamFluidEnv::new_with_mode(1, MODE_DUEL_1V1, PROTO_V4, PROTO_V4);
    e11.reset_scenario(&builds, &[0, 1], 0, 12, [14, 14]);
    let mut obs11 = [0.0f32; 2 * CORTEX_V4_OBS_DIM];
    e11.fill_cortex_obs_v4_all(&mut obs11);
    assert_eq!(obs11[46], 0.0); // no teammate
    assert_eq!(obs11[55], 1.0); // opp0 present
    assert_eq!(obs11[64], 0.0); // opp1 absent

    // 2v2: verify ZERO Enemy-2 aliasing and Opp0 closer to orb than Opp1
    let mut e22 = TeamFluidEnv::new_with_mode(2, MODE_MATCH_2V2, PROTO_V4, PROTO_V4);
    e22.reset_scenario(&builds, &[0, 1, 0, 1], 0, 13, [14, 14]);
    // Tag unique lights on every agent
    e22.agents[1].light = [0.91, -0.43];
    e22.agents[2].light = [-0.82, 0.27];
    e22.agents[3].light = [0.34, 0.88];
    // Place Opp 3 right next to orb, Opp 2 far away -> Opp 3 MUST be Opp0!
    let (ox, oy) = (e22.bodies[e22.orb_idx].x, e22.bodies[e22.orb_idx].y);
    let c2 = e22.agents[2].core_idx;
    let c3 = e22.agents[3].core_idx;
    e22.bodies[c2].x = W - 120.0;
    e22.bodies[c2].y = H - 120.0;
    e22.bodies[c3].x = ox + 30.0;
    e22.bodies[c3].y = oy;

    let mut obs22 = [0.0f32; 4 * CORTEX_V4_OBS_DIM];
    e22.fill_cortex_obs_v4_all(&mut obs22);
    assert!(obs22.iter().all(|v| v.is_finite()));
    // Blue 0 sees Blue 1 in 46..55
    assert_eq!(obs22[46], 1.0);
    assert!((obs22[53] - 0.91).abs() < 1e-6);
    assert!((obs22[54] + 0.43).abs() < 1e-6);
    // Blue 0 sees Opp 3 (nearest orb) in 55..64, Opp 2 in 64..73
    assert_eq!(obs22[55], 1.0);
    assert!((obs22[62] - 0.34).abs() < 1e-6);
    assert!((obs22[63] - 0.88).abs() < 1e-6);
    assert_eq!(obs22[64], 1.0);
    assert!((obs22[71] + 0.82).abs() < 1e-6);
    assert!((obs22[72] - 0.27).abs() < 1e-6);

    // Zero-distance edge case produces no NaN
    let c0 = e22.agents[0].core_idx;
    e22.bodies[c0].x = ox;
    e22.bodies[c0].y = oy;
    e22.fill_cortex_obs_v4_all(&mut obs22);
    assert!(obs22.iter().all(|v| v.is_finite()));

    // Global state 88D team-swap symmetry
    let mut g0 = [0.0f32; GLOBAL_V4_DIM];
    let mut g1 = [0.0f32; GLOBAL_V4_DIM];
    e22.fill_global_state_v4(0, &mut g0);
    e22.fill_global_state_v4(1, &mut g1);
    assert!(g0.iter().all(|v| v.is_finite()) && g1.iter().all(|v| v.is_finite()));
    assert!((g0[0] + g1[0]).abs() < 1e-6); // orb signed x
    assert!((g0[1] - g1[1]).abs() < 1e-6); // orb y
    assert!((g0[74] + g1[74]).abs() < 1e-6); // score diff
    assert!((g0[75] - g1[75]).abs() < 1e-6); // time rem
    assert!((g0[76] - g1[76]).abs() < 1e-6); // is tied
    assert!((g0[84] - g1[85]).abs() < 1e-6); // opp_goal <-> own_goal dist
}

#[test]
fn test_v4_action_5pct_floor_and_armed_residuals() {
    let (builds, brains) = make_builds_and_brains();

    // Verify effort=0 gives exact 5% power floor
    let mut e = TeamFluidEnv::new_with_mode(1, MODE_DRILL_1V0, PROTO_V4, PROTO_V4);
    e.reset_scenario(&builds, &[1], 0, 5, [14, 14]);
    let mut act = [0.0f32; CORTEX_V4_ACT_DIM];
    act[3] = -1.0; // effort = 0.0 -> eff_power = 0.05 * 1.0 = 0.05
    let mut rew = [0.0f32; 1];
    e.step_decision_v4(&builds, &brains, None, &act, 0.0, &mut rew);
    for &jidx in &e.agents[0].prop_joints {
        assert!((e.joints[jidx].power_scale - 0.05).abs() < 1e-9);
    }

    // Verify armed species (has_manip == 1) gets non-zero propulsor residuals
    let mut e_zero = TeamFluidEnv::new_with_mode(1, MODE_DRILL_1V0, PROTO_V4, PROTO_V4);
    let mut e_res = TeamFluidEnv::new_with_mode(1, MODE_DRILL_1V0, PROTO_V4, PROTO_V4);
    e_zero.reset_scenario(&builds, &[1], 0, 77, [14, 14]);
    e_res.reset_scenario(&builds, &[1], 0, 77, [14, 14]);
    assert_eq!(e_zero.agents[0].has_manip, 1.0);

    let act_zero = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0f32];
    let act_res  = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0f32];
    for _ in 0..10 {
        e_zero.step_decision_v4(&builds, &brains, None, &act_zero, 0.0, &mut rew);
        e_res.step_decision_v4(&builds, &brains, None, &act_res, 0.0, &mut rew);
    }
    let c0 = &e_zero.bodies[e_zero.agents[0].core_idx];
    let c1 = &e_res.bodies[e_res.agents[0].core_idx];
    let diff = (c0.x - c1.x).hypot(c0.y - c1.y) + (c0.a - c1.a).abs();
    assert!(diff > 0.05, "Armed species propulsor residuals had no effect: diff={}", diff);
}

#[test]
fn test_draw_as_loss_terminal_payoff() {
    let (builds, brains) = make_builds_and_brains();

    // 0-0 timeout -> both teams get -10.0, win == -1
    let mut e = TeamFluidEnv::new_with_mode(2, MODE_MATCH_2V2, PROTO_V4, PROTO_V4);
    e.reset_scenario(&builds, &[0, 1, 0, 1], SCENARIO_CLUTCH_TIED, 9, [14, 14]);
    let zero_act = [0.0f32; 4 * CORTEX_V4_ACT_DIM];
    let mut rew = [0.0f32; 4];
    let mut last_done = false;
    let mut last_win = -99;
    for _ in 0..200 {
        let (d, w, _) = e.step_decision_v4(&builds, &brains, None, &zero_act, 0.0, &mut rew);
        last_done = d;
        last_win = w;
    }
    assert!(last_done);
    assert_eq!(last_win, -1);
    for r in rew {
        assert!((r - (-10.0)).abs() < 1e-5, "Expected -10.0 on 0-0 draw, got {}", r);
    }

    // Idempotency guard: stepping again emits 0.0
    let (d2, w2, ko2) = e.step_decision_v4(&builds, &brains, None, &zero_act, 0.0, &mut rew);
    assert!(d2 && w2 == -1 && !ko2);
    assert!(rew.iter().all(|&r| r == 0.0));

    // 1-1 draw timeout -> BOTH teams still get -10.0!
    e.reset_scenario(&builds, &[0, 1, 0, 1], SCENARIO_CLUTCH_TIED, 10, [14, 14]);
    e.score = [1, 1];
    e.t = e.max_t - 0.05;
    let (d, w, _) = e.step_decision_v4(&builds, &brains, None, &zero_act, 0.0, &mut rew);
    assert!(d && w == -1);
    for r in rew {
        assert!((r - (-10.0)).abs() < 1e-5);
    }

    // 1-0 timeout -> Blue +10.0, Red -10.0, win == 0
    e.reset_scenario(&builds, &[0, 1, 0, 1], SCENARIO_CLUTCH_TIED, 11, [14, 14]);
    e.score = [1, 0];
    e.t = e.max_t - 0.05;
    let (d, w, _) = e.step_decision_v4(&builds, &brains, None, &zero_act, 0.0, &mut rew);
    assert!(d && w == 0);
    assert!((rew[0] - 10.0).abs() < 1e-5 && (rew[1] - 10.0).abs() < 1e-5);
    assert!((rew[2] + 10.0).abs() < 1e-5 && (rew[3] + 10.0).abs() < 1e-5);
}

#[test]
fn test_mercy_rule_and_1v0_goal() {
    let (builds, brains) = make_builds_and_brains();
    let mut rew = [0.0f32; 4];

    // 2v2 5th goal mercy rule -> immediate done, kickoff=false, +12 / -12
    let mut e22 = TeamFluidEnv::new_with_mode(2, MODE_MATCH_2V2, PROTO_V4, PROTO_V4);
    e22.reset_scenario(&builds, &[0, 1, 0, 1], 0, 21, [14, 14]);
    e22.score = [4, 0];
    e22.bodies[e22.orb_idx].x = W - MARGIN + 2.0;
    e22.bodies[e22.orb_idx].y = H * 0.5;
    e22.bodies[e22.orb_idx].vx = 300.0;
    let act4 = [0.0f32; 4 * CORTEX_V4_ACT_DIM];
    let (d, w, ko) = e22.step_decision_v4(&builds, &brains, None, &act4, 0.0, &mut rew);
    assert!(d && w == 0 && !ko);
    assert_eq!(e22.score, [5, 0]);
    assert!((rew[0] - 12.0).abs() < 1e-5 && (rew[2] + 12.0).abs() < 1e-5);

    // 1v0 1st goal -> immediate done, +12, win=0
    let mut e10 = TeamFluidEnv::new_with_mode(1, MODE_DRILL_1V0, PROTO_V4, PROTO_V4);
    e10.reset_scenario(&builds, &[1], 0, 22, [14, 14]);
    e10.bodies[e10.orb_idx].x = W - MARGIN + 2.0;
    e10.bodies[e10.orb_idx].y = H * 0.5;
    e10.bodies[e10.orb_idx].vx = 300.0;
    let act1 = [0.0f32; CORTEX_V4_ACT_DIM];
    let mut rew1 = [0.0f32; 1];
    let (d, w, ko) = e10.step_decision_v4(&builds, &brains, None, &act1, 0.0, &mut rew1);
    assert!(d && w == 0 && !ko);
    assert!((rew1[0] - 12.0).abs() < 1e-5);

    // 1v0 own-goal -> immediate done, -12, win=1
    e10.reset_scenario(&builds, &[1], 0, 23, [14, 14]);
    e10.bodies[e10.orb_idx].x = MARGIN - 2.0;
    e10.bodies[e10.orb_idx].y = H * 0.5;
    e10.bodies[e10.orb_idx].vx = -300.0;
    let (d, w, ko) = e10.step_decision_v4(&builds, &brains, None, &act1, 0.0, &mut rew1);
    assert!(d && w == 1 && !ko);
    assert!((rew1[0] + 12.0).abs() < 1e-5);
}

#[test]
fn test_shaping_w_zero_pure_rewards() {
    let (builds, brains) = make_builds_and_brains();
    let mut e = TeamFluidEnv::new_with_mode(2, MODE_MATCH_2V2, PROTO_V4, PROTO_V4);
    e.reset_scenario(&builds, &[0, 1, 0, 1], SCENARIO_LOW_FUEL, 31, [14, 14]);
    // Force agent 0 near wall and low fuel (< 0.15) to ensure limp & wall-stuck also scale by shaping_w!
    e.agents[0].fuel = 0.05;
    let act = [1.0, 0.3, 0.0, 1.0, 0.5, -0.5, 0.2, -0.2, 0.1, 0.5, -0.5f32];
    let mut acts = [0.0f32; 4 * CORTEX_V4_ACT_DIM];
    for ai in 0..4 {
        acts[ai * CORTEX_V4_ACT_DIM..(ai + 1) * CORTEX_V4_ACT_DIM].copy_from_slice(&act);
    }
    let mut rew = [0.0f32; 4];
    for _ in 0..100 {
        let prev_score = e.score;
        let (done, _, _) = e.step_decision_v4(&builds, &brains, None, &acts, 0.0, &mut rew);
        if !done && e.score == prev_score {
            assert!(rew.iter().all(|&r| r == 0.0), "Non-zero reward with shaping_w=0: {:?}", rew);
        }
    }
}

#[test]
fn test_shaping_anti_clump_save_credit_and_wall_stuck() {
    let (builds, brains) = make_builds_and_brains();
    let mut rew = [0.0f32; 4];

    // Wall-stuck penalty: rigidly shift all parts of Blue 0 flush against the left wall
    let mut e = TeamFluidEnv::new_with_mode(2, MODE_MATCH_2V2, PROTO_V4, PROTO_V4);
    e.reset_scenario(&builds, &[0, 1, 0, 1], SCENARIO_CORNER_TRAP, 41, [14, 14]);
    let c0 = e.agents[0].core_idx;
    let r0 = e.bodies[c0].r;
    let shift_x = (MARGIN + r0 - 1.0) - e.bodies[c0].x;
    let shift_y = (H * 0.5) - e.bodies[c0].y;
    for bi in e.agents[0].body_start..e.agents[0].body_end {
        e.bodies[bi].x += shift_x;
        e.bodies[bi].y += shift_y;
        e.bodies[bi].vx = -8.0;
        e.bodies[bi].vy = 0.0;
        e.bodies[bi].w = 0.0;
    }
    e.init_potential_baselines();
    // Use effort = 0 (act[3] = -1.0) so motors don't accelerate >30 px/s away from wall
    let mut coast_act = [0.0f32; 4 * CORTEX_V4_ACT_DIM];
    for ai in 0..4 { coast_act[ai * CORTEX_V4_ACT_DIM + 3] = -1.0; }
    e.step_decision_v4(&builds, &brains, None, &coast_act, 1.0, &mut rew);
    assert!(e.agents[0].touch_wall > 0.5, "Expected touch_wall == 1");
    assert!(rew[0] < -0.05, "Expected wall-stuck penalty < -0.05, got {}", rew[0]);

    // Anti-clumping penalty: place Blue 0 and Blue 1 within 60px of each other vs 300px apart
    let mut ec_close = TeamFluidEnv::new_with_mode(2, MODE_MATCH_2V2, PROTO_V4, PROTO_V4);
    let mut ec_far = TeamFluidEnv::new_with_mode(2, MODE_MATCH_2V2, PROTO_V4, PROTO_V4);
    ec_close.reset_scenario(&builds, &[0, 1, 0, 1], SCENARIO_STANDARD, 44, [14, 14]);
    ec_far.reset_scenario(&builds, &[0, 1, 0, 1], SCENARIO_STANDARD, 44, [14, 14]);
    // Move Blue 1 right next to Blue 0 (55px away) in ec_close, far (320px) in ec_far
    let (b0x, b0y) = (ec_close.bodies[ec_close.agents[0].core_idx].x, ec_close.bodies[ec_close.agents[0].core_idx].y);
    let (b1x, b1y) = (ec_close.bodies[ec_close.agents[1].core_idx].x, ec_close.bodies[ec_close.agents[1].core_idx].y);
    for bi in ec_close.agents[1].body_start..ec_close.agents[1].body_end {
        ec_close.bodies[bi].x += (b0x - 55.0) - b1x;
        ec_close.bodies[bi].y += b0y - b1y;
    }
    for bi in ec_far.agents[1].body_start..ec_far.agents[1].body_end {
        ec_far.bodies[bi].x += (b0x - 320.0) - b1x;
        ec_far.bodies[bi].y += b0y - b1y;
    }
    ec_close.init_potential_baselines();
    ec_far.init_potential_baselines();
    let mut r_close = [0.0f32; 4];
    let mut r_far = [0.0f32; 4];
    ec_close.step_decision_v4(&builds, &brains, None, &coast_act, 1.0, &mut r_close);
    ec_far.step_decision_v4(&builds, &brains, None, &coast_act, 1.0, &mut r_far);
    assert!(r_close[1] < r_far[1] - 0.005, "Expected clumping penalty: close={} vs far={}", r_close[1], r_far[1]);

    // Defensive save credit (+0.35 * shaping_w, NO anti-save penalty!)
    let mut es = TeamFluidEnv::new_with_mode(1, MODE_DUEL_1V1, PROTO_V4, PROTO_V4);
    es.reset_scenario(&builds, &[1, 0], SCENARIO_BREAKAWAY_SAVE, 42, [14, 14]);
    // Put orb right in front of Blue 0 core moving fast left toward Blue goal -> guaranteed collision deflection!
    let bc = es.agents[0].core_idx;
    let bx = MARGIN + 150.0;
    let by = H * 0.5;
    let dx = bx - es.bodies[bc].x;
    let dy = by - es.bodies[bc].y;
    for bi in es.agents[0].body_start..es.agents[0].body_end {
        es.bodies[bi].x += dx;
        es.bodies[bi].y += dy;
        es.bodies[bi].vx = 180.0;
        es.bodies[bi].vy = 0.0;
    }
    es.bodies[es.orb_idx].x = bx + 32.0;
    es.bodies[es.orb_idx].y = by;
    es.bodies[es.orb_idx].vx = -220.0;
    es.bodies[es.orb_idx].vy = 0.0;
    es.init_potential_baselines();
    let act2 = [0.0f32; 2 * CORTEX_V4_ACT_DIM];
    let mut rew2 = [0.0f32; 2];
    es.step_decision_v4(&builds, &brains, None, &act2, 1.0, &mut rew2);
    assert!(es.agents[0].touch_orb_imp > 15.0, "Expected orb collision on save");
    assert!(rew2[0] > 0.25, "Expected positive defensive save credit > 0.25, got {}", rew2[0]);
}

#[test]
fn test_all_4_modes_and_7_scenarios_invariants() {
    let (builds, brains) = make_builds_and_brains();

    // Mode 0: s1_agility across task_ids 0, 1, 2
    let mut e0 = TeamFluidEnv::new_with_mode(1, MODE_S1_AGILITY, PROTO_V4, PROTO_V4);
    let mut seg = [0.0f32; MAX_MOTORS * SEG_OBS_DIM];
    let mut head = [0.0f32; S1_HEAD_OBS_DIM];
    let mut telem = [0.0f32; S1_TELEM_DIM];
    let ma = [0.25f32; MAX_MOTORS];
    for task_id in 0..=2 {
        e0.reset_s1(&builds, 1, task_id, 100 + task_id as u64);
        e0.fill_s1_obs(&mut seg, &mut head);
        e0.fill_s1_telem(&mut telem);
        if task_id == 2 {
            assert!(telem[6] < 60.0, "task_id=2 corner wall-pin d_wall={} >= 60", telem[6]);
        }
        for _ in 0..30 {
            let (r, _) = e0.step_decision_s1(&ma, None);
            assert!(r.is_finite());
        }
        e0.fill_s1_obs(&mut seg, &mut head);
        assert!(seg.iter().all(|v| v.is_finite()) && head.iter().all(|v| v.is_finite()));
    }

    // Mode 1: drill_1v0 across slices 0..=3
    let mut e1 = TeamFluidEnv::new_with_mode(1, MODE_DRILL_1V0, PROTO_V4, PROTO_V4);
    let mut obs1 = [0.0f32; CORTEX_V4_OBS_DIM];
    let mut rew1 = [0.0f32; 1];
    let act1 = [0.5, 0.1, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0f32];
    for sc in 0..=3 {
        e1.reset_scenario(&builds, &[1], sc, 200 + sc as u64, [14, 14]);
        e1.fill_cortex_obs_v4_all(&mut obs1);
        assert!(obs1.iter().all(|v| v.is_finite()));
        if sc == 0 { assert!(obs1[28] < 0.0, "Slice 0 ball-behind obs[28]={}", obs1[28]); }
        if sc == 1 { assert!(obs1[18] > 0.5, "Slice 1 wall-pinned obs[18]={}", obs1[18]); }
        for _ in 0..30 {
            e1.step_decision_v4(&builds, &brains, None, &act1, 1.0, &mut rew1);
            assert!(rew1[0].is_finite());
        }
    }

    // Modes 2 & 3 across all 7 scenarios 0..=6
    for &(mode, npt, nag) in &[(MODE_DUEL_1V1, 1usize, 2usize), (MODE_MATCH_2V2, 2usize, 4usize)] {
        let mut em = TeamFluidEnv::new_with_mode(npt, mode, PROTO_V4, PROTO_V4);
        let bots: Vec<usize> = (0..nag).map(|i| i % 2).collect();
        let acts = vec![0.3f32; nag * CORTEX_V4_ACT_DIM];
        let mut obs = vec![0.0f32; nag * CORTEX_V4_OBS_DIM];
        let mut rews = vec![0.0f32; nag];
        for sc in 0..=6 {
            em.reset_scenario(&builds, &bots, sc, 300 + sc as u64, [14, 14]);
            em.fill_cortex_obs_v4_all(&mut obs);
            assert!(obs.iter().all(|v| v.is_finite()));
            match sc {
                1 => assert!(obs[18] > 0.45, "corner_trap wall_prox={}", obs[18]),
                2 => assert!(obs[28] < 0.0, "ball_behind obs[28]={}", obs[28]),
                3 => assert!((em.t - (em.max_t - 10.0)).abs() < 1e-6 && em.score == [0, 0]),
                4 => assert!((em.t - (em.max_t - 12.0)).abs() < 1e-6 && (em.score[0] - em.score[1]).abs() == 1),
                5 => assert!(em.bodies[em.orb_idx].vx < -140.0),
                6 => assert!(em.agents.iter().all(|a| a.fuel <= 0.20 + 1e-9)),
                _ => {}
            }
            for _ in 0..30 {
                em.step_decision_v4(&builds, &brains, None, &acts, 1.0, &mut rews);
                assert!(rews.iter().all(|v| v.is_finite()));
            }
        }
    }
}

#[test]
fn test_stats_v4_16_floats_survive_kickoff() {
    let (builds, brains) = make_builds_and_brains();
    let mut e = TeamFluidEnv::new_with_mode(2, MODE_MATCH_2V2, PROTO_V4, PROTO_V4);
    e.reset_scenario(&builds, &[0, 1, 0, 1], 0, 55, [14, 14]);
    let mut acts = [0.0f32; 4 * CORTEX_V4_ACT_DIM];
    for ai in 0..4 {
        acts[ai * CORTEX_V4_ACT_DIM + 9] = 0.8; // light_a
    }
    let mut rew = [0.0f32; 4];
    for _ in 0..10 {
        e.step_decision_v4(&builds, &brains, None, &acts, 1.0, &mut rew);
    }
    // Simulate mid-match goal + kickoff
    e.ep_orb_hits = 7;
    e.ep_fuel_pickups = 3;
    e.ep_pass_chains[0] = 2;
    e.ep_shots_on_target[0] = 4;
    e.bodies[e.orb_idx].x = W - MARGIN + 2.0;
    e.bodies[e.orb_idx].y = H * 0.5;
    e.bodies[e.orb_idx].vx = 300.0;
    let (done, _, ko) = e.step_decision_v4(&builds, &brains, None, &acts, 1.0, &mut rew);
    assert!(!done && ko, "Expected mid-match kickoff");

    let mut st = [0.0f32; STATS_V4_DIM];
    e.write_stats_v4(&mut st);
    assert!(st.iter().all(|v| v.is_finite()));
    assert_eq!(st[0], 1.0); // score_b
    assert_eq!(st[2], 3.0); // fuel_pickups survived kickoff!
    assert!(st[4] > 0.5);   // mean_light survived kickoff!
    assert!(st[5] >= 7.0);  // orb_hits survived kickoff!
    assert_eq!(st[10], 4.0); // shots_on_target_b survived kickoff!
    assert!(st[12] > 0.0);  // mean_spacing_b > 0
    assert_eq!(st[14], 2.0); // pass_chains_b survived kickoff!
}

#[test]
fn test_legacy_v2_compat_and_mixed_protocol() {
    let (builds, brains_v4_vec) = make_builds_and_brains();
    let brains_v2_vec = vec![make_synth_brain(10, -0.15), make_synth_brain(10, -0.10)];
    let counts: Vec<i32> = builds.iter().map(|b| b.len() as i32).collect();
    let flat_parts: Vec<CSegDef> = builds.iter().flat_map(|b| b.iter().copied()).collect();
    let w_v4_flat: Vec<f32> = brains_v4_vec.iter().flat_map(|b| pack_brain_flat(b)).collect();
    let w_v4_stride = w_v4_flat.len() / 2;
    let w_v2_flat: Vec<f32> = brains_v2_vec.iter().flat_map(|b| pack_brain_flat(b)).collect();
    let w_v2_stride = w_v2_flat.len() / 2;

    // 1) Legacy tvec_create / tvec_reset_one / tvec_step / tvec_stats
    let ptr_leg = tvec_create(
        2, 2, 2, counts.as_ptr(), flat_parts.as_ptr(), 14, w_v4_flat.as_ptr(), w_v4_stride as i32,
    );
    let bots = [0i32, 1, 0, 1];
    let mut obs_l = vec![0.0f32; 2 * 4 * CORTEX_OBS_DIM];
    let mut g_l = vec![0.0f32; 2 * 2 * GLOBAL_STATE_DIM];
    for ei in 0..2 {
        tvec_reset_one(
            ptr_leg, ei as i32, bots.as_ptr(), 7 + ei as u64,
            obs_l[ei * 4 * CORTEX_OBS_DIM..].as_mut_ptr(),
            g_l[ei * 2 * GLOBAL_STATE_DIM..].as_mut_ptr(),
        );
    }
    let acts_l = vec![0.2f32; 2 * 4 * CORTEX_ACT_DIM];
    let mut rew_l = vec![0.0f32; 2 * 4];
    let mut done_l = vec![0i32; 2];
    let mut win_l = vec![0i32; 2];
    tvec_step(
        ptr_leg, acts_l.as_ptr(), 1.0, obs_l.as_mut_ptr(), g_l.as_mut_ptr(),
        rew_l.as_mut_ptr(), done_l.as_mut_ptr(), win_l.as_mut_ptr(),
    );
    let mut st_l = vec![0.0f32; 2 * 8];
    tvec_stats(ptr_leg, st_l.as_mut_ptr());
    assert!(obs_l.iter().all(|v| v.is_finite()) && st_l.iter().all(|v| v.is_finite()));
    tvec_free(ptr_leg);

    // 2) Mixed-protocol Blue=v4 (seg_h=14) vs Red=v2 (seg_h=10) via tvec_create_v4
    let ptr_mix = tvec_create_v4(
        2, 2, MODE_MATCH_2V2, 4, 2, 2,
        counts.as_ptr(), flat_parts.as_ptr(),
        14, w_v4_flat.as_ptr(), w_v4_stride as i32,
        10, w_v2_flat.as_ptr(), w_v2_stride as i32,
    );
    let mut obs_m = vec![0.0f32; 2 * 4 * CORTEX_V4_OBS_DIM];
    let mut g_m = vec![0.0f32; 2 * 2 * GLOBAL_V4_DIM];
    for ei in 0..2 {
        tvec_reset_scenario(
            ptr_mix, ei as i32, bots.as_ptr(), 0, 17 + ei as u64,
            obs_m[ei * 4 * CORTEX_V4_OBS_DIM..].as_mut_ptr(),
            g_m[ei * 2 * GLOBAL_V4_DIM..].as_mut_ptr(),
        );
    }
    // Red (agents 2, 3) obs[48..76] MUST be exact 0.0!
    for ei in 0..2 {
        for red_ai in 2..4 {
            let base = (ei * 4 + red_ai) * CORTEX_V4_OBS_DIM;
            for k in CORTEX_OBS_DIM..CORTEX_V4_OBS_DIM {
                assert_eq!(obs_m[base + k], 0.0);
            }
        }
    }
    let acts_m = vec![0.25f32; 2 * 4 * CORTEX_V4_ACT_DIM];
    let mut rew_m = vec![0.0f32; 2 * 4];
    let mut done_m = vec![0i32; 2];
    let mut win_m = vec![0i32; 2];
    let mut ko_m = vec![0i32; 2];
    for _ in 0..20 {
        tvec_step_v4(
            ptr_mix, acts_m.as_ptr(), 1.0, obs_m.as_mut_ptr(), g_m.as_mut_ptr(),
            rew_m.as_mut_ptr(), done_m.as_mut_ptr(), win_m.as_mut_ptr(), ko_m.as_mut_ptr(),
        );
    }
    assert!(obs_m.iter().all(|v| v.is_finite()) && g_m.iter().all(|v| v.is_finite()));
    for ei in 0..2 {
        for red_ai in 2..4 {
            let base = (ei * 4 + red_ai) * CORTEX_V4_OBS_DIM;
            for k in CORTEX_OBS_DIM..CORTEX_V4_OBS_DIM {
                assert_eq!(obs_m[base + k], 0.0);
            }
        }
    }
    tvec_free(ptr_mix);
}

#[test]
fn test_rayon_parallel_determinism() {
    let (builds, brains) = make_builds_and_brains();
    let counts: Vec<i32> = builds.iter().map(|b| b.len() as i32).collect();
    let flat_parts: Vec<CSegDef> = builds.iter().flat_map(|b| b.iter().copied()).collect();
    let w_flat: Vec<f32> = brains.iter().flat_map(|b| pack_brain_flat(b)).collect();
    let w_stride = w_flat.len() / 2;

    let n = 16usize;
    let ptr = tvec_create_v4(
        n as i32, 2, MODE_MATCH_2V2, 4, 4, 2,
        counts.as_ptr(), flat_parts.as_ptr(),
        14, w_flat.as_ptr(), w_stride as i32,
        0, std::ptr::null(), 0,
    );
    let bots = [0i32, 1, 1, 0];
    let mut obs = vec![0.0f32; n * 4 * CORTEX_V4_OBS_DIM];
    let mut g_st = vec![0.0f32; n * 2 * GLOBAL_V4_DIM];
    for ei in 0..n {
        tvec_reset_scenario(
            ptr, ei as i32, bots.as_ptr(), 0, 999,
            obs[ei * 4 * CORTEX_V4_OBS_DIM..].as_mut_ptr(),
            g_st[ei * 2 * GLOBAL_V4_DIM..].as_mut_ptr(),
        );
    }
    let mut acts = vec![0.0f32; n * 4 * CORTEX_V4_ACT_DIM];
    for ei in 0..n {
        for k in 0..(4 * CORTEX_V4_ACT_DIM) {
            acts[ei * 4 * CORTEX_V4_ACT_DIM + k] = ((k as f32) * 0.37).sin();
        }
    }
    let mut rews = vec![0.0f32; n * 4];
    let mut dones = vec![0i32; n];
    let mut wins = vec![0i32; n];
    let mut kos = vec![0i32; n];

    for _ in 0..40 {
        tvec_step_v4(
            ptr, acts.as_ptr(), 1.0, obs.as_mut_ptr(), g_st.as_mut_ptr(),
            rews.as_mut_ptr(), dones.as_mut_ptr(), wins.as_mut_ptr(), kos.as_mut_ptr(),
        );
    }

    let ref_obs = &obs[..4 * CORTEX_V4_OBS_DIM];
    let ref_rew = &rews[..4];
    for ei in 1..n {
        assert_eq!(&obs[ei * 4 * CORTEX_V4_OBS_DIM..(ei + 1) * 4 * CORTEX_V4_OBS_DIM], ref_obs);
        assert_eq!(&rews[ei * 4..(ei + 1) * 4], ref_rew);
    }
    tvec_free(ptr);
}

#[test]
fn test_reset_scenario_on_mode_s1_agility_no_panic() {
    let (builds, brains) = make_builds_and_brains();
    let counts: Vec<i32> = builds.iter().map(|b| b.len() as i32).collect();
    let flat_parts: Vec<CSegDef> = builds.iter().flat_map(|b| b.iter().copied()).collect();
    let w_flat: Vec<f32> = brains.iter().flat_map(|b| pack_brain_flat(b)).collect();
    let w_stride = w_flat.len() / 2;

    for &proto in &[4i32, 2i32] {
        let ptr = tvec_create_v4(
            1, 2, MODE_S1_AGILITY, proto, proto, 2,
            counts.as_ptr(), flat_parts.as_ptr(),
            14, w_flat.as_ptr(), w_stride as i32,
            14, w_flat.as_ptr(), w_stride as i32,
        );
        let bots = [1i32];
        let mut obs = [0.0f32; CORTEX_V4_OBS_DIM];
        let mut g_st = [0.0f32; 2 * GLOBAL_V4_DIM];
        tvec_reset_scenario(ptr, 0, bots.as_ptr(), 1, 7, obs.as_mut_ptr(), g_st.as_mut_ptr());
        assert!(obs.iter().all(|v| v.is_finite()));
        assert!(g_st.iter().all(|v| v.is_finite()));

        let acts = [0.2f32; CORTEX_V4_ACT_DIM];
        let mut rew = [0.0f32; 1];
        let mut done = [0i32; 1];
        let mut win = [0i32; 1];
        let mut ko = [0i32; 1];
        tvec_step_v4(
            ptr, acts.as_ptr(), 0.0, obs.as_mut_ptr(), g_st.as_mut_ptr(),
            rew.as_mut_ptr(), done.as_mut_ptr(), win.as_mut_ptr(), ko.as_mut_ptr(),
        );
        assert!(obs.iter().all(|v| v.is_finite()));
        assert!(g_st.iter().all(|v| v.is_finite()));
        assert!(rew.iter().all(|v| v.is_finite()));
        tvec_free(ptr);
    }
}

#[test]
fn test_set_team_protocol_heterogeneous_seg_hidden_mid_episode() {
    let builds = vec![make_test_creature(false), make_test_creature(true)];
    let brains_v4 = vec![make_synth_brain(20, 0.25), make_synth_brain(20, 0.30)];
    let brains_v2 = vec![make_synth_brain(14, -0.15), make_synth_brain(14, -0.10)];
    let counts: Vec<i32> = builds.iter().map(|b| b.len() as i32).collect();
    let flat_parts: Vec<CSegDef> = builds.iter().flat_map(|b| b.iter().copied()).collect();
    let w_v4_flat: Vec<f32> = brains_v4.iter().flat_map(|b| pack_brain_flat(b)).collect();
    let w_v4_stride = w_v4_flat.len() / 2;
    let w_v2_flat: Vec<f32> = brains_v2.iter().flat_map(|b| pack_brain_flat(b)).collect();
    let w_v2_stride = w_v2_flat.len() / 2;

    let ptr = tvec_create_v4(
        2, 2, MODE_MATCH_2V2, 4, 2, 2,
        counts.as_ptr(), flat_parts.as_ptr(),
        20, w_v4_flat.as_ptr(), w_v4_stride as i32,
        14, w_v2_flat.as_ptr(), w_v2_stride as i32,
    );
    let bots = [0i32, 1, 0, 1];
    let mut obs = vec![0.0f32; 2 * 4 * CORTEX_V4_OBS_DIM];
    let mut g_st = vec![0.0f32; 2 * 2 * GLOBAL_V4_DIM];
    for ei in 0..2 {
        tvec_reset_scenario(
            ptr, ei as i32, bots.as_ptr(), 0, 7 + ei as u64,
            obs[ei * 4 * CORTEX_V4_OBS_DIM..].as_mut_ptr(),
            g_st[ei * 2 * GLOBAL_V4_DIM..].as_mut_ptr(),
        );
    }

    let acts = vec![0.25f32; 2 * 4 * CORTEX_V4_ACT_DIM];
    let mut rew = vec![0.0f32; 2 * 4];
    let mut done = vec![0i32; 2];
    let mut win = vec![0i32; 2];
    let mut ko = vec![0i32; 2];

    // Switch env 0 Red from PROTO_V2 (h=14) -> PROTO_V4 (h=20) mid-episode
    tvec_set_team_protocol(ptr, 0, 4, 4);
    unsafe {
        let v = &*ptr;
        assert_eq!(v.envs[0].agents[2].h_seg.len(), MAX_MOTORS * 20);
        assert_eq!(v.envs[0].agents[3].h_seg.len(), MAX_MOTORS * 20);
        assert_eq!(v.envs[1].agents[2].h_seg.len(), MAX_MOTORS * 14);
    }
    for _ in 0..10 {
        tvec_step_v4(
            ptr, acts.as_ptr(), 1.0, obs.as_mut_ptr(), g_st.as_mut_ptr(),
            rew.as_mut_ptr(), done.as_mut_ptr(), win.as_mut_ptr(), ko.as_mut_ptr(),
        );
    }
    assert!(obs.iter().all(|v| v.is_finite()) && g_st.iter().all(|v| v.is_finite()) && rew.iter().all(|v| v.is_finite()));

    // Switch all envs to PROTO_V2 (h=14) mid-episode
    tvec_set_team_protocol(ptr, -1, 2, 2);
    unsafe {
        let v = &*ptr;
        for ei in 0..2 {
            for ag in &v.envs[ei].agents {
                assert_eq!(ag.h_seg.len(), MAX_MOTORS * 14);
            }
        }
    }
    for _ in 0..10 {
        tvec_step_v4(
            ptr, acts.as_ptr(), 1.0, obs.as_mut_ptr(), g_st.as_mut_ptr(),
            rew.as_mut_ptr(), done.as_mut_ptr(), win.as_mut_ptr(), ko.as_mut_ptr(),
        );
    }
    assert!(obs.iter().all(|v| v.is_finite()) && g_st.iter().all(|v| v.is_finite()) && rew.iter().all(|v| v.is_finite()));
    tvec_free(ptr);
}

#[test]
fn test_nan_action_injection_sanitized() {
    // Direct clamp() NaN-safety checks
    assert_eq!(clamp(f64::NAN, -1.0, 1.0), 0.0);
    assert_eq!(clamp(f64::NAN, 0.2, 1.0), 0.2);
    assert_eq!(clamp(f64::NAN, -2.0, -0.5), -0.5);
    assert_eq!(clamp(f64::INFINITY, -1.0, 1.0), 1.0);
    assert_eq!(clamp(f64::NEG_INFINITY, -1.0, 1.0), -1.0);

    let (builds, brains) = make_builds_and_brains();

    // 1) V4 actions with NaN in all 11 channels (including effort, lights, residuals)
    let mut e_v4 = TeamFluidEnv::new_with_mode(2, MODE_MATCH_2V2, PROTO_V4, PROTO_V4);
    e_v4.reset_scenario(&builds, &[0, 1, 0, 1], SCENARIO_STANDARD, 101, [14, 14]);
    let nan_v4 = [f32::NAN; 4 * CORTEX_V4_ACT_DIM];
    let mut rew4 = [0.0f32; 4];
    let mut obs4 = [0.0f32; 4 * CORTEX_V4_OBS_DIM];
    let mut g4 = [0.0f32; GLOBAL_V4_DIM];
    for _ in 0..10 {
        e_v4.step_decision_v4(&builds, &brains, None, &nan_v4, 1.0, &mut rew4);
        e_v4.fill_cortex_obs_v4_all(&mut obs4);
        e_v4.fill_global_state_v4(0, &mut g4);
        assert!(rew4.iter().all(|v| v.is_finite()), "V4 NaN rew: {:?}", rew4);
        assert!(obs4.iter().all(|v| v.is_finite()), "V4 NaN obs");
        assert!(g4.iter().all(|v| v.is_finite()), "V4 NaN g_state");
    }

    // 2) Legacy V2 actions with NaN in all 8 channels
    let mut e_v2 = TeamFluidEnv::new(2);
    e_v2.reset(&builds, &[0, 1, 0, 1], 2, 102, 14);
    let nan_v2 = [f32::NAN; 4 * CORTEX_ACT_DIM];
    let mut obs2 = [0.0f32; 4 * CORTEX_OBS_DIM];
    let mut g2 = [0.0f32; GLOBAL_STATE_DIM];
    for _ in 0..10 {
        e_v2.step_decision(&builds, &brains, &nan_v2, 1.0, &mut rew4);
        e_v2.fill_cortex_obs(&mut obs2);
        e_v2.fill_global_state(0, &mut g2);
        assert!(rew4.iter().all(|v| v.is_finite()), "V2 NaN rew: {:?}", rew4);
        assert!(obs2.iter().all(|v| v.is_finite()), "V2 NaN obs");
        assert!(g2.iter().all(|v| v.is_finite()), "V2 NaN g_state");
    }

    // 3) S1 agility motor actions + ext_cmds with NaN in every channel
    let mut e_s1 = TeamFluidEnv::new_with_mode(1, MODE_S1_AGILITY, PROTO_V4, PROTO_V4);
    e_s1.reset_s1(&builds, 1, 1, 103);
    let nan_ma = [f32::NAN; MAX_MOTORS];
    let nan_ec = [f32::NAN; 4];
    let mut seg = [0.0f32; MAX_MOTORS * SEG_OBS_DIM];
    let mut head = [0.0f32; S1_HEAD_OBS_DIM];
    let mut telem = [0.0f32; S1_TELEM_DIM];
    for _ in 0..10 {
        let (r, _) = e_s1.step_decision_s1(&nan_ma, Some(&nan_ec));
        e_s1.fill_s1_obs(&mut seg, &mut head);
        e_s1.fill_s1_telem(&mut telem);
        assert!(r.is_finite(), "S1 NaN rew: {}", r);
        assert!(seg.iter().all(|v| v.is_finite()), "S1 NaN seg_obs");
        assert!(head.iter().all(|v| v.is_finite()), "S1 NaN head_obs");
        assert!(telem.iter().all(|v| v.is_finite()), "S1 NaN telem");
    }
}

