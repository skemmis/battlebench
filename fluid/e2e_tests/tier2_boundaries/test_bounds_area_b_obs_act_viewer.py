"""Tier 2 — Area B Boundaries: V4 Obs, Action Bus, Bevel Geometry & Viewer (F3, F4, F9)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from fluid.e2e_tests.contracts import (
    CORTEX_V4_ACT_DIM,
    CORTEX_V4_OBS_DIM,
    FLUID_DIST_DIR,
    create_v4_env,
    get_v4_stats,
    require_file,
    reset_v4_env,
    step_v4_env,
)
from fluid.e2e_tests.helpers.browser_bridge import run_playwright_probe

pytestmark = [pytest.mark.tier2, pytest.mark.area("B")]


@pytest.mark.feature("F3")
def test_t2_b1_corner_bevel_traps_inward_normals_and_wall_stuck() -> None:
    """T2-B1: 45-deg corner bevel (BEVEL=110) reports high wall_prox, unit inward normal, and wall_stuck."""
    env = create_v4_env(n_envs=1, mode=3, use_v2_swimmers=False)
    try:
        # 1) Wide-nosed armed Corsair (18) in corner bevel trap: 48 px front javelins hold core ~38 px
        #    from the 45-deg bevel -> wall_prox ≈ 0.68, strictly above legacy 0.51 bevel blindness.
        obs0, _ = reset_v4_env(env, 0, [18, 16, 12, 16], seed=8101, scenario_id=1)
        acts = np.zeros((1, 4, CORTEX_V4_ACT_DIM), dtype=np.float32)
        acts[0, 0, 0] = 1.0
        acts[0, 0, 3] = 1.0
        corsair_max_wp = float(obs0[0, 18])
        saw_unit_normal = False
        saw_touch_wall = False

        for _ in range(45):
            obs, _, _, _, _, _ = step_v4_env(env, acts, shaping_w=1.0)
            wp = float(obs[0, 0, 18])
            wn_fwd = float(obs[0, 0, 19])
            wn_lat = float(obs[0, 0, 20])
            tw = float(obs[0, 0, 27])
            corsair_max_wp = max(corsair_max_wp, wp)
            norm_len = math.hypot(wn_fwd, wn_lat)
            if wp > 0.5 and abs(norm_len - 1.0) < 1e-2:
                saw_unit_normal = True
            if tw > 0.0:
                saw_touch_wall = True

        st = get_v4_stats(env)[0]
        assert corsair_max_wp >= 0.62, (
            f"Corsair bevel-aware wall_prox only reached {corsair_max_wp:.3f} (expected >= 0.62, above legacy 0.51)"
        )
        assert saw_unit_normal, "Corsair wall inward normal (wn_fwd, wn_lat) was never unit-length near corner bevel"
        assert saw_touch_wall or float(st[8]) > 0.0, (
            f"Expected touch_wall > 0 or wall_stuck_b > 0 while pinned in corner (wall_stuck_b={st[8]})"
        )

        # 2) Narrow-nosed Moray (16) in corner bevel trap reaches deep bevel proximity >= 0.75
        obs_m0, _ = reset_v4_env(env, 0, [16, 18, 12, 16], seed=8101, scenario_id=1)
        moray_max_wp = float(obs_m0[0, 18])
        moray_unit_normal = False
        for _ in range(45):
            obs_m, _, _, _, _, _ = step_v4_env(env, acts, shaping_w=1.0)
            wp = float(obs_m[0, 0, 18])
            moray_max_wp = max(moray_max_wp, wp)
            if wp > 0.5 and abs(math.hypot(float(obs_m[0, 0, 19]), float(obs_m[0, 0, 20])) - 1.0) < 1e-2:
                moray_unit_normal = True
        assert moray_max_wp >= 0.75, (
            f"Moray bevel-aware wall_prox only reached {moray_max_wp:.3f} (expected >= 0.75)"
        )
        assert moray_unit_normal, "Moray wall inward normal was never unit-length near corner bevel"
    finally:
        env.close()


@pytest.mark.feature("F3")
def test_t2_b2_absent_entities_and_zero_enemy2_aliasing() -> None:
    """T2-B2: Absent entities strictly zeroed in 1v0/1v1; Enemy 2 NEVER aliases Teammate slice in 2v2."""
    # 1) 1v0 and 1v1 presence masks
    for mode, exp_mask in ((1, (0.0, 0.0, 0.0)), (2, (0.0, 1.0, 0.0))):
        env = create_v4_env(n_envs=1, mode=mode, n_per_team=1, use_v2_swimmers=False)
        try:
            n_agents = env.obs.shape[1]
            obs, _ = reset_v4_env(env, 0, [16] * n_agents, seed=8200 + mode, scenario_id=0)
            assert (float(obs[0, 46]), float(obs[0, 55]), float(obs[0, 64])) == exp_mask, (
                f"mode={mode}: presence mask {(obs[0, 46], obs[0, 55], obs[0, 64])} != {exp_mask}"
            )
            if exp_mask[0] == 0.0:
                assert np.allclose(obs[0, 46:55], 0.0), "Absent teammate slice must be exact 0"
            if exp_mask[1] == 0.0:
                assert np.allclose(obs[0, 55:64], 0.0), "Absent opp0 slice must be exact 0"
            if exp_mask[2] == 0.0:
                assert np.allclose(obs[0, 64:73], 0.0), "Absent opp1 slice must be exact 0"
        finally:
            env.close()

    # 2) 2v2 zero Enemy-2 aliasing: perturb ONLY Red slot 1 while keeping Blue teammate stationary
    def _run_with_opp1_action(opp1_fwd: float) -> np.ndarray:
        env = create_v4_env(n_envs=1, mode=3, n_per_team=2, use_v2_swimmers=False)
        try:
            reset_v4_env(env, 0, [16, 18, 12, 16], seed=8209, scenario_id=0)
            acts = np.zeros((1, 4, CORTEX_V4_ACT_DIM), dtype=np.float32)
            acts[0, :3, 3] = -1.0  # Blue 0, Blue 1 (teammate), Red 0 brake
            acts[0, 3, 0] = opp1_fwd
            acts[0, 3, 3] = 1.0
            obs = None
            for _ in range(15):
                obs, _, _, _, _, _ = step_v4_env(env, acts, shaping_w=0.0)
            return obs[0, 0].copy()  # Blue slot 0 obs
        finally:
            env.close()

    obs_pos = _run_with_opp1_action(1.0)
    obs_neg = _run_with_opp1_action(-1.0)
    # Teammate slice obs[46:55] MUST NOT change when only Red slot 1 moves
    mate_diff = float(np.max(np.abs(obs_pos[46:55] - obs_neg[46:55])))
    opp_diff = float(np.max(np.abs(obs_pos[55:73] - obs_neg[55:73])))
    assert mate_diff < 1e-4, f"Enemy-2 aliased into Teammate slice! mate_diff={mate_diff}"
    assert opp_diff > 1e-3, f"Opponent slices did not reflect Red slot 1 movement (opp_diff={opp_diff})"


@pytest.mark.feature("F3")
def test_t2_b3_fuel_pad_weighted_presence_and_gstate_readiness() -> None:
    """T2-B3: obs[73] is strictly in {0.0, 0.40, 0.65} and gstate[68..74] stays in [0.0, 1.0]."""
    env = create_v4_env(n_envs=1, mode=3, use_v2_swimmers=False)
    try:
        obs, gs = reset_v4_env(env, 0, [16, 18, 12, 16], seed=8301, scenario_id=0)
        valid_pad_weights = (0.0, 0.40, 0.65)
        for ai in range(4):
            val = float(obs[ai, 73])
            assert any(abs(val - v) < 1e-3 for v in valid_pad_weights), (
                f"obs[73] nearest pad weight {val} not in {valid_pad_weights}"
            )
            if val == 0.0:
                assert np.allclose(obs[ai, 74:76], 0.0), "No active pad must zero obs[74:76]"

        readiness = gs[0, 68:74]
        assert np.all((readiness >= -1e-6) & (readiness <= 1.0 + 1e-6)), (
            f"gstate[68..74] pad readiness out of [0, 1]: {readiness}"
        )
    finally:
        env.close()


@pytest.mark.feature("F3", "F4")
def test_t2_b4_low_and_zero_fuel_limp_home_boundary() -> None:
    """T2-B4: fuel < 0.15 flips obs[4] (is_limp) to 1.0; zero fuel never goes negative or NaN."""
    env = create_v4_env(n_envs=1, mode=3, use_v2_swimmers=False)
    try:
        obs0, _ = reset_v4_env(env, 0, [16, 18, 12, 16], seed=8401, scenario_id=6)  # low-fuel crisis
        acts = np.zeros((1, 4, CORTEX_V4_ACT_DIM), dtype=np.float32)
        acts[:, :, 0] = 1.0
        acts[:, :, 3] = 1.0  # burn fuel down to 0
        saw_limp = False
        min_fuel = 1.0
        for step_i in range(120):
            if step_i >= 90:
                acts[:, :, 3] = -1.0  # test 5% floor at zero fuel
            obs, gs, rew, _, _, _ = step_v4_env(env, acts, shaping_w=0.0)
            assert np.all(np.isfinite(obs)) and np.all(np.isfinite(gs)) and np.all(np.isfinite(rew))
            for ai in range(4):
                fuel = float(obs[0, ai, 3])
                is_limp = float(obs[0, ai, 4])
                min_fuel = min(min_fuel, fuel)
                assert fuel >= -1e-6, f"Fuel went negative: {fuel}"
                if fuel < 0.15 - 1e-4:
                    assert is_limp == 1.0, f"fuel={fuel:.4f} < 0.15 but is_limp={is_limp}"
                    saw_limp = True
                elif fuel >= 0.15 + 1e-4:
                    assert is_limp == 0.0, f"fuel={fuel:.4f} >= 0.15 but is_limp={is_limp}"

        st = get_v4_stats(env)[0]
        assert saw_limp and float(st[3]) > 0.0, f"Low-fuel crisis never entered limp mode (min_fuel={min_fuel}, limp_frac={st[3]})"
    finally:
        env.close()


@pytest.mark.feature("F4")
def test_t2_b5_out_of_range_and_non_finite_action_inputs() -> None:
    """T2-B5: +/-5.0 actions clamp identically to +/-1.0; NaN/Inf rejected or sanitized without NaN leakage."""
    def _step_once(act_val: float) -> np.ndarray:
        env = create_v4_env(n_envs=1, mode=3, use_v2_swimmers=False)
        try:
            reset_v4_env(env, 0, [16, 18, 12, 16], seed=8501, scenario_id=0)
            acts = np.full((1, 4, CORTEX_V4_ACT_DIM), act_val, dtype=np.float32)
            obs, gs, rew, _, _, _ = step_v4_env(env, acts, shaping_w=0.0)
            assert np.all(np.isfinite(obs)) and np.all(np.isfinite(gs)) and np.all(np.isfinite(rew))
            return obs.copy()
        finally:
            env.close()

    o_1 = _step_once(1.0)
    o_5 = _step_once(5.0)
    assert np.allclose(o_1, o_5, atol=1e-5), "Actions > +1.0 were not clamped identically to +1.0"

    o_m1 = _step_once(-1.0)
    o_m5 = _step_once(-5.0)
    assert np.allclose(o_m1, o_m5, atol=1e-5), "Actions < -1.0 were not clamped identically to -1.0"

    # Non-finite actions: either raise clean exception OR sanitize safely with strictly finite outputs
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        env = create_v4_env(n_envs=1, mode=3, use_v2_swimmers=False)
        try:
            reset_v4_env(env, 0, [16, 18, 12, 16], seed=8502, scenario_id=0)
            acts = np.zeros((1, 4, CORTEX_V4_ACT_DIM), dtype=np.float32)
            acts[0, 0, 0] = bad_val
            try:
                obs, gs, rew, _, _, _ = step_v4_env(env, acts, shaping_w=0.0)
                assert np.all(np.isfinite(obs)) and np.all(np.isfinite(gs)) and np.all(np.isfinite(rew)), (
                    f"Non-finite action {bad_val} leaked NaN/Inf into simulation state!"
                )
            except (ValueError, RuntimeError):
                pass
        finally:
            env.close()


@pytest.mark.feature("F3")
def test_t2_b6_match_urgency_saturation_boundaries() -> None:
    """T2-B6: obs[11..14] = (clamp(score_diff/3, -1, 1), clamp(1-t/max_t, 0, 1), is_tied) stays strictly bounded."""
    env = create_v4_env(n_envs=1, mode=3, use_v2_swimmers=False)
    try:
        obs0, _ = reset_v4_env(env, 0, [16, 18, 12, 16], seed=8601, scenario_id=0)
        assert abs(float(obs0[0, 12]) - 1.0) < 1e-4, f"time_rem at t=0 must be 1.0, got {obs0[0, 12]}"
        prev_t_rem = float(obs0[0, 12])
        acts = np.zeros((1, 4, CORTEX_V4_ACT_DIM), dtype=np.float32)
        acts[:, :, 3] = -1.0
        for _ in range(100):
            obs, _, _, done, _, _ = step_v4_env(env, acts, shaping_w=0.0)
            sd = float(obs[0, 0, 11])
            tr = float(obs[0, 0, 12])
            tied = float(obs[0, 0, 13])
            assert -1.0 <= sd <= 1.0, f"score_diff_norm out of [-1, 1]: {sd}"
            assert 0.0 <= tr <= prev_t_rem + 1e-6, f"time_rem did not decay monotonically: {tr} > {prev_t_rem}"
            assert tied in (0.0, 1.0), f"is_tied must be binary 0/1, got {tied}"
            prev_t_rem = tr
            if int(done[0]) != 0:
                break
        assert prev_t_rem < 0.92, "time_rem failed to decrease over 100 steps"
    finally:
        env.close()


@pytest.mark.feature("F9")
def test_t2_b7_browser_viewer_rapid_preset_switch_and_reset_integrity() -> None:
    """T2-B7: Rapid preset switching & restart in Playwright yields 0 errors, 0 NaNs, and clean timer reset."""
    html_p = require_file(FLUID_DIST_DIR / "fluid_team.html", "Bundled browser HTML arena")
    probe = run_playwright_probe(
        html_p,
        steps=[
            {"op": "restart", "size": 2, "preset": "champ_vs_spec", "seed": 1},
            {"op": "step_ticks", "ticks": 30},
            {"op": "restart", "size": 2, "preset": "champ_mirror", "seed": 2},
            {"op": "get_state"},
            {"op": "step_ticks", "ticks": 30},
            {"op": "restart", "size": 2, "preset": "champ_vs_swim", "seed": 3},
            {"op": "get_state"},
            {"op": "step_ticks", "ticks": 30},
            {"op": "get_state"},
        ],
    )
    assert probe["page_errors"] == [], f"Page errors on rapid preset switch: {probe['page_errors']}"
    assert probe["console_errors"] == [], f"Console errors on rapid preset switch: {probe['console_errors']}"

    st_after_r2 = probe["results"][3]["state"]
    st_after_r3 = probe["results"][6]["state"]
    st_end = probe["results"][8]["state"]
    assert float(st_after_r2["t"]) < 0.05 and float(st_after_r3["t"]) < 0.05, (
        f"Restart did not reset match timer cleanly: r2={st_after_r2['t']}, r3={st_after_r3['t']}"
    )
    assert float(st_end["t"]) >= 0.4, f"Simulation did not advance after final restart: t={st_end['t']}"
    assert len(st_end.keys()) > 3, f"__getTeamState() missing expanded F9 telemetry: {sorted(st_end.keys())}"
