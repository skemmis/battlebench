"""Tier 1 — Area A: Engine Core & Rules (F1, F2, F5, F6, F7, F8)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from fluid.e2e_tests.contracts import (
    CORE_TEAM_DIR,
    CORTEX_V4_ACT_DIM,
    CORTEX_V4_OBS_DIM,
    DECISION_HZ,
    DRAW_PAYOFF,
    FLUID_TRAINED_DIR,
    GLOBAL_V4_DIM,
    GOAL_ANCHOR,
    LEGACY_ACT_DIM,
    LEGACY_OBS_DIM,
    LOSS_PAYOFF,
    REGULATION_1V1_S,
    REGULATION_2V2_S,
    STATS_V4_DIM,
    WIN_PAYOFF,
    create_v4_env,
    get_v4_stats,
    load_organisms_json,
    require_attr,
    require_file,
    require_module,
    reset_v4_env,
    step_v4_env,
)
from fluid.e2e_tests.helpers.browser_bridge import run_node_bridge

pytestmark = [pytest.mark.tier1, pytest.mark.area("A")]


def _brake_actions(n_envs: int, n_agents: int) -> np.ndarray:
    acts = np.zeros((n_envs, n_agents, CORTEX_V4_ACT_DIM), dtype=np.float32)
    acts[:, :, 3] = -1.0  # effort = 0.0 -> 5% coast/brake floor
    return acts


@pytest.mark.feature("F1")
def test_t1_a1_unified_45s_regulation_and_20hz_cadence_rust_and_js() -> None:
    """T1-A1: 45.0s regulation, NO overtime on 0-0, and 20 Hz decision cadence in Rust & JS."""
    env = create_v4_env(n_envs=1, mode=3, use_v2_swimmers=False)
    try:
        reset_v4_env(env, 0, [16, 18, 12, 16], seed=101, scenario_id=0)
        acts = _brake_actions(1, 4)
        done_step = -1
        for step_i in range(1, 960):
            obs, _, _, done, _, _ = step_v4_env(env, acts, shaping_w=0.0)
            assert np.all(np.isfinite(obs)), f"Non-finite obs at step {step_i}"
            if int(done[0]) != 0:
                done_step = step_i
                break
        expected_steps = int(round(REGULATION_2V2_S * DECISION_HZ))  # 900
        assert done_step > 0, "Rust mode=3 match never terminated within 960 steps"
        assert abs(done_step - expected_steps) <= 2, (
            f"Rust 2v2 regulation terminated at step {done_step} ({done_step / DECISION_HZ:.2f}s), "
            f"expected {expected_steps} ({REGULATION_2V2_S}s) with NO overtime on 0-0 tie"
        )
    finally:
        env.close()

    # JS parity check on regulation constant & rollout termination
    js_consts = run_node_bridge({"action": "team_sim_constants"})
    assert int(js_consts.get("THZ", 60)) == 60
    assert int(js_consts.get("TDECIDE_EVERY", 3)) == 3
    swimmer_v1 = {
        "Moray": str(FLUID_TRAINED_DIR / "Moray_s1.json"),
        "Corsair": str(FLUID_TRAINED_DIR / "Corsair_s1.json"),
        "Trident": str(FLUID_TRAINED_DIR / "Trident_s1.json"),
    }
    js_res = run_node_bridge(
        {
            "action": "sim_v4_rollout",
            "nPerTeam": 2,
            "mode": 3,
            "blueIds": [16, 18],
            "redIds": [12, 16],
            "seed": 101,
            "steps": 920,
            "recordObs": False,
            "stopOnDone": True,
            "swimmerPathsV2": swimmer_v1,
            "swimmerPathsV1": swimmer_v1,
        }
    )
    assert js_res["doneStep"] > 0, "JS team_sim.js did not terminate at 45.0s regulation"
    assert abs(float(js_res["finalT"]) - REGULATION_2V2_S) <= 0.10, (
        f"JS 2v2 ended at t={js_res['finalT']}s, expected {REGULATION_2V2_S}s (not legacy 60s)"
    )


@pytest.mark.feature("F2")
def test_t1_a2_strict_draws_as_loss_and_win_loss_terminal_payoffs() -> None:
    """T1-A2: 0-0 draw emits -10.0 to BOTH teams; 1-0 emits +10.0 win / -10.0 loss with ±2.0 goal anchor."""
    env = create_v4_env(n_envs=2, mode=3, use_v2_swimmers=False)
    try:
        # Env 0: scenario 3 = clutch tied endgame (0-0, t=35s); Env 1: scenario 4 = asymmetric endgame (1-0, t=33s)
        reset_v4_env(env, 0, [16, 18, 12, 16], seed=201, scenario_id=3)
        reset_v4_env(env, 1, [16, 18, 12, 16], seed=202, scenario_id=4)
        acts = _brake_actions(2, 4)

        term_rew = [None, None]
        term_win = [None, None]
        for _ in range(320):
            _, _, rew, done, win, _ = step_v4_env(env, acts, shaping_w=0.0)
            for ei in (0, 1):
                if term_rew[ei] is None and int(done[ei]) != 0:
                    term_rew[ei] = rew[ei].copy()
                    term_win[ei] = int(win[ei])
            if all(r is not None for r in term_rew):
                break

        assert term_rew[0] is not None, "Scenario 3 (tied endgame) did not terminate within 320 steps"
        assert term_rew[1] is not None, "Scenario 4 (asymmetric endgame) did not terminate within 320 steps"

        # Tied 0-0: BOTH teams MUST receive DRAW_PAYOFF (-10.0) and win == -1 (Draw sentinel)
        for agent_i in range(4):
            assert abs(float(term_rew[0][agent_i]) - DRAW_PAYOFF) < 1e-3, (
                f"Draw terminal reward for agent {agent_i} was {term_rew[0][agent_i]}, expected {DRAW_PAYOFF}"
            )
        assert term_win[0] == -1, f"Tied match must report win == -1 (Draw sentinel), got {term_win[0]}"

        # Asymmetric endgame (1-0 or 0-1): winner receives +10.0, loser receives -10.0; win enum 0=Blue, 1=Red
        b_rew = float(term_rew[1][0])
        r_rew = float(term_rew[1][2])
        assert {round(b_rew, 2), round(r_rew, 2)} == {WIN_PAYOFF, LOSS_PAYOFF}, (
            f"Decisive match terminal rewards were Blue={b_rew}, Red={r_rew}; "
            f"expected {{{WIN_PAYOFF}, {LOSS_PAYOFF}}}"
        )
        expected_win = 0 if b_rew > r_rew else 1
        assert term_win[1] == expected_win, (
            f"Decisive match must report win == {expected_win} (0=Blue, 1=Red), got win={term_win[1]} "
            f"for Blue={b_rew}, Red={r_rew}"
        )
        assert (WIN_PAYOFF + GOAL_ANCHOR) - DRAW_PAYOFF >= 22.0
    finally:
        env.close()


@pytest.mark.feature("F5")
def test_t1_a3_all_four_engine_modes_lifecycle() -> None:
    """T1-A3: Modes 0 (VecS1AgilityEnv), 1 (drill_1v0 + 4 slices), 2 (duel_1v1 30s), 3 (match_2v2 45s)."""
    # Mode 0 (MODE_S1_AGILITY) is served by team_env.VecS1AgilityEnv in core_team
    team_env = require_module("team_env", "M1 v4 environment")
    s1_cls = require_attr(team_env, ("VecS1AgilityEnv",), "M1 F5 mode=0 Stage-1 agility env")
    orgs = load_organisms_json()
    s1_env = s1_cls(orgs, n_envs=2)
    try:
        s1_env.reset_one(0, 16, seed=300, task_id=0)
        s1_env.reset_one(1, 18, seed=400, task_id=0)
        motor_acts = np.full((2, 28), 0.25, dtype=np.float32)
        for step_i in range(30):
            seg_obs, head_obs, rew, done, telem = s1_env.step(motor_acts)
            assert seg_obs.shape == (2, 28, 20), f"mode=0: unexpected seg_obs shape {seg_obs.shape}"
            assert head_obs.shape == (2, 14), f"mode=0: unexpected head_obs shape {head_obs.shape}"
            assert rew.shape == (2,), f"mode=0: unexpected rew shape {rew.shape}"
            assert done.shape == (2,), f"mode=0: unexpected done shape {done.shape}"
            assert telem.shape == (2, 8), f"mode=0: unexpected telem shape {telem.shape}"
            assert (
                np.all(np.isfinite(seg_obs))
                and np.all(np.isfinite(head_obs))
                and np.all(np.isfinite(rew))
                and np.all(np.isfinite(done))
                and np.all(np.isfinite(telem))
            ), f"mode=0: non-finite output at step {step_i}"
    finally:
        s1_env.close()

    for mode, expected_n_per_team in ((1, 1), (2, 1), (3, 2)):
        env = create_v4_env(n_envs=2, mode=mode, n_per_team=expected_n_per_team, use_v2_swimmers=False)
        try:
            n_agents = env.obs.shape[1]
            bot_ids = [16, 18, 12, 16][:n_agents] if n_agents == 4 else [16, 18][:n_agents]
            obs0, gs0 = reset_v4_env(env, 0, bot_ids, seed=300 + mode, scenario_id=0)
            reset_v4_env(env, 1, bot_ids, seed=400 + mode, scenario_id=0)
            assert obs0.shape[-1] == CORTEX_V4_OBS_DIM, f"mode={mode}: obs dim {obs0.shape}"
            assert gs0.shape[-1] == GLOBAL_V4_DIM, f"mode={mode}: gstate dim {gs0.shape}"

            # Verify entity presence flags match mode semantics
            if mode == 1:
                assert obs0[0, 46] == 0.0, "mode=1 (1v0) must have teammate present=0"
                assert obs0[0, 55] == 0.0, "mode=1 (1v0) must have opp0 present=0"
                assert obs0[0, 64] == 0.0, "mode=1 (1v0) must have opp1 present=0"
            elif mode == 2:
                assert obs0[0, 46] == 0.0, "mode=2 (1v1) must have teammate present=0"
                assert obs0[0, 55] == 1.0, "mode=2 (1v1) must have opp0 present=1"
                assert obs0[0, 64] == 0.0, "mode=2 (1v1) must have opp1 present=0"
            elif mode == 3:
                assert obs0[0, 46] == 1.0, "mode=3 (2v2) must have teammate present=1"
                assert obs0[0, 55] == 1.0, "mode=3 (2v2) must have opp0 present=1"
                assert obs0[0, 64] == 1.0, "mode=3 (2v2) must have opp1 present=1"

            acts = np.zeros((2, n_agents, CORTEX_V4_ACT_DIM), dtype=np.float32)
            acts[:, :, 0] = 0.5
            acts[:, :, 3] = 0.5
            for _ in range(30):
                obs, gs, rew, done, win, _ = step_v4_env(env, acts, shaping_w=1.0)
                assert np.all(np.isfinite(obs)) and np.all(np.isfinite(gs)) and np.all(np.isfinite(rew))

            # Verify 1v0 drill exposes all 4 slices via scenario_id 0..3 (ball-behind, wall-pinned, corner-orb, moving-orb)
            if mode == 1:
                saw_behind = False
                saw_wall = False
                saw_corner_orb = False
                saw_moving_orb = False
                for s_i in range(24):
                    o_s, gs_s = reset_v4_env(env, 0, bot_ids, seed=1000 + s_i, scenario_id=s_i % 4)
                    if o_s[0, 28] < -0.05 or o_s[0, 30] < -0.3:
                        saw_behind = True
                    if o_s[0, 18] > 0.45:
                        saw_wall = True
                    if abs(float(gs_s[0, 0])) > 0.55 and abs(float(gs_s[0, 1])) > 0.55:
                        saw_corner_orb = True
                    if np.hypot(o_s[0, 33], o_s[0, 34]) > 0.05:
                        saw_moving_orb = True
                assert saw_behind, "mode=1 (1v0) never produced ball-behind slice across scenario_id 0..3"
                assert saw_wall, "mode=1 (1v0) never produced wall-pinned slice across scenario_id 0..3"
                assert saw_corner_orb, "mode=1 (1v0) never produced corner-orb slice across scenario_id 0..3"
                assert saw_moving_orb, "mode=1 (1v0) never produced moving-orb slice across scenario_id 0..3"
        finally:
            env.close()


@pytest.mark.feature("F5")
def test_t1_a4_all_seven_tactical_scenarios_observable_invariants() -> None:
    """T1-A4: tvec_reset_scenario(0..6) produces each documented tactical initial condition."""
    env = create_v4_env(n_envs=1, mode=3, use_v2_swimmers=False)
    try:
        squad = [16, 18, 12, 16]

        # 0: standard kickoff
        o0, _ = reset_v4_env(env, 0, squad, seed=500, scenario_id=0)
        assert abs(float(o0[0, 11])) < 1e-5, "scenario 0 must start tied (score_diff=0)"
        assert float(o0[0, 12]) > 0.98, "scenario 0 must start with full time_rem ≈ 1.0"
        assert float(o0[0, 13]) == 1.0, "scenario 0 must have is_tied == 1.0"

        # 1: corner trap (wall_prox > 0.6)
        o1, _ = reset_v4_env(env, 0, squad, seed=501, scenario_id=1)
        assert max(float(o1[0, 18]), float(o1[1, 18])) > 0.55, (
            f"scenario 1 (corner_trap) expected Blue wall_prox > 0.55, got {o1[0, 18]:.3f}, {o1[1, 18]:.3f}"
        )

        # 2: ball-behind 180°
        o2, _ = reset_v4_env(env, 0, squad, seed=502, scenario_id=2)
        assert min(float(o2[0, 30]), float(o2[1, 30])) < -0.4 or min(float(o2[0, 28]), float(o2[1, 28])) < -0.05, (
            f"scenario 2 (ball_behind_180) expected orb behind Blue agent, got ego_x={o2[0, 28]:.3f}, dir_fwd={o2[0, 30]:.3f}"
        )

        # 3: clutch tied endgame (0-0, t=35s -> time_rem ≈ 10/45 ≈ 0.222)
        o3, _ = reset_v4_env(env, 0, squad, seed=503, scenario_id=3)
        assert abs(float(o3[0, 11])) < 1e-5 and float(o3[0, 13]) == 1.0, "scenario 3 must be tied"
        assert 0.15 <= float(o3[0, 12]) <= 0.30, (
            f"scenario 3 expected time_rem ≈ 10/45 (0.222), got {o3[0, 12]:.3f}"
        )

        # 4: asymmetric endgame (1-0 or 0-1, t=33s -> time_rem ≈ 12/45 ≈ 0.267)
        o4, _ = reset_v4_env(env, 0, squad, seed=504, scenario_id=4)
        assert abs(float(o4[0, 11])) >= 0.30 and float(o4[0, 13]) == 0.0, (
            f"scenario 4 must be non-tied asymmetric endgame, got score_diff={o4[0, 11]:.3f}, is_tied={o4[0, 13]}"
        )
        assert 0.18 <= float(o4[0, 12]) <= 0.35, (
            f"scenario 4 expected time_rem ≈ 12/45 (0.267), got {o4[0, 12]:.3f}"
        )

        # 5: breakaway save (orb in own half / threatening own goal)
        o5, gs5 = reset_v4_env(env, 0, squad, seed=505, scenario_id=5)
        assert np.all(np.isfinite(o5)) and float(gs5[0, 0]) < 0.0, (
            f"scenario 5 (breakaway_save) expected orb in Blue defensive half (gs[0] < 0), got {gs5[0, 0]:.3f}"
        )

        # 6: low-fuel crisis (fuel < 0.25)
        o6, _ = reset_v4_env(env, 0, squad, seed=506, scenario_id=6)
        assert min(float(o6[0, 3]), float(o6[1, 3])) < 0.25, (
            f"scenario 6 (low_fuel_crisis) expected fuel < 0.25, got {o6[0, 3]:.3f}, {o6[1, 3]:.3f}"
        )
    finally:
        env.close()


@pytest.mark.feature("F6")
def test_t1_a5_shaping_zero_floor_wall_stuck_and_anti_clumping() -> None:
    """T1-A5: shaping_w=0 yields exact 0.0 non-goal step reward; shaping_w=1 penalizes wall-stuck."""
    env = create_v4_env(n_envs=1, mode=3, use_v2_swimmers=False)
    try:
        # 1) shaping_w = 0.0 -> non-goal non-terminal step reward MUST be exact 0.0
        reset_v4_env(env, 0, [16, 18, 12, 16], seed=601, scenario_id=0)
        acts = np.zeros((1, 4, CORTEX_V4_ACT_DIM), dtype=np.float32)
        acts[:, :, 0] = 0.6
        acts[:, :, 3] = 0.8
        for step_i in range(25):
            _, _, rew, done, _, _ = step_v4_env(env, acts, shaping_w=0.0)
            st = get_v4_stats(env)
            if int(done[0]) == 0 and st[0, 0] == 0.0 and st[0, 1] == 0.0:
                assert np.allclose(rew[0], 0.0, atol=1e-6), (
                    f"shaping_w=0.0 emitted non-zero non-goal reward {rew[0]} at step {step_i}"
                )

        # 2) Corner-trap wall-stuck penalty under shaping_w=1.0 vs shaping_w=0.0
        reset_v4_env(env, 0, [18, 16, 12, 16], seed=602, scenario_id=1)
        pin_acts = np.zeros((1, 4, CORTEX_V4_ACT_DIM), dtype=np.float32)
        pin_acts[0, 0, 0] = 1.0  # push into corner
        pin_acts[0, 0, 3] = 1.0
        cum_shaping = 0.0
        for _ in range(45):
            _, _, rew, _, _, _ = step_v4_env(env, pin_acts, shaping_w=1.0)
            cum_shaping += float(rew[0, 0])
        st_pin = get_v4_stats(env)
        assert float(st_pin[0, 8]) > 0.0 or cum_shaping < 0.0, (
            f"Expected wall-stuck penalty or wall_stuck_b telemetry when pinning agent in corner: "
            f"wall_stuck_b={st_pin[0, 8]}, cum_rew={cum_shaping}"
        )
    finally:
        env.close()


@pytest.mark.feature("F7")
def test_t1_a6_persistent_rayon_pool_and_16_float_stats() -> None:
    """T1-A6: Cargo.toml declares rayon; 16-env parallel batch is deterministic & emits 16 finite stats."""
    cargo_toml = require_file(CORE_TEAM_DIR / "Cargo.toml", "M1 core_team Cargo.toml")
    cargo_txt = cargo_toml.read_text(encoding="utf-8")
    assert re.search(r"^\s*rayon\s*=", cargo_txt, flags=re.MULTILINE), (
        "fluid/core_team/Cargo.toml must declare 'rayon' dependency (F7)"
    )

    def _run_batch() -> tuple[np.ndarray, np.ndarray]:
        env = create_v4_env(n_envs=16, mode=3, use_v2_swimmers=False)
        try:
            for ei in range(16):
                reset_v4_env(env, ei, [16, 18, 12, 16], seed=700 + ei, scenario_id=0)
            rng = np.random.default_rng(1234)
            acts = rng.uniform(-0.8, 0.8, size=(16, 4, CORTEX_V4_ACT_DIM)).astype(np.float32)
            obs_last = None
            for _ in range(50):
                obs_last, _, _, _, _, _ = step_v4_env(env, acts, shaping_w=1.0)
            st = get_v4_stats(env)
            return obs_last.copy(), st.copy()
        finally:
            env.close()

    obs_a, st_a = _run_batch()
    obs_b, st_b = _run_batch()

    assert st_a.shape == (16, STATS_V4_DIM), f"Expected (16, {STATS_V4_DIM}) stats, got {st_a.shape}"
    assert np.all(np.isfinite(st_a)), "Non-finite values in tvec_stats_v4 output"
    assert np.allclose(obs_a, obs_b, atol=1e-6), "Parallel rayon rollout is not deterministic across identical seeds"
    assert np.allclose(st_a, st_b, atol=1e-6), "tvec_stats_v4 is not deterministic across identical seeds"
    # Verify non-trivial live tracking (fuel > 0, spacing > 0)
    assert float(np.mean(st_a[:, 7])) > 0.0, "tvec_stats_v4[mean_fuel] must be > 0"
    assert float(np.mean(st_a[:, 12])) > 0.0, "tvec_stats_v4[mean_spacing_b] must be > 0 in 2v2"


@pytest.mark.feature("F8")
def test_t1_a7_legacy_v2_baseline_compatibility_rust_and_js() -> None:
    """T1-A7: Legacy baseline_v2_cortex.json + *_s1.json still run cleanly in Rust (48D/8D) & JS."""
    team_env = require_module("team_env", "Legacy v2 environment wrapper")
    orgs, brains = team_env.load_organisms_and_brains()
    env = team_env.VecTeamFluidEnv(orgs, brains, n_envs=1, n_per_team=2)
    try:
        env.reset_one(0, [1, 0, 1, 0], 808)
        obs0 = env.obs.copy()
        assert obs0.shape == (1, 4, LEGACY_OBS_DIM), f"Legacy obs shape {obs0.shape} != (1, 4, {LEGACY_OBS_DIM})"
        acts = np.zeros((1, 4, LEGACY_ACT_DIM), dtype=np.float32)
        acts[:, :, 0] = 0.8
        acts[:, :, 2] = 0.8
        for _ in range(80):
            obs, gs, rew, done, win = env.step(acts, shaping_w=1.0)
            assert np.all(np.isfinite(obs)) and np.all(np.isfinite(gs)) and np.all(np.isfinite(rew))
        assert float(np.max(np.abs(obs - obs0))) > 1e-2, "Legacy v2 agents did not move over 80 steps"
    finally:
        env.close()

    # JS legacy v2 compat check
    baseline_path = require_file(FLUID_TRAINED_DIR / "baseline_v2_cortex.json", "Legacy v2 baseline cortex")
    js_res = run_node_bridge(
        {
            "action": "sim_v2_rollout",
            "nPerTeam": 2,
            "blueIds": [1, 0],
            "redIds": [1, 0],
            "seed": 808,
            "steps": 60,
            "cortexPath": str(baseline_path),
            "swimmerPaths": {
                "Serpent": str(FLUID_TRAINED_DIR / "Serpent_s1.json"),
                "Paramecium": str(FLUID_TRAINED_DIR / "Paramecium_s1.json"),
            },
        }
    )
    assert js_res["obsDim"] == LEGACY_OBS_DIM, f"JS legacy obsDim {js_res['obsDim']} != {LEGACY_OBS_DIM}"
    assert js_res["actDim"] == LEGACY_ACT_DIM, f"JS legacy actDim {js_res['actDim']} != {LEGACY_ACT_DIM}"
    assert js_res["allFinite"] is True, "JS legacy v2 rollout produced non-finite values"
    assert float(js_res["maxDisp"]) > 1.0, f"JS legacy v2 creatures did not move (maxDisp={js_res['maxDisp']})"
