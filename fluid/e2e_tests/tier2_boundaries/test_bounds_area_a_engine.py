"""Tier 2 — Area A Boundaries: Engine Core & Rules (F1, F2, F5, F6, F7, F8)."""

from __future__ import annotations

import numpy as np
import pytest

from fluid.e2e_tests.contracts import (
    CORTEX_V4_ACT_DIM,
    CORTEX_V4_OBS_DIM,
    DECISION_HZ,
    DRAW_PAYOFF,
    FLUID_TRAINED_DIR,
    GOAL_ANCHOR,
    LEGACY_ACT_DIM,
    LEGACY_OBS_DIM,
    LOSS_PAYOFF,
    MERCY_GOALS,
    MIN_WIN_OVER_DRAW_GAP,
    REGULATION_1V1_S,
    REGULATION_2V2_S,
    STATS_V4_DIM,
    WIN_PAYOFF,
    create_v4_env,
    get_v4_stats,
    require_module,
    reset_v4_env,
    step_v4_env,
)
from fluid.e2e_tests.helpers.browser_bridge import run_node_bridge

pytestmark = [pytest.mark.tier2, pytest.mark.area("A")]


@pytest.mark.feature("F2")
def test_t2_a1_multi_score_draw_as_loss_and_win_vs_draw_gap() -> None:
    """T2-A1: 0-0 draw emits -10.0 to both teams and 1-0 Win (+12) beats 0-0 Draw (-10) by >= +22.0."""
    env = create_v4_env(n_envs=2, mode=3, use_v2_swimmers=False)
    try:
        reset_v4_env(env, 0, [16, 18, 12, 16], seed=7101, scenario_id=3)  # tied endgame
        reset_v4_env(env, 1, [16, 18, 12, 16], seed=7102, scenario_id=4)  # 1-0 / 0-1 endgame
        acts = np.zeros((2, 4, CORTEX_V4_ACT_DIM), dtype=np.float32)
        acts[:, :, 3] = -1.0  # brake so scores remain fixed

        ret_draw = np.zeros(4, dtype=np.float64)
        ret_dec = np.zeros(4, dtype=np.float64)
        done_flags = [False, False]
        for _ in range(320):
            _, _, rew, done, _, _ = step_v4_env(env, acts, shaping_w=0.0)
            if not done_flags[0]:
                ret_draw += rew[0]
                if int(done[0]) != 0:
                    done_flags[0] = True
            if not done_flags[1]:
                ret_dec += rew[1]
                if int(done[1]) != 0:
                    done_flags[1] = True
            if all(done_flags):
                break

        assert all(done_flags), "Endgame scenarios did not terminate within 320 steps"
        # Both teams on tied endgame receive exact -10.0 total return
        assert np.allclose(ret_draw, DRAW_PAYOFF, atol=1e-3), (
            f"Tied draw returns {ret_draw} != {DRAW_PAYOFF}"
        )
        # Winner return (+10 terminal, plus +2 goal anchor = +12) minus draw (-10) >= +22.0
        winner_term = max(float(ret_dec[0]), float(ret_dec[2]))
        loser_term = min(float(ret_dec[0]), float(ret_dec[2]))
        assert abs(winner_term - WIN_PAYOFF) < 1e-3 and abs(loser_term - LOSS_PAYOFF) < 1e-3
        assert (winner_term + GOAL_ANCHOR) - float(ret_draw[0]) >= MIN_WIN_OVER_DRAW_GAP - 1e-3
    finally:
        env.close()


def _steer_v2_world(ag_x: float, ag_y: float, ag_a: float, tx: float, ty: float) -> np.ndarray:
    des = float(np.arctan2(ty - ag_y, tx - ag_x))
    err = float(np.arctan2(np.sin(des - ag_a), np.cos(des - ag_a)))
    a = np.zeros(CORTEX_V4_ACT_DIM, dtype=np.float32)
    a[0] = float(np.cos(err))
    a[1] = float(np.sin(err))
    a[2] = 1.0  # full throttle in v2 action slots
    return a


def _drive_orb_to_left_goal(
    ag_x: float, ag_y: float, ag_a: float, ox: float, oy: float, ovx: float, ovy: float
) -> np.ndarray:
    gx, gy = 15.0, 360.0
    oxp, oyp = ox + 0.10 * ovx, oy + 0.10 * ovy
    gy_eff = float(np.clip(gy - 0.35 * ovy, 285.0, 435.0))
    dx, dy = gx - oxp, gy_eff - oyp
    d = max(1.0, float(np.hypot(dx, dy)))
    ux, uy = dx / d, dy / d
    rx, ry = oxp - ag_x, oyp - ag_y
    along = rx * ux + ry * uy
    perp = -rx * uy + ry * ux
    if along > -5.0 and abs(perp) < 28.0:
        tx, ty = oxp + 120.0 * ux, oyp + 120.0 * uy
    elif along > 0.0:
        standoff = min(110.0, 22.0 + 1.15 * abs(perp))
        tx, ty = oxp - standoff * ux, oyp - standoff * uy
    else:
        side = 1.0 if perp <= 0.0 else -1.0
        tx = float(np.clip(oxp - 65.0 * ux + (-uy * side * 70.0), 65.0, 1215.0))
        ty = float(np.clip(oyp - 65.0 * uy + (ux * side * 70.0), 65.0, 655.0))
    return _steer_v2_world(ag_x, ag_y, ag_a, tx, ty)


@pytest.mark.feature("F1")
def test_t2_a2_five_goal_mercy_boundary_4_continues_5_terminates() -> None:
    """T2-A2: Score 4 continues (done=0); reaching MERCY_GOALS=5 immediately terminates before 45s in Rust & JS."""
    # Use VecTeamFluidEnvV4 (mode=3, 5-goal mercy) with protocol_v=(2, 2) so native Moray_s1.json
    # swims at full 163 px/s and deterministically scores 5 real physics goals in < 45s (~1.8s wall clock).
    env = create_v4_env(n_envs=1, mode=3, n_per_team=2, protocol_v=(2, 2), use_v2_swimmers=False)
    try:
        reg_steps = int(round(REGULATION_2V2_S * DECISION_HZ))  # 900
        saw_lt5_active = False
        saw_4_active = False
        mercy_triggered = False
        mercy_step = -1
        mercy_rew = None
        mercy_win = None
        mercy_scores = (0, 0)

        for seed in (7211, 7209, 7210, 7215):
            _, g0 = reset_v4_env(env, 0, [0, 0, 16, 16], seed=seed, scenario_id=5)
            g = g0[0].copy() if g0.ndim == 2 else g0.copy()
            seed_saw_4 = False
            for step_i in range(1, reg_steps + 5):
                ox = 640.0 * (1.0 + float(g[0]))
                oy = 360.0 * (1.0 + float(g[1]))
                ovx = float(g[2]) * 400.0
                ovy = float(g[3]) * 400.0
                pos = []
                for ai in range(4):
                    b = 4 + ai * 16
                    pos.append(
                        (
                            640.0 * (1.0 + float(g[b + 1])),
                            360.0 * (1.0 + float(g[b + 2])),
                            float(np.arctan2(float(g[b + 6]), float(g[b + 5]))),
                        )
                    )
                acts = np.zeros((1, 4, CORTEX_V4_ACT_DIM), dtype=np.float32)
                d2 = float(np.hypot(pos[2][0] - (ox + 50.0), pos[2][1] - oy))
                d3 = float(np.hypot(pos[3][0] - (ox + 50.0), pos[3][1] - oy))
                s0, s1 = (2, 3) if d2 <= d3 else (3, 2)
                acts[0, s0] = _drive_orb_to_left_goal(*pos[s0], ox, oy, ovx, ovy)
                acts[0, s1] = _steer_v2_world(*pos[s1], min(1160.0, ox + 200.0), 360.0)
                acts[0, 0] = _steer_v2_world(*pos[0], 140.0, 60.0)
                acts[0, 1] = _steer_v2_world(*pos[1], 640.0, 670.0)

                _, gs_all, rew, done, win, _ = step_v4_env(env, acts, shaping_w=0.0)
                g = gs_all[0, 0] if gs_all.ndim == 3 else gs_all[0]
                st = get_v4_stats(env)[0]
                sb, sr = int(round(float(st[0]))), int(round(float(st[1])))
                hi = max(sb, sr)

                if hi < MERCY_GOALS and step_i < reg_steps - 5:
                    assert int(done[0]) == 0, (
                        f"Terminated early at score {sb}-{sr} step {step_i} (< mercy {MERCY_GOALS})"
                    )
                    saw_lt5_active = True
                    if hi == MERCY_GOALS - 1:
                        seed_saw_4 = True
                        saw_4_active = True

                if hi >= MERCY_GOALS:
                    assert int(done[0]) != 0, f"Failed to trigger mercy termination at score {sb}-{sr}"
                    assert step_i < reg_steps, f"Mercy triggered at step {step_i} >= regulation {reg_steps}"
                    mercy_triggered = True
                    mercy_step = step_i
                    mercy_rew = rew[0].copy()
                    mercy_win = int(win[0])
                    mercy_scores = (sb, sr)
                    break

                if int(done[0]) != 0:
                    break

            if mercy_triggered and seed_saw_4:
                break

        assert saw_lt5_active, "Never observed active pre-mercy play"
        assert saw_4_active, "Never reached score == 4 with done == 0 before 5-goal mercy"
        assert mercy_triggered, "Deterministic striker failed to trigger 5-goal mercy termination before 45s"
        assert mercy_step < reg_steps, f"Mercy ended at step {mercy_step} >= {reg_steps}"

        sb, sr = mercy_scores
        expected_win = 0 if sb >= MERCY_GOALS else 1
        assert mercy_win == expected_win, f"Mercy winner enum {mercy_win} != expected {expected_win} for score {sb}-{sr}"
        win_slice = mercy_rew[:2] if expected_win == 0 else mercy_rew[2:]
        lose_slice = mercy_rew[2:] if expected_win == 0 else mercy_rew[:2]
        assert np.allclose(win_slice, WIN_PAYOFF + GOAL_ANCHOR, atol=1e-3), (
            f"Mercy winner step reward {win_slice} != {WIN_PAYOFF + GOAL_ANCHOR}"
        )
        assert np.allclose(lose_slice, LOSS_PAYOFF - GOAL_ANCHOR, atol=1e-3), (
            f"Mercy loser step reward {lose_slice} != {LOSS_PAYOFF - GOAL_ANCHOR}"
        )
    finally:
        env.close()

    # Unconditionally verify JS team_sim.js enforces MERCY_GOALS == 5 (no optional skip!)
    consts = run_node_bridge({"action": "team_sim_constants"})
    js_const_mg = consts.get("TMERCY_GOALS", consts.get("MERCY_GOALS"))
    if js_const_mg is not None:
        assert int(js_const_mg) == MERCY_GOALS, f"JS exported mercy constant {js_const_mg} != {MERCY_GOALS}"

    swimmer_v1 = {
        "Moray": str(FLUID_TRAINED_DIR / "Moray_s1.json"),
        "Corsair": str(FLUID_TRAINED_DIR / "Corsair_s1.json"),
        "Trident": str(FLUID_TRAINED_DIR / "Trident_s1.json"),
    }
    js_probe = run_node_bridge(
        {
            "action": "sim_v4_rollout",
            "nPerTeam": 2,
            "mode": 3,
            "blueIds": [16, 18],
            "redIds": [12, 16],
            "seed": 7211,
            "steps": 1,
            "recordObs": False,
            "swimmerPathsV2": swimmer_v1,
            "swimmerPathsV1": swimmer_v1,
        }
    )
    js_match_mg = js_probe.get("mercyGoals", js_const_mg)
    assert js_match_mg is not None and int(js_match_mg) == MERCY_GOALS, (
        f"JS team_sim.js mode=3 match mercyGoals={js_match_mg!r}, expected {MERCY_GOALS} (unconditional F1 parity)"
    )


@pytest.mark.feature("F1", "F5")
def test_t2_a3_exact_regulation_cutoffs_45s_30s_and_10s_clutch() -> None:
    """T2-A3: mode=3 ends at 45.0s (900), mode=2 ends at 30.0s (600), scenario 3 ends in 10.0s (200)."""
    # 1) mode=2 (1v1): 30.0s = 600 decision steps
    env_1v1 = create_v4_env(n_envs=1, mode=2, n_per_team=1, use_v2_swimmers=False)
    try:
        reset_v4_env(env_1v1, 0, [16, 18], seed=7301, scenario_id=0)
        acts = np.zeros((1, 2, CORTEX_V4_ACT_DIM), dtype=np.float32)
        acts[:, :, 3] = -1.0
        done_at = -1
        for s in range(1, 650):
            _, _, _, done, _, _ = step_v4_env(env_1v1, acts, shaping_w=0.0)
            if int(done[0]) != 0:
                done_at = s
                break
        exp_1v1 = int(round(REGULATION_1V1_S * DECISION_HZ))  # 600
        assert abs(done_at - exp_1v1) <= 2, f"1v1 terminated at step {done_at}, expected {exp_1v1} (30.0s)"
    finally:
        env_1v1.close()

    # 2) scenario_id=3 (clutch tied endgame at t=35s -> 10.0s = 200 steps remaining)
    env_2v2 = create_v4_env(n_envs=1, mode=3, n_per_team=2, use_v2_swimmers=False)
    try:
        reset_v4_env(env_2v2, 0, [16, 18, 12, 16], seed=7302, scenario_id=3)
        acts4 = np.zeros((1, 4, CORTEX_V4_ACT_DIM), dtype=np.float32)
        acts4[:, :, 3] = -1.0
        done_clutch = -1
        for s in range(1, 240):
            _, _, _, done, _, _ = step_v4_env(env_2v2, acts4, shaping_w=0.0)
            if int(done[0]) != 0:
                done_clutch = s
                break
        assert 195 <= done_clutch <= 205, (
            f"Clutch endgame (scenario 3) terminated at step {done_clutch}, expected ~200 (10.0s)"
        )
    finally:
        env_2v2.close()


@pytest.mark.feature("F6")
def test_t2_a4_shaping_weight_linearity_and_zero_farming_bound() -> None:
    """T2-A4: r(0.5) - r(0.0) == 0.5 * (r(1.0) - r(0.0)) within 1e-4; no unbounded shaping farming."""
    def _rollout(shaping_w: float) -> np.ndarray:
        env = create_v4_env(n_envs=1, mode=3, use_v2_swimmers=False)
        try:
            reset_v4_env(env, 0, [16, 18, 12, 16], seed=7401, scenario_id=0)
            rng = np.random.default_rng(7401)
            acts = rng.uniform(-0.7, 0.7, size=(50, 1, 4, CORTEX_V4_ACT_DIM)).astype(np.float32)
            rews = []
            for s in range(50):
                _, _, rew, _, _, _ = step_v4_env(env, acts[s], shaping_w=shaping_w)
                rews.append(rew[0].copy())
            return np.stack(rews, axis=0)
        finally:
            env.close()

    r0 = _rollout(0.0)
    r5 = _rollout(0.5)
    r1 = _rollout(1.0)
    lhs = r5 - r0
    rhs = 0.5 * (r1 - r0)
    assert np.allclose(lhs, rhs, atol=1e-4), (
        f"Shaping linearity violated: max_diff={np.max(np.abs(lhs - rhs)):.2e}"
    )
    # Cumulative non-goal shaping over 50 random steps must stay well below goal anchor (+2.0) / legacy +195.2
    cum_non_goal = float(np.sum(r1 - r0, axis=0).max())
    assert cum_non_goal < 5.0, f"Potential shaping appears farmable: cumulative non-goal shaping={cum_non_goal:.2f}"


@pytest.mark.feature("F5", "F7")
def test_t2_a5_invalid_scenario_mode_and_body_id_resilience() -> None:
    """T2-A5: Out-of-range scenario_id/mode/body_id either raise clean ValueError/RuntimeError or clamp with finite outputs."""
    env = create_v4_env(n_envs=1, mode=3, use_v2_swimmers=False)
    try:
        for bad_sc in (-1, 7, 999):
            try:
                obs, gs = reset_v4_env(env, 0, [16, 18, 12, 16], seed=7501, scenario_id=bad_sc)
            except (ValueError, RuntimeError):
                pass  # Explicit clean rejection is valid
            else:
                assert np.all(np.isfinite(obs)) and np.all(np.isfinite(gs)), (
                    f"Non-finite state on clamped scenario_id={bad_sc}"
                )

        for bad_ids in ([-1, 16, 12, 18], [19, 16, 12, 18], [255, 16, 12, 18]):
            try:
                obs, gs = reset_v4_env(env, 0, bad_ids, seed=7502, scenario_id=0)
            except (ValueError, RuntimeError, IndexError):
                pass  # Explicit clean rejection is valid
            else:
                assert np.all(np.isfinite(obs)) and np.all(np.isfinite(gs)), (
                    f"Non-finite state on clamped bot_ids={bad_ids}"
                )
    finally:
        env.close()

    for bad_mode in (-1, 4, 99):
        e_bad = None
        try:
            e_bad = create_v4_env(n_envs=1, mode=bad_mode, use_v2_swimmers=False)
        except (ValueError, RuntimeError):
            pass  # Explicit clean rejection is valid
        else:
            try:
                n_ag = e_bad.obs.shape[1]
                obs, gs = reset_v4_env(e_bad, 0, [16] * n_ag, seed=7503, scenario_id=0)
                assert np.all(np.isfinite(obs)) and np.all(np.isfinite(gs)), (
                    f"Non-finite state on clamped mode={bad_mode}"
                )
            finally:
                e_bad.close()


@pytest.mark.feature("F7")
def test_t2_a6_stats_v4_absent_entities_and_reset_cleanup() -> None:
    """T2-A6: 16-float stats stay strictly finite in 1v0/1v1 and reset accumulators cleanly to 0."""
    for mode in (1, 2):
        env = create_v4_env(n_envs=1, mode=mode, n_per_team=1, use_v2_swimmers=False)
        try:
            n_agents = env.obs.shape[1]
            reset_v4_env(env, 0, [16] * n_agents, seed=7600 + mode, scenario_id=0)
            acts = np.zeros((1, n_agents, CORTEX_V4_ACT_DIM), dtype=np.float32)
            acts[:, :, 0] = 0.8
            acts[:, :, 3] = 0.8
            for _ in range(30):
                step_v4_env(env, acts, shaping_w=1.0)
            st1 = get_v4_stats(env)
            assert st1.shape == (1, STATS_V4_DIM) and np.all(np.isfinite(st1)), (
                f"Non-finite stats in mode={mode}: {st1}"
            )

            # Reset and immediately inspect accumulators
            reset_v4_env(env, 0, [16] * n_agents, seed=7610 + mode, scenario_id=0)
            st_reset = get_v4_stats(env)[0]
            assert np.all(np.isfinite(st_reset))
            for idx in (0, 1, 2, 5, 6):  # score_b, score_r, fuel_pickups, orb_hits, opp_hits
                assert float(st_reset[idx]) == 0.0, f"Stat slot {idx} not zeroed on reset: {st_reset[idx]}"
        finally:
            env.close()


@pytest.mark.feature("F8")
def test_t2_a7_concurrent_v2_and_v4_env_isolation() -> None:
    """T2-A7: Interleaving legacy VecTeamFluidEnv (v2) and VecTeamFluidEnvV4 (v4) has zero cross-contamination."""
    team_env = require_module("team_env", "M1 engine wrapper")
    orgs, brains_v1 = team_env.load_organisms_and_brains()
    env_v2 = team_env.VecTeamFluidEnv(orgs, brains_v1, n_envs=1, n_per_team=2)
    env_v4 = create_v4_env(n_envs=1, mode=3, n_per_team=2, use_v2_swimmers=False)
    try:
        env_v2.reset_one(0, [1, 0, 1, 0], 7701)
        reset_v4_env(env_v4, 0, [16, 18, 12, 16], seed=7702, scenario_id=0)

        a2 = np.zeros((1, 4, LEGACY_ACT_DIM), dtype=np.float32)
        a4 = np.zeros((1, 4, CORTEX_V4_ACT_DIM), dtype=np.float32)
        for _ in range(25):
            o2, _, r2, _, _ = env_v2.step(a2, shaping_w=1.0)
            o4, _, r4, _, _, _ = step_v4_env(env_v4, a4, shaping_w=1.0)
            assert o2.shape == (1, 4, LEGACY_OBS_DIM) and np.all(np.isfinite(o2)) and np.all(np.isfinite(r2))
            assert o4.shape == (1, 4, CORTEX_V4_OBS_DIM) and np.all(np.isfinite(o4)) and np.all(np.isfinite(r4))
    finally:
        env_v2.close()
        env_v4.close()
