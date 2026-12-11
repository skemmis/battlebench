"""Tier 3 — Cross-Feature Combinations T3-1..T3-5 (Engine + Swimmers + V4 Brains + Parity + Viewer)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from fluid.e2e_tests.contracts import (
    CORTEX_V4_ACT_DIM,
    CORTEX_V4_OBS_DIM,
    DRAW_PAYOFF,
    FLUID_TRAINED_DIR,
    GLOBAL_V4_DIM,
    JS_FRAME_BUDGET_MS,
    LEGACY_ACT_DIM,
    PARITY_TOL,
    STATS_V4_DIM,
    create_v4_env,
    export_v4_brain_json,
    get_v4_stats,
    instantiate_v4_brain,
    require_file,
    reset_v4_env,
    step_v4_brain_deterministic,
    step_v4_env,
)
from fluid.e2e_tests.helpers.browser_bridge import (
    run_build_team,
    run_node_bridge,
    run_playwright_probe,
)

pytestmark = [pytest.mark.tier3]


@pytest.mark.area("A")
@pytest.mark.area("B")
@pytest.mark.area("C")
@pytest.mark.feature("F1", "F3", "F4", "F5", "F12")
def test_t3_1_rust_js_240_step_full_event_deterministic_parity() -> None:
    """T3-1 (Invariant #2): Rust<->JS 240-step deterministic v4 parity < 1e-5 with certified swimmers."""
    swimmers_v2 = {
        "Moray": str(require_file(FLUID_TRAINED_DIR / "Moray_s1_v2.json", "M2 Moray")),
        "Corsair": str(require_file(FLUID_TRAINED_DIR / "Corsair_s1_v2.json", "M2 Corsair")),
        "Trident": str(require_file(FLUID_TRAINED_DIR / "Trident_s1_v2.json", "M2 Trident")),
    }
    steps = 240
    seed = 31001
    squad = [16, 18, 12, 16]

    # Deterministic scripted 11D schedule exercising sprint, corner turn, brake, and propulsor residuals
    sched = np.zeros((steps, 4, CORTEX_V4_ACT_DIM), dtype=np.float32)
    for s in range(steps):
        if s < 60:
            sched[s, :, 0] = 1.0  # forward sprint toward ball / pads
            sched[s, :, 3] = 1.0
        elif s < 120:
            sched[s, :, 0] = 0.7
            sched[s, :, 1] = 0.8 if (s % 40 < 20) else -0.8
            sched[s, :, 3] = 1.0
            sched[s, :, 4] = 0.6  # res_asym
            sched[s, :, 5] = -0.6  # res_curl
        elif s < 160:
            sched[s, :, 3] = -1.0  # 5% brake floor
        else:
            sched[s, :, 0] = 0.9
            sched[s, :, 1] = 0.4
            sched[s, :, 3] = 1.0

    # Rust rollout
    env = create_v4_env(n_envs=1, mode=3, n_per_team=2, use_v2_swimmers=True)
    try:
        obs0, _ = reset_v4_env(env, 0, squad, seed=seed, scenario_id=0)
        rust_obs = [obs0.copy()]
        for s in range(steps):
            obs, _, _, done, _, _ = step_v4_env(env, sched[s : s + 1], shaping_w=0.0)
            rust_obs.append(obs[0].copy())
        rust_stats = get_v4_stats(env)[0]
    finally:
        env.close()

    # JS rollout
    js_res = run_node_bridge(
        {
            "action": "sim_v4_rollout",
            "nPerTeam": 2,
            "mode": 3,
            "blueIds": [16, 18],
            "redIds": [12, 16],
            "seed": seed,
            "steps": steps,
            "actionSchedule": sched.tolist(),
            "swimmerPathsV2": swimmers_v2,
            "swimmerPathsV1": swimmers_v2,
        },
        timeout=60,
    )
    js_obs = np.asarray(js_res["obsHistory"], dtype=np.float32)
    rust_arr = np.stack(rust_obs[: len(js_obs)], axis=0)
    assert js_obs.shape == rust_arr.shape, f"Shape mismatch Rust {rust_arr.shape} vs JS {js_obs.shape}"
    max_diff = float(np.max(np.abs(rust_arr - js_obs)))
    assert max_diff < PARITY_TOL, (
        f"Rust<->JS 240-step v4 parity FAILED: max_abs_diff={max_diff:.2e} >= {PARITY_TOL}"
    )
    # Non-vacuous check: agents actually moved and interacted during the 240-step rollout
    assert float(np.max(np.abs(rust_arr[-1] - rust_arr[0]))) > 0.05
    assert float(rust_stats[5]) > 0.0 or float(rust_stats[2]) > 0.0 or float(np.max(rust_arr[:, :, 18])) > 0.4


@pytest.mark.area("B")
@pytest.mark.area("C")
@pytest.mark.area("D")
@pytest.mark.feature("F3", "F4", "F5", "F12", "F13", "F14")
def test_t3_2_zero_surgery_1v0_to_1v1_to_2v2_progression_both_tracks(tmp_path: Path) -> None:
    """T3-2: Exact same weights for attn_v4 and film_res_v4 drive 1v0 -> 1v1 -> 2v2 with zero weight surgery."""
    for arch in ("attn_v4", "film_res_v4"):
        brain = instantiate_v4_brain(arch)
        brain.eval()
        export_v4_brain_json(brain, tmp_path / f"zero_surgery_{arch}.json")

        for mode, n_per_team, squad in ((1, 1, [16]), (2, 1, [16, 18]), (3, 2, [16, 18, 12, 16])):
            env = create_v4_env(n_envs=1, mode=mode, n_per_team=n_per_team, use_v2_swimmers=True)
            try:
                n_agents = env.obs.shape[1]
                obs, gs = reset_v4_env(env, 0, squad[:n_agents] if len(squad) >= n_agents else [16] * n_agents, seed=3200 + mode)
                x0, y0 = float(obs[0, 14]) * 640.0, float(obs[0, 15]) * 360.0
                h = None
                max_disp = 0.0
                for _ in range(40):
                    with torch.no_grad():
                        x = torch.as_tensor(obs, dtype=torch.float32)
                        act_t, h = step_v4_brain_deterministic(brain, x, h)
                    act_np = act_t.cpu().numpy().reshape(1, n_agents, CORTEX_V4_ACT_DIM)
                    assert np.all(np.isfinite(act_np))
                    nxt, gs, rew, _, _, _ = step_v4_env(env, act_np, shaping_w=1.0)
                    obs = nxt[0]
                    assert obs.shape == (n_agents, CORTEX_V4_OBS_DIM) and gs.shape[-1] == GLOBAL_V4_DIM
                    assert np.all(np.isfinite(obs)) and np.all(np.isfinite(rew))
                    dx = float(obs[0, 14]) * 640.0 - x0
                    dy = float(obs[0, 15]) * 360.0 - y0
                    max_disp = max(max_disp, float(np.hypot(dx, dy)))
                st = get_v4_stats(env)
                assert st.shape == (1, STATS_V4_DIM) and np.all(np.isfinite(st))
                assert max_disp > 5.0, f"{arch} in mode={mode} barely moved (max_disp={max_disp:.2f} px)"
            finally:
                env.close()


@pytest.mark.area("A")
@pytest.mark.area("D")
@pytest.mark.feature("F1", "F2", "F4", "F8", "F12", "F13", "F14", "F15")
def test_t3_3_mixed_protocol_2v2_blue_v4_vs_red_legacy_v2_rust_and_js(tmp_path: Path) -> None:
    """T3-3: Mixed-protocol 2v2 (Blue V4 + s1_v2 vs Red Legacy V2 + s1) runs cleanly in Rust & JS."""
    baseline_v2 = require_file(FLUID_TRAINED_DIR / "baseline_v2_cortex.json", "Legacy v2 baseline")
    swimmers_v2 = {
        "Moray": str(require_file(FLUID_TRAINED_DIR / "Moray_s1_v2.json", "M2 Moray")),
        "Corsair": str(require_file(FLUID_TRAINED_DIR / "Corsair_s1_v2.json", "M2 Corsair")),
    }
    swimmers_v1 = {
        "Serpent": str(require_file(FLUID_TRAINED_DIR / "Serpent_s1.json", "Legacy Serpent")),
        "Paramecium": str(require_file(FLUID_TRAINED_DIR / "Paramecium_s1.json", "Legacy Paramecium")),
    }

    for arch in ("attn_v4", "film_res_v4"):
        brain = instantiate_v4_brain(arch)
        brain_p = export_v4_brain_json(brain, tmp_path / f"mixed_{arch}.json")

        # Rust mixed protocol (Blue=v4, Red=v2)
        env = create_v4_env(n_envs=1, mode=3, n_per_team=2, protocol_v=(4, 2), use_v2_swimmers=True)
        try:
            reset_v4_env(env, 0, [16, 18, 1, 0], seed=3301, scenario_id=3)  # 10s clutch finish
            acts = np.zeros((1, 4, CORTEX_V4_ACT_DIM), dtype=np.float32)
            acts[0, :2, 0] = 0.5
            acts[0, :2, 3] = 0.5
            acts[0, 2:, 0] = 0.5
            acts[0, 2:, 2] = 0.5
            finished = False
            for _ in range(230):
                obs, gs, rew, done, _, _ = step_v4_env(env, acts, shaping_w=0.0)
                assert np.all(np.isfinite(obs)) and np.all(np.isfinite(gs)) and np.all(np.isfinite(rew))
                if int(done[0]) != 0:
                    finished = True
                    st = get_v4_stats(env)[0]
                    if int(round(st[0])) == int(round(st[1])):
                        assert np.allclose(rew[0], DRAW_PAYOFF, atol=1e-3)
                    break
            assert finished, f"Mixed-protocol Rust clutch match did not terminate ({arch})"
        finally:
            env.close()

        # JS mixed protocol (Blue=v4, Red=v2)
        js_res = run_node_bridge(
            {
                "action": "sim_v4_rollout",
                "nPerTeam": 2,
                "mode": 3,
                "blueIds": [16, 18],
                "redIds": [1, 0],
                "protocolBlue": 4,
                "protocolRed": 2,
                "cortexBluePath": str(brain_p),
                "cortexRedPath": str(baseline_v2),
                "swimmerPathsV2": swimmers_v2,
                "swimmerPathsV1": swimmers_v1,
                "seed": 3301,
                "steps": 120,
                "recordObs": False,
            },
            timeout=55,
        )
        assert js_res["stepsRun"] == 120 and js_res["finalT"] > 5.0


@pytest.mark.area("B")
@pytest.mark.area("D")
@pytest.mark.feature("F9", "F12", "F15", "F16")
def test_t3_4_export_bundle_headless_browser_both_tracks(tmp_path: Path) -> None:
    """T3-4: Export -> build_team.mjs -> Playwright Chromium verification for BOTH attn_v4 and film_res_v4."""
    baseline_v2 = require_file(FLUID_TRAINED_DIR / "baseline_v2_cortex.json", "Legacy v2 baseline")
    for arch in ("attn_v4", "film_res_v4"):
        brain = instantiate_v4_brain(arch)
        brain_p = export_v4_brain_json(brain, tmp_path / f"web_{arch}.json")
        out_html = tmp_path / f"arena_{arch}.html"

        proc = run_build_team(out_html=out_html, brain=brain_p, baseline=baseline_v2)
        assert proc.returncode == 0, f"build_team.mjs failed for {arch}:\n{proc.stderr}"

        probe = run_playwright_probe(
            out_html,
            steps=[
                {"op": "restart", "size": 2, "preset": "champ_vs_spec", "seed": 3401},
                {"op": "step_ticks", "ticks": 60},
                {"op": "get_state"},
                {"op": "canvas_check"},
                {
                    "op": "eval",
                    "expr": "() => ({ arch: globalThis.__TEAM_CORTEX?.arch, version: globalThis.__TEAM_CORTEX?.version })",
                },
            ],
        )
        assert probe["page_errors"] == [], f"{arch} browser page errors: {probe['page_errors']}"
        assert probe["console_errors"] == [], f"{arch} browser console errors: {probe['console_errors']}"
        assert probe["results"][4]["value"] == {"arch": arch, "version": 4}
        assert probe["results"][3]["std"] > 5.0


@pytest.mark.area("A")
@pytest.mark.area("C")
@pytest.mark.area("D")
@pytest.mark.feature("F2", "F5", "F6", "F7", "F12", "F13", "F14")
def test_t3_5_all_tactical_scenarios_closed_loop_with_v4_brain_and_16_stats() -> None:
    """T3-5: All 7 scenarios (0..6) closed-loop with certified swimmers + v4 brain + 16-float stats."""
    brain = instantiate_v4_brain("attn_v4")
    brain.eval()
    env = create_v4_env(n_envs=1, mode=3, n_per_team=2, use_v2_swimmers=True)
    try:
        for sc_id in range(7):
            for sh_w in (0.0, 1.0):
                obs, _ = reset_v4_env(env, 0, [16, 18, 12, 16], seed=3500 + sc_id, scenario_id=sc_id)
                h = None
                for _ in range(30):
                    with torch.no_grad():
                        x = torch.as_tensor(obs, dtype=torch.float32)
                        a_t, h = step_v4_brain_deterministic(brain, x, h)
                    nxt, gs, rew, done, _, _ = step_v4_env(
                        env, a_t.cpu().numpy().reshape(1, 4, CORTEX_V4_ACT_DIM), shaping_w=sh_w
                    )
                    obs = nxt[0]
                    assert np.all(np.isfinite(obs)) and np.all(np.isfinite(gs)) and np.all(np.isfinite(rew))
                    if int(done[0]) != 0:
                        break
                st = get_v4_stats(env)
                assert st.shape == (1, STATS_V4_DIM) and np.all(np.isfinite(st))
                if sc_id == 6:
                    assert float(st[0, 3]) > 0.0 or float(obs[0, 3]) < 0.30, "Scenario 6 low-fuel telemetry inactive"
    finally:
        env.close()
