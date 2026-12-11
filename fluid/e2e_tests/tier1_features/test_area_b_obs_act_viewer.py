"""Tier 1 — Area B: V4 Obs, Action Bus, Parity & Browser Viewer (F3, F4, F9)."""

from __future__ import annotations

import numpy as np
import pytest

from fluid.e2e_tests.contracts import (
    CORTEX_V4_ACT_DIM,
    CORTEX_V4_OBS_DIM,
    FLUID_DIST_DIR,
    GLOBAL_V4_DIM,
    create_v4_env,
    get_v4_stats,
    load_organisms_json,
    require_file,
    reset_v4_env,
    step_v4_env,
)
from fluid.e2e_tests.helpers.browser_bridge import run_node_bridge, run_playwright_probe

pytestmark = [pytest.mark.tier1, pytest.mark.area("B")]


@pytest.mark.feature("F3")
def test_t1_b1_v4_obs_76d_gstate_88d_and_organism_blueprint_parity() -> None:
    """T1-B1: Invariant #1 organisms.js === organisms.json (19 species) + 76D obs & 88D gstate layout."""
    py_orgs = load_organisms_json()
    js_orgs = run_node_bridge({"action": "organisms"})["organisms"]
    assert len(py_orgs) == 19 and len(js_orgs) == 19, (
        f"Expected 19 species in both JSON ({len(py_orgs)}) and JS ({len(js_orgs)})"
    )
    for idx, (po, jo) in enumerate(zip(py_orgs, js_orgs)):
        assert po["name"] == jo["name"], f"Species {idx} name mismatch: {po['name']} vs {jo['name']}"
        assert len(po["parts"]) == len(jo["parts"]), (
            f"Species {idx} ({po['name']}) part count mismatch: {len(po['parts'])} vs {len(jo['parts'])}"
        )
        assert po == jo, f"Species {idx} ({po['name']}) blueprint differs between organisms.json and organisms.js"

    # V4 76D actor obs & 88D global state
    env = create_v4_env(n_envs=1, mode=3, use_v2_swimmers=False)
    try:
        squad = [16, 18, 12, 0]  # Moray, Corsair vs Trident, Paramecium
        obs, gs = reset_v4_env(env, 0, squad, seed=1101, scenario_id=0)
        assert obs.shape == (4, CORTEX_V4_OBS_DIM), f"obs shape {obs.shape} != (4, {CORTEX_V4_OBS_DIM})"
        assert gs.shape[-1] == GLOBAL_V4_DIM, f"gstate dim {gs.shape[-1]} != {GLOBAL_V4_DIM}"
        assert np.all(np.isfinite(obs)) and np.all(np.isfinite(gs))
        assert float(np.max(np.abs(obs))) <= 3.5, f"obs out of normalized range: max={np.max(np.abs(obs))}"

        # Verify obs[5..11]: [slot_is_0, slot_is_1, has_manip, n_prop/28, n_manip/8, body_id/20]
        for ai, bid in enumerate(squad):
            org = py_orgs[bid]
            parts = org["parts"]
            n_prop = sum(1 for p in parts if p.get("joint") == "servo" and int(p.get("role", 0)) == 0)
            n_manip = sum(1 for p in parts if p.get("joint") == "servo" and int(p.get("role", 0)) != 0)
            has_manip = 1.0 if n_manip > 0 else 0.0
            slot = ai % 2
            expected_slice = np.array(
                [1.0 if slot == 0 else 0.0, 1.0 if slot == 1 else 0.0, has_manip, n_prop / 28.0, n_manip / 8.0, bid / 20.0],
                dtype=np.float32,
            )
            assert np.allclose(obs[ai, 5:11], expected_slice, atol=1e-4), (
                f"Agent {ai} (bid={bid}) obs[5:11]={obs[ai, 5:11]} != expected {expected_slice}"
            )
    finally:
        env.close()


@pytest.mark.feature("F3")
def test_t1_b2_team_side_mirroring_symmetry_blue_vs_red() -> None:
    """T1-B2: Identical squads at kickoff satisfy true 2D team-side mirroring invariants; 1-0 negates score_diff."""
    env = create_v4_env(n_envs=1, mode=3, use_v2_swimmers=False)
    try:
        obs, _ = reset_v4_env(env, 0, [16, 18, 16, 18], seed=1201, scenario_id=0)

        # 1) All 4 agents view themselves in own half facing opponent goal, with orb & opp goal ahead and own goal behind
        for ai in range(4):
            assert float(obs[ai, 14]) < 0.0, f"Agent {ai} signed_x={obs[ai, 14]} should be < 0 (own half)"
            assert float(obs[ai, 16]) > 0.9, f"Agent {ai} cos_to_opp={obs[ai, 16]} should be > 0.9 (facing opp goal)"
            assert float(obs[ai, 28]) > 0.0, f"Agent {ai} orb_ego_x={obs[ai, 28]} should be > 0 (orb ahead)"
            assert float(obs[ai, 38]) > 0.5, f"Agent {ai} opp_goal_ego_x={obs[ai, 38]} should be > 0.5"
            assert float(obs[ai, 42]) < -0.2, f"Agent {ai} own_goal_ego_x={obs[ai, 42]} should be < -0.2"

        # 2) Matching slot pairs (Blue0 vs Red0, Blue1 vs Red1) have identical species/role conditioning obs[5:11]
        assert np.allclose(obs[0, 5:11], obs[2, 5:11], atol=1e-6), (
            f"Slot 0 species/role mismatch: Blue={obs[0, 5:11]} vs Red={obs[2, 5:11]}"
        )
        assert np.allclose(obs[1, 5:11], obs[3, 5:11], atol=1e-6), (
            f"Slot 1 species/role mismatch: Blue={obs[1, 5:11]} vs Red={obs[3, 5:11]}"
        )

        # 3) Matching longitudinal signed_x within kickoff jitter, and opposite lateral ego signs (facing +x vs -x)
        assert abs(float(obs[0, 14]) - float(obs[2, 14])) < 0.15, (
            f"Slot 0 signed_x out of kickoff symmetry tolerance: Blue={obs[0, 14]} vs Red={obs[2, 14]}"
        )
        assert abs(float(obs[1, 14]) - float(obs[3, 14])) < 0.15, (
            f"Slot 1 signed_x out of kickoff symmetry tolerance: Blue={obs[1, 14]} vs Red={obs[3, 14]}"
        )
        for lat_idx, name in ((20, "wn_lat"), (29, "orb_ego_y"), (31, "orb_dir_lat"), (39, "opp_goal_ego_y")):
            assert float(obs[0, lat_idx]) * float(obs[2, lat_idx]) < 0.0, (
                f"Expected opposite lateral ego sign for {name} (idx {lat_idx}): "
                f"Blue0={obs[0, lat_idx]}, Red0={obs[2, lat_idx]}"
            )
        assert float(obs[1, 29]) * float(obs[3, 29]) < 0.0, (
            f"Expected opposite slot-1 orb_ego_y sign: Blue1={obs[1, 29]}, Red1={obs[3, 29]}"
        )

        # 4) Asymmetric score scenario 4: exact score_diff negation obs4[0, 11] == -obs4[2, 11]
        obs4, _ = reset_v4_env(env, 0, [16, 18, 16, 18], seed=1202, scenario_id=4)
        assert abs(float(obs4[0, 11]) + float(obs4[2, 11])) < 1e-5, (
            f"Expected mirrored score_diff (blue={obs4[0, 11]}, red={obs4[2, 11]})"
        )
        assert abs(float(obs4[0, 11])) >= 0.30, "Asymmetric endgame must have non-zero score_diff"
    finally:
        env.close()


@pytest.mark.feature("F4")
def test_t1_b3_v4_11d_action_bus_and_5pct_brake_floor() -> None:
    """T1-B3: effort_raw=-1 (5% floor) produces drastically lower speed & fuel burn than effort_raw=+1."""
    def _rollout_effort(effort_raw: float) -> tuple[float, float]:
        env = create_v4_env(n_envs=1, mode=2, n_per_team=1, use_v2_swimmers=False)
        try:
            n_agents = env.obs.shape[1]
            obs0, _ = reset_v4_env(env, 0, [16] * n_agents, seed=1301, scenario_id=0)
            fuel0 = float(obs0[0, 3])
            acts = np.zeros((1, n_agents, CORTEX_V4_ACT_DIM), dtype=np.float32)
            if n_agents > 1:
                acts[:, 1:, 3] = -1.0  # Keep opponent braking so Blue agent 0 has open water
            acts[:, 0, 0] = 1.0  # full v_fwd_cmd on Blue agent 0
            acts[:, 0, 3] = effort_raw
            speeds = []
            fuel_end = fuel0
            for _ in range(40):
                obs, _, _, _, _, _ = step_v4_env(env, acts, shaping_w=0.0)
                v_fwd = float(obs[0, 0, 0]) * 200.0
                v_lat = float(obs[0, 0, 1]) * 200.0
                speeds.append(float(np.hypot(v_fwd, v_lat)))
                fuel_end = float(obs[0, 0, 3])
            return float(np.mean(speeds[-15:])), float(fuel0 - fuel_end)
        finally:
            env.close()

    spd_brake, burn_brake = _rollout_effort(-1.0)
    spd_full, burn_full = _rollout_effort(1.0)
    assert spd_full > 10.0, f"Full-effort speed unexpectedly low: {spd_full:.2f} px/s"
    assert spd_brake < 0.35 * spd_full, (
        f"5% brake floor failed: effort=0 speed {spd_brake:.2f} >= 35% of full speed {spd_full:.2f}"
    )
    assert burn_brake < burn_full, (
        f"5% brake floor should burn less fuel: brake={burn_brake:.4f} vs full={burn_full:.4f}"
    )


@pytest.mark.feature("F4")
def test_t1_b4_armed_species_propulsor_residuals_and_bioluminescent_lights() -> None:
    """T1-B4: Armed species (18:Corsair, has_manip==1) responds to res_asym/res_curl & emits lights."""
    def _run_corsair(res_asym: float, res_curl: float, light_a: float, light_b: float) -> tuple[np.ndarray, np.ndarray]:
        env = create_v4_env(n_envs=1, mode=3, use_v2_swimmers=False)
        try:
            reset_v4_env(env, 0, [18, 16, 12, 16], seed=1401, scenario_id=0)
            acts = np.zeros((1, 4, CORTEX_V4_ACT_DIM), dtype=np.float32)
            acts[0, 0, 0] = 0.6
            acts[0, 0, 3] = 1.0
            acts[0, 0, 4] = res_asym
            acts[0, 0, 5] = res_curl
            acts[0, 0, 9] = light_a
            acts[0, 0, 10] = light_b
            obs_last = None
            for _ in range(30):
                obs_last, _, _, _, _, _ = step_v4_env(env, acts, shaping_w=0.0)
            return obs_last[0].copy(), get_v4_stats(env)[0].copy()
        finally:
            env.close()

    obs_zero, st_zero = _run_corsair(0.0, 0.0, 0.0, 0.0)  # lights OFF = (0, 0), not (-1, -1) which has equal hypot
    obs_res, st_res = _run_corsair(1.0, 1.0, 1.0, 1.0)

    # Pose/heading divergence on Corsair (slot 0) proves ±0.40 propulsor residuals are unlocked for armed species
    pose_diff = float(np.max(np.abs(obs_res[0, 14:18] - obs_zero[0, 14:18])))
    vel_diff = float(np.max(np.abs(obs_res[0, 0:3] - obs_zero[0, 0:3])))
    assert pose_diff > 1e-3 or vel_diff > 0.02, (
        f"Armed Corsair showed zero response to propulsor residuals (pose_diff={pose_diff}, vel_diff={vel_diff})"
    )
    # Bioluminescent lights reflected in teammate obs (slot 1 sees slot 0 at obs[53..55]) and mean_light stat
    assert float(st_res[4]) > float(st_zero[4]), (
        f"mean_light stat did not increase with active lights ({st_res[4]} vs {st_zero[4]})"
    )
    assert float(obs_res[1, 53]) > float(obs_zero[1, 53]) or float(obs_res[1, 54]) > float(obs_zero[1, 54]), (
        "Teammate observation did not reflect Corsair's bioluminescent light channels"
    )


@pytest.mark.feature("F9")
def test_t1_b5_browser_viewer_preserves_preset_after_post_goal_kickoff() -> None:
    """T1-B5: Invariant #5 — After Goal #1 kickoff, Red brain stays Baseline v2 (never flips to Champion)."""
    html_path = require_file(FLUID_DIST_DIR / "fluid_team.html", "Bundled browser HTML arena")
    probe = run_playwright_probe(
        html_path,
        steps=[
            {
                "op": "eval",
                "expr": """() => {
                    const seeds = [42, 7, 13];
                    let lastResult = null;
                    for (const seed of seeds) {
                        globalThis.__restartTeam(2, 'champ_vs_spec', seed);
                        const st0 = globalThis.__getTeamState();
                        let goalScored = false;
                        for (let i = 0; i < 2700; i++) {
                            globalThis.__stepTeamTick();
                            const s = globalThis.__getTeamState();
                            if ((s.score[0] + s.score[1]) >= 1) {
                                goalScored = true;
                                // Step 90 more ticks (~1.5s) past post-goal kickoff pause
                                for (let k = 0; k < 90; k++) globalThis.__stepTeamTick();
                                break;
                            }
                        }
                        lastResult = { seed, before: st0, after: globalThis.__getTeamState(), goalScored };
                        if (goalScored) return lastResult;
                    }
                    return lastResult;
                }""",
            },
        ],
        timeout=90,
    )
    assert probe["page_errors"] == [], f"Uncaught page errors: {probe['page_errors']}"
    assert probe["console_errors"] == [], f"Console errors: {probe['console_errors']}"

    payload = probe["results"][0]["value"]
    before = payload["before"]
    after = payload["after"]

    preset_keys = ("preset", "currentPreset", "redBrain", "redBrainKind", "redIsBaseline", "redProtocol")
    assert any(k in before for k in preset_keys), (
        f"__getTeamState() must expose preset/Red-brain telemetry (got only {sorted(before.keys())})"
    )
    assert payload["goalScored"] is True, (
        "No goal was scored within 45s across seeds [42, 7, 13] in champ_vs_spec "
        "(cannot verify post-goal kickoff preservation vacuously)"
    )
    for k in preset_keys:
        if k in before and k in after:
            assert after[k] == before[k], (
                f"Post-goal kickoff regression on seed {payload['seed']}! {k} mutated from {before[k]!r} to {after[k]!r}"
            )


@pytest.mark.feature("F9")
def test_t1_b6_browser_viewer_draw_both_lose_banner_and_expanded_state() -> None:
    """T1-B6: Expanded __getTeamState() telemetry & UNCONDITIONAL live 'DRAW — BOTH LOSE' banner on tied finish."""
    html_path = require_file(FLUID_DIST_DIR / "fluid_team.html", "Bundled browser HTML arena")
    probe = run_playwright_probe(
        html_path,
        steps=[
            {"op": "restart", "size": 2, "preset": "champ_vs_spec", "seed": 77},
            {"op": "get_state"},
            {
                "op": "eval",
                "expr": """() => {
                    // 1) Full 45s regulation run (verifies 45s cutoff & static banner presence)
                    for (let i = 0; i < 2705; i++) globalThis.__stepTeamTick();
                    const fullEnd = globalThis.__getTeamState();
                    const htmlSnippet = (
                        document.documentElement.innerHTML.includes('DRAW — BOTH LOSE')
                        || document.documentElement.innerHTML.includes('DRAW - BOTH LOSE')
                    );

                    // 2) Unconditional live tied finish via short maxT=0.25s (guaranteed 0-0 draw)
                    //    with a non-invasive canvas fillText spy to confirm live banner rendering
                    const drawnTexts = [];
                    const origFillText = CanvasRenderingContext2D.prototype.fillText;
                    CanvasRenderingContext2D.prototype.fillText = function(text, ...rest) {
                        drawnTexts.push(String(text));
                        return origFillText.call(this, text, ...rest);
                    };
                    try {
                        globalThis.__restartTeam(2, 'champ_vs_spec', 77, { maxT: 0.25 });
                        for (let i = 0; i < 30; i++) globalThis.__stepTeamTick();
                    } finally {
                        CanvasRenderingContext2D.prototype.fillText = origFillText;
                    }
                    const drawEnd = globalThis.__getTeamState();
                    return {
                        fullEnd,
                        drawEnd,
                        drawnTexts,
                        bodyText: document.body ? document.body.innerText : '',
                        htmlSnippet,
                    };
                }""",
            },
        ],
        timeout=90,
    )
    assert probe["page_errors"] == [], f"Uncaught page errors: {probe['page_errors']}"
    assert probe["console_errors"] == [], f"Console errors: {probe['console_errors']}"

    st0 = probe["results"][1]["state"]
    assert len(st0.keys()) > 3, (
        f"__getTeamState() still has only baseline 3 keys {sorted(st0.keys())}; F9 requires expanded QA telemetry"
    )
    assert any(k in st0 for k in ("agents", "bots", "wall_stuck_b", "wallStuck")), (
        f"__getTeamState() missing per-agent / wall-stuck QA telemetry: keys={sorted(st0.keys())}"
    )

    end_info = probe["results"][2]["value"]
    assert end_info["htmlSnippet"] is True, (
        "Bundled viewer does not contain 'DRAW — BOTH LOSE' banner string required by F9 / § 6.6 #5"
    )
    st_full = end_info["fullEnd"]
    assert float(st_full["t"]) <= 45.25, f"Match exceeded 45s regulation (t={st_full['t']}s)"

    # Unconditional live DRAW — BOTH LOSE verification (never skipped even when champion wins seed 77!)
    st_draw = end_info["drawEnd"]
    assert st_draw["score"][0] == st_draw["score"][1], (
        f"Expected tied 0-0 finish under maxT=0.25s, got score={st_draw['score']}"
    )
    res_obj = st_draw.get("result") or {}
    reason = str(res_obj.get("reason", ""))
    drawn_joined = "\n".join(end_info["drawnTexts"])
    banner_rendered = (
        "DRAW — BOTH LOSE" in drawn_joined
        or "DRAW - BOTH LOSE" in drawn_joined
        or "DRAW — BOTH LOSE" in end_info["bodyText"]
        or "DRAW - BOTH LOSE" in end_info["bodyText"]
    )
    state_marks_draw = (
        res_obj.get("winner") == -1
        or "DRAW" in reason.upper()
        or bool(st_draw.get("draw"))
        or str(st_draw.get("banner", "")).upper().startswith("DRAW")
    )
    assert banner_rendered, (
        f"Tied finish did not render live 'DRAW — BOTH LOSE' banner on canvas/DOM! "
        f"drawnTexts_tail={end_info['drawnTexts'][-10:]!r}"
    )
    assert state_marks_draw, f"Tied finish __getTeamState() did not mark draw result: {st_draw}"
