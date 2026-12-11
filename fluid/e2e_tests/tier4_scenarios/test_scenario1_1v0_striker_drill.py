"""Tier 4 — Scenario 1: Full 1v0 360-Degree Striker Drill Battery (24 drills across 4 slices)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
import torch

from fluid.e2e_tests.contracts import (
    CORTEX_V4_ACT_DIM,
    CORTEX_V4_OBS_DIM,
    FLUID_TRAINED_DIR,
    create_v4_env,
    get_v4_stats,
    instantiate_v4_brain,
    load_v4_brain_from_json,
    reset_v4_env,
    step_v4_brain_deterministic,
    step_v4_env,
)

pytestmark = [
    pytest.mark.tier4,
    pytest.mark.area("A"),
    pytest.mark.area("B"),
    pytest.mark.area("C"),
    pytest.mark.area("D"),
    pytest.mark.feature("F3", "F4", "F5", "F12", "F13", "F14", "F25"),
]


def _load_pilot_or_v4_brain():
    pilots = sorted(FLUID_TRAINED_DIR.glob("pilot_*.json"))
    if pilots:
        return load_v4_brain_from_json(pilots[0]), True
    return instantiate_v4_brain("attn_v4"), False


def test_scenario1_1v0_striker_drill_24_drill_battery() -> None:
    """Scenario 1: Run 24 1v0 striker drills across Gen-3 species (Moray, Corsair, Trident) & all 4 slices."""
    t0 = time.perf_counter()
    brain, is_pilot = _load_pilot_or_v4_brain()
    brain.eval()

    gen3_bids = (16, 18, 12)  # Moray, Corsair, Trident
    env = create_v4_env(n_envs=1, mode=1, n_per_team=1, use_v2_swimmers=True)
    try:
        n_agents = env.obs.shape[1]
        wall_stuck_vals: list[float] = []
        active_yaw_on_behind = False
        saw_behind = False

        for drill_i in range(24):
            bid = gen3_bids[drill_i % len(gen3_bids)]
            obs, _ = reset_v4_env(env, 0, [bid] * n_agents, seed=41000 + drill_i, scenario_id=drill_i % 4)
            assert obs.shape[-1] == CORTEX_V4_OBS_DIM and np.all(np.isfinite(obs))
            # 1v0 entity presence invariants
            assert obs[0, 46] == 0.0 and obs[0, 55] == 0.0 and obs[0, 64] == 0.0

            is_behind = (float(obs[0, 28]) < -0.05) or (float(obs[0, 30]) < -0.30)
            if is_behind:
                saw_behind = True

            h = None
            cur_obs = obs
            for _ in range(120):
                with torch.no_grad():
                    x = torch.as_tensor(cur_obs[0:1], dtype=torch.float32)
                    a_t, h = step_v4_brain_deterministic(brain, x, h)
                a_np = np.clip(a_t.cpu().numpy().reshape(-1), -1.0, 1.0)
                assert a_np.shape == (CORTEX_V4_ACT_DIM,) and np.all(np.isfinite(a_np))
                if is_behind and abs(float(a_np[1])) > 0.10:
                    active_yaw_on_behind = True

                acts = np.zeros((1, n_agents, CORTEX_V4_ACT_DIM), dtype=np.float32)
                acts[0, 0] = a_np
                nxt, gs, rew, done, _, _ = step_v4_env(env, acts, shaping_w=1.0)
                assert np.all(np.isfinite(nxt)) and np.all(np.isfinite(gs)) and np.all(np.isfinite(rew))
                cur_obs = nxt[0]
                if int(done[0]) != 0:
                    break

            st = get_v4_stats(env)[0]
            assert np.all(np.isfinite(st))
            wall_stuck_vals.append(float(st[8]))
    finally:
        env.close()

    elapsed = time.perf_counter() - t0
    assert saw_behind, "24-drill 1v0 battery never triggered ball-behind slice"
    assert elapsed < 45.0, f"Scenario 1 exceeded CPU budget: {elapsed:.1f}s >= 45s"
    if is_pilot:
        mean_stuck = float(np.mean(wall_stuck_vals))
        assert mean_stuck < 0.35, f"Trained pilot wall_stuck_b={mean_stuck:.3f} >= 0.35 across 24-drill battery"
        assert active_yaw_on_behind, "Trained pilot never commanded yaw turn on ball-behind 1v0 drills"
