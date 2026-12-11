"""Tier 3 — Combination T3-6: Strict-Win PFSP + Exploiter + Shaping Annealing + 25% Scenarios + Scripted Bots."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from fluid.e2e_tests.contracts import (
    CORTEX_V4_ACT_DIM,
    PFSP_FLOOR,
    SHAPING_ZERO_STAGE3_FRAC,
    call_with_signature,
    create_v4_env,
    get_v4_stats,
    instantiate_v4_brain,
    require_attr,
    require_module,
    reset_v4_env,
    step_v4_brain_deterministic,
    step_v4_env,
)

pytestmark = [
    pytest.mark.tier3,
    pytest.mark.area("A"),
    pytest.mark.area("E"),
    pytest.mark.area("F"),
    pytest.mark.feature("F2", "F5", "F6", "F17", "F18", "F19", "F20"),
]


def test_t3_6_league_pfsp_exploiter_annealing_and_25pct_scenarios_closed_loop() -> None:
    """T3-6: Combined Stage-3 league step exercising 25% scenarios, Main annealing to 0.0, Exploiter=0.0, PFSP & scripted bots."""
    league = require_module("league", "M4 F19 league")
    trainer = require_module("train_team_v4", "M4 F20 trainer")
    sb = require_module("scripted_bots", "M4 F17 scripted bots")

    pfsp_fn = require_attr(league, ("pfsp_probabilities", "pfsp_weights", "compute_pfsp_weights", "compute_pfsp_probs"), "PFSP")
    swr_fn = require_attr(league, ("strict_win_rate", "compute_strict_win_rate"), "strict_win_rate")
    anneal_fn = require_attr(trainer, ("compute_shaping_weight", "shaping_weight_for_stage3", "anneal_shaping_weight"), "anneal")
    sampler_fn = require_attr(league, ("sample_scenario_id", "ScenarioDispatcher", "TacticalScenarioSampler"), "scenario sampler")
    bot_f = require_attr(sb, ("RoleSplit2v2Bot", "Scripted2v2Bot", "role_split_act", "act_2v2_role_split"), "2v2 scripted bot")
    red_bot = bot_f() if isinstance(bot_f, type) else bot_f

    brain = instantiate_v4_brain("film_res_v4")
    brain.eval()

    # Sample scenario IDs for 4 envs across 8 mini-episodes
    if isinstance(sampler_fn, type):
        disp = call_with_signature(sampler_fn, tactical_frac=0.25, scenario_frac=0.25, seed=3601)
        draw_sc = lambda: int(call_with_signature(require_attr(disp, ("sample", "sample_scenario_id", "next")), rng=None))
    else:
        rng = np.random.default_rng(3601)
        draw_sc = lambda: int(call_with_signature(sampler_fn, tactical_frac=0.25, scenario_frac=0.25, rng=rng))

    env = create_v4_env(n_envs=4, mode=3, n_per_team=2, use_v2_swimmers=True)
    try:
        tactical_count = 0
        total_resets = 0
        for ep, prog in enumerate((0.0, 0.2, SHAPING_ZERO_STAGE3_FRAC, 0.7)):
            sh_main = float(call_with_signature(anneal_fn, prog, stage3_frac=prog, progress=prog, frac=prog))
            if prog >= SHAPING_ZERO_STAGE3_FRAC:
                assert sh_main == 0.0, f"Main shaping_w failed to hit exact 0.0 at prog={prog}: {sh_main}"

            # Alternate Main vs Main Exploiter (shaping_w = 0.0 always for Exploiter)
            is_exploiter = (ep % 2 == 1)
            sh_w = 0.0 if is_exploiter else sh_main

            for ei in range(4):
                sc_id = draw_sc()
                assert 0 <= sc_id <= 6, f"Out-of-range scenario_id={sc_id}"
                tactical_count += int(sc_id != 0)
                total_resets += 1
                reset_v4_env(env, ei, [16, 18, 12, 16], seed=3600 + ep * 10 + ei, scenario_id=sc_id)

            obs = env.obs.copy()
            for _ in range(25):
                acts = np.zeros((4, 4, CORTEX_V4_ACT_DIM), dtype=np.float32)
                with torch.no_grad():
                    x = torch.as_tensor(obs[:, :2, :].reshape(8, -1), dtype=torch.float32)
                    a_b, _ = step_v4_brain_deterministic(brain, x, None)
                    acts[:, :2, :] = a_b.cpu().numpy().reshape(4, 2, CORTEX_V4_ACT_DIM)
                for ei in range(4):
                    for sl in (0, 1):
                        if hasattr(red_bot, "act"):
                            acts[ei, 2 + sl] = call_with_signature(red_bot.act, obs[ei, 2 + sl], slot=sl)
                        else:
                            acts[ei, 2 + sl] = call_with_signature(red_bot, obs[ei, 2 + sl], slot=sl)
                obs, gs, rew, done, _, _ = step_v4_env(env, acts, shaping_w=sh_w)
                assert np.all(np.isfinite(obs)) and np.all(np.isfinite(gs)) and np.all(np.isfinite(rew))

        assert total_resets == 16, f"Expected 16 total resets (4 episodes x 4 envs), got {total_resets}"
        assert 0 <= tactical_count <= total_resets, f"Invalid tactical_count={tactical_count}"
        st = get_v4_stats(env)
        assert np.all(np.isfinite(st))
    finally:
        env.close()

    # Verify PFSP reweighting reacts properly to strict_win_rate (0 draw credit)
    wr_draw_heavy = float(swr_fn(0, 10, 0))  # 0.0
    wr_strong = float(swr_fn(9, 0, 1))       # 0.9
    assert wr_draw_heavy == 0.0
    probs = np.asarray(pfsp_fn([wr_draw_heavy, wr_strong]), dtype=np.float64)
    probs /= np.sum(probs)
    exp = np.asarray([(1.0 - 0.0) ** 2 + PFSP_FLOOR, (1.0 - 0.9) ** 2 + PFSP_FLOOR])
    exp /= np.sum(exp)
    assert np.allclose(probs, exp, atol=1e-5)
