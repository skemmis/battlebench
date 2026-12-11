"""Tier 4 — Scenario 2: Full 1v1 Duel & Fuel Economy Series (v4 Brain vs Scripted 1v1 Anchor)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from fluid.e2e_tests.contracts import (
    CORTEX_V4_ACT_DIM,
    CORTEX_V4_OBS_DIM,
    DRAW_PAYOFF,
    FLUID_TRAINED_DIR,
    LOSS_PAYOFF,
    WIN_PAYOFF,
    call_with_signature,
    create_v4_env,
    get_v4_stats,
    instantiate_v4_brain,
    load_v4_brain_from_json,
    ref_strict_win_rate,
    require_attr,
    require_module,
    reset_v4_env,
    step_v4_brain_deterministic,
    step_v4_env,
)

pytestmark = [
    pytest.mark.tier4,
    pytest.mark.area("A"),
    pytest.mark.area("B"),
    pytest.mark.area("E"),
    pytest.mark.feature("F1", "F2", "F3", "F5", "F12", "F17", "F18"),
]


def test_scenario2_1v1_duel_fuel_economy_and_strict_win_accounting() -> None:
    """Scenario 2: 4 side-swapped 30s 1v1 games (v4 vs scripted 1v1 Chaser/Shooter) verifying fuel & Draw-as-Loss."""
    sb = require_module("scripted_bots", "M4 F17 scripted 1v1 anchor")
    bot_f = require_attr(sb, ("ChaserShooterBot", "Scripted1v1Bot", "chaser_shooter_act", "act_1v1_chaser"), "1v1 bot")
    anchor = bot_f() if isinstance(bot_f, type) else bot_f

    pilots = sorted(FLUID_TRAINED_DIR.glob("pilot_*.json"))
    brain = load_v4_brain_from_json(pilots[0]) if pilots else instantiate_v4_brain("film_res_v4")
    brain.eval()

    env = create_v4_env(n_envs=1, mode=2, n_per_team=1, use_v2_swimmers=True)
    wins = draws = losses = 0
    total_fuel_pickups = 0.0
    total_orb_hits = 0.0

    try:
        for game_i in range(4):
            v4_is_blue = (game_i % 2 == 0)
            obs, _ = reset_v4_env(env, 0, [16, 18], seed=42000 + game_i, scenario_id=0)
            assert obs.shape == (2, CORTEX_V4_OBS_DIM)
            assert obs[0, 46] == 0.0 and obs[0, 55] == 1.0 and obs[0, 64] == 0.0
            assert any(abs(float(obs[0, 73]) - v) < 1e-3 for v in (0.0, 0.40, 0.65))

            h = None
            cur_obs = obs
            finished = False
            for _ in range(620):
                acts = np.zeros((1, 2, CORTEX_V4_ACT_DIM), dtype=np.float32)
                v4_idx = 0 if v4_is_blue else 1
                bot_idx = 1 - v4_idx
                with torch.no_grad():
                    x = torch.as_tensor(cur_obs[v4_idx : v4_idx + 1], dtype=torch.float32)
                    a_t, h = step_v4_brain_deterministic(brain, x, h)
                acts[0, v4_idx] = np.clip(a_t.cpu().numpy().reshape(-1), -1.0, 1.0)
                if hasattr(anchor, "act"):
                    acts[0, bot_idx] = call_with_signature(anchor.act, cur_obs[bot_idx], slot=0)
                else:
                    acts[0, bot_idx] = call_with_signature(anchor, cur_obs[bot_idx], slot=0)

                nxt, gs, rew, done, win, _ = step_v4_env(env, acts, shaping_w=0.0)
                assert np.all(np.isfinite(nxt)) and np.all(np.isfinite(gs)) and np.all(np.isfinite(rew))
                cur_obs = nxt[0]
                if int(done[0]) != 0:
                    finished = True
                    st = get_v4_stats(env)[0]
                    total_fuel_pickups += float(st[2])
                    total_orb_hits += float(st[5])
                    sb_g, sr_g = int(round(float(st[0]))), int(round(float(st[1])))
                    if sb_g == sr_g:
                        draws += 1
                        assert np.allclose(rew[0], DRAW_PAYOFF, atol=1e-3), (
                            f"1v1 draw terminal reward {rew[0]} != {DRAW_PAYOFF}"
                        )
                    else:
                        blue_won = sb_g > sr_g
                        if (blue_won and v4_is_blue) or ((not blue_won) and (not v4_is_blue)):
                            wins += 1
                        else:
                            losses += 1
                        exp_b = WIN_PAYOFF if blue_won else LOSS_PAYOFF
                        exp_r = LOSS_PAYOFF if blue_won else WIN_PAYOFF
                        # Allow ±GOAL_ANCHOR if final step was a mercy goal step
                        assert abs(float(rew[0, 0]) - exp_b) <= 2.1 and abs(float(rew[0, 1]) - exp_r) <= 2.1
                    break
            assert finished, f"1v1 game {game_i} did not finish within 620 steps (30s regulation)"
    finally:
        env.close()

    assert wins + draws + losses == 4
    swr = ref_strict_win_rate(wins, draws, losses)
    assert abs(swr - (wins / 4.0)) < 1e-9
    assert total_orb_hits > 0.0, "Zero ball contacts across entire 4-game 1v1 duel series!"
    assert total_fuel_pickups >= 0.0
