"""Tier 2 — Area E Boundaries: Scripted Bots, Strict-Win & 4-Pillar League (F17, F18, F19)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from fluid.e2e_tests.contracts import (
    ARCHIVE_K_MAX,
    BD_DIM,
    CORTEX_V4_ACT_DIM,
    CORTEX_V4_OBS_DIM,
    PFSP_FLOOR,
    call_with_signature,
    instantiate_v4_brain,
    require_attr,
    require_module,
    step_v4_brain_deterministic,
)

pytestmark = [pytest.mark.tier2, pytest.mark.area("E")]


@pytest.mark.feature("F18")
def test_f18_strict_wr_draw_penalty_exact_boundaries() -> None:
    """T2-E1: 0W-20D-0L => 0.0 (NOT 0.5); 2W-17D-1L => 0.10 (NOT 0.525!); 20W => 1.0; 20L => 0.0."""
    league = require_module("league", "M4 F18 strict win rate")
    swr = require_attr(league, ("strict_win_rate", "compute_strict_win_rate"), "strict_win_rate")
    payoff = require_attr(league, ("payoff_entry", "strict_payoff", "payoff_from_wdl", "compute_payoff"), "payoff")

    cases = [
        (0, 20, 0, 0.0, -1.0),
        (2, 17, 1, 0.10, -0.80),  # exact regression guard for legacy gpu_2v2_attn_best.json (52.5% -> 10.0%!)
        (20, 0, 0, 1.0, 1.0),
        (0, 0, 20, 0.0, -1.0),
    ]
    for w, d, l, exp_wr, exp_m in cases:
        got_wr = float(swr(w, d, l))
        assert abs(got_wr - exp_wr) < 1e-9, f"strict_win_rate({w},{d},{l})={got_wr} != {exp_wr}"
        try:
            got_m = float(payoff(got_wr))
        except TypeError:
            got_m = float(payoff(w, d, l))
        assert abs(got_m - exp_m) < 1e-9, f"payoff({w},{d},{l})={got_m} != {exp_m}"


@pytest.mark.feature("F18")
def test_f18_strict_wr_zero_games_no_div_by_zero() -> None:
    """T2-E2: 0W-0D-0L returns finite 0.0 without ZeroDivisionError or NaN."""
    league = require_module("league", "M4 F18 strict win rate")
    swr = require_attr(league, ("strict_win_rate", "compute_strict_win_rate"), "strict_win_rate")
    val = float(swr(0, 0, 0))
    assert math.isfinite(val) and val == 0.0, f"Expected exact 0.0 on 0 games, got {val!r}"


@pytest.mark.feature("F19")
def test_f19_pfsp_extreme_100pct_draw_and_100pct_win() -> None:
    """T2-E3: PFSP priority is max (1.02) at p_win=0.0 (100% draw/loss) and floor (0.02) at p_win=1.0."""
    league = require_module("league", "M4 F19 PFSP")
    pfsp_fn = require_attr(
        league,
        ("pfsp_probabilities", "pfsp_weights", "compute_pfsp_weights", "compute_pfsp_probs"),
        "PFSP function",
    )

    # Single opponent edge case -> prob == 1.0 (if normalized) or finite positive
    single = np.asarray(pfsp_fn([0.0]), dtype=np.float64)
    assert single.shape == (1,) and np.isfinite(single[0]) and single[0] > 0.0
    if abs(float(single[0]) - 1.0) > 1e-6:
        assert abs(float(single[0]) - (1.0 + PFSP_FLOOR)) < 1e-6

    # All tied at 0.0 -> uniform 1/N
    tied = np.asarray(pfsp_fn([0.0, 0.0, 0.0, 0.0]), dtype=np.float64)
    tied_norm = tied / np.sum(tied)
    assert np.allclose(tied_norm, [0.25, 0.25, 0.25, 0.25], atol=1e-6)

    # Extreme 0.0 vs 1.0 ratio == 1.02 / 0.02 == 51.0
    ext = np.asarray(pfsp_fn([0.0, 1.0]), dtype=np.float64)
    ext_norm = ext / np.sum(ext)
    assert abs((ext_norm[0] / ext_norm[1]) - ((1.0 + PFSP_FLOOR) / PFSP_FLOOR)) < 1e-5


@pytest.mark.feature("F19")
def test_f19_archive_eviction_kmax24_preserves_diversity_never_fifo() -> None:
    """T2-E4: At K_max=24 overflow, nearest-neighbor eviction preserves oldest unique outlier (NOT FIFO!)."""
    league = require_module("league", "M4 F19 6D BD diversity archive")
    archive_cls = require_attr(
        league,
        ("BehavioralArchive", "DiversityArchive", "BDArchive", "OpponentArchive"),
        "6D BD Archive",
    )
    arch = call_with_signature(archive_cls, k_max=ARCHIVE_K_MAX, max_size=ARCHIVE_K_MAX, capacity=ARCHIVE_K_MAX)
    add_fn = require_attr(arch, ("add", "insert", "push", "register"), "Archive add")

    # Entry 0 (OLDEST!): unique distant outlier [1,1,1,1,1,1]
    bd_outlier = np.ones(BD_DIM, dtype=np.float32)
    call_with_signature(
        add_fn,
        entry_id="oldest_unique",
        id="oldest_unique",
        name="oldest_unique",
        ckpt_path="/tmp/oldest_unique.pt",
        path="/tmp/oldest_unique.pt",
        payload={"id": "oldest_unique"},
        bd=bd_outlier,
        descriptor=bd_outlier,
    )

    # Entries 1..23: tight redundant cluster around [0.1, ..., 0.1]
    rng = np.random.default_rng(11401)
    for idx in range(1, ARCHIVE_K_MAX):
        bd_cl = (0.1 + rng.uniform(-0.002, 0.002, size=(BD_DIM,))).astype(np.float32)
        call_with_signature(
            add_fn,
            entry_id=f"cluster_{idx}",
            id=f"cluster_{idx}",
            name=f"cluster_{idx}",
            ckpt_path=f"/tmp/cluster_{idx}.pt",
            path=f"/tmp/cluster_{idx}.pt",
            payload={"id": f"cluster_{idx}"},
            bd=bd_cl,
            descriptor=bd_cl,
        )
    assert len(arch) == ARCHIVE_K_MAX

    # Entry 24 (25th snapshot!): distinct BD [0,1,0,1,0,1] -> MUST evict from cluster, NEVER oldest_unique!
    bd_new = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float32)
    call_with_signature(
        add_fn,
        entry_id="new_diverse",
        id="new_diverse",
        name="new_diverse",
        ckpt_path="/tmp/new_diverse.pt",
        path="/tmp/new_diverse.pt",
        payload={"id": "new_diverse"},
        bd=bd_new,
        descriptor=bd_new,
    )
    assert len(arch) == ARCHIVE_K_MAX, f"Archive exceeded K_max={ARCHIVE_K_MAX}: len={len(arch)}"

    entries = list(arch.entries) if hasattr(arch, "entries") else list(arch)
    ids = [
        (e.get("id") or e.get("entry_id") or e.get("name")) if isinstance(e, dict)
        else getattr(e, "id", getattr(e, "entry_id", getattr(e, "name", "")))
        for e in entries
    ]
    assert "oldest_unique" in ids, (
        "Archive evicted 'oldest_unique' outlier on overflow — FIFO collapse detected instead of diversity eviction!"
    )
    assert "new_diverse" in ids, "Archive failed to retain newly inserted diverse checkpoint!"


@pytest.mark.feature("F19")
def test_f19_plateau_shrink_and_perturb_delta_and_non_nan() -> None:
    """T2-E5: Shrink-and-Perturb produces measurable bounded finite weight delta and valid forward outputs."""
    league = require_module("league", "M4 F19 Shrink-and-Perturb")
    snp_fn = require_attr(
        league,
        ("shrink_and_perturb", "apply_shrink_and_perturb", "plateau_shrink_and_perturb"),
        "Shrink-and-Perturb function",
    )

    brain = instantiate_v4_brain("film_res_v4")
    before = {k: v.detach().clone() for k, v in brain.state_dict().items()}
    call_with_signature(snp_fn, brain, model=brain, brain=brain, alpha=0.8, shrink=0.8, beta=0.2, perturb=0.2, noise_scale=0.2)
    after = brain.state_dict()

    l2_delta_sq = 0.0
    l2_orig_sq = 0.0
    for k, v_after in after.items():
        assert torch.isfinite(v_after).all(), f"Non-finite tensor {k} after shrink_and_perturb"
        if v_after.is_floating_point():
            diff = (v_after - before[k]).float()
            l2_delta_sq += float(torch.sum(diff * diff).item())
            l2_orig_sq += float(torch.sum(before[k].float() ** 2).item())

    l2_delta = math.sqrt(l2_delta_sq)
    assert l2_delta > 1e-4, f"shrink_and_perturb produced negligible weight delta ({l2_delta:.2e})"
    assert l2_delta < 10.0 * math.sqrt(max(1.0, l2_orig_sq)), f"shrink_and_perturb exploded weights ({l2_delta:.2f})"

    x = torch.randn(2, CORTEX_V4_OBS_DIM)
    with torch.no_grad():
        a, _ = step_v4_brain_deterministic(brain, x, None)
    assert torch.isfinite(a).all() and a.shape == (2, CORTEX_V4_ACT_DIM)


@pytest.mark.feature("F17")
def test_f17_scripted_bots_corner_obs_states() -> None:
    """T2-E6: Scripted bots handle ball-behind (turns/reverses, not blind forward), bevel-wall pin, limp, & absent entities."""
    sb = require_module("scripted_bots", "M4 F17 scripted heuristic anchors")
    b1_f = require_attr(sb, ("ChaserShooterBot", "Scripted1v1Bot", "chaser_shooter_act", "act_1v1_chaser"), "1v1 bot")
    b2_f = require_attr(sb, ("RoleSplit2v2Bot", "Scripted2v2Bot", "role_split_act", "act_2v2_role_split"), "2v2 bot")
    b1 = b1_f() if isinstance(b1_f, type) else b1_f
    b2 = b2_f() if isinstance(b2_f, type) else b2_f

    def _act(bot, obs_v, slot=0):
        if hasattr(bot, "act"):
            return np.asarray(call_with_signature(bot.act, obs_v, slot=slot), dtype=np.float32)
        if hasattr(bot, "step"):
            return np.asarray(call_with_signature(bot.step, obs_v, slot=slot), dtype=np.float32)
        return np.asarray(call_with_signature(bot, obs_v, slot=slot), dtype=np.float32)

    # 1) Ball directly behind: MUST turn (|yaw| > 0.2) or reverse (v_fwd < 0), NOT blind straight forward!
    obs_behind = np.zeros(CORTEX_V4_OBS_DIM, dtype=np.float32)
    obs_behind[3] = 0.8
    obs_behind[28] = -0.8  # orb_ego_x < 0
    obs_behind[30] = -1.0  # orb_dir_fwd = -1.0
    obs_behind[32] = 0.5
    for bot in (b1, b2):
        a = _act(bot, obs_behind, slot=0)
        assert a.shape == (CORTEX_V4_ACT_DIM,) and np.all(np.isfinite(a)) and np.all((a >= -1.0) & (a <= 1.0))
        assert abs(float(a[1])) > 0.2 or float(a[0]) < 0.2, (
            f"Scripted bot failed ball-behind corner case (blind forward lock): v_fwd={a[0]:.2f}, yaw={a[1]:.2f}"
        )

    # 2) Corner bevel wall-pin + 3) Low-fuel limp + active pad + 4) Absent entities (all present=0)
    obs_wall = np.zeros(CORTEX_V4_OBS_DIM, dtype=np.float32)
    obs_wall[18] = 0.98
    obs_wall[19] = -0.707
    obs_wall[20] = 0.707
    obs_wall[27] = 1.0

    obs_limp = np.zeros(CORTEX_V4_OBS_DIM, dtype=np.float32)
    obs_limp[3] = 0.05
    obs_limp[4] = 1.0
    obs_limp[73] = 0.65
    obs_limp[74] = 0.3

    for obs_case in (obs_wall, obs_limp):
        for bot in (b1, b2):
            for sl in (0, 1):
                a = _act(bot, obs_case, slot=sl)
                assert a.shape == (CORTEX_V4_ACT_DIM,) and np.all(np.isfinite(a))
                assert np.all((a >= -1.0) & (a <= 1.0))


@pytest.mark.feature("F19")
def test_f19_failure_replay_buffer_empty_and_overflow_bounds() -> None:
    """T2-E7: Empty failure buffer degrades gracefully; capacity+50 pushes never exceed capacity."""
    league = require_module("league", "M4 F19 failure buffer")
    buf_cls = require_attr(
        league,
        ("FailureReplayBuffer", "FailureStateBuffer", "FailureBuffer"),
        "FailureReplayBuffer",
    )
    cap = 12
    buf = call_with_signature(buf_cls, capacity=cap, max_size=cap)
    push_fn = require_attr(buf, ("push", "add", "append"), "FailureBuffer push")
    sample_fn = require_attr(buf, ("sample", "get"), "FailureBuffer sample")

    # Empty sample returns None cleanly (no crash/IndexError)
    assert sample_fn() is None, "Sampling an empty FailureReplayBuffer must return None"

    for i in range(cap + 50):
        push_fn({"scenario_id": (i % 6) + 1, "seed": 1000 + i})

    assert len(buf) <= cap, f"FailureReplayBuffer overflowed capacity {cap}: len={len(buf)}"
    assert sample_fn() is not None
