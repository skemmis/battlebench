"""Tier 1 — Area E: Scripted Anchors, Strict-Win Scoring & 4-Pillar League (F17, F18, F19)."""

from __future__ import annotations

import numpy as np
import pytest

from fluid.e2e_tests.contracts import (
    ARCHIVE_K_MAX,
    BD_DIM,
    CORTEX_V4_ACT_DIM,
    PFSP_FLOOR,
    call_with_signature,
    create_v4_env,
    get_v4_stats,
    ref_payoff_entry,
    ref_strict_win_rate,
    require_attr,
    require_module,
    reset_v4_env,
    step_v4_env,
)

pytestmark = [pytest.mark.tier1, pytest.mark.area("E")]


def _call_scripted_bot(bot_or_fn, obs: np.ndarray, slot: int = 0) -> np.ndarray:
    if hasattr(bot_or_fn, "act"):
        act = call_with_signature(bot_or_fn.act, obs, slot=slot)
    elif hasattr(bot_or_fn, "step"):
        act = call_with_signature(bot_or_fn.step, obs, slot=slot)
    else:
        act = call_with_signature(bot_or_fn, obs, slot=slot)
    return np.asarray(act, dtype=np.float32)


@pytest.mark.feature("F17")
def test_f17_scripted_1v1_chaser_shooter_valid_play() -> None:
    """T1-E1: 1v1 Chaser/Shooter emits deterministic bounded 11D actions and makes ball contact."""
    sb = require_module("scripted_bots", "M4 F17 scripted heuristic anchors")
    bot_factory = require_attr(
        sb,
        ("ChaserShooterBot", "Scripted1v1Bot", "chaser_shooter_act", "act_1v1_chaser"),
        "M4 F17 1v1 Chaser/Shooter",
    )
    bot = bot_factory() if isinstance(bot_factory, type) else bot_factory

    env = create_v4_env(n_envs=1, mode=2, n_per_team=1, use_v2_swimmers=True)
    try:
        obs, _ = reset_v4_env(env, 0, [16, 16], seed=5101, scenario_id=0)
        # Determinism check on initial obs
        a_det1 = _call_scripted_bot(bot, obs[0], slot=0)
        a_det2 = _call_scripted_bot(bot, obs[0], slot=0)
        assert a_det1.shape == (CORTEX_V4_ACT_DIM,), f"Expected 11D action, got {a_det1.shape}"
        assert np.all(np.isfinite(a_det1)) and np.all((a_det1 >= -1.0) & (a_det1 <= 1.0))
        assert np.allclose(a_det1, a_det2, atol=1e-6), "1v1 scripted bot is not deterministic"

        cur_obs = obs
        for _ in range(300):
            acts = np.zeros((1, 2, CORTEX_V4_ACT_DIM), dtype=np.float32)
            acts[0, 0] = _call_scripted_bot(bot, cur_obs[0], slot=0)
            acts[0, 1, 3] = -1.0  # Red idle brake
            assert np.all(np.isfinite(acts[0, 0])) and np.all((acts[0, 0] >= -1.0) & (acts[0, 0] <= 1.0))
            nxt, _, _, done, _, _ = step_v4_env(env, acts, shaping_w=0.0)
            cur_obs = nxt[0]
            if int(done[0]) != 0:
                break

        st = get_v4_stats(env)[0]
        assert float(st[5]) > 0.0 or float(st[0]) > 0.0, (
            f"1v1 Chaser/Shooter failed to contact ball or score vs idle (orb_hits={st[5]}, score_b={st[0]})"
        )
    finally:
        env.close()


@pytest.mark.feature("F17")
def test_f17_scripted_2v2_role_split_beats_idle_and_splits_roles() -> None:
    """T1-E2: 2v2 Role-Split (Striker+Sweeper) separates roles and achieves >= 50% strict WR vs idle."""
    sb = require_module("scripted_bots", "M4 F17 scripted heuristic anchors")
    bot_factory = require_attr(
        sb,
        ("RoleSplit2v2Bot", "Scripted2v2Bot", "role_split_act", "act_2v2_role_split"),
        "M4 F17 2v2 Role-Split bot",
    )
    bot = bot_factory() if isinstance(bot_factory, type) else bot_factory

    wins = 0
    role_diffs: list[float] = []
    env = create_v4_env(n_envs=1, mode=3, n_per_team=2, use_v2_swimmers=True)
    try:
        for game_i in range(4):
            obs, _ = reset_v4_env(env, 0, [16, 18, 12, 16], seed=5200 + game_i, scenario_id=0)
            cur_obs = obs
            for _ in range(905):
                acts = np.zeros((1, 4, CORTEX_V4_ACT_DIM), dtype=np.float32)
                for sl in (0, 1):
                    a = _call_scripted_bot(bot, cur_obs[sl], slot=sl)
                    assert a.shape == (CORTEX_V4_ACT_DIM,) and np.all(np.isfinite(a))
                    assert np.all((a >= -1.0) & (a <= 1.0))
                    acts[0, sl] = a
                acts[0, 2:, 3] = -1.0  # idle Red
                nxt, _, _, done, win, _ = step_v4_env(env, acts, shaping_w=0.0)
                cur_obs = nxt[0]
                if int(done[0]) != 0:
                    st = get_v4_stats(env)[0]
                    role_diffs.append(float(st[13]))
                    if float(st[0]) > float(st[1]):
                        wins += 1
                    break
    finally:
        env.close()

    assert wins / 4.0 >= 0.5, f"2v2 Role-Split strict WR vs idle was {wins}/4 (< 0.50)"
    assert any(abs(d) > 1e-3 for d in role_diffs), (
        f"2v2 Role-Split showed zero role depth separation across games: {role_diffs}"
    )


@pytest.mark.feature("F18")
def test_f18_strict_win_rate_and_payoff_matrix_happy_path() -> None:
    """T1-E3: Universal strict_win_rate = W/(W+D+L) and payoff M = 2*strict_wr - 1 across modules."""
    league = require_module("league", "M4 F18/F19 league module")
    eval_suite = require_module("eval_suite", "M4 F18/F21 eval suite module")

    l_swr = require_attr(league, ("strict_win_rate", "compute_strict_win_rate"), "league strict_win_rate")
    e_swr = require_attr(eval_suite, ("strict_win_rate", "compute_strict_win_rate"), "eval_suite strict_win_rate")
    payoff_fn = require_attr(league, ("payoff_entry", "strict_payoff", "payoff_from_wdl", "compute_payoff"), "league payoff")

    for w, d, l in ((12, 5, 3), (10, 0, 10), (7, 8, 5), (20, 0, 0)):
        exp_wr = ref_strict_win_rate(w, d, l)
        exp_m = ref_payoff_entry(w, d, l)
        got_l = float(l_swr(w, d, l))
        got_e = float(e_swr(w, d, l))
        assert abs(got_l - exp_wr) < 1e-9, f"league strict_win_rate({w},{d},{l})={got_l} != {exp_wr}"
        assert abs(got_e - exp_wr) < 1e-9, f"eval_suite strict_win_rate({w},{d},{l})={got_e} != {exp_wr}"

        # Call payoff helper with either (strict_wr) or (w, d, l)
        try:
            got_m = float(payoff_fn(got_l))
        except TypeError:
            got_m = float(payoff_fn(w, d, l))
        assert abs(got_m - exp_m) < 1e-9, f"payoff({w},{d},{l})={got_m} != {exp_m}"


@pytest.mark.feature("F19")
def test_f19_pfsp_prioritizes_low_win_opponents() -> None:
    """T1-E4: PFSP computes exact w_i = (1 - p_i)^2 + 0.02 normalized probabilities."""
    league = require_module("league", "M4 F19 league module")
    pfsp_fn = require_attr(
        league,
        ("pfsp_probabilities", "pfsp_weights", "compute_pfsp_weights", "compute_pfsp_probs"),
        "M4 F19 PFSP priority function",
    )
    win_rates = [0.0, 0.25, 0.50, 0.80, 1.0]
    probs = np.asarray(pfsp_fn(win_rates), dtype=np.float64)
    assert probs.shape == (len(win_rates),)
    assert np.all(np.isfinite(probs)) and np.all(probs > 0.0)
    # Normalize in case helper returns unnormalized weights
    norm_p = probs / np.sum(probs)
    expected_raw = (1.0 - np.asarray(win_rates)) ** 2 + PFSP_FLOOR
    expected_norm = expected_raw / np.sum(expected_raw)
    assert np.allclose(norm_p, expected_norm, atol=1e-6), (
        f"PFSP distribution {norm_p} != expected {expected_norm}"
    )
    assert abs((norm_p[0] / norm_p[-1]) - (1.02 / 0.02)) < 1e-4, (
        f"PFSP ratio P(0.0)/P(1.0) = {norm_p[0]/norm_p[-1]:.2f}, expected 51.0"
    )


@pytest.mark.feature("F19")
def test_f19_6d_bd_archive_insertion_and_retrieval() -> None:
    """T1-E5: 6D Behavioral Descriptor archive stores snapshots (K_max=24) with finite 6D BDs."""
    league = require_module("league", "M4 F19 league module")
    archive_cls = require_attr(
        league,
        ("BehavioralArchive", "DiversityArchive", "BDArchive", "OpponentArchive"),
        "M4 F19 6D BD Archive",
    )
    arch = call_with_signature(archive_cls, k_max=ARCHIVE_K_MAX, max_size=ARCHIVE_K_MAX, capacity=ARCHIVE_K_MAX)
    add_fn = require_attr(arch, ("add", "insert", "push", "register"), "Archive add method")

    rng = np.random.default_rng(5501)
    for idx in range(10):
        bd = rng.uniform(0.0, 1.0, size=(BD_DIM,)).astype(np.float32)
        call_with_signature(
            add_fn,
            entry_id=f"snap_{idx}",
            id=f"snap_{idx}",
            name=f"snap_{idx}",
            ckpt_path=f"/tmp/snap_{idx}.pt",
            path=f"/tmp/snap_{idx}.pt",
            payload={"idx": idx},
            bd=bd,
            descriptor=bd,
            strict_wr=0.5,
        )

    assert len(arch) == 10, f"Expected archive length 10 after 10 insertions, got {len(arch)}"
    entries = list(arch.entries) if hasattr(arch, "entries") else list(arch)
    assert len(entries) == 10
    for e in entries:
        bd_val = e["bd"] if isinstance(e, dict) else getattr(e, "bd", getattr(e, "descriptor", None))
        assert bd_val is not None and len(bd_val) == BD_DIM, f"Archived BD must have dim {BD_DIM}, got {bd_val}"
        assert np.all(np.isfinite(bd_val))


@pytest.mark.feature("F19")
def test_f19_alternating_main_and_exploiter_scheduler() -> None:
    """T1-E6: League scheduler rotates Main, Main Exploiter (shaping_w=0), and League Exploiter (shaping_w=0)."""
    league = require_module("league", "M4 F19 league module")
    sched_cls = require_attr(
        league,
        ("LeagueScheduler", "RoleScheduler", "AgentRoleScheduler", "LeagueManager"),
        "M4 F19 role scheduler",
    )
    sched = call_with_signature(sched_cls, seed=5601)
    step_fn = require_attr(
        sched,
        ("next_role", "step_role", "get_role", "schedule_role", "current_role_config"),
        "League scheduler role step",
    )

    seen_roles: list[str] = []
    saw_exploiter_shaping = False
    exploiter_shaping_zero = True
    for i in range(12):
        res = call_with_signature(step_fn, update_idx=i, step=i, round_idx=i)
        if isinstance(res, dict):
            role = str(res.get("role", res.get("name", ""))).lower()
            shaping = res.get("shaping_w")
        elif isinstance(res, str):
            role = res.lower()
            shaping = getattr(sched, "shaping_w", None)
        else:
            role = str(getattr(res, "role", getattr(res, "name", res))).lower()
            shaping = getattr(res, "shaping_w", None)
        seen_roles.append(role)
        if "exploiter" in role:
            if shaping is not None:
                saw_exploiter_shaping = True
                if abs(float(shaping)) > 1e-9:
                    exploiter_shaping_zero = False

    assert any("main" in r and "exploiter" not in r for r in seen_roles), f"No Main role scheduled: {seen_roles}"
    assert any("main" in r and "exploiter" in r for r in seen_roles), f"No Main Exploiter scheduled: {seen_roles}"
    assert any("league" in r and "exploiter" in r for r in seen_roles), f"No League Exploiter scheduled: {seen_roles}"
    assert saw_exploiter_shaping, (
        "League scheduler never exposed 'shaping_w' for Exploiter roles — cannot verify shaping_w == 0.0"
    )
    assert exploiter_shaping_zero, "Exploiter role must run with shaping_w == 0.0 (pure win-only objective)"


@pytest.mark.feature("F19")
def test_f19_tactical_scenario_mix_and_failure_buffer() -> None:
    """T1-E7: Scenario dispatcher mixes ~75% standard kickoff (0) & ~25% tactical scenarios (1..6) + failure buffer."""
    league = require_module("league", "M4 F19 league module")
    sampler_fn = require_attr(
        league,
        ("sample_scenario_id", "ScenarioDispatcher", "TacticalScenarioSampler"),
        "M4 F19 tactical scenario dispatcher",
    )

    if isinstance(sampler_fn, type):
        disp = call_with_signature(sampler_fn, tactical_frac=0.25, scenario_frac=0.25, seed=5701)
        draw = lambda: int(call_with_signature(require_attr(disp, ("sample", "sample_scenario_id", "next")), rng=None))
    else:
        rng = np.random.default_rng(5701)
        draw = lambda: int(call_with_signature(sampler_fn, tactical_frac=0.25, scenario_frac=0.25, rng=rng))

    samples = [draw() for _ in range(200)]
    assert all(0 <= s <= 6 for s in samples), f"Out-of-range scenario IDs sampled: {set(samples)}"
    tactical = [s for s in samples if s != 0]
    frac = len(tactical) / len(samples)
    assert 0.10 <= frac <= 0.40, f"Expected ~25% tactical scenario mix (10%-40% band), got {frac:.2%}"
    assert len(set(tactical)) >= 3, f"Tactical sampler covered too few scenario IDs: {set(tactical)}"

    # Failure-state replay buffer push & sample
    buf_cls = require_attr(
        league,
        ("FailureReplayBuffer", "FailureStateBuffer", "FailureBuffer"),
        "M4 F19 failure-state replay buffer",
    )
    buf = call_with_signature(buf_cls, capacity=16, max_size=16)
    push_fn = require_attr(buf, ("push", "add", "append"), "FailureBuffer push")
    sample_fn = require_attr(buf, ("sample", "get"), "FailureBuffer sample")
    push_fn({"scenario_id": 1, "seed": 99, "squad": [16, 18, 12, 16]})
    item = sample_fn()
    assert item is not None, "FailureReplayBuffer returned None after pushing a failure entry"
