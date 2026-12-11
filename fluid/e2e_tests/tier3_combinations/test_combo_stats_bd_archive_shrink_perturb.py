"""Tier 3 — Combination T3-10: 16-Float Live Stats -> 6D BD Archive -> Plateau Shrink-and-Perturb -> PPO Step."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from fluid.e2e_tests.contracts import (
    ARCHIVE_K_MAX,
    BD_DIM,
    CORTEX_V4_ACT_DIM,
    CORTEX_V4_OBS_DIM,
    GLOBAL_V4_DIM,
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
    pytest.mark.feature("F7", "F19", "F20"),
]


def test_t3_10_live_stats_to_6d_bd_archive_shrink_and_perturb_and_ppo_step() -> None:
    """T3-10: Roll out 16-float stats -> compute 6D BD -> populate K_max=24 archive -> Shrink-and-Perturb -> grad step."""
    league = require_module("league", "M4 F19 league")
    archive_cls = require_attr(league, ("BehavioralArchive", "DiversityArchive", "BDArchive", "OpponentArchive"), "Archive")
    snp_fn = require_attr(league, ("shrink_and_perturb", "apply_shrink_and_perturb", "plateau_shrink_and_perturb"), "S&P")
    bd_fn = getattr(league, "extract_bd_from_stats", getattr(league, "compute_behavioral_descriptor", None))

    brain = instantiate_v4_brain("film_res_v4")
    arch = call_with_signature(archive_cls, k_max=ARCHIVE_K_MAX, max_size=ARCHIVE_K_MAX, capacity=ARCHIVE_K_MAX)
    add_fn = require_attr(arch, ("add", "insert", "push", "register"), "Archive add")

    env = create_v4_env(n_envs=2, mode=3, n_per_team=2, use_v2_swimmers=True)
    try:
        for ei in range(2):
            reset_v4_env(env, ei, [16, 18, 12, 16], seed=3900 + ei, scenario_id=0)
        obs = env.obs.copy()
        gs = env.g_state.copy() if hasattr(env, "g_state") else np.zeros((2, 2, GLOBAL_V4_DIM), dtype=np.float32)
        for _ in range(30):
            with torch.no_grad():
                x = torch.as_tensor(obs.reshape(-1, CORTEX_V4_OBS_DIM), dtype=torch.float32)
                a, _ = step_v4_brain_deterministic(brain, x, None)
            obs, gs, rew, _, _, _ = step_v4_env(env, a.cpu().numpy().reshape(2, 4, CORTEX_V4_ACT_DIM), shaping_w=1.0)
        st = get_v4_stats(env)
    finally:
        env.close()

    # Extract 6D BD from live 16-float stats
    if bd_fn is not None:
        bd = np.asarray(call_with_signature(bd_fn, stats=st, stats_v4=st), dtype=np.float32).reshape(-1)
    else:
        # Canonical 6D BD proxy derived from live 16-float telemetry:
        # (spacing, role_asym, pass_rate, flank_var, fuel_mgmt, physicality)
        m = st.mean(axis=0)
        bd = np.array([m[12], m[13], m[14], m[15], m[7], m[6]], dtype=np.float32)
    assert bd.shape == (BD_DIM,) and np.all(np.isfinite(bd)), f"Invalid 6D BD extracted from live stats: {bd}"

    call_with_signature(
        add_fn,
        entry_id="live_snap_0",
        id="live_snap_0",
        name="live_snap_0",
        ckpt_path="/tmp/live_snap_0.pt",
        path="/tmp/live_snap_0.pt",
        payload={"id": "live_snap_0"},
        bd=bd,
        descriptor=bd,
    )
    assert len(arch) == 1

    # Simulate plateau -> Shrink-and-Perturb -> single gradient step on live batch
    call_with_signature(snp_fn, brain, model=brain, brain=brain, alpha=0.8, shrink=0.8, beta=0.2, perturb=0.2, noise_scale=0.2)
    brain.train()
    opt = torch.optim.Adam(brain.parameters(), lr=3e-4)
    opt.zero_grad()
    x_live = torch.as_tensor(obs.reshape(-1, CORTEX_V4_OBS_DIM), dtype=torch.float32)
    res_live = brain.forward_actor(x_live, None) if hasattr(brain, "forward_actor") else brain(x_live, None)
    out = res_live[0] if isinstance(res_live, tuple) else res_live
    loss = (out ** 2).mean()
    loss.backward()
    for name, p in brain.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {name} after Shrink-and-Perturb"
    opt.step()
    assert all(torch.isfinite(p).all() for p in brain.parameters())
