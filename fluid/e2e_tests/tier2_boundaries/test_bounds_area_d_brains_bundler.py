"""Tier 2 — Area D Boundaries: V4 Brains, _r4 Export, JS Cortex & Bundler (F13, F14, F15, F16)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from fluid.e2e_tests.contracts import (
    CORTEX_V4_ACT_DIM,
    CORTEX_V4_OBS_DIM,
    FLUID_TRAINED_DIR,
    GLOBAL_V4_DIM,
    JS_FRAME_BUDGET_MS,
    MAX_COMPACT_BRAIN_BYTES,
    R4_VS_FP32_TOL,
    export_v4_brain_json,
    instantiate_v4_brain,
    load_v4_brain_from_json,
    require_file,
    step_v4_brain_deterministic,
    validate_v4_brain_json,
)
from fluid.e2e_tests.helpers.browser_bridge import run_build_team, run_node_bridge

pytestmark = [pytest.mark.tier2, pytest.mark.area("D")]


def _run_det_seq(brain, obs_seq: np.ndarray) -> np.ndarray:
    brain.eval()
    h = None
    outs = []
    with torch.no_grad():
        for t in range(len(obs_seq)):
            x = torch.as_tensor(obs_seq[t], dtype=torch.float32).view(1, -1)
            a, h = step_v4_brain_deterministic(brain, x, h)
            outs.append(a.detach().cpu().numpy().reshape(-1))
    return np.stack(outs, axis=0)


@pytest.mark.feature("F15")
def test_t2_d1_float64_r4_precision_and_compact_size_vs_legacy_bloat(tmp_path: Path) -> None:
    """T2-D1: _r4 reloaded vs fp32 max_abs_diff < 1e-4; size < 450 KB (< 18% of legacy 2.56 MB); zero fp32 tail noise."""
    rng = np.random.default_rng(10101)
    obs_seq = rng.uniform(-1.0, 1.0, size=(20, CORTEX_V4_OBS_DIM)).astype(np.float32)

    for arch in ("attn_v4", "film_res_v4"):
        brain = instantiate_v4_brain(arch)
        fp32_acts = _run_det_seq(brain, obs_seq)
        out_p = export_v4_brain_json(brain, tmp_path / f"r4_{arch}.json")
        raw = out_p.read_text(encoding="utf-8")
        validate_v4_brain_json(
            json.loads(raw),
            expected_arch=arch,
            check_r4_precision=True,
            max_bytes=MAX_COMPACT_BRAIN_BYTES,
            raw_text=raw,
        )
        reloaded = load_v4_brain_from_json(out_p)
        r4_acts = _run_det_seq(reloaded, obs_seq)
        diff = float(np.max(np.abs(fp32_acts - r4_acts)))
        assert diff < R4_VS_FP32_TOL, (
            f"{arch}: _r4 vs fp32 max_abs_diff={diff:.2e} >= {R4_VS_FP32_TOL}"
        )


@pytest.mark.feature("F15")
def test_t2_d2_60fps_js_inference_compute_budget_under_5ms(tmp_path: Path) -> None:
    """T2-D2: Invariant #3 — Mean and p95 JS 2v2 frame compute < 5.0 ms/frame for both attn_v4 and film_res_v4."""
    swimmers = {
        "Moray": str(require_file(FLUID_TRAINED_DIR / "Moray_s1_v2.json", "M2 Moray swimmer")),
        "Corsair": str(require_file(FLUID_TRAINED_DIR / "Corsair_s1_v2.json", "M2 Corsair swimmer")),
        "Trident": str(require_file(FLUID_TRAINED_DIR / "Trident_s1_v2.json", "M2 Trident swimmer")),
    }
    for arch in ("attn_v4", "film_res_v4"):
        brain = instantiate_v4_brain(arch)
        brain_p = export_v4_brain_json(brain, tmp_path / f"bench_{arch}.json")
        res = run_node_bridge(
            {
                "action": "bench_60fps",
                "brainPath": str(brain_p),
                "swimmerPaths": swimmers,
                "warmupFrames": 30,
                "benchFrames": 300,
            },
            timeout=45,
        )
        assert float(res["meanMs"]) < JS_FRAME_BUDGET_MS, (
            f"{arch} JS mean frame time {res['meanMs']:.2f} ms >= {JS_FRAME_BUDGET_MS} ms"
        )
        assert float(res["p95Ms"]) < JS_FRAME_BUDGET_MS, (
            f"{arch} JS p95 frame time {res['p95Ms']:.2f} ms >= {JS_FRAME_BUDGET_MS} ms"
        )


@pytest.mark.feature("F13")
def test_t2_d3_attn_v4_binary_entity_validity_masking_invariance(tmp_path: Path) -> None:
    """T2-D3: Perturbing absent (present=0) entity payload slices changes attn_v4 output by < 1e-6 in PyTorch & JS."""
    brain = instantiate_v4_brain("attn_v4")
    brain_p = export_v4_brain_json(brain, tmp_path / "mask_attn_v4.json")
    reloaded = load_v4_brain_from_json(brain_p)

    rng = np.random.default_rng(10301)
    obs_clean = rng.uniform(-0.7, 0.7, size=(3, CORTEX_V4_OBS_DIM)).astype(np.float32)
    # Mask out teammate (46) and opp1 (64)
    obs_clean[:, 46] = 0.0
    obs_clean[:, 47:55] = 0.0
    obs_clean[:, 64] = 0.0
    obs_clean[:, 65:73] = 0.0

    obs_dirty = obs_clean.copy()
    obs_dirty[:, 47:55] = 9.5  # extreme garbage inside masked teammate slice
    obs_dirty[:, 65:73] = -9.5  # extreme garbage inside masked opp1 slice

    py_clean = _run_det_seq(reloaded, obs_clean)
    py_dirty = _run_det_seq(reloaded, obs_dirty)
    py_diff = float(np.max(np.abs(py_clean - py_dirty)))
    assert py_diff < 1e-6, f"PyTorch attn_v4 leaked masked entity payload! max_diff={py_diff:.2e}"

    js_clean = np.asarray(
        run_node_bridge({"action": "cortex_rollout", "weightsPath": str(brain_p), "obsSeq": obs_clean.tolist()})["actions"]
    )
    js_dirty = np.asarray(
        run_node_bridge({"action": "cortex_rollout", "weightsPath": str(brain_p), "obsSeq": obs_dirty.tolist()})["actions"]
    )
    js_diff = float(np.max(np.abs(js_clean - js_dirty)))
    assert js_diff < 1e-6, f"JS attn_v4 leaked masked entity payload! max_diff={js_diff:.2e}"


@pytest.mark.feature("F13", "F14")
def test_t2_d4_gru_hidden_state_isolation_and_selective_done_reset() -> None:
    """T2-D4: Selective done=[1, 0, 1, 0] resets ONLY envs 0 & 2 while envs 1 & 3 retain GRU memory."""
    rng = np.random.default_rng(10401)
    obs_steps = torch.as_tensor(rng.uniform(-0.8, 0.8, size=(10, 4, CORTEX_V4_OBS_DIM)), dtype=torch.float32)
    probe_obs = torch.as_tensor(rng.uniform(-0.8, 0.8, size=(4, CORTEX_V4_OBS_DIM)), dtype=torch.float32)
    probe_obs[:] = probe_obs[0:1]  # identical obs across all 4 batch lanes

    for arch in ("attn_v4", "film_res_v4"):
        brain = instantiate_v4_brain(arch)
        brain.eval()
        h = None
        with torch.no_grad():
            for t in range(10):
                _, h = step_v4_brain_deterministic(brain, obs_steps[t], h)

            assert h is not None, f"{arch} returned None hidden state"
            # Zero hidden state for done lanes [0, 2]
            done_mask = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=h.dtype)
            if h.ndim == 3:
                h_masked = h * (1.0 - done_mask).view(1, 4, 1)
            else:
                h_masked = h * (1.0 - done_mask).view(4, 1)

            def _step(x, state):
                return step_v4_brain_deterministic(brain, x, state)[0]

            a_after = _step(probe_obs, h_masked).cpu().numpy()
            a_fresh = _step(probe_obs, None).cpu().numpy()

        # Envs 0 & 2 match fresh reset (< 1e-6); Envs 1 & 3 retain memory (differ from fresh)
        assert float(np.max(np.abs(a_after[0] - a_fresh[0]))) < 1e-6, f"{arch} env 0 did not reset cleanly"
        assert float(np.max(np.abs(a_after[2] - a_fresh[2]))) < 1e-6, f"{arch} env 2 did not reset cleanly"
        assert float(np.max(np.abs(a_after[1] - a_fresh[1]))) > 1e-4, f"{arch} env 1 lost recurrent memory"
        assert float(np.max(np.abs(a_after[3] - a_fresh[3]))) > 1e-4, f"{arch} env 3 lost recurrent memory"


@pytest.mark.feature("F13", "F14")
def test_t2_d5_anti_forward_lock_initialization() -> None:
    """T2-D5: Fresh v4 init has mean v_fwd_cmd in [-0.15, +0.15] and P(v_fwd_cmd < 0) >= 0.30 (fixes +0.806 lock)."""
    rng = np.random.default_rng(10501)
    obs_batch = rng.uniform(-1.0, 1.0, size=(256, CORTEX_V4_OBS_DIM)).astype(np.float32)
    obs_batch[:128, 28] = -0.8  # half with ball directly behind

    for arch in ("attn_v4", "film_res_v4"):
        brain = instantiate_v4_brain(arch)
        brain.eval()
        with torch.no_grad():
            x = torch.as_tensor(obs_batch, dtype=torch.float32)
            acts = step_v4_brain_deterministic(brain, x, None)[0].cpu().numpy()
        v_fwd = acts[:, 0]
        mean_fwd = float(np.mean(v_fwd))
        frac_neg = float(np.mean(v_fwd < 0.0))
        assert -0.15 <= mean_fwd <= 0.15, (
            f"{arch} fresh init shows forward bias lock-in: mean v_fwd_cmd={mean_fwd:.3f}"
        )
        assert frac_neg >= 0.30, (
            f"{arch} fresh init P(v_fwd_cmd < 0)={frac_neg:.2%} < 30% (legacy bug was 1.1%!)"
        )


@pytest.mark.feature("F15", "F16")
def test_t2_d6_malformed_brain_json_and_invalid_bundler_cli_rejected(tmp_path: Path) -> None:
    """T2-D6: Unknown v4 arch/bad obs_dim throws cleanly in JS cortex.js; missing --brain fails build_team.mjs."""
    bad_brain = {
        "version": 4,
        "arch": "unknown_arch_v99",
        "obs_dim": 48,
        "act_dim": 11,
        "hidden": 96,
        "weights": {},
        "meta": {},
    }
    bad_p = tmp_path / "bad_brain.json"
    bad_p.write_text(json.dumps(bad_brain), encoding="utf-8")

    with pytest.raises(AssertionError):
        run_node_bridge({"action": "cortex_rollout", "weightsPath": str(bad_p), "obsSeq": [[0.0] * 76]})

    out_html = tmp_path / "should_not_exist.html"
    proc = run_build_team(out_html=out_html, brain=tmp_path / "nonexistent_brain.json")
    assert proc.returncode != 0, "build_team.mjs silently succeeded with nonexistent --brain path!"
    assert not out_html.exists(), "build_team.mjs created fallback HTML despite missing --brain file!"


@pytest.mark.feature("F13", "F14")
def test_t2_d7_extreme_boundary_obs_and_popart_scale_robustness() -> None:
    """T2-D7: Boundary obs (+/-2.5) and multi-scale returns (+12, -12, 0.001) yield 0 NaN/Inf in outputs & grads."""
    obs_hi = torch.full((4, CORTEX_V4_OBS_DIM), 2.5, dtype=torch.float32)
    obs_lo = torch.full((4, CORTEX_V4_OBS_DIM), -2.5, dtype=torch.float32)
    gs_hi = torch.full((4, GLOBAL_V4_DIM), 2.5, dtype=torch.float32)
    targets = torch.tensor([[12.0], [-12.0], [0.001], [-10.0]], dtype=torch.float32)

    for arch in ("attn_v4", "film_res_v4"):
        brain = instantiate_v4_brain(arch)
        brain.train()
        for x in (obs_hi, obs_lo):
            res = brain.forward_actor(x, None) if hasattr(brain, "forward_actor") else brain(x, None)
            a = res[0] if isinstance(res, tuple) else res
            assert torch.isfinite(a).all(), f"{arch} produced non-finite actor output on boundary obs"

        if hasattr(brain, "forward_critic"):
            v = brain.forward_critic(gs_hi)
            v_t = v[0] if isinstance(v, tuple) else v
            assert torch.isfinite(v_t).all(), f"{arch} critic non-finite on boundary gstate"
            loss = torch.nn.functional.huber_loss(v_t.reshape_as(targets), targets)
            loss.backward()
            for name, p in brain.named_parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(), f"{arch} non-finite grad in {name}"
