"""Tier 1 — Area D: V4 Brains, _r4 Export, JS Cortex & Bundler (F13, F14, F15, F16)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from fluid.e2e_tests.contracts import (
    CORTEX_V4_ACT_DIM,
    CORTEX_V4_HIDDEN,
    CORTEX_V4_OBS_DIM,
    FLUID_TRAINED_DIR,
    GLOBAL_V4_DIM,
    LEGACY_ACT_DIM,
    LEGACY_OBS_DIM,
    MAX_COMPACT_BRAIN_BYTES,
    PARITY_TOL,
    export_v4_brain_json,
    instantiate_v4_brain,
    load_v4_brain_from_json,
    require_file,
    step_v4_brain_deterministic,
    validate_v4_brain_json,
)
from fluid.e2e_tests.helpers.browser_bridge import (
    run_build_team,
    run_node_bridge,
    run_playwright_probe,
)

pytestmark = [pytest.mark.tier1, pytest.mark.area("D")]


def _run_pytorch_deterministic_seq(brain, obs_seq: np.ndarray, reset_at: set[int] | None = None) -> np.ndarray:
    """Step a PyTorch v4 brain deterministically (mean/greedy action) over (T, 76) obs."""
    brain.eval()
    reset_at = reset_at or set()
    h = None
    out = []
    with torch.no_grad():
        for t in range(len(obs_seq)):
            if t in reset_at:
                h = None
            x = torch.as_tensor(obs_seq[t], dtype=torch.float32).view(1, -1)
            act, h = step_v4_brain_deterministic(brain, x, h)
            out.append(act.detach().cpu().numpy().reshape(-1))
    return np.stack(out, axis=0)


def _count_actor_params(brain) -> int:
    if hasattr(brain, "actor_parameters"):
        return sum(p.numel() for p in brain.actor_parameters())
    # Exclude critic/aux params by naming convention if combined module
    total = 0
    for name, p in brain.named_parameters():
        low = name.lower()
        if any(tok in low for tok in ("critic", "value", "val_", "vf_", "popart", "aux")):
            continue
        total += p.numel()
    return total


@pytest.mark.feature("F13")
def test_t1_d1_track_a_attn_v4_api_shapes_and_budget() -> None:
    """T1-D1: TypedEntityAttnGRU (attn_v4) actor step/seq, CTDE PopArt critic, aux head & param budget."""
    brain = instantiate_v4_brain("attn_v4")
    actor_params = _count_actor_params(brain)
    assert 20_000 <= actor_params <= 150_000, (
        f"attn_v4 actor param count {actor_params} outside compact budget [20k, 150k]"
    )

    obs_step = torch.randn(4, CORTEX_V4_OBS_DIM)
    obs_seq = torch.randn(4, 16, CORTEX_V4_OBS_DIM)
    gstate_seq = torch.randn(4, 16, GLOBAL_V4_DIM)

    with torch.no_grad():
        act_s = _run_pytorch_deterministic_seq(brain, obs_step[0:1].numpy())
        assert act_s.shape == (1, CORTEX_V4_ACT_DIM) and np.all(np.isfinite(act_s))

        if hasattr(brain, "forward_seq"):
            seq_out = brain.forward_seq(obs_seq, gstate_seq)
        elif hasattr(brain, "evaluate_seq"):
            seq_out = brain.evaluate_seq(obs_seq, gstate_seq)
        else:
            seq_out = brain(obs_seq)
        assert seq_out is not None

        if hasattr(brain, "forward_critic"):
            val = brain.forward_critic(gstate_seq)
            val_t = val[0] if isinstance(val, tuple) else val
            assert val_t.shape[:2] == (4, 16) and torch.isfinite(val_t).all()


@pytest.mark.feature("F14")
def test_t1_d2_track_b_film_res_v4_api_and_species_modulation() -> None:
    """T1-D2: SpeciesFiLMResGRU (film_res_v4) API contract and active Species-FiLM modulation."""
    brain = instantiate_v4_brain("film_res_v4")
    actor_params = _count_actor_params(brain)
    assert 20_000 <= actor_params <= 150_000, (
        f"film_res_v4 actor param count {actor_params} outside compact budget [20k, 150k]"
    )

    # Give FiLM/actor layers a deterministic non-zero perturbation if initialized near zero
    rng = np.random.default_rng(402)
    base_obs = rng.uniform(-0.8, 0.8, size=(1, CORTEX_V4_OBS_DIM)).astype(np.float32)

    obs_moray = base_obs.copy()
    obs_moray[0, 5:11] = [1.0, 0.0, 0.0, 24 / 28.0, 0.0, 16 / 20.0]

    obs_corsair = base_obs.copy()
    obs_corsair[0, 5:11] = [1.0, 0.0, 1.0, 18 / 28.0, 4 / 8.0, 18 / 20.0]

    obs_trident = base_obs.copy()
    obs_trident[0, 5:11] = [1.0, 0.0, 1.0, 16 / 28.0, 6 / 8.0, 12 / 20.0]

    act_m = _run_pytorch_deterministic_seq(brain, obs_moray)
    act_c = _run_pytorch_deterministic_seq(brain, obs_corsair)
    act_t = _run_pytorch_deterministic_seq(brain, obs_trident)

    assert act_m.shape == (1, CORTEX_V4_ACT_DIM) and np.all(np.isfinite(act_m))
    assert float(np.max(np.abs(act_m - act_c))) > 1e-4, "film_res_v4 ignored Moray vs Corsair species slice"
    assert float(np.max(np.abs(act_c - act_t))) > 1e-4, "film_res_v4 ignored Corsair vs Trident species slice"


@pytest.mark.feature("F15")
def test_t1_d3_compact_float64_r4_export_schema(tmp_path: Path) -> None:
    """T1-D3: Exported _r4 JSON for both attn_v4 and film_res_v4 passes § 6.5 schema & < 450 KB."""
    for arch in ("attn_v4", "film_res_v4"):
        brain = instantiate_v4_brain(arch)
        out_p = export_v4_brain_json(brain, tmp_path / f"{arch}.json", meta={"test": "t1_d3"})
        raw_txt = out_p.read_text(encoding="utf-8")
        data = json.loads(raw_txt)
        validate_v4_brain_json(
            data,
            expected_arch=arch,
            check_r4_precision=True,
            max_bytes=MAX_COMPACT_BRAIN_BYTES,
            raw_text=raw_txt,
        )


@pytest.mark.feature("F15")
def test_t1_d4_pytorch_to_js_20_step_gru_neural_parity(tmp_path: Path) -> None:
    """T1-D4: Invariant #3 — PyTorch<->JS max_abs_diff < 1e-5 over 20-step GRU sequence for both tracks."""
    rng = np.random.default_rng(404)
    obs_seq = rng.uniform(-1.0, 1.0, size=(20, CORTEX_V4_OBS_DIM)).astype(np.float32)
    # Include both present and absent entities across the sequence
    obs_seq[:, 46] = 1.0
    obs_seq[5:10, 46] = 0.0
    obs_seq[:, 55] = 1.0
    obs_seq[:, 64] = 1.0
    obs_seq[12:16, 64] = 0.0

    for arch in ("attn_v4", "film_res_v4"):
        brain = instantiate_v4_brain(arch)
        json_p = export_v4_brain_json(brain, tmp_path / f"parity_{arch}.json")
        reloaded = load_v4_brain_from_json(json_p)

        py_acts = _run_pytorch_deterministic_seq(reloaded, obs_seq, reset_at={10})
        js_res = run_node_bridge(
            {
                "action": "cortex_rollout",
                "weightsPath": str(json_p),
                "obsSeq": obs_seq.tolist(),
                "resetAt": [10],
            }
        )
        js_acts = np.asarray(js_res["actions"], dtype=np.float32)
        assert js_acts.shape == (20, CORTEX_V4_ACT_DIM), f"{arch} JS output shape {js_acts.shape}"
        max_diff = float(np.max(np.abs(py_acts - js_acts)))
        assert max_diff < PARITY_TOL, (
            f"PyTorch<->JS parity FAILED for {arch}: max_abs_diff={max_diff:.2e} >= {PARITY_TOL}"
        )


@pytest.mark.feature("F15")
def test_t1_d5_js_cortex_legacy_v2_compatibility() -> None:
    """T1-D5: JS cortex.js preserves legacy v2 baseline_v2_cortex.json (48D -> 8D) cleanly."""
    baseline = require_file(FLUID_TRAINED_DIR / "baseline_v2_cortex.json", "Legacy v2 baseline cortex")
    rng = np.random.default_rng(405)
    obs_seq = rng.uniform(-0.8, 0.8, size=(10, LEGACY_OBS_DIM)).astype(np.float32)

    r1 = run_node_bridge({"action": "cortex_rollout", "weightsPath": str(baseline), "obsSeq": obs_seq.tolist()})
    r2 = run_node_bridge({"action": "cortex_rollout", "weightsPath": str(baseline), "obsSeq": obs_seq.tolist()})
    a1 = np.asarray(r1["actions"], dtype=np.float32)
    a2 = np.asarray(r2["actions"], dtype=np.float32)
    assert a1.shape == (10, LEGACY_ACT_DIM)
    assert np.all(np.isfinite(a1))
    assert np.allclose(a1, a2, atol=1e-7), "JS legacy v2 cortex is not deterministic"
    # Verify GRU hidden state actually progresses on constant obs
    const_seq = np.repeat(obs_seq[0:1], 5, axis=0)
    r_const = run_node_bridge({"action": "cortex_rollout", "weightsPath": str(baseline), "obsSeq": const_seq.tolist()})
    ac = np.asarray(r_const["actions"], dtype=np.float32)
    assert float(np.max(np.abs(ac[-1] - ac[0]))) > 1e-5, "Legacy v2 GRU hidden state did not progress"


@pytest.mark.feature("F16")
def test_t1_d6_flexible_html_bundler_cli_and_playwright_boot(tmp_path: Path) -> None:
    """T1-D6: build_team.mjs --brain --baseline --out builds standalone zero-CDN HTML embedding v4 + v2."""
    brain = instantiate_v4_brain("attn_v4")
    brain_json = export_v4_brain_json(brain, tmp_path / "custom_attn_v4.json", meta={"tag": "t1_d6_custom"})
    baseline_json = require_file(FLUID_TRAINED_DIR / "baseline_v2_cortex.json", "Legacy v2 baseline")
    out_html = tmp_path / "bundled_t1_d6.html"

    proc = run_build_team(out_html=out_html, brain=brain_json, baseline=baseline_json)
    assert proc.returncode == 0, f"build_team.mjs failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
    assert out_html.exists() and out_html.stat().st_size > 50_000, "Bundled HTML missing or unexpectedly small"

    html_txt = out_html.read_text(encoding="utf-8")
    assert not re.search(r"<(script|link)[^>]+https?://", html_txt, flags=re.IGNORECASE), (
        "Bundled HTML must be zero-dependency standalone (found external http/https script or link)"
    )

    probe = run_playwright_probe(
        out_html,
        steps=[
            {"op": "restart", "size": 2, "preset": "champ_vs_spec", "seed": 11},
            {"op": "step_ticks", "ticks": 15},
            {
                "op": "eval",
                "expr": """() => ({
                    teamCortex: globalThis.__TEAM_CORTEX ? {
                        version: globalThis.__TEAM_CORTEX.version,
                        arch: globalThis.__TEAM_CORTEX.arch,
                        obs_dim: globalThis.__TEAM_CORTEX.obs_dim
                    } : null,
                    baselineCortex: globalThis.__BASELINE_CORTEX ? {
                        v: globalThis.__BASELINE_CORTEX.v,
                        obs_dim: globalThis.__BASELINE_CORTEX.obs_dim
                    } : null,
                    localKeys: Object.keys(globalThis.__LOCAL_POLICIES || {})
                })""",
            },
        ],
    )
    assert probe["page_errors"] == [], f"Bundled HTML threw page errors: {probe['page_errors']}"
    assert probe["console_errors"] == [], f"Bundled HTML logged console errors: {probe['console_errors']}"
    info = probe["results"][2]["value"]
    assert info["teamCortex"] == {"version": 4, "arch": "attn_v4", "obs_dim": CORTEX_V4_OBS_DIM}, info["teamCortex"]
    assert info["baselineCortex"] is not None and info["baselineCortex"]["obs_dim"] == LEGACY_OBS_DIM
    assert len(info["localKeys"]) >= 7, f"Expected bundled swimmers in __LOCAL_POLICIES, got {info['localKeys']}"
