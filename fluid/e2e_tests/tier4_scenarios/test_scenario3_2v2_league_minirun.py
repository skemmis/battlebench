"""Tier 4 — Scenario 3: Full 2v2 Competitive League Mini-Run via train_team_v4.py."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import pytest

from fluid.e2e_tests.contracts import (
    FLUID_DIR,
    FLUID_RL_DIR,
    MAX_COMPACT_BRAIN_BYTES,
    get_python_for_rl,
    get_rl_subprocess_env,
    load_v4_brain_from_json,
    require_file,
    validate_v4_brain_json,
)

pytestmark = [
    pytest.mark.tier4,
    pytest.mark.area("E"),
    pytest.mark.area("F"),
    pytest.mark.feature("F18", "F19", "F20"),
]


def test_scenario3_2v2_competitive_league_minirun(tmp_path: Path) -> None:
    """Scenario 3: Bounded Stage-3 2v2 League mini-run (< 90s on 2 CPU cores) emitting valid _r4 JSON & telemetry."""
    trainer = require_file(FLUID_RL_DIR / "train_team_v4.py", "M4 F20 3-stage curriculum/league trainer")
    ckpt_p = tmp_path / "scenario3_league.pt"
    out_json = tmp_path / "scenario3_league.json"

    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            get_python_for_rl(),
            str(trainer),
            "--arch",
            "film_res_v4",
            "--start-stage",
            "3",
            "--envs",
            "4",
            "--horizon",
            "32",
            "--seq-len",
            "16",
            "--updates",
            "4",
            "--ckpt",
            str(ckpt_p),
            "--out",
            str(out_json),
            "--seed",
            "43001",
        ],
        cwd=str(FLUID_DIR),
        env=get_rl_subprocess_env(),
        text=True,
        capture_output=True,
        timeout=90,
    )
    elapsed = time.perf_counter() - t0
    assert proc.returncode == 0, (
        f"Scenario 3 league mini-run failed (rc={proc.returncode}, {elapsed:.1f}s):\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert elapsed < 90.0, f"Scenario 3 exceeded 90s CPU budget ({elapsed:.1f}s)"

    combined = (proc.stdout + "\n" + proc.stderr).lower()
    assert "nan" not in combined, f"NaN detected during Scenario 3 league run:\n{proc.stdout}"
    # Verify paradigm-shift / league telemetry logged
    assert any(tok in combined for tok in ("strict_wr", "shaping", "archive", "exploiter", "stage")), (
        f"Missing expected league/paradigm-shift telemetry in stdout:\n{proc.stdout}"
    )

    assert ckpt_p.exists(), f"Checkpoint not created: {ckpt_p}"
    assert out_json.exists(), f"Exported _r4 JSON not created: {out_json}"
    raw = out_json.read_text(encoding="utf-8")
    validate_v4_brain_json(
        json.loads(raw),
        expected_arch="film_res_v4",
        check_r4_precision=True,
        max_bytes=MAX_COMPACT_BRAIN_BYTES,
        raw_text=raw,
    )
    # Confirm exported brain reloads cleanly into PyTorch
    reloaded = load_v4_brain_from_json(out_json)
    assert reloaded is not None
