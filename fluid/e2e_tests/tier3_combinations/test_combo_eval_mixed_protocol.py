"""Tier 3 — Combination T3-9: 4-Tier Eval Suite Mixed-Protocol (V4 vs Scripted + Legacy V2)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from fluid.e2e_tests.contracts import (
    FLUID_DIR,
    FLUID_RL_DIR,
    collect_dict_keys,
    get_python_for_rl,
    get_rl_subprocess_env,
    instantiate_v4_brain,
    require_file,
    save_v4_checkpoint,
)

pytestmark = [
    pytest.mark.tier3,
    pytest.mark.area("A"),
    pytest.mark.area("C"),
    pytest.mark.area("E"),
    pytest.mark.area("F"),
    pytest.mark.feature("F8", "F12", "F17", "F18", "F21"),
]


def test_t3_9_eval_suite_v4_against_scripted_anchors_and_legacy_v2(tmp_path: Path) -> None:
    """T3-9: eval_suite.py evaluates v4 brain across scripted anchors AND legacy v2 baseline without protocol collisions."""
    eval_script = require_file(FLUID_RL_DIR / "eval_suite.py", "M4 F21 eval_suite")
    brain = instantiate_v4_brain("attn_v4")
    ckpt_p = save_v4_checkpoint(brain, tmp_path / "eval_mixed.pt", "attn_v4")
    out_p = tmp_path / "eval_mixed_report.json"

    proc = subprocess.run(
        [
            get_python_for_rl(),
            str(eval_script),
            "--ckpt",
            str(ckpt_p),
            "--games",
            "2",
            "--out-json",
            str(out_p),
        ],
        cwd=str(FLUID_DIR),
        env=get_rl_subprocess_env(),
        text=True,
        capture_output=True,
        timeout=90,
    )
    assert proc.returncode == 0, f"eval_suite.py mixed-protocol run failed:\n{proc.stderr}\n{proc.stdout}"
    rep = json.loads(out_p.read_text(encoding="utf-8"))
    all_keys = collect_dict_keys(rep)
    raw_low = json.dumps(rep).lower()
    assert any("strict_wr" in k for k in all_keys), (
        f"eval_suite.py must report strict_wr metric key: keys={sorted(all_keys)}"
    )
    assert any(tok in k for k in all_keys for tok in ("baseline", "v2", "cross")) or any(
        tok in raw_low for tok in ("baseline_v2", "baseline", "cross_gen")
    ), f"eval_suite.py Tier 3 missing cross-gen / baseline v2 matchup entries: keys={sorted(all_keys)}"
    assert any("light" in k for k in all_keys), (
        f"eval_suite.py missing full-field light correlation metric key: keys={sorted(all_keys)}"
    )
    assert "nan" not in raw_low, "eval_suite.py emitted NaN in evaluation metrics"
