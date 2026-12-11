"""Tier 3 — Combination T3-7: arena_bench.py Playoff -> build_team.mjs -> team_strip.py QA Pipeline."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from fluid.e2e_tests.contracts import (
    FLUID_DIR,
    FLUID_RL_DIR,
    FLUID_TRAINED_DIR,
    export_v4_brain_json,
    get_python_for_rl,
    get_rl_subprocess_env,
    instantiate_v4_brain,
    require_file,
    save_v4_checkpoint,
    validate_playoff_result_json,
)
from fluid.e2e_tests.helpers.browser_bridge import (
    inspect_png_image,
    run_build_team,
    run_playwright_probe,
    run_team_strip,
)

pytestmark = [
    pytest.mark.tier3,
    pytest.mark.area("D"),
    pytest.mark.area("F"),
    pytest.mark.area("G"),
    pytest.mark.feature("F13", "F14", "F15", "F16", "F18", "F21", "F22"),
]


def test_t3_7_playoff_to_bundle_to_visual_qa_strip_pipeline(tmp_path: Path) -> None:
    """T3-7: Full artifact pipeline arena_bench.py -> playoff_result.json -> build_team.mjs -> team_strip.py."""
    ab_script = require_file(FLUID_RL_DIR / "arena_bench.py", "M4 F21 arena_bench")
    baseline = require_file(FLUID_TRAINED_DIR / "baseline_v2_cortex.json", "Legacy v2 baseline")

    ba = instantiate_v4_brain("attn_v4")
    bb = instantiate_v4_brain("film_res_v4")
    ckpt_a = save_v4_checkpoint(ba, tmp_path / "cand_a.pt", "attn_v4")
    ckpt_b = save_v4_checkpoint(bb, tmp_path / "cand_b.pt", "film_res_v4")
    export_v4_brain_json(ba, tmp_path / "cand_a.json")
    export_v4_brain_json(bb, tmp_path / "cand_b.json")
    playoff_p = tmp_path / "playoff_result.json"

    proc_ab = subprocess.run(
        [
            get_python_for_rl(),
            str(ab_script),
            "--ckpt-a",
            str(ckpt_a),
            "--squad-a",
            "16,18",
            "--ckpt-b",
            str(ckpt_b),
            "--squad-b",
            "16,18",
            "--games",
            "2",
            "--seed-base",
            "9300",
            "--out-json",
            str(playoff_p),
        ],
        cwd=str(FLUID_DIR),
        env=get_rl_subprocess_env(),
        text=True,
        capture_output=True,
        timeout=85,
    )
    assert proc_ab.returncode == 0, f"arena_bench failed:\n{proc_ab.stderr}\n{proc_ab.stdout}"
    playoff = json.loads(playoff_p.read_text(encoding="utf-8"))
    validate_playoff_result_json(playoff)

    winner_json = Path(playoff["winner_json"])
    if not winner_json.is_absolute():
        winner_json = FLUID_DIR / winner_json
    assert winner_json.exists(), f"playoff_result.json winner_json does not exist: {winner_json}"

    bundled_html = tmp_path / "bundled_winner.html"
    proc_b = run_build_team(out_html=bundled_html, brain=winner_json, baseline=baseline)
    assert proc_b.returncode == 0, f"build_team.mjs failed:\n{proc_b.stderr}\n{proc_b.stdout}"

    probe = run_playwright_probe(
        bundled_html,
        steps=[{"op": "eval", "expr": "() => globalThis.__TEAM_CORTEX?.arch"}],
    )
    assert probe["page_errors"] == []
    assert probe["results"][0]["value"] == playoff["winner_arch"], (
        f"Bundled HTML arch {probe['results'][0]['value']} != playoff winner_arch {playoff['winner_arch']}"
    )

    out_png = tmp_path / "pipeline_strip.png"
    proc_s = run_team_strip(["--html", str(bundled_html), "--mode", "micro", "--out", str(out_png)], timeout=60)
    assert proc_s.returncode == 0, f"team_strip.py failed:\n{proc_s.stderr}\n{proc_s.stdout}"
    info = inspect_png_image(out_png)
    assert info["width"] >= 1000 and info["std_rgb"] > 5.0
