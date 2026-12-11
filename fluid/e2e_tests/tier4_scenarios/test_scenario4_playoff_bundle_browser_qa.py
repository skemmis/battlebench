"""Tier 4 — Scenario 4: Track A vs Track B Playoff -> HTML Bundle -> Playwright Browser & Visual QA."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from fluid.e2e_tests.contracts import (
    FLUID_DIR,
    FLUID_RL_DIR,
    FLUID_TRAINED_DIR,
    JS_FRAME_BUDGET_MS,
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
    run_node_bridge,
    run_playwright_probe,
    run_team_strip,
)

pytestmark = [
    pytest.mark.tier4,
    pytest.mark.area("B"),
    pytest.mark.area("D"),
    pytest.mark.area("F"),
    pytest.mark.area("G"),
    pytest.mark.feature("F9", "F13", "F14", "F15", "F16", "F18", "F21", "F22"),
]


def test_scenario4_playoff_bundle_browser_60fps_kickoff_and_qa_strip(tmp_path: Path) -> None:
    """Scenario 4: A/B Playoff -> build_team.mjs -> Playwright 60fps + kickoff + DRAW — BOTH LOSE + team_strip."""
    ab_script = require_file(FLUID_RL_DIR / "arena_bench.py", "M4 F21 arena_bench")
    baseline = require_file(FLUID_TRAINED_DIR / "baseline_v2_cortex.json", "Legacy v2 baseline")
    swimmers = {
        "Moray": str(require_file(FLUID_TRAINED_DIR / "Moray_s1_v2.json", "M2 Moray")),
        "Corsair": str(require_file(FLUID_TRAINED_DIR / "Corsair_s1_v2.json", "M2 Corsair")),
        "Trident": str(require_file(FLUID_TRAINED_DIR / "Trident_s1_v2.json", "M2 Trident")),
    }

    ba = instantiate_v4_brain("attn_v4")
    bb = instantiate_v4_brain("film_res_v4")
    ckpt_a = save_v4_checkpoint(ba, tmp_path / "playoff_a.pt", "attn_v4")
    ckpt_b = save_v4_checkpoint(bb, tmp_path / "playoff_b.pt", "film_res_v4")
    export_v4_brain_json(ba, tmp_path / "playoff_a.json")
    export_v4_brain_json(bb, tmp_path / "playoff_b.json")
    playoff_p = tmp_path / "playoff_result.json"

    # 1) Run 4-game playoff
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
            "4",
            "--seed-base",
            "9100",
            "--out-json",
            str(playoff_p),
        ],
        cwd=str(FLUID_DIR),
        env=get_rl_subprocess_env(),
        text=True,
        capture_output=True,
        timeout=90,
    )
    assert proc_ab.returncode == 0, f"Playoff failed:\n{proc_ab.stderr}\n{proc_ab.stdout}"
    playoff = json.loads(playoff_p.read_text(encoding="utf-8"))
    validate_playoff_result_json(playoff)

    winner_json = Path(playoff["winner_json"])
    if not winner_json.is_absolute():
        winner_json = FLUID_DIR / winner_json
    assert winner_json.exists(), f"Missing winner_json: {winner_json}"

    # 2) Verify < 5.0 ms/frame pure JS compute budget for winner
    bench = run_node_bridge(
        {
            "action": "bench_60fps",
            "brainPath": str(winner_json),
            "swimmerPaths": swimmers,
            "warmupFrames": 20,
            "benchFrames": 180,
        }
    )
    assert float(bench["meanMs"]) < JS_FRAME_BUDGET_MS, (
        f"Playoff winner JS compute {bench['meanMs']:.2f} ms/frame >= {JS_FRAME_BUDGET_MS} ms"
    )

    # 3) Bundle standalone HTML
    out_html = tmp_path / "playoff_winner.html"
    proc_b = run_build_team(out_html=out_html, brain=winner_json, baseline=baseline)
    assert proc_b.returncode == 0, f"build_team.mjs failed:\n{proc_b.stderr}\n{proc_b.stdout}"

    # 4) Headless Playwright browser verification
    probe = run_playwright_probe(
        out_html,
        steps=[
            {"op": "restart", "size": 2, "preset": "champ_vs_spec", "seed": 9101},
            {"op": "get_state"},
            {"op": "step_ticks", "ticks": 180},
            {"op": "get_state"},
            {"op": "canvas_check"},
            {
                "op": "eval",
                "expr": """() => ({
                    cortex: globalThis.__TEAM_CORTEX ? {version: globalThis.__TEAM_CORTEX.version, arch: globalThis.__TEAM_CORTEX.arch} : null,
                    hasDrawBannerString: document.documentElement.innerHTML.includes('DRAW — BOTH LOSE') || document.documentElement.innerHTML.includes('DRAW - BOTH LOSE')
                })""",
            },
        ],
        timeout=55,
    )
    assert probe["page_errors"] == [], f"Playwright page errors: {probe['page_errors']}"
    assert probe["console_errors"] == [], f"Playwright console errors: {probe['console_errors']}"
    assert probe["results"][5]["value"]["cortex"] == {"version": 4, "arch": playoff["winner_arch"]}
    assert probe["results"][5]["value"]["hasDrawBannerString"] is True
    assert float(probe["results"][2]["ms_per_tick"]) < 16.67, (
        f"Browser tick time {probe['results'][2]['ms_per_tick']:.2f} ms >= 16.67 ms (60 FPS)"
    )
    assert probe["results"][4]["std"] > 5.0

    # 5) Visual QA strip harness
    strip_png = tmp_path / "scenario4_strip.png"
    proc_s = run_team_strip(["--html", str(out_html), "--mode", "micro", "--out", str(strip_png)], timeout=60)
    assert proc_s.returncode == 0, f"team_strip.py failed:\n{proc_s.stderr}\n{proc_s.stdout}"
    info = inspect_png_image(strip_png)
    assert info["width"] >= 1000 and info["std_rgb"] > 5.0
