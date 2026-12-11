"""Tier 2 — Area G Boundaries: Visual QA Negative Gates, Colab AST/Cell 4 & Guide Integrity (F22, F23, F24, F25)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from fluid.e2e_tests.contracts import (
    COLAB_NOTEBOOK_PATH,
    REWORK_GUIDE_PATH,
    check_cell4_no_hardcoded_track_a,
    compile_notebook_code_cells,
    require_file,
    run_cell4_packaging_dry_run,
)
from fluid.e2e_tests.helpers.browser_bridge import (
    create_synthetic_wall_stuck_html,
    inspect_png_image,
    run_team_strip,
)

pytestmark = [pytest.mark.tier2, pytest.mark.area("G")]


_FORBIDDEN_CLI_CRASH_TOKENS = (
    "unrecognized arguments",
    "traceback",
    "syntaxerror",
    "importerror",
    "modulenotfounderror",
    "invalid literal for int()",
)


@pytest.mark.feature("F22")
def test_f22_team_strip_assert_qa_fails_on_wall_stuck_html(tmp_path: Path) -> None:
    """T2-G1: Anti-rubber-stamp — team_strip.py --assert-qa MUST exit non-zero on synthetic wall-stuck HTML."""
    # Neutral filenames so filename tokens never collide with QA diagnostic checks
    bad_html = create_synthetic_wall_stuck_html(tmp_path / "arena_fixture.html", stuck_frac=0.95)
    out_png = tmp_path / "strip_out.png"
    proc = run_team_strip(
        ["--html", str(bad_html), "--out", str(out_png), "--assert-qa"],
        timeout=60,
    )
    assert proc.returncode != 0, (
        "Anti-rubber-stamp FAILURE: team_strip.py --assert-qa exited 0 on a 95% wall-stuck HTML match!"
    )
    combined = (proc.stdout + "\n" + proc.stderr).lower()
    for bad_err in _FORBIDDEN_CLI_CRASH_TOKENS:
        assert bad_err not in combined, (
            f"team_strip.py --assert-qa failed due to CLI/runtime error ({bad_err!r}) instead of QA gate:\n{combined}"
        )
    # Never match bare 'qa' (collides with '--assert-qa' in argparse messages)
    assert any(
        tok in combined
        for tok in (
            "wall_stuck",
            "wall-stuck",
            "wall stuck",
            "stuck",
            "qa failed",
            "qa gate",
            "qa check",
            "assert-qa failed",
            "movement",
            "degenerate",
        )
    ), f"team_strip.py --assert-qa failed without a clear QA-gate diagnostic:\n{combined}"


@pytest.mark.feature("F22")
def test_f22_team_strip_assert_qa_fails_on_missing_html(tmp_path: Path) -> None:
    """T2-G2: team_strip.py --assert-qa exits non-zero with missing-file diagnostic on missing HTML."""
    missing_html = tmp_path / "absent_fixture.html"
    out_png = tmp_path / "strip_out.png"
    proc = run_team_strip(
        ["--html", str(missing_html), "--out", str(out_png), "--assert-qa"],
        timeout=30,
    )
    assert proc.returncode != 0, "team_strip.py exited 0 despite nonexistent HTML file!"
    assert not out_png.exists(), "team_strip.py should not produce a PNG for a missing HTML file"
    combined = (proc.stdout + "\n" + proc.stderr).lower()
    for bad_err in _FORBIDDEN_CLI_CRASH_TOKENS:
        assert bad_err not in combined, (
            f"team_strip.py rejected CLI flags / crashed ({bad_err!r}) instead of checking missing HTML:\n{combined}"
        )
    assert any(tok in combined for tok in ("not found", "missing", "does not exist", "no such file", "filenotfound")), (
        f"team_strip.py failed without a readable missing-HTML diagnostic:\n{combined}"
    )


@pytest.mark.feature("F22")
def test_f22_team_strip_draws_red_highlight_on_wall_stuck_agent(tmp_path: Path) -> None:
    """T2-G3: team_strip.py draws detectable red highlight overlay pixels on wall-stuck agents."""
    stuck_html = create_synthetic_wall_stuck_html(
        tmp_path / "wall_stuck_highlight.html", stuck_frac=0.95, include_red_box=False
    )
    out_png = tmp_path / "wall_stuck_highlight.png"
    proc = run_team_strip(
        ["--html", str(stuck_html), "--out", str(out_png)],
        timeout=60,
    )
    assert proc.returncode == 0, (
        f"team_strip.py (without --assert-qa) failed to render wall-stuck strip:\n{proc.stderr}\n{proc.stdout}"
    )
    assert out_png.exists(), f"Expected rendered strip at {out_png}"
    info = inspect_png_image(out_png)
    assert info["red_highlight_pixels"] >= 50, (
        f"Expected red highlight box overlay on wall-stuck agent (>= 50 red pixels), got {info['red_highlight_pixels']}"
    )


@pytest.mark.feature("F23")
def test_f23_colab_notebook_all_code_cells_compile_ast_parse() -> None:
    """T2-G4: 100% of code cells in fluid/colab_2v2_gpu_trainer.ipynb compile cleanly with ast.parse."""
    code_cells = compile_notebook_code_cells(COLAB_NOTEBOOK_PATH)
    assert len(code_cells) >= 4, f"Expected >= 4 code cells in Colab notebook, found {len(code_cells)}"


@pytest.mark.feature("F23")
def test_f23_colab_cell4_zero_hardcoded_track_a_override(tmp_path: Path) -> None:
    """T2-G5: Colab Cell 4 passes AST no-Track-A check AND dynamically packages Track B when Track B wins."""
    check_cell4_no_hardcoded_track_a(COLAB_NOTEBOOK_PATH)

    sb = tmp_path / "t2_g5_track_b_sb"
    (sb / "trained").mkdir(parents=True, exist_ok=True)
    track_a_json = sb / "trained" / "track_a_best.json"
    track_b_json = sb / "trained" / "track_b_best.json"
    base_body = {"version": 4, "obs_dim": 76, "act_dim": 11, "hidden": 96, "weights": {"w0": [0.1]}, "meta": {}}
    track_a_json.write_text(json.dumps({**base_body, "arch": "attn_v4"}), encoding="utf-8")
    track_b_json.write_text(json.dumps({**base_body, "arch": "film_res_v4"}), encoding="utf-8")

    playoff_data = {
        "winner_id": "track_b",
        "winner_arch": "film_res_v4",
        "winner_ckpt": str(sb / "rl/ckpts/track_b_best.pt"),
        "winner_json": str(track_b_json),
        "candidates": [
            {"id": "track_a", "strict_wr": 0.25, "draw_rate": 0.15, "w_d_l": [5, 3, 12], "gd": -0.5, "selection_score": 0.25},
            {"id": "track_b", "strict_wr": 0.70, "draw_rate": 0.15, "w_d_l": [14, 3, 3], "gd": 1.1, "selection_score": 0.70},
        ],
        "head_to_head": {"track_b_vs_track_a": [14, 3, 3]},
        "qa_passed": True,
    }
    res = run_cell4_packaging_dry_run(
        COLAB_NOTEBOOK_PATH,
        sandbox_dir=sb,
        playoff_data=playoff_data,
        track_a_json=track_a_json,
        track_b_json=track_b_json,
        build_real_html=False,
    )
    assert res["out_html"] is not None and res["out_html"].exists(), (
        "Colab Cell 4 dynamic Track B dry-run did not produce output HTML"
    )
    assert res["embedded_cortex"] is not None and res["embedded_cortex"].get("arch") == "film_res_v4", (
        f"Colab Cell 4 hardcoded Track A override detected! Embedded: {res['embedded_cortex']}"
    )


@pytest.mark.feature("F24", "F25")
def test_f24_guide_no_placeholders_and_valid_markdown() -> None:
    """T2-G6: fluid/TRAINING_REWORK_GUIDE.md has zero TODO/TBD/FIXME/XXX placeholders & balanced code fences."""
    guide_p = require_file(REWORK_GUIDE_PATH, "M5 F24 guide")
    txt = guide_p.read_text(encoding="utf-8")
    for bad_tok in ("TODO", "TBD", "FIXME", "XXX"):
        assert re.search(rf"\b{bad_tok}\b", txt) is None, (
            f"Placeholder token {bad_tok!r} left in {REWORK_GUIDE_PATH}"
        )
    fences = re.findall(r"^```", txt, flags=re.MULTILINE)
    assert len(fences) % 2 == 0, f"Unbalanced markdown code fences ({len(fences)}) in {REWORK_GUIDE_PATH}"
