"""Tier 4 — Scenario 5: Colab Notebook Dry-Run (Track B & Track A Wins + Negative) + Guide + Pilot Artifacts."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from fluid.e2e_tests.contracts import (
    COLAB_NOTEBOOK_PATH,
    FLUID_DIST_DIR,
    FLUID_DOCS_QA_DIR,
    FLUID_TRAINED_DIR,
    MAX_COMPACT_BRAIN_BYTES,
    REWORK_GUIDE_PATH,
    check_cell4_no_hardcoded_track_a,
    compile_notebook_code_cells,
    export_v4_brain_json,
    instantiate_v4_brain,
    require_file,
    run_cell4_packaging_dry_run,
    save_v4_checkpoint,
    validate_v4_brain_json,
)
from fluid.e2e_tests.helpers.browser_bridge import inspect_png_image

pytestmark = [
    pytest.mark.tier4,
    pytest.mark.area("G"),
    pytest.mark.feature("F22", "F23", "F24", "F25"),
]


def test_scenario5_colab_dry_run_guide_and_shipped_pilot_e2e(tmp_path: Path) -> None:
    """Scenario 5: Full Colab AST + Cell 4 Track B/A/Negative dry-runs + Guide + Shipped Pilot & QA artifacts."""
    # 1) Compile all Colab code cells & assert zero hardcoded Track A
    compile_notebook_code_cells(COLAB_NOTEBOOK_PATH)
    check_cell4_no_hardcoded_track_a(COLAB_NOTEBOOK_PATH)

    # 2) Isolated Cell 4 dry-runs: Track B wins, Track A wins, and Corrupt/Missing rejection
    ba = instantiate_v4_brain("attn_v4")
    bb = instantiate_v4_brain("film_res_v4")

    for winner_label, winner_arch in (("track_b", "film_res_v4"), ("track_a", "attn_v4")):
        sb = tmp_path / f"run_{winner_label}"
        ca = save_v4_checkpoint(ba, sb / "rl/ckpts/a.pt", "attn_v4")
        cb = save_v4_checkpoint(bb, sb / "rl/ckpts/b.pt", "film_res_v4")
        ja = export_v4_brain_json(ba, sb / "trained/a.json")
        jb = export_v4_brain_json(bb, sb / "trained/b.json")
        if winner_label == "track_b":
            cands = [
                {"id": "track_a", "strict_wr": 0.4, "draw_rate": 0.1, "w_d_l": [8, 2, 10], "gd": 0.0, "selection_score": 0.4},
                {"id": "track_b", "strict_wr": 0.6, "draw_rate": 0.1, "w_d_l": [12, 2, 6], "gd": 0.5, "selection_score": 0.6},
            ]
        else:
            cands = [
                {"id": "track_a", "strict_wr": 0.6, "draw_rate": 0.1, "w_d_l": [12, 2, 6], "gd": 0.5, "selection_score": 0.6},
                {"id": "track_b", "strict_wr": 0.4, "draw_rate": 0.1, "w_d_l": [8, 2, 10], "gd": 0.0, "selection_score": 0.4},
            ]
        playoff = {
            "winner_id": winner_label,
            "winner_arch": winner_arch,
            "winner_ckpt": str(cb if winner_label == "track_b" else ca),
            "winner_json": str(jb if winner_label == "track_b" else ja),
            "candidates": cands,
            "head_to_head": {},
            "qa_passed": True,
        }
        res = run_cell4_packaging_dry_run(
            COLAB_NOTEBOOK_PATH,
            sandbox_dir=sb,
            playoff_data=playoff,
            track_a_json=ja,
            track_b_json=jb,
            build_real_html=True,
        )
        assert res["out_html"] is not None and res["out_html"].exists()
        assert res["embedded_cortex"] is not None and res["embedded_cortex"].get("arch") == winner_arch, (
            f"Run {winner_label}: expected embedded arch {winner_arch}, got {res['embedded_cortex']}"
        )

    # Negative run: missing playoff_result.json must raise explicitly referencing playoff_result.json
    with pytest.raises((FileNotFoundError, OSError, RuntimeError)) as exc_missing:
        run_cell4_packaging_dry_run(
            COLAB_NOTEBOOK_PATH,
            sandbox_dir=tmp_path / "run_missing_neg",
            playoff_data=None,
            build_real_html=False,
        )
    msg_missing = str(exc_missing.value).lower()
    assert "playoff_result.json" in msg_missing, (
        f"Missing playoff_result.json error must reference 'playoff_result.json', got: {exc_missing.value!r}"
    )
    assert "gpu_2v2_attn_best.json" not in msg_missing, (
        f"Legacy hardcoded Track A error masked missing playoff_result.json: {exc_missing.value!r}"
    )

    # 3) Guide completeness & zero placeholders
    guide = require_file(REWORK_GUIDE_PATH, "M5 F24 guide").read_text(encoding="utf-8")
    assert len(guide) >= 3000
    for bad_tok in ("TODO", "TBD", "FIXME", "XXX"):
        assert re.search(rf"\b{bad_tok}\b", guide) is None

    # 4) Shipped pilot artifacts, standalone HTML, and QA PNGs
    pilots = sorted(FLUID_TRAINED_DIR.glob("pilot_*.json"))
    assert len(pilots) >= 1, "Missing fluid/trained/pilot_*.json"
    raw = pilots[0].read_text(encoding="utf-8")
    validate_v4_brain_json(json.loads(raw), check_r4_precision=True, max_bytes=MAX_COMPACT_BRAIN_BYTES, raw_text=raw)

    html_p = require_file(FLUID_DIST_DIR / "fluid_team.html", "Shipped HTML arena")
    assert html_p.stat().st_size > 50_000
    assert FLUID_DOCS_QA_DIR.exists()
    pngs = sorted(FLUID_DOCS_QA_DIR.glob("*.png"))
    for kw in ("drill", "micro", "full"):
        hits = [p for p in pngs if kw in p.name.lower()]
        assert hits, f"Missing '{kw}' PNG strip in {FLUID_DOCS_QA_DIR}"
        info = inspect_png_image(hits[0])
        assert info["width"] >= 1000 and info["std_rgb"] > 5.0
