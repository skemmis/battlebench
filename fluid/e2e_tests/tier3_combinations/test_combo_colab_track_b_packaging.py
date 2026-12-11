"""Tier 3 — Combination T3-8: Colab Cell 4 Track B Win Dry-Run + Real HTML Bundler."""

from __future__ import annotations

from pathlib import Path

import pytest

from fluid.e2e_tests.contracts import (
    COLAB_NOTEBOOK_PATH,
    check_cell4_no_hardcoded_track_a,
    export_v4_brain_json,
    instantiate_v4_brain,
    run_cell4_packaging_dry_run,
    save_v4_checkpoint,
)

pytestmark = [
    pytest.mark.tier3,
    pytest.mark.area("D"),
    pytest.mark.area("F"),
    pytest.mark.area("G"),
    pytest.mark.feature("F14", "F15", "F16", "F21", "F23"),
]


def test_t3_8_colab_cell4_track_b_wins_packages_film_res_v4_html(tmp_path: Path) -> None:
    """T3-8: When synthetic playoff_result.json crowns Track B (film_res_v4), Colab Cell 4 bundles film_res_v4."""
    check_cell4_no_hardcoded_track_a(COLAB_NOTEBOOK_PATH)

    sandbox = tmp_path / "colab_sandbox"
    ba = instantiate_v4_brain("attn_v4")
    bb = instantiate_v4_brain("film_res_v4")
    ckpt_a = save_v4_checkpoint(ba, sandbox / "rl/ckpts/track_a_best.pt", "attn_v4")
    ckpt_b = save_v4_checkpoint(bb, sandbox / "rl/ckpts/track_b_best.pt", "film_res_v4")
    json_a = export_v4_brain_json(ba, sandbox / "trained/track_a_best.json", meta={"track": "A"})
    json_b = export_v4_brain_json(bb, sandbox / "trained/track_b_best.json", meta={"track": "B"})

    playoff_data = {
        "winner_id": "track_b",
        "winner_arch": "film_res_v4",
        "winner_ckpt": str(ckpt_b),
        "winner_json": str(json_b),
        "candidates": [
            {
                "id": "track_a",
                "strict_wr": 0.25,
                "draw_rate": 0.15,
                "w_d_l": [5, 3, 12],
                "gd": -0.7,
                "selection_score": 0.25,
            },
            {
                "id": "track_b",
                "strict_wr": 0.70,
                "draw_rate": 0.15,
                "w_d_l": [14, 3, 3],
                "gd": 1.2,
                "selection_score": 0.70,
            },
        ],
        "head_to_head": {"track_b_vs_track_a": [14, 3, 3]},
        "qa_passed": True,
    }

    res = run_cell4_packaging_dry_run(
        COLAB_NOTEBOOK_PATH,
        sandbox_dir=sandbox,
        playoff_data=playoff_data,
        track_a_json=json_a,
        track_b_json=json_b,
        build_real_html=True,
    )
    assert res["out_html"] is not None and res["out_html"].exists(), (
        "Colab Cell 4 dry-run did not build an output HTML file"
    )
    assert res["embedded_cortex"] is not None, "Could not parse globalThis.__TEAM_CORTEX from built HTML"
    assert res["embedded_cortex"].get("arch") == "film_res_v4", (
        f"Colab Cell 4 failed Track B selection! Embedded arch={res['embedded_cortex'].get('arch')!r}, expected 'film_res_v4'"
    )
