"""Tier 1 — Area G: Visual QA Harness, Colab Notebook, Guide & Pilot Artifacts (F22, F23, F24, F25)."""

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
    load_notebook_dict,
    require_file,
    validate_v4_brain_json,
)
from fluid.e2e_tests.helpers.browser_bridge import (
    inspect_png_image,
    run_playwright_probe,
    run_team_strip,
)

pytestmark = [pytest.mark.tier1, pytest.mark.area("G")]


@pytest.mark.feature("F22")
def test_f22_team_strip_default_full_45s_renders_valid_png(tmp_path: Path) -> None:
    """T1-G1: team_strip.py default full-45s mode with --assert-qa renders non-blank 4x4 PNG."""
    html_p = require_file(FLUID_DIST_DIR / "fluid_team.html", "Bundled HTML arena for QA strip")
    out_png = tmp_path / "full_45s_strip.png"
    proc = run_team_strip(
        ["--html", str(html_p), "--out", str(out_png), "--assert-qa"],
        timeout=75,
    )
    assert proc.returncode == 0, (
        f"team_strip.py --assert-qa failed (rc={proc.returncode}):\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert out_png.exists(), f"team_strip.py did not create {out_png}"
    info = inspect_png_image(out_png)
    assert info["width"] >= 1200 and info["height"] >= 700, f"Unexpected QA strip size: {info}"
    assert all(s > 5.0 for s in info["tile_stds_4x4"]), (
        f"Blank/flat tile detected in 16-frame strip: tile_stds={info['tile_stds_4x4']}"
    )


@pytest.mark.feature("F22")
def test_f22_team_strip_micro_and_drill_modes(tmp_path: Path) -> None:
    """T1-G2: team_strip.py supports --mode micro and --mode drill producing valid distinct PNGs."""
    html_p = require_file(FLUID_DIST_DIR / "fluid_team.html", "Bundled HTML arena")
    micro_png = tmp_path / "micro_strip.png"
    drill_png = tmp_path / "drill_strip.png"

    p_micro = run_team_strip(["--html", str(html_p), "--mode", "micro", "--out", str(micro_png)], timeout=60)
    assert p_micro.returncode == 0, f"team_strip.py --mode micro failed:\n{p_micro.stderr}\n{p_micro.stdout}"
    p_drill = run_team_strip(["--html", str(html_p), "--mode", "drill", "--out", str(drill_png)], timeout=60)
    assert p_drill.returncode == 0, f"team_strip.py --mode drill failed:\n{p_drill.stderr}\n{p_drill.stdout}"

    info_m = inspect_png_image(micro_png)
    info_d = inspect_png_image(drill_png)
    assert info_m["width"] >= 1000 and info_m["std_rgb"] > 5.0
    assert info_d["width"] >= 1000 and info_d["std_rgb"] > 5.0
    assert micro_png.read_bytes() != drill_png.read_bytes(), "micro and drill strips are byte-identical!"


@pytest.mark.feature("F23")
def test_f23_colab_notebook_structure_and_features() -> None:
    """T1-G3: Colab notebook has valid nbformat 4, rayon core_team build, presets, Drive backup & dynamic Cell 4."""
    nb = load_notebook_dict(COLAB_NOTEBOOK_PATH)
    compile_notebook_code_cells(nb)
    check_cell4_no_hardcoded_track_a(nb)

    all_text = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    low = all_text.lower()
    assert "core_team" in low and "cargo build --release" in low, "Notebook missing core_team release build"
    assert "train_team_v4.py" in all_text, "Notebook must train via train_team_v4.py (not legacy train_team_v3.py)"
    assert "attn_v4" in all_text and "film_res_v4" in all_text, "Notebook must expose Track A (attn_v4) & Track B (film_res_v4)"
    assert ("quick" in low and "overnight" in low), "Notebook must provide Quick and Overnight run presets"
    assert "drive" in low and "save_to_drive" in low, "Notebook must provide optional Google Drive backup"
    md_cells = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "markdown"]
    assert len(md_cells) >= 1 and sum(len(m) for m in md_cells) >= 300, (
        "Notebook must include beginner-friendly markdown instructions"
    )


@pytest.mark.feature("F24")
def test_f24_training_rework_guide_complete() -> None:
    """T1-G4: fluid/TRAINING_REWORK_GUIDE.md covers all 5 mandated theory, debate & Colab topics."""
    guide_p = require_file(REWORK_GUIDE_PATH, "M5 F24 theory, debate & user guide")
    txt = guide_p.read_text(encoding="utf-8")
    low = txt.lower()
    assert len(txt) >= 3000, f"TRAINING_REWORK_GUIDE.md too short ({len(txt)} chars < 3000)"

    required_topics = {
        "root_causes": ("root cause", "wall", "forward", "polarity"),
        "architecture_debate": ("attn_v4", "film_res_v4", "residual"),
        "draws_as_loss": ("draw", "loss", "-10"),
        "anti_local_maxima": ("pfsp", "exploiter", "archive", "scenario"),
        "colab_instructions": ("colab", "l4", "a100"),
    }
    for topic, keywords in required_topics.items():
        matched = [kw for kw in keywords if kw in low]
        assert len(matched) >= 2, (
            f"TRAINING_REWORK_GUIDE.md missing coverage for '{topic}' (matched only {matched} of {keywords})"
        )


@pytest.mark.feature("F25")
def test_f25_pilot_brain_html_and_qa_strips_present_and_valid() -> None:
    """T1-G5: Shipped pilot_*.json, standalone dist/fluid_team.html, and docs/qa/{drill,micro,full} PNGs exist & pass checks."""
    pilots = sorted(FLUID_TRAINED_DIR.glob("pilot_*.json"))
    assert len(pilots) >= 1, (
        f"No pilot brain JSON matching fluid/trained/pilot_*.json found (M5 F25)"
    )
    for p in pilots:
        raw = p.read_text(encoding="utf-8")
        validate_v4_brain_json(json.loads(raw), check_r4_precision=True, max_bytes=MAX_COMPACT_BRAIN_BYTES, raw_text=raw)

    html_p = require_file(FLUID_DIST_DIR / "fluid_team.html", "M5 F25 bundled fluid_team.html")
    html_txt = html_p.read_text(encoding="utf-8")
    assert not re.search(r"<(script|link)[^>]+https?://", html_txt, flags=re.IGNORECASE), (
        "Shipped fluid_team.html must have zero external CDN dependencies"
    )
    assert '"version":4' in html_txt.replace(" ", "") or '"obs_dim":76' in html_txt.replace(" ", ""), (
        "Shipped fluid_team.html does not embed a v4 brain (obs_dim=76)"
    )

    assert FLUID_DOCS_QA_DIR.exists(), f"Missing QA strip output directory: {FLUID_DOCS_QA_DIR}"
    pngs = sorted(FLUID_DOCS_QA_DIR.glob("*.png"))
    names_low = [p.name.lower() for p in pngs]
    for mode_kw in ("drill", "micro", "full"):
        matched = [p for p, n in zip(pngs, names_low) if mode_kw in n]
        assert matched, f"Missing '{mode_kw}' QA strip PNG in {FLUID_DOCS_QA_DIR} (found {names_low})"
        info = inspect_png_image(matched[0])
        assert info["width"] >= 1000 and info["std_rgb"] > 5.0, f"Invalid QA strip {matched[0]}: {info}"


@pytest.mark.feature("F25")
def test_f25_shipped_html_boots_cleanly_with_v4_pilot_in_chromium() -> None:
    """T1-G6: Shipped fluid/dist/fluid_team.html runs 60 ticks in headless Chromium with 0 errors & non-blank canvas."""
    html_p = require_file(FLUID_DIST_DIR / "fluid_team.html", "M5 F25 shipped fluid_team.html")
    probe = run_playwright_probe(
        html_p,
        steps=[
            {"op": "restart", "size": 2, "preset": "champ_vs_spec", "seed": 2026},
            {"op": "step_ticks", "ticks": 60},
            {"op": "get_state"},
            {"op": "canvas_check"},
            {"op": "eval", "expr": "() => globalThis.__TEAM_CORTEX ? {version: globalThis.__TEAM_CORTEX.version, arch: globalThis.__TEAM_CORTEX.arch} : null"},
        ],
    )
    assert probe["page_errors"] == [], f"Shipped HTML page errors: {probe['page_errors']}"
    assert probe["console_errors"] == [], f"Shipped HTML console errors: {probe['console_errors']}"
    st = probe["results"][2]["state"]
    assert float(st["t"]) >= 0.9, f"Simulation timer did not advance over 60 ticks: t={st['t']}"
    cv = probe["results"][3]
    assert cv["width"] >= 800 and cv["height"] >= 450 and cv["std"] > 5.0, f"Canvas render check failed: {cv}"
    cortex_meta = probe["results"][4]["value"]
    assert cortex_meta is not None and cortex_meta.get("version") == 4, (
        f"Shipped fluid_team.html must embed version=4 pilot brain, got {cortex_meta}"
    )
