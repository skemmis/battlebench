"""Harness Self-Check & Fault-Injection Suite (--self-test).

Proves the E2E test harness itself is truthful, non-vacuous, and catches real bugs
BEFORE M1-M5 implementation code lands.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fluid.e2e_tests import ALL_FEATURES, FEATURE_AREAS
from fluid.e2e_tests.contracts import (
    ARCHIVE_K_MAX,
    BD_DIM,
    CARGO_BIN,
    COLAB_NOTEBOOK_PATH,
    CORTEX_V4_ACT_DIM,
    CORTEX_V4_HIDDEN,
    CORTEX_V4_OBS_DIM,
    E2E_DIR,
    FLUID_TRAINED_DIR,
    MAX_COMPACT_BRAIN_BYTES,
    PFSP_FLOOR,
    REPO_ROOT,
    SEG_OBS_DIM,
    call_with_signature,
    check_cell4_no_hardcoded_track_a,
    compile_notebook_code_cells,
    export_v4_brain_json,
    get_python_for_rl,
    read_curriculum_stage,
    ref_payoff_entry,
    ref_pfsp_priorities,
    ref_strict_win_rate,
    run_cell4_packaging_dry_run,
    validate_playoff_result_json,
    validate_swimmer_v2_json,
    validate_v4_brain_json,
)
from fluid.e2e_tests.helpers.browser_bridge import (
    create_synthetic_wall_stuck_html,
    inspect_png_image,
    run_node_bridge,
    run_playwright_probe,
)

pytestmark = [pytest.mark.selfcheck]


def test_selfcheck_1_all_runtimes_reachable() -> None:
    """Verify venv torch/numpy, pipx pytest, Node ESM on organisms.js, Playwright+PIL, and cargo are reachable."""
    assert torch.__version__ and np.__version__ and pytest.__version__

    # Node v22 ESM probe against fluid/src/organisms.js & team_sim.js
    ping = run_node_bridge({"action": "ping"})
    assert ping["numOrganisms"] == 19, f"Expected 19 species from organisms.js, got {ping['numOrganisms']}"
    assert "createTeamMatch" in ping["teamSimExports"]
    assert "loadHeadCortex" in ping["cortexExports"]
    assert "loadLocalPolicy" in ping["localnetExports"]

    # Cargo version check
    proc_cargo = subprocess.run([CARGO_BIN, "--version"], text=True, capture_output=True, timeout=15)
    assert proc_cargo.returncode == 0 and "cargo" in proc_cargo.stdout.lower()


def test_selfcheck_2_contract_schema_validators_pass_valid_and_reject_mutants() -> None:
    """Contract validators MUST pass valid § 6.5/§ 6.3 fixtures and REJECT mutated/broken fixtures."""
    # --- V4 Brain JSON ---
    valid_brain = {
        "version": 4,
        "arch": "attn_v4",
        "obs_dim": CORTEX_V4_OBS_DIM,
        "act_dim": CORTEX_V4_ACT_DIM,
        "hidden": CORTEX_V4_HIDDEN,
        "weights": {"w0": [[0.1234, -0.5], [0.0, 1.0]]},
        "meta": {"note": "selfcheck"},
    }
    validate_v4_brain_json(valid_brain, expected_arch="attn_v4", raw_text=json.dumps(valid_brain))

    # Mutant 1: legacy obs_dim=48
    m_obs = dict(valid_brain, obs_dim=48)
    with pytest.raises(AssertionError, match="obs_dim"):
        validate_v4_brain_json(m_obs)

    # Mutant 2: float32 tail noise violating _r4 (with raw_text provided AND raw_text=None)
    m_fp32 = dict(valid_brain, weights={"w0": [0.1234000027179718]})
    with pytest.raises(AssertionError, match="_r4|tail|noise"):
        validate_v4_brain_json(m_fp32, check_r4_precision=True, raw_text=json.dumps(m_fp32))

    # Mutant 2b: tiny float32(0.0001) tail noise caught even with raw_text=None!
    m_fp32_tiny = dict(valid_brain, weights={"w0": [float(np.float32(0.0001))]})
    with pytest.raises(AssertionError, match="_r4|tail|noise|precision"):
        validate_v4_brain_json(m_fp32_tiny, check_r4_precision=True, raw_text=None)

    # Mutant 2c: bloated > 450 KB dict caught even with raw_text=None!
    m_bloat = dict(valid_brain, weights={"w0": [0.1234] * 70_000})
    with pytest.raises(AssertionError, match="bytes|size|exceed"):
        validate_v4_brain_json(m_bloat, max_bytes=MAX_COMPACT_BRAIN_BYTES, raw_text=None)

    # Mutant 2d: non-numeric leaf weights (bool and str) rejected!
    for bad_leaf in ([0.1, True], [0.1, "bad_str"]):
        m_bad_leaf = dict(valid_brain, weights={"w0": bad_leaf})
        with pytest.raises(AssertionError):
            validate_v4_brain_json(m_bad_leaf)

    # --- Playoff Result JSON ---
    valid_playoff = {
        "winner_id": "track_b",
        "winner_arch": "film_res_v4",
        "winner_ckpt": "rl/ckpts/b.pt",
        "winner_json": "trained/b.json",
        "candidates": [
            {"id": "track_a", "strict_wr": 0.10, "draw_rate": 0.85, "w_d_l": [2, 17, 1], "gd": 0.05, "selection_score": 0.10},
            {"id": "track_b", "strict_wr": 0.65, "draw_rate": 0.10, "w_d_l": [13, 2, 5], "gd": 0.90, "selection_score": 0.65},
        ],
        "head_to_head": {"track_b_vs_track_a": [13, 2, 5]},
        "qa_passed": True,
    }
    validate_playoff_result_json(valid_playoff)

    # Mutant 3: legacy 0.5 draw credit bug (2W-17D-1L scored as 0.525 instead of 0.10!)
    m_draw_bug = json.loads(json.dumps(valid_playoff))
    m_draw_bug["candidates"][0]["strict_wr"] = 0.525
    with pytest.raises(AssertionError, match="strict_wr"):
        validate_playoff_result_json(m_draw_bug)

    # Mutant 4: missing winner_arch
    m_no_arch = dict(valid_playoff)
    del m_no_arch["winner_arch"]
    with pytest.raises(AssertionError, match="winner_arch"):
        validate_playoff_result_json(m_no_arch)

    # Mutant 4b: contradictory winner_id (lower strict_wr Track A winning over Track B)
    m_wrong_winner = json.loads(json.dumps(valid_playoff))
    m_wrong_winner["winner_id"] = "track_a"
    m_wrong_winner["winner_arch"] = "attn_v4"
    m_wrong_winner["winner_json"] = "trained/a.json"
    with pytest.raises(AssertionError, match="winner_id|strict_wr|highest|selection"):
        validate_playoff_result_json(m_wrong_winner)

    # Mutant 4c: duplicate candidate IDs
    m_dup = json.loads(json.dumps(valid_playoff))
    m_dup["candidates"][0]["id"] = "track_b"
    with pytest.raises(AssertionError, match="[Dd]uplicate|unique"):
        validate_playoff_result_json(m_dup)

    # Mutant 4d: bool numeric fields in candidates
    m_bool_wr = json.loads(json.dumps(valid_playoff))
    m_bool_wr["candidates"][1]["strict_wr"] = True
    with pytest.raises(AssertionError):
        validate_playoff_result_json(m_bool_wr)
    m_bool_wdl = json.loads(json.dumps(valid_playoff))
    m_bool_wdl["candidates"][1]["w_d_l"] = [True, 0, 0]
    with pytest.raises(AssertionError):
        validate_playoff_result_json(m_bool_wdl)

    # Mutant 4e: zero-game [0, 0, 0] record
    m_zero_games = json.loads(json.dumps(valid_playoff))
    m_zero_games["candidates"][0]["w_d_l"] = [0, 0, 0]
    m_zero_games["candidates"][0]["strict_wr"] = 0.0
    m_zero_games["candidates"][0]["draw_rate"] = 0.0
    with pytest.raises(AssertionError, match="0 games|zero|total|w_d_l"):
        validate_playoff_result_json(m_zero_games)

    # --- Swimmer v2 JSON ---
    valid_sw = {
        "format_version": 2,
        "seg_obs_dim": SEG_OBS_DIM,
        "msg_dim": 2,
        "seg_hidden": 14,
        "w_fc": [[0.1]], "b_fc": [0.0],
        "w_ih": [[0.1]], "b_ih": [0.0],
        "w_hh": [[0.1]], "b_hh": [0.0],
        "w_act": [[0.1]], "b_act": [0.0],
        "w_msg": [[0.1]], "b_msg": [0.0],
    }
    validate_swimmer_v2_json(valid_sw, "Moray")

    # Mutant 5: legacy v1 swimmer missing format_version
    m_v1 = dict(valid_sw)
    del m_v1["format_version"]
    with pytest.raises(AssertionError, match="format_version"):
        validate_swimmer_v2_json(m_v1, "Corsair")

    # Mutant 5b: non-finite format_version and boolean dimensions rejected
    with pytest.raises(AssertionError):
        validate_swimmer_v2_json(dict(valid_sw, format_version=float("inf")), "Moray")
    for bool_field in ("msg_dim", "seg_hidden", "seg_obs_dim"):
        with pytest.raises(AssertionError):
            validate_swimmer_v2_json(dict(valid_sw, **{bool_field: True}), "Moray")


def test_selfcheck_3_strict_win_pfsp_archive_and_anneal_fault_injection() -> None:
    """Reference assertions catch 0.5 draw-credit bug, FIFO archive collapse, and non-zero shaping floor."""
    # 1) Strict WR oracle vs buggy 0.5 draw-credit scorer
    assert ref_strict_win_rate(2, 17, 1) == pytest.approx(0.10)
    assert ref_payoff_entry(2, 17, 1) == pytest.approx(-0.80)
    buggy_wr = (2 + 0.5 * 17) / 20  # 0.525
    assert abs(buggy_wr - ref_strict_win_rate(2, 17, 1)) > 0.40

    # 2) PFSP ratio oracle: P(0.0)/P(1.0) == 51.0
    p = ref_pfsp_priorities([0.0, 1.0])
    assert p[0] / p[1] == pytest.approx((1.0 + PFSP_FLOOR) / PFSP_FLOOR)

    # 3) Non-FIFO diversity archive fault injection: FIFO evicts oldest unique outlier -> caught!
    entries = [("oldest_unique", np.ones(BD_DIM))] + [
        (f"cluster_{i}", np.full(BD_DIM, 0.1 + 1e-4 * i)) for i in range(1, ARCHIVE_K_MAX)
    ]
    new_entry = ("new_diverse", np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0]))

    # Buggy FIFO eviction drops entries[0] ("oldest_unique")
    fifo_after = entries[1:] + [new_entry]
    assert "oldest_unique" not in [e[0] for e in fifo_after]

    # Diversity-preserving eviction drops a member of the tightest nearest-neighbor pair
    pool = entries + [new_entry]
    min_nn = float("inf")
    evict_idx = -1
    for i, (_, bdi) in enumerate(pool):
        nn = min(float(np.linalg.norm(bdi - bdj)) for j, (_, bdj) in enumerate(pool) if j != i)
        if nn < min_nn:
            min_nn = nn
            evict_idx = i
    div_after = [e for i, e in enumerate(pool) if i != evict_idx]
    assert len(div_after) == ARCHIVE_K_MAX
    assert "oldest_unique" in [e[0] for e in div_after]
    assert "new_diverse" in [e[0] for e in div_after]

    # 4) Shaping annealing oracle vs buggy floor=0.10
    good_anneal = lambda frac: max(0.0, 1.0 - frac / 0.40)
    buggy_anneal = lambda frac: max(0.10, 1.0 - frac / 0.40)
    assert good_anneal(0.40) == 0.0
    assert buggy_anneal(0.40) != 0.0


def test_selfcheck_4_colab_cell4_passes_fixed_track_b_and_catches_real_legacy_bug(tmp_path: Path) -> None:
    """Notebook Cell 4 validator PASSES on synthetic fixed Cell 4 (Track B wins) & FAILS on legacy notebook."""
    # (a) Synthetic fixed notebook with dynamic playoff_result.json loading
    fixed_cell4_src = """
import json
with open('playoff_result.json', 'r', encoding='utf-8') as f:
    playoff = json.load(f)
best_ckpt = playoff['winner_ckpt']
best_json = playoff['winner_json']
!node scripts/build_team.mjs --brain {best_json} --out dist/battlebench_2v2_gpu.html
""".strip()
    fixed_nb = {
        "nbformat": 4,
        "nbformat_minor": 4,
        "metadata": {},
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": ["# Fixed Notebook"]},
            {"cell_type": "code", "metadata": {}, "source": [fixed_cell4_src]},
        ],
    }
    compile_notebook_code_cells(fixed_nb)
    check_cell4_no_hardcoded_track_a(fixed_nb)

    sb = tmp_path / "fixed_sb"
    sb.mkdir()
    track_b_json = sb / "track_b.json"
    track_b_json.write_text(
        json.dumps(
            {
                "version": 4,
                "arch": "film_res_v4",
                "obs_dim": 76,
                "act_dim": 11,
                "hidden": 96,
                "weights": {"w": [0.1]},
                "meta": {},
            }
        ),
        encoding="utf-8",
    )
    playoff_data = {
        "winner_id": "track_b",
        "winner_arch": "film_res_v4",
        "winner_ckpt": str(sb / "track_b.pt"),
        "winner_json": str(track_b_json),
        "candidates": [
            {"id": "track_a", "strict_wr": 0.2, "draw_rate": 0.1, "w_d_l": [4, 2, 14], "gd": -0.5, "selection_score": 0.2},
            {"id": "track_b", "strict_wr": 0.7, "draw_rate": 0.1, "w_d_l": [14, 2, 4], "gd": 0.9, "selection_score": 0.7},
        ],
        "head_to_head": {},
        "qa_passed": True,
    }
    res = run_cell4_packaging_dry_run(fixed_nb, sandbox_dir=sb, playoff_data=playoff_data, build_real_html=False)
    assert res["embedded_cortex"] is not None and res["embedded_cortex"]["arch"] == "film_res_v4"

    # (b) Negative check: missing playoff_result.json on fixed Cell 4 MUST raise
    with pytest.raises(FileNotFoundError):
        run_cell4_packaging_dry_run(fixed_nb, sandbox_dir=tmp_path / "missing_sb", playoff_data=None, build_real_html=False)

    # (c) Real repo bug detection: current pre-M5 legacy notebook MUST fail check_cell4_no_hardcoded_track_a
    # (Skip this sub-check ONLY if M5 has already landed and fixed the real notebook with playoff_result.json!)
    real_txt = COLAB_NOTEBOOK_PATH.read_text(encoding="utf-8")
    if "gpu_2v2_attn_best.json" in real_txt and "playoff_result.json" not in real_txt:
        with pytest.raises(AssertionError):
            check_cell4_no_hardcoded_track_a(COLAB_NOTEBOOK_PATH)

    # (d) AST comment-only bypass rejected!
    comment_only_nb = {
        "nbformat": 4, "nbformat_minor": 4, "metadata": {},
        "cells": [{"cell_type": "code", "metadata": {}, "source": [
            "# TODO: read playoff_result.json winner_json\n"
            "best_json = TRACK_A_JSON\n"
            "!node scripts/build_team.mjs --brain {best_json} --out dist/fluid_team.html\n"
        ]}],
    }
    with pytest.raises(AssertionError):
        check_cell4_no_hardcoded_track_a(comment_only_nb)

    # (e) Post-read Track A overwrite rejected!
    overwrite_nb = {
        "nbformat": 4, "nbformat_minor": 4, "metadata": {},
        "cells": [{"cell_type": "code", "metadata": {}, "source": [
            "import json\n"
            "with open('playoff_result.json', 'r', encoding='utf-8') as f:\n"
            "    playoff = json.load(f)\n"
            "best_json = playoff['winner_json']\n"
            "best_json = 'trained/track_a_attn_v4.json'\n"
            "!node scripts/build_team.mjs --brain {best_json} --out dist/fluid_team.html\n"
        ]}],
    }
    with pytest.raises(AssertionError):
        check_cell4_no_hardcoded_track_a(overwrite_nb)

    # (f) Legitimate if TRACK == 'both' / elif TRACK == 'attn_v4' branching allowed!
    branched_nb = {
        "nbformat": 4, "nbformat_minor": 4, "metadata": {},
        "cells": [{"cell_type": "code", "metadata": {}, "source": [
            "import json\n"
            "if TRACK == 'both':\n"
            "    with open('playoff_result.json', 'r', encoding='utf-8') as f:\n"
            "        playoff = json.load(f)\n"
            "    best_json = playoff['winner_json']\n"
            "elif TRACK == 'attn_v4':\n"
            "    best_json = TRACK_A_JSON\n"
            "else:\n"
            "    best_json = TRACK_B_JSON\n"
            "!node scripts/build_team.mjs --brain {best_json} --out dist/battlebench_2v2_gpu.html\n"
        ]}],
    }
    check_cell4_no_hardcoded_track_a(branched_nb)
    res_br = run_cell4_packaging_dry_run(
        branched_nb, sandbox_dir=tmp_path / "branched_sb", playoff_data=playoff_data, build_real_html=False
    )
    assert res_br["embedded_cortex"] is not None and res_br["embedded_cortex"]["arch"] == "film_res_v4"

    # (g) Valid Cell 4 using Python subprocess.run succeeds in sandbox dry-run!
    subproc_nb = {
        "nbformat": 4, "nbformat_minor": 4, "metadata": {},
        "cells": [{"cell_type": "code", "metadata": {}, "source": [
            "import json, subprocess\n"
            "with open('playoff_result.json', 'r', encoding='utf-8') as f:\n"
            "    playoff = json.load(f)\n"
            "best_json = playoff['winner_json']\n"
            "subprocess.run(['node', 'scripts/build_team.mjs', '--brain', best_json, '--out', 'dist/battlebench_2v2_gpu.html'], check=True)\n"
        ]}],
    }
    check_cell4_no_hardcoded_track_a(subproc_nb)
    res_sub = run_cell4_packaging_dry_run(
        subproc_nb, sandbox_dir=tmp_path / "subproc_sb", playoff_data=playoff_data, build_real_html=False
    )
    assert res_sub["embedded_cortex"] is not None and res_sub["embedded_cortex"]["arch"] == "film_res_v4"

    # (h) Valid Cell 4 using IPython $var shell expansion succeeds in sandbox dry-run!
    dollar_nb = {
        "nbformat": 4, "nbformat_minor": 4, "metadata": {},
        "cells": [{"cell_type": "code", "metadata": {}, "source": [
            "import json\n"
            "with open('playoff_result.json', 'r', encoding='utf-8') as f:\n"
            "    playoff = json.load(f)\n"
            "best_json = playoff['winner_json']\n"
            '!node scripts/build_team.mjs --brain "$best_json" --out dist/battlebench_2v2_gpu.html\n'
        ]}],
    }
    check_cell4_no_hardcoded_track_a(dollar_nb)
    res_dol = run_cell4_packaging_dry_run(
        dollar_nb, sandbox_dir=tmp_path / "dollar_sb", playoff_data=playoff_data, build_real_html=False
    )
    assert res_dol["embedded_cortex"] is not None and res_dol["embedded_cortex"]["arch"] == "film_res_v4"

    # (i) Constant-falsy dead-branch `if False:` / `if 0:` reading playoff_result.json MUST be rejected statically!
    for dead_cond in ("False", "0"):
        dead_branch_nb = {
            "nbformat": 4, "nbformat_minor": 4, "metadata": {},
            "cells": [{"cell_type": "code", "metadata": {}, "source": [
                "import json\n"
                f"if {dead_cond}:\n"
                "    with open('playoff_result.json', 'r', encoding='utf-8') as f:\n"
                "        playoff = json.load(f)\n"
                "    best_json = playoff['winner_json']\n"
                "else:\n"
                "    best_json = 'trained/track_a_best.json'\n"
                "!node scripts/build_team.mjs --brain {best_json} --out dist/battlebench_2v2_gpu.html\n"
            ]}],
        }
        with pytest.raises(AssertionError):
            check_cell4_no_hardcoded_track_a(dead_branch_nb)

    # (j) f-string with literal --brain and dynamic --out {best_json} MUST be rejected statically,
    #     while valid quoted f-string --brain "{best_json}" is accepted!
    fstr_confused_nb = {
        "nbformat": 4, "nbformat_minor": 4, "metadata": {},
        "cells": [{"cell_type": "code", "metadata": {}, "source": [
            "import json, os\n"
            "with open('playoff_result.json', 'r', encoding='utf-8') as f:\n"
            "    playoff = json.load(f)\n"
            "best_json = playoff['winner_json']\n"
            'os.system(f"node scripts/build_team.mjs --brain trained/track_a_best.json --out {best_json}.html")\n'
        ]}],
    }
    with pytest.raises(AssertionError):
        check_cell4_no_hardcoded_track_a(fstr_confused_nb)

    fstr_valid_nb = {
        "nbformat": 4, "nbformat_minor": 4, "metadata": {},
        "cells": [{"cell_type": "code", "metadata": {}, "source": [
            "import json, os\n"
            "with open('playoff_result.json', 'r', encoding='utf-8') as f:\n"
            "    playoff = json.load(f)\n"
            "best_json = playoff['winner_json']\n"
            'os.system(f\'node scripts/build_team.mjs --brain "{best_json}" --out dist/battlebench_2v2_gpu.html\')\n'
        ]}],
    }
    check_cell4_no_hardcoded_track_a(fstr_valid_nb)


def test_selfcheck_5_browser_bridge_and_synthetic_wall_stuck_fixture(tmp_path: Path) -> None:
    """Live headless Chromium probe + PIL pixel inspection work cleanly on synthetic wall-stuck fixture."""
    html_p = create_synthetic_wall_stuck_html(
        tmp_path / "selfcheck_stuck.html", stuck_frac=0.95, include_red_box=True
    )
    shot_p = tmp_path / "selfcheck_canvas.png"
    probe = run_playwright_probe(
        html_p,
        steps=[
            {"op": "restart", "size": 2, "preset": "champ_vs_spec", "seed": 7},
            {"op": "step_ticks", "ticks": 30},
            {"op": "get_state"},
            {"op": "canvas_check", "save_png": str(shot_p)},
        ],
    )
    assert probe["page_errors"] == [] and probe["console_errors"] == []
    st = probe["results"][2]["state"]
    assert st["wall_stuck_b"] == pytest.approx(0.95)
    assert st["t"] >= 0.45
    cv = probe["results"][3]
    assert cv["width"] == 1280 and cv["height"] == 720 and cv["red_pixels"] >= 100
    pil_info = inspect_png_image(shot_p)
    assert pil_info["width"] == 1280 and pil_info["red_highlight_pixels"] >= 100


def test_selfcheck_6_static_zero_skip_and_100pct_coverage_audit() -> None:
    """Audit all Tier 1-4 files for ZERO skip/xfail markers AND verify --list passes 100% F1..F25 coverage."""
    tier_dirs = ("tier1_features", "tier2_boundaries", "tier3_combinations", "tier4_scenarios")
    forbidden_calls = {"skip", "xfail", "skipif", "SkipTest"}

    scanned_files = 0
    for td in tier_dirs:
        for py_file in sorted((E2E_DIR / td).glob("test_*.py")):
            scanned_files += 1
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr in forbidden_calls:
                    raise AssertionError(
                        f"Forbidden skip/xfail attribute '{node.attr}' found in {py_file}:{node.lineno}"
                    )
                if isinstance(node, ast.Name) and node.id == "SkipTest":
                    raise AssertionError(
                        f"Forbidden SkipTest found in {py_file}:{node.lineno}"
                    )
    assert scanned_files >= 20, f"Expected >= 20 Tier 1-4 test files, scanned {scanned_files}"

    # Run `run_e2e --list` and verify exit code 0 (proves 100% F1..F25 covered & >=5 T1 / >=5 T2 per Area A..G)
    proc = subprocess.run(
        [get_python_for_rl(), "-m", "fluid.e2e_tests.run_e2e", "--list"],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        timeout=45,
    )
    assert proc.returncode == 0, (
        f"run_e2e --list coverage audit FAILED (rc={proc.returncode}):\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "[AUDIT PASSED]" in proc.stdout
    for feat in ALL_FEATURES:
        assert feat in proc.stdout
    for area in FEATURE_AREAS:
        assert f"{area} " in proc.stdout


def test_selfcheck_7_export_call_signature_and_read_curriculum_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify call_with_signature, export_v4_brain_json across 4 signatures, and strict read_curriculum_stage."""
    # 1) call_with_signature excludes positionally bound params & falls back cleanly on single required positional arg
    assert call_with_signature(lambda a, b=None: (a, b), "pos_a", a="dup_a", b="ok_b") == ("pos_a", "ok_b")
    assert call_with_signature(lambda p: p * 2.0, stage3_frac=0.25) == pytest.approx(0.5)

    # 2) export_v4_brain_json works across all 4 canonical M3 signatures with ZERO TypeError
    dummy_mod = types.ModuleType("brains_v4")

    def _mod_export(brain, path, meta=None):
        Path(path).write_text(json.dumps({"via": "module_fn", "meta": meta or {}}), encoding="utf-8")

    dummy_mod.export_brain_v4_json = _mod_export  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "brains_v4", dummy_mod)

    class BrainPath:
        def export_json(self, path, meta=None):
            Path(path).write_text(json.dumps({"via": "method_path", "meta": meta or {}}), encoding="utf-8")

    class BrainOutPath:
        def export_json(self, out_path, meta=None):
            Path(out_path).write_text(json.dumps({"via": "method_out_path", "meta": meta or {}}), encoding="utf-8")

    class BrainModuleFn:
        pass

    class BrainReturnDict:
        def export_json(self, meta=None):
            assert isinstance(meta, dict), f"out_path collided into meta: {meta!r}"
            return {"via": "return_dict", "meta": meta}

    for idx, (inst, exp_via) in enumerate(
        (
            (BrainPath(), "method_path"),
            (BrainOutPath(), "method_out_path"),
            (BrainModuleFn(), "module_fn"),
            (BrainReturnDict(), "return_dict"),
        )
    ):
        out_p = export_v4_brain_json(inst, tmp_path / f"exp_{idx}.json", meta={"k": idx})
        payload = json.loads(out_p.read_text(encoding="utf-8"))
        assert payload["via"] == exp_via and payload["meta"] == {"k": idx}

    # 3) read_curriculum_stage extracts explicit non-bool int stage and rejects missing/bool values
    assert read_curriculum_stage(SimpleNamespace(stage=2)) == 2
    assert read_curriculum_stage(SimpleNamespace(current_stage=2)) == 2
    assert read_curriculum_stage(SimpleNamespace(), 2) == 2
    assert read_curriculum_stage(SimpleNamespace(), {"stage": 3}) == 3
    for bad_ctrl, bad_ret in (
        (SimpleNamespace(), None),
        (SimpleNamespace(), True),
        (SimpleNamespace(stage=True), None),
        (SimpleNamespace(current_stage="2"), None),
    ):
        with pytest.raises(AssertionError):
            read_curriculum_stage(bad_ctrl, bad_ret)


def test_selfcheck_8_localnet_rollout_real_moray() -> None:
    """Verify node_bridge.mjs localnet_rollout reads topo.M and returns exact (T, nMotors) finite outputs."""
    moray_v1 = FLUID_TRAINED_DIR / "Moray_s1.json"
    assert moray_v1.exists(), f"Missing baseline swimmer fixture: {moray_v1}"
    probe0 = run_node_bridge(
        {
            "action": "localnet_rollout",
            "speciesId": 16,
            "weightsPath": str(moray_v1),
            "segObsSeq": [[0.0] * (28 * SEG_OBS_DIM)],
        }
    )
    n_motors = int(probe0["nMotors"])
    assert n_motors == 24, f"Expected Moray M == 24 motors from buildTopologyJS, got {n_motors}"

    rng = np.random.default_rng(1801)
    seq = rng.uniform(-0.5, 0.5, size=(10, n_motors * SEG_OBS_DIM)).astype(np.float32)
    res = run_node_bridge(
        {
            "action": "localnet_rollout",
            "speciesId": 16,
            "weightsPath": str(moray_v1),
            "segObsSeq": seq.tolist(),
        }
    )
    arr = np.asarray(res["outputs"], dtype=np.float32)
    assert arr.shape == (10, n_motors), f"Expected localnet outputs shape (10, {n_motors}), got {arr.shape}"
    assert np.all(np.isfinite(arr)), "localnet_rollout returned non-finite motor outputs"


def test_selfcheck_9_run_e2e_cli_filtered_collection_and_list_audit_honesty(tmp_path: Path) -> None:
    """Verify run_e2e.py reports accurate collected=0 on -k mismatch, strips mid-command --, and marks filtered --list honestly."""
    py = get_python_for_rl()

    # 1) -k mismatch -> rc=5 and JSON report collected == 0
    empty_rep = tmp_path / "empty_report.json"
    proc_empty = subprocess.run(
        [py, "-m", "fluid.e2e_tests.run_e2e", "--tier", "1", "-k", "nonexistent_xyz", "--json-report", str(empty_rep)],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        timeout=45,
    )
    assert proc_empty.returncode == 5, f"Expected rc=5 on empty -k filter, got {proc_empty.returncode}:\n{proc_empty.stderr}"
    rep = json.loads(empty_rep.read_text(encoding="utf-8"))
    assert rep["collected"] == 0 and rep["exit_code"] == 5, f"Inaccurate empty JSON report: {rep}"

    # 2) Filtered --list MUST print [FILTERED LIST] and NEVER [AUDIT PASSED]
    proc_filt = subprocess.run(
        [py, "-m", "fluid.e2e_tests.run_e2e", "--list", "--area", "A", "--feature", "F25"],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        timeout=45,
    )
    assert proc_filt.returncode == 0, f"Filtered --list failed (rc={proc_filt.returncode}):\n{proc_filt.stderr}"
    assert "[AUDIT PASSED]" not in proc_filt.stdout, (
        f"Filtered --list falsely printed [AUDIT PASSED]:\n{proc_filt.stdout}"
    )
    assert "[FILTERED LIST]" in proc_filt.stdout, (
        f"Filtered --list missing [FILTERED LIST] marker:\n{proc_filt.stdout}"
    )

    # 3) Mid-command '--' is stripped cleanly (returns rc=5 for 0 tests, NOT pytest usage error rc=4)
    proc_dash = subprocess.run(
        [py, "-m", "fluid.e2e_tests.run_e2e", "--tier", "1", "--area", "A", "-k", "nonexistent_xyz", "--", "-q"],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        timeout=45,
    )
    assert proc_dash.returncode == 5, (
        f"Mid-command '--' caused unexpected rc={proc_dash.returncode} (expected 5):\n{proc_dash.stderr}\n{proc_dash.stdout}"
    )
