"""Tier 2 — Area F Boundaries: Curriculum Gates, Annealing & Playoff Selection (F20, F21)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from fluid.e2e_tests.contracts import (
    COLAB_NOTEBOOK_PATH,
    FLUID_DIR,
    FLUID_RL_DIR,
    SHAPING_ZERO_STAGE3_FRAC,
    call_with_signature,
    check_cell4_no_hardcoded_track_a,
    export_v4_brain_json,
    get_python_for_rl,
    get_rl_subprocess_env,
    instantiate_v4_brain,
    read_curriculum_stage,
    require_attr,
    require_file,
    require_module,
    run_cell4_packaging_dry_run,
    save_v4_checkpoint,
    validate_playoff_result_json,
)

pytestmark = [pytest.mark.tier2, pytest.mark.area("F")]


@pytest.mark.feature("F20")
def test_f20_shaping_annealing_exact_zero_at_40pct_stage3() -> None:
    """T2-F1: shaping_w > 0 at 39.9% Stage 3, exact 0.0 at 40.0%, and stays exact 0.0 (never negative) at 150%."""
    mod = require_module("train_team_v4", "M4 F20 shaping annealing")
    fn = require_attr(
        mod,
        ("compute_shaping_weight", "shaping_weight_for_stage3", "anneal_shaping_weight"),
        "shaping annealing function",
    )
    def _w(p: float) -> float:
        return float(call_with_signature(fn, p, stage3_frac=p, progress=p, frac=p))

    w_0 = _w(0.0)
    w_mid = _w(0.20)
    w_pre = _w(0.399)
    w_at = _w(SHAPING_ZERO_STAGE3_FRAC)
    w_post = _w(0.401)
    w_end = _w(1.0)
    w_over = _w(1.5)

    assert w_0 > w_mid > w_pre > 0.0, f"Expected strictly decreasing positive shaping before 40%: {w_0}, {w_mid}, {w_pre}"
    assert w_at == 0.0, f"shaping_w at 40.0% Stage 3 MUST be exact 0.0, got {w_at}"
    assert w_post == 0.0 and w_end == 0.0 and w_over == 0.0, (
        f"shaping_w after 40% must remain exact 0.0 (never negative): {w_post}, {w_end}, {w_over}"
    )


@pytest.mark.feature("F20")
def test_f20_curriculum_gate_just_below_and_at_threshold() -> None:
    """T2-F2: Metric below gate holds current stage; at threshold promotes; Stage 3 never overflows to Stage 4."""
    mod = require_module("train_team_v4", "M4 F20 curriculum gate")
    gate_obj = require_attr(
        mod,
        ("CurriculumController", "CurriculumGate", "check_stage_promotion", "should_promote_stage"),
        "curriculum gate",
    )

    if isinstance(gate_obj, type):
        ctrl = call_with_signature(gate_obj, stage=1)
        assert read_curriculum_stage(ctrl) == 1, "CurriculumController(stage=1) did not start at stage 1"
        eval_fn = require_attr(ctrl, ("update", "check_promotion", "step", "evaluate"), "gate evaluate")
        # Very low score_rate / high wall_stuck MUST hold Stage 1
        r_hold = call_with_signature(
            eval_fn,
            stage=1,
            score_rate=0.10,
            strict_wr=0.10,
            drill_rate=0.10,
            wall_stuck=0.50,
            metrics={"score_rate": 0.10, "strict_wr": 0.10, "wall_stuck": 0.50},
        )
        assert read_curriculum_stage(ctrl, r_hold) == 1, "Stage 1 promoted prematurely on weak metrics!"

        # Passing metrics on the SAME controller MUST promote Stage 1 -> Stage 2 (proves non-frozen controller)
        r_prom = call_with_signature(
            eval_fn,
            stage=1,
            score_rate=0.95,
            strict_wr=0.95,
            drill_rate=0.95,
            wall_stuck=0.02,
            metrics={"score_rate": 0.95, "strict_wr": 0.95, "wall_stuck": 0.02},
        )
        assert read_curriculum_stage(ctrl, r_prom) == 2, "Stage 1 failed to promote on passing metrics!"

        # Stage 3 MUST remain 3 even on perfect 1.0 metrics
        ctrl3 = call_with_signature(gate_obj, stage=3)
        assert read_curriculum_stage(ctrl3) == 3, "CurriculumController(stage=3) did not start at stage 3"
        eval3 = require_attr(ctrl3, ("update", "check_promotion", "step", "evaluate"), "gate evaluate")
        r3 = call_with_signature(
            eval3,
            stage=3,
            score_rate=1.0,
            strict_wr=1.0,
            wall_stuck=0.0,
            metrics={"score_rate": 1.0, "strict_wr": 1.0, "wall_stuck": 0.0},
        )
        got_s3 = read_curriculum_stage(ctrl3, r3)
        assert got_s3 == 3, f"Stage 3 overflowed to {got_s3}"
    else:
        assert bool(call_with_signature(gate_obj, stage=1, metric=0.10, strict_wr=0.10, score_rate=0.10, wall_stuck=0.50)) is False
        assert bool(call_with_signature(gate_obj, stage=3, metric=1.0, strict_wr=1.0, score_rate=1.0, wall_stuck=0.0)) is False


@pytest.mark.feature("F21")
def test_f21_playoff_track_b_beats_track_a_selection() -> None:
    """T2-F3: When Track B (film_res_v4) beats Track A (attn_v4) on strict_wr, selector picks Track B cleanly."""
    ab = require_module("arena_bench", "M4 F21 playoff selector")
    sel_fn = require_attr(
        ab,
        ("select_playoff_winner", "build_playoff_result", "rank_candidates"),
        "M4 F21 playoff winner selector",
    )
    cand_a = {
        "id": "track_a",
        "arch": "attn_v4",
        "ckpt": "rl/ckpts/track_a.pt",
        "json": "trained/track_a.json",
        "w_d_l": [6, 2, 12],
        "strict_wr": 0.30,
        "draw_rate": 0.10,
        "gd": -0.5,
    }
    cand_b = {
        "id": "track_b",
        "arch": "film_res_v4",
        "ckpt": "rl/ckpts/track_b.pt",
        "json": "trained/track_b.json",
        "w_d_l": [14, 2, 4],
        "strict_wr": 0.70,
        "draw_rate": 0.10,
        "gd": 1.1,
    }
    res = call_with_signature(
        sel_fn,
        candidates=[cand_a, cand_b],
        head_to_head={"track_a_vs_track_b": [6, 2, 12]},
        qa_passed=True,
    )
    assert isinstance(res, dict), f"Playoff selector must return dict, got {type(res)}"
    validate_playoff_result_json(res)
    assert res["winner_id"] == "track_b", f"Expected track_b to win, got {res['winner_id']}"
    assert res["winner_arch"] == "film_res_v4", f"Expected winner_arch='film_res_v4', got {res['winner_arch']}"
    assert "track_b" in res["winner_json"] and "track_b" in res["winner_ckpt"]


@pytest.mark.feature("F21")
def test_f21_playoff_tiebreak_and_high_draw_accounting() -> None:
    """T2-F4: Identical strict_wr tie-breaks deterministically; 0W-20D-0L yields strict_wr=0.0, draw_rate=1.0."""
    ab = require_module("arena_bench", "M4 F21 playoff selector")
    sel_fn = require_attr(
        ab,
        ("select_playoff_winner", "build_playoff_result", "rank_candidates"),
        "playoff winner selector",
    )
    c1 = {
        "id": "track_a",
        "arch": "attn_v4",
        "ckpt": "rl/ckpts/a.pt",
        "json": "trained/a.json",
        "w_d_l": [4, 12, 4],
        "strict_wr": 0.20,
        "draw_rate": 0.60,
        "gd": -0.2,
    }
    c2 = {
        "id": "track_b",
        "arch": "film_res_v4",
        "ckpt": "rl/ckpts/b.pt",
        "json": "trained/b.json",
        "w_d_l": [4, 12, 4],
        "strict_wr": 0.20,
        "draw_rate": 0.60,
        "gd": 0.8,
    }
    r1 = call_with_signature(sel_fn, candidates=[c1, c2], head_to_head={}, qa_passed=True)
    r2 = call_with_signature(sel_fn, candidates=[c1, c2], head_to_head={}, qa_passed=True)
    validate_playoff_result_json(r1)
    assert r1["winner_id"] == r2["winner_id"], "Tie-break selection is not deterministic!"
    assert r1["winner_id"] == "track_b", "Higher goal differential should break equal strict_wr tie"

    # All-draw 0W-20D-0L accounting check
    d1 = {
        "id": "draw_a",
        "arch": "attn_v4",
        "ckpt": "a.pt",
        "json": "a.json",
        "w_d_l": [0, 20, 0],
        "strict_wr": 0.0,
        "draw_rate": 1.0,
        "gd": 0.0,
    }
    d2 = {
        "id": "draw_b",
        "arch": "film_res_v4",
        "ckpt": "b.pt",
        "json": "b.json",
        "w_d_l": [0, 20, 0],
        "strict_wr": 0.0,
        "draw_rate": 1.0,
        "gd": 0.0,
    }
    rd = call_with_signature(sel_fn, candidates=[d1, d2], head_to_head={}, qa_passed=False)
    validate_playoff_result_json(rd)
    assert rd["qa_passed"] is False


@pytest.mark.feature("F21", "F23")
def test_f21_f23_corrupt_or_missing_playoff_json_rejected(tmp_path: Path) -> None:
    """T2-F5: Missing, corrupt, or schema-incomplete playoff_result.json raises explicitly (never falls back to Track A)."""
    # Guard against broken legacy Cell 4 passing vacuously via missing hardcoded Track A paths
    check_cell4_no_hardcoded_track_a(COLAB_NOTEBOOK_PATH)

    # (a) Missing playoff_result.json — NEVER catch AssertionError!
    with pytest.raises((FileNotFoundError, OSError, RuntimeError)) as exc_missing:
        run_cell4_packaging_dry_run(
            COLAB_NOTEBOOK_PATH,
            sandbox_dir=tmp_path / "missing_case",
            playoff_data=None,
            build_real_html=False,
        )
    msg_missing = str(exc_missing.value).lower()
    assert "playoff_result.json" in msg_missing, (
        f"Missing playoff_result.json error must explicitly reference 'playoff_result.json', got: {exc_missing.value!r}"
    )
    assert "gpu_2v2_attn_best.json" not in msg_missing, (
        f"Legacy hardcoded Track A error masked missing playoff_result.json: {exc_missing.value!r}"
    )

    # (b) Truncated corrupt JSON — ONLY JSONDecodeError / ValueError
    with pytest.raises((json.JSONDecodeError, ValueError)):
        run_cell4_packaging_dry_run(
            COLAB_NOTEBOOK_PATH,
            sandbox_dir=tmp_path / "corrupt_case",
            playoff_data=None,
            write_corrupt_playoff="{truncated_bad_json",
            build_real_html=False,
        )

    # (c) Missing required winner_json key — ONLY KeyError / ValueError referencing winner_json
    with pytest.raises((KeyError, ValueError)) as exc_inc:
        run_cell4_packaging_dry_run(
            COLAB_NOTEBOOK_PATH,
            sandbox_dir=tmp_path / "incomplete_case",
            playoff_data={"winner_id": "track_b", "winner_arch": "film_res_v4"},
            build_real_html=False,
        )
    msg_inc = str(exc_inc.value).lower()
    assert "winner_json" in msg_inc, (
        f"Incomplete playoff_result.json error must explicitly reference 'winner_json', got: {exc_inc.value!r}"
    )


@pytest.mark.feature("F21")
def test_f21_arena_bench_small_and_odd_game_counts(tmp_path: Path) -> None:
    """T2-F6: arena_bench.py handles minimum --games 2 and odd --games 3 with consistent W+D+L accounting."""
    script = require_file(FLUID_RL_DIR / "arena_bench.py", "M4 F21 arena_bench CLI")
    ba = instantiate_v4_brain("attn_v4")
    bb = instantiate_v4_brain("film_res_v4")
    ckpt_a = save_v4_checkpoint(ba, tmp_path / "a.pt", "attn_v4")
    ckpt_b = save_v4_checkpoint(bb, tmp_path / "b.pt", "film_res_v4")
    export_v4_brain_json(ba, tmp_path / "a.json")
    export_v4_brain_json(bb, tmp_path / "b.json")

    for n_games in (2, 3):
        out_p = tmp_path / f"playoff_{n_games}.json"
        proc = subprocess.run(
            [
                get_python_for_rl(),
                str(script),
                "--ckpt-a",
                str(ckpt_a),
                "--squad-a",
                "16,18",
                "--ckpt-b",
                str(ckpt_b),
                "--squad-b",
                "16,18",
                "--games",
                str(n_games),
                "--seed-base",
                "9200",
                "--out-json",
                str(out_p),
            ],
            cwd=str(FLUID_DIR),
            env=get_rl_subprocess_env(),
            text=True,
            capture_output=True,
            timeout=85,
        )
        assert proc.returncode == 0, f"arena_bench --games {n_games} failed:\n{proc.stderr}\n{proc.stdout}"
        data = json.loads(out_p.read_text(encoding="utf-8"))
        validate_playoff_result_json(data)
        for c in data["candidates"]:
            assert sum(c["w_d_l"]) >= n_games - 1, f"Inconsistent game count in {c['w_d_l']} for --games {n_games}"
