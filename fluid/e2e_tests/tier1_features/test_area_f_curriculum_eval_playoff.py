"""Tier 1 — Area F: 3-Stage Curriculum Trainer, Eval Suite & Playoff (F20, F21)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from fluid.e2e_tests.contracts import (
    FLUID_DIR,
    FLUID_RL_DIR,
    call_with_signature,
    collect_dict_keys,
    export_v4_brain_json,
    get_python_for_rl,
    get_rl_subprocess_env,
    instantiate_v4_brain,
    read_curriculum_stage,
    require_attr,
    require_file,
    require_module,
    save_v4_checkpoint,
    validate_playoff_result_json,
    validate_v4_brain_json,
)

pytestmark = [pytest.mark.tier1, pytest.mark.area("F")]


@pytest.mark.feature("F20")
def test_f20_trainer_cli_defaults_and_help() -> None:
    """T1-F1: train_team_v4.py --help exposes --arch, --resume, and PROJECT.md defaults (0.996/256/64)."""
    script = require_file(FLUID_RL_DIR / "train_team_v4.py", "M4 F20 3-stage curriculum trainer")
    proc = subprocess.run(
        [get_python_for_rl(), str(script), "--help"],
        cwd=str(FLUID_DIR),
        env=get_rl_subprocess_env(),
        text=True,
        capture_output=True,
        timeout=20,
    )
    assert proc.returncode == 0, f"train_team_v4.py --help failed (rc={proc.returncode}):\n{proc.stderr}"
    txt = proc.stdout
    for required_flag in ("--arch", "--resume"):
        assert required_flag in txt, f"train_team_v4.py --help missing {required_flag}:\n{txt}"
    assert "attn_v4" in txt and "film_res_v4" in txt, (
        f"train_team_v4.py --help must document both attn_v4 and film_res_v4:\n{txt}"
    )

    mod = require_module("train_team_v4", "M4 F20 trainer module")
    # Inspect parser or module defaults if exposed
    if hasattr(mod, "build_arg_parser"):
        defaults = vars(mod.build_arg_parser().parse_args([]))
        if "gamma" in defaults:
            assert abs(float(defaults["gamma"]) - 0.996) < 1e-5
        if "horizon" in defaults:
            assert int(defaults["horizon"]) == 256
        if "seq_len" in defaults:
            assert int(defaults["seq_len"]) == 64


@pytest.mark.feature("F20")
def test_f20_curriculum_stage_progression_happy_path() -> None:
    """T1-F2: Objective promotion gates advance Stage 1 (1v0) -> Stage 2 (1v1) -> Stage 3 (2v2)."""
    mod = require_module("train_team_v4", "M4 F20 curriculum gate logic")
    gate_obj = require_attr(
        mod,
        ("CurriculumController", "CurriculumGate", "check_stage_promotion", "should_promote_stage"),
        "M4 F20 curriculum gate",
    )

    if isinstance(gate_obj, type):
        ctrl = call_with_signature(gate_obj, stage=1)
        assert read_curriculum_stage(ctrl) == 1, (
            f"CurriculumController(stage=1) initialized to stage {read_curriculum_stage(ctrl)}"
        )
        eval_fn = require_attr(ctrl, ("update", "check_promotion", "step", "evaluate"), "CurriculumController update")
        s1_res = call_with_signature(
            eval_fn,
            stage=1,
            score_rate=0.95,
            strict_wr=0.95,
            drill_rate=0.95,
            wall_stuck=0.02,
            metrics={"score_rate": 0.95, "strict_wr": 0.95, "wall_stuck": 0.02},
        )
        cur_stage = read_curriculum_stage(ctrl, s1_res)
        assert cur_stage == 2, f"Stage 1 passing metrics failed to promote to Stage 2 (got {cur_stage})"
        s2_res = call_with_signature(
            eval_fn,
            stage=2,
            score_rate=0.90,
            strict_wr=0.90,
            wall_stuck=0.02,
            metrics={"strict_wr": 0.90, "wall_stuck": 0.02},
        )
        cur_stage2 = read_curriculum_stage(ctrl, s2_res)
        assert cur_stage2 == 3, f"Stage 2 passing metrics failed to promote to Stage 3 (got {cur_stage2})"
    else:
        p1 = call_with_signature(gate_obj, stage=1, metric=0.95, strict_wr=0.95, score_rate=0.95, wall_stuck=0.02)
        p2 = call_with_signature(gate_obj, stage=2, metric=0.90, strict_wr=0.90, score_rate=0.90, wall_stuck=0.02)
        assert bool(p1) is True, "Stage 1 promotion gate returned False on strong passing metric"
        assert bool(p2) is True, "Stage 2 promotion gate returned False on strong passing metric"


@pytest.mark.feature("F20")
def test_f20_shaping_annealing_monotone_to_zero() -> None:
    """T1-F3: Shaping weight anneals monotonically downward and reaches exact 0.0 by 40% Stage 3."""
    mod = require_module("train_team_v4", "M4 F20 shaping annealer")
    fn = require_attr(
        mod,
        ("compute_shaping_weight", "shaping_weight_for_stage3", "anneal_shaping_weight"),
        "M4 F20 shaping annealing schedule",
    )
    fracs = [0.0, 0.1, 0.2, 0.3, 0.4, 0.7, 1.0]
    vals = [float(call_with_signature(fn, p, stage3_frac=p, progress=p, frac=p)) for p in fracs]
    assert vals[0] > 0.0, f"shaping_w at 0% Stage 3 must be > 0, got {vals[0]}"
    for i in range(len(vals) - 1):
        assert vals[i] >= vals[i + 1] - 1e-9, f"shaping_w not monotone decreasing: {list(zip(fracs, vals))}"
    for p, v in zip(fracs, vals):
        if p >= 0.4:
            assert v == 0.0, f"shaping_w at stage3_frac={p} must be exact 0.0, got {v}"


@pytest.mark.feature("F20")
def test_f20_checkpoint_save_resume_and_telemetry(tmp_path: Path) -> None:
    """T1-F4: Compact 2-update CPU smoke run saves checkpoint + _r4 JSON and resumes cleanly."""
    script = require_file(FLUID_RL_DIR / "train_team_v4.py", "M4 F20 trainer CLI")
    ckpt_p = tmp_path / "smoke_v4.pt"
    out_json = tmp_path / "smoke_v4.json"
    py = get_python_for_rl()
    env = get_rl_subprocess_env()

    cmd1 = [
        py,
        str(script),
        "--arch",
        "film_res_v4",
        "--envs",
        "2",
        "--horizon",
        "32",
        "--seq-len",
        "16",
        "--updates",
        "2",
        "--ckpt",
        str(ckpt_p),
        "--out",
        str(out_json),
        "--seed",
        "6001",
    ]
    p1 = subprocess.run(cmd1, cwd=str(FLUID_DIR), env=env, text=True, capture_output=True, timeout=75)
    assert p1.returncode == 0, f"train_team_v4.py initial smoke failed:\nstdout:\n{p1.stdout}\nstderr:\n{p1.stderr}"
    assert ckpt_p.exists(), f"Checkpoint not written to {ckpt_p}"
    assert out_json.exists(), f"Exported _r4 JSON not written to {out_json}"
    raw_txt = out_json.read_text(encoding="utf-8")
    validate_v4_brain_json(json.loads(raw_txt), expected_arch="film_res_v4", raw_text=raw_txt)

    # Resume for 1 additional update
    cmd2 = [
        py,
        str(script),
        "--arch",
        "film_res_v4",
        "--envs",
        "2",
        "--horizon",
        "32",
        "--seq-len",
        "16",
        "--updates",
        "3",
        "--resume",
        str(ckpt_p),
        "--ckpt",
        str(ckpt_p),
        "--out",
        str(out_json),
        "--seed",
        "6001",
    ]
    p2 = subprocess.run(cmd2, cwd=str(FLUID_DIR), env=env, text=True, capture_output=True, timeout=75)
    assert p2.returncode == 0, f"train_team_v4.py --resume failed:\nstdout:\n{p2.stdout}\nstderr:\n{p2.stderr}"
    assert "nan" not in (p2.stdout + p2.stderr).lower(), "NaN reported during resumed training"


@pytest.mark.feature("F21")
def test_f21_eval_suite_4_tier_structured_output(tmp_path: Path) -> None:
    """T1-F5: eval_suite.py produces structured 4-tier strict-win metrics including light correlation."""
    script = require_file(FLUID_RL_DIR / "eval_suite.py", "M4 F21 4-tier eval suite")
    brain = instantiate_v4_brain("film_res_v4")
    ckpt_p = save_v4_checkpoint(brain, tmp_path / "eval_smoke.pt", "film_res_v4")
    out_json = tmp_path / "eval_report.json"

    proc = subprocess.run(
        [
            get_python_for_rl(),
            str(script),
            "--ckpt",
            str(ckpt_p),
            "--games",
            "2",
            "--out-json",
            str(out_json),
        ],
        cwd=str(FLUID_DIR),
        env=get_rl_subprocess_env(),
        text=True,
        capture_output=True,
        timeout=85,
    )
    assert proc.returncode == 0, (
        f"eval_suite.py failed (rc={proc.returncode}):\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert out_json.exists(), f"eval_suite.py did not emit {out_json}"
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert isinstance(rep, dict), "eval_suite.py output must be a JSON object"
    all_keys = collect_dict_keys(rep)
    for label, aliases in (
        ("tier1", ("tier1", "tier_1", "t1")),
        ("tier2", ("tier2", "tier_2", "t2")),
        ("tier3", ("tier3", "tier_3", "t3")),
    ):
        assert any(
            k in aliases or any(k.startswith(a + "_") for a in aliases)
            for k in all_keys
        ), f"eval_suite.py report missing structured section key for '{label}': keys={sorted(all_keys)}"
    assert any("strict_wr" in k for k in all_keys), (
        f"eval_suite.py report missing 'strict_wr' metric key: keys={sorted(all_keys)}"
    )
    assert any("light" in k for k in all_keys), (
        f"eval_suite.py Tier 3 must report full-field light correlation metric key (F21): keys={sorted(all_keys)}"
    )


@pytest.mark.feature("F21")
def test_f21_arena_bench_playoff_json_schema(tmp_path: Path) -> None:
    """T1-F6: arena_bench.py --out-json playoff_result.json conforms strictly to PROJECT.md § 6.5."""
    script = require_file(FLUID_RL_DIR / "arena_bench.py", "M4 F21 playoff benchmark")
    brain_a = instantiate_v4_brain("attn_v4")
    brain_b = instantiate_v4_brain("film_res_v4")
    ckpt_a = save_v4_checkpoint(brain_a, tmp_path / "track_a.pt", "attn_v4")
    ckpt_b = save_v4_checkpoint(brain_b, tmp_path / "track_b.pt", "film_res_v4")
    export_v4_brain_json(brain_a, tmp_path / "track_a.json")
    export_v4_brain_json(brain_b, tmp_path / "track_b.json")
    playoff_p = tmp_path / "playoff_result.json"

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
            "2",
            "--seed-base",
            "9000",
            "--out-json",
            str(playoff_p),
        ],
        cwd=str(FLUID_DIR),
        env=get_rl_subprocess_env(),
        text=True,
        capture_output=True,
        timeout=85,
    )
    assert proc.returncode == 0, (
        f"arena_bench.py failed (rc={proc.returncode}):\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert playoff_p.exists(), f"arena_bench.py did not write {playoff_p}"
    data = json.loads(playoff_p.read_text(encoding="utf-8"))
    validate_playoff_result_json(data)
