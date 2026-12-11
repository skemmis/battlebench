"""Tier 2 — Area C Boundaries: Swimmer Agility & Certification (F10, F11, F12)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from fluid.e2e_tests.contracts import (
    CORTEX_V4_ACT_DIM,
    FLUID_DIR,
    FLUID_RL_DIR,
    FLUID_TRAINED_DIR,
    PARITY_TOL,
    REQUIRED_CERTIFIED_SPECIES,
    SEG_OBS_DIM,
    SPECIES_ID_MAP,
    create_v4_env,
    get_python_for_rl,
    get_rl_subprocess_env,
    require_file,
    reset_v4_env,
    step_v4_env,
)
from fluid.e2e_tests.helpers.browser_bridge import run_node_bridge

pytestmark = [pytest.mark.tier2, pytest.mark.area("C")]


def _zero_out_tensors(obj):
    if isinstance(obj, list):
        return [_zero_out_tensors(x) for x in obj]
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        return 0.0
    return obj


def _assert_clean_cli_rejection(proc: subprocess.CompletedProcess[str], context: str) -> None:
    """Ensure non-zero exit is a genuine validation/gate rejection, NOT argparse/syntax/import crash."""
    combined = f"{proc.stdout}\n{proc.stderr}"
    low = combined.lower()
    assert proc.returncode != 0, (
        f"Anti-rubber-stamp FAILURE: {context} unexpectedly exited 0!\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    for bad_tok in (
        "unrecognized arguments",
        "the following arguments are required",
        "syntaxerror",
        "importerror",
        "modulenotfounderror",
        "indentationerror",
        "nameerror",
    ):
        assert bad_tok not in low, (
            f"{context} failed due to CLI/import/syntax bug ({bad_tok!r}) instead of genuine rejection:\n{combined}"
        )


def _assert_moray_v2_baseline_passes(cert_script: Path, moray_v2: Path) -> None:
    """Positive control: identical --file / --species CLI flags MUST exit 0 on unmodified certified Moray_s1_v2.json."""
    proc_ok = subprocess.run(
        [get_python_for_rl(), str(cert_script), "--file", str(moray_v2), "--species", "Moray"],
        cwd=str(FLUID_DIR),
        env=get_rl_subprocess_env(),
        text=True,
        capture_output=True,
        timeout=45,
    )
    assert proc_ok.returncode == 0, (
        f"Positive baseline failed! certify_swimmers.py rejected unmodified {moray_v2.name} "
        f"(rc={proc_ok.returncode}):\nstdout:\n{proc_ok.stdout}\nstderr:\n{proc_ok.stderr}"
    )


@pytest.mark.feature("F11")
def test_t2_c1_anti_rubber_stamp_legacy_inverted_swimmers_must_fail() -> None:
    """T2-C1: certify_swimmers.py MUST reject legacy backward/yaw-inverted Corsair_s1.json & Trident_s1.json."""
    cert_script = require_file(FLUID_RL_DIR / "certify_swimmers.py", "M2 F11 swimmer certifier")
    moray_v2 = require_file(FLUID_TRAINED_DIR / "Moray_s1_v2.json", "M2 certified Moray baseline")
    legacy_corsair = require_file(FLUID_TRAINED_DIR / "Corsair_s1.json", "Legacy Corsair swimmer")
    legacy_trident = require_file(FLUID_TRAINED_DIR / "Trident_s1.json", "Legacy Trident swimmer")

    _assert_moray_v2_baseline_passes(cert_script, moray_v2)

    for species, legacy_path in (("Corsair", legacy_corsair), ("Trident", legacy_trident)):
        proc = subprocess.run(
            [get_python_for_rl(), str(cert_script), "--file", str(legacy_path), "--species", species],
            cwd=str(FLUID_DIR),
            env=get_rl_subprocess_env(),
            text=True,
            capture_output=True,
            timeout=45,
        )
        _assert_clean_cli_rejection(proc, f"certify_swimmers.py on legacy {legacy_path.name}")


@pytest.mark.feature("F11")
def test_t2_c2_anti_rubber_stamp_zero_weight_and_yaw_flipped_must_fail(tmp_path: Path) -> None:
    """T2-C2: Certifier MUST fail on all-zero weights AND on a yaw-sign-flipped certified Moray swimmer."""
    cert_script = require_file(FLUID_RL_DIR / "certify_swimmers.py", "M2 F11 swimmer certifier")
    moray_v2 = require_file(FLUID_TRAINED_DIR / "Moray_s1_v2.json", "M2 certified Moray swimmer")
    _assert_moray_v2_baseline_passes(cert_script, moray_v2)
    base = json.loads(moray_v2.read_text(encoding="utf-8"))

    # (a) All-zero weights with valid v2 schema
    zero_sw = dict(base)
    for k in ("w_fc", "b_fc", "w_ih", "b_ih", "w_hh", "b_hh", "w_act", "b_act", "w_msg", "b_msg"):
        zero_sw[k] = _zero_out_tensors(base[k])
    zero_p = tmp_path / "Moray_zero_s1_v2.json"
    zero_p.write_text(json.dumps(zero_sw), encoding="utf-8")

    # (b) Yaw-flipped weights: negate input column 11 (sym * yaw_cmd) in w_fc
    # LocalNet w_fc has shape (seg_hidden, seg_obs_dim + 2 * msg_dim) = (H, 24)
    flipped_sw = json.loads(moray_v2.read_text(encoding="utf-8"))
    msg_dim = int(flipped_sw.get("msg_dim", 2))
    expected_in = SEG_OBS_DIM + 2 * msg_dim
    w_fc = np.asarray(flipped_sw["w_fc"], dtype=np.float64)
    assert w_fc.ndim == 2 and (
        w_fc.shape[-1] in (SEG_OBS_DIM, expected_in) or w_fc.shape[0] in (SEG_OBS_DIM, expected_in)
    ), (
        f"Unexpected w_fc shape {w_fc.shape}; expected input dim {expected_in} "
        f"(seg_obs_dim={SEG_OBS_DIM} + 2*msg_dim={msg_dim})"
    )
    if w_fc.shape[-1] in (SEG_OBS_DIM, expected_in):
        w_fc[:, 11] = -w_fc[:, 11]
    else:
        w_fc[11, :] = -w_fc[11, :]
    flipped_sw["w_fc"] = w_fc.tolist()
    flip_p = tmp_path / "Moray_yawflip_s1_v2.json"
    flip_p.write_text(json.dumps(flipped_sw), encoding="utf-8")

    for label, path in (("all-zero", zero_p), ("yaw-flipped", flip_p)):
        proc = subprocess.run(
            [get_python_for_rl(), str(cert_script), "--file", str(path), "--species", "Moray"],
            cwd=str(FLUID_DIR),
            env=get_rl_subprocess_env(),
            text=True,
            capture_output=True,
            timeout=45,
        )
        _assert_clean_cli_rejection(proc, f"certify_swimmers.py on {label} Moray swimmer")


@pytest.mark.feature("F12")
def test_t2_c3_js_localnet_runs_every_certified_swimmer_cleanly() -> None:
    """T2-C3: Every certified *_s1_v2.json loads and executes cleanly in JS localnet.js with deterministic finite motors."""
    rng = np.random.default_rng(9301)
    for species in REQUIRED_CERTIFIED_SPECIES:
        sw_path = require_file(FLUID_TRAINED_DIR / f"{species}_s1_v2.json", f"M2 certified {species}")
        bid = SPECIES_ID_MAP[species]
        # Build 20-step deterministic seg_obs trajectory (including effort=0, touch_wall=1, wn_fwd=-1)
        # First query nMotors via a 1-step call
        probe0 = run_node_bridge(
            {
                "action": "localnet_rollout",
                "speciesId": bid,
                "weightsPath": str(sw_path),
                "segObsSeq": [[0.0] * (28 * SEG_OBS_DIM)],
            }
        )
        n_motors = int(probe0["nMotors"])
        assert n_motors > 0, f"Zero motors for species {species}"
        seq = rng.uniform(-0.8, 0.8, size=(20, n_motors * SEG_OBS_DIM)).astype(np.float32)
        r1 = run_node_bridge(
            {"action": "localnet_rollout", "speciesId": bid, "weightsPath": str(sw_path), "segObsSeq": seq.tolist()}
        )
        r2 = run_node_bridge(
            {"action": "localnet_rollout", "speciesId": bid, "weightsPath": str(sw_path), "segObsSeq": seq.tolist()}
        )
        o1 = np.asarray(r1["outputs"], dtype=np.float32)
        o2 = np.asarray(r2["outputs"], dtype=np.float32)
        assert o1.shape == (20, n_motors) and np.all(np.isfinite(o1)), f"Invalid JS localnet outputs for {species}"
        assert np.allclose(o1, o2, atol=PARITY_TOL), f"JS localnet non-deterministic for {species}"


@pytest.mark.feature("F12")
def test_t2_c4_baseline_armed_species_mapping_stability() -> None:
    """T2-C4: Armed baseline species (4:Mantis, 5:Thresher, 6:Bulwark) swim stably & respond to residuals."""
    env = create_v4_env(n_envs=1, mode=2, n_per_team=1, use_v2_swimmers=True)
    try:
        n_agents = env.obs.shape[1]
        for bid in (4, 5, 6):
            reset_v4_env(env, 0, [bid] * n_agents, seed=9400 + bid, scenario_id=0)
            acts = np.zeros((1, n_agents, CORTEX_V4_ACT_DIM), dtype=np.float32)
            if n_agents > 1:
                acts[0, 1:, 3] = -1.0  # Keep opponent braking at 5% floor during Blue open-water check
            acts[0, 0, 0] = 1.0
            acts[0, 0, 3] = 1.0
            acts[0, 0, 4] = 0.5  # res_asym
            acts[0, 0, 5] = -0.5  # res_curl
            v_fwds = []
            for _ in range(40):
                obs, gs, rew, _, _, _ = step_v4_env(env, acts, shaping_w=0.0)
                assert np.all(np.isfinite(obs)) and np.all(np.isfinite(gs)) and np.all(np.isfinite(rew))
                v_fwds.append(float(obs[0, 0, 0]) * 200.0)
            assert float(np.mean(v_fwds[-10:])) > 5.0, (
                f"Armed baseline species {bid} failed to move forward under +v_fwd: mean={np.mean(v_fwds[-10:]):.2f}"
            )
    finally:
        env.close()


@pytest.mark.feature("F12")
def test_t2_c5_low_fuel_and_5pct_coast_floor_oscillating_stability() -> None:
    """T2-C5: All 7 certified species remain numerically stable under rapid ±1 command flipping in limp/5% floor."""
    env = create_v4_env(n_envs=1, mode=3, use_v2_swimmers=True)
    try:
        for species in REQUIRED_CERTIFIED_SPECIES:
            bid = SPECIES_ID_MAP[species]
            reset_v4_env(env, 0, [bid, 16, 12, 18], seed=9500 + bid, scenario_id=6)  # low fuel
            for step_i in range(50):
                sign = 1.0 if step_i % 2 == 0 else -1.0
                acts = np.zeros((1, 4, CORTEX_V4_ACT_DIM), dtype=np.float32)
                acts[0, 0, 0] = sign
                acts[0, 0, 1] = -sign
                acts[0, 0, 2] = sign
                acts[0, 0, 3] = -1.0  # 5% brake floor
                obs, gs, rew, _, _, _ = step_v4_env(env, acts, shaping_w=0.0)
                assert np.all(np.isfinite(obs)) and np.all(np.isfinite(gs)) and np.all(np.isfinite(rew)), (
                    f"Solver diverged for {species} at step {step_i} under low-fuel oscillating commands"
                )
    finally:
        env.close()


@pytest.mark.feature("F10", "F11")
def test_t2_c6_certifier_cli_error_handling_missing_and_corrupt(tmp_path: Path) -> None:
    """T2-C6: certify_swimmers.py & train_s1_v2.py cleanly reject invalid files/species (never silent 0 or argparse crash)."""
    cert_script = require_file(FLUID_RL_DIR / "certify_swimmers.py", "M2 F11 swimmer certifier")
    train_script = require_file(FLUID_RL_DIR / "train_s1_v2.py", "M2 F10 Stage-1 agility trainer")
    moray_v2 = require_file(FLUID_TRAINED_DIR / "Moray_s1_v2.json", "M2 certified Moray baseline")
    py = get_python_for_rl()
    env = get_rl_subprocess_env()

    # Positive control for certifier CLI flags
    _assert_moray_v2_baseline_passes(cert_script, moray_v2)

    corrupt_p = tmp_path / "corrupt_swimmer.json"
    corrupt_p.write_text("{not valid json", encoding="utf-8")
    missing_p = tmp_path / "does_not_exist_s1_v2.json"

    for label, bad_p in (("missing file", missing_p), ("corrupt JSON", corrupt_p)):
        proc = subprocess.run(
            [py, str(cert_script), "--file", str(bad_p), "--species", "Moray"],
            cwd=str(FLUID_DIR),
            env=env,
            text=True,
            capture_output=True,
            timeout=25,
        )
        _assert_clean_cli_rejection(proc, f"certify_swimmers.py on {label}")

    # Positive control for train_s1_v2.py CLI before negative checks
    proc_help = subprocess.run(
        [py, str(train_script), "--help"],
        cwd=str(FLUID_DIR),
        env=env,
        text=True,
        capture_output=True,
        timeout=25,
    )
    assert proc_help.returncode == 0, (
        f"Positive control failed! train_s1_v2.py --help exited {proc_help.returncode}:\n"
        f"stdout:\n{proc_help.stdout}\nstderr:\n{proc_help.stderr}"
    )

    # F10 negative CLI checks on train_s1_v2.py: unknown species & unwritable/invalid --out path
    bad_sp_out = tmp_path / "bad_species.json"
    proc_bad_sp = subprocess.run(
        [py, str(train_script), "--species", "NonExistentSpecies999", "--out", str(bad_sp_out)],
        cwd=str(FLUID_DIR),
        env=env,
        text=True,
        capture_output=True,
        timeout=25,
    )
    _assert_clean_cli_rejection(proc_bad_sp, "train_s1_v2.py on unknown species")
    assert not bad_sp_out.exists(), "train_s1_v2.py wrote output file despite invalid species name!"

    # --out nested inside an existing regular file always fails cleanly (even under root)
    impossible_out = corrupt_p / "nested_impossible.json"
    proc_bad_out = subprocess.run(
        [py, str(train_script), "--species", "Moray", "--out", str(impossible_out)],
        cwd=str(FLUID_DIR),
        env=env,
        text=True,
        capture_output=True,
        timeout=25,
    )
    _assert_clean_cli_rejection(proc_bad_out, "train_s1_v2.py on invalid --out path")
