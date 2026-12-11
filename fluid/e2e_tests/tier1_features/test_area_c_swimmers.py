"""Tier 1 — Area C: Agile Swimmers & Certification (F10, F11, F12)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from fluid.e2e_tests.contracts import (
    CORTEX_V4_ACT_DIM,
    DECISION_HZ,
    FLUID_DIR,
    FLUID_RL_DIR,
    FLUID_TRAINED_DIR,
    REQUIRED_CERTIFIED_SPECIES,
    SPECIES_ID_MAP,
    SWIMMER_MAX_NEG_YAW,
    SWIMMER_MAX_REV_SPEED,
    SWIMMER_MAX_STOP_SPEED,
    SWIMMER_MIN_FWD_SPEED,
    SWIMMER_MIN_POS_YAW,
    SWIMMER_MIN_WALL_ESCAPE,
    create_v4_env,
    get_python_for_rl,
    get_rl_subprocess_env,
    require_file,
    reset_v4_env,
    step_v4_env,
    validate_swimmer_v2_json,
)

pytestmark = [pytest.mark.tier1, pytest.mark.area("C")]


def _run_solo_trial(species_name: str, act_fn, n_steps: int, seed: int = 2001, scenario_id: int = 0) -> list[np.ndarray]:
    bid = SPECIES_ID_MAP[species_name]
    env = create_v4_env(n_envs=1, mode=2, n_per_team=1, use_v2_swimmers=True)
    try:
        n_agents = env.obs.shape[1]
        obs0, _ = reset_v4_env(env, 0, [bid] * n_agents, seed=seed, scenario_id=scenario_id)
        hist = [obs0[0].copy()]
        for step_i in range(n_steps):
            acts = np.zeros((1, n_agents, CORTEX_V4_ACT_DIM), dtype=np.float32)
            if n_agents > 1:
                acts[0, 1:, 3] = -1.0  # Keep opponent braking at 5% floor during Blue solo kinematics trial
            acts[0, 0] = act_fn(step_i, hist[-1])
            obs, _, _, _, _, _ = step_v4_env(env, acts, shaping_w=0.0)
            hist.append(obs[0, 0].copy())
        return hist
    finally:
        env.close()


@pytest.mark.feature("F12")
def test_t1_c1_certified_swimmers_inventory_and_schema() -> None:
    """T1-C1: All 7 required *_s1_v2.json files exist and validate against § 6.3 v2 schema."""
    for species in REQUIRED_CERTIFIED_SPECIES:
        p = require_file(FLUID_TRAINED_DIR / f"{species}_s1_v2.json", f"M2 certified swimmer {species}")
        data = json.loads(p.read_text(encoding="utf-8"))
        validate_swimmer_v2_json(data, species_name=species)


@pytest.mark.feature("F11", "F12")
def test_t1_c2_gate1_forward_sprint_positive_polarity() -> None:
    """T1-C2: Gate 1 — Every certified species achieves sustained v_fwd >= 40 px/s (fixes Corsair/Trident reversal)."""
    def fwd_act(_i, _obs):
        a = np.zeros(CORTEX_V4_ACT_DIM, dtype=np.float32)
        a[0] = 1.0  # v_fwd = +1
        a[3] = 1.0  # effort = 1.0
        return a

    for species in REQUIRED_CERTIFIED_SPECIES:
        hist = _run_solo_trial(species, fwd_act, n_steps=int(2.5 * DECISION_HZ), seed=2100 + SPECIES_ID_MAP[species])
        v_fwd_tail = [float(o[0]) * 200.0 for o in hist[-20:]]
        sustained = float(np.mean(v_fwd_tail))
        assert sustained >= SWIMMER_MIN_FWD_SPEED, (
            f"Gate 1 FAILED for {species}: sustained v_fwd={sustained:.1f} px/s < {SWIMMER_MIN_FWD_SPEED} px/s"
        )


@pytest.mark.feature("F11", "F12")
def test_t1_c3_gate2_canonical_bidirectional_yaw() -> None:
    """T1-C3: Gate 2 — Every certified species achieves w(+yaw) >= +1.5 and w(-yaw) <= -1.5 rad/s."""
    for species in REQUIRED_CERTIFIED_SPECIES:
        def pos_yaw(_i, _obs):
            a = np.zeros(CORTEX_V4_ACT_DIM, dtype=np.float32)
            a[1] = 1.0
            a[3] = 1.0
            return a

        def neg_yaw(_i, _obs):
            a = np.zeros(CORTEX_V4_ACT_DIM, dtype=np.float32)
            a[1] = -1.0
            a[3] = 1.0
            return a

        h_pos = _run_solo_trial(species, pos_yaw, n_steps=int(2.0 * DECISION_HZ), seed=2200 + SPECIES_ID_MAP[species])
        h_neg = _run_solo_trial(species, neg_yaw, n_steps=int(2.0 * DECISION_HZ), seed=2300 + SPECIES_ID_MAP[species])

        w_pos = max(float(o[2]) * 6.0 for o in h_pos[5:])
        w_neg = min(float(o[2]) * 6.0 for o in h_neg[5:])
        assert w_pos >= SWIMMER_MIN_POS_YAW, (
            f"Gate 2 (+yaw) FAILED for {species}: peak w={w_pos:.2f} rad/s < +{SWIMMER_MIN_POS_YAW}"
        )
        assert w_neg <= SWIMMER_MAX_NEG_YAW, (
            f"Gate 2 (-yaw) FAILED for {species}: peak w={w_neg:.2f} rad/s > {SWIMMER_MAX_NEG_YAW}"
        )


@pytest.mark.feature("F11", "F12")
def test_t1_c4_gates3_and_4_true_brake_stop_and_reverse() -> None:
    """T1-C4: Gate 3 stop < 15 px/s in 1.2s; Gate 4 reverse v_fwd < -15 px/s for all 7 species."""
    accel_steps = int(1.5 * DECISION_HZ)
    brake_steps = int(1.2 * DECISION_HZ)
    rev_steps = int(2.5 * DECISION_HZ)

    for species in REQUIRED_CERTIFIED_SPECIES:
        def accel_then_brake(step_i, _obs):
            a = np.zeros(CORTEX_V4_ACT_DIM, dtype=np.float32)
            if step_i < accel_steps:
                a[0] = 1.0
                a[3] = 1.0
            else:
                a[3] = -1.0  # effort = 0.0 -> 5% coast/brake floor
            return a

        h_stop = _run_solo_trial(
            species, accel_then_brake, n_steps=accel_steps + brake_steps, seed=2400 + SPECIES_ID_MAP[species]
        )
        end_obs = h_stop[-1]
        end_speed = float(np.hypot(end_obs[0] * 200.0, end_obs[1] * 200.0))
        assert end_speed < SWIMMER_MAX_STOP_SPEED, (
            f"Gate 3 (stop/brake) FAILED for {species}: end speed {end_speed:.1f} px/s >= {SWIMMER_MAX_STOP_SPEED}"
        )

        def rev_act(_i, _obs):
            a = np.zeros(CORTEX_V4_ACT_DIM, dtype=np.float32)
            a[0] = -1.0
            a[3] = 1.0
            return a

        h_rev = _run_solo_trial(species, rev_act, n_steps=rev_steps, seed=2500 + SPECIES_ID_MAP[species])
        rev_v = float(np.mean([float(o[0]) * 200.0 for o in h_rev[-20:]]))
        assert rev_v < SWIMMER_MAX_REV_SPEED, (
            f"Gate 4 (reverse) FAILED for {species}: sustained v_fwd={rev_v:.1f} px/s >= {SWIMMER_MAX_REV_SPEED}"
        )


@pytest.mark.feature("F11", "F12")
def test_t1_c5_gate5_wall_escape_displacement() -> None:
    """T1-C5: Gate 5 — Wall-pinned agent escapes corner bevel to d_wall > 80 px within 2.5s for all 7 species."""
    import math
    from fluid.rl.certify_swimmers import LocalNetBatchStepper
    from fluid.rl.team_env import VecS1AgilityEnv, load_organisms

    orgs = load_organisms()
    escape_steps = int(2.5 * DECISION_HZ)
    for species in REQUIRED_CERTIFIED_SPECIES:
        bid = SPECIES_ID_MAP[species]
        brain_path = require_file(FLUID_TRAINED_DIR / f"{species}_s1_v2.json", f"M2 certified swimmer {species}")
        brain_dict = json.loads(brain_path.read_text(encoding="utf-8"))
        env = VecS1AgilityEnv(orgs, n_envs=1)
        try:
            stepper = LocalNetBatchStepper(orgs[bid], brain_dict, n_slots=1)
            seg_obs, head_obs = env.reset_one(0, bid, seed=2600 + bid, task_id=2)
            stepper.reset()
            d_wall0 = float((1.0 - head_obs[0, 6]) * 120.0)
            wn_fwd0 = float(head_obs[0, 8])
            assert d_wall0 < 60.0 and wn_fwd0 < -0.5, (
                f"Precondition failed for {species}: d_wall0={d_wall0:.1f}, wn_fwd0={wn_fwd0:.2f}"
            )
            turn_dir = 1.0 if float(head_obs[0, 9]) >= 0.0 else -1.0
            cmds = np.zeros((1, 4), dtype=np.float32)
            x0, y0 = None, None
            max_disp = 0.0
            final_d_wall = d_wall0
            for step_i in range(escape_steps):
                if step_i < 6:
                    cmds[0] = [-1.0, 0.0, 0.0, 1.0]
                else:
                    wn_f = float(head_obs[0, 8])
                    wn_l = float(head_obs[0, 9])
                    if wn_f < 0.35:
                        cmds[0] = [0.0, turn_dir, 0.0, 1.0]
                    else:
                        ang = math.atan2(wn_l, wn_f)
                        yaw = max(-0.8, min(0.8, 1.2 * ang))
                        cmds[0] = [1.0, yaw, 0.0, 1.0]
                stepper.inject_cmd(seg_obs, cmds)
                motor_acts = stepper.step(seg_obs)
                seg_obs, head_obs, _, _, telem = env.step(motor_acts, cmds=cmds)
                x, y = float(telem[0, 0]), float(telem[0, 1])
                if x0 is None:
                    x0, y0 = x, y
                max_disp = max(max_disp, float(np.hypot(x - x0, y - y0)))
                final_d_wall = float(telem[0, 6])
            assert final_d_wall > SWIMMER_MIN_WALL_ESCAPE, (
                f"Gate 5 (wall-escape) FAILED for {species}: final d_wall {final_d_wall:.1f} px <= {SWIMMER_MIN_WALL_ESCAPE} px"
            )
            assert max_disp > 30.0, (
                f"Gate 5 (wall-escape) FAILED for {species}: max displacement {max_disp:.1f} px <= 30.0 px"
            )
        finally:
            env.close()


@pytest.mark.feature("F10", "F11")
def test_t1_c6_certify_swimmers_and_train_s1_v2_cli_smoke(tmp_path: Path) -> None:
    """T1-C6: certify_swimmers.py passes all certified swimmers; train_s1_v2.py runs bounded smoke training into tmp_path."""
    cert_script = require_file(FLUID_RL_DIR / "certify_swimmers.py", "M2 F11 swimmer certifier CLI")
    train_script = require_file(FLUID_RL_DIR / "train_s1_v2.py", "M2 F10 Stage-1 agility trainer CLI")
    py = get_python_for_rl()
    env = get_rl_subprocess_env()

    proc_cert = subprocess.run(
        [py, str(cert_script)],
        cwd=str(FLUID_DIR),
        env=env,
        text=True,
        capture_output=True,
        timeout=90,
    )
    assert proc_cert.returncode == 0, (
        f"certify_swimmers.py failed (rc={proc_cert.returncode}):\nstdout:\n{proc_cert.stdout}\nstderr:\n{proc_cert.stderr}"
    )

    # 1) Inspect train_s1_v2.py CLI flags via --help
    proc_help = subprocess.run(
        [py, str(train_script), "--help"],
        cwd=str(FLUID_DIR),
        env=env,
        text=True,
        capture_output=True,
        timeout=20,
    )
    assert proc_help.returncode == 0, f"train_s1_v2.py --help failed:\n{proc_help.stderr}"
    help_txt = proc_help.stdout.lower()
    assert "--species" in help_txt and "--out" in help_txt, (
        f"train_s1_v2.py --help must expose --species and --out (see TEST_INFRA.md § 6.2):\n{proc_help.stdout}"
    )
    budget_flag = next(
        (f for f in ("--updates", "--generations", "--gens", "--iters", "--steps") if f in help_txt),
        None,
    )
    assert budget_flag is not None, (
        f"train_s1_v2.py --help must expose a bounded training budget flag "
        f"(--updates/--generations/--gens/--iters/--steps):\n{proc_help.stdout}"
    )

    # 2) Execute a genuine bounded smoke training run on 1 species (Moray) writing strictly into tmp_path
    smoke_out = tmp_path / "Moray_smoke_s1_v2.json"
    cmd = [py, str(train_script), "--species", "Moray", "--out", str(smoke_out)]
    cmd += [budget_flag, "512" if budget_flag == "--steps" else "1"]
    if "--envs" in help_txt:
        cmd += ["--envs", "2"]
    if "--horizon" in help_txt:
        cmd += ["--horizon", "32"]
    if "--seed" in help_txt:
        cmd += ["--seed", "101"]

    proc_train = subprocess.run(
        cmd,
        cwd=str(FLUID_DIR),
        env=env,
        text=True,
        capture_output=True,
        timeout=75,
    )
    assert proc_train.returncode == 0, (
        f"train_s1_v2.py bounded smoke training failed (rc={proc_train.returncode}):\n"
        f"cmd: {' '.join(cmd)}\nstdout:\n{proc_train.stdout}\nstderr:\n{proc_train.stderr}"
    )
    assert smoke_out.exists() and smoke_out.stat().st_size > 1_000, (
        f"train_s1_v2.py did not emit swimmer JSON at {smoke_out}"
    )
    emitted = json.loads(smoke_out.read_text(encoding="utf-8"))
    validate_swimmer_v2_json(emitted, species_name="Moray")
    w_fc = np.asarray(emitted["w_fc"], dtype=np.float64)
    assert float(np.max(np.abs(w_fc))) > 1e-4, (
        "train_s1_v2.py emitted all-zero/trivial w_fc weights (hollow stub)"
    )
