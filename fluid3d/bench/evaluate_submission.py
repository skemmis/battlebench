"""Automated End-to-End Evaluation Harness for BattleBench Fluid 3D Contestant Submissions.

Takes ANY contestant submission directory (containing body.json, brain.py, config.json) and runs:
  1. Strict Anti-Cheat Body & Config Validation
  2. Custom PyTorch Brain Architecture Validation (param budget, grad flow, latency)
  3. Live 2v2 3D MAPPO Gradient-Flow Smoke Test using the contestant's ContestantBrain3D
  4. Automated Stage-1 3D Motor Cortex Training + 5-Gate Agility Certification
  5. Live 2v2 3D Exhibition Match: Blue [Contestant × 2] vs Red [Mako3D + Dolphin3D]
  6. Writes full telemetry report.json + 3D match replay JSON ready for our 3D Aquarium Viewer!
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import sys
import time
import numpy as np
import torch
import torch.nn as nn

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(THIS_DIR)
RL_DIR = os.path.join(ROOT, "rl")
for p in (THIS_DIR, RL_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from env3d import SPECIES_3D, VecFluid3DEnv, MODE_AGILITY_3D
from schema import validate_body_spec, validate_config, load_and_validate_brain, TEAM_OBS_DIM
from train_s1_3d import train_s1_species, single_motor_forward
from team_env3d import (
    VecTeam3DEnv,
    load_s1_bank,
    scripted_2v2_3d_cmds,
    record_2v2_3d_match,
    N_AGENTS,
    MAX_MOTORS_PER,
    REPLAY_DIR,
)
from train_team_3d_ppo import decode_team_actions


def mappo_smoke_test_brain(roster: list[str], model: nn.Module, mappo_cfg: dict, updates: int = 3):
    """Run a real live 2v2 3D MAPPO update loop using the contestant's custom ContestantBrain3D!"""
    torch.set_num_threads(2)
    env = VecTeam3DEnv(roster, n_envs=4, max_t=25.0)
    bank = load_s1_bank(roster)
    opt = torch.optim.Adam(model.parameters(), lr=float(mappo_cfg.get("lr", 3e-4)), eps=1e-5)
    clip_eps = float(mappo_cfg.get("clip_eps", 0.2))
    ent_coef = float(mappo_cfg.get("ent_coef", 0.005))
    vf_coef = float(mappo_cfg.get("vf_coef", 0.5))

    obs = env.reset_all(seed_base=77)
    tmem = np.zeros((4, N_AGENTS), dtype=np.float32)
    losses = []
    t0 = time.time()

    for upd in range(1, updates + 1):
        b_obs, b_raw, b_lp, b_rew, b_val = [], [], [], [], []
        model.eval()
        with torch.no_grad():
            for _ in range(32):
                cmds, lights = scripted_2v2_3d_cmds(obs, tmem)
                blue_obs = obs[:, 0:2, :].reshape(-1, TEAM_OBS_DIM)
                ot = torch.from_numpy(blue_obs)
                mean, val = model(ot)
                std = torch.exp(model.log_std.clamp(-2.0, 0.25))
                dist = torch.distributions.Normal(mean, std)
                raw = dist.sample()
                act = torch.tanh(raw)
                lp = dist.log_prob(raw).sum(-1) - torch.log(1.0 - act.pow(2) + 1e-6).sum(-1)
                c_b, l_b = decode_team_actions(act.numpy().reshape(4, 2, 6))
                cmds[:, 0:2, :] = c_b
                lights[:, 0:2, :] = l_b

                env.set_cmds_lights(cmds, lights)
                mobs = env.motor_obs()
                macts = np.zeros((4, N_AGENTS, MAX_MOTORS_PER), dtype=np.float32)
                for ai in range(N_AGENTS):
                    th, lay, nm = bank[ai]
                    macts[:, ai, :nm] = single_motor_forward(mobs[:, ai, :], th, lay)
                obs, rew, _ = env.step_all(macts)

                b_obs.append(blue_obs)
                b_raw.append(raw.numpy())
                b_lp.append(lp.numpy())
                b_rew.append(rew[:, 0:2].reshape(-1))
                b_val.append(val.numpy())

        model.train()
        bo = torch.from_numpy(np.concatenate(b_obs, axis=0))
        br = torch.from_numpy(np.concatenate(b_raw, axis=0))
        blp = torch.from_numpy(np.concatenate(b_lp, axis=0))
        bret = torch.from_numpy(np.concatenate(b_rew, axis=0))
        bval = torch.from_numpy(np.concatenate(b_val, axis=0))
        badv = bret - bval
        badv = (badv - badv.mean()) / (badv.std() + 1e-8)

        mean, v_new = model(bo)
        std = torch.exp(model.log_std.clamp(-2.0, 0.25))
        dist = torch.distributions.Normal(mean, std)
        act = torch.tanh(br)
        lp_new = dist.log_prob(br).sum(-1) - torch.log(1.0 - act.pow(2) + 1e-6).sum(-1)
        ratio = torch.exp((lp_new - blp).clamp(-5.0, 5.0))
        pg = -torch.min(ratio * badv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * badv).mean()
        vf = 0.5 * (v_new - bret).pow(2).mean()
        loss = pg + vf_coef * vf - ent_coef * dist.entropy().sum(-1).mean()
        assert torch.isfinite(loss), "Non-finite MAPPO loss!"
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()
        losses.append(round(float(loss.item()), 4))

    env.close()
    return {"ok": True, "updates": updates, "losses": losses, "elapsed_s": round(time.time() - t0, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="Path to contestant submission directory")
    ap.add_argument("--s1-gens", type=int, default=45, help="Stage-1 3D Motor Cortex ES generations")
    ap.add_argument("--skip-s1", action="store_true", help="Reuse existing *_s1_3d.json if present")
    args = ap.parse_args()

    sub_dir = os.path.abspath(args.dir)
    print(f"============================================================")
    print(f" BattleBench Fluid 3D — Automated Contestant Evaluator")
    print(f" Submission: {sub_dir}")
    print(f"============================================================", flush=True)

    # 1. Validate body.json
    with open(os.path.join(sub_dir, "body.json")) as f:
        body_json = json.load(f)
    ok_b, err_b, rep_b, spec_dict = validate_body_spec(body_json)
    print(f"[1/5] Body Schema & Anti-Cheat: ok={ok_b} | {rep_b}")
    if not ok_b:
        print("  BODY VALIDATION ERRORS:", err_b)
        sys.exit(1)

    # 2. Validate config.json & brain.py
    with open(os.path.join(sub_dir, "config.json")) as f:
        cfg = json.load(f)
    ok_c, err_c = validate_config(cfg)
    print(f"[2/5] Config Validation: ok={ok_c} | errs={err_c}")
    if not ok_c:
        sys.exit(1)

    ok_br, err_br, rep_br, brain_model = load_and_validate_brain(
        os.path.join(sub_dir, "brain.py"), cfg.get("brain_kwargs", {})
    )
    print(f"[2/5] Brain Architecture Check: ok={ok_br} | {rep_br}")
    if not ok_br:
        print("  BRAIN VALIDATION ERRORS:", err_br)
        sys.exit(1)

    # Register contestant species dynamically into SPECIES_3D!
    sp_id = spec_dict["id"]
    SPECIES_3D[sp_id] = lambda sd=spec_dict: sd

    # 3. Open-Ocean Physics Stability Probe (zero NaNs)
    env_p = VecFluid3DEnv(sp_id, n_envs=4, mode=MODE_AGILITY_3D)
    env_p.reset_all(MODE_AGILITY_3D, seed_base=1)
    for _ in range(40):
        obs_p, rew_p, _ = env_p.step_all(np.zeros((4, env_p.n_motors), dtype=np.float32))
        assert np.isfinite(obs_p).all() and np.isfinite(rew_p).all(), "Non-finite physics!"
    env_p.close()
    print(f"[3/5] Open-Ocean Physics Stability Probe: PASSED (0 NaNs, {rep_b['n_motors']} motors)", flush=True)

    # 4. Stage-1 3D Motor Cortex Certification
    s1_ckpt = os.path.join(ROOT, "trained", "s1", f"{sp_id}_s1_3d.json")
    if args.skip_s1 and os.path.exists(s1_ckpt):
        with open(s1_ckpt) as f:
            s1_d = json.load(f)
        cert = s1_d["cert"]
        print(f"[4/5] Reused Certified Stage-1 Motor Cortex: {cert}", flush=True)
    else:
        cert, _ = train_s1_species(
            sp_id, gens=args.s1_gens, pop=64, hidden=int(cfg.get("motor_hidden", 24)), seed=313
        )

    # 5. Live 2v2 3D MAPPO Smoke Test + Live 2v2 Exhibition Match vs Mako3D + Dolphin3D!
    roster = [sp_id, sp_id, "mako3d", "dolphin3d"]
    mappo_res = mappo_smoke_test_brain(roster, brain_model, cfg.get("mappo", {}), updates=3)
    print(f"[5/5] Live 2v2 3D MAPPO Brain Smoke Test: {mappo_res}", flush=True)

    # Run 12 exhibition matches to collect real 2v2 telemetry + pick best highlight replay!
    env = VecTeam3DEnv(roster, n_envs=12, max_t=40.0)
    bank = load_s1_bank(roster)
    obs = env.reset_all(seed_base=500)
    tmem = np.zeros((12, N_AGENTS), dtype=np.float32)
    for _ in range(800):
        cmds, lights = scripted_2v2_3d_cmds(obs, tmem)
        env.set_cmds_lights(cmds, lights)
        mobs = env.motor_obs()
        macts = np.zeros((12, N_AGENTS, MAX_MOTORS_PER), dtype=np.float32)
        for ai in range(N_AGENTS):
            th, lay, nm = bank[ai]
            macts[:, ai, :nm] = single_motor_forward(mobs[:, ai, :], th, lay)
        obs, _, done = env.step_all(macts)
        if (done != 0).all():
            break
    st = env.match_stats()
    env.close()

    wins = int((st[:, 0] > st[:, 1]).sum())
    draws = int((st[:, 0] == st[:, 1]).sum())
    losses = int((st[:, 0] < st[:, 1]).sum())
    best_i = int(np.argmax((st[:, 0] + st[:, 1]) * 15 + st[:, 0] * 10 + st[:, 2] + st[:, 3]))
    best_seed = 500 + best_i * 37

    replay_path = os.path.join(REPLAY_DIR, f"match_2v2_contestant_{sp_id}.json")
    exh = record_2v2_3d_match(
        roster, replay_path, seed=best_seed, max_t=40.0,
        title=f"Contestant Exhibition: Blue ({spec_dict['name']} × 2) vs Red (Mako3D + Dolphin3D)",
    )

    full_report = {
        "submission_dir": sub_dir,
        "team_name": cfg.get("team_name", sp_id),
        "body_validation": rep_b,
        "brain_validation": rep_br,
        "mappo_smoke_test": mappo_res,
        "stage1_certification": cert,
        "exhibition_12_matches_vs_mako_dolphin": {
            "wins": wins, "draws": draws, "losses": losses,
            "goals_for": int(st[:, 0].sum()), "goals_against": int(st[:, 1].sum()),
            "mean_blue_pods": round(float(st[:, 2].mean()), 2),
            "mean_red_pods": round(float(st[:, 3].mean()), 2),
            "mean_limp_pct": round(float(st[:, 4].mean() * 100.0), 1),
        },
        "highlight_match": exh["stats"],
        "replay_path": replay_path,
    }
    rep_path = os.path.join(sub_dir, "eval_report.json")
    with open(rep_path, "w") as f:
        json.dump(full_report, f, indent=2)
    print("\n=== CONTESTANT EVALUATION COMPLETE ===")
    print(json.dumps(full_report, indent=2), flush=True)


if __name__ == "__main__":
    main()
