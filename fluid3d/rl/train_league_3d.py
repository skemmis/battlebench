"""All-Species Per-Species Dedicated-Brain 3-Stage Skill Ladder & Co-Evolving 2v2 3D League (BattleBench Fluid 3D v5).

Eliminates the "Mixed-Morphology Shared-Brain Penalty" discovered in v4:
  - Every one of the 5 marine organisms (Mako3D, Dolphin3D, FalcoRay 3D, Manta3D, Plesio3D)
    owns its OWN dedicated 72D wall-aware Entity-Attention + Cross-Attention + FiLM tactical brain,
    optimizer, and historical snapshot pool.
  - Even inside mixed-species squads (Mako+Dolphin, Manta+Plesio, Apex Hybrid), each teammate
    is controlled by its own species-specific tactical brain and learns from its own per-species
    PPO rollout buffer.

Auto-Gated 3-Stage Skill Ladder:
  Stage 1 — Per-Species Solo 3D Striker Academy (all 5 species individually, 1v0 Easy + 360°/Corner):
            Each species trains until solo_goal_rate >= 65% (or max budget).
  Stage 2 — Per-Species 1v1 Duel & Boost Economy (all 5 species individually):
            Each species trains until duel_win_rate >= 55% & pods/match >= 0.8 (or max budget).
  Stage 3 — Co-Evolving 2v2 All-Species League + Tactical Scenario Injection (4 squads, 5 brains):
            60% Standard 2v2 + 15% Corner Rescue + 15% Defensive Save + 10% Low-Energy Scramble.
  Stage 4 — Official Round-Robin Championship Tournament (Golden Goal OT, balanced sides, Elo,
            and Championship Final 3D replay export!).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(THIS_DIR)
BENCH_DIR = os.path.join(ROOT, "bench")
for p in (THIS_DIR, BENCH_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from schema import load_and_validate_brain
from team_env3d import (
    VecTeam3DEnv,
    load_s1_bank,
    scripted_2v2_3d_cmds,
    passive_opponent_3d_cmds,
    N_AGENTS,
    MAX_MOTORS_PER,
    TEAM_OBS_DIM,
    SCENARIO_2V2_STD,
    SCENARIO_1V0_EASY,
    SCENARIO_1V0_HARD,
    SCENARIO_1V1_DUEL,
    SCENARIO_2V2_CORNER,
    SCENARIO_2V2_SAVE,
    SCENARIO_2V2_LOW_E,
)
from train_s1_3d import single_motor_forward
from train_team_3d_ppo import (
    sample_policy,
    eval_policy_actions,
    decode_team_actions,
)
from tournament_3d import (
    ensure_falcoray_registered,
    run_championship_tournament,
    _infer_team_pair,
)


PRESETS = {
    "starter_v5": {
        "version": 5,
        "title": "v5 | 5 PER-SPECIES DEDICATED 172k BRAINS",
        "brains": [
            {"id": "mako3d",      "species": "mako3d",      "brain": "contestant_alpha", "label": "Mako3D"},
            {"id": "dolphin3d",   "species": "dolphin3d",   "brain": "contestant_alpha", "label": "Dolphin3D"},
            {"id": "falcoray_3d", "species": "falcoray_3d", "brain": "contestant_alpha", "label": "FalcoRay 3D"},
            {"id": "manta3d",     "species": "manta3d",     "brain": "contestant_alpha", "label": "Manta3D"},
            {"id": "plesio3d",    "species": "plesio3d",    "brain": "contestant_alpha", "label": "Plesio3D"},
        ],
        "squads": [
            {"id": "mako_dolphin", "label": "Mako3D + Dolphin3D",       "species": ["mako3d", "dolphin3d"],      "brains": ["mako3d", "dolphin3d"]},
            {"id": "falcoray_3d",  "label": "FalcoRay 3D",              "species": ["falcoray_3d", "falcoray_3d"], "brains": ["falcoray_3d", "falcoray_3d"]},
            {"id": "manta_plesio", "label": "Manta3D + Plesio3D",       "species": ["manta3d", "plesio3d"],      "brains": ["manta3d", "plesio3d"]},
            {"id": "apex_hybrid",  "label": "Apex Hybrid (Mako+Falco)", "species": ["mako3d", "falcoray_3d"],    "brains": ["mako3d", "falcoray_3d"]},
        ],
    },
    "rd_season1": {
        "version": 6,
        "title": "v6 R&D SEASON 1 | CONTROLLED BODY & BRAIN A/B CHAMPIONSHIP",
        "brains": [
            {"id": "falcoray_std",    "species": "falcoray_3d",    "brain": "contestant_alpha", "label": "FalcoRay (Std Brain)"},
            {"id": "valkyrieray_std", "species": "valkyrieray_3d", "brain": "contestant_alpha", "label": "ValkyrieRay (NEW Body)"},
            {"id": "falcoray_gated",  "species": "falcoray_3d",    "brain": "apexmind_gated",   "label": "FalcoRay (NEW 3-Role Brain)"},
            {"id": "mako_gated",      "species": "mako3d",         "brain": "apexmind_gated",   "label": "Mako3D (NEW 3-Role Brain)"},
        ],
        "squads": [
            {"id": "falcoray_champ",   "label": "FalcoRay 3D (Champ · Std)",       "species": ["falcoray_3d", "falcoray_3d"],       "brains": ["falcoray_std", "falcoray_std"]},
            {"id": "valkyrieray_body", "label": "ValkyrieRay 3D (NEW Body · Std)", "species": ["valkyrieray_3d", "valkyrieray_3d"], "brains": ["valkyrieray_std", "valkyrieray_std"]},
            {"id": "falcoray_moe",     "label": "FalcoRay 3D (NEW 3-Role Brain)",  "species": ["falcoray_3d", "falcoray_3d"],       "brains": ["falcoray_gated", "falcoray_gated"]},
            {"id": "hybrid_moe",       "label": "Apex Hybrid (Mako+Falco · MoE)",  "species": ["mako3d", "falcoray_3d"],            "brains": ["mako_gated", "falcoray_gated"]},
        ],
    },
}

SPECIES_LIST = PRESETS["starter_v5"]["brains"]
SQUAD_SPECS = PRESETS["starter_v5"]["squads"]


def build_attention_brain(device: torch.device, brain_type: str = "contestant_alpha"):
    """Instantiate a validated 72D tactical brain (contestant_alpha or apexmind_gated)."""
    ensure_falcoray_registered()
    if brain_type == "apexmind_gated":
        brain_path = os.path.join(ROOT, "submissions", "apexmind_gated", "brain.py")
        kwargs = {}
    else:
        brain_path = os.path.join(ROOT, "submissions", "contestant_alpha", "brain.py")
        kwargs = {"hidden_dim": 128, "d_model": 48, "n_heads": 4}
    ok, err, _, model = load_and_validate_brain(brain_path, kwargs)
    if not ok:
        raise RuntimeError(f"Failed to load brain '{brain_type}': {err}")
    model = model.to(device)
    cfg = {
        "lr": 2.8e-4, "gamma": 0.992, "gae_lambda": 0.95,
        "clip_eps": 0.2, "ent_coef": 0.002, "vf_coef": 0.5,
    }
    return model, cfg


@torch.no_grad()
def evaluate_pair_vs_bot(
    models_pair: list[nn.Module],
    roster: list[str],
    bank: list,
    device: torch.device,
    n_matches: int = 16,
    max_t: float = 40.0,
    seed_base: int = 88000,
):
    """Evaluate a 2-agent squad (with dedicated per-species models) against the scripted 3D bot."""
    for m in models_pair:
        m.eval()
    env = VecTeam3DEnv(roster, n_envs=n_matches, max_t=max_t)
    obs = env.reset_all(seed_base=seed_base)
    turn_mem = np.zeros((n_matches, N_AGENTS), dtype=np.float32)

    touches = np.zeros(n_matches, dtype=np.int32)
    shots = np.zeros(n_matches, dtype=np.int32)
    tcd = np.zeros(n_matches, dtype=np.int32)
    scd = np.zeros(n_matches, dtype=np.int32)
    lights_hist = []

    for _ in range(int((max_t + 26.0) * 20) + 60):
        cmds, lights = scripted_2v2_3d_cmds(obs, turn_mem)
        cb, lb = _infer_team_pair(obs[:, 0:2, :], models_pair, device, deterministic=True)
        cmds[:, 0:2, :] = cb
        lights[:, 0:2, :] = lb
        lights_hist.append(lb.copy())

        bd = obs[:, 0:2, 18].min(axis=1) * 500.0
        tcd = np.maximum(0, tcd - 1)
        scd = np.maximum(0, scd - 1)
        hit = (bd < 45.0) & (tcd == 0)
        touches += hit.astype(np.int32)
        tcd[hit] = 8
        shot_spd = ((obs[:, 0:2, 19:22] * 250.0) * obs[:, 0:2, 25:28]).sum(axis=-1).max(axis=1)
        sh = (bd < 60.0) & (shot_spd > 90.0) & (scd == 0)
        shots += sh.astype(np.int32)
        scd[sh] = 15

        env.set_cmds_lights(cmds, lights)
        mobs = env.motor_obs()
        macts = np.zeros((n_matches, N_AGENTS, MAX_MOTORS_PER), dtype=np.float32)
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
    l_arr = np.concatenate(lights_hist, axis=0) if lights_hist else np.zeros((1, 2, 2))
    return {
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate": round(wins / max(n_matches, 1), 3),
        "goals_for": int(st[:, 0].sum()),
        "goals_against": int(st[:, 1].sum()),
        "touches": round(float(touches.mean()), 2),
        "shots": round(float(shots.mean()), 2),
        "blue_pods": round(float(st[:, 2].mean()), 2),
        "red_pods": round(float(st[:, 3].mean()), 2),
        "limp_pct": round(float(st[:, 4].mean()) * 100.0, 1),
        "light_std": round(float(l_arr.std()), 3),
    }


@torch.no_grad()
def eval_species_drill(
    model: nn.Module,
    species_id: str,
    device: torch.device,
    scenario: int,
    n_matches: int = 16,
    max_t: float = 20.0,
    seed_base: int = 77000,
):
    """Evaluate a single species on Stage 1 (1v0 360°/Corner Striker) or Stage 2 (1v1 Duel & Boost)."""
    model.eval()
    roster = [species_id, species_id, "mako3d", "dolphin3d"]
    env = VecTeam3DEnv(roster, n_envs=n_matches, max_t=max_t)
    env.set_scenario(scenario)
    bank = load_s1_bank(roster)
    obs = env.reset_all(seed_base=seed_base)
    turn_mem = np.zeros((n_matches, N_AGENTS), dtype=np.float32)

    is_solo = scenario in (SCENARIO_1V0_EASY, SCENARIO_1V0_HARD)
    wall_steps, tot_steps = 0, 0
    max_steps = int((max_t + (0.0 if is_solo else 25.0)) * 20) + 40

    for _ in range(max_steps):
        cmds, lights = scripted_2v2_3d_cmds(obs, turn_mem)
        if is_solo:
            pc, pl = passive_opponent_3d_cmds(obs[:, 2:4, :])
            cmds[:, 2:4, :] = pc
            lights[:, 2:4, :] = pl
            cmds[:, 1, :] = [0.1, 0.0, 0.0, 0.25]
        elif scenario == SCENARIO_1V1_DUEL:
            cmds[:, 1, :] = [0.1, 0.0, 0.0, 0.25]
            cmds[:, 3, :] = [0.1, 0.0, 0.0, 0.25]

        bo = obs[:, 0:1, :].reshape(-1, TEAM_OBS_DIM)
        _, act_t, _, _ = sample_policy(model, torch.from_numpy(bo).to(device), deterministic=True)
        cb, lb = decode_team_actions(act_t.cpu().numpy().reshape(n_matches, 1, 6))
        cmds[:, 0:1, :] = cb
        lights[:, 0:1, :] = lb

        wall_steps += int((obs[:, 0, 70] > 0.5).sum())
        tot_steps += n_matches

        env.set_cmds_lights(cmds, lights)
        mobs = env.motor_obs()
        macts = np.zeros((n_matches, N_AGENTS, MAX_MOTORS_PER), dtype=np.float32)
        for ai in range(N_AGENTS):
            th, lay, nm = bank[ai]
            macts[:, ai, :nm] = single_motor_forward(mobs[:, ai, :], th, lay)
        obs, _, done = env.step_all(macts)
        if (done != 0).all():
            break

    st = env.match_stats()
    env.close()
    wins = int((st[:, 0] > st[:, 1]).sum())
    return {
        "win_rate": round(wins / max(n_matches, 1), 3),
        "goals_for": int(st[:, 0].sum()),
        "goals_against": int(st[:, 1].sum()),
        "pods": round(float(st[:, 2].mean()), 2),
        "wall_pct": round(100.0 * wall_steps / max(tot_steps, 1), 1),
    }


def _ppo_update_from_buffer(
    sp_brain: dict,
    buf_obs: np.ndarray,
    buf_raw: np.ndarray,
    buf_logp: np.ndarray,
    buf_rew: np.ndarray,
    buf_val: np.ndarray,
    buf_done: np.ndarray,
    last_val: np.ndarray,
    device: torch.device,
    progress_frac: float,
):
    """Run GAE + 4-epoch clipped PPO on one species' dedicated rollout buffer."""
    model = sp_brain["model"]
    opt = sp_brain["opt"]
    cfg = sp_brain["cfg"]

    lr0 = float(cfg["lr"])
    gamma = float(cfg["gamma"])
    lam = float(cfg["gae_lambda"])
    clip_eps = float(cfg["clip_eps"])
    ent_coef0 = float(cfg["ent_coef"])
    vf_coef = float(cfg["vf_coef"])

    cur_lr = lr0 * (0.20 + 0.80 * (1.0 - progress_frac))
    for pg in opt.param_groups:
        pg["lr"] = cur_lr
    ent_coef = ent_coef0 * (0.25 + 0.75 * (1.0 - progress_frac))

    rollout_steps, n_tr = buf_rew.shape
    adv = np.zeros_like(buf_rew)
    last_gae = np.zeros(n_tr, dtype=np.float32)
    for t in reversed(range(rollout_steps)):
        nt = 1.0 - buf_done[t]
        nv = last_val if t == rollout_steps - 1 else buf_val[t + 1]
        delta = buf_rew[t] + gamma * nv * nt - buf_val[t]
        last_gae = delta + gamma * lam * nt * last_gae
        adv[t] = last_gae
    ret = adv + buf_val

    b_obs = torch.from_numpy(buf_obs.reshape(-1, TEAM_OBS_DIM)).to(device)
    b_raw = torch.from_numpy(buf_raw.reshape(-1, 6)).to(device)
    b_logp = torch.from_numpy(buf_logp.reshape(-1)).to(device)
    b_adv = torch.from_numpy(adv.reshape(-1)).to(device)
    b_ret = torch.from_numpy(ret.reshape(-1)).to(device)
    b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

    model.train()
    n_s = b_obs.shape[0]
    mb = max(256, n_s // 4)
    kl_a, vf_a, n_mb = 0.0, 0.0, 0
    for _ in range(4):
        idx = torch.randperm(n_s, device=device)
        for s0 in range(0, n_s, mb):
            sl = idx[s0:s0 + mb]
            v_new, lp_new, ent = eval_policy_actions(model, b_obs[sl], b_raw[sl])
            lr_t = (lp_new - b_logp[sl]).clamp(-5.0, 5.0)
            ratio = torch.exp(lr_t)
            pg = -torch.min(
                ratio * b_adv[sl],
                torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv[sl],
            ).mean()
            vf = 0.5 * (v_new - b_ret[sl]).pow(2).mean()
            loss = pg + vf_coef * vf - ent_coef * ent.mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            with torch.no_grad():
                kl_a += float(((ratio - 1.0) - lr_t).mean().item())
                vf_a += float(vf.item())
                n_mb += 1

    sp_brain["updates_done"] += 1
    return (
        round(kl_a / max(n_mb, 1), 4),
        round(vf_a / max(n_mb, 1), 3),
        round(float(torch.exp(model.log_std.clamp(-1.8, -0.15)).mean().item()), 3),
    )


def train_species_drill_block(
    brain_id: str,
    species_brains: dict,
    device: torch.device,
    n_updates: int,
    stage: str,
    shaping_w: float,
    progress_frac: float,
    n_envs: int,
    rollout_steps: int,
    max_t: float,
    seed_offset: int,
):
    """Train ONE individual brain/species on Stage 1 (Solo 3D Striker) or Stage 2 (1v1 Duel & Boost)."""
    sp_brain = species_brains[brain_id]
    model = sp_brain["model"]
    sp_name = sp_brain["spec"]["species"]
    roster = [sp_name, sp_name, sp_name, sp_name]
    env = VecTeam3DEnv(roster, n_envs=n_envs, max_t=max_t)
    bank = load_s1_bank(roster)
    env.set_shaping_weight(shaping_w)

    if stage == "stage1_solo":
        scenarios = [SCENARIO_1V0_EASY if i < n_envs // 2 else SCENARIO_1V0_HARD for i in range(n_envs)]
    else:
        scenarios = [SCENARIO_1V1_DUEL for _ in range(n_envs)]
    env.set_scenarios(scenarios)
    obs = env.reset_all(seed_base=seed_offset)
    obs = env.stagger_clocks()
    turn_mem = np.zeros((n_envs, N_AGENTS), dtype=np.float32)

    reset_counter = seed_offset * 10
    last_kl, last_vf, last_std = 0.0, 0.0, 0.0

    for _ in range(n_updates):
        tr_mask = np.zeros((n_envs, N_AGENTS), dtype=bool)
        if stage == "stage1_solo":
            tr_mask[:, 0] = True
        else:
            n_sp = n_envs // 2
            tr_mask[:n_sp, 0] = True
            tr_mask[:n_sp, 2] = True
            tr_mask[n_sp:, 0] = True

        n_tr = int(tr_mask.sum())
        buf_obs = np.zeros((rollout_steps, n_tr, TEAM_OBS_DIM), dtype=np.float32)
        buf_raw = np.zeros((rollout_steps, n_tr, 6), dtype=np.float32)
        buf_logp = np.zeros((rollout_steps, n_tr), dtype=np.float32)
        buf_rew = np.zeros((rollout_steps, n_tr), dtype=np.float32)
        buf_val = np.zeros((rollout_steps, n_tr), dtype=np.float32)
        buf_done = np.zeros((rollout_steps, n_tr), dtype=np.float32)

        model.eval()
        with torch.no_grad():
            for t in range(rollout_steps):
                cmds, lights = scripted_2v2_3d_cmds(obs, turn_mem)
                if stage == "stage1_solo":
                    pc, pl = passive_opponent_3d_cmds(obs[:, 2:4, :])
                    cmds[:, 2:4, :] = pc
                    lights[:, 2:4, :] = pl
                    cmds[:, 1, :] = [0.1, 0.0, 0.0, 0.25]
                else:
                    cmds[:, 1, :] = [0.1, 0.0, 0.0, 0.25]
                    cmds[:, 3, :] = [0.1, 0.0, 0.0, 0.25]

                obs_tr = obs[tr_mask]
                raw_t, act_t, val_t, logp_t = sample_policy(model, torch.from_numpy(obs_tr).to(device), deterministic=False)
                tc, tl = decode_team_actions(act_t.cpu().numpy())
                cmds[tr_mask] = tc
                lights[tr_mask] = tl

                buf_obs[t] = obs_tr
                buf_raw[t] = raw_t.cpu().numpy()
                buf_val[t] = val_t.cpu().numpy()
                buf_logp[t] = logp_t.cpu().numpy()

                env.set_cmds_lights(cmds, lights)
                mobs = env.motor_obs()
                macts = np.zeros((n_envs, N_AGENTS, MAX_MOTORS_PER), dtype=np.float32)
                for ai in range(N_AGENTS):
                    th, lay, nm = bank[ai]
                    macts[:, ai, :nm] = single_motor_forward(mobs[:, ai, :], th, lay)
                next_obs, rew, done = env.step_all(macts)

                buf_rew[t] = rew[tr_mask]
                d_grid = np.repeat((done != 0)[:, None], N_AGENTS, axis=1)
                buf_done[t] = d_grid[tr_mask].astype(np.float32)
                obs = next_obs.copy()

                for ei in np.where(done != 0)[0]:
                    reset_counter += 1
                    obs[ei] = env.reset_one(int(ei), seed=reset_counter * 131 + int(ei) * 17 + 7)
                    turn_mem[ei] = 0.0

            last_val = sample_policy(model, torch.from_numpy(obs[tr_mask]).to(device), deterministic=True)[2].cpu().numpy()

        last_kl, last_vf, last_std = _ppo_update_from_buffer(
            sp_brain, buf_obs, buf_raw, buf_logp, buf_rew, buf_val, buf_done, last_val, device, progress_frac
        )

    env.close()
    return {"kl": last_kl, "vf": last_vf, "std": last_std}


def train_stage3_squad_block(
    squad_id: str,
    squads: dict,
    species_brains: dict,
    device: torch.device,
    n_updates: int,
    shaping_w: float,
    progress_frac: float,
    n_envs: int,
    rollout_steps: int,
    max_t: float,
    rng: np.random.Generator,
    seed_offset: int,
):
    """Run n_updates of Per-Species MAPPO for a 2v2 squad (pure OR mixed-species!).

    Each teammate slot routes through its OWN species-specific tactical brain and updates its own
    dedicated PPO buffer, completely eliminating shared-brain interference in mixed squads.
    """
    sq = squads[squad_id]
    sp0, sp1 = sq["spec"]["species"]
    b0, b1 = sq["spec"]["brains"]
    active_species = [b0] if b0 == b1 else [b0, b1]

    rival_ids = [sid for sid in squads.keys() if sid != squad_id]
    rival_id = rival_ids[int(rng.integers(0, len(rival_ids)))] if rival_ids else squad_id
    r_sp0, r_sp1 = squads[rival_id]["spec"]["species"]
    r_b0, r_b1 = squads[rival_id]["spec"]["brains"]

    n_sp = max(1, int(round(n_envs * 0.25)))
    n_rival = max(1, int(round(n_envs * 0.35)))
    has_pool = len(species_brains[r_b0]["pool"]) > 0 and len(species_brains[r_b1]["pool"]) > 0
    n_lg = max(1, int(round(n_envs * 0.20))) if has_pool else 0
    if n_sp + n_rival + n_lg > n_envs:
        n_lg = max(0, n_envs - n_sp - n_rival)

    roster = [sp0, sp1, r_sp0, r_sp1]
    env = VecTeam3DEnv(roster, n_envs=n_envs, max_t=max_t)
    bank = load_s1_bank(roster)
    env.set_shaping_weight(shaping_w)

    # 60% Standard 2v2 + 15% Corner Rescue + 15% Defensive Save + 10% Low-Energy Scramble
    scenarios = []
    for i in range(n_envs):
        f = i / max(n_envs, 1)
        if f < 0.60:
            scenarios.append(SCENARIO_2V2_STD)
        elif f < 0.75:
            scenarios.append(SCENARIO_2V2_CORNER)
        elif f < 0.90:
            scenarios.append(SCENARIO_2V2_SAVE)
        else:
            scenarios.append(SCENARIO_2V2_LOW_E)
    env.set_scenarios(scenarios)
    obs = env.reset_all(seed_base=seed_offset)
    obs = env.stagger_clocks()
    turn_mem = np.zeros((n_envs, N_AGENTS), dtype=np.float32)

    snap_r0 = copy.deepcopy(species_brains[r_b0]["model"]).to(device)
    snap_r1 = copy.deepcopy(species_brains[r_b1]["model"]).to(device)
    snap_r0.eval()
    snap_r1.eval()

    # Build per-brain training masks over [n_envs, N_AGENTS]
    sp_masks = {}
    for bid in active_species:
        m = np.zeros((n_envs, N_AGENTS), dtype=bool)
        if b0 == bid:
            m[:, 0] = True
        if b1 == bid:
            m[:, 1] = True
        if r_b0 == bid:
            m[:n_sp, 2] = True
        if r_b1 == bid:
            m[:n_sp, 3] = True
        sp_masks[bid] = m

    reset_counter = seed_offset * 10
    last_kl, last_vf, last_std = 0.0, 0.0, 0.0

    for _ in range(n_updates):
        if n_lg > 0 and len(species_brains[r_b0]["pool"]) > 0 and len(species_brains[r_b1]["pool"]) > 0:
            sd0 = species_brains[r_b0]["pool"][int(rng.integers(0, len(species_brains[r_b0]["pool"])))]
            sd1 = species_brains[r_b1]["pool"][int(rng.integers(0, len(species_brains[r_b1]["pool"])))]
            snap_r0.load_state_dict({k: v.to(device) for k, v in sd0.items()})
            snap_r1.load_state_dict({k: v.to(device) for k, v in sd1.items()})
            snap_r0.eval()
            snap_r1.eval()

        bufs = {}
        for sp in active_species:
            n_tr = int(sp_masks[sp].sum())
            bufs[sp] = {
                "obs": np.zeros((rollout_steps, n_tr, TEAM_OBS_DIM), dtype=np.float32),
                "raw": np.zeros((rollout_steps, n_tr, 6), dtype=np.float32),
                "logp": np.zeros((rollout_steps, n_tr), dtype=np.float32),
                "rew": np.zeros((rollout_steps, n_tr), dtype=np.float32),
                "val": np.zeros((rollout_steps, n_tr), dtype=np.float32),
                "done": np.zeros((rollout_steps, n_tr), dtype=np.float32),
            }

        for sp_b in species_brains.values():
            sp_b["model"].eval()

        rival_models = [species_brains[r_b0]["model"], species_brains[r_b1]["model"]]
        snap_models = [snap_r0, snap_r1]

        with torch.no_grad():
            for t in range(rollout_steps):
                cmds, lights = scripted_2v2_3d_cmds(obs, turn_mem)

                # Live rival species brains on self-play + rival slices (Red slots 2, 3)
                n_live_red = n_sp + n_rival
                if n_live_red > 0:
                    rc, rl = _infer_team_pair(obs[:n_live_red, 2:4, :], rival_models, device, deterministic=False)
                    cmds[:n_live_red, 2:4, :] = rc
                    lights[:n_live_red, 2:4, :] = rl

                # Historical league snapshot species brains on n_lg slice (Red slots 2, 3)
                if n_lg > 0:
                    s0 = n_sp + n_rival
                    lc, ll = _infer_team_pair(obs[s0:s0 + n_lg, 2:4, :], snap_models, device, deterministic=False)
                    cmds[s0:s0 + n_lg, 2:4, :] = lc
                    lights[s0:s0 + n_lg, 2:4, :] = ll

                # Active training species (overwrites Blue 0,1 and any matching self-play Red slots)
                for sp in active_species:
                    mask = sp_masks[sp]
                    obs_tr = obs[mask]
                    raw_t, act_t, val_t, logp_t = sample_policy(
                        species_brains[sp]["model"], torch.from_numpy(obs_tr).to(device), deterministic=False
                    )
                    tc, tl = decode_team_actions(act_t.cpu().numpy())
                    cmds[mask] = tc
                    lights[mask] = tl
                    bufs[sp]["obs"][t] = obs_tr
                    bufs[sp]["raw"][t] = raw_t.cpu().numpy()
                    bufs[sp]["val"][t] = val_t.cpu().numpy()
                    bufs[sp]["logp"][t] = logp_t.cpu().numpy()

                env.set_cmds_lights(cmds, lights)
                mobs = env.motor_obs()
                macts = np.zeros((n_envs, N_AGENTS, MAX_MOTORS_PER), dtype=np.float32)
                for ai in range(N_AGENTS):
                    th, lay, nm = bank[ai]
                    macts[:, ai, :nm] = single_motor_forward(mobs[:, ai, :], th, lay)
                next_obs, rew, done = env.step_all(macts)

                d_grid = np.repeat((done != 0)[:, None], N_AGENTS, axis=1)
                for sp in active_species:
                    mask = sp_masks[sp]
                    bufs[sp]["rew"][t] = rew[mask]
                    bufs[sp]["done"][t] = d_grid[mask].astype(np.float32)

                obs = next_obs.copy()
                for ei in np.where(done != 0)[0]:
                    reset_counter += 1
                    obs[ei] = env.reset_one(int(ei), seed=reset_counter * 131 + int(ei) * 17 + 7)
                    turn_mem[ei] = 0.0

            last_vals = {}
            for sp in active_species:
                obs_tr = obs[sp_masks[sp]]
                last_vals[sp] = sample_policy(
                    species_brains[sp]["model"], torch.from_numpy(obs_tr).to(device), deterministic=True
                )[2].cpu().numpy()

        kls, vfs, stds = [], [], []
        for sp in active_species:
            b = bufs[sp]
            kl, vf, std = _ppo_update_from_buffer(
                species_brains[sp],
                b["obs"], b["raw"], b["logp"], b["rew"], b["val"], b["done"], last_vals[sp],
                device, progress_frac,
            )
            kls.append(kl)
            vfs.append(vf)
            stds.append(std)
        sq["updates_done"] += 1
        last_kl = round(float(np.mean(kls)), 4)
        last_vf = round(float(np.mean(vfs)), 3)
        last_std = round(float(np.mean(stds)), 3)

    env.close()
    for sp in active_species:
        sd_cpu = {k: v.detach().cpu().clone() for k, v in species_brains[sp]["model"].state_dict().items()}
        species_brains[sp]["pool"].append(sd_cpu)
        if len(species_brains[sp]["pool"]) > 6:
            species_brains[sp]["pool"].pop(0)

    return {"kl": last_kl, "vf": last_vf, "std": last_std, "rival": rival_id}


def train_all_species_league(
    out_dir: str,
    preset: str = "rd_season1",
    stage1_max_updates: int = 80,
    stage2_max_updates: int = 60,
    league_rounds: int = 6,
    updates_per_round: int = 35,
    n_envs: int = 32,
    rollout_steps: int = 256,
    max_t: float = 40.0,
    eval_matches: int = 16,
    tourney_matches_per_side: int = 12,
    resume: bool = True,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(2)
    os.makedirs(out_dir, exist_ok=True)
    ensure_falcoray_registered()

    p_cfg = PRESETS[preset]
    version_tag = p_cfg["version"]
    brain_specs = p_cfg["brains"]
    squad_specs = p_cfg["squads"]

    species_brains = {}
    for sp_spec in brain_specs:
        bid = sp_spec["id"]
        model, cfg = build_attention_brain(device, brain_type=sp_spec["brain"])
        opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]), eps=1e-5)
        species_brains[bid] = {
            "spec": sp_spec, "model": model, "opt": opt, "cfg": cfg,
            "pool": [], "updates_done": 0, "stage1_log": [], "stage2_log": [],
        }

    squads = {}
    for spec in squad_specs:
        squads[spec["id"]] = {
            "spec": spec, "updates_done": 0, "best_score": -1e9, "history": [],
        }

    state_path = os.path.join(out_dir, "league_state.pt")
    stage1_done = {s["id"]: False for s in brain_specs}
    stage2_done = {s["id"]: False for s in brain_specs}
    start_round = 1

    if resume and os.path.exists(state_path):
        ck = torch.load(state_path, map_location=device, weights_only=False)
        if ck.get("version") == version_tag and ck.get("preset", preset) == preset:
            stage1_done = ck.get("stage1_done", stage1_done)
            stage2_done = ck.get("stage2_done", stage2_done)
            start_round = int(ck.get("next_round", 1))
            for bid, sp_data in ck.get("species_brains", {}).items():
                if bid in species_brains:
                    species_brains[bid]["model"].load_state_dict(sp_data["state_dict"])
                    species_brains[bid]["opt"].load_state_dict(sp_data["opt_state"])
                    species_brains[bid]["pool"] = sp_data.get("pool", [])
                    species_brains[bid]["updates_done"] = int(sp_data.get("updates_done", 0))
                    species_brains[bid]["stage1_log"] = list(sp_data.get("stage1_log", []))
                    species_brains[bid]["stage2_log"] = list(sp_data.get("stage2_log", []))
            for sid, sdata in ck.get("squads", {}).items():
                if sid in squads:
                    squads[sid]["updates_done"] = int(sdata.get("updates_done", 0))
                    squads[sid]["best_score"] = float(sdata.get("best_score", -1e9))
                    squads[sid]["history"] = list(sdata.get("history", []))
            print(f"Resumed {preset} from {state_path} (next_round={start_round}/{league_rounds})", flush=True)

    rng = np.random.default_rng(2026 + start_round * 19)
    t0 = time.time()

    def save_state(next_round: int):
        torch.save({
            "version": version_tag,
            "preset": preset,
            "stage1_done": stage1_done,
            "stage2_done": stage2_done,
            "next_round": next_round,
            "species_brains": {
                bid: {
                    "state_dict": {k: v.detach().cpu() for k, v in sb["model"].state_dict().items()},
                    "opt_state": sb["opt"].state_dict(),
                    "pool": sb["pool"],
                    "updates_done": sb["updates_done"],
                    "stage1_log": sb["stage1_log"],
                    "stage2_log": sb["stage2_log"],
                }
                for bid, sb in species_brains.items()
            },
            "squads": {
                sid: {
                    "updates_done": sq["updates_done"],
                    "best_score": sq["best_score"],
                    "history": sq["history"],
                }
                for sid, sq in squads.items()
            },
        }, state_path)
        with open(os.path.join(out_dir, "league_metrics.json"), "w") as f:
            json.dump({
                "version": version_tag,
                "preset": preset,
                "brains": {
                    bid: {
                        "label": sb["spec"]["label"],
                        "species": sb["spec"]["species"],
                        "brain": sb["spec"]["brain"],
                        "updates_done": sb["updates_done"],
                        "stage1_log": sb["stage1_log"],
                        "stage2_log": sb["stage2_log"],
                    }
                    for bid, sb in species_brains.items()
                },
                "squads": {
                    sid: {
                        "label": sq["spec"]["label"],
                        "species": sq["spec"]["species"],
                        "brains": sq["spec"]["brains"],
                        "history": sq["history"],
                    }
                    for sid, sq in squads.items()
                },
            }, f, indent=2)

    def eval_squad_and_ckpt(sid: str, stage_label: str, diag: dict):
        sq = squads[sid]
        sp0, sp1 = sq["spec"]["species"]
        b0, b1 = sq["spec"]["brains"]
        models_pair = [species_brains[b0]["model"], species_brains[b1]["model"]]
        eval_roster = [sp0, sp1, "mako3d", "dolphin3d"]
        bank = load_s1_bank(eval_roster)
        ev = evaluate_pair_vs_bot(models_pair, eval_roster, bank, device, n_matches=eval_matches, max_t=max_t, seed_base=88000)
        sc = ev["win_rate"] * 100.0 + (ev["goals_for"] - ev["goals_against"]) * 3.0 + ev["shots"] * 1.5
        star = ""
        if sc > sq["best_score"]:
            sq["best_score"] = sc
            star = " *BEST*"
            uniq = [b0] if b0 == b1 else [b0, b1]
            torch.save({
                "version": version_tag,
                "preset": preset,
                "squad_id": sid,
                "label": sq["spec"]["label"],
                "species": [sp0, sp1],
                "brains": [b0, b1],
                "brain_types": {b: species_brains[b]["spec"]["brain"] for b in uniq},
                "updates": sq["updates_done"],
                "eval": ev,
                "species_state_dicts": {
                    b: {k: v.detach().cpu() for k, v in species_brains[b]["model"].state_dict().items()}
                    for b in uniq
                },
            }, os.path.join(out_dir, f"best_{sid}.pt"))
        row = {"stage": stage_label, "updates": sq["updates_done"], "elapsed_s": round(time.time() - t0, 1), **diag, **ev}
        sq["history"].append(row)
        print(
            f"  [{stage_label:9s}] {sq['spec']['label']:30s} (u={sq['updates_done']:3d}) | "
            f"vsBot {ev['wins']}W-{ev['draws']}D-{ev['losses']}L ({ev['goals_for']}-{ev['goals_against']}) | "
            f"sht={ev['shots']:.1f} pods={ev['blue_pods']:.1f} limp={ev['limp_pct']:4.1f}% std={diag['std']:.2f}{star}",
            flush=True,
        )

    print(f"=== BATTLEBENCH FLUID 3D [{device}] | {p_cfg['title']} ===", flush=True)

    # STAGE 1: Individual Brain Solo 3D Striker Academy
    chunk = max(1, min(20, stage1_max_updates))
    for idx, sp_spec in enumerate(brain_specs):
        bid = sp_spec["id"]
        if stage1_done.get(bid):
            continue
        print(f"\n--- Stage 1 (Solo 3D Striker Academy): {sp_spec['label']} ---", flush=True)
        done_u = 0
        while done_u < stage1_max_updates:
            step_u = min(chunk, stage1_max_updates - done_u)
            diag = train_species_drill_block(
                bid, species_brains, device, n_updates=step_u, stage="stage1_solo", shaping_w=1.0,
                progress_frac=0.10, n_envs=n_envs, rollout_steps=min(rollout_steps, 192), max_t=18.0,
                seed_offset=1000 + idx * 500 + done_u * 13,
            )
            done_u += step_u
            d_ev = eval_species_drill(species_brains[bid]["model"], sp_spec["species"], device, SCENARIO_1V0_HARD, n_matches=eval_matches, max_t=18.0)
            species_brains[bid]["stage1_log"].append({"updates": done_u, **diag, **d_ev})
            print(f"  [S1 {done_u:2d}/{stage1_max_updates}] {sp_spec['label']:26s} | 360°/Corner Goals: {d_ev['win_rate']*100:4.1f}% | wall={d_ev['wall_pct']:4.1f}% | std={diag['std']:.2f}", flush=True)
            if d_ev["win_rate"] >= 0.65:
                print(f"  >>> {sp_spec['label']} GRADUATED Stage 1 Early ({d_ev['win_rate']*100:.1f}% >= 65%)!", flush=True)
                break
        stage1_done[bid] = True
        save_state(next_round=1)

    # STAGE 2: Individual Brain 1v1 Duel & Boost Economy
    chunk2 = max(1, min(20, stage2_max_updates))
    for idx, sp_spec in enumerate(brain_specs):
        bid = sp_spec["id"]
        if stage2_done.get(bid):
            continue
        print(f"\n--- Stage 2 (1v1 Duel & Boost Economy): {sp_spec['label']} ---", flush=True)
        done_u = 0
        while done_u < stage2_max_updates:
            step_u = min(chunk2, stage2_max_updates - done_u)
            diag = train_species_drill_block(
                bid, species_brains, device, n_updates=step_u, stage="stage2_duel", shaping_w=0.90,
                progress_frac=0.25, n_envs=n_envs, rollout_steps=rollout_steps, max_t=30.0,
                seed_offset=5000 + idx * 500 + done_u * 13,
            )
            done_u += step_u
            d_ev = eval_species_drill(species_brains[bid]["model"], sp_spec["species"], device, SCENARIO_1V1_DUEL, n_matches=eval_matches, max_t=30.0)
            species_brains[bid]["stage2_log"].append({"updates": done_u, **diag, **d_ev})
            print(f"  [S2 {done_u:2d}/{stage2_max_updates}] {sp_spec['label']:26s} | 1v1 Win: {d_ev['win_rate']*100:4.1f}% ({d_ev['goals_for']}-{d_ev['goals_against']}) | pods={d_ev['pods']:.2f} | wall={d_ev['wall_pct']:4.1f}%", flush=True)
            if d_ev["win_rate"] >= 0.55 and d_ev["pods"] >= 0.80:
                print(f"  >>> {sp_spec['label']} GRADUATED Stage 2 Early!", flush=True)
                break
        stage2_done[bid] = True
        save_state(next_round=1)

    if start_round == 1:
        print("\n--- Post-Stage-2 2v2 Baseline Check ---", flush=True)
        for spec in squad_specs:
            sid = spec["id"]
            if not any(h["stage"] == "post_s2" for h in squads[sid]["history"]):
                b0, b1 = spec["brains"]
                std_avg = round(float(np.mean([
                    torch.exp(species_brains[b0]["model"].log_std.clamp(-1.8, -0.15)).mean().item(),
                    torch.exp(species_brains[b1]["model"].log_std.clamp(-1.8, -0.15)).mean().item(),
                ])), 3)
                eval_squad_and_ckpt(sid, "post_s2", {"kl": 0.0, "vf": 0.0, "std": std_avg, "rival": "none"})
        save_state(next_round=1)

    # STAGE 3: Co-Evolving 2v2 League + Tactical Scenarios
    for rnd in range(start_round, league_rounds + 1):
        prog = rnd / max(league_rounds, 1)
        shaping_w = max(0.18, 0.90 - 0.72 * prog)
        print(f"\n--- Stage 3 Co-Evolution Round {rnd}/{league_rounds} (shaping_w={shaping_w:.2f}) ---", flush=True)
        for idx, spec in enumerate(squad_specs):
            sid = spec["id"]
            diag = train_stage3_squad_block(
                sid, squads, species_brains, device, n_updates=updates_per_round, shaping_w=shaping_w,
                progress_frac=0.35 + 0.65 * prog, n_envs=n_envs, rollout_steps=rollout_steps, max_t=max_t,
                rng=rng, seed_offset=20000 + rnd * 1000 + idx * 200,
            )
            eval_squad_and_ckpt(sid, f"round_{rnd}", diag)
        save_state(next_round=rnd + 1)

    for bid, sb in species_brains.items():
        torch.save({
            "version": version_tag, "preset": preset, "brain_id": bid,
            "species_id": sb["spec"]["species"], "brain_type": sb["spec"]["brain"],
            "label": sb["spec"]["label"], "updates_done": sb["updates_done"],
            "state_dict": {k: v.detach().cpu() for k, v in sb["model"].state_dict().items()},
        }, os.path.join(out_dir, f"brain_{bid}.pt"))

    # STAGE 4: Official Round-Robin Championship Tournament
    entries = []
    for spec in squad_specs:
        sid = spec["id"]
        sp0, sp1 = spec["species"]
        b0, b1 = spec["brains"]
        best_p = os.path.join(out_dir, f"best_{sid}.pt")
        m0, _ = build_attention_brain(device, brain_type=species_brains[b0]["spec"]["brain"])
        m1 = m0 if b0 == b1 else build_attention_brain(device, brain_type=species_brains[b1]["spec"]["brain"])[0]
        if os.path.exists(best_p):
            ck = torch.load(best_p, map_location=device, weights_only=False)
            if "species_state_dicts" in ck:
                m0.load_state_dict(ck["species_state_dicts"][b0])
                if b1 != b0:
                    m1.load_state_dict(ck["species_state_dicts"][b1])
        else:
            m0.load_state_dict(species_brains[b0]["model"].state_dict())
            if b1 != b0:
                m1.load_state_dict(species_brains[b1]["model"].state_dict())
        m0.eval()
        m1.eval()
        entries.append({"id": sid, "label": spec["label"], "species": [sp0, sp1], "models": [m0, m1]})

    entries.append({
        "id": "scripted_ref",
        "label": "Scripted Ref (Mako+Dolph)",
        "species": ["mako3d", "dolphin3d"],
        "models": None,
    })

    run_championship_tournament(
        entries, device=device, out_dir=out_dir,
        matches_per_side=tourney_matches_per_side, max_t=max_t,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "trained", "rd_season1_v6"))
    ap.add_argument("--preset", choices=list(PRESETS.keys()), default="rd_season1")
    ap.add_argument("--stage1-max-updates", type=int, default=80)
    ap.add_argument("--stage2-max-updates", type=int, default=60)
    ap.add_argument("--league-rounds", type=int, default=6)
    ap.add_argument("--updates-per-round", type=int, default=35)
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--rollout-steps", type=int, default=256)
    ap.add_argument("--max-t", type=float, default=40.0)
    ap.add_argument("--eval-matches", type=int, default=16)
    ap.add_argument("--tourney-matches-per-side", type=int, default=12)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    train_all_species_league(
        out_dir=args.out_dir,
        preset=args.preset,
        stage1_max_updates=args.stage1_max_updates,
        stage2_max_updates=args.stage2_max_updates,
        league_rounds=args.league_rounds,
        updates_per_round=args.updates_per_round,
        n_envs=args.envs,
        rollout_steps=args.rollout_steps,
        max_t=args.max_t,
        eval_matches=args.eval_matches,
        tourney_matches_per_side=args.tourney_matches_per_side,
        resume=not args.no_resume,
    )
