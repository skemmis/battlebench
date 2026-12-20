"""All-Species 3-Stage Auto-Gated Skill Ladder & Co-Evolving 2v2 3D League (BattleBench Fluid 3D v4).

Upgrades every squad to the same wall-aware 172k Entity-Attention + Cross-Attention + FiLM brain
so all 5 marine organisms compete on an equal neural playing field across 4 squads:
  1. mako_dolphin  — Mako3D + Dolphin3D (Caudal Predators)
  2. falcoray_3d   — FalcoRay 3D × 2   (Twin-Hydrofoil Gliders)
  3. manta_plesio  — Manta3D + Plesio3D (High-Speed Endurance Duo)
  4. apex_hybrid   — Mako3D + FalcoRay  (Predator + Glider Hybrid)

Auto-Gated 3-Stage Skill Ladder (true gradient to climb!):
  Stage 1 — Solo 3D Striker Academy (1v0 Easy + 360° Aerial/Corner setups):
            Trains until solo_goal_rate >= 65% (or max budget).
  Stage 2 — 1v1 Duel & Boost Economy (1v1 vs live defender, varied starting energy):
            Trains until duel_win_rate >= 55% & pods/match >= 0.8 (or max budget).
  Stage 3 — Co-Evolving 2v2 All-Species League + Tactical Scenario Injection
            (60% Standard 2v2 + 15% Corner Rescue + 15% Defensive Save + 10% Low-Energy Scramble).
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
    evaluate_vs_bot,
)
from tournament_3d import ensure_falcoray_registered, run_championship_tournament


SQUAD_SPECS = [
    {"id": "mako_dolphin", "label": "Mako3D + Dolphin3D",       "species": ["mako3d", "dolphin3d"]},
    {"id": "falcoray_3d",  "label": "FalcoRay 3D",              "species": ["falcoray_3d", "falcoray_3d"]},
    {"id": "manta_plesio", "label": "Manta3D + Plesio3D",       "species": ["manta3d", "plesio3d"]},
    {"id": "apex_hybrid",  "label": "Apex Hybrid (Mako+Falco)", "species": ["mako3d", "falcoray_3d"]},
]


def build_shared_attention_brain(device: torch.device):
    """Give EVERY squad the identical 72D wall-aware Entity-Attention + Cross-Attention + FiLM brain."""
    ensure_falcoray_registered()
    brain_path = os.path.join(ROOT, "submissions", "contestant_alpha", "brain.py")
    ok, err, _, model = load_and_validate_brain(
        brain_path, {"hidden_dim": 128, "d_model": 48, "n_heads": 4}
    )
    if not ok:
        raise RuntimeError(f"Failed to load shared attention brain: {err}")
    model = model.to(device)
    cfg = {
        "lr": 2.8e-4, "gamma": 0.992, "gae_lambda": 0.95,
        "clip_eps": 0.2, "ent_coef": 0.002, "vf_coef": 0.5,
    }
    return model, cfg


@torch.no_grad()
def eval_stage_drill(
    model: nn.Module,
    species_pair: list[str],
    device: torch.device,
    scenario: int,
    n_matches: int = 16,
    max_t: float = 20.0,
    seed_base: int = 77000,
):
    """Evaluate a squad on Stage 1 (1v0 360°/Corner Striker) or Stage 2 (1v1 Duel & Boost) unseen drills."""
    model.eval()
    roster = list(species_pair) + ["mako3d", "dolphin3d"]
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
            # Park wing teammate gently in solo drills so striker #0 owns the ball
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


def train_ppo_block(
    squad_id: str,
    squads: dict,
    device: torch.device,
    n_updates: int,
    stage: str,
    shaping_w: float,
    progress_frac: float,
    n_envs: int,
    rollout_steps: int,
    max_t: float,
    rng: np.random.Generator,
    seed_offset: int,
):
    """Run n_updates of MAPPO for one squad in Stage 1 (1v0), Stage 2 (1v1), or Stage 3 (2v2 League)."""
    sq = squads[squad_id]
    model = sq["model"]
    opt = sq["opt"]
    cfg = sq["cfg"]

    rival_ids = [sid for sid in squads.keys() if sid != squad_id]
    rival_id = rival_ids[int(rng.integers(0, len(rival_ids)))] if rival_ids else squad_id
    rival_sq = squads[rival_id]

    roster = list(sq["spec"]["species"]) + list(rival_sq["spec"]["species"])
    env = VecTeam3DEnv(roster, n_envs=n_envs, max_t=max_t)
    bank = load_s1_bank(roster)
    env.set_shaping_weight(shaping_w)

    # Assign curriculum scenarios across the parallel arenas!
    if stage == "stage1_solo":
        scenarios = [SCENARIO_1V0_EASY if i < n_envs // 2 else SCENARIO_1V0_HARD for i in range(n_envs)]
    elif stage == "stage2_duel":
        scenarios = [SCENARIO_1V1_DUEL for _ in range(n_envs)]
    else:
        # Stage 3: 60% Standard 2v2 + 15% Corner Rescue + 15% Defensive Save + 10% Low-Energy Scramble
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

    snap_model = copy.deepcopy(model).to(device)
    snap_model.eval()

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

    reset_counter = seed_offset * 10
    last_kl, last_vf, last_std = 0.0, 0.0, 0.0

    for _ in range(n_updates):
        tr_mask = np.zeros((n_envs, N_AGENTS), dtype=bool)
        if stage == "stage1_solo":
            # Only striker #0 trains on solo 1v0 drills
            tr_mask[:, 0] = True
            n_sp, n_rival, n_lg = 0, 0, 0
        elif stage == "stage2_duel":
            # 50% Self-Play 1v1 (Blue 0 & Red 2 train), 50% vs Scripted 1v1 (Blue 0 trains)
            n_sp = n_envs // 2
            tr_mask[:n_sp, 0] = True
            tr_mask[:n_sp, 2] = True
            tr_mask[n_sp:, 0] = True
            n_rival, n_lg = 0, 0
        else:
            n_sp = max(1, int(round(n_envs * 0.25)))
            n_rival = max(1, int(round(n_envs * 0.35)))
            n_lg = max(1, int(round(n_envs * 0.20))) if len(sq["pool"]) > 0 else 0
            if n_sp + n_rival + n_lg > n_envs:
                n_lg = max(0, n_envs - n_sp - n_rival)
            tr_mask[:n_sp, :] = True
            tr_mask[n_sp:, 0:2] = True

        if n_lg > 0 and len(sq["pool"]) > 0:
            snap_sd = sq["pool"][int(rng.integers(0, len(sq["pool"])))]
            snap_model.load_state_dict({k: v.to(device) for k, v in snap_sd.items()})
            snap_model.eval()

        n_tr = int(tr_mask.sum())
        buf_obs = np.zeros((rollout_steps, n_tr, TEAM_OBS_DIM), dtype=np.float32)
        buf_raw = np.zeros((rollout_steps, n_tr, 6), dtype=np.float32)
        buf_logp = np.zeros((rollout_steps, n_tr), dtype=np.float32)
        buf_rew = np.zeros((rollout_steps, n_tr), dtype=np.float32)
        buf_val = np.zeros((rollout_steps, n_tr), dtype=np.float32)
        buf_done = np.zeros((rollout_steps, n_tr), dtype=np.float32)

        model.eval()
        rival_sq["model"].eval()
        with torch.no_grad():
            for t in range(rollout_steps):
                cmds, lights = scripted_2v2_3d_cmds(obs, turn_mem)

                if stage == "stage1_solo":
                    pc, pl = passive_opponent_3d_cmds(obs[:, 2:4, :])
                    cmds[:, 2:4, :] = pc
                    lights[:, 2:4, :] = pl
                    cmds[:, 1, :] = [0.1, 0.0, 0.0, 0.25]
                elif stage == "stage2_duel":
                    cmds[:, 1, :] = [0.1, 0.0, 0.0, 0.25]
                    cmds[:, 3, :] = [0.1, 0.0, 0.0, 0.25]
                else:
                    if n_rival > 0:
                        rv_obs = obs[n_sp:n_sp + n_rival, 2:4, :].reshape(-1, TEAM_OBS_DIM)
                        _, r_act, _, _ = sample_policy(rival_sq["model"], torch.from_numpy(rv_obs).to(device), deterministic=False)
                        rc, rl = decode_team_actions(r_act.cpu().numpy().reshape(n_rival, 2, 6))
                        cmds[n_sp:n_sp + n_rival, 2:4, :] = rc
                        lights[n_sp:n_sp + n_rival, 2:4, :] = rl
                    if n_lg > 0:
                        s0 = n_sp + n_rival
                        lg_obs = obs[s0:s0 + n_lg, 2:4, :].reshape(-1, TEAM_OBS_DIM)
                        _, l_act, _, _ = sample_policy(snap_model, torch.from_numpy(lg_obs).to(device), deterministic=False)
                        lc, ll = decode_team_actions(l_act.cpu().numpy().reshape(n_lg, 2, 6))
                        cmds[s0:s0 + n_lg, 2:4, :] = lc
                        lights[s0:s0 + n_lg, 2:4, :] = ll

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
                pg = -torch.min(ratio * b_adv[sl], torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv[sl]).mean()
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

        sq["updates_done"] += 1
        last_kl = round(kl_a / max(n_mb, 1), 4)
        last_vf = round(vf_a / max(n_mb, 1), 3)
        last_std = round(float(torch.exp(model.log_std.clamp(-1.8, -0.15)).mean().item()), 3)

    env.close()
    if stage == "stage3_league":
        sq["pool"].append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if len(sq["pool"]) > 6:
            sq["pool"].pop(0)
    return {"kl": last_kl, "vf": last_vf, "std": last_std, "rival": rival_id}


def train_all_species_league(
    out_dir: str,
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

    squads = {}
    for spec in SQUAD_SPECS:
        model, cfg = build_shared_attention_brain(device)
        opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]), eps=1e-5)
        squads[spec["id"]] = {
            "spec": spec, "model": model, "opt": opt, "cfg": cfg,
            "pool": [], "updates_done": 0, "best_score": -1e9, "history": [],
        }

    state_path = os.path.join(out_dir, "league_state.pt")
    stage1_done = {s["id"]: False for s in SQUAD_SPECS}
    stage2_done = {s["id"]: False for s in SQUAD_SPECS}
    start_round = 1

    if resume and os.path.exists(state_path):
        ck = torch.load(state_path, map_location=device, weights_only=False)
        stage1_done = ck.get("stage1_done", stage1_done)
        stage2_done = ck.get("stage2_done", stage2_done)
        start_round = int(ck.get("next_round", 1))
        for sid, sdata in ck.get("squads", {}).items():
            if sid in squads:
                squads[sid]["model"].load_state_dict(sdata["state_dict"])
                squads[sid]["opt"].load_state_dict(sdata["opt_state"])
                squads[sid]["pool"] = sdata.get("pool", [])
                squads[sid]["updates_done"] = int(sdata.get("updates_done", 0))
                squads[sid]["best_score"] = float(sdata.get("best_score", -1e9))
                squads[sid]["history"] = list(sdata.get("history", []))
        print(f"Resumed 3-Stage Skill Ladder League from {state_path} (next_round={start_round}/{league_rounds})", flush=True)

    rng = np.random.default_rng(2026 + start_round * 19)
    t0 = time.time()

    def save_state(next_round: int):
        torch.save({
            "stage1_done": stage1_done,
            "stage2_done": stage2_done,
            "next_round": next_round,
            "squads": {
                sid: {
                    "state_dict": {k: v.detach().cpu() for k, v in sq["model"].state_dict().items()},
                    "opt_state": sq["opt"].state_dict(),
                    "pool": sq["pool"],
                    "updates_done": sq["updates_done"],
                    "best_score": sq["best_score"],
                    "history": sq["history"],
                }
                for sid, sq in squads.items()
            },
        }, state_path)
        with open(os.path.join(out_dir, "league_metrics.json"), "w") as f:
            json.dump({
                "squads": {sid: {"label": sq["spec"]["label"], "species": sq["spec"]["species"], "history": sq["history"]} for sid, sq in squads.items()}
            }, f, indent=2)

    def eval_2v2_and_ckpt(sid: str, stage_label: str, diag: dict):
        sq = squads[sid]
        eval_roster = list(sq["spec"]["species"]) + ["mako3d", "dolphin3d"]
        bank = load_s1_bank(eval_roster)
        ev = evaluate_vs_bot(sq["model"], eval_roster, bank, device, n_matches=eval_matches, max_t=max_t, seed_base=88000)
        sc = ev["win_rate"] * 100.0 + (ev["goals_for"] - ev["goals_against"]) * 3.0 + ev["shots"] * 1.5
        star = ""
        if sc > sq["best_score"]:
            sq["best_score"] = sc
            star = " *BEST*"
            torch.save({
                "squad_id": sid, "label": sq["spec"]["label"], "species": sq["spec"]["species"],
                "updates": sq["updates_done"], "eval": ev,
                "state_dict": {k: v.detach().cpu() for k, v in sq["model"].state_dict().items()},
            }, os.path.join(out_dir, f"best_{sid}.pt"))
        row = {"stage": stage_label, "updates": sq["updates_done"], "elapsed_s": round(time.time() - t0, 1), **diag, **ev}
        sq["history"].append(row)
        print(
            f"  [{stage_label:9s}] {sq['spec']['label']:24s} (u={sq['updates_done']:3d}) | "
            f"vsBot {ev['wins']}W-{ev['draws']}D-{ev['losses']}L ({ev['goals_for']}-{ev['goals_against']}) | "
            f"sht={ev['shots']:.1f} pods={ev['blue_pods']:.1f} limp={ev['limp_pct']:4.1f}% std={diag['std']:.2f}{star}",
            flush=True,
        )

    print(f"=== ALL-SPECIES 3-STAGE AUTO-GATED SKILL LADDER [{device}] | Shared 172k Attention Brain ===", flush=True)

    # STAGE 1: Auto-Gated Solo 3D Striker Academy (1v0 Easy + 360° Aerial/Corner)
    chunk = max(1, min(20, stage1_max_updates))
    for idx, spec in enumerate(SQUAD_SPECS):
        sid = spec["id"]
        if stage1_done.get(sid):
            continue
        print(f"\n--- Stage 1 (Solo 3D Striker Academy): {spec['label']} ---", flush=True)
        done_u = 0
        while done_u < stage1_max_updates:
            step_u = min(chunk, stage1_max_updates - done_u)
            diag = train_ppo_block(
                sid, squads, device, n_updates=step_u, stage="stage1_solo", shaping_w=1.0,
                progress_frac=0.10, n_envs=n_envs, rollout_steps=min(rollout_steps, 192), max_t=18.0,
                rng=rng, seed_offset=1000 + idx * 500 + done_u * 13,
            )
            done_u += step_u
            d_ev = eval_stage_drill(squads[sid]["model"], spec["species"], device, SCENARIO_1V0_HARD, n_matches=eval_matches, max_t=18.0)
            print(f"  [S1 {done_u:2d}/{stage1_max_updates}] {spec['label']:24s} | 360°/Corner Solo Goals: {d_ev['win_rate']*100:4.1f}% | wall={d_ev['wall_pct']:4.1f}% | std={diag['std']:.2f}", flush=True)
            if d_ev["win_rate"] >= 0.65:
                print(f"  >>> {spec['label']} GRADUATED Stage 1 Early ({d_ev['win_rate']*100:.1f}% >= 65%)!", flush=True)
                break
        stage1_done[sid] = True
        save_state(next_round=1)

    # STAGE 2: Auto-Gated 1v1 Duel & Boost Economy
    chunk2 = max(1, min(20, stage2_max_updates))
    for idx, spec in enumerate(SQUAD_SPECS):
        sid = spec["id"]
        if stage2_done.get(sid):
            continue
        print(f"\n--- Stage 2 (1v1 Duel & Boost Economy): {spec['label']} ---", flush=True)
        done_u = 0
        while done_u < stage2_max_updates:
            step_u = min(chunk2, stage2_max_updates - done_u)
            diag = train_ppo_block(
                sid, squads, device, n_updates=step_u, stage="stage2_duel", shaping_w=0.90,
                progress_frac=0.25, n_envs=n_envs, rollout_steps=rollout_steps, max_t=30.0,
                rng=rng, seed_offset=5000 + idx * 500 + done_u * 13,
            )
            done_u += step_u
            d_ev = eval_stage_drill(squads[sid]["model"], spec["species"], device, SCENARIO_1V1_DUEL, n_matches=eval_matches, max_t=30.0)
            print(f"  [S2 {done_u:2d}/{stage2_max_updates}] {spec['label']:24s} | 1v1 Win: {d_ev['win_rate']*100:4.1f}% ({d_ev['goals_for']}-{d_ev['goals_against']}) | pods={d_ev['pods']:.2f} | wall={d_ev['wall_pct']:4.1f}%", flush=True)
            if d_ev["win_rate"] >= 0.55 and d_ev["pods"] >= 0.80:
                print(f"  >>> {spec['label']} GRADUATED Stage 2 Early!", flush=True)
                break
        stage2_done[sid] = True
        eval_2v2_and_ckpt(sid, "post_s2", diag)
        save_state(next_round=1)

    # STAGE 3: Co-Evolving 2v2 All-Species League + Tactical Scenarios
    for rnd in range(start_round, league_rounds + 1):
        prog = rnd / max(league_rounds, 1)
        shaping_w = max(0.18, 0.90 - 0.72 * prog)
        print(f"\n--- Stage 3 Co-Evolution Round {rnd}/{league_rounds} (shaping_w={shaping_w:.2f}, 40% Tactical Drills) ---", flush=True)
        for idx, spec in enumerate(SQUAD_SPECS):
            sid = spec["id"]
            diag = train_ppo_block(
                sid, squads, device, n_updates=updates_per_round, stage="stage3_league", shaping_w=shaping_w,
                progress_frac=0.35 + 0.65 * prog, n_envs=n_envs, rollout_steps=rollout_steps, max_t=max_t,
                rng=rng, seed_offset=20000 + rnd * 1000 + idx * 200,
            )
            eval_2v2_and_ckpt(sid, f"round_{rnd}", diag)
        save_state(next_round=rnd + 1)

    # STAGE 4: Official Round-Robin Championship Tournament
    entries = []
    for spec in SQUAD_SPECS:
        sid = spec["id"]
        best_p = os.path.join(out_dir, f"best_{sid}.pt")
        m_eval, _ = build_shared_attention_brain(device)
        if os.path.exists(best_p):
            ck = torch.load(best_p, map_location=device, weights_only=False)
            m_eval.load_state_dict(ck["state_dict"])
        else:
            m_eval.load_state_dict(squads[sid]["model"].state_dict())
        m_eval.eval()
        entries.append({"id": sid, "label": spec["label"], "species": spec["species"], "model": m_eval})

    entries.append({
        "id": "scripted_ref",
        "label": "Scripted Ref (Mako+Dolph)",
        "species": ["mako3d", "dolphin3d"],
        "model": None,
    })

    run_championship_tournament(
        entries, device=device, out_dir=out_dir,
        matches_per_side=tourney_matches_per_side, max_t=max_t,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "trained", "league3d_v4"))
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
