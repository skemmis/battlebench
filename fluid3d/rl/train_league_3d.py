"""All-Species Co-Evolving 2v2 3D GPU MAPPO League Trainer (BattleBench Fluid 3D).

Trains ALL 5 certified 3D marine organisms together inside ONE sleep-proof, auto-resuming
co-evolving league across 4 distinct squads:
  1. mako_dolphin  — Mako3D + Dolphin3D (Caudal Predators · FiLM-ResNet)
  2. falcoray_3d   — FalcoRay 3D × 2   (Twin-Hydrofoil Gliders · 172k Entity-Attention)
  3. manta_plesio  — Manta3D + Plesio3D (Endurance Wings & 4-Flipper · FiLM-ResNet)
  4. apex_hybrid   — Mako3D + FalcoRay  (Predator + Glider Hybrid · FiLM-ResNet)

Pipeline:
  Stage 1 — Per-Squad Striker & Boost Warm-Up (open-field striking + boost-pod economy)
  Stage 2 — Co-Evolving Multi-Species League Rounds (squads rotate & battle each other's
            latest checkpoints + historical league pool + self-play + role-splitting bot)
  Stage 3 — Official All-Species Round-Robin Championship Tournament (balanced unseen seeds,
            Golden Goal Sudden-Death Overtime, Elo ratings, Head-to-Head Matrix, and
            Championship Final 3D replay export!)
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

from team_env3d import (
    VecTeam3DEnv,
    load_s1_bank,
    scripted_2v2_3d_cmds,
    passive_opponent_3d_cmds,
    N_AGENTS,
    MAX_MOTORS_PER,
    TEAM_OBS_DIM,
)
from train_s1_3d import single_motor_forward
from train_team_3d_ppo import (
    TacticalBrain3D,
    load_contestant_or_baseline,
    sample_policy,
    eval_policy_actions,
    decode_team_actions,
    evaluate_vs_bot,
)
from tournament_3d import ensure_falcoray_registered, run_championship_tournament


SQUAD_SPECS = [
    {
        "id": "mako_dolphin",
        "label": "Mako3D + Dolphin3D",
        "species": ["mako3d", "dolphin3d"],
        "submission": None,
    },
    {
        "id": "falcoray_3d",
        "label": "FalcoRay 3D (172k)",
        "species": ["falcoray_3d", "falcoray_3d"],
        "submission": os.path.join(ROOT, "submissions", "contestant_alpha"),
    },
    {
        "id": "manta_plesio",
        "label": "Manta3D + Plesio3D",
        "species": ["manta3d", "plesio3d"],
        "submission": None,
    },
    {
        "id": "apex_hybrid",
        "label": "Apex Hybrid (Mako+Falco)",
        "species": ["mako3d", "falcoray_3d"],
        "submission": None,
    },
]


def build_squad_model(spec: dict, device: torch.device):
    ensure_falcoray_registered()
    if spec["submission"]:
        model, _, mappo_cfg, _ = load_contestant_or_baseline(spec["submission"], None)
    else:
        model = TacticalBrain3D(TEAM_OBS_DIM, act_dim=6, hidden_dim=128)
        mappo_cfg = {
            "lr": 3e-4, "gamma": 0.992, "gae_lambda": 0.95,
            "clip_eps": 0.2, "ent_coef": 0.002, "vf_coef": 0.5,
        }
    model = model.to(device)
    mappo_cfg["ent_coef"] = min(float(mappo_cfg["ent_coef"]), 0.0025)
    return model, mappo_cfg


def train_squad_block(
    squad_id: str,
    squads: dict,
    device: torch.device,
    n_updates: int,
    phase: str,
    shaping_w: float,
    progress_frac: float,
    n_envs: int,
    rollout_steps: int,
    max_t: float,
    rng: np.random.Generator,
    seed_offset: int,
):
    """Run n_updates of MAPPO for one squad, battling rival squads + self-play + historical snapshots + bot."""
    sq = squads[squad_id]
    model = sq["model"]
    opt = sq["opt"]
    cfg = sq["cfg"]

    rival_ids = [sid for sid in squads.keys() if sid != squad_id]
    # Pick a live rival species roster for the rival-slice of parallel arenas!
    rival_id = rival_ids[int(rng.integers(0, len(rival_ids)))] if rival_ids else squad_id
    rival_sq = squads[rival_id]

    # Blue = this squad, Red = rival squad (for cross-species co-evolution!)
    roster = list(sq["spec"]["species"]) + list(rival_sq["spec"]["species"])
    env = VecTeam3DEnv(roster, n_envs=n_envs, max_t=max_t)
    bank = load_s1_bank(roster)
    env.set_shaping_weight(shaping_w)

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

    for u in range(1, n_updates + 1):
        if phase == "warmup":
            n_passive = max(1, int(round(n_envs * 0.75)))
            n_sp, n_rival, n_lg = 0, 0, 0
        else:
            n_passive = 0
            n_sp = max(1, int(round(n_envs * 0.25)))
            n_rival = max(1, int(round(n_envs * 0.35)))
            n_lg = max(1, int(round(n_envs * 0.20))) if len(sq["pool"]) > 0 else 0
            if n_sp + n_rival + n_lg > n_envs:
                n_lg = max(0, n_envs - n_sp - n_rival)

        if n_lg > 0 and len(sq["pool"]) > 0:
            snap_sd = sq["pool"][int(rng.integers(0, len(sq["pool"])))]
            snap_model.load_state_dict({k: v.to(device) for k, v in snap_sd.items()})
            snap_model.eval()

        # Note: Self-Play trains Blue+Red only when roster is symmetric, or Blue in cross-species envs
        tr_mask = np.zeros((n_envs, N_AGENTS), dtype=bool)
        if n_sp > 0:
            tr_mask[:n_sp, :] = True
        tr_mask[n_sp:, 0:2] = True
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

                if n_passive > 0:
                    pc, pl = passive_opponent_3d_cmds(obs[:n_passive, 2:4, :])
                    cmds[:n_passive, 2:4, :] = pc
                    lights[:n_passive, 2:4, :] = pl

                # Live cross-species rival controls Red in [n_sp .. n_sp + n_rival)
                if n_rival > 0:
                    rv_obs = obs[n_sp:n_sp + n_rival, 2:4, :].reshape(-1, TEAM_OBS_DIM)
                    _, r_act, _, _ = sample_policy(rival_sq["model"], torch.from_numpy(rv_obs).to(device), deterministic=False)
                    rc, rl = decode_team_actions(r_act.cpu().numpy().reshape(n_rival, 2, 6))
                    cmds[n_sp:n_sp + n_rival, 2:4, :] = rc
                    lights[n_sp:n_sp + n_rival, 2:4, :] = rl

                # Historical snapshot controls Red in [n_sp + n_rival .. n_sp + n_rival + n_lg)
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

        # GAE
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
    # Save historical snapshot
    sq["pool"].append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    if len(sq["pool"]) > 6:
        sq["pool"].pop(0)
    return {"kl": last_kl, "vf": last_vf, "std": last_std, "rival": rival_id}


def train_all_species_league(
    out_dir: str,
    warmup_updates: int = 80,
    league_rounds: int = 8,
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
        model, cfg = build_squad_model(spec, device)
        opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]), eps=1e-5)
        squads[spec["id"]] = {
            "spec": spec, "model": model, "opt": opt, "cfg": cfg,
            "pool": [], "updates_done": 0, "best_score": -1e9, "history": [],
        }

    state_path = os.path.join(out_dir, "league_state.pt")
    warmup_done = {s["id"]: False for s in SQUAD_SPECS}
    start_round = 1

    if resume and os.path.exists(state_path):
        ck = torch.load(state_path, map_location=device, weights_only=False)
        warmup_done = ck.get("warmup_done", warmup_done)
        start_round = int(ck.get("next_round", 1))
        for sid, sdata in ck.get("squads", {}).items():
            if sid in squads:
                squads[sid]["model"].load_state_dict(sdata["state_dict"])
                squads[sid]["opt"].load_state_dict(sdata["opt_state"])
                squads[sid]["pool"] = sdata.get("pool", [])
                squads[sid]["updates_done"] = int(sdata.get("updates_done", 0))
                squads[sid]["best_score"] = float(sdata.get("best_score", -1e9))
                squads[sid]["history"] = list(sdata.get("history", []))
        print(f"Resumed All-Species League from {state_path} (next_round={start_round}/{league_rounds})", flush=True)

    rng = np.random.default_rng(2026 + start_round * 13)
    t0 = time.time()

    def save_state(next_round: int):
        torch.save({
            "warmup_done": warmup_done,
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

    def eval_and_checkpoint(sid: str, stage_label: str, diag: dict):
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
            f"  [{stage_label:8s}] {sq['spec']['label']:24s} (u={sq['updates_done']:3d}) | "
            f"vsBot {ev['wins']}W-{ev['draws']}D-{ev['losses']}L ({ev['goals_for']}-{ev['goals_against']}) | "
            f"sht={ev['shots']:.1f} pods={ev['blue_pods']:.1f} limp={ev['limp_pct']:4.1f}% std={diag['std']:.2f}{star}",
            flush=True,
        )

    print(f"=== ALL-SPECIES CO-EVOLVING 3D LEAGUE [{device}] | {len(SQUAD_SPECS)} Squads | {warmup_updates}w + {league_rounds}x{updates_per_round}l ===", flush=True)

    # STAGE 1: Per-Squad Striker & Boost Warm-Up
    for idx, spec in enumerate(SQUAD_SPECS):
        sid = spec["id"]
        if warmup_done.get(sid):
            continue
        diag = train_squad_block(
            sid, squads, device, n_updates=warmup_updates, phase="warmup", shaping_w=1.0,
            progress_frac=0.15, n_envs=n_envs, rollout_steps=rollout_steps, max_t=max_t,
            rng=rng, seed_offset=1000 + idx * 500,
        )
        warmup_done[sid] = True
        eval_and_checkpoint(sid, "warmup", diag)
        save_state(next_round=1)

    # STAGE 2: Co-Evolving Multi-Species League Rounds
    for rnd in range(start_round, league_rounds + 1):
        prog = rnd / max(league_rounds, 1)
        shaping_w = max(0.15, 1.0 - 0.85 * prog)
        print(f"\n--- Co-Evolution Round {rnd}/{league_rounds} (shaping_w={shaping_w:.2f}) ---", flush=True)
        for idx, spec in enumerate(SQUAD_SPECS):
            sid = spec["id"]
            diag = train_squad_block(
                sid, squads, device, n_updates=updates_per_round, phase="league", shaping_w=shaping_w,
                progress_frac=0.20 + 0.80 * prog, n_envs=n_envs, rollout_steps=rollout_steps, max_t=max_t,
                rng=rng, seed_offset=10000 + rnd * 1000 + idx * 200,
            )
            eval_and_checkpoint(sid, f"round_{rnd}", diag)
        save_state(next_round=rnd + 1)

    # STAGE 3: Official Round-Robin Championship Tournament (using each squad's best checkpoint!)
    entries = []
    for spec in SQUAD_SPECS:
        sid = spec["id"]
        best_p = os.path.join(out_dir, f"best_{sid}.pt")
        m_eval, _ = build_squad_model(spec, device)
        if os.path.exists(best_p):
            ck = torch.load(best_p, map_location=device, weights_only=False)
            m_eval.load_state_dict(ck["state_dict"])
        else:
            m_eval.load_state_dict(squads[sid]["model"].state_dict())
        m_eval.eval()
        entries.append({"id": sid, "label": spec["label"], "species": spec["species"], "model": m_eval})

    # Include the Role-Split Scripted Reference Baseline as an official tournament entrant!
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
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "trained", "league3d"))
    ap.add_argument("--warmup-updates", type=int, default=80)
    ap.add_argument("--league-rounds", type=int, default=8)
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
        warmup_updates=args.warmup_updates,
        league_rounds=args.league_rounds,
        updates_per_round=args.updates_per_round,
        n_envs=args.envs,
        rollout_steps=args.rollout_steps,
        max_t=args.max_t,
        eval_matches=args.eval_matches,
        tourney_matches_per_side=args.tourney_matches_per_side,
        resume=not args.no_resume,
    )
