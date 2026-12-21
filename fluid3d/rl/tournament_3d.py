"""Official All-Species 2v2 3D Round-Robin Championship Tournament & Elo Engine.

Evaluates all trained squads (plus the role-splitting scripted reference baseline) head-to-head
across balanced unseen seeds (both Blue and Red sides) under Golden Goal Sudden-Death Overtime.
Outputs Elo ratings, head-to-head win matrix, detailed telemetry, and the Championship Final 3D replay!
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import numpy as np
import torch

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(THIS_DIR)
BENCH_DIR = os.path.join(ROOT, "bench")
for p in (THIS_DIR, BENCH_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from env3d import SPECIES_3D
from schema import validate_body_spec
from team_env3d import (
    VecTeam3DEnv,
    load_s1_bank,
    scripted_2v2_3d_cmds,
    N_AGENTS,
    N_PODS,
    MAX_MOTORS_PER,
    TEAM_OBS_DIM,
    TANK_X,
    TANK_Y,
    TANK_Z,
    GOAL_HALF_Y,
    GOAL_HALF_Z,
    BALL_R,
)
from train_s1_3d import single_motor_forward
from train_team_3d_ppo import sample_policy, decode_team_actions


def ensure_falcoray_registered():
    """Auto-discover and register all valid custom body.json submissions under fluid3d/submissions/."""
    sub_root = os.path.join(ROOT, "submissions")
    if not os.path.isdir(sub_root):
        return
    for entry in sorted(os.listdir(sub_root)):
        body_path = os.path.join(sub_root, entry, "body.json")
        if not os.path.exists(body_path):
            continue
        with open(body_path) as f:
            body_json = json.load(f)
        sp_id = body_json.get("id")
        if sp_id and sp_id in SPECIES_3D:
            continue
        ok, err, _, spec_dict = validate_body_spec(body_json)
        if ok and spec_dict is not None:
            SPECIES_3D[spec_dict["id"]] = lambda sd=spec_dict: sd


def _get_entry_models(entry: dict):
    """Return a 2-element list [model_slot0, model_slot1] or None if scripted."""
    if "models" in entry and entry["models"] is not None:
        ms = list(entry["models"])
        if len(ms) == 2 and all(m is not None for m in ms):
            return ms
    m = entry.get("model")
    if m is not None:
        return [m, m]
    return None


def _infer_team_pair(obs_pair: np.ndarray, models_pair: list, device: torch.device, deterministic: bool = True):
    """Run dedicated per-species inference for a 2-agent team (obs_pair shape: [N, 2, TEAM_OBS_DIM])."""
    n_envs = obs_pair.shape[0]
    if models_pair[0] is models_pair[1]:
        flat = obs_pair.reshape(-1, TEAM_OBS_DIM)
        _, act_t, _, _ = sample_policy(models_pair[0], torch.from_numpy(flat).to(device), deterministic=deterministic)
        return decode_team_actions(act_t.cpu().numpy().reshape(n_envs, 2, 6))
    cmds = np.zeros((n_envs, 2, 4), dtype=np.float32)
    lights = np.zeros((n_envs, 2, 2), dtype=np.float32)
    for slot in (0, 1):
        sl_obs = obs_pair[:, slot, :]
        _, act_t, _, _ = sample_policy(models_pair[slot], torch.from_numpy(sl_obs).to(device), deterministic=deterministic)
        c, l = decode_team_actions(act_t.cpu().numpy())
        cmds[:, slot, :] = c
        lights[:, slot, :] = l
    return cmds, lights


@torch.no_grad()
def play_head_to_head(
    blue_entry: dict,
    red_entry: dict,
    device: torch.device,
    n_matches: int = 12,
    max_t: float = 40.0,
    seed_base: int = 91000,
):
    """Play n_matches of blue_entry (agents 0,1) vs red_entry (agents 2,3) with Golden Goal OT."""
    ensure_falcoray_registered()
    roster = list(blue_entry["species"]) + list(red_entry["species"])
    env = VecTeam3DEnv(roster, n_envs=n_matches, max_t=max_t)
    bank = load_s1_bank(roster)
    obs = env.reset_all(seed_base=seed_base)
    turn_mem = np.zeros((n_matches, N_AGENTS), dtype=np.float32)

    m_blue = _get_entry_models(blue_entry)
    m_red = _get_entry_models(red_entry)
    if m_blue is not None:
        for m in m_blue:
            m.eval()
    if m_red is not None:
        for m in m_red:
            m.eval()

    b_shots = np.zeros(n_matches, dtype=np.int32)
    r_shots = np.zeros(n_matches, dtype=np.int32)
    scd_b = np.zeros(n_matches, dtype=np.int32)
    scd_r = np.zeros(n_matches, dtype=np.int32)
    b_limp, r_limp, total_st = 0, 0, 0

    for _ in range(int((max_t + 26.0) * 20) + 60):
        cmds, lights = scripted_2v2_3d_cmds(obs, turn_mem)
        if m_blue is not None:
            cb, lb = _infer_team_pair(obs[:, 0:2, :], m_blue, device, deterministic=True)
            cmds[:, 0:2, :] = cb
            lights[:, 0:2, :] = lb
        if m_red is not None:
            cr, lr = _infer_team_pair(obs[:, 2:4, :], m_red, device, deterministic=True)
            cmds[:, 2:4, :] = cr
            lights[:, 2:4, :] = lr

        b_limp += int((obs[:, 0:2, 14] > 0.5).sum())
        r_limp += int((obs[:, 2:4, 14] > 0.5).sum())
        total_st += n_matches * 2

        b_bd = obs[:, 0:2, 18].min(axis=1) * 500.0
        r_bd = obs[:, 2:4, 18].min(axis=1) * 500.0
        scd_b = np.maximum(0, scd_b - 1)
        scd_r = np.maximum(0, scd_r - 1)
        sb_spd = ((obs[:, 0:2, 19:22] * 250.0) * obs[:, 0:2, 25:28]).sum(axis=-1).max(axis=1)
        sr_spd = ((obs[:, 2:4, 19:22] * 250.0) * obs[:, 2:4, 25:28]).sum(axis=-1).max(axis=1)
        sb = (b_bd < 60.0) & (sb_spd > 90.0) & (scd_b == 0)
        sr = (r_bd < 60.0) & (sr_spd > 90.0) & (scd_r == 0)
        b_shots += sb.astype(np.int32)
        r_shots += sr.astype(np.int32)
        scd_b[sb] = 15
        scd_r[sr] = 15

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

    b_wins = int((st[:, 0] > st[:, 1]).sum())
    r_wins = int((st[:, 1] > st[:, 0]).sum())
    draws = int((st[:, 0] == st[:, 1]).sum())
    ot_decided = int(((st[:, 5] > max_t + 0.1) & (st[:, 0] != st[:, 1])).sum())
    return {
        "b_wins": b_wins, "r_wins": r_wins, "draws": draws, "ot_decided": ot_decided,
        "b_goals": int(st[:, 0].sum()), "r_goals": int(st[:, 1].sum()),
        "b_shots": float(b_shots.mean()), "r_shots": float(r_shots.mean()),
        "b_pods": float(st[:, 2].mean()), "r_pods": float(st[:, 3].mean()),
        "b_limp_pct": 100.0 * b_limp / max(total_st, 1),
        "r_limp_pct": 100.0 * r_limp / max(total_st, 1),
        "raw_stats": st,
    }


@torch.no_grad()
def record_final_replay(
    blue_entry: dict,
    red_entry: dict,
    device: torch.device,
    out_path: str,
    max_t: float = 40.0,
    seed_base: int = 95000,
):
    """Find the most exciting decisive match between #1 and #2 and save its full 3D replay JSON."""
    res = play_head_to_head(blue_entry, red_entry, device, n_matches=8, max_t=max_t, seed_base=seed_base)
    st = res["raw_stats"]
    # Prefer decisive matches with high total goals (or Golden Goal OT drama!)
    scores = (st[:, 0] != st[:, 1]).astype(np.float32) * 50.0 + (st[:, 0] + st[:, 1]) * 12.0 + (st[:, 5] > max_t).astype(np.float32) * 8.0
    best_i = int(np.argmax(scores))
    best_seed = seed_base + best_i * 37

    ensure_falcoray_registered()
    roster = list(blue_entry["species"]) + list(red_entry["species"])
    env = VecTeam3DEnv(roster, n_envs=1, max_t=max_t)
    bank = load_s1_bank(roster)
    obs = env.reset_all(seed_base=best_seed)
    turn_mem = np.zeros((1, N_AGENTS), dtype=np.float32)
    frames = []

    m_blue = _get_entry_models(blue_entry)
    m_red = _get_entry_models(red_entry)
    if m_blue is not None:
        for m in m_blue:
            m.eval()
    if m_red is not None:
        for m in m_red:
            m.eval()

    for _ in range(int((max_t + 26.0) * 20) + 60):
        frames.append([round(float(x), 2) for x in env.render_state(0)])
        cmds, lights = scripted_2v2_3d_cmds(obs, turn_mem)
        if m_blue is not None:
            cb, lb = _infer_team_pair(obs[:, 0:2, :], m_blue, device, deterministic=True)
            cmds[:, 0:2, :] = cb
            lights[:, 0:2, :] = lb
        if m_red is not None:
            cr, lr = _infer_team_pair(obs[:, 2:4, :], m_red, device, deterministic=True)
            cmds[:, 2:4, :] = cr
            lights[:, 2:4, :] = lr

        env.set_cmds_lights(cmds, lights)
        mobs = env.motor_obs()
        macts = np.zeros((1, N_AGENTS, MAX_MOTORS_PER), dtype=np.float32)
        for ai in range(N_AGENTS):
            th, lay, nm = bank[ai]
            macts[:, ai, :nm] = single_motor_forward(mobs[:, ai, :], th, lay)
        obs, _, done = env.step_all(macts)
        if done[0] != 0:
            frames.append([round(float(x), 2) for x in env.render_state(0)])
            break

    s0 = env.match_stats()[0]
    ot_tag = " [GOLDEN GOAL OT!]" if s0[5] > max_t + 0.1 else ""
    payload = {
        "title": f"Championship Final: {blue_entry['label']} (Blue) vs {red_entry['label']} (Red){ot_tag}",
        "roster": [
            {
                "id": sp["id"], "name": sp["name"], "team": 0 if i < 2 else 1,
                "accent": "#38bdf8" if i < 2 else "#fb7185",
                "species_accent": sp["accent"], "parts": [p["meta"] for p in sp["parts"]],
            }
            for i, sp in enumerate(env.specs)
        ],
        "tank": {"x": TANK_X, "y": TANK_Y, "z": TANK_Z, "goal_hy": GOAL_HALF_Y, "goal_hz": GOAL_HALF_Z, "ball_r": BALL_R},
        "n_pods": N_PODS,
        "stats": {
            "score_blue": int(s0[0]), "score_red": int(s0[1]),
            "blue_pods": int(s0[2]), "red_pods": int(s0[3]),
            "limp_pct": round(float(s0[4]) * 100.0, 1),
            "duration_s": round(float(s0[5]), 2),
        },
        "frames": frames,
    }
    env.close()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f)
    print(f"Recorded Championship Final -> {out_path} | Score {int(s0[0])}-{int(s0[1])} ({s0[5]:.1f}s)", flush=True)
    return payload


def run_championship_tournament(
    entries: list[dict],
    device: torch.device,
    out_dir: str,
    matches_per_side: int = 12,
    max_t: float = 40.0,
    seed_base: int = 91000,
):
    """Run a full balanced Round-Robin Championship Tournament with Elo ratings & Championship Final replay."""
    n = len(entries)
    t0 = time.time()
    print(f"\n====================================================================", flush=True)
    print(f" BATTLEBENCH FLUID 3D — ALL-SPECIES CHAMPIONSHIP TOURNAMENT", flush=True)
    print(f" Entrants: {n} | {matches_per_side*2} unseen matches/pair (Golden Goal OT)", flush=True)
    print(f"====================================================================", flush=True)

    stats = {
        e["id"]: {
            "id": e["id"], "label": e["label"], "species": list(e["species"]),
            "wins": 0, "draws": 0, "losses": 0, "ot_wins": 0,
            "goals_for": 0, "goals_against": 0,
            "shots_sum": 0.0, "pods_sum": 0.0, "limp_sum": 0.0, "series": 0,
        }
        for e in entries
    }
    matrix = {e["id"]: {} for e in entries}
    match_records = []  # (id_a, id_b, a_wins, b_wins, draws)

    pair_idx = 0
    for i in range(n):
        for j in range(i + 1, n):
            ea, eb = entries[i], entries[j]
            pair_idx += 1
            sd1 = seed_base + pair_idx * 500
            sd2 = seed_base + pair_idx * 500 + 250
            r1 = play_head_to_head(ea, eb, device, n_matches=matches_per_side, max_t=max_t, seed_base=sd1)
            r2 = play_head_to_head(eb, ea, device, n_matches=matches_per_side, max_t=max_t, seed_base=sd2)

            a_w = r1["b_wins"] + r2["r_wins"]
            b_w = r1["r_wins"] + r2["b_wins"]
            dr = r1["draws"] + r2["draws"]
            a_gf = r1["b_goals"] + r2["r_goals"]
            b_gf = r1["r_goals"] + r2["b_goals"]
            ot = r1["ot_decided"] + r2["ot_decided"]

            sa, sb = stats[ea["id"]], stats[eb["id"]]
            sa["wins"] += a_w; sa["losses"] += b_w; sa["draws"] += dr
            sb["wins"] += b_w; sb["losses"] += a_w; sb["draws"] += dr
            sa["goals_for"] += a_gf; sa["goals_against"] += b_gf
            sb["goals_for"] += b_gf; sb["goals_against"] += a_gf
            sa["shots_sum"] += 0.5 * (r1["b_shots"] + r2["r_shots"]); sa["series"] += 1
            sb["shots_sum"] += 0.5 * (r1["r_shots"] + r2["b_shots"]); sb["series"] += 1
            sa["pods_sum"] += 0.5 * (r1["b_pods"] + r2["r_pods"])
            sb["pods_sum"] += 0.5 * (r1["r_pods"] + r2["b_pods"])
            sa["limp_sum"] += 0.5 * (r1["b_limp_pct"] + r2["r_limp_pct"])
            sb["limp_sum"] += 0.5 * (r1["r_limp_pct"] + r2["b_limp_pct"])

            matrix[ea["id"]][eb["id"]] = f"{a_w}W-{dr}D-{b_w}L ({a_gf}-{b_gf})"
            matrix[eb["id"]][ea["id"]] = f"{b_w}W-{dr}D-{a_w}L ({b_gf}-{a_gf})"
            match_records.append((ea["id"], eb["id"], a_w, b_w, dr))
            print(
                f"  {ea['label']:22s} vs {eb['label']:22s} | "
                f"{a_w:2d}W-{dr:2d}D-{b_w:2d}L | Goals {a_gf:2d}-{b_gf:2d} | OT decided: {ot}",
                flush=True,
            )

    # Compute stable iterative Elo ratings (centered at 1500)
    elo = {e["id"]: 1500.0 for e in entries}
    for _ in range(80):
        delta = {e["id"]: 0.0 for e in entries}
        for ida, idb, aw, bw, dr in match_records:
            tot = aw + bw + dr
            if tot <= 0:
                continue
            exp_a = 1.0 / (1.0 + 10.0 ** ((elo[idb] - elo[ida]) / 400.0))
            # Strict Draws-as-Loss or 0.5 draw in Elo? Use standard 0.5 for draw in Elo, strict Win% in table
            sc_a = (aw + 0.5 * dr) / tot
            k = 24.0
            delta[ida] += k * (sc_a - exp_a)
            delta[idb] += k * ((1.0 - sc_a) - (1.0 - exp_a))
        for k_id in elo:
            elo[k_id] += delta[k_id] * 0.25
    mean_elo = sum(elo.values()) / max(len(elo), 1)
    for k_id in elo:
        elo[k_id] = round(elo[k_id] - mean_elo + 1500.0, 1)

    standings = []
    for e in entries:
        s = stats[e["id"]]
        tot = max(1, s["wins"] + s["draws"] + s["losses"])
        ser = max(1, s["series"])
        standings.append({
            "id": s["id"], "label": s["label"], "species": s["species"],
            "elo": elo[s["id"]],
            "wins": s["wins"], "draws": s["draws"], "losses": s["losses"],
            "strict_win_pct": round(100.0 * s["wins"] / tot, 1),
            "goals_for": s["goals_for"], "goals_against": s["goals_against"],
            "goal_diff": s["goals_for"] - s["goals_against"],
            "shots_per_match": round(s["shots_sum"] / ser, 2),
            "pods_per_match": round(s["pods_sum"] / ser, 2),
            "limp_pct": round(s["limp_sum"] / ser, 1),
        })
    standings.sort(key=lambda x: (-x["elo"], -x["wins"], -x["goal_diff"]))

    print(f"\n=== FINAL CHAMPIONSHIP STANDINGS ({time.time()-t0:.1f}s) ===", flush=True)
    for rk, row in enumerate(standings, 1):
        print(
            f"  #{rk} {row['label']:24s} | Elo {row['elo']:6.1f} | "
            f"{row['wins']:2d}W-{row['draws']:2d}D-{row['losses']:2d}L ({row['strict_win_pct']:4.1f}%) | "
            f"GD {row['goal_diff']:+3d} ({row['goals_for']}-{row['goals_against']}) | "
            f"Sht {row['shots_per_match']:.2f} | Pods {row['pods_per_match']:.2f} | Limp {row['limp_pct']:4.1f}%",
            flush=True,
        )

    # Record Championship Final replay (#1 vs #2)
    by_id = {e["id"]: e for e in entries}
    final_path = os.path.join(out_dir, "championship_final_replay.json")
    if len(standings) >= 2:
        record_final_replay(by_id[standings[0]["id"]], by_id[standings[1]["id"]], device, final_path, max_t=max_t)

    result = {
        "matches_per_pair": matches_per_side * 2,
        "golden_goal_ot": True,
        "standings": standings,
        "head_to_head": matrix,
        "championship_final_replay": final_path,
    }
    res_path = os.path.join(out_dir, "tournament_results.json")
    with open(res_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved tournament results -> {res_path}", flush=True)
    return result
