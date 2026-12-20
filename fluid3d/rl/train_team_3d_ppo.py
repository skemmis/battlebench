"""2v2 3D Underwater Soccer MAPPO League Trainer (BattleBench Fluid 3D — GPU & CPU).

Supports BOTH reference squads (Mako3D + Dolphin3D / Manta3D + Plesio3D) AND any BattleBench 3D
contestant submission directory (body.json + custom ContestantBrain3D brain.py + config.json)!

Key V4 features built in:
  - Frozen certified Stage-1 3D Motor Cortices (*_s1_3d.json) -> zero free lunches
  - Strict Draws-as-Loss terminal match scoring (Win +10, Draw -10, Loss -10)
  - 3-Phase Anti-Local-Maxima League (vs Scripted 3D Bot -> Mixed Self-Play + Historical League Pool)
  - Full Drive-safe auto-checkpointing & --resume support (model + optimizer + league snapshots)
  - Live unseen-seed W-D-L evaluation, boost pod / limp % / bioluminescent light telemetry
  - Automatic best-match 3D replay export ready for our Zero-CDN 3D Aquarium Viewer!
"""
import argparse
import copy
import json
import math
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

from env3d import SPECIES_3D
from schema import validate_body_spec, load_and_validate_brain
from team_env3d import (
    VecTeam3DEnv,
    load_s1_bank,
    scripted_2v2_3d_cmds,
    passive_opponent_3d_cmds,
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

TEAM_CKPT_DIR = os.path.join(ROOT, "trained", "team3d")
os.makedirs(TEAM_CKPT_DIR, exist_ok=True)


def _ortho(layer, gain=1.0):
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class TacticalBrain3D(nn.Module):
    """Default Reference FiLM-Residual 3D Tactical Policy + Value Network (68D -> 6D)."""

    def __init__(self, obs_dim: int = TEAM_OBS_DIM, act_dim: int = 6, hidden_dim: int = 128):
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden = hidden_dim
        self.act_dim = act_dim
        self.enc = nn.Sequential(
            _ortho(nn.Linear(obs_dim, hidden_dim), math.sqrt(2.0)),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.res1 = nn.Sequential(
            _ortho(nn.Linear(hidden_dim, hidden_dim), math.sqrt(2.0)),
            nn.SiLU(),
            _ortho(nn.Linear(hidden_dim, hidden_dim), 0.7),
        )
        self.res2 = nn.Sequential(
            _ortho(nn.Linear(hidden_dim, hidden_dim), math.sqrt(2.0)),
            nn.SiLU(),
            _ortho(nn.Linear(hidden_dim, hidden_dim), 0.7),
        )
        self.actor_head = _ortho(nn.Linear(hidden_dim, act_dim), 0.15)
        with torch.no_grad():
            if act_dim >= 4:
                self.actor_head.bias[0] = 0.55   # gentle forward-swimming prior
                self.actor_head.bias[3] = 0.55   # brisk effort prior
        self.critic_head = _ortho(nn.Linear(hidden_dim, 1), 1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.55))

    def forward(self, obs: torch.Tensor):
        h = self.enc(obs)
        h = h + self.res1(h)
        h = h + self.res2(h)
        return self.actor_head(h), self.critic_head(h).squeeze(-1)


def sample_policy(model: nn.Module, obs_t: torch.Tensor, deterministic: bool = False):
    mean, val = model(obs_t)
    std = torch.exp(model.log_std.clamp(-1.8, -0.15))
    if deterministic:
        raw = mean
        act = torch.tanh(raw)
        return raw, act, val, torch.zeros_like(val)
    dist = torch.distributions.Normal(mean, std)
    raw = dist.sample()
    act = torch.tanh(raw)
    logp = dist.log_prob(raw).sum(-1) - torch.log(1.0 - act.pow(2) + 1e-6).sum(-1)
    return raw, act, val, logp


def eval_policy_actions(model: nn.Module, obs_t: torch.Tensor, raw: torch.Tensor):
    mean, val = model(obs_t)
    std = torch.exp(model.log_std.clamp(-1.8, -0.15))
    dist = torch.distributions.Normal(mean, std)
    act = torch.tanh(raw)
    logp = dist.log_prob(raw).sum(-1) - torch.log(1.0 - act.pow(2) + 1e-6).sum(-1)
    ent = dist.entropy().sum(-1)
    return val, logp, ent


def decode_team_actions(act_np: np.ndarray):
    """Map (..., 6) tanh actions -> cmds (..., 4) [fwd, yaw, pitch, effort] + lights (..., 2)."""
    cmds = np.empty(act_np.shape[:-1] + (4,), dtype=np.float32)
    cmds[..., 0] = act_np[..., 0]
    cmds[..., 1] = act_np[..., 1]
    cmds[..., 2] = act_np[..., 2]
    cmds[..., 3] = 0.25 + 0.75 * (0.5 * (act_np[..., 3] + 1.0))
    lights = act_np[..., 4:6].astype(np.float32)
    return cmds, lights


def load_contestant_or_baseline(submission_dir: str | None, roster_override: list[str] | None):
    """Returns (model, roster_ids, mappo_cfg, label)."""
    mappo_cfg = {
        "lr": 3e-4, "gamma": 0.992, "gae_lambda": 0.95,
        "clip_eps": 0.2, "ent_coef": 0.002, "vf_coef": 0.5,
    }
    if submission_dir:
        sub_dir = os.path.abspath(submission_dir)
        with open(os.path.join(sub_dir, "body.json")) as f:
            body_json = json.load(f)
        ok_b, err_b, _, spec_dict = validate_body_spec(body_json)
        if not ok_b:
            raise ValueError(f"Invalid contestant body.json: {err_b}")
        sp_id = spec_dict["id"]
        SPECIES_3D[sp_id] = lambda sd=spec_dict: sd

        with open(os.path.join(sub_dir, "config.json")) as f:
            cfg = json.load(f)
        mappo_cfg.update(cfg.get("mappo", {}))

        ok_br, err_br, rep_br, model = load_and_validate_brain(
            os.path.join(sub_dir, "brain.py"), cfg.get("brain_kwargs", {})
        )
        if not ok_br:
            raise ValueError(f"Invalid contestant brain.py: {err_br}")

        opp = roster_override[2:4] if (roster_override and len(roster_override) == 4) else ["mako3d", "dolphin3d"]
        roster = [sp_id, sp_id, opp[0], opp[1]]
        label = f"{spec_dict['name']} ({rep_br['n_params']:,}p)"
        return model, roster, mappo_cfg, label

    roster = roster_override or ["mako3d", "dolphin3d", "mako3d", "dolphin3d"]
    model = TacticalBrain3D(TEAM_OBS_DIM, act_dim=6, hidden_dim=128)
    n_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, roster, mappo_cfg, f"Baseline FiLM-ResNet ({n_p:,}p)"


@torch.no_grad()
def evaluate_vs_bot(
    model: nn.Module,
    roster: list[str],
    bank,
    device: torch.device,
    n_matches: int = 24,
    max_t: float = 40.0,
    seed_base: int = 88000,
    record_best_path: str | None = None,
    match_title: str = "2v2 3D GPU MAPPO Champion vs Scripted 3D Squad",
):
    model.eval()
    env = VecTeam3DEnv(roster, n_envs=n_matches, max_t=max_t)
    obs = env.reset_all(seed_base=seed_base)
    turn_mem = np.zeros((n_matches, N_AGENTS), dtype=np.float32)
    light_samples = []
    blue_touches = np.zeros(n_matches, dtype=np.int32)
    blue_shots = np.zeros(n_matches, dtype=np.int32)
    touch_cd = np.zeros(n_matches, dtype=np.int32)
    shot_cd = np.zeros(n_matches, dtype=np.int32)

    for _ in range(int((max_t + 26.0) * 20) + 80):
        cmds, lights = scripted_2v2_3d_cmds(obs, turn_mem)
        b_obs = obs[:, 0:2, :].reshape(-1, TEAM_OBS_DIM)
        _, act_t, _, _ = sample_policy(model, torch.from_numpy(b_obs).to(device), deterministic=True)
        c_b, l_b = decode_team_actions(act_t.cpu().numpy().reshape(n_matches, 2, 6))
        cmds[:, 0:2, :] = c_b
        lights[:, 0:2, :] = l_b
        light_samples.append(l_b)

        b_bd = obs[:, 0:2, 18].min(axis=1) * 500.0
        touch_cd = np.maximum(0, touch_cd - 1)
        tb = (b_bd < 42.0) & (touch_cd == 0)
        blue_touches += tb.astype(np.int32)
        touch_cd[tb] = 6

        bv_b = obs[:, 0:2, 19:22] * 250.0
        eg_b = obs[:, 0:2, 25:28]
        shot_spd = (bv_b * eg_b).sum(axis=-1).max(axis=1)
        shot_cd = np.maximum(0, shot_cd - 1)
        sb = (b_bd < 60.0) & (shot_spd > 90.0) & (shot_cd == 0)
        blue_shots += sb.astype(np.int32)
        shot_cd[sb] = 15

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
    gf = int(st[:, 0].sum())
    ga = int(st[:, 1].sum())
    l_all = np.concatenate(light_samples, axis=0)
    light_std = float(l_all.std())

    res = {
        "wins": wins, "draws": draws, "losses": losses,
        "win_rate": round(wins / max(n_matches, 1), 3),
        "goals_for": gf, "goals_against": ga,
        "touches": round(float(blue_touches.mean()), 2),
        "shots": round(float(blue_shots.mean()), 2),
        "blue_pods": round(float(st[:, 2].mean()), 2),
        "red_pods": round(float(st[:, 3].mean()), 2),
        "limp_pct": round(float(st[:, 4].mean() * 100.0), 1),
        "light_std": round(light_std, 3),
    }

    if record_best_path:
        best_i = int(np.argmax((st[:, 0] - st[:, 1]) * 30 + st[:, 0] * 12 + st[:, 2]))
        best_seed = seed_base + best_i * 37
        record_trained_match(model, roster, bank, device, best_seed, max_t, record_best_path, match_title)

    return res


@torch.no_grad()
def record_trained_match(
    model: nn.Module,
    roster: list[str],
    bank,
    device: torch.device,
    seed: int,
    max_t: float,
    out_path: str,
    title: str,
):
    model.eval()
    env = VecTeam3DEnv(roster, n_envs=1, max_t=max_t)
    obs = env.reset_all(seed_base=seed)
    turn_mem = np.zeros((1, N_AGENTS), dtype=np.float32)
    frames = []

    for _ in range(int((max_t + 26.0) * 20) + 120):
        frames.append([round(float(x), 2) for x in env.render_state(0)])
        cmds, lights = scripted_2v2_3d_cmds(obs, turn_mem)
        b_obs = obs[:, 0:2, :].reshape(-1, TEAM_OBS_DIM)
        _, act_t, _, _ = sample_policy(model, torch.from_numpy(b_obs).to(device), deterministic=True)
        c_b, l_b = decode_team_actions(act_t.cpu().numpy().reshape(1, 2, 6))
        cmds[:, 0:2, :] = c_b
        lights[:, 0:2, :] = l_b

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

    st = env.match_stats()[0]
    payload = {
        "title": title,
        "roster": [
            {
                "id": sp["id"],
                "name": sp["name"],
                "team": 0 if i < 2 else 1,
                "accent": "#38bdf8" if i < 2 else "#fb7185",
                "species_accent": sp["accent"],
                "parts": [p["meta"] for p in sp["parts"]],
            }
            for i, sp in enumerate(env.specs)
        ],
        "tank": {
            "x": TANK_X, "y": TANK_Y, "z": TANK_Z,
            "goal_hy": GOAL_HALF_Y, "goal_hz": GOAL_HALF_Z,
            "ball_r": BALL_R,
        },
        "n_pods": N_PODS,
        "stats": {
            "score_blue": int(st[0]),
            "score_red": int(st[1]),
            "blue_pods": int(st[2]),
            "red_pods": int(st[3]),
            "limp_pct": round(float(st[4]) * 100.0, 1),
        },
        "frames": frames,
    }
    env.close()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f)


def train_2v2_mappo(
    submission_dir: str | None = None,
    roster_override: list[str] | None = None,
    n_envs: int = 32,
    updates: int = 600,
    rollout_steps: int = 256,
    max_t: float = 40.0,
    out_dir: str = TEAM_CKPT_DIR,
    eval_every: int = 20,
    save_every: int = 20,
    eval_matches: int = 24,
    warmup_frac: float = 0.22,
    resume_path: str | None = None,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(2)

    os.makedirs(out_dir, exist_ok=True)
    model, roster, mappo_cfg, label = load_contestant_or_baseline(submission_dir, roster_override)
    model = model.to(device)
    lr0 = float(mappo_cfg["lr"])
    gamma = float(mappo_cfg["gamma"])
    lam = float(mappo_cfg["gae_lambda"])
    clip_eps = float(mappo_cfg["clip_eps"])
    ent_coef0 = min(float(mappo_cfg["ent_coef"]), 0.0025)
    vf_coef = float(mappo_cfg["vf_coef"])

    opt = torch.optim.Adam(model.parameters(), lr=lr0, eps=1e-5)

    start_upd = 1
    best_score = -1e9
    history = []
    league_pool: list[dict] = []  # Frozen historical CPU state_dicts for anti-forgetting league!

    latest_ckpt = resume_path or os.path.join(out_dir, "latest.pt")
    if os.path.exists(latest_ckpt):
        ck = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        if "opt_state" in ck:
            opt.load_state_dict(ck["opt_state"])
        start_upd = int(ck.get("update", 0)) + 1
        best_score = float(ck.get("best_score", -1e9))
        history = list(ck.get("history", []))
        league_pool = list(ck.get("league_pool", []))
        print(f"Resumed cleanly from {latest_ckpt} at update {start_upd}/{updates} (best_score={best_score:.2f}, pool={len(league_pool)})", flush=True)

    env = VecTeam3DEnv(roster, n_envs=n_envs, max_t=max_t)
    bank = load_s1_bank(roster)
    snap_model = copy.deepcopy(model).to(device)
    snap_model.eval()

    warmup_upds = max(1, int(round(updates * warmup_frac)))
    print(
        f"=== 2v2 3D GPU/CPU MAPPO League v2 [{device}] | {label} | roster={roster} | "
        f"envs={n_envs} | updates={start_upd}..{updates} (warmup={warmup_upds}) | rollout={rollout_steps} ===",
        flush=True,
    )

    obs = env.reset_all(seed_base=100 + start_upd * 31)
    obs = env.stagger_clocks()
    turn_mem = np.zeros((n_envs, N_AGENTS), dtype=np.float32)
    t0 = time.time()
    rng = np.random.default_rng(42 + start_upd)
    reset_counter = start_upd * 10000

    for upd in range(start_upd, updates + 1):
        frac = 1.0 - (upd - 1) / max(updates, 1)
        cur_lr = lr0 * (0.15 + 0.85 * frac)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        ent_coef = ent_coef0 * (0.20 + 0.80 * frac)

        # 2-Phase Curriculum + Shaping Annealing:
        #   Phase 1 (Striker & Boost Warm-Up, first warmup_frac):
        #     75% open-field passive-Red striker+boost drills + 25% vs Role-Split Bot, shaping_w = 1.0
        #   Phase 2 (2v2 Anti-Local-Maxima League):
        #     Anneal shaping_w smoothly from 1.0 -> 0.15; mix Self-Play + Historical League + Role-Split Bot
        if upd <= warmup_upds:
            phase_name = "warmup"
            shaping_w = 1.0
            n_sp = 0
            n_lg = 0
            n_passive = max(1, int(round(n_envs * 0.75)))
        else:
            phase_name = "league"
            p2_prog = (upd - warmup_upds) / max(updates - warmup_upds, 1)
            shaping_w = max(0.15, 1.0 - 0.85 * p2_prog)
            n_passive = 0
            if len(league_pool) == 0:
                n_sp = max(1, int(round(n_envs * 0.35)))
                n_lg = 0
            elif p2_prog <= 0.50:
                n_sp = max(1, int(round(n_envs * 0.35)))
                n_lg = max(1, int(round(n_envs * 0.25)))
            else:
                n_sp = max(1, int(round(n_envs * 0.45)))
                n_lg = max(1, int(round(n_envs * 0.35)))
            n_sp = min(n_sp, n_envs)
            n_lg = min(n_lg, n_envs - n_sp)

        env.set_shaping_weight(shaping_w)

        if n_lg > 0 and len(league_pool) > 0:
            snap_sd = league_pool[int(rng.integers(0, len(league_pool)))]
            snap_model.load_state_dict({k: v.to(device) for k, v in snap_sd.items()})
            snap_model.eval()

        # Trainable mask: all 4 agents in Self-Play envs [0..n_sp), Blue (0,1) in all other envs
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
        with torch.no_grad():
            for t in range(rollout_steps):
                cmds, lights = scripted_2v2_3d_cmds(obs, turn_mem)

                # Phase-1 Striker & Boost Warm-Up: Red uses low-effort backline patrol in [0..n_passive)
                if n_passive > 0:
                    pc, pl = passive_opponent_3d_cmds(obs[:n_passive, 2:4, :])
                    cmds[:n_passive, 2:4, :] = pc
                    lights[:n_passive, 2:4, :] = pl

                # Historical snapshot controls Red (2,3) in league envs [n_sp .. n_sp + n_lg)
                if n_lg > 0:
                    lg_obs = obs[n_sp:n_sp + n_lg, 2:4, :].reshape(-1, TEAM_OBS_DIM)
                    _, l_act, _, _ = sample_policy(snap_model, torch.from_numpy(lg_obs).to(device), deterministic=False)
                    lc, ll = decode_team_actions(l_act.cpu().numpy().reshape(n_lg, 2, 6))
                    cmds[n_sp:n_sp + n_lg, 2:4, :] = lc
                    lights[n_sp:n_sp + n_lg, 2:4, :] = ll

                # Current policy controls all trainable agents
                obs_tr = obs[tr_mask]
                raw_t, act_t, val_t, logp_t = sample_policy(model, torch.from_numpy(obs_tr).to(device), deterministic=False)
                tr_cmds, tr_lights = decode_team_actions(act_t.cpu().numpy())
                cmds[tr_mask] = tr_cmds
                lights[tr_mask] = tr_lights

                buf_obs[t] = obs_tr
                buf_raw[t] = raw_t.cpu().numpy()
                buf_val[t] = val_t.cpu().numpy()
                buf_logp[t] = logp_t.cpu().numpy()

                env.set_cmds_lights(cmds, lights)
                mobs = env.motor_obs()
                motor_acts = np.zeros((n_envs, N_AGENTS, MAX_MOTORS_PER), dtype=np.float32)
                for ai in range(N_AGENTS):
                    th, lay, nm = bank[ai]
                    motor_acts[:, ai, :nm] = single_motor_forward(mobs[:, ai, :], th, lay)
                next_obs, rew, done = env.step_all(motor_acts)

                buf_rew[t] = rew[tr_mask]
                d_grid = np.repeat((done != 0)[:, None], N_AGENTS, axis=1)
                buf_done[t] = d_grid[tr_mask].astype(np.float32)
                obs = next_obs.copy()

                # Per-env auto-reset: ONLY reset finished matches so winning matches never get wiped!
                done_ids = np.where(done != 0)[0]
                for ei in done_ids:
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
        kl_acc, vf_acc, ent_acc, n_mb = 0.0, 0.0, 0.0, 0
        for _ in range(4):
            idx = torch.randperm(n_s, device=device)
            for s0 in range(0, n_s, mb):
                sl = idx[s0:s0 + mb]
                v_new, lp_new, ent = eval_policy_actions(model, b_obs[sl], b_raw[sl])
                log_ratio = (lp_new - b_logp[sl]).clamp(-5.0, 5.0)
                ratio = torch.exp(log_ratio)
                pg = -torch.min(ratio * b_adv[sl], torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv[sl]).mean()
                vf = 0.5 * (v_new - b_ret[sl]).pow(2).mean()
                loss = pg + vf_coef * vf - ent_coef * ent.mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
                with torch.no_grad():
                    kl_acc += float(((ratio - 1.0) - log_ratio).mean().item())
                    vf_acc += float(vf.item())
                    ent_acc += float(ent.mean().item())
                    n_mb += 1

        mean_kl = round(kl_acc / max(n_mb, 1), 4)
        mean_vf = round(vf_acc / max(n_mb, 1), 3)
        mean_ent = round(ent_acc / max(n_mb, 1), 3)
        mean_std = round(float(torch.exp(model.log_std.clamp(-1.8, -0.15)).mean().item()), 3)

        # Add snapshot to historical league every 25 updates after warm-up (cap 10 recent snapshots)
        if upd >= warmup_upds and (upd == warmup_upds or upd % 25 == 0):
            league_pool.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            if len(league_pool) > 10:
                league_pool.pop(0)

        do_eval = (upd == 1 or upd == warmup_upds or upd % eval_every == 0 or upd == updates)
        if do_eval:
            ev = evaluate_vs_bot(
                model, roster, bank, device, n_matches=eval_matches, max_t=max_t, seed_base=88000,
                record_best_path=None,
            )
            score_metric = ev["win_rate"] * 100.0 + (ev["goals_for"] - ev["goals_against"]) * 3.0 + ev["goals_for"] * 1.2 + ev["shots"] * 1.5
            star = ""
            if score_metric > best_score:
                best_score = score_metric
                star = " *BEST*"
                torch.save({
                    "update": upd, "roster": roster, "label": label,
                    "submission_dir": submission_dir, "eval": ev,
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                }, os.path.join(out_dir, "best.pt"))
                evaluate_vs_bot(
                    model, roster, bank, device, n_matches=8, max_t=max_t, seed_base=88000,
                    record_best_path=os.path.join(out_dir, "best_match_replay.json"),
                    match_title=f"GPU MAPPO Champion ({label}) vs Scripted 3D Squad — Upd {upd}",
                )

            el = time.time() - t0
            ag_steps = (upd - start_upd + 1) * rollout_steps * n_tr
            row = {
                "update": upd, "elapsed_s": round(el, 1), "phase": phase_name,
                "shaping_w": round(shaping_w, 2), "approx_kl": mean_kl,
                "value_loss": mean_vf, "entropy": mean_ent, "policy_std": mean_std,
                **ev,
            }
            history.append(row)
            print(
                f"  [{upd:3d}/{updates} {phase_name:6s}] {el:6.1f}s ({ag_steps/max(el,1e-3):6,.0f} ag/s) | "
                f"vsBot {ev['wins']}W-{ev['draws']}D-{ev['losses']}L ({ev['goals_for']}-{ev['goals_against']}) | "
                f"tch={ev['touches']:.1f} sht={ev['shots']:.1f} pods={ev['blue_pods']:.1f} | "
                f"std={mean_std:.2f} vf={mean_vf:.2f} kl={mean_kl:.4f}{star}",
                flush=True,
            )

        if upd % save_every == 0 or upd == updates:
            torch.save({
                "update": upd, "roster": roster, "label": label,
                "submission_dir": submission_dir, "best_score": best_score,
                "history": history, "league_pool": league_pool,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "opt_state": opt.state_dict(),
            }, os.path.join(out_dir, "latest.pt"))
            with open(os.path.join(out_dir, "metrics.json"), "w") as f:
                json.dump({"label": label, "roster": roster, "best_score": best_score, "history": history}, f, indent=2)

    env.close()
    print(f"\n=== TRAINING COMPLETE -> {out_dir} (best_score={best_score:.2f}) ===", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default=None, help="Path to contestant submission dir (e.g. fluid3d/submissions/contestant_alpha)")
    ap.add_argument("--roster", nargs=4, default=None, help="Optional 4-species roster override")
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--updates", type=int, default=600)
    ap.add_argument("--rollout-steps", type=int, default=256)
    ap.add_argument("--max-t", type=float, default=40.0)
    ap.add_argument("--out-dir", default=TEAM_CKPT_DIR)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--eval-matches", type=int, default=24)
    ap.add_argument("--warmup-frac", type=float, default=0.22)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()
    train_2v2_mappo(
        submission_dir=args.submission,
        roster_override=args.roster,
        n_envs=args.envs,
        updates=args.updates,
        rollout_steps=args.rollout_steps,
        max_t=args.max_t,
        out_dir=args.out_dir,
        eval_every=args.eval_every,
        save_every=args.save_every,
        eval_matches=args.eval_matches,
        warmup_frac=args.warmup_frac,
        resume_path=args.resume,
    )
