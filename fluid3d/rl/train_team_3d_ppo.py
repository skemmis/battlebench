"""2v2 3D Underwater Soccer MAPPO Trainer (BattleBench Fluid 3D — Stage 2).

Trains a high-level 3D tactical brain (68D canonical 3D team obs -> 6D [fwd, yaw, pitch, effort,
light_0, light_1]) on top of frozen certified Stage-1 3D Motor Cortices (*_s1_3d.json).

Features baked in from our V4 2D breakthroughs:
  - Strict Draws-as-Loss terminal match rewards (Win +10, Draw -10, Loss -10)
  - 6 floating 3D Nutrient Boost Pods + real mechanical energy drain + limp-home floor
  - 2-channel bioluminescent light signaling visible to teammates & opponents
  - Mixed Self-Play + Scripted 3D Bot League to prevent local maxima
  - Runs on CPU for fast smoke tests and seamlessly scales to Colab T4/L4 GPUs!
"""
import argparse
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn

from team_env3d import (
    VecTeam3DEnv,
    load_s1_bank,
    scripted_2v2_3d_cmds,
    N_AGENTS,
    MAX_MOTORS_PER,
    TEAM_OBS_DIM,
)
from train_s1_3d import single_motor_forward

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEAM_CKPT_DIR = os.path.join(ROOT, "trained", "team3d")
os.makedirs(TEAM_CKPT_DIR, exist_ok=True)


def _ortho(layer, gain=1.0):
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class TacticalBrain3D(nn.Module):
    """Compact FiLM-Residual 3D Tactical Policy + Value Network (68D -> 6D: [fwd, yaw, pitch, effort, l0, l1])."""

    def __init__(self, obs_dim: int = TEAM_OBS_DIM, hidden: int = 128, act_dim: int = 6):
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden = hidden
        self.act_dim = act_dim
        self.enc = nn.Sequential(
            _ortho(nn.Linear(obs_dim, hidden), math.sqrt(2.0)),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.res1 = nn.Sequential(
            _ortho(nn.Linear(hidden, hidden), math.sqrt(2.0)),
            nn.SiLU(),
            _ortho(nn.Linear(hidden, hidden), 0.7),
        )
        self.res2 = nn.Sequential(
            _ortho(nn.Linear(hidden, hidden), math.sqrt(2.0)),
            nn.SiLU(),
            _ortho(nn.Linear(hidden, hidden), 0.7),
        )
        self.actor_head = _ortho(nn.Linear(hidden, act_dim), 0.15)
        self.critic_head = _ortho(nn.Linear(hidden, 1), 1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.45))

    def _feat(self, x: torch.Tensor):
        h = self.enc(x)
        h = h + self.res1(h)
        h = h + self.res2(h)
        return h

    def sample(self, obs_t: torch.Tensor, deterministic: bool = False):
        h = self._feat(obs_t)
        mean = self.actor_head(h)
        val = self.critic_head(h).squeeze(-1)
        std = torch.exp(self.log_std.clamp(-2.0, 0.25))
        if deterministic:
            raw = mean
            act = torch.tanh(raw)
            return raw, act, val, torch.zeros_like(val)
        dist = torch.distributions.Normal(mean, std)
        raw = dist.sample()
        act = torch.tanh(raw)
        logp = dist.log_prob(raw).sum(-1) - torch.log(1.0 - act.pow(2) + 1e-6).sum(-1)
        return raw, act, val, logp

    def eval_actions(self, obs_t: torch.Tensor, raw: torch.Tensor):
        h = self._feat(obs_t)
        mean = self.actor_head(h)
        val = self.critic_head(h).squeeze(-1)
        std = torch.exp(self.log_std.clamp(-2.0, 0.25))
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


def train_2v2_mappo(
    roster: list[str],
    n_envs: int = 16,
    updates: int = 60,
    rollout_steps: int = 128,
    max_t: float = 40.0,
    lr: float = 3e-4,
    save_name: str = "team3d_mappo.pt",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(2)

    env = VecTeam3DEnv(roster, n_envs=n_envs, max_t=max_t)
    bank = load_s1_bank(roster)
    model = TacticalBrain3D(TEAM_OBS_DIM, hidden=128, act_dim=6).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    n_sp = n_envs // 2  # Half 2-sided Self-Play, half vs Scripted 3D Boost-Aware Bot!
    print(f"=== 2v2 3D MAPPO [{device}] | roster={roster} | envs={n_envs} ({n_sp} SP + {n_envs-n_sp} vsBot) | upd={updates} ===", flush=True)

    obs = env.reset_all(seed_base=42)
    turn_mem = np.zeros((n_envs, N_AGENTS), dtype=np.float32)
    t0 = time.time()

    # Collect transitions for trainable agents (all 4 in SP envs, Blue 0..1 in vsBot envs)
    tr_mask = np.zeros((n_envs, N_AGENTS), dtype=bool)
    tr_mask[:n_sp, :] = True
    tr_mask[n_sp:, 0:2] = True
    n_tr = int(tr_mask.sum())

    buf_obs = np.zeros((rollout_steps, n_tr, TEAM_OBS_DIM), dtype=np.float32)
    buf_raw = np.zeros((rollout_steps, n_tr, 6), dtype=np.float32)
    buf_logp = np.zeros((rollout_steps, n_tr), dtype=np.float32)
    buf_rew = np.zeros((rollout_steps, n_tr), dtype=np.float32)
    buf_val = np.zeros((rollout_steps, n_tr), dtype=np.float32)
    buf_done = np.zeros((rollout_steps, n_tr), dtype=np.float32)

    for upd in range(1, updates + 1):
        with torch.no_grad():
            for t in range(rollout_steps):
                # Scripted bot baseline for Red team in non-SP envs
                cmds, lights = scripted_2v2_3d_cmds(obs, turn_mem)

                obs_tr = obs[tr_mask]
                obs_t = torch.from_numpy(obs_tr).to(device)
                raw_t, act_t, val_t, logp_t = model.sample(obs_t, deterministic=False)
                raw_np = raw_t.cpu().numpy()
                act_np = act_t.cpu().numpy()
                tr_cmds, tr_lights = decode_team_actions(act_np)
                cmds[tr_mask] = tr_cmds
                lights[tr_mask] = tr_lights

                buf_obs[t] = obs_tr
                buf_raw[t] = raw_np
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
                if (done != 0).any():
                    obs = env.reset_all(seed_base=upd * 1000 + t + 7)
                    turn_mem.fill(0.0)

            last_val = model.sample(torch.from_numpy(obs[tr_mask]).to(device), deterministic=True)[2].cpu().numpy()

        # GAE
        gamma, lam = 0.99, 0.95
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

        n_s = b_obs.shape[0]
        mb = max(256, n_s // 4)
        idx = torch.randperm(n_s, device=device)
        for _ in range(4):
            for s0 in range(0, n_s, mb):
                sl = idx[s0:s0 + mb]
                v_new, lp_new, ent = model.eval_actions(b_obs[sl], b_raw[sl])
                ratio = torch.exp((lp_new - b_logp[sl]).clamp(-5.0, 5.0))
                pg = -torch.min(ratio * b_adv[sl], torch.clamp(ratio, 0.8, 1.2) * b_adv[sl]).mean()
                vf = 0.5 * (v_new - b_ret[sl]).pow(2).mean()
                loss = pg + 0.5 * vf - 0.005 * ent.mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()

        if upd == 1 or upd % 10 == 0 or upd == updates:
            st = env.match_stats()
            el = time.time() - t0
            ag_steps = upd * rollout_steps * n_tr
            print(
                f"  [{upd:3d}/{updates}] {el:5.1f}s ({ag_steps/max(el,1e-3):6,.0f} tr-ag/s) | "
                f"mean_rew={buf_rew.sum(0).mean():+6.2f} | pods={(st[:,2]+st[:,3]).mean():4.1f} | "
                f"limp={st[:,4].mean()*100:4.1f}%",
                flush=True,
            )

    out_p = os.path.join(TEAM_CKPT_DIR, save_name)
    torch.save({
        "roster": roster,
        "obs_dim": TEAM_OBS_DIM,
        "hidden": 128,
        "act_dim": 6,
        "state_dict": model.cpu().state_dict(),
    }, out_p)
    print(f"Saved 2v2 3D MAPPO checkpoint -> {out_p}", flush=True)
    env.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--roster", nargs=4, default=["mako3d", "dolphin3d", "manta3d", "plesio3d"])
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--updates", type=int, default=60)
    ap.add_argument("--save", default="team3d_mappo.pt")
    args = ap.parse_args()
    train_2v2_mappo(args.roster, n_envs=args.envs, updates=args.updates, save_name=args.save)
