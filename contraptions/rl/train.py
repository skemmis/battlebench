"""Two-Stage Curriculum PPO Trainer for Wheel-Free BattleBench Contraptions.

Stage A (Solo Locomotion Warm-up):
  Teaches wheel-free contraptions to crawl, hop, stride, or cartwheel across empty arenas first!
Stage B (Multi-Terrain Self-Play League):
  Ramps across Tiers 0..6 (Sumo Table -> Rolling Ridge -> Stepped Arena -> Boulder Yard ->
  Seesaw Bridge -> Twin Islands -> Crater Bowl) against self-play + historical league snapshots,
  with annealed reward shaping down to pure win/loss.

Works automatically on Apple Silicon Mac Mini (MPS), CUDA GPU, or multi-core CPU.
Exports lightweight browser-ready JSON weights to contraptions/trained/ so you can watch them immediately!

Examples:
  # Train a universal pilot across all 7 starter contraptions + all 7 arenas (~10 min on Mac Mini):
  python train.py --steps 4000000 --out ../trained/universal.json

  # Train a dedicated specialist pilot for ONE specific creature (e.g., an LLM-designed bot):
  python train.py --bot 0 --steps 2000000 --out ../trained/Starfish.json
"""
import argparse
import copy
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from env import VecContraptionsEnv, load_roster, OBS_DIM, ACT_DIM
from model import ContraptionPolicy


def pick_device(req="auto"):
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ppo_update(policy, optimizer, obs, raw_act, logp, adv, ret, val, epochs=4, mb=4, clip=0.2, ent_coef=0.006, vf_coef=0.5):
    n = obs.shape[0]
    bs = max(64, n // mb)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    for _ in range(epochs):
        perm = torch.randperm(n, device=obs.device)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            _, _, new_lp, ent, new_v = policy.get_action_and_value(obs[idx], raw_act[idx])
            ratio = (new_lp - logp[idx]).exp()
            pg1 = -adv[idx] * ratio
            pg2 = -adv[idx] * ratio.clamp(1 - clip, 1 + clip)
            pg_loss = torch.max(pg1, pg2).mean()
            v_loss = 0.5 * ((new_v - ret[idx]) ** 2).mean()
            loss = pg_loss + vf_coef * v_loss - ent_coef * ent.mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--builds", type=str, default="", help="Optional JSON file of contraption builds (defaults to roster.json)")
    ap.add_argument("--bot", type=int, default=-1, help="Train specialist for one build index (-1 = universal across all builds)")
    ap.add_argument("--envs", type=int, default=128, help="Number of parallel Rust fights")
    ap.add_argument("--horizon", type=int, default=128, help="Decision steps per rollout (20 Hz -> 6.4s)")
    ap.add_argument("--steps", type=int, default=3_000_000, help="Total decision steps across Stage A + Stage B")
    ap.add_argument("--solo-frac", type=float, default=0.18, help="Fraction of steps spent in Stage A solo locomotion warm-up")
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out", type=str, default="../trained/universal.json")
    args = ap.parse_args()

    builds = json.load(open(args.builds)) if args.builds else load_roster()
    device = pick_device(args.device)
    print(f"BattleBench Contraptions RL | device={device} | builds={len(builds)} | envs={args.envs} | steps={args.steps:,}")

    env = VecContraptionsEnv(builds, n_envs=args.envs)
    policy = ContraptionPolicy(OBS_DIM, ACT_DIM, hidden=args.hidden).to(device)
    optimizer = optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)

    rng = np.random.default_rng(7)
    n_builds = len(builds)
    N, H = args.envs, args.horizon
    total_updates = max(1, args.steps // (N * H))
    solo_updates = int(total_updates * args.solo_frac)
    snapshots = []

    def sample_matchups(solo, max_tier):
        if args.bot >= 0:
            ba = np.full(N, args.bot, dtype=np.int32)
        else:
            ba = rng.integers(0, n_builds, size=N, dtype=np.int32)
        bb = rng.integers(0, n_builds, size=N, dtype=np.int32)
        tiers = rng.integers(0, max_tier + 1, size=N, dtype=np.int32)
        return ba, bb, tiers

    ba, bb, tiers = sample_matchups(solo=solo_updates > 0, max_tier=0)
    obs_a, obs_b = env.reset_all(ba, bb, tiers, solo=solo_updates > 0)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t_start = time.perf_counter()

    for upd in range(1, total_updates + 1):
        solo = upd <= solo_updates
        prog = 0.0 if solo else (upd - solo_updates) / max(1, total_updates - solo_updates)
        # Ramp terrain curriculum smoothly: Tier 0 -> Tiers 0..3 -> all 7 Tiers 0..6!
        max_tier = 1 if solo else (0 if prog < 0.15 else (3 if prog < 0.45 else 6))
        shaping_w = 1.0 if solo else max(0.0, 1.0 - prog * 1.25)

        if upd == solo_updates + 1:
            print(f"\n--- Switching from Stage A (Solo Locomotion) -> Stage B (Multi-Terrain Combat) ---")
            ba, bb, tiers = sample_matchups(solo=False, max_tier=max_tier)
            obs_a, obs_b = env.reset_all(ba, bb, tiers, solo=False)

        # Pick opponent policy for side B (70% current self-play, 30% historical snapshot for diversity!)
        opp_policy = policy
        if not solo and snapshots and rng.random() < 0.35:
            opp_policy = snapshots[int(rng.integers(0, len(snapshots)))]

        use_both = (not solo) and (opp_policy is policy)
        buf_obs = torch.zeros((H, N, OBS_DIM), device=device)
        buf_raw = torch.zeros((H, N, ACT_DIM), device=device)
        buf_lp = torch.zeros((H, N), device=device)
        buf_rew = torch.zeros((H, N), device=device)
        buf_done = torch.zeros((H, N), device=device)
        buf_val = torch.zeros((H, N), device=device)
        if use_both:
            buf_obs_b = torch.zeros((H, N, OBS_DIM), device=device)
            buf_raw_b = torch.zeros((H, N, ACT_DIM), device=device)
            buf_lp_b = torch.zeros((H, N), device=device)
            buf_rew_b = torch.zeros((H, N), device=device)
            buf_val_b = torch.zeros((H, N), device=device)

        wins, losses, draws = 0, 0, 0
        for step in range(H):
            oa_t = torch.from_numpy(obs_a).to(device)
            ob_t = torch.from_numpy(obs_b).to(device)
            with torch.no_grad():
                act_a, raw_a, lp_a, _, v_a = policy.get_action_and_value(oa_t)
                if solo:
                    act_b = torch.zeros_like(act_a)
                else:
                    act_b, raw_b, lp_b, _, v_b = opp_policy.get_action_and_value(ob_t)
            buf_obs[step] = oa_t
            buf_raw[step] = raw_a
            buf_lp[step] = lp_a
            buf_val[step] = v_a
            if use_both:
                buf_obs_b[step] = ob_t
                buf_raw_b[step] = raw_b
                buf_lp_b[step] = lp_b
                buf_val_b[step] = v_b

            obs_a, obs_b, rew_a, rew_b, done, winner = env.step(act_a.cpu().numpy(), act_b.cpu().numpy(), shaping_w=shaping_w)
            buf_rew[step] = torch.from_numpy(rew_a).to(device)
            buf_done[step] = torch.from_numpy(done.astype(np.float32)).to(device)
            if use_both:
                buf_rew_b[step] = torch.from_numpy(rew_b).to(device)

            for idx in np.where(done > 0)[0]:
                if winner[idx] == 0: wins += 1
                elif winner[idx] == 1: losses += 1
                else: draws += 1
                a_i = args.bot if args.bot >= 0 else int(rng.integers(0, n_builds))
                b_i = int(rng.integers(0, n_builds))
                t_i = int(rng.integers(0, max_tier + 1))
                env.reset_one(int(idx), a_i, b_i, tier=t_i, solo=solo)

        def calc_gae(rews, vals, last_obs):
            with torch.no_grad():
                next_v = policy.get_value(torch.from_numpy(last_obs).to(device))
                adv = torch.zeros_like(rews)
                last_gae = torch.zeros(N, device=device)
                for t in reversed(range(H)):
                    nt = 1.0 - buf_done[t]
                    nv = next_v if t == H - 1 else vals[t + 1]
                    delta = rews[t] + 0.99 * nv * nt - vals[t]
                    last_gae = delta + 0.99 * 0.95 * nt * last_gae
                    adv[t] = last_gae
                return adv, adv + vals

        adv_a, ret_a = calc_gae(buf_rew, buf_val, obs_a)
        if use_both:
            adv_b, ret_b = calc_gae(buf_rew_b, buf_val_b, obs_b)
            all_obs = torch.cat([buf_obs.reshape(-1, OBS_DIM), buf_obs_b.reshape(-1, OBS_DIM)], dim=0)
            all_raw = torch.cat([buf_raw.reshape(-1, ACT_DIM), buf_raw_b.reshape(-1, ACT_DIM)], dim=0)
            all_lp = torch.cat([buf_lp.reshape(-1), buf_lp_b.reshape(-1)], dim=0)
            all_adv = torch.cat([adv_a.reshape(-1), adv_b.reshape(-1)], dim=0)
            all_ret = torch.cat([ret_a.reshape(-1), ret_b.reshape(-1)], dim=0)
            all_val = torch.cat([buf_val.reshape(-1), buf_val_b.reshape(-1)], dim=0)
        else:
            all_obs, all_raw = buf_obs.reshape(-1, OBS_DIM), buf_raw.reshape(-1, ACT_DIM)
            all_lp, all_adv, all_ret, all_val = buf_lp.reshape(-1), adv_a.reshape(-1), ret_a.reshape(-1), buf_val.reshape(-1)

        ppo_update(
            policy, optimizer, all_obs, all_raw, all_lp, all_adv, all_ret, all_val,
            ent_coef=0.008 if solo else max(0.0015, 0.006 * (1.0 - prog)),
        )

        if not solo and upd % max(1, total_updates // 12) == 0:
            snap = copy.deepcopy(policy).eval()
            snapshots.append(snap)
            if len(snapshots) > 8:
                snapshots.pop(0)

        if upd == 1 or upd % max(1, total_updates // 20) == 0 or upd == total_updates:
            elapsed = time.perf_counter() - t_start
            steps_done = upd * N * H
            stage = "SOLO" if solo else f"FIGHT(T0-{max_tier})"
            mean_r = buf_rew.sum(0).mean().item()
            tot_g = max(1, wins + losses + draws)
            print(
                f"[{upd:4d}/{total_updates}] {stage:12s} | steps={steps_done:9,d} | "
                f"{steps_done/elapsed:7,.0f} st/s | ret={mean_r:+.2f} | "
                f"W/L/D={wins}/{losses}/{draws} ({100*wins/tot_g:4.1f}%) | shape={shaping_w:.2f}"
            )
            policy.export_json(args.out, meta={"steps": steps_done, "bot": args.bot, "max_tier": max_tier})

    print(f"\nSaved trained browser-ready policy to {args.out}")
    env.close()


if __name__ == "__main__":
    main()
