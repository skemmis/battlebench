"""BattleBench Fluid 3v3 — v3 Multi-Architecture, 2-Sided MAPPO & League Trainer (CPU + CUDA GPU).

Key upgrades over v2:
  - Supports 4 distinct brain architectures: flat, rolesplit, attn, dualstream
  - Uses BOTH Blue and Red global states from multi-core Rust core_team to train on ALL 6 agents
    simultaneously during self-play (~3.5x faster on 2-core CPU, ~15x faster on Colab L4/A100!)
  - Mixed League training: self-play + historical snapshots + frozen Baseline v2 sparring partners
  - Clean --resume, custom squad lists, and automatic side-swapped eval against Frozen Baseline v2!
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

from team_env import (
    VecTeamFluidEnv, load_organisms_and_brains,
    CORTEX_OBS_DIM, CORTEX_ACT_DIM, GLOBAL_STATE_DIM,
)
from team_brains import make_team_brain, load_team_brain_ckpt


BASELINE_SQUADS = [
    [5, 4, 6],  # Current Specialists v2: Thresher, Mantis, Bulwark
    [1, 0, 3],  # Current Pure Swimmers v2: Serpent, Paramecium, Jellyfish
    [5, 4, 6],  # Extra weight on Specialists v2
    [1, 4, 6],  # Mixed v2: Serpent, Mantis, Bulwark
]


def baseline_squads_for(n_per_team):
    """Return [spec, swim, spec_extra, mixed] baseline squads sized to n_per_team (2v2, 3v3, etc.)."""
    if n_per_team == 2:
        return [
            [5, 4],  # Specialists v2: Thresher, Mantis
            [1, 0],  # Pure Swimmers v2: Serpent, Paramecium
            [4, 6],  # Heavy Specialists v2: Mantis, Bulwark
            [1, 6],  # Mixed v2: Serpent, Bulwark
        ]
    def fit(arr):
        return [arr[i % len(arr)] for i in range(n_per_team)]
    return [fit(s) for s in BASELINE_SQUADS]


def parse_squad(s):
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def parse_squad_pool(s):
    # Semicolon-separated list of comma-separated 3-bot squads, e.g. "7,8,9;7,10,8"
    return [parse_squad(chunk) for chunk in s.split(";") if chunk.strip()]


def ppo_update(policy, opt, obs, g_st, raw, old_lp, adv, ret, done, ha0, hv0,
               seq_len=32, epochs=5, mb=8, ent_coef=0.0020, max_log_std=-0.25):
    H, B_all = raw.shape[:2]
    n_chunks = H // seq_len
    B = n_chunks * B_all
    o_c = obs.view(n_chunks, seq_len, B_all, CORTEX_OBS_DIM).permute(1, 0, 2, 3).reshape(seq_len, B, CORTEX_OBS_DIM)
    g_c = g_st.view(n_chunks, seq_len, B_all, GLOBAL_STATE_DIM).permute(1, 0, 2, 3).reshape(seq_len, B, GLOBAL_STATE_DIM)
    r_c = raw.view(n_chunks, seq_len, B_all, CORTEX_ACT_DIM).permute(1, 0, 2, 3).reshape(seq_len, B, CORTEX_ACT_DIM)
    olp_c = old_lp.view(n_chunks, seq_len, B_all).permute(1, 0, 2).reshape(seq_len, B)
    adv_c = adv.view(n_chunks, seq_len, B_all).permute(1, 0, 2).reshape(seq_len, B)
    ret_c = ret.view(n_chunks, seq_len, B_all).permute(1, 0, 2).reshape(seq_len, B)
    dn_c = done.view(n_chunks, seq_len, B_all).permute(1, 0, 2).reshape(seq_len, B)
    ha_c = ha0.reshape(B, policy.hidden)
    hv_c = hv0.reshape(B, policy.val_hidden)

    adv_c = (adv_c - adv_c.mean()) / (adv_c.std() + 1e-8)
    bs = max(1, B // mb)
    last_kl = 0.0
    for _ in range(epochs):
        perm = torch.randperm(B, device=raw.device)
        kls = []
        for s0 in range(0, B, bs):
            idx = perm[s0:s0 + bs]
            lp, ent, val = policy.eval_seq(
                o_c[:, idx], g_c[:, idx], r_c[:, idx], dn_c[:, idx],
                ha_c[idx], hv_c[idx], max_log_std=max_log_std,
            )
            logr = lp - olp_c[:, idx]
            ratio = logr.exp()
            ai = adv_c[:, idx]
            pg = torch.max(-ai * ratio, -ai * torch.clamp(ratio, 0.82, 1.18)).mean()
            vf = 0.5 * (val - ret_c[:, idx]).pow(2).mean()
            loss = pg + 0.5 * vf - ent_coef * ent.mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            opt.step()
            with torch.no_grad():
                kls.append(((ratio - 1.0) - logr).mean().item())
        last_kl = float(np.mean(kls))
        if last_kl > 0.032:
            break
    return last_kl


@torch.no_grad()
def eval_head_to_head(policy_a, squad_a, policy_b, squad_b, orgs, brains, device, n_games=8, seed_base=5000):
    """Side-swapped fair evaluation: half games A=Blue vs B=Red, half games B=Blue vs A=Red."""
    P = len(squad_a)
    ev = VecTeamFluidEnv(orgs, brains, n_envs=n_games, n_per_team=P)
    swapped = [i >= n_games // 2 for i in range(n_games)]
    for i in range(n_games):
        bot_ids = (squad_b + squad_a) if swapped[i] else (squad_a + squad_b)
        ev.reset_one(i, bot_ids, seed=seed_base + (i % (n_games // 2)) * 37)

    # Split env indices into non-swapped (0..half) and swapped (half..n)
    half = n_games // 2
    ha_1, _ = policy_a.init_state(half * P, device)
    hb_1, _ = policy_b.init_state(half * P, device)
    hb_2, _ = policy_b.init_state((n_games - half) * P, device)
    ha_2, _ = policy_a.init_state((n_games - half) * P, device)

    finished = np.zeros(n_games, dtype=bool)
    obs_log, light_log = [], []

    for step in range(905):
        obs_t = torch.from_numpy(ev.obs).to(device)
        # First half: Blue=A, Red=B
        oa_1 = obs_t[:half, :P].reshape(-1, CORTEX_OBS_DIM)
        ob_1 = obs_t[:half, P:].reshape(-1, CORTEX_OBS_DIM)
        aa_1, _, _, ha_1 = policy_a.step_actor(oa_1, ha_1, deterministic=True)
        ab_1, _, _, hb_1 = policy_b.step_actor(ob_1, hb_1, deterministic=True)
        acts_1 = torch.cat([aa_1.view(half, P, CORTEX_ACT_DIM), ab_1.view(half, P, CORTEX_ACT_DIM)], dim=1)

        # Second half: Blue=B, Red=A
        ob_2 = obs_t[half:, :P].reshape(-1, CORTEX_OBS_DIM)
        oa_2 = obs_t[half:, P:].reshape(-1, CORTEX_OBS_DIM)
        ab_2, _, _, hb_2 = policy_b.step_actor(ob_2, hb_2, deterministic=True)
        aa_2, _, _, ha_2 = policy_a.step_actor(oa_2, ha_2, deterministic=True)
        acts_2 = torch.cat([ab_2.view(n_games - half, P, CORTEX_ACT_DIM), aa_2.view(n_games - half, P, CORTEX_ACT_DIM)], dim=1)

        if step % 6 == 0:
            obs_log.append(torch.cat([oa_1, oa_2], dim=0).cpu().numpy())
            light_log.append(torch.cat([aa_1[:, 6:8], aa_2[:, 6:8]], dim=0).cpu().numpy())

        acts = torch.cat([acts_1, acts_2], dim=0).cpu().numpy()
        _, _, _, done, _ = ev.step(acts, shaping_w=0.0)
        finished |= (done > 0)
        if finished.all():
            break

    st = ev.stats()
    ev.close()

    ga, gb = [], []
    wins, draws, losses = 0, 0, 0
    for i in range(n_games):
        s_blue, s_red = float(st[i, 0]), float(st[i, 1])
        my_g, opp_g = (s_red, s_blue) if swapped[i] else (s_blue, s_red)
        ga.append(my_g); gb.append(opp_g)
        if my_g > opp_g:
            wins += 1
        elif my_g < opp_g:
            losses += 1
        else:
            draws += 1

    ob_all = np.concatenate(obs_log, axis=0)
    li_all = np.concatenate(light_log, axis=0)
    see_orb = ob_all[:, 15]
    fuel_v = ob_all[:, 3]

    def corr(a, b):
        if a.std() < 1e-5 or b.std() < 1e-5:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    return {
        "gf": round(float(np.mean(ga)), 2),
        "ga": round(float(np.mean(gb)), 2),
        "gd": round(float(np.mean(ga) - np.mean(gb)), 2),
        "win_rate": round((wins + 0.5 * draws) / n_games, 3),
        "w_d_l": [wins, draws, losses],
        "pads": round(float(st[:, 2].mean()), 1),
        "limp_pct": round(100.0 * float(st[:, 3].mean()), 1),
        "orb_hits": round(float(st[:, 5].mean()), 1),
        "opp_hits": round(float(st[:, 6].mean()), 1),
        "light_std": round(float(li_all.std()), 2),
        "light_see_orb": round(corr(li_all[:, 0], see_orb), 2),
        "light_fuel": round(corr(li_all[:, 0], fuel_v), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", type=str, default="tectal_cat", choices=["flat", "rolesplit", "attn", "dualstream", "tectal", "tectal_cat"])
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--val-hidden", type=int, default=128)
    ap.add_argument("--squad-pool", type=str, default="7,8,9")
    ap.add_argument("--eval-squad", type=str, default="")
    ap.add_argument("--baseline-ckpt", type=str, default="rl/ckpts/baseline_v2_cortex.pt")
    ap.add_argument("--envs", type=int, default=24)
    ap.add_argument("--horizon", type=int, default=160)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--updates", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1.6e-3)
    ap.add_argument("--ent", type=float, default=0.0022)
    ap.add_argument("--selfplay-frac", type=float, default=0.50, help="Fraction of envs running 2-sided pure self-play (rest spar vs Baseline v2 + historical pool!)")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--ckpt", type=str, default="rl/ckpts/challenger_v3.pt")
    ap.add_argument("--out", type=str, default="trained/challenger_v3.json")
    ap.add_argument("--eval-every", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=1001)
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else (args.device if args.device != "auto" else "cpu"))
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    orgs, brains = load_organisms_and_brains()
    squad_pool = parse_squad_pool(args.squad_pool)
    eval_squad = parse_squad(args.eval_squad) if args.eval_squad else squad_pool[0]
    P = len(eval_squad)

    N = args.envs
    N_sp = max(2, int(round(N * args.selfplay_frac)))  # 2-sided self-play envs (BOTH teams train!)
    N_lg = N - N_sp                                     # League/Baseline sparring envs (Blue trains vs Red opp!)
    H = args.horizon
    S = args.seq_len
    n_chunks = H // S
    B_train = (2 * N_sp + N_lg) * P                     # Total trained agents per step!

    policy = make_team_brain(arch=args.arch, hidden=args.hidden, val_hidden=args.val_hidden).to(device)
    head_params = [p for n, p in policy.named_parameters() if "role_heads" in n]
    base_params = [p for n, p in policy.named_parameters() if "role_heads" not in n]
    opt = optim.Adam([
        {"params": base_params, "lr": args.lr, "lr_mult": 1.0},
        {"params": head_params, "lr": args.lr * 2.5, "lr_mult": 2.5},
    ], eps=1e-5)
    best_score = -1e9
    step_offset = 0
    best_ckpt = args.ckpt.replace(".pt", "_best.pt")
    best_out = args.out.replace(".json", "_best.json")

    if args.resume and os.path.exists(args.ckpt):
        ck = torch.load(args.ckpt, map_location=device, weights_only=False)
        policy.load_state_dict(ck["policy"])
        if "opt" in ck:
            try:
                if len(ck["opt"].get("param_groups", [])) == len(opt.param_groups):
                    opt.load_state_dict(ck["opt"])
            except Exception:
                pass
        step_offset = int(ck.get("meta", {}).get("ag_steps", 0))
        if "best_score" in ck:
            best_score = float(ck["best_score"])
        print(f"Resumed [{args.arch} h={args.hidden}] from {args.ckpt} (prev_steps={step_offset:,}, best_score={best_score:.2f})", flush=True)
    if os.path.exists(best_ckpt) and args.resume:
        ck_b = torch.load(best_ckpt, map_location=device, weights_only=False)
        if "best_score" in ck_b:
            best_score = max(best_score, float(ck_b["best_score"]))

    baseline_policy, _ = load_team_brain_ckpt(args.baseline_ckpt, device=device)
    hist_pool = [copy.deepcopy(policy).eval()]
    league_opp = copy.deepcopy(baseline_policy).eval()

    os.makedirs(os.path.dirname(os.path.abspath(args.ckpt)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    b_squads = baseline_squads_for(P)
    b_spec, b_swim = b_squads[0], b_squads[1]

    def pick_env_squads(env_i, use_baseline_opp):
        sq_b = squad_pool[int(rng.integers(0, len(squad_pool)))]
        if env_i < N_sp:
            sq_r = squad_pool[int(rng.integers(0, len(squad_pool)))]
        elif use_baseline_opp:
            sq_r = b_squads[int(rng.integers(0, len(b_squads)))]
        else:
            sq_r = squad_pool[int(rng.integers(0, len(squad_pool)))]
        return sq_b + sq_r

    env = VecTeamFluidEnv(orgs, brains, n_envs=N, n_per_team=P)
    use_base_flag = True
    for i in range(N):
        env.reset_one(i, pick_env_squads(i, use_base_flag), seed=int(rng.integers(1, 900000)))

    # States: self-play envs train BOTH sides (2*N_sp*P), league envs train Blue (N_lg*P) vs league_opp Red (N_lg*P)
    ha_sp, hv_sp = policy.init_state(2 * N_sp * P, device)
    ha_lg, hv_lg = policy.init_state(N_lg * P, device)
    ha_opp, _ = league_opp.init_state(N_lg * P, device)

    n_params = sum(p.numel() for p in policy.parameters())
    print(
        f"=== Fluid {P}v{P} v3 MAPPO [{args.arch} h={args.hidden}, {n_params:,}p, dev={device}] | "
        f"squad={eval_squad} | envs={N} ({N_sp} 2-sided SP + {N_lg} League -> {B_train} tr-ag/step) | "
        f"{args.updates} upd ({args.updates * H * B_train:,} ag-steps) ===",
        flush=True,
    )
    t0 = time.perf_counter()

    for upd in range(1, args.updates + 1):
        prog = upd / args.updates
        cur_lr = args.lr * (0.25 + 0.75 * 0.5 * (1.0 + np.cos(np.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * pg.get("lr_mult", 1.0)
        cur_max_ls = (-0.75 - 0.45 * prog) if args.resume else (-0.50 - 0.55 * prog)
        sw = float(1.0 - 0.25 * prog)

        # Rotate league sparring partner between Frozen Baseline v2 (65%) and historical self checkpoints (35%)!
        if upd % 3 == 1:
            if rng.random() < 0.65 or len(hist_pool) <= 1:
                use_base_flag = True
                league_opp = baseline_policy
            else:
                use_base_flag = False
                league_opp = hist_pool[int(rng.integers(0, len(hist_pool)))]
            ha_opp, _ = league_opp.init_state(N_lg * P, device)

        buf_obs = torch.zeros((H, B_train, CORTEX_OBS_DIM), device=device)
        buf_g = torch.zeros((H, B_train, GLOBAL_STATE_DIM), device=device)
        buf_raw = torch.zeros((H, B_train, CORTEX_ACT_DIM), device=device)
        buf_lp = torch.zeros((H, B_train), device=device)
        buf_rew = torch.zeros((H, B_train), device=device)
        buf_val = torch.zeros((H, B_train), device=device)
        buf_done = torch.zeros((H, B_train), device=device)
        ha0_buf = torch.zeros((n_chunks, B_train, policy.hidden), device=device)
        hv0_buf = torch.zeros((n_chunks, B_train, policy.val_hidden), device=device)

        cur_hold = None
        for step in range(H):
            if step % S == 0:
                ci = step // S
                ha0_buf[ci] = torch.cat([ha_sp, ha_lg], dim=0).detach()
                hv0_buf[ci] = torch.cat([hv_sp, hv_lg], dim=0).detach()

            obs_t = torch.from_numpy(env.obs).to(device)        # (N, 2P, 48)
            g_t = torch.from_numpy(env.g_state).to(device)      # (N, 2, 68)

            # 2-sided self-play envs [0..N_sp): BOTH Blue and Red trained!
            o_sp = obs_t[:N_sp].reshape(2 * N_sp * P, CORTEX_OBS_DIM)
            # Match global perspective: first P agents -> g_t[:, 0], next P agents -> g_t[:, 1]
            g_sp = g_t[:N_sp].unsqueeze(2).expand(N_sp, 2, P, GLOBAL_STATE_DIM).reshape(2 * N_sp * P, GLOBAL_STATE_DIM)

            # League envs [N_sp..N): Blue trained vs Red league_opp
            o_lg_b = obs_t[N_sp:, :P].reshape(N_lg * P, CORTEX_OBS_DIM)
            g_lg_b = g_t[N_sp:, 0].unsqueeze(1).expand(N_lg, P, GLOBAL_STATE_DIM).reshape(N_lg * P, GLOBAL_STATE_DIM)
            o_lg_r = obs_t[N_sp:, P:].reshape(N_lg * P, CORTEX_OBS_DIM)

            o_tr = torch.cat([o_sp, o_lg_b], dim=0)
            g_tr = torch.cat([g_sp, g_lg_b], dim=0)
            ha_all = torch.cat([ha_sp, ha_lg], dim=0)
            hv_all = torch.cat([hv_sp, hv_lg], dim=0)

            with torch.no_grad():
                if policy.arch == "tectal_cat":
                    ht = None if (step % 5 == 0) else cur_hold
                    a_tr, raw_tr, lp_tr, ha_next = policy.step_actor(o_tr, ha_all, max_log_std=cur_max_ls, hold_tgt=ht)
                    cur_hold = raw_tr[:, 0].long()
                else:
                    a_tr, raw_tr, lp_tr, ha_next = policy.step_actor(o_tr, ha_all, max_log_std=cur_max_ls)
                val_tr, hv_next = policy.step_critic(o_tr, g_tr, hv_all)
                a_opp, _, _, ha_opp = league_opp.step_actor(o_lg_r, ha_opp, deterministic=False, max_log_std=-0.55)

            n_sp_ag = 2 * N_sp * P
            ha_sp, ha_lg = ha_next[:n_sp_ag], ha_next[n_sp_ag:]
            hv_sp, hv_lg = hv_next[:n_sp_ag], hv_next[n_sp_ag:]

            buf_obs[step] = o_tr; buf_g[step] = g_tr; buf_raw[step] = raw_tr
            buf_lp[step] = lp_tr; buf_val[step] = val_tr

            acts_sp = a_tr[:n_sp_ag].view(N_sp, 2 * P, CORTEX_ACT_DIM)
            acts_lg = torch.cat([a_tr[n_sp_ag:].view(N_lg, P, CORTEX_ACT_DIM), a_opp.view(N_lg, P, CORTEX_ACT_DIM)], dim=1)
            acts_all = torch.cat([acts_sp, acts_lg], dim=0).cpu().numpy()

            _, _, rew, done, _ = env.step(acts_all, shaping_w=sw)
            r_sp = torch.from_numpy(rew[:N_sp].reshape(n_sp_ag)).to(device)
            r_lg = torch.from_numpy(rew[N_sp:, :P].reshape(N_lg * P)).to(device)
            buf_rew[step] = torch.cat([r_sp, r_lg], dim=0)

            d_sp = torch.from_numpy(np.repeat(done[:N_sp].astype(np.float32), 2 * P)).to(device)
            d_lg = torch.from_numpy(np.repeat(done[N_sp:].astype(np.float32), P)).to(device)
            buf_done[step] = torch.cat([d_sp, d_lg], dim=0)

            d_ids = np.where(done > 0)[0]
            for ei in d_ids:
                ei = int(ei)
                env.reset_one(ei, pick_env_squads(ei, use_base_flag), seed=int(rng.integers(1, 900000)))
                if ei < N_sp:
                    ha_sp[ei * 2 * P:(ei + 1) * 2 * P] = 0.0
                    hv_sp[ei * 2 * P:(ei + 1) * 2 * P] = 0.0
                else:
                    li = ei - N_sp
                    ha_lg[li * P:(li + 1) * P] = 0.0
                    hv_lg[li * P:(li + 1) * P] = 0.0
                    ha_opp[li * P:(li + 1) * P] = 0.0

        with torch.no_grad():
            obs_t = torch.from_numpy(env.obs).to(device)
            g_t = torch.from_numpy(env.g_state).to(device)
            o_sp = obs_t[:N_sp].reshape(2 * N_sp * P, CORTEX_OBS_DIM)
            g_sp = g_t[:N_sp].unsqueeze(2).expand(N_sp, 2, P, GLOBAL_STATE_DIM).reshape(2 * N_sp * P, GLOBAL_STATE_DIM)
            o_lg_b = obs_t[N_sp:, :P].reshape(N_lg * P, CORTEX_OBS_DIM)
            g_lg_b = g_t[N_sp:, 0].unsqueeze(1).expand(N_lg, P, GLOBAL_STATE_DIM).reshape(N_lg * P, GLOBAL_STATE_DIM)
            nv, _ = policy.step_critic(torch.cat([o_sp, o_lg_b], dim=0), torch.cat([g_sp, g_lg_b], dim=0), torch.cat([hv_sp, hv_lg], dim=0))
            adv = torch.zeros_like(buf_rew)
            last_gae = torch.zeros(B_train, device=device)
            for t in reversed(range(H)):
                nt = 1.0 - buf_done[t]
                nv_t = nv if t == H - 1 else buf_val[t + 1]
                delta = buf_rew[t] + 0.992 * nv_t * nt - buf_val[t]
                last_gae = delta + 0.992 * 0.95 * nt * last_gae
                adv[t] = last_gae
            ret = adv + buf_val

        cur_ent = max(0.00025, args.ent * (1.0 - 0.78 * prog))
        if not args.resume and upd <= 2:
            # Critic warmup: stabilize V(s) before first actor gradient step!
            for n, p in policy.named_parameters():
                p.requires_grad_(n.startswith("v_"))
            kl = ppo_update(
                policy, opt, buf_obs, buf_g, buf_raw, buf_lp, adv, ret, buf_done, ha0_buf, hv0_buf,
                seq_len=S, epochs=4, mb=8, ent_coef=0.0, max_log_std=cur_max_ls,
            )
            for p in policy.parameters():
                p.requires_grad_(True)
        else:
            kl = ppo_update(
                policy, opt, buf_obs, buf_g, buf_raw, buf_lp, adv, ret, buf_done, ha0_buf, hv0_buf,
                seq_len=S, epochs=4, mb=8, ent_coef=cur_ent, max_log_std=cur_max_ls,
            )

        if upd % 8 == 0:
            hist_pool.append(copy.deepcopy(policy).eval())
            if len(hist_pool) > 6:
                hist_pool.pop(0)

        eval_every = max(1, args.eval_every)
        if upd == 1 or upd % eval_every == 0 or upd == args.updates:
            elapsed = time.perf_counter() - t0
            ag_steps = step_offset + upd * H * B_train
            run_steps = upd * H * B_train
            m_spec = eval_head_to_head(policy, eval_squad, baseline_policy, b_spec, orgs, brains, device, n_games=10, seed_base=7100)
            m_swim = eval_head_to_head(policy, eval_squad, baseline_policy, b_swim, orgs, brains, device, n_games=10, seed_base=7600)
            avg_gd = 0.5 * (m_spec["gd"] + m_swim["gd"])
            avg_wr = 0.5 * (m_spec["win_rate"] + m_swim["win_rate"])
            min_wr = min(m_spec["win_rate"], m_swim["win_rate"])
            score = avg_gd * 12.0 + avg_wr * 20.0 + min_wr * 8.0
            meta = {
                "arch": args.arch, "hidden": args.hidden, "squad": eval_squad,
                "vs_spec_v2": m_spec, "vs_swim_v2": m_swim,
                "avg_gd": round(avg_gd, 2), "avg_wr": round(avg_wr, 3),
                "ag_steps": ag_steps,
            }
            payload = {
                "policy": policy.state_dict(), "opt": opt.state_dict(),
                "arch": args.arch, "hidden": args.hidden,
                "meta": meta, "best_score": max(best_score, score),
            }
            torch.save(payload, args.ckpt)
            policy.export_json(args.out, meta=meta)
            mark = ""
            if score >= best_score:
                best_score = score
                payload["best_score"] = best_score
                torch.save(payload, best_ckpt)
                policy.export_json(best_out, meta=meta)
                mark = " *BEST*"
            print(
                f"  [{upd:2d}/{args.updates}] {ag_steps:8,d} ag ({run_steps/elapsed:5,.0f}/s) kl={kl:.3f} | "
                f"vsSpec={m_spec['gf']:.2f}-{m_spec['ga']:.2f} (WR {100*m_spec['win_rate']:4.0f}%) | "
                f"vsSwim={m_swim['gf']:.2f}-{m_swim['ga']:.2f} (WR {100*m_swim['win_rate']:4.0f}%) | "
                f"hits={m_spec['orb_hits']:4.0f} pads={m_spec['pads']:3.1f} limp={m_spec['limp_pct']:4.1f}% | "
                f"light(std={m_spec['light_std']:.2f}, seeOrb={m_spec['light_see_orb']:+.2f}){mark}",
                flush=True,
            )

    print(f"Finished [{args.arch}] -> {args.out} (best_score={best_score:.2f})\n", flush=True)
    env.close()


if __name__ == "__main__":
    main()
