"""Consecutive 3-Stage Articulated Physics Soccer Trainer (Stage 1 -> Stage 2 -> Stage 3).

  --stage 1 (Pitch Sprint):     Fast upright sprinting, reversals, & agility across all 3 stadium pitches
  --stage 2 (Shooting Drills):  Direct transfer from Stage 1 -> dribble, get behind the ball, & score fast
  --stage 3 (1v1 Soccer League): Direct transfer from Stage 2 -> 4 distinct soccer bots battling head-to-head!
"""
import argparse
import copy
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from env import VecSoccerEnv, load_players, OBS_DIM, ACT_DIM
from model import SoccerPolicy


def cpg_soccer_action(bot_idx, t, obs_row):
    """Smooth 1.5 Hz biomechanical running primer reading obs[14..15] rhythm clock."""
    a = np.zeros(ACT_DIM, dtype=np.float32)
    s = float(obs_row[14])
    c = float(obs_row[15])
    dir_x = 1.0 if obs_row[16] >= 0.0 else -1.0
    body_a = float(np.arctan2(obs_row[4], obs_row[5]))
    body_w = float(obs_row[6]) * 8.0
    if bot_idx == 0:
        # Striker (kicking biped): tail1 (0), tail2 (1), th_L/sh_L/ft_L (2..4), th_R/sh_R/ft_R (5..7)
        err_a = body_a - dir_x * 0.06
        a[0] = np.clip(0.35 * err_a, -0.5, 0.5)
        a[1] = np.clip(0.35 * err_a, -0.5, 0.5)
        for base, sign in [(2, 1.0), (5, -1.0)]:
            swing = max(0.0, sign * s)
            hip = 1.0 * (err_a + 0.12 * body_w) + dir_x * (0.42 * (sign * c))
            knee = -dir_x * (0.06 + 0.52 * swing)
            hip_r = hip * np.radians(78.0)
            knee_r = knee * np.radians(120.0)
            ankle_r = -(body_a + hip_r + knee_r) - 0.85 * (err_a + 0.12 * body_w)
            ankle = ankle_r / np.radians(60.0)
            a[base] = np.clip(hip, -0.92, 0.92)
            a[base + 1] = np.clip(knee, -0.92, 0.92)
            a[base + 2] = np.clip(ankle, -0.92, 0.92)
    else:
        # Quadrupeds: Chipper (leg_off=2), Lobber (leg_off=3), Keeper (leg_off=2)
        leg_off = 3 if bot_idx == 2 else 2
        for m in range(leg_off):
            a[m] = np.clip(-body_a * 0.35, -0.30, 0.30)
        grav = np.clip(-0.45 * body_a / np.radians(78.0), -0.35, 0.35)
        for leg_i, sign in [(0, 1.0), (1, -1.0), (2, -1.0), (3, 1.0)]:
            hip = grav + dir_x * (-0.08 + 0.44 * (sign * c))
            swing = max(0.0, sign * s)
            knee = dir_x * (0.14 + 0.70 * swing)
            a[leg_off + leg_i * 2] = np.clip(hip, -0.92, 0.92)
            a[leg_off + leg_i * 2 + 1] = np.clip(knee, -0.92, 0.92)
    return a


def ppo_update(policy, opt, obs, raw, old_lp, adv, ret, done, h0_a, h0_v,
               seq_len=32, epochs=4, mb=4, ent_coef=0.0002, pg_scale=1.0, target_kl=0.015, max_log_std=-0.50):
    H, N, _ = obs.shape
    n_chunks = H // seq_len
    obs_c = obs.view(n_chunks, seq_len, N, -1).permute(1, 0, 2, 3).reshape(seq_len, n_chunks * N, -1)
    raw_c = raw.view(n_chunks, seq_len, N, -1).permute(1, 0, 2, 3).reshape(seq_len, n_chunks * N, -1)
    olp_c = old_lp.view(n_chunks, seq_len, N).permute(1, 0, 2).reshape(seq_len, n_chunks * N)
    adv_c = adv.view(n_chunks, seq_len, N).permute(1, 0, 2).reshape(seq_len, n_chunks * N)
    ret_c = ret.view(n_chunks, seq_len, N).permute(1, 0, 2).reshape(seq_len, n_chunks * N)
    dn_c = done.view(n_chunks, seq_len, N).permute(1, 0, 2).reshape(seq_len, n_chunks * N)
    ha_c = h0_a.reshape(n_chunks * N, -1)
    hv_c = h0_v.reshape(n_chunks * N, -1)

    adv_c = (adv_c - adv_c.mean()) / (adv_c.std() + 1e-8)
    M = n_chunks * N
    bs = max(1, M // mb)
    last_kl = 0.0
    for _ in range(epochs):
        perm = torch.randperm(M, device=obs.device)
        kls = []
        for s0 in range(0, M, bs):
            idx = perm[s0:s0 + bs]
            lp, ent, val = policy.eval_seq(obs_c[:, idx], raw_c[:, idx], dn_c[:, idx], ha_c[idx], hv_c[idx], max_log_std=max_log_std)
            logr = lp - olp_c[:, idx]
            ratio = logr.exp()
            a_i = adv_c[:, idx]
            pg1 = -a_i * ratio
            pg2 = -a_i * torch.clamp(ratio, 0.85, 1.15)
            pg_loss = torch.max(pg1, pg2).mean()
            v_loss = 0.5 * (val - ret_c[:, idx]).pow(2).mean()
            loss = pg_scale * pg_loss + 0.5 * v_loss - pg_scale * ent_coef * ent.mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            opt.step()
            with torch.no_grad():
                kls.append(((ratio - 1.0) - logr).mean().item())
        last_kl = float(np.mean(kls))
        if pg_scale > 0.0 and last_kl > target_kl * 1.6:
            break
    return last_kl


def prime_sprint_policy(policy, players, bot_idx, device, steps=16384):
    """Quick 10-second supervised gait primer so each bot starts running smoothly upright."""
    N = 16
    H = 64
    ev = VecSoccerEnv(players, n_envs=N)
    obs_list, act_list = [], []
    for i in range(N):
        ev.reset_one(i, bot_idx, bot_idx, pitch=i % 3, mode=1, seed=100 + i)
    t_env = np.zeros(N, dtype=np.float64)
    zb = np.zeros((N, ACT_DIM), dtype=np.float32)
    n_roll = max(1, steps // (N * H))
    for _ in range(n_roll):
        o_seq = np.zeros((H, N, OBS_DIM), dtype=np.float32)
        a_seq = np.zeros((H, N, ACT_DIM), dtype=np.float32)
        for s in range(H):
            o_seq[s] = ev.obs_a
            for i in range(N):
                a_seq[s, i] = cpg_soccer_action(bot_idx, t_env[i], ev.obs_a[i])
            ev.step(a_seq[s], zb, shaping_w=1.0)
            t_env += 0.05
            for i in np.where(ev.done > 0)[0]:
                ev.reset_one(int(i), bot_idx, bot_idx, pitch=int(i) % 3, mode=1, seed=int(1000 + i + s))
                t_env[i] = 0.0
        obs_list.append(o_seq); act_list.append(a_seq)
    ev.close()

    opt = optim.Adam(policy.parameters(), lr=3.0e-3)
    obs_t = torch.from_numpy(np.concatenate(obs_list, axis=1)).to(device)  # (H, B, OBS)
    act_t = torch.from_numpy(np.concatenate(act_list, axis=1)).to(device)
    B = obs_t.shape[1]
    loss_v = 0.0
    for _ in range(90):
        h = torch.zeros(1, B, policy.hidden, device=device)
        xa = torch.tanh(policy.a_fc(obs_t))
        ya, _ = policy.a_gru(xa, h)
        pred = torch.tanh(policy.a_out(ya))
        loss = (pred - act_t).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        loss_v = float(loss.item())
    # Zero out weights reading unused Stage 2/3 opponent columns (28..38) and stage flag (9) for zero-shift transfer
    with torch.no_grad():
        policy.a_fc.weight[:, 28:38].zero_()
        policy.a_fc.weight[:, 9].zero_()
        policy.log_std.fill_(-0.72)
    return loss_v


@torch.no_grad()
def eval_solo(policy, players, bot_idx, mode, device, pitches=(0, 1, 2), seeds=(7, 19, 42)):
    cases = [(p, s) for p in pitches for s in seeds]
    M = len(cases)
    ev = VecSoccerEnv(players, n_envs=M)
    for i, (p, s) in enumerate(cases):
        ev.reset_one(i, bot_idx, bot_idx, pitch=p, mode=mode, seed=s)
    obs = ev.obs_a
    h = policy.init_hidden(M, device)
    zb = np.zeros((M, ACT_DIM), dtype=np.float32)
    finished = np.zeros(M, dtype=bool)
    for _ in range(505):
        act, _, _, _, h = policy.step_single(torch.from_numpy(obs).to(device), h, deterministic=True)
        obs, _, _, _, done, _ = ev.step(act.cpu().numpy(), zb, shaping_w=1.0)
        finished |= (done > 0)
        if finished.all():
            break
    st = ev.stats()
    ev.close()
    p_scores = {p: float(st[pi * len(seeds):(pi + 1) * len(seeds), 0].mean()) for pi, p in enumerate(pitches)}
    return {
        "mean": float(st[:, 0].mean()),
        "p_scores": p_scores,
        "own_goals": float(st[:, 2].sum()),
        "upright": float(st[:, 3].mean()),
    }


def train_solo_stage(args):
    players = load_players()
    bot_idx = args.bot
    name = players[bot_idx]["name"]
    mode = 1 if args.stage == 1 else 2
    stage_lbl = "Stage 1 Pitch Sprint" if mode == 1 else "Stage 2 Shooting Drills"
    device = torch.device("cpu")
    torch.manual_seed(args.seed + bot_idx * 37)
    rng = np.random.default_rng(args.seed + bot_idx * 37)

    policy = SoccerPolicy(OBS_DIM, ACT_DIM, hidden=args.hidden).to(device)
    if args.init and os.path.exists(args.init):
        ck = torch.load(args.init, map_location=device, weights_only=False)
        sd = dict(ck["best_policy"] if ck.get("best_policy") is not None else ck["policy"])
        policy.load_state_dict(sd, strict=False)
        with torch.no_grad():
            policy.log_std.fill_(-0.72)
        print(f"Direct consecutive transfer for {name} from {args.init} (ZERO bridge!)", flush=True)
    elif mode == 1 and args.prime_steps > 0:
        loss_v = prime_sprint_policy(policy, players, bot_idx, device, steps=args.prime_steps)
        ev0 = eval_solo(policy, players, bot_idx, mode=1, device=device)
        print(f"  [Gait Primer] {name}: targets={ev0['mean']:.1f} up={100*ev0['upright']:.1f}% loss={loss_v:.4f}", flush=True)

    optimizer = optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.ckpt:
        os.makedirs(os.path.dirname(os.path.abspath(args.ckpt)), exist_ok=True)

    N, H, S = args.envs, args.horizon, args.seq_len
    n_chunks = H // S
    total_updates = max(1, args.steps // (N * H))
    env = VecSoccerEnv(players, n_envs=N)

    def reset_i(i):
        r = rng.random()
        pitch = 0 if r < 0.50 else (1 if r < 0.78 else 2)
        env.reset_one(i, bot_idx, bot_idx, pitch=pitch, mode=mode, seed=int(rng.integers(1, 200000)))

    for i in range(N):
        reset_i(i)
    obs = env.obs_a
    h_a = policy.init_hidden(N, device)
    zb = np.zeros((N, ACT_DIM), dtype=np.float32)

    best_score = -1e9
    best_sd = copy.deepcopy(policy.state_dict())
    print(f"=== {stage_lbl}: [{bot_idx}] {name} | steps={args.steps:,} ({total_updates} upd) ===", flush=True)
    t0 = time.perf_counter()

    for upd in range(1, total_updates + 1):
        prog = upd / total_updates
        cur_lr = args.lr * (0.30 + 0.70 * 0.5 * (1.0 + np.cos(np.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        cur_max_ls = -0.55 - 0.65 * prog

        buf_obs = torch.zeros((H, N, OBS_DIM), device=device)
        buf_raw = torch.zeros((H, N, ACT_DIM), device=device)
        buf_lp = torch.zeros((H, N), device=device)
        buf_rew = torch.zeros((H, N), device=device)
        buf_done = torch.zeros((H, N), device=device)
        buf_val = torch.zeros((H, N), device=device)
        h0_a = torch.zeros((n_chunks, N, policy.hidden), device=device)
        h0_v = torch.zeros((n_chunks, N, policy.hidden), device=device)

        ep_sc = []
        for step in range(H):
            if step % S == 0:
                ci = step // S
                h0_a[ci] = h_a[0].detach()
                h0_v[ci] = h_a[1].detach()
            oa_t = torch.from_numpy(obs).to(device)
            with torch.no_grad():
                act, raw, lp, val, h_a = policy.step_single(oa_t, h_a, max_log_std=cur_max_ls)
            buf_obs[step] = oa_t; buf_raw[step] = raw; buf_lp[step] = lp; buf_val[step] = val
            obs, _, rew, _, done, score_v = env.step(act.cpu().numpy(), zb, shaping_w=1.0)
            buf_rew[step] = torch.from_numpy(rew).to(device)
            buf_done[step] = torch.from_numpy(done.astype(np.float32)).to(device)
            done_ids = np.where(done > 0)[0]
            if len(done_ids) > 0:
                for idx in done_ids:
                    ep_sc.append(max(0, int(score_v[idx])))
                    reset_i(int(idx))
                d_t = torch.from_numpy(done_ids).to(device)
                h_a[0][:, d_t] = 0.0; h_a[1][:, d_t] = 0.0

        with torch.no_grad():
            _, _, _, nv, _ = policy.step_single(torch.from_numpy(obs).to(device), h_a, deterministic=True)
            adv = torch.zeros_like(buf_rew)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(H)):
                nt = 1.0 - buf_done[t]
                nv_t = nv if t == H - 1 else buf_val[t + 1]
                delta = buf_rew[t] + 0.992 * nv_t * nt - buf_val[t]
                last_gae = delta + 0.992 * 0.95 * nt * last_gae
                adv[t] = last_gae
            ret = adv + buf_val

        pg_scale = 0.0 if upd <= args.critic_burnin else 1.0
        cur_ent = max(0.0, args.ent * (1.0 - prog))
        kl = ppo_update(
            policy, optimizer, buf_obs, buf_raw, buf_lp, adv, ret, buf_done, h0_a, h0_v,
            seq_len=S, epochs=4, mb=4, ent_coef=cur_ent, pg_scale=pg_scale, target_kl=0.015, max_log_std=cur_max_ls,
        )

        eval_every = max(4, total_updates // 8)
        if upd == 1 or upd % eval_every == 0 or upd == total_updates:
            elapsed = time.perf_counter() - t0
            steps_done = upd * N * H
            ev = eval_solo(policy, players, bot_idx, mode=mode, device=device)
            score = ev["mean"] * 2.5 + 3.0 * ev["upright"] - 1.5 * ev["own_goals"]
            if score > best_score:
                best_score = score
                best_sd = copy.deepcopy(policy.state_dict())
                policy.export_json(args.out, meta={
                    "bot": bot_idx, "name": name, "stage": f"s{args.stage}",
                    "steps": steps_done, "score": round(ev["mean"], 2), "upright_pct": round(100 * ev["upright"], 1),
                })
            if args.ckpt:
                torch.save({"policy": policy.state_dict(), "best_policy": best_sd, "best_score": best_score}, args.ckpt)
            ps = ev["p_scores"]
            lbl = "targets" if mode == 1 else "goals"
            og_str = f" og={int(ev['own_goals'])}" if mode == 2 else ""
            tr_m = float(np.mean(ep_sc)) if ep_sc else 0.0
            print(
                f"  [{upd:2d}/{total_updates}] {steps_done:7,d} ({steps_done/elapsed:5,.0f}/s) kl={kl:.3f} tr={tr_m:3.1f} | "
                f"DET {lbl}={ev['mean']:4.1f} [P0:{ps[0]:.1f} P1:{ps[1]:.1f} P2:{ps[2]:.1f}] up={100*ev['upright']:4.1f}%{og_str}",
                flush=True,
            )
    print(f"Finished {stage_lbl} {name}: best={best_score:.2f} -> {args.out}\n", flush=True)
    env.close()


@torch.no_grad()
def eval_soccer_league(policies, players, device, pitches=(0, 1, 2)):
    B = len(players)
    pairs = [(a, b, p) for a in range(B) for b in range(B) for p in pitches]
    M = len(pairs)
    ev = VecSoccerEnv(players, n_envs=M)
    for i, (a, b, p) in enumerate(pairs):
        ev.reset_one(i, a, b, pitch=p, mode=0, seed=7 + i * 13)
    oa, ob = ev.obs_a, ev.obs_b
    ha = [p.init_hidden(M, device) for p in policies]
    hb = [p.init_hidden(M, device) for p in policies]
    a_ids = np.array([p[0] for p in pairs])
    b_ids = np.array([p[1] for p in pairs])
    finished = np.zeros(M, dtype=bool)
    win_arr = np.full(M, -1, dtype=np.int32)

    for _ in range(705):
        act_a = np.zeros((M, ACT_DIM), dtype=np.float32)
        act_b = np.zeros((M, ACT_DIM), dtype=np.float32)
        for bi in range(B):
            ma = np.where((a_ids == bi) & (~finished))[0]
            if len(ma) > 0:
                ht = (ha[bi][0][:, ma], ha[bi][1][:, ma])
                act, _, _, _, nh = policies[bi].step_single(torch.from_numpy(oa[ma]).to(device), ht, deterministic=True)
                act_a[ma] = act.cpu().numpy()
                ha[bi][0][:, ma], ha[bi][1][:, ma] = nh[0], nh[1]
            mb = np.where((b_ids == bi) & (~finished))[0]
            if len(mb) > 0:
                ht = (hb[bi][0][:, mb], hb[bi][1][:, mb])
                act, _, _, _, nh = policies[bi].step_single(torch.from_numpy(ob[mb]).to(device), ht, deterministic=True)
                act_b[mb] = act.cpu().numpy()
                hb[bi][0][:, mb], hb[bi][1][:, mb] = nh[0], nh[1]
        oa, ob, _, _, done, winner = ev.step(act_a, act_b, shaping_w=0.0)
        newly = (done > 0) & (~finished)
        if newly.any():
            win_arr[newly] = winner[newly]
            finished |= newly
            if finished.all():
                break

    st = ev.stats()
    ev.close()
    wins = np.zeros(B); games = np.zeros(B); gf = np.zeros(B); ga = np.zeros(B); up_s = np.zeros(B)
    for i, (a, b, _) in enumerate(pairs):
        games[a] += 1; games[b] += 1
        gf[a] += st[i, 0]; ga[a] += st[i, 1]; up_s[a] += st[i, 3]
        gf[b] += st[i, 1]; ga[b] += st[i, 0]; up_s[b] += st[i, 4]
        if win_arr[i] == 0: wins[a] += 1.0
        elif win_arr[i] == 1: wins[b] += 1.0
        else: wins[a] += 0.5; wins[b] += 0.5
    return wins / np.maximum(1, games), gf / np.maximum(1, games), ga / np.maximum(1, games), up_s / np.maximum(1, games)


def train_league_stage(args):
    players = load_players()
    B = len(players)
    device = torch.device("cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    policies, optimizers = [], []
    for bi, pl in enumerate(players):
        p = SoccerPolicy(OBS_DIM, ACT_DIM, hidden=args.hidden).to(device)
        cands = (
            [f"rl/ckpts/{pl['name']}_s3.pt", f"rl/ckpts/{pl['name']}_s2.pt", f"rl/ckpts/{pl['name']}_s1.pt"]
            if args.resume else
            [f"rl/ckpts/{pl['name']}_s2.pt", f"rl/ckpts/{pl['name']}_s1.pt"]
        )
        init_p = next((c for c in cands if os.path.exists(c)), "")
        if init_p:
            ck = torch.load(init_p, map_location=device, weights_only=False)
            sd = dict(ck["best_policy"] if ck.get("best_policy") is not None else ck["policy"])
            p.load_state_dict(sd, strict=False)
            print(f"Loaded Stage 3 soccer bot [{bi}] {pl['name']} from {init_p}", flush=True)
        with torch.no_grad():
            p.log_std.fill_(-0.72)
        policies.append(p)
        optimizers.append(optim.Adam(p.parameters(), lr=args.lr, eps=1e-5))

    N, H, S = args.envs, args.horizon, args.seq_len
    n_chunks = H // S
    total_updates = max(1, args.steps // (N * H))
    env = VecSoccerEnv(players, n_envs=N)
    a_ids = np.zeros(N, dtype=np.int32)
    b_ids = np.zeros(N, dtype=np.int32)

    def reset_i(i):
        a = int(i % B)
        b = int(rng.integers(0, B)) if rng.random() < 0.80 else a
        r = rng.random()
        pitch = 0 if r < 0.55 else (1 if r < 0.80 else 2)
        a_ids[i] = a; b_ids[i] = b
        env.reset_one(i, a, b, pitch=pitch, mode=0, seed=int(rng.integers(1, 500000)))

    for i in range(N):
        reset_i(i)
    oa, ob = env.obs_a, env.obs_b
    ha = [p.init_hidden(N, device) for p in policies]
    hb = [p.init_hidden(N, device) for p in policies]

    print(f"=== Stage 3 Live 1v1 Articulated Physics Soccer League ({B} bots) | steps={args.steps:,} ({total_updates} upd) ===", flush=True)
    t0 = time.perf_counter()

    for upd in range(1, total_updates + 1):
        prog = upd / total_updates
        cur_lr = args.lr * (0.30 + 0.70 * 0.5 * (1.0 + np.cos(np.pi * prog)))
        for opt in optimizers:
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
        cur_max_ls = -0.60 - 0.65 * prog
        sw = float(1.0 - 0.55 * prog)

        buf_obs_a = torch.zeros((H, N, OBS_DIM), device=device)
        buf_raw_a = torch.zeros((H, N, ACT_DIM), device=device)
        buf_lp_a = torch.zeros((H, N), device=device)
        buf_rew_a = torch.zeros((H, N), device=device)
        buf_val_a = torch.zeros((H, N), device=device)
        buf_done = torch.zeros((H, N), device=device)
        h0_a_c = torch.zeros((n_chunks, N, args.hidden), device=device)
        h0_v_c = torch.zeros((n_chunks, N, args.hidden), device=device)

        for step in range(H):
            if step % S == 0:
                ci = step // S
                for i in range(N):
                    bi = a_ids[i]
                    h0_a_c[ci, i] = ha[bi][0][0, i].detach()
                    h0_v_c[ci, i] = ha[bi][1][0, i].detach()
            act_a = np.zeros((N, ACT_DIM), dtype=np.float32)
            act_b = np.zeros((N, ACT_DIM), dtype=np.float32)
            for bi in range(B):
                ma = np.where(a_ids == bi)[0]
                if len(ma) > 0:
                    oa_t = torch.from_numpy(oa[ma]).to(device)
                    ht = (ha[bi][0][:, ma], ha[bi][1][:, ma])
                    with torch.no_grad():
                        act, raw, lp, val, nh = policies[bi].step_single(oa_t, ht, max_log_std=cur_max_ls)
                    act_a[ma] = act.cpu().numpy()
                    buf_obs_a[step, ma] = oa_t; buf_raw_a[step, ma] = raw; buf_lp_a[step, ma] = lp; buf_val_a[step, ma] = val
                    ha[bi][0][:, ma], ha[bi][1][:, ma] = nh[0], nh[1]
                mb = np.where(b_ids == bi)[0]
                if len(mb) > 0:
                    ob_t = torch.from_numpy(ob[mb]).to(device)
                    ht = (hb[bi][0][:, mb], hb[bi][1][:, mb])
                    with torch.no_grad():
                        act, _, _, _, nh = policies[bi].step_single(ob_t, ht, max_log_std=cur_max_ls)
                    act_b[mb] = act.cpu().numpy()
                    hb[bi][0][:, mb], hb[bi][1][:, mb] = nh[0], nh[1]

            oa, ob, ra, _, done, _ = env.step(act_a, act_b, shaping_w=sw)
            buf_rew_a[step] = torch.from_numpy(ra).to(device)
            buf_done[step] = torch.from_numpy(done.astype(np.float32)).to(device)
            done_ids = np.where(done > 0)[0]
            if len(done_ids) > 0:
                for idx in done_ids:
                    reset_i(int(idx))
                d_t = torch.from_numpy(done_ids).to(device)
                for bi in range(B):
                    ha[bi][0][:, d_t] = 0.0; ha[bi][1][:, d_t] = 0.0
                    hb[bi][0][:, d_t] = 0.0; hb[bi][1][:, d_t] = 0.0

        next_v = torch.zeros(N, device=device)
        with torch.no_grad():
            for bi in range(B):
                ma = np.where(a_ids == bi)[0]
                if len(ma) > 0:
                    ht = (ha[bi][0][:, ma], ha[bi][1][:, ma])
                    _, _, _, nv, _ = policies[bi].step_single(torch.from_numpy(oa[ma]).to(device), ht, deterministic=True)
                    next_v[ma] = nv
            adv = torch.zeros_like(buf_rew_a)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(H)):
                nt = 1.0 - buf_done[t]
                nv = next_v if t == H - 1 else buf_val_a[t + 1]
                delta = buf_rew_a[t] + 0.992 * nv * nt - buf_val_a[t]
                last_gae = delta + 0.992 * 0.95 * nt * last_gae
                adv[t] = last_gae
            ret = adv + buf_val_a

        pg_scale = 0.0 if upd <= args.critic_burnin else 1.0
        cur_ent = max(0.0, args.ent * (1.0 - prog))
        kls = []
        for bi in range(B):
            ma = np.where(a_ids == bi)[0]
            kl = ppo_update(
                policies[bi], optimizers[bi],
                buf_obs_a[:, ma], buf_raw_a[:, ma], buf_lp_a[:, ma], adv[:, ma], ret[:, ma], buf_done[:, ma],
                h0_a_c[:, ma], h0_v_c[:, ma],
                seq_len=S, epochs=4, mb=4, ent_coef=cur_ent, pg_scale=pg_scale, target_kl=0.016, max_log_std=cur_max_ls,
            )
            kls.append(kl)

        eval_every = max(4, total_updates // 8)
        if upd == 1 or upd % eval_every == 0 or upd == total_updates:
            elapsed = time.perf_counter() - t0
            steps_done = upd * N * H
            wr, gf, ga, up = eval_soccer_league(policies, players, device)
            for bi, pl in enumerate(players):
                policies[bi].export_json(f"trained/{pl['name']}_s3.json", meta={
                    "bot": bi, "name": pl["name"], "stage": "s3",
                    "steps": steps_done, "win_rate": round(100 * float(wr[bi]), 1),
                    "goals_for": round(float(gf[bi]), 2), "upright_pct": round(100 * float(up[bi]), 1),
                })
                torch.save({"policy": policies[bi].state_dict(), "best_policy": policies[bi].state_dict()}, f"rl/ckpts/{pl['name']}_s3.pt")
            s_str = " | ".join(f"{players[i]['name'][:4]}:{100*wr[i]:2.0f}%({gf[i]:.1f}-{ga[i]:.1f} u{100*up[i]:2.0f})" for i in range(B))
            print(f"  [{upd:2d}/{total_updates}] {steps_done:7,d} ({steps_done/elapsed:4,.0f}/s) kl={np.mean(kls):.3f} | {s_str}", flush=True)

    print("Finished Stage 3 1v1 Articulated Physics Soccer League!\n", flush=True)
    env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2, 3], default=1)
    ap.add_argument("--bot", type=int, default=0)
    ap.add_argument("--init", type=str, default="")
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--horizon", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--steps", type=int, default=458752)
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--lr", type=float, default=4.5e-4)
    ap.add_argument("--ent", type=float, default=0.00025)
    ap.add_argument("--prime-steps", type=int, default=16384)
    ap.add_argument("--critic-burnin", type=int, default=4)
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--out", type=str, default="trained/Striker_s1.json")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()
    if args.stage in (1, 2):
        train_solo_stage(args)
    else:
        train_league_stage(args)


if __name__ == "__main__":
    main()
