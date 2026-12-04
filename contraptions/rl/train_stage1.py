"""Stage 1 Coin-Course Locomotion Trainer for Articulated Wheel-Free Walkers (Strider & Raptor).

Trains smooth pose-controlled muscle-servo walkers purely from scratch to:
  1. Walk smoothly BOTH left and right on demand toward target coins
  2. Climb up and down Tier 2 Stepped Arena (26px vertical steps + ramps)
  3. Balance over Rolling Ridge, Boulder Yard, and Seesaw Bridge
  4. Stay upright (>=90% of the time), smooth (low jerk), and intact (0 self-snaps!)

Usage:
  python rl/train_stage1.py --bot 0 --steps 650000 --out trained/Strider.json --ckpt rl/ckpts/Strider_s1.pt
  python rl/train_stage1.py --bot 1 --steps 650000 --out trained/Raptor.json  --ckpt rl/ckpts/Raptor_s1.pt
"""
import argparse
import copy
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from env import VecContraptionsEnv, load_walkers, OBS_DIM, ACT_DIM
from model import ContraptionPolicy


@torch.no_grad()
def eval_coin_course(policy, walkers, bot_idx, device, tiers=(0, 1, 2, 3, 4), seeds=(7, 19, 42)):
    """Strict Stage 1 Graduation Eval: deterministic 20s runs across all 5 arenas x 3 seeds."""
    cases = [(t, s) for t in tiers for s in seeds]
    M = len(cases)
    ev = VecContraptionsEnv(walkers, n_envs=M)
    for i, (t, s) in enumerate(cases):
        ev.reset_one(i, bot_idx, bot_idx, tier=t, solo=2, script_b=s)
    obs = ev.obs_a
    h = policy.init_hidden(M, device)
    zero_b = np.zeros((M, ACT_DIM), dtype=np.float32)
    finished = np.zeros(M, dtype=bool)
    prev_a = np.zeros((M, ACT_DIM), dtype=np.float32)
    jerk_sum = np.zeros(M, dtype=np.float64)
    step_cnt = np.zeros(M, dtype=np.float64)

    for _ in range(405):
        oa_t = torch.from_numpy(obs).to(device)
        act, _, _, _, h = policy.step_single(oa_t, h, deterministic=True)
        an = act.cpu().numpy()
        act_mask = (obs[:, 36:132:8] > 0.5).astype(np.float32)
        da = ((an[:, :12] - prev_a[:, :12]) ** 2) * act_mask
        rms = np.sqrt(da.sum(axis=1) / np.maximum(1.0, act_mask.sum(axis=1)))
        jerk_sum[~finished] += rms[~finished]
        step_cnt[~finished] += 1.0
        prev_a = an
        obs, _, _, _, done, _ = ev.step(an, zero_b, shaping_w=1.0)
        finished |= (done > 0)
        if finished.all():
            break

    stats = ev.coin_stats()  # (M, 5): coins, upright_frac, snaps, reached_top, alive
    ev.close()

    coins = stats[:, 0]
    upright = stats[:, 1]
    snaps = stats[:, 2]
    reached_top = stats[:, 3]
    alive = stats[:, 4]
    jerk = jerk_sum / np.maximum(1.0, step_cnt)

    t_coins = {}
    for ti, t in enumerate(tiers):
        sl = slice(ti * len(seeds), (ti + 1) * len(seeds))
        t_coins[t] = float(coins[sl].mean())
    t2_sl = slice(tiers.index(2) * len(seeds), (tiers.index(2) + 1) * len(seeds))
    t2_top = float(reached_top[t2_sl].mean())

    return {
        "mean_coins": float(coins.mean()),
        "t_coins": t_coins,
        "t2_top": t2_top,
        "upright": float(upright.mean()),
        "snaps": float(snaps.sum()),
        "alive": float(alive.mean()),
        "jerk": float(jerk.mean()),
    }


def ppo_update(policy, optimizer, obs_seq, raw_seq, lp_seq, adv_seq, ret_seq, done_seq, h0_a, h0_v,
               seq_len=64, epochs=4, mb=4, clip=0.18, ent_coef=0.001, vf_coef=0.5, pg_scale=1.0, target_kl=0.020, max_log_std=-0.35):
    H, N, _ = obs_seq.shape
    n_chunks = H // seq_len
    B = N * n_chunks
    obs_c = obs_seq.view(n_chunks, seq_len, N, OBS_DIM).permute(1, 0, 2, 3).reshape(seq_len, B, OBS_DIM)
    raw_c = raw_seq.view(n_chunks, seq_len, N, ACT_DIM).permute(1, 0, 2, 3).reshape(seq_len, B, ACT_DIM)
    lp_c = lp_seq.view(n_chunks, seq_len, N).permute(1, 0, 2).reshape(seq_len, B)
    adv_c = adv_seq.view(n_chunks, seq_len, N).permute(1, 0, 2).reshape(seq_len, B)
    ret_c = ret_seq.view(n_chunks, seq_len, N).permute(1, 0, 2).reshape(seq_len, B)
    done_c = done_seq.view(n_chunks, seq_len, N).permute(1, 0, 2).reshape(seq_len, B)
    ha_c = h0_a.reshape(1, B, policy.hidden)
    hv_c = h0_v.reshape(1, B, policy.hidden)

    actor_params = [p for n, p in policy.named_parameters() if not n.startswith("v_")]
    critic_params = [p for n, p in policy.named_parameters() if n.startswith("v_")]
    adv_c = (adv_c - adv_c.mean()) / (adv_c.std() + 1e-8)
    bs = max(16, B // mb)
    last_kl, last_ent = 0.0, 0.0
    for _ in range(epochs):
        perm = torch.randperm(B, device=obs_seq.device)
        kl_sum, ent_sum, kl_n = 0.0, 0.0, 0
        for i in range(0, B, bs):
            idx = perm[i:i + bs]
            new_lp, ent, new_v, mu_reg = policy.eval_sequences(
                obs_c[:, idx], raw_c[:, idx], done_c[:, idx], (ha_c[:, idx], hv_c[:, idx]), max_log_std=max_log_std
            )
            v_loss = 0.5 * ((new_v - ret_c[:, idx]) ** 2).mean()
            if pg_scale > 0.0:
                log_ratio = (new_lp - lp_c[:, idx]).clamp(-10.0, 10.0)
                ratio = log_ratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                kl_sum += approx_kl
                ent_sum += ent.mean().item()
                kl_n += 1
                pg1 = -adv_c[:, idx] * ratio
                pg2 = -adv_c[:, idx] * ratio.clamp(1 - clip, 1 + clip)
                pg_loss = torch.max(pg1, pg2).mean()
                loss = pg_scale * (pg_loss + 3e-4 * mu_reg) + vf_coef * v_loss - pg_scale * ent_coef * ent.mean()
            else:
                loss = vf_coef * v_loss
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(actor_params, 0.5)
            nn.utils.clip_grad_norm_(critic_params, 1.0)
            optimizer.step()
        if kl_n > 0:
            last_kl = kl_sum / kl_n
            last_ent = ent_sum / kl_n
            if pg_scale > 0.0 and last_kl > target_kl:
                break
    return last_kl, last_ent


def cpg_demo_action(obs, bot_idx):
    """Clean 1.5 Hz biomechanical gait primer reading obs[150..151] (1.5Hz clock) & obs[25] (coin dir)."""
    N = obs.shape[0]
    act = np.zeros((N, ACT_DIM), dtype=np.float32)
    s = obs[:, 150]  # sin(2*pi*1.5*t)
    c = obs[:, 151]  # cos(2*pi*1.5*t)
    dir_x = np.where(obs[:, 22] >= 0.0, 1.0, -1.0)
    body_a = np.arctan2(obs[:, 4], obs[:, 5])
    if bot_idx == 0:
        # Strider: crisp diagonal trot (BL+FR in phase, BR+FL opposite) + gentle gravity pitch balance
        grav = np.clip(-0.45 * body_a / np.radians(78.0), -0.35, 0.35)
        for leg_i, sign in [(0, 1.0), (1, -1.0), (2, -1.0), (3, 1.0)]:
            hip = grav + dir_x * (-0.08 + 0.45 * (sign * c))
            swing = np.maximum(0.0, sign * s)
            knee = dir_x * (0.14 + 0.72 * swing)
            act[:, leg_i * 2] = np.clip(hip, -0.92, 0.92)
            act[:, leg_i * 2 + 1] = np.clip(knee, -0.92, 0.92)
    elif bot_idx in (2, 3, 4):
        # Quadrupeds with weapon servos first:
        # bot 2 (Beetle): m0=horn, legs m1..8
        # bot 3 (Scorpion): m0..2=tail1/tail2/stinger, legs m3..10
        # bot 4 (Grappler): m0..1=arm1/arm2, legs m2..9, clamp0=OFF while running
        leg_off = 1 if bot_idx == 2 else (3 if bot_idx == 3 else 2)
        for m in range(leg_off):
            act[:, m] = np.clip(-body_a * 0.4, -0.35, 0.35)
        if bot_idx == 4:
            act[:, 12] = -0.8  # keep claw open while running coins!
        grav = np.clip(-0.45 * body_a / np.radians(78.0), -0.35, 0.35)
        for leg_i, sign in [(0, 1.0), (1, -1.0), (2, -1.0), (3, 1.0)]:
            hip = grav + dir_x * (-0.08 + 0.45 * (sign * c))
            swing = np.maximum(0.0, sign * s)
            knee = dir_x * (0.14 + 0.72 * swing)
            act[:, leg_off + leg_i * 2] = np.clip(hip, -0.92, 0.92)
            act[:, leg_off + leg_i * 2 + 1] = np.clip(knee, -0.92, 0.92)
    else:
        # Raptor: verified upright bipedal stride + flat-foot ankle balance + tail pitch trim
        # Motors: 0=tail1, 1=tail2, 2=th_L, 3=sh_L, 4=ft_L, 5=th_R, 6=sh_R, 7=ft_R
        bw = obs[:, 6] * 10.0
        err_a = body_a - dir_x * 0.14
        act[:, 0] = np.clip(0.35 * err_a, -0.5, 0.5)
        act[:, 1] = np.clip(0.35 * err_a, -0.5, 0.5)
        for base, sign in [(2, 1.0), (5, -1.0)]:
            swing = np.maximum(0.0, sign * s)
            hip = 1.0 * (err_a + 0.12 * bw) + dir_x * (0.45 * (sign * c))
            knee = dir_x * (0.06 + 0.55 * swing)
            hip_r = hip * np.radians(78.0)
            knee_r = knee * np.radians(120.0)
            ankle_r = -(body_a + hip_r + knee_r) - 0.85 * (err_a + 0.12 * bw)
            ankle = ankle_r / np.radians(60.0)
            act[:, base] = np.clip(hip, -0.92, 0.92)
            act[:, base + 1] = np.clip(knee, -0.92, 0.92)
            act[:, base + 2] = np.clip(ankle, -0.92, 0.92)
    return act


def prime_gait(policy, walkers, bot_idx, device, rng, steps=24576, epochs=25):
    """Fast (~6s) CPG gait primer so PPO starts from an upright walking gait instead of standing frozen!"""
    N = 64
    T = max(64, steps // N)
    ev = VecContraptionsEnv(walkers, n_envs=N)
    for i in range(N):
        tier = 0 if i % 2 == 0 else 1
        ev.reset_one(i, bot_idx, bot_idx, tier=tier, solo=2, script_b=int(rng.integers(1, 10000)),
                     dx0=float(rng.uniform(-40.0, 140.0)))
    obs_buf = np.zeros((T, N, OBS_DIM), dtype=np.float32)
    act_buf = np.zeros((T, N, ACT_DIM), dtype=np.float32)
    zb = np.zeros((N, ACT_DIM), dtype=np.float32)
    for t in range(T):
        obs_buf[t] = ev.obs_a
        a = cpg_demo_action(ev.obs_a, bot_idx)
        act_buf[t] = a
        _, _, _, _, done, _ = ev.step(a, zb)
        for idx in np.where(done > 0)[0]:
            ev.reset_one(int(idx), bot_idx, bot_idx, tier=int(idx) % 2, solo=2, script_b=int(rng.integers(1, 10000)))
    ev.close()

    with torch.no_grad():
        policy.gru.weight_ih_l0.mul_(0.05)
        policy.gru.weight_hh_l0.mul_(0.05)
        policy.gru.bias_ih_l0.zero_()
        policy.gru.bias_hh_l0.zero_()

    X = torch.from_numpy(obs_buf.reshape(-1, OBS_DIM)).to(device)
    Y = torch.from_numpy(act_buf.reshape(-1, ACT_DIM)).to(device)
    B = X.shape[0]
    bc_params = [q for n, q in policy.named_parameters() if not n.startswith("v_") and "gru" not in n and n != "log_std"]
    opt = optim.Adam(bc_params, lr=3e-3)
    bs = 256
    for _ in range(epochs):
        perm = torch.randperm(B, device=device)
        for i in range(0, B, bs):
            idx = perm[i:i + bs]
            ob = X[idx].clone()
            ob[:, 154:170] = 0.0  # prevent prev_act causal confusion!
            mk = policy.active_mask(ob)
            x0 = torch.tanh(policy.ln1(policy.fc1(ob)))
            pred = torch.tanh(policy.out(torch.tanh(policy.ln2(policy.fc2(x0)))))
            loss = (((pred - Y[idx]) ** 2) * mk).sum() / mk.sum().clamp(min=1.0)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(bc_params, 1.0)
            opt.step()
    with torch.no_grad():
        policy.fc1.weight[:, 14].zero_()
        policy.fc1.weight[:, 26:31].zero_()
        policy.fc1.weight[:, 154:170].zero_()
        policy.fc1.weight[:, 170:200].zero_()
        policy.log_std.fill_(-0.75)
    ev_res = eval_coin_course(policy, walkers, bot_idx, device)
    tc = ev_res["t_coins"]
    print(f"  [Gait Primer] {walkers[bot_idx]['name']}: coins={ev_res['mean_coins']:.1f} [T0:{tc[0]:.1f} T1:{tc[1]:.1f} T2:{tc[2]:.1f} T3:{tc[3]:.1f} T4:{tc[4]:.1f}] up={100*ev_res['upright']:.1f}% sn={int(ev_res['snaps'])} loss={loss.item():.4f}", flush=True)
    return ev_res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bot", type=int, default=0, help="Walker index (0=Strider, 1=Raptor)")
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--horizon", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--steps", type=int, default=786_432)
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--lr", type=float, default=6.0e-4)
    ap.add_argument("--ent", type=float, default=0.0005)
    ap.add_argument("--prime-steps", type=int, default=0, help="Optional fast CPG gait primer steps (e.g. 24576)")
    ap.add_argument("--critic-burnin", type=int, default=6)
    ap.add_argument("--flat-frac", type=float, default=0.15, help="Initial fraction focused on Flat + Rolling Ridge before Stepped/Boulder/Seesaw")
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--load-best", action="store_true")
    ap.add_argument("--out", type=str, default="trained/Strider.json")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    walkers = load_walkers()
    bot_idx = args.bot
    bot_name = walkers[bot_idx]["name"]
    device = torch.device("cpu")
    torch.manual_seed(args.seed + bot_idx * 31)
    rng = np.random.default_rng(args.seed + bot_idx * 31)

    policy = ContraptionPolicy(OBS_DIM, ACT_DIM, hidden=args.hidden, discrete=False).to(device)
    with torch.no_grad():
        policy.log_std.fill_(-0.55)
    optimizer = optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)

    best_score = -1e9
    best_sd = None
    prev_steps = 0
    burnin_updates = 0

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.ckpt:
        os.makedirs(os.path.dirname(os.path.abspath(args.ckpt)), exist_ok=True)
        if os.path.exists(args.ckpt):
            ck = torch.load(args.ckpt, map_location=device, weights_only=False)
            sd = dict(ck["best_policy"] if (args.load_best and ck.get("best_policy") is not None) else ck["policy"])
            sd.pop("mbins", None)
            policy.load_state_dict(sd, strict=False)
            if not args.load_best and "optimizer" in ck:
                try:
                    optimizer.load_state_dict(ck["optimizer"])
                except Exception:
                    pass
            best_score = float(ck.get("best_score", -1e9))
            best_sd = ck.get("best_policy")
            prev_steps = int(ck.get("total_steps", 0))
            if args.load_best:
                burnin_updates = 4
            print(f"Resumed {bot_name} from {args.ckpt} (prev_steps={prev_steps:,}, best_score={best_score:.2f})", flush=True)
    if prev_steps == 0 and args.prime_steps > 0:
        prime_gait(policy, walkers, bot_idx, device, rng, steps=args.prime_steps)
        burnin_updates = args.critic_burnin

    N, H, S = args.envs, args.horizon, args.seq_len
    n_chunks = H // S
    total_updates = max(1, args.steps // (N * H))
    flat_updates = int(total_updates * args.flat_frac)

    env = VecContraptionsEnv(walkers, n_envs=N)

    def reset_env(i, phase2):
        if not phase2:
            tier = 0 if rng.random() < 0.55 else 1
            ang0 = float(rng.uniform(-0.45, 0.45)) if rng.random() < 0.15 else 0.0
        else:
            # Heavy focus on Tier 2 Stepped Arena + all 5 terrains!
            r = rng.random()
            if r < 0.44: tier = 2
            elif r < 0.58: tier = 0
            elif r < 0.72: tier = 1
            elif r < 0.86: tier = 3
            else: tier = 4
            ang0 = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.55, 1.35)) if rng.random() < 0.12 else 0.0
        dx0 = float(rng.uniform(-45.0, 180.0)) if tier != 4 else float(rng.uniform(-40.0, 120.0))
        seed = int(rng.integers(1, 100000))
        env.reset_one(i, bot_idx, bot_idx, tier=tier, solo=2, script_b=seed, dx0=dx0, ang0=ang0)

    for i in range(N):
        reset_env(i, phase2=(flat_updates == 0))
    obs = env.obs_a
    h_a = policy.init_hidden(N, device)
    zero_b = np.zeros((N, ACT_DIM), dtype=np.float32)

    print(f"=== Stage 1 Coin-Course Training: [{bot_idx}] {bot_name} | H={args.hidden} continuous servo | steps={args.steps:,} ({total_updates} upd) ===", flush=True)
    t0 = time.perf_counter()

    def save_ckpt(steps_now):
        if args.ckpt:
            torch.save({
                "policy": policy.state_dict(),
                "best_policy": best_sd,
                "optimizer": optimizer.state_dict(),
                "best_score": best_score,
                "total_steps": prev_steps + steps_now,
            }, args.ckpt)

    for upd in range(1, total_updates + 1):
        phase2 = upd > flat_updates
        prog = upd / total_updates
        cur_lr = args.lr * (0.35 + 0.65 * 0.5 * (1.0 + np.cos(np.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        cur_max_ls = -0.45 - 0.85 * prog  # std cap: 0.64 -> 0.27

        if upd == flat_updates + 1 and flat_updates > 0:
            print(f"  -> Advancing {bot_name} from Phase 1a (Flat/Ridge) to Phase 1b (Stepped Arena + All 5 Terrains!)", flush=True)
            for i in range(N):
                reset_env(i, phase2=True)
            h_a = policy.init_hidden(N, device)

        buf_obs = torch.zeros((H, N, OBS_DIM), device=device)
        buf_raw = torch.zeros((H, N, ACT_DIM), device=device)
        buf_lp = torch.zeros((H, N), device=device)
        buf_rew = torch.zeros((H, N), device=device)
        buf_done = torch.zeros((H, N), device=device)
        buf_val = torch.zeros((H, N), device=device)
        h0_a_chunks = torch.zeros((n_chunks, N, policy.hidden), device=device)
        h0_v_chunks = torch.zeros((n_chunks, N, policy.hidden), device=device)

        ep_coins = []
        for step in range(H):
            if step % S == 0:
                ci = step // S
                h0_a_chunks[ci] = h_a[0].detach()
                h0_v_chunks[ci] = h_a[1].detach()
            oa_t = torch.from_numpy(obs).to(device)
            with torch.no_grad():
                act, raw, lp, val, h_a = policy.step_single(oa_t, h_a, max_log_std=cur_max_ls)
            buf_obs[step] = oa_t
            buf_raw[step] = raw
            buf_lp[step] = lp
            buf_val[step] = val

            obs, _, rew, _, done, winner = env.step(act.cpu().numpy(), zero_b, shaping_w=1.0)
            buf_rew[step] = torch.from_numpy(rew).to(device)
            buf_done[step] = torch.from_numpy(done.astype(np.float32)).to(device)

            done_ids = np.where(done > 0)[0]
            if len(done_ids) > 0:
                for idx in done_ids:
                    ep_coins.append(max(0, int(winner[idx])))
                    reset_env(int(idx), phase2=phase2)
                d_t = torch.from_numpy(done_ids).to(device)
                h_a[0][:, d_t] = 0.0
                h_a[1][:, d_t] = 0.0

        with torch.no_grad():
            _, _, _, next_v, _ = policy.step_single(torch.from_numpy(obs).to(device), h_a, deterministic=True)
            adv = torch.zeros_like(buf_rew)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(H)):
                nt = 1.0 - buf_done[t]
                nv = next_v if t == H - 1 else buf_val[t + 1]
                delta = buf_rew[t] + 0.992 * nv * nt - buf_val[t]
                last_gae = delta + 0.992 * 0.95 * nt * last_gae
                adv[t] = last_gae
            ret = adv + buf_val

        pg_scale = 0.0 if upd <= burnin_updates else 1.0
        cur_ent = max(0.0, args.ent * (1.0 - prog))
        last_kl, last_ent = ppo_update(
            policy, optimizer, buf_obs, buf_raw, buf_lp, adv, ret, buf_done, h0_a_chunks, h0_v_chunks,
            seq_len=S, epochs=4, mb=4, ent_coef=cur_ent, pg_scale=pg_scale, target_kl=0.020, max_log_std=cur_max_ls,
        )

        eval_every = max(3, total_updates // 12)
        if upd == 1 or upd % eval_every == 0 or upd == total_updates:
            elapsed = time.perf_counter() - t0
            steps_done = upd * N * H
            ev_res = eval_coin_course(policy, walkers, bot_idx, device)
            score = (
                ev_res["mean_coins"] * (0.3 + 0.7 * ev_res["upright"])
                + 0.85 * ev_res["t_coins"][2] * (0.3 + 0.7 * ev_res["upright"])
                + 4.0 * ev_res["upright"]
                + 1.5 * ev_res["t2_top"]
                + 2.8 * ev_res["alive"]
                - 3.0 * ev_res["snaps"]
            )
            if score >= best_score:
                best_score = score
                best_sd = copy.deepcopy(policy.state_dict())
                policy.export_json(args.out, meta={
                    "bot": bot_idx, "name": bot_name, "stage": 1,
                    "steps": prev_steps + steps_done,
                    "mean_coins": round(ev_res["mean_coins"], 2),
                    "t2_coins": round(ev_res["t_coins"][2], 2),
                    "upright_pct": round(100 * ev_res["upright"], 1),
                    "snaps": int(ev_res["snaps"]),
                })
            save_ckpt(steps_done)
            tc = ev_res["t_coins"]
            tr_c = float(np.mean(ep_coins)) if ep_coins else 0.0
            ph = "P1b(ALL)" if phase2 else "P1a(FLT)"
            print(
                f"  [{upd:2d}/{total_updates}] {ph} | {steps_done:7,d} ({steps_done/elapsed:4,.0f}/s) kl={last_kl:.3f} std={np.exp(policy.log_std.mean().item()):.2f} trC={tr_c:4.1f} | "
                f"DET coins={ev_res['mean_coins']:4.1f} [T0:{tc[0]:.1f} T1:{tc[1]:.1f} T2:{tc[2]:.1f} T3:{tc[3]:.1f} T4:{tc[4]:.1f}] "
                f"top2={100*ev_res['t2_top']:3.0f}% up={100*ev_res['upright']:4.1f}% alive={100*ev_res['alive']:3.0f}% sn={int(ev_res['snaps'])} jk={ev_res['jerk']:.2f}",
                flush=True,
            )

    save_ckpt(total_updates * N * H)
    print(f"Finished Stage 1 {bot_name}: best score = {best_score:.2f} -> {args.out}\n", flush=True)
    env.close()


if __name__ == "__main__":
    main()
