"""Stage 2 Pushing & 1v1 Sumo Trainer (built directly on top of Stage 1 Coin-Course walking brains!).

Two clean progressive sub-stages:
  Stage 2a (--mode crate): Heavy Sumo Crate Push (solo=3)
    Loads each walker's Stage 1 Coin-Course brain, burns in the critic, and trains it across all 5 arenas
    to sprint to the 68 kg Sumo Crate, brace/scoop, and shove it off the arena edge quickly while staying
    upright with zero self-snaps!
  Stage 2b (--mode sumo): Live 1v1 Articulated Walker Sumo (solo=0)
    Loads all 3 walkers' Stage 2a Crate-Push brains (Strider, Raptor, Beetle) and trains them head-to-head
    in round-robin self-play across all 5 arenas, preserving uprightness, smooth gait, and zero self-snaps!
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
from train_stage1 import ppo_update


@torch.no_grad()
def eval_crate_push(policy, walkers, bot_idx, device, tiers=(0, 1, 2, 3, 4), seeds=(7, 19, 42)):
    """Deterministic 25s evaluation across all 5 arenas x 3 seeds in Stage 2a Crate Push (solo=3)."""
    cases = [(t, s) for t in tiers for s in seeds]
    M = len(cases)
    ev = VecContraptionsEnv(walkers, n_envs=M)
    for i, (t, s) in enumerate(cases):
        ev.reset_one(i, bot_idx, bot_idx, tier=t, solo=3, script_b=s)
    obs = ev.obs_a
    h = policy.init_hidden(M, device)
    zb = np.zeros((M, ACT_DIM), dtype=np.float32)
    finished = np.zeros(M, dtype=bool)
    prev_a = np.zeros((M, ACT_DIM), dtype=np.float32)
    jerk_sum = np.zeros(M, dtype=np.float64)
    step_cnt = np.zeros(M, dtype=np.float64)

    for _ in range(505):
        oa_t = torch.from_numpy(obs).to(device)
        act, _, _, _, h = policy.step_single(oa_t, h, deterministic=True)
        an = act.cpu().numpy()
        act_mask = (obs[:, 36:132:8] > 0.5).astype(np.float32)
        da = ((an[:, :12] - prev_a[:, :12]) ** 2) * act_mask
        rms = np.sqrt(da.sum(axis=1) / np.maximum(1.0, act_mask.sum(axis=1)))
        jerk_sum[~finished] += rms[~finished]
        step_cnt[~finished] += 1.0
        prev_a = an
        obs, _, _, _, done, _ = ev.step(an, zb, shaping_w=1.0)
        finished |= (done > 0)
        if finished.all():
            break

    stats = ev.coin_stats()
    ev.close()
    kos = stats[:, 0]
    t_kos = {t: float(kos[ti * len(seeds):(ti + 1) * len(seeds)].mean()) for ti, t in enumerate(tiers)}
    return {
        "mean_kos": float(kos.mean()),
        "t_kos": t_kos,
        "upright": float(stats[:, 1].mean()),
        "snaps": float(stats[:, 2].sum()),
        "alive": float(stats[:, 4].mean()),
        "jerk": float((jerk_sum / np.maximum(1.0, step_cnt)).mean()),
    }


def align_stage2_to_stage1_obs(obs_s2):
    """Map Stage 2 target-core obs into Stage 1 coin-obs format so Stage 1 brains drive crates immediately."""
    ob = obs_s2.copy()
    ob[:, 14] = 1.0
    dx = ob[:, 22] * 300.0
    dy = ob[:, 23] * 160.0
    ob[:, 24] = np.hypot(dx, dy) / 300.0
    ob[:, 25] = np.where(dx > 8.0, 1.0, np.where(dx < -8.0, -1.0, dx / 8.0))
    ob[:, 26:32] = 0.0
    return ob


def bridge_stage1_to_stage2(policy, walkers, bot_idx, device, rng, steps=16384, epochs=20):
    """Fast (~3s) obs-bridge so Stage 1 walking brain reads Stage 2 target-core slots without freezing!"""
    teacher = copy.deepcopy(policy).eval()
    N = 64
    T = max(64, steps // N)
    ev = VecContraptionsEnv(walkers, n_envs=N)
    for i in range(N):
        ev.reset_one(i, bot_idx, bot_idx, tier=int(i % 5), solo=3, script_b=int(rng.integers(1, 10000)))
    obs_buf = np.zeros((T, N, OBS_DIM), dtype=np.float32)
    act_buf = np.zeros((T, N, ACT_DIM), dtype=np.float32)
    zb = np.zeros((N, ACT_DIM), dtype=np.float32)
    ht = teacher.init_hidden(N, device)
    for t in range(T):
        obs_buf[t] = ev.obs_a
        ob_s1 = align_stage2_to_stage1_obs(ev.obs_a)
        with torch.no_grad():
            a, _, _, _, ht = teacher.step_single(torch.from_numpy(ob_s1).to(device), ht, deterministic=True)
        an = a.cpu().numpy()
        act_buf[t] = an
        _, _, _, _, done, _ = ev.step(an, zb)
        done_ids = np.where(done > 0)[0]
        if len(done_ids) > 0:
            for idx in done_ids:
                ev.reset_one(int(idx), bot_idx, bot_idx, tier=int(idx % 5), solo=3, script_b=int(rng.integers(1, 10000)))
            d_t = torch.from_numpy(done_ids).to(device)
            ht[0][:, d_t] = 0.0; ht[1][:, d_t] = 0.0
    ev.close()

    # Match ONLY fc1(obs_s2) -> teacher.fc1(obs_s1) so 100% of Stage 1 GRU memory & walking gait transfers intact!
    X_s2 = torch.from_numpy(obs_buf.reshape(-1, OBS_DIM)).to(device)
    X_s1 = torch.from_numpy(align_stage2_to_stage1_obs(obs_buf.reshape(-1, OBS_DIM))).to(device)
    with torch.no_grad():
        Y_h = teacher.fc1(X_s1)
    B = X_s2.shape[0]
    opt = optim.Adam(policy.fc1.parameters(), lr=4e-3)
    bs = 256
    for _ in range(epochs):
        perm = torch.randperm(B, device=device)
        for i in range(0, B, bs):
            idx = perm[i:i + bs]
            pred = policy.fc1(X_s2[idx])
            loss = ((pred - Y_h[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    ev_res = eval_crate_push(policy, walkers, bot_idx, device)
    tk = ev_res["t_kos"]
    print(f"  [S1->S2 Bridge] {walkers[bot_idx]['name']}: crates={ev_res['mean_kos']:.1f} [T0:{tk[0]:.1f} T1:{tk[1]:.1f} T2:{tk[2]:.1f} T3:{tk[3]:.1f} T4:{tk[4]:.1f}] up={100*ev_res['upright']:.1f}% alive={100*ev_res['alive']:.0f}% sn={int(ev_res['snaps'])} loss={loss.item():.5f}", flush=True)


def train_crate_mode(args):
    walkers = load_walkers()
    bot_idx = args.bot
    bot_name = walkers[bot_idx]["name"]
    device = torch.device("cpu")
    torch.manual_seed(args.seed + bot_idx * 41)
    rng = np.random.default_rng(args.seed + bot_idx * 41)

    policy = ContraptionPolicy(OBS_DIM, ACT_DIM, hidden=args.hidden, discrete=False).to(device)
    init_path = args.init or f"rl/ckpts/{bot_name}_s1.pt"
    if os.path.exists(init_path):
        ck = torch.load(init_path, map_location=device, weights_only=False)
        sd = dict(ck["best_policy"] if ck.get("best_policy") is not None else ck["policy"])
        sd.pop("mbins", None)
        policy.load_state_dict(sd, strict=False)
        print(f"Initialized Stage 2a {bot_name} from Stage 1 brain: {init_path}", flush=True)
        bridge_stage1_to_stage2(policy, walkers, bot_idx, device, rng)
    with torch.no_grad():
        policy.log_std.fill_(-0.65)

    optimizer = optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.ckpt:
        os.makedirs(os.path.dirname(os.path.abspath(args.ckpt)), exist_ok=True)

    N, H, S = args.envs, args.horizon, args.seq_len
    n_chunks = H // S
    total_updates = max(1, args.steps // (N * H))
    env = VecContraptionsEnv(walkers, n_envs=N)

    def reset_env(i):
        r = rng.random()
        if r < 0.25: tier = 0
        elif r < 0.45: tier = 1
        elif r < 0.72: tier = 2
        elif r < 0.85: tier = 3
        else: tier = 4
        dx0 = float(rng.uniform(-45.0, 120.0)) if tier != 4 else float(rng.uniform(-35.0, 80.0))
        seed = int(rng.integers(1, 100000))
        env.reset_one(i, bot_idx, bot_idx, tier=tier, solo=3, script_b=seed, dx0=dx0)

    for i in range(N):
        reset_env(i)
    obs = env.obs_a
    h_a = policy.init_hidden(N, device)
    zb = np.zeros((N, ACT_DIM), dtype=np.float32)

    best_score = -1e9
    best_sd = copy.deepcopy(policy.state_dict())
    print(f"=== Stage 2a Heavy Crate Push: [{bot_idx}] {bot_name} | steps={args.steps:,} ({total_updates} upd) ===", flush=True)
    t0 = time.perf_counter()

    for upd in range(1, total_updates + 1):
        prog = upd / total_updates
        cur_lr = args.lr * (0.35 + 0.65 * 0.5 * (1.0 + np.cos(np.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        cur_max_ls = -0.55 - 0.70 * prog

        buf_obs = torch.zeros((H, N, OBS_DIM), device=device)
        buf_raw = torch.zeros((H, N, ACT_DIM), device=device)
        buf_lp = torch.zeros((H, N), device=device)
        buf_rew = torch.zeros((H, N), device=device)
        buf_done = torch.zeros((H, N), device=device)
        buf_val = torch.zeros((H, N), device=device)
        h0_a_chunks = torch.zeros((n_chunks, N, policy.hidden), device=device)
        h0_v_chunks = torch.zeros((n_chunks, N, policy.hidden), device=device)

        ep_kos = []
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

            obs, _, rew, _, done, winner = env.step(act.cpu().numpy(), zb, shaping_w=1.0)
            buf_rew[step] = torch.from_numpy(rew).to(device)
            buf_done[step] = torch.from_numpy(done.astype(np.float32)).to(device)
            done_ids = np.where(done > 0)[0]
            if len(done_ids) > 0:
                for idx in done_ids:
                    ep_kos.append(max(0, int(winner[idx])))
                    reset_env(int(idx))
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

        pg_scale = 0.0 if upd <= args.critic_burnin else 1.0
        cur_ent = max(0.0, args.ent * (1.0 - prog))
        last_kl, _ = ppo_update(
            policy, optimizer, buf_obs, buf_raw, buf_lp, adv, ret, buf_done, h0_a_chunks, h0_v_chunks,
            seq_len=S, epochs=4, mb=4, ent_coef=cur_ent, pg_scale=pg_scale, target_kl=0.018, max_log_std=cur_max_ls,
        )

        eval_every = max(4, total_updates // 10)
        if upd == 1 or upd % eval_every == 0 or upd == total_updates:
            elapsed = time.perf_counter() - t0
            steps_done = upd * N * H
            ev = eval_crate_push(policy, walkers, bot_idx, device)
            score = (
                ev["mean_kos"] * (0.4 + 0.6 * ev["upright"])
                + 0.6 * ev["t_kos"][2] * (0.4 + 0.6 * ev["upright"])
                + 3.0 * ev["upright"]
                + 2.5 * ev["alive"]
                - 3.0 * ev["snaps"]
            )
            if score >= best_score:
                best_score = score
                best_sd = copy.deepcopy(policy.state_dict())
                policy.export_json(args.out, meta={
                    "bot": bot_idx, "name": bot_name, "stage": "2a",
                    "steps": steps_done,
                    "mean_kos": round(ev["mean_kos"], 2),
                    "upright_pct": round(100 * ev["upright"], 1),
                    "snaps": int(ev["snaps"]),
                })
            if args.ckpt:
                torch.save({"policy": policy.state_dict(), "best_policy": best_sd, "best_score": best_score, "total_steps": steps_done}, args.ckpt)
            tk = ev["t_kos"]
            tr_k = float(np.mean(ep_kos)) if ep_kos else 0.0
            print(
                f"  [{upd:2d}/{total_updates}] {steps_done:7,d} ({steps_done/elapsed:4,.0f}/s) kl={last_kl:.3f} trKO={tr_k:3.1f} | "
                f"DET crates={ev['mean_kos']:4.1f} [T0:{tk[0]:.1f} T1:{tk[1]:.1f} T2:{tk[2]:.1f} T3:{tk[3]:.1f} T4:{tk[4]:.1f}] "
                f"up={100*ev['upright']:4.1f}% alive={100*ev['alive']:3.0f}% sn={int(ev['snaps'])} jk={ev['jerk']:.2f}",
                flush=True,
            )

    print(f"Finished Stage 2a {bot_name}: best score = {best_score:.2f} -> {args.out}\n", flush=True)
    env.close()


@torch.no_grad()
def eval_sumo_league(policies, walkers, device, tiers=(0, 1, 2, 3, 4)):
    """Deterministic round-robin 1v1 evaluation across all 3 articulated walkers x 5 terrains."""
    B = len(walkers)
    pairs = [(a, b, t) for a in range(B) for b in range(B) for t in tiers]
    M = len(pairs)
    ev = VecContraptionsEnv(walkers, n_envs=M)
    for i, (a, b, t) in enumerate(pairs):
        ev.reset_one(i, a, b, tier=t, solo=0, script_b=-1)
    oa, ob = ev.obs_a, ev.obs_b
    ha = [p.init_hidden(M, device) for p in policies]
    hb = [p.init_hidden(M, device) for p in policies]
    wins = np.zeros(B, dtype=np.float64)
    games = np.zeros(B, dtype=np.float64)
    kos = np.zeros(B, dtype=np.float64)
    up_sum = np.zeros(B, dtype=np.float64)
    up_cnt = np.zeros(B, dtype=np.float64)
    finished = np.zeros(M, dtype=bool)
    win_arr = np.full(M, -1, dtype=np.int32)
    a_ids = np.array([p[0] for p in pairs])
    b_ids = np.array([p[1] for p in pairs])

    for _ in range(700):  # up to 35s per bout
        act_a = np.zeros((M, ACT_DIM), dtype=np.float32)
        act_b = np.zeros((M, ACT_DIM), dtype=np.float32)
        for bi in range(B):
            ma = np.where((a_ids == bi) & (~finished))[0]
            if len(ma) > 0:
                ht = (ha[bi][0][:, ma], ha[bi][1][:, ma])
                act, _, _, _, nh = policies[bi].step_single(torch.from_numpy(oa[ma]).to(device), ht, deterministic=True)
                act_a[ma] = act.cpu().numpy()
                ha[bi][0][:, ma], ha[bi][1][:, ma] = nh[0], nh[1]
                up_sum[bi] += (oa[ma, 5] > 0.76).sum()
                up_cnt[bi] += len(ma)
            mb = np.where((b_ids == bi) & (~finished))[0]
            if len(mb) > 0:
                ht = (hb[bi][0][:, mb], hb[bi][1][:, mb])
                act, _, _, _, nh = policies[bi].step_single(torch.from_numpy(ob[mb]).to(device), ht, deterministic=True)
                act_b[mb] = act.cpu().numpy()
                hb[bi][0][:, mb], hb[bi][1][:, mb] = nh[0], nh[1]
                up_sum[bi] += (ob[mb, 5] > 0.76).sum()
                up_cnt[bi] += len(mb)
        oa, ob, _, _, done, winner = ev.step(act_a, act_b, shaping_w=0.0)
        newly = (done > 0) & (~finished)
        if newly.any():
            win_arr[newly] = winner[newly]
            finished |= newly
            if finished.all():
                break

    stats = ev.coin_stats()
    snaps_tot = float(stats[:, 2].sum())
    ev.close()
    for i, (a, b, _) in enumerate(pairs):
        games[a] += 1; games[b] += 1
        if win_arr[i] == 0:
            wins[a] += 1.0; kos[a] += 1.0
        elif win_arr[i] == 1:
            wins[b] += 1.0; kos[b] += 1.0
        else:
            wins[a] += 0.5; wins[b] += 0.5
    wr = wins / np.maximum(1.0, games)
    up = up_sum / np.maximum(1.0, up_cnt)
    return wr, kos / np.maximum(1.0, games), up, snaps_tot


def train_sumo_mode(args):
    walkers = load_walkers()
    B = len(walkers)
    device = torch.device("cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    policies = []
    optimizers = []
    for bi, wk in enumerate(walkers):
        p = ContraptionPolicy(OBS_DIM, ACT_DIM, hidden=args.hidden, discrete=False).to(device)
        init_p = f"rl/ckpts/{wk['name']}_s2b.pt" if args.resume else f"rl/ckpts/{wk['name']}_s2a.pt"
        if not os.path.exists(init_p):
            init_p = f"rl/ckpts/{wk['name']}_s2a.pt"
        if not os.path.exists(init_p):
            init_p = f"rl/ckpts/{wk['name']}_s1.pt"
        if os.path.exists(init_p):
            ck = torch.load(init_p, map_location=device, weights_only=False)
            sd = dict(ck["best_policy"] if ck.get("best_policy") is not None else ck["policy"])
            sd.pop("mbins", None)
            p.load_state_dict(sd, strict=False)
            print(f"Loaded Stage 2b fighter [{bi}] {wk['name']} from {init_p}", flush=True)
        with torch.no_grad():
            p.log_std.fill_(-0.75)
        policies.append(p)
        optimizers.append(optim.Adam(p.parameters(), lr=args.lr, eps=1e-5))

    N, H, S = args.envs, args.horizon, args.seq_len
    n_chunks = H // S
    total_updates = max(1, args.steps // (N * H))
    env = VecContraptionsEnv(walkers, n_envs=N)

    # Round-robin training slots: each env pits walker a_ids[i] (Blue) vs b_ids[i] (Red)
    a_ids = np.zeros(N, dtype=np.int32)
    b_ids = np.zeros(N, dtype=np.int32)

    def reset_env(i):
        a = int(i % B)
        # Mix mirror + cross-species bouts
        b = int(rng.integers(0, B)) if rng.random() < 0.75 else a
        r = rng.random()
        if r < 0.18: tier = 0
        elif r < 0.34: tier = 1
        elif r < 0.72: tier = 2
        elif r < 0.86: tier = 3
        else: tier = 4
        dx0 = float(rng.uniform(-25.0, 25.0))
        dx1 = float(rng.uniform(-25.0, 25.0))
        a_ids[i] = a; b_ids[i] = b
        env.reset_one(i, a, b, tier=tier, solo=0, script_b=-1, dx0=dx0, dx1=dx1)

    for i in range(N):
        reset_env(i)
    oa, ob = env.obs_a, env.obs_b
    ha = [p.init_hidden(N, device) for p in policies]
    hb = [p.init_hidden(N, device) for p in policies]

    print(f"=== Stage 2b Live 1v1 Articulated Sumo League ({B} fighters) | steps={args.steps:,} ({total_updates} upd) ===", flush=True)
    t0 = time.perf_counter()

    for upd in range(1, total_updates + 1):
        prog = upd / total_updates
        cur_lr = args.lr * (0.35 + 0.65 * 0.5 * (1.0 + np.cos(np.pi * prog)))
        for opt in optimizers:
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
        cur_max_ls = -0.65 - 0.65 * prog
        sw = float(1.0 - 0.55 * prog)  # keep gentle push shaping + strong KO/upright discipline

        # Collect symmetric rollouts (both Blue AND Red perspectives train their respective specialist brain!)
        buf_obs_a = torch.zeros((H, N, OBS_DIM), device=device)
        buf_raw_a = torch.zeros((H, N, ACT_DIM), device=device)
        buf_lp_a = torch.zeros((H, N), device=device)
        buf_rew_a = torch.zeros((H, N), device=device)
        buf_val_a = torch.zeros((H, N), device=device)
        buf_done = torch.zeros((H, N), device=device)
        buf_aid = np.zeros((H, N), dtype=np.int32)
        h0_a_chunks = torch.zeros((n_chunks, N, args.hidden), device=device)
        h0_va_chunks = torch.zeros((n_chunks, N, args.hidden), device=device)

        for step in range(H):
            buf_aid[step] = a_ids
            if step % S == 0:
                ci = step // S
                for i in range(N):
                    bi = a_ids[i]
                    h0_a_chunks[ci, i] = ha[bi][0][0, i].detach()
                    h0_va_chunks[ci, i] = ha[bi][1][0, i].detach()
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
                    buf_obs_a[step, ma] = oa_t
                    buf_raw_a[step, ma] = raw
                    buf_lp_a[step, ma] = lp
                    buf_val_a[step, ma] = val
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
                    reset_env(int(idx))
                d_t = torch.from_numpy(done_ids).to(device)
                for bi in range(B):
                    ha[bi][0][:, d_t] = 0.0; ha[bi][1][:, d_t] = 0.0
                    hb[bi][0][:, d_t] = 0.0; hb[bi][1][:, d_t] = 0.0

        # Next values for Blue side (each env keeps fixed a_ids[i] = i % B!)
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
            kl, _ = ppo_update(
                policies[bi], optimizers[bi],
                buf_obs_a[:, ma], buf_raw_a[:, ma], buf_lp_a[:, ma], adv[:, ma], ret[:, ma], buf_done[:, ma],
                h0_a_chunks[:, ma], h0_va_chunks[:, ma],
                seq_len=S, epochs=4, mb=3, ent_coef=cur_ent, pg_scale=pg_scale, target_kl=0.016, max_log_std=cur_max_ls,
            )
            kls.append(kl)

        eval_every = max(4, total_updates // 8)
        if upd == 1 or upd % eval_every == 0 or upd == total_updates:
            elapsed = time.perf_counter() - t0
            steps_done = upd * N * H
            wr, ko_r, up, sn = eval_sumo_league(policies, walkers, device)
            for bi, wk in enumerate(walkers):
                out_p = f"trained/{wk['name']}_s2.json"
                policies[bi].export_json(out_p, meta={
                    "bot": bi, "name": wk["name"], "stage": "2b",
                    "steps": steps_done, "win_rate": round(100 * float(wr[bi]), 1),
                    "upright_pct": round(100 * float(up[bi]), 1),
                })
                torch.save({"policy": policies[bi].state_dict(), "best_policy": policies[bi].state_dict(), "total_steps": steps_done},
                           f"rl/ckpts/{wk['name']}_s2b.pt")
            s_str = " | ".join(f"{walkers[i]['name']}: WR={100*wr[i]:4.0f}% KO={100*ko_r[i]:3.0f}% up={100*up[i]:4.1f}%" for i in range(B))
            print(f"  [{upd:2d}/{total_updates}] {steps_done:7,d} ({steps_done/elapsed:4,.0f}/s) kl={np.mean(kls):.3f} sn={int(sn)} | {s_str}", flush=True)

    print("Finished Stage 2b 1v1 Articulated Sumo League!\n", flush=True)
    env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["crate", "sumo"], default="crate")
    ap.add_argument("--bot", type=int, default=0)
    ap.add_argument("--init", type=str, default="")
    ap.add_argument("--envs", type=int, default=60)
    ap.add_argument("--horizon", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--steps", type=int, default=524288)
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--lr", type=float, default=3.2e-4)
    ap.add_argument("--ent", type=float, default=0.0002)
    ap.add_argument("--critic-burnin", type=int, default=5)
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--out", type=str, default="trained/Strider_s2.json")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=201)
    args = ap.parse_args()
    if args.mode == "crate":
        train_crate_mode(args)
    else:
        train_sumo_mode(args)


if __name__ == "__main__":
    main()
