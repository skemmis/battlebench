"""Pure Zero-Free-Lunch Emergent Fluid Organism Trainer (Shared Local Neighbor-Signaling Brains!).

  --stage 1 (Emergent Swimming & Foraging):
      Trains from 100% SCRATCH (zero CPG primer, zero external clock, zero hand-coded strokes!)
      Every cilium / fin / spine segment runs the same tiny local brain, passing 2-float wave messages
      to its upstream & downstream neighbors to discover S-waves, metachronal cilia beats, and bell pulses!
  --stage 2 (Live 1v1 Top-Down Fluid Soccer League):
      Direct zero-bridge transfer from Stage 1 swimming brains into 360-degree top-down fluid soccer!
"""
import argparse
import copy
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from env import VecFluidEnv, load_organisms, build_topology, MAX_MOTORS, SEG_OBS_DIM, HEAD_OBS_DIM
from model import LocalFluidPolicy, MSG_DIM


def ppo_update(policy, opt, seg_obs, head_obs, raw, old_lp, adv, ret, done, h0_seg, m0_msg, h0_val,
               mask, up_idx, dn_idx, seq_len=32, epochs=4, mb=4, ent_coef=0.0005, pg_scale=1.0,
               target_kl=0.018, max_log_std=-0.35):
    H, N = raw.shape[:2]
    n_chunks = H // seq_len
    B = n_chunks * N
    seg_c = seg_obs.view(n_chunks, seq_len, N, MAX_MOTORS, SEG_OBS_DIM).permute(1, 0, 2, 3, 4).reshape(seq_len, B, MAX_MOTORS, SEG_OBS_DIM)
    hd_c = head_obs.view(n_chunks, seq_len, N, HEAD_OBS_DIM).permute(1, 0, 2, 3).reshape(seq_len, B, HEAD_OBS_DIM)
    raw_c = raw.view(n_chunks, seq_len, N, MAX_MOTORS).permute(1, 0, 2, 3).reshape(seq_len, B, MAX_MOTORS)
    olp_c = old_lp.view(n_chunks, seq_len, N).permute(1, 0, 2).reshape(seq_len, B)
    adv_c = adv.view(n_chunks, seq_len, N).permute(1, 0, 2).reshape(seq_len, B)
    ret_c = ret.view(n_chunks, seq_len, N).permute(1, 0, 2).reshape(seq_len, B)
    dn_c = done.view(n_chunks, seq_len, N).permute(1, 0, 2).reshape(seq_len, B)
    hs_c = h0_seg.reshape(B, MAX_MOTORS, policy.seg_hidden)
    ms_c = m0_msg.reshape(B, MAX_MOTORS, MSG_DIM)
    hv_c = h0_val.reshape(B, policy.val_hidden)

    adv_c = (adv_c - adv_c.mean()) / (adv_c.std() + 1e-8)
    bs = max(1, B // mb)
    last_kl = 0.0
    for _ in range(epochs):
        perm = torch.randperm(B, device=raw.device)
        kls = []
        for s0 in range(0, B, bs):
            idx = perm[s0:s0 + bs]
            lp, ent, val = policy.eval_seq(
                seg_c[:, idx], hd_c[:, idx], raw_c[:, idx], dn_c[:, idx],
                hs_c[idx], ms_c[idx], hv_c[idx], mask, up_idx, dn_idx, max_log_std=max_log_std,
            )
            logr = lp - olp_c[:, idx]
            ratio = logr.exp()
            a_i = adv_c[:, idx]
            pg1 = -a_i * ratio
            pg2 = -a_i * torch.clamp(ratio, 0.84, 1.16)
            loss = pg_scale * torch.max(pg1, pg2).mean() + 0.5 * 0.5 * (val - ret_c[:, idx]).pow(2).mean() - pg_scale * ent_coef * ent.mean()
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


@torch.no_grad()
def eval_foraging(policy, orgs, bot_idx, mask, up_idx, dn_idx, device, seeds=(7, 19, 42, 77, 103, 211)):
    M = len(seeds)
    ev = VecFluidEnv(orgs, n_envs=M)
    for i, s in enumerate(seeds):
        ev.reset_one(i, bot_idx, bot_idx, mode=1, seed=s)
    state = policy.init_state(M, MAX_MOTORS, device)
    zb = np.zeros((M, MAX_MOTORS), dtype=np.float32)
    finished = np.zeros(M, dtype=bool)
    ep_ret = np.zeros(M, dtype=np.float64)
    for _ in range(485):
        so = torch.from_numpy(ev.seg_a).to(device)
        ho = torch.from_numpy(ev.head_a).to(device)
        act, _, _, _, state = policy.step_single(so, ho, state, mask, up_idx, dn_idx, deterministic=True)
        _, _, _, _, rew, _, done, _ = ev.step(act.cpu().numpy(), zb, shaping_w=1.0)
        ep_ret += rew * (~finished)
        finished |= (done > 0)
        if finished.all():
            break
    st = ev.stats()
    ev.close()
    return float(st[:, 0].mean()), float(ep_ret.mean()), float(st[:, 2].mean())


@torch.no_grad()
def es_discover_swimming(policy, orgs, bot_idx, mask, up_idx, dn_idx, device, gens=80, pop=48, sigma=0.18, lr=0.08, seed=7, save_fn=None, snapshot_dir=""):
    """Pure parameter-space OpenAI-ES on the tiny shared local segment brain (~1.6k actor params).
    Zero free lunches & zero hand-coded strokes: mutating the shared local weights directly produces
    coherent waves across 24–28 parallel cilia/fins instead of uncorrelated noise that cancels out!"""
    actor_params = [p for n, p in policy.named_parameters() if n.startswith("s_")]
    flat_dim = sum(p.numel() for p in actor_params)

    def get_flat():
        return torch.cat([p.detach().reshape(-1) for p in actor_params])

    def set_flat(vec):
        off = 0
        for p in actor_params:
            n = p.numel()
            p.copy_(vec[off:off + n].view_as(p))
            off += n

    rng = np.random.default_rng(seed)
    theta = get_flat()
    best_theta = theta.clone()
    det_n0, det_ret0, det_sp0 = eval_foraging(policy, orgs, bot_idx, mask, up_idx, dn_idx, device)
    best_eval_score = det_ret0 + det_n0 * 5.0
    if snapshot_dir:
        os.makedirs(snapshot_dir, exist_ok=True)
        policy.export_json(os.path.join(snapshot_dir, f"gen_000.json"), meta={
            "gen": 0, "bot": bot_idx, "name": orgs[bot_idx]["name"],
            "nutrients": round(det_n0, 2), "return": round(det_ret0, 1), "speed": round(det_sp0, 1),
        })
    vel = torch.zeros_like(theta)
    ev = VecFluidEnv(orgs, n_envs=pop)
    zb = np.zeros((pop, MAX_MOTORS), dtype=np.float32)
    half = pop // 2
    t0 = time.perf_counter()

    H = policy.seg_hidden
    M = MAX_MOTORS
    m_f = mask.view(1, M, 1)
    m_2d = mask.view(1, M)
    up_v = (up_idx >= 0).view(1, M, 1).float()
    dn_v = (dn_idx >= 0).view(1, M, 1).float()
    up_s = torch.clamp(up_idx, min=0)
    dn_s = torch.clamp(dn_idx, min=0)
    shapes = [p.shape for p in actor_params]

    for gen in range(1, gens + 1):
        prog = (gen - 1) / max(1, gens - 1)
        cur_sigma = sigma * (1.0 - 0.45 * prog)
        eps_half = torch.randn(half, flat_dim, device=device)
        eps = torch.cat([eps_half, -eps_half], dim=0)  # antithetic sampling!
        thetas = theta.unsqueeze(0) + cur_sigma * eps

        # Unpack & pre-transpose batched weights once per generation -> fast BLAS torch.bmm!
        off = 0
        ws = []
        for sh in shapes:
            n = int(np.prod(sh))
            ws.append(thetas[:, off:off + n].view(pop, *sh))
            off += n
        w_fc, b_fc, w_ih, w_hh, b_ih, b_hh, w_act, b_act, w_msg, b_msg = ws
        w_fc_T = w_fc.transpose(1, 2).contiguous()
        w_ih_T = w_ih.transpose(1, 2).contiguous()
        w_hh_T = w_hh.transpose(1, 2).contiguous()
        w_act_T = w_act.transpose(1, 2).contiguous()
        w_msg_T = w_msg.transpose(1, 2).contiguous()
        b_fc_u = b_fc.unsqueeze(1)
        b_ih_u = b_ih.unsqueeze(1)
        b_hh_u = b_hh.unsqueeze(1)
        b_msg_u = b_msg.unsqueeze(1)

        fit = np.zeros(pop, dtype=np.float64)
        max_nut = 0.0

        # Evaluate 2 independent random nutrient spawns per generation so blind 1-way swimmers cannot cheat!
        for _trial in range(2):
            ep_seed = int(rng.integers(1, 500000))
            for i in range(pop):
                ev.reset_one(i, bot_idx, bot_idx, mode=1, seed=ep_seed)
            h_seg = torch.zeros(pop, M, H, device=device)
            msg = torch.zeros(pop, M, MSG_DIM, device=device)
            for _ in range(160):  # 8.0s per trial (16.0s total across 2 headings)
                so = torch.from_numpy(ev.seg_a).to(device)
                m_up = msg[:, up_s, :] * up_v
                m_dn = msg[:, dn_s, :] * dn_v
                x_in = torch.cat([so, m_up, m_dn], dim=-1)
                x_f = torch.tanh(torch.bmm(x_in, w_fc_T) + b_fc_u)
                gi = torch.bmm(x_f, w_ih_T) + b_ih_u
                gh = torch.bmm(h_seg, w_hh_T) + b_hh_u
                r = torch.sigmoid(gi[:, :, :H] + gh[:, :, :H])
                z = torch.sigmoid(gi[:, :, H:2*H] + gh[:, :, H:2*H])
                n_g = torch.tanh(gi[:, :, 2*H:] + r * gh[:, :, 2*H:])
                h_seg = ((1.0 - z) * n_g + z * h_seg) * m_f
                act = torch.tanh(torch.bmm(h_seg, w_act_T).squeeze(-1) + b_act) * m_2d
                msg = torch.tanh(torch.bmm(h_seg, w_msg_T) + b_msg_u) * m_f
                _, _, _, _, rew, _, _, _ = ev.step(act.cpu().numpy(), zb, shaping_w=1.0)
                fit += rew
            st = ev.stats()
            max_nut = max(max_nut, float(st[:, 0].max()))

        best_i = int(np.argmax(fit))

        # Rock-solid centered rank-normalized OpenAI-ES with gentle momentum (scale-invariant, never explodes!)
        ranks = np.argsort(np.argsort(fit)).astype(np.float32)
        centered = torch.from_numpy((ranks / (pop - 1) - 0.5) * 2.0).to(device)
        step_dir = (centered.unsqueeze(1) * eps).mean(dim=0)
        cur_lr = lr * (1.0 - 0.45 * prog)
        vel = 0.6 * vel + cur_lr * step_dir
        theta = theta * 0.9985 + vel

        do_snap = bool(snapshot_dir) and (gen % 5 == 0 or gen == gens)
        if gen == 1 or gen % 10 == 0 or gen == gens or do_snap:
            set_flat(theta)
            det_n, det_ret, det_sp = eval_foraging(policy, orgs, bot_idx, mask, up_idx, dn_idx, device)
            sc = det_ret + det_n * 5.0
            if sc > best_eval_score:
                best_eval_score = sc
                best_theta = theta.clone()
                if save_fn is not None:
                    save_fn(det_n, det_ret, det_sp, sc)
            if do_snap:
                policy.export_json(os.path.join(snapshot_dir, f"gen_{gen:03d}.json"), meta={
                    "gen": gen, "bot": bot_idx, "name": orgs[bot_idx]["name"],
                    "nutrients": round(det_n, 2), "return": round(det_ret, 1), "speed": round(det_sp, 1),
                })
            if gen == 1 or gen % 10 == 0 or gen == gens:
                print(
                    f"  [ES {gen:2d}/{gens}] ({time.perf_counter()-t0:5.1f}s) pop_best={fit[best_i]:5.1f} maxN={max_nut:3.0f} | "
                    f"DET ret={det_ret:5.1f}  nutrients={det_n:4.1f}  avg_sp={det_sp:5.1f}",
                    flush=True,
                )

    set_flat(best_theta)
    ev.close()


def train_stage1(args):
    orgs = load_organisms()
    bi = args.bot
    org = orgs[bi]
    name = org["name"]
    n_mot, mask_np, up_np, dn_np = build_topology(org)
    device = torch.device("cpu")
    torch.manual_seed(args.seed + bi * 31)
    rng = np.random.default_rng(args.seed + bi * 31)

    mask = torch.from_numpy(mask_np).to(device)
    up_idx = torch.from_numpy(up_np).to(device)
    dn_idx = torch.from_numpy(dn_np).to(device)

    policy = LocalFluidPolicy(SEG_OBS_DIM, HEAD_OBS_DIM, seg_hidden=args.seg_hidden, val_hidden=64).to(device)
    if args.resume and args.ckpt and os.path.exists(args.ckpt):
        ck = torch.load(args.ckpt, map_location=device, weights_only=False)
        policy.load_state_dict(ck["best_policy"] if ck.get("best_policy") is not None else ck["policy"])
        print(f"Resumed {name} from {args.ckpt}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.ckpt:
        os.makedirs(os.path.dirname(os.path.abspath(args.ckpt)), exist_ok=True)

    n_actor_p = sum(p.numel() for n, p in policy.named_parameters() if n.startswith("s_"))
    print(f"=== Stage 1 PURE EMERGENT SWIMMING (ZERO PRIMER): [{bi}] {name} ({len(org['parts'])} parts, {n_mot} shared muscles, {n_actor_p} local params) | es_gens={args.es_gens}, ppo_steps={args.steps:,} ===", flush=True)

    best_score = -1e9
    best_sd = copy.deepcopy(policy.state_dict())

    def save_best(det_n, det_ret, det_sp, sc):
        nonlocal best_score, best_sd
        if sc > best_score:
            best_score = sc
            best_sd = copy.deepcopy(policy.state_dict())
            policy.export_json(args.out, meta={
                "bot": bi, "name": name, "stage": "s1", "parts": len(org["parts"]), "motors": n_mot,
                "nutrients": round(det_n, 2), "return": round(det_ret, 1), "speed": round(det_sp, 1),
            })
            if args.ckpt:
                torch.save({"policy": policy.state_dict(), "best_policy": best_sd, "best_score": best_score}, args.ckpt)

    if args.es_gens > 0:
        es_discover_swimming(
            policy, orgs, bi, mask, up_idx, dn_idx, device,
            gens=args.es_gens, pop=48, sigma=0.14 if args.resume else 0.18,
            lr=0.06 if args.resume else 0.08, seed=args.seed + bi * 71, save_fn=save_best,
            snapshot_dir=args.snapshot_dir,
        )
        det_n, det_ret, det_sp = eval_foraging(policy, orgs, bi, mask, up_idx, dn_idx, device)
        save_best(det_n, det_ret, det_sp, det_ret + det_n * 5.0)
        with torch.no_grad():
            policy.log_std.fill_(-1.05)

    opt = optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)

    N, H, S = args.envs, args.horizon, args.seq_len
    n_chunks = H // S
    total_upd = max(0, args.steps // (N * H))
    env = VecFluidEnv(orgs, n_envs=N)
    for i in range(N):
        env.reset_one(i, bi, bi, mode=1, seed=int(rng.integers(1, 500000)))
    state = policy.init_state(N, MAX_MOTORS, device)
    zb = np.zeros((N, MAX_MOTORS), dtype=np.float32)

    t0 = time.perf_counter()
    critic_burnin = 3 if (args.es_gens > 0 and not args.resume) else 0

    for upd in range(1, total_upd + 1):
        prog = upd / max(1, total_upd)
        cur_lr = args.lr * (0.25 + 0.75 * 0.5 * (1.0 + np.cos(np.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        cur_max_ls = (-0.85 if critic_burnin > 0 else -0.35) - 0.65 * prog

        buf_seg = torch.zeros((H, N, MAX_MOTORS, SEG_OBS_DIM), device=device)
        buf_hd = torch.zeros((H, N, HEAD_OBS_DIM), device=device)
        buf_raw = torch.zeros((H, N, MAX_MOTORS), device=device)
        buf_lp = torch.zeros((H, N), device=device)
        buf_rew = torch.zeros((H, N), device=device)
        buf_done = torch.zeros((H, N), device=device)
        buf_val = torch.zeros((H, N), device=device)
        h0_s = torch.zeros((n_chunks, N, MAX_MOTORS, policy.seg_hidden), device=device)
        m0_s = torch.zeros((n_chunks, N, MAX_MOTORS, MSG_DIM), device=device)
        h0_v = torch.zeros((n_chunks, N, policy.val_hidden), device=device)

        ep_n = []
        for step in range(H):
            if step % S == 0:
                ci = step // S
                h0_s[ci] = state[0].detach()
                m0_s[ci] = state[1].detach()
                h0_v[ci] = state[2].detach()
            so_t = torch.from_numpy(env.seg_a).to(device)
            ho_t = torch.from_numpy(env.head_a).to(device)
            with torch.no_grad():
                act, raw, lp, val, state = policy.step_single(so_t, ho_t, state, mask, up_idx, dn_idx, max_log_std=cur_max_ls)
            buf_seg[step] = so_t; buf_hd[step] = ho_t; buf_raw[step] = raw; buf_lp[step] = lp; buf_val[step] = val
            _, _, _, _, rew, _, done, nut = env.step(act.cpu().numpy(), zb, shaping_w=1.0)
            buf_rew[step] = torch.from_numpy(rew).to(device)
            buf_done[step] = torch.from_numpy(done.astype(np.float32)).to(device)
            d_ids = np.where(done > 0)[0]
            if len(d_ids) > 0:
                for idx in d_ids:
                    ep_n.append(max(0, int(nut[idx])))
                    env.reset_one(int(idx), bi, bi, mode=1, seed=int(rng.integers(1, 500000)))
                d_t = torch.from_numpy(d_ids).to(device)
                state[0][d_t] = 0.0; state[1][d_t] = 0.0; state[2][d_t] = 0.0

        with torch.no_grad():
            _, _, _, nv, _ = policy.step_single(
                torch.from_numpy(env.seg_a).to(device), torch.from_numpy(env.head_a).to(device),
                state, mask, up_idx, dn_idx, deterministic=True,
            )
            adv = torch.zeros_like(buf_rew)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(H)):
                nt = 1.0 - buf_done[t]
                nv_t = nv if t == H - 1 else buf_val[t + 1]
                delta = buf_rew[t] + 0.99 * nv_t * nt - buf_val[t]
                last_gae = delta + 0.99 * 0.95 * nt * last_gae
                adv[t] = last_gae
            ret = adv + buf_val

        cur_ent = max(0.0, args.ent * (1.0 - prog))
        pg_s = 0.0 if upd <= critic_burnin else 1.0
        kl = ppo_update(
            policy, opt, buf_seg, buf_hd, buf_raw, buf_lp, adv, ret, buf_done, h0_s, m0_s, h0_v,
            mask, up_idx, dn_idx, seq_len=S, epochs=4, mb=4, ent_coef=cur_ent, pg_scale=pg_s,
            target_kl=0.018, max_log_std=cur_max_ls,
        )

        eval_every = max(4, total_upd // 10)
        if upd == 1 or upd % eval_every == 0 or upd == total_upd:
            elapsed = time.perf_counter() - t0
            steps_done = upd * N * H
            det_n, det_ret, det_sp = eval_foraging(policy, orgs, bi, mask, up_idx, dn_idx, device)
            score = det_ret + det_n * 5.0
            if score > best_score:
                best_score = score
                best_sd = copy.deepcopy(policy.state_dict())
                policy.export_json(args.out, meta={
                    "bot": bi, "name": name, "stage": "s1", "parts": len(org["parts"]), "motors": n_mot,
                    "nutrients": round(det_n, 2), "return": round(det_ret, 1), "speed": round(det_sp, 1),
                })
            if args.ckpt:
                torch.save({"policy": policy.state_dict(), "best_policy": best_sd, "best_score": best_score}, args.ckpt)
            tr_m = float(np.mean(ep_n)) if ep_n else 0.0
            std_v = float(torch.clamp(policy.log_std, -1.7, cur_max_ls).exp().item())
            print(
                f"  [{upd:2d}/{total_upd}] {steps_done:7,d} ({steps_done/elapsed:5,.0f}/s) kl={kl:.3f} std={std_v:.2f} trN={tr_m:4.1f} | "
                f"DET ret={det_ret:5.1f}  nutrients={det_n:4.1f}  avg_sp={det_sp:5.1f}",
                flush=True,
            )

    print(f"Finished Stage 1 {name}: best_score={best_score:.2f} -> {args.out}\n", flush=True)
    env.close()


@torch.no_grad()
def eval_fluid_league(policies, orgs, topos, device):
    B = len(orgs)
    pairs = [(a, b) for a in range(B) for b in range(B) for _ in range(2)]
    M = len(pairs)
    ev = VecFluidEnv(orgs, n_envs=M)
    for i, (a, b) in enumerate(pairs):
        ev.reset_one(i, a, b, mode=2, seed=11 + i * 17)
    st_a = [p.init_state(M, MAX_MOTORS, device) for p in policies]
    st_b = [p.init_state(M, MAX_MOTORS, device) for p in policies]
    a_ids = np.array([p[0] for p in pairs])
    b_ids = np.array([p[1] for p in pairs])
    finished = np.zeros(M, dtype=bool)
    win_arr = np.full(M, -1, dtype=np.int32)

    for _ in range(725):
        act_a = np.zeros((M, MAX_MOTORS), dtype=np.float32)
        act_b = np.zeros((M, MAX_MOTORS), dtype=np.float32)
        for bi in range(B):
            mask, up_idx, dn_idx = topos[bi]
            ma = np.where((a_ids == bi) & (~finished))[0]
            if len(ma) > 0:
                sub = (st_a[bi][0][ma], st_a[bi][1][ma], st_a[bi][2][ma])
                act, _, _, _, ns = policies[bi].step_single(
                    torch.from_numpy(ev.seg_a[ma]).to(device), torch.from_numpy(ev.head_a[ma]).to(device),
                    sub, mask, up_idx, dn_idx, deterministic=True,
                )
                act_a[ma] = act.cpu().numpy()
                st_a[bi][0][ma], st_a[bi][1][ma], st_a[bi][2][ma] = ns
            mb = np.where((b_ids == bi) & (~finished))[0]
            if len(mb) > 0:
                sub = (st_b[bi][0][mb], st_b[bi][1][mb], st_b[bi][2][mb])
                act, _, _, _, ns = policies[bi].step_single(
                    torch.from_numpy(ev.seg_b[mb]).to(device), torch.from_numpy(ev.head_b[mb]).to(device),
                    sub, mask, up_idx, dn_idx, deterministic=True,
                )
                act_b[mb] = act.cpu().numpy()
                st_b[bi][0][mb], st_b[bi][1][mb], st_b[bi][2][mb] = ns
        _, _, _, _, _, _, done, winner = ev.step(act_a, act_b, shaping_w=0.0)
        newly = (done > 0) & (~finished)
        if newly.any():
            win_arr[newly] = winner[newly]
            finished |= newly
            if finished.all():
                break

    st = ev.stats()
    ev.close()
    wins = np.zeros(B); games = np.zeros(B); gf = np.zeros(B); ga = np.zeros(B)
    for i, (a, b) in enumerate(pairs):
        games[a] += 1; games[b] += 1
        gf[a] += st[i, 0]; ga[a] += st[i, 1]
        gf[b] += st[i, 1]; ga[b] += st[i, 0]
        if win_arr[i] == 0: wins[a] += 1.0
        elif win_arr[i] == 1: wins[b] += 1.0
        else: wins[a] += 0.5; wins[b] += 0.5
    return wins / np.maximum(1, games), gf / np.maximum(1, games), ga / np.maximum(1, games)


def train_stage2(args):
    orgs = load_organisms()
    B = len(orgs)
    device = torch.device("cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    policies, opts, topos = [], [], []
    for bi, org in enumerate(orgs):
        _, mask_np, up_np, dn_np = build_topology(org)
        topos.append((torch.from_numpy(mask_np).to(device), torch.from_numpy(up_np).to(device), torch.from_numpy(dn_np).to(device)))
        p = LocalFluidPolicy(SEG_OBS_DIM, HEAD_OBS_DIM, seg_hidden=args.seg_hidden, val_hidden=64).to(device)
        cands = (
            [f"rl/ckpts/{org['name']}_s2.pt", f"rl/ckpts/{org['name']}_s1.pt"]
            if args.resume else [f"rl/ckpts/{org['name']}_s1.pt"]
        )
        init_p = next((c for c in cands if os.path.exists(c)), "")
        if init_p:
            ck = torch.load(init_p, map_location=device, weights_only=False)
            p.load_state_dict(ck["best_policy"] if ck.get("best_policy") is not None else ck["policy"], strict=False)
            with torch.no_grad():
                if not args.resume:
                    # Zero unused Stage 2 columns (14..18) for clean zero-shift transfer!
                    p.s_fc.weight[:, 14:18].zero_()
                p.log_std.fill_(-1.10)
            print(f"Loaded Stage 2 fluid swimmer [{bi}] {org['name']} from {init_p}", flush=True)
        policies.append(p)
        opts.append(optim.Adam(p.parameters(), lr=args.lr, eps=1e-5))

    if args.es_gens > 0:
        print(f"=== Stage 2 CO-EVOLUTIONARY 1v1 FLUID SOCCER ES ({B} many-part organisms, {args.es_gens} league gens) ===", flush=True)
        pop = 28
        half = pop // 2
        es_ev = VecFluidEnv(orgs, n_envs=pop)
        actor_lists = [[p for n, p in pol.named_parameters() if n.startswith("s_")] for pol in policies]
        thetas = [torch.cat([p.detach().reshape(-1) for p in al]) for al in actor_lists]
        vels = [torch.zeros_like(th) for th in thetas]
        shapes_list = [[p.shape for p in al] for al in actor_lists]
        flat_dim = thetas[0].numel()
        H_seg = args.seg_hidden
        M_mot = MAX_MOTORS
        t_es = time.perf_counter()

        # Per-parameter exploration mask: high exploration on newly unlocked Stage 2 goal/opponent sensors (cols 14..18),
        # gentle refinement on the already-mastered Stage 1 swimming brain so emergent waves stay razor-sharp!
        sigma_mult_parts = []
        for name_p, p in policies[0].named_parameters():
            if not name_p.startswith("s_"):
                continue
            m_t = torch.ones_like(p)
            if name_p == "s_fc.weight":
                m_t[:, 14:18] = 5.5
            sigma_mult_parts.append(m_t.reshape(-1))
        sigma_mult = torch.cat(sigma_mult_parts)

        def set_actor_flat(bi, vec):
            off = 0
            with torch.no_grad():
                for p in actor_lists[bi]:
                    n = p.numel()
                    p.copy_(vec[off:off + n].view_as(p))
                    off += n

        best_score_s2 = [-1e9] * B
        best_sd_s2 = [copy.deepcopy(p.state_dict()) for p in policies]

        def eval_and_save_s2(tag):
            wr, gf, ga = eval_fluid_league(policies, orgs, topos, device)
            for bi, org in enumerate(orgs):
                sc = float(wr[bi]) * 3.0 + float(gf[bi]) * 1.6 - float(ga[bi]) * 0.8
                if sc >= best_score_s2[bi]:
                    best_score_s2[bi] = sc
                    best_sd_s2[bi] = copy.deepcopy(policies[bi].state_dict())
                    policies[bi].export_json(f"trained/{org['name']}_s2.json", meta={
                        "bot": bi, "name": org["name"], "stage": "s2",
                        "win_rate": round(100 * float(wr[bi]), 1), "goals_for": round(float(gf[bi]), 2),
                    })
                    torch.save({"policy": policies[bi].state_dict(), "best_policy": best_sd_s2[bi]}, f"rl/ckpts/{org['name']}_s2.pt")
            s_str = " | ".join(f"{orgs[i]['name'][:4]}:{100*wr[i]:2.0f}%({gf[i]:.2f}-{ga[i]:.2f})" for i in range(B))
            print(f"  [{tag}] ({time.perf_counter()-t_es:5.1f}s) | {s_str}", flush=True)

        eval_and_save_s2("S2-INIT")

        for gen in range(1, args.es_gens + 1):
            prog = (gen - 1) / max(1, args.es_gens - 1)
            base_sigma = (0.032 if args.resume else 0.040) * (1.0 - 0.40 * prog)
            cur_lr = (0.024 if args.resume else 0.032) * (1.0 - 0.40 * prog)
            cur_sig_vec = (base_sigma * sigma_mult).unsqueeze(0)

            for bi in range(B):
                mask_a, up_a, dn_a = topos[bi]
                m_fa = mask_a.view(1, M_mot, 1); m_2a = mask_a.view(1, M_mot)
                up_va = (up_a >= 0).view(1, M_mot, 1).float(); dn_va = (dn_a >= 0).view(1, M_mot, 1).float()
                up_sa = torch.clamp(up_a, min=0); dn_sa = torch.clamp(dn_a, min=0)

                eps_half = torch.randn(half, flat_dim, device=device)
                eps = torch.cat([eps_half, -eps_half], dim=0)
                cand = thetas[bi].unsqueeze(0) + cur_sig_vec * eps

                off = 0; ws = []
                for sh in shapes_list[bi]:
                    n = int(np.prod(sh))
                    ws.append(cand[:, off:off + n].view(pop, *sh))
                    off += n
                w_fc, b_fc, w_ih, w_hh, b_ih, b_hh, w_act, b_act, w_msg, b_msg = ws
                w_fc_T = w_fc.transpose(1, 2).contiguous()
                w_ih_T = w_ih.transpose(1, 2).contiguous()
                w_hh_T = w_hh.transpose(1, 2).contiguous()
                w_act_T = w_act.transpose(1, 2).contiguous()
                w_msg_T = w_msg.transpose(1, 2).contiguous()
                b_fc_u = b_fc.unsqueeze(1); b_ih_u = b_ih.unsqueeze(1); b_hh_u = b_hh.unsqueeze(1); b_msg_u = b_msg.unsqueeze(1)

                fit = np.zeros(pop, dtype=np.float64)
                # 2 diverse matchups per generation for low-variance tactical evaluation!
                for tr in range(2):
                    opp_bi = (bi + gen + tr) % B
                    mask_b, up_b, dn_b = topos[opp_bi]
                    ep_seed = int(rng.integers(1, 500000))
                    for i in range(pop):
                        es_ev.reset_one(i, bi, opp_bi, mode=2, seed=ep_seed)
                    h_seg = torch.zeros(pop, M_mot, H_seg, device=device)
                    msg = torch.zeros(pop, M_mot, MSG_DIM, device=device)
                    st_opp = policies[opp_bi].init_state(pop, M_mot, device)
                    with torch.no_grad():
                        for _ in range(210):  # 10.5s x 2 = 21.0s of live 1v1 Fluid Soccer!
                            so_a = torch.from_numpy(es_ev.seg_a).to(device)
                            m_up = msg[:, up_sa, :] * up_va
                            m_dn = msg[:, dn_sa, :] * dn_va
                            x_in = torch.cat([so_a, m_up, m_dn], dim=-1)
                            x_f = torch.tanh(torch.bmm(x_in, w_fc_T) + b_fc_u)
                            gi = torch.bmm(x_f, w_ih_T) + b_ih_u
                            gh = torch.bmm(h_seg, w_hh_T) + b_hh_u
                            r_g = torch.sigmoid(gi[:, :, :H_seg] + gh[:, :, :H_seg])
                            z_g = torch.sigmoid(gi[:, :, H_seg:2*H_seg] + gh[:, :, H_seg:2*H_seg])
                            n_g = torch.tanh(gi[:, :, 2*H_seg:] + r_g * gh[:, :, 2*H_seg:])
                            h_seg = ((1.0 - z_g) * n_g + z_g * h_seg) * m_fa
                            act_a = torch.tanh(torch.bmm(h_seg, w_act_T).squeeze(-1) + b_act) * m_2a
                            msg = torch.tanh(torch.bmm(h_seg, w_msg_T) + b_msg_u) * m_fa

                            so_b = torch.from_numpy(es_ev.seg_b).to(device)
                            ho_b = torch.from_numpy(es_ev.head_b).to(device)
                            act_b, _, _, _, st_opp = policies[opp_bi].step_single(so_b, ho_b, st_opp, mask_b, up_b, dn_b, deterministic=True)
                            _, _, _, _, ra, _, done, _ = es_ev.step(act_a.cpu().numpy(), act_b.cpu().numpy(), shaping_w=0.90)
                            fit += ra

                ranks = np.argsort(np.argsort(fit)).astype(np.float32)
                centered = torch.from_numpy((ranks / (pop - 1) - 0.5) * 2.0).to(device)
                step_dir = (centered.unsqueeze(1) * eps).mean(dim=0) * sigma_mult
                vels[bi] = 0.55 * vels[bi] + cur_lr * step_dir
                thetas[bi] = thetas[bi] + vels[bi]
                set_actor_flat(bi, thetas[bi])

            if gen == 1 or gen % 3 == 0 or gen == args.es_gens:
                eval_and_save_s2(f"ES {gen:2d}/{args.es_gens}")

        # Restore per-bot best validated league checkpoints at end
        for bi in range(B):
            policies[bi].load_state_dict(best_sd_s2[bi])
        eval_and_save_s2("S2-BEST")
        es_ev.close()
        if args.steps <= 0:
            print("Finished Stage 2 Co-Evolutionary Fluid Soccer League!\n", flush=True)
            return

    N, H, S = args.envs, args.horizon, args.seq_len
    n_chunks = H // S
    total_upd = max(1, args.steps // (N * H))
    env = VecFluidEnv(orgs, n_envs=N)
    a_ids = np.zeros(N, dtype=np.int32)
    b_ids = np.zeros(N, dtype=np.int32)

    def reset_i(i):
        a = int(i % B)
        b = int(rng.integers(0, B)) if rng.random() < 0.80 else a
        a_ids[i] = a; b_ids[i] = b
        env.reset_one(i, a, b, mode=2, seed=int(rng.integers(1, 500000)))

    for i in range(N):
        reset_i(i)
    st_a = [p.init_state(N, MAX_MOTORS, device) for p in policies]
    st_b = [p.init_state(N, MAX_MOTORS, device) for p in policies]

    print(f"=== Stage 2 Live 1v1 Top-Down Fluid Soccer League ({B} many-part organisms) | steps={args.steps:,} ({total_upd} upd) ===", flush=True)
    t0 = time.perf_counter()

    for upd in range(1, total_upd + 1):
        prog = upd / total_upd
        cur_lr = args.lr * (0.30 + 0.70 * 0.5 * (1.0 + np.cos(np.pi * prog)))
        for opt in opts:
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
        cur_max_ls = -0.95 - 0.55 * prog
        sw = float(1.0 - 0.50 * prog)

        buf_seg = torch.zeros((H, N, MAX_MOTORS, SEG_OBS_DIM), device=device)
        buf_hd = torch.zeros((H, N, HEAD_OBS_DIM), device=device)
        buf_raw = torch.zeros((H, N, MAX_MOTORS), device=device)
        buf_lp = torch.zeros((H, N), device=device)
        buf_rew = torch.zeros((H, N), device=device)
        buf_val = torch.zeros((H, N), device=device)
        buf_done = torch.zeros((H, N), device=device)
        h0_s = torch.zeros((n_chunks, N, MAX_MOTORS, args.seg_hidden), device=device)
        m0_s = torch.zeros((n_chunks, N, MAX_MOTORS, MSG_DIM), device=device)
        h0_v = torch.zeros((n_chunks, N, 64), device=device)

        for step in range(H):
            if step % S == 0:
                ci = step // S
                for i in range(N):
                    bi = a_ids[i]
                    h0_s[ci, i] = st_a[bi][0][i].detach()
                    m0_s[ci, i] = st_a[bi][1][i].detach()
                    h0_v[ci, i] = st_a[bi][2][i].detach()
            act_a = np.zeros((N, MAX_MOTORS), dtype=np.float32)
            act_b = np.zeros((N, MAX_MOTORS), dtype=np.float32)
            for bi in range(B):
                mask, up_idx, dn_idx = topos[bi]
                ma = np.where(a_ids == bi)[0]
                if len(ma) > 0:
                    so = torch.from_numpy(env.seg_a[ma]).to(device)
                    ho = torch.from_numpy(env.head_a[ma]).to(device)
                    sub = (st_a[bi][0][ma], st_a[bi][1][ma], st_a[bi][2][ma])
                    with torch.no_grad():
                        act, raw, lp, val, ns = policies[bi].step_single(so, ho, sub, mask, up_idx, dn_idx, max_log_std=cur_max_ls)
                    act_a[ma] = act.cpu().numpy()
                    buf_seg[step, ma] = so; buf_hd[step, ma] = ho; buf_raw[step, ma] = raw; buf_lp[step, ma] = lp; buf_val[step, ma] = val
                    st_a[bi][0][ma], st_a[bi][1][ma], st_a[bi][2][ma] = ns
                mb = np.where(b_ids == bi)[0]
                if len(mb) > 0:
                    so = torch.from_numpy(env.seg_b[mb]).to(device)
                    ho = torch.from_numpy(env.head_b[mb]).to(device)
                    sub = (st_b[bi][0][mb], st_b[bi][1][mb], st_b[bi][2][mb])
                    with torch.no_grad():
                        act, _, _, _, ns = policies[bi].step_single(so, ho, sub, mask, up_idx, dn_idx, max_log_std=cur_max_ls)
                    act_b[mb] = act.cpu().numpy()
                    st_b[bi][0][mb], st_b[bi][1][mb], st_b[bi][2][mb] = ns

            _, _, _, _, ra, _, done, _ = env.step(act_a, act_b, shaping_w=sw)
            buf_rew[step] = torch.from_numpy(ra).to(device)
            buf_done[step] = torch.from_numpy(done.astype(np.float32)).to(device)
            d_ids = np.where(done > 0)[0]
            if len(d_ids) > 0:
                for idx in d_ids:
                    reset_i(int(idx))
                d_t = torch.from_numpy(d_ids).to(device)
                for bi in range(B):
                    st_a[bi][0][d_t] = 0.0; st_a[bi][1][d_t] = 0.0; st_a[bi][2][d_t] = 0.0
                    st_b[bi][0][d_t] = 0.0; st_b[bi][1][d_t] = 0.0; st_b[bi][2][d_t] = 0.0

        next_v = torch.zeros(N, device=device)
        with torch.no_grad():
            for bi in range(B):
                mask, up_idx, dn_idx = topos[bi]
                ma = np.where(a_ids == bi)[0]
                if len(ma) > 0:
                    sub = (st_a[bi][0][ma], st_a[bi][1][ma], st_a[bi][2][ma])
                    _, _, _, nv, _ = policies[bi].step_single(
                        torch.from_numpy(env.seg_a[ma]).to(device), torch.from_numpy(env.head_a[ma]).to(device),
                        sub, mask, up_idx, dn_idx, deterministic=True,
                    )
                    next_v[ma] = nv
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
        kls = []
        for bi in range(B):
            mask, up_idx, dn_idx = topos[bi]
            ma = np.where(a_ids == bi)[0]
            kl = ppo_update(
                policies[bi], opts[bi],
                buf_seg[:, ma], buf_hd[:, ma], buf_raw[:, ma], buf_lp[:, ma], adv[:, ma], ret[:, ma], buf_done[:, ma],
                h0_s[:, ma], m0_s[:, ma], h0_v[:, ma], mask, up_idx, dn_idx,
                seq_len=S, epochs=4, mb=4, ent_coef=cur_ent, pg_scale=pg_scale, target_kl=0.018, max_log_std=cur_max_ls,
            )
            kls.append(kl)

        eval_every = max(4, total_upd // 8)
        if upd == 1 or upd % eval_every == 0 or upd == total_upd:
            elapsed = time.perf_counter() - t0
            steps_done = upd * N * H
            wr, gf, ga = eval_fluid_league(policies, orgs, topos, device)
            for bi, org in enumerate(orgs):
                policies[bi].export_json(f"trained/{org['name']}_s2.json", meta={
                    "bot": bi, "name": org["name"], "stage": "s2",
                    "win_rate": round(100 * float(wr[bi]), 1), "goals_for": round(float(gf[bi]), 2),
                })
                torch.save({"policy": policies[bi].state_dict(), "best_policy": policies[bi].state_dict()}, f"rl/ckpts/{org['name']}_s2.pt")
            s_str = " | ".join(f"{orgs[i]['name'][:4]}:{100*wr[i]:2.0f}%({gf[i]:.1f}-{ga[i]:.1f})" for i in range(B))
            print(f"  [{upd:2d}/{total_upd}] {steps_done:7,d} ({steps_done/elapsed:4,.0f}/s) kl={np.mean(kls):.3f} | {s_str}", flush=True)

    print("Finished Stage 2 Top-Down Fluid Soccer League!\n", flush=True)
    env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2], default=1)
    ap.add_argument("--bot", type=int, default=0)
    ap.add_argument("--envs", type=int, default=48)
    ap.add_argument("--horizon", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--steps", type=int, default=307200)
    ap.add_argument("--seg-hidden", type=int, default=14)
    ap.add_argument("--es-gens", type=int, default=70)
    ap.add_argument("--lr", type=float, default=6.0e-4)
    ap.add_argument("--ent", type=float, default=0.0005)
    ap.add_argument("--critic-burnin", type=int, default=3)
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--snapshot-dir", type=str, default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()
    if args.stage == 1:
        orgs = load_organisms()
        name = orgs[args.bot]["name"]
        if not args.out:
            args.out = f"trained/{name}_s1.json"
        if not args.ckpt:
            args.ckpt = f"rl/ckpts/{name}_s1.pt"
        train_stage1(args)
    else:
        train_stage2(args)


if __name__ == "__main__":
    main()
