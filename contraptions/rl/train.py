"""Recurrent GRU PPO Trainer for Dedicated Wheel-Free Contraptions Specialists (v2).

Features:
  - Stateful GRU memory (hidden=128) with exact episode-boundary hidden-state resets
  - 200-float observations: terrain elevation probes, 3-freq rhythm clock, prev_act, and 6 closest enemy limbs
  - Valid-action masking on unused motor & clamp slots
  - Two-Stage Curriculum: Stage A (Solo Locomotion) -> Stage B (Multi-Terrain Combat across Tiers 0..6)
  - Mixed League Opponents: Self-Play + Historical Snapshots + Native Rust Scripted Sparring + Cross-Species Specialists!
  - Live 49-fight deterministic evaluation vs ALL 7 hand-crafted scripts across ALL 7 terrains (saves best checkpoint!)

Usage:
  # Train a dedicated specialist brain for Starfish (bot 0):
  python train.py --bot 0 --steps 2000000 --out ../trained/Starfish.json

  # Refine a specialist in Pass 2 against all other trained specialists in ../trained/:
  python train.py --bot 0 --resume ../trained/Starfish.json --league-dir ../trained --solo-frac 0.0 --steps 1000000 --out ../trained/Starfish.json
"""
import argparse
import copy
import glob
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


@torch.no_grad()
def eval_vs_scripts(policy, builds, bot_idx, device, tiers=(0, 1, 2, 3, 4, 5, 6)):
    """Fast deterministic eval: bot_idx [RL] vs ALL 7 hand-crafted starter scripts across all 7 terrains (49 fights!)."""
    matchups = [(opp, t) for opp in range(len(builds)) for t in tiers]
    M = len(matchups)
    ev = VecContraptionsEnv(builds, n_envs=M)
    ba = np.full(M, bot_idx, dtype=np.int32)
    bb = np.array([m[0] for m in matchups], dtype=np.int32)
    ts = np.array([m[1] for m in matchups], dtype=np.int32)
    obs_a, _ = ev.reset_all(ba, bb, ts, solo=False, scripts_b=bb)
    h = policy.init_hidden(M, device)
    finished = np.zeros(M, dtype=bool)
    winners = np.full(M, -2, dtype=np.int32)
    zero_b = np.zeros((M, ACT_DIM), dtype=np.float32)

    for _ in range(1210):
        oa_t = torch.from_numpy(obs_a).to(device)
        act_a, _, _, _, h = policy.step_single(oa_t, h, deterministic=True)
        obs_a, _, _, _, done, w = ev.step(act_a.cpu().numpy(), zero_b, shaping_w=0.0)
        newly = (done > 0) & (~finished)
        if newly.any():
            winners[newly] = w[newly]
            finished[newly] = True
            if finished.all():
                break
    ev.close()

    wins = int((winners == 0).sum())
    losses = int((winners == 1).sum())
    draws = int((winners < 0).sum())
    mirror_mask = bb == bot_idx
    m_wins = int((winners[mirror_mask] == 0).sum())
    m_tot = int(mirror_mask.sum())

    n_b = len(builds)
    opp_wr = np.zeros(n_b, dtype=np.float64)
    for o in range(n_b):
        om = bb == o
        ow = (winners[om] == 0).sum() + 0.5 * (winners[om] < 0).sum()
        opp_wr[o] = ow / max(1, om.sum())
    tier_wr = np.zeros(len(tiers), dtype=np.float64)
    for ti, tv in enumerate(tiers):
        tm = ts == tv
        tw = (winners[tm] == 0).sum() + 0.5 * (winners[tm] < 0).sum()
        tier_wr[ti] = tw / max(1, tm.sum())
    return wins, losses, draws, m_wins, m_tot, opp_wr, tier_wr


def recurrent_ppo_update(policy, optimizer, obs_seq, raw_seq, lp_seq, adv_seq, ret_seq, done_seq, h0_a, h0_v,
                         seq_len=32, epochs=3, mb=4, clip=0.18, ent_coef=0.001, vf_coef=0.5, pg_scale=1.0, target_kl=0.018, max_log_std=-0.5):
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
                kl_sum += approx_kl; ent_sum += ent.mean().item(); kl_n += 1
                pg1 = -adv_c[:, idx] * ratio
                pg2 = -adv_c[:, idx] * ratio.clamp(1 - clip, 1 + clip)
                pg_loss = torch.max(pg1, pg2).mean()
                loss = pg_scale * (pg_loss + 2e-4 * mu_reg) + vf_coef * v_loss - pg_scale * ent_coef * ent.mean()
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


def bc_warmstart(policy, builds, bot_idx, device, rng, bc_steps=40960, seq_len=32, epochs=22):
    """Causal-confusion-free reactive BC warm-start (~10s).
    Masks prev_act so the network MUST read real sensors (limbs, terrain, enemy), keeps GRU residual tiny
    during BC to avoid hidden-state drift, then applies T=2.0 logit temperature so PPO explores boldly
    while keeping argmax 100% intact!"""
    N = 64
    T_tot = max(seq_len, (bc_steps // N // seq_len) * seq_len)
    n_b = len(builds)
    ev = VecContraptionsEnv(builds, n_envs=N)

    def rst(i):
        opp = int(rng.integers(0, n_b))
        tier = int(rng.integers(0, 7))
        dx0 = float(rng.uniform(-18.0, 18.0))
        dx1 = float(rng.uniform(-18.0, 18.0))
        ang0 = float(rng.uniform(-0.8, 0.8)) if rng.random() < 0.10 else 0.0
        ev.reset_one(i, bot_idx, opp, tier=tier, solo=False, script_b=opp, dx0=dx0, ang0=ang0, dx1=dx1)

    for i in range(N):
        rst(i)
    sids = np.full(N, bot_idx, dtype=np.int32)
    zero_b = np.zeros((N, ACT_DIM), dtype=np.float32)

    obs_buf = np.zeros((T_tot, N, OBS_DIM), dtype=np.float32)
    act_buf = np.zeros((T_tot, N, ACT_DIM), dtype=np.float32)

    for t in range(T_tot):
        obs_buf[t] = ev.obs_a
        exp_a = ev.script_batch(0, sids)
        act_buf[t] = exp_a
        _, _, _, _, done, _ = ev.step(exp_a, zero_b, shaping_w=0.0)
        for idx in np.where(done > 0)[0]:
            rst(int(idx))
    ev.close()

    # Keep Residual-GRU near identity during reactive BC so PPO unlocks temporal memory cleanly with zero drift
    with torch.no_grad():
        policy.gru.weight_ih_l0.mul_(0.02)
        policy.gru.weight_hh_l0.mul_(0.02)
        policy.gru.bias_ih_l0.zero_()
        policy.gru.bias_hh_l0.zero_()

    X = torch.from_numpy(obs_buf.reshape(-1, OBS_DIM)).to(device)
    Y = torch.from_numpy(act_buf.reshape(-1, ACT_DIM)).to(device)
    B = X.shape[0]
    bc_params = [q for n, q in policy.named_parameters() if not n.startswith("v_") and "gru" not in n]
    bc_opt = optim.Adam(bc_params, lr=3e-3)
    bs = 256
    for _ in range(epochs):
        perm = torch.randperm(B, device=device)
        for i in range(0, B, bs):
            idx = perm[i:i + bs]
            ob = X[idx].clone()
            ob[:, 154:170] = 0.0  # block prev_act causal confusion!
            mk = policy.active_mask(ob)
            x0 = torch.tanh(policy.ln1(policy.fc1(ob)))
            logits = policy.out(torch.tanh(policy.ln2(policy.fc2(x0))))
            if policy.discrete:
                nb = policy.n_mbins
                c_off = 12 * nb
                if nb == 3:
                    y_m = Y[idx, :12]
                    m_tgt = torch.where(y_m > 0.15, 2, torch.where(y_m < -0.15, 0, 1)).long()
                else:
                    m_bins = policy.mbins.view(1, 1, -1)
                    m_tgt = (Y[idx, :12].unsqueeze(-1) - m_bins).abs().argmin(dim=-1)
                c_tgt = (Y[idx, 12:] > 0.0).long()
                m_ce = nn.functional.cross_entropy(logits[:, :c_off].reshape(-1, nb), m_tgt.reshape(-1), reduction="none").reshape(m_tgt.shape)
                c_ce = nn.functional.cross_entropy(logits[:, c_off:].reshape(-1, 2), c_tgt.reshape(-1), reduction="none").reshape(c_tgt.shape)
                loss = (torch.cat([m_ce, c_ce], dim=-1) * mk).sum() / mk.sum().clamp(min=1.0)
            else:
                pred = torch.tanh(logits)
                loss = (((pred - Y[idx] * 0.85) ** 2) * mk).sum() / mk.sum().clamp(min=1.0)
            bc_opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(bc_params, 1.0)
            bc_opt.step()

    with torch.no_grad():
        policy.fc1.weight[:, 154:170].zero_()
        # Auto-calibrate logit temperature so post-BC entropy starts around H~0.26 (preserves exact argmax!)
        if policy.discrete:
            ob_s = X[:2048].clone()
            ob_s[:, 154:170] = 0.0
            mk_s = policy.active_mask(ob_s)
            x0_s = torch.tanh(policy.ln1(policy.fc1(ob_s)))
            raw_l = policy.out(torch.tanh(policy.ln2(policy.fc2(x0_s))))
            nb = policy.n_mbins; c_off = 12 * nb
            best_T = 2.0
            for T_try in [1.2, 1.5, 1.8, 2.2, 2.8]:
                sl = raw_l / T_try
                m_e = torch.distributions.Categorical(logits=sl[:, :c_off].reshape(-1, 12, nb)).entropy()
                c_e = torch.distributions.Categorical(logits=sl[:, c_off:].reshape(-1, 4, 2)).entropy()
                ent_m = (torch.cat([m_e, c_e], dim=-1) * mk_s).sum(-1) / mk_s.sum(-1).clamp(min=1.0)
                best_T = T_try
                if ent_m.mean().item() >= 0.25:
                    break
            policy.out.weight.div_(best_T)
            policy.out.bias.div_(best_T)
        else:
            policy.log_std.fill_(-0.80)

    ew, el, ed, mw, mt, opp_wr, tier_wr = eval_vs_scripts(policy, builds, bot_idx, device)
    epct = 100.0 * (ew + 0.5 * ed) / max(1, ew + el + ed)
    print(f"  [BC Warm-Start] {builds[bot_idx]['name']}: {ew}W-{el}L-{ed}D ({epct:.1f}%) mir {mw}/{mt} (loss={loss.item():.4f}, T={best_T if policy.discrete else 1:.1f})", flush=True)
    return epct, opp_wr, tier_wr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--builds", type=str, default="")
    ap.add_argument("--bot", type=int, default=0, help="Dedicated build index to train (0..6)")
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--horizon", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--steps", type=int, default=750_000)
    ap.add_argument("--solo-frac", type=float, default=0.08)
    ap.add_argument("--bc-steps", type=int, default=0, help="Optional fast Behavioral Cloning warm-start steps (e.g. 40960)")
    ap.add_argument("--critic-burnin", type=int, default=6, help="PPO updates of critic-only burn-in after BC/resume")
    ap.add_argument("--script-frac", type=float, default=0.80, help="Fraction of combat envs sparring against built-in starter scripts")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--continuous", action="store_true", help="Use continuous Tanh-Normal policy instead of 3-bin discrete")
    ap.add_argument("--lr", type=float, default=6.0e-4)
    ap.add_argument("--ent", type=float, default=0.002)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--resume", type=str, default="", help="Optional JSON actor weights to warm-start from")
    ap.add_argument("--ckpt", type=str, default="", help="Full .pt checkpoint (policy+critic+optim+best) to load & save")
    ap.add_argument("--load-best", action="store_true", help="When loading --ckpt, restore best_policy weights instead of latest")
    ap.add_argument("--reset-best", action="store_true", help="Reset best_score to -1 on resume (useful after roster update)")
    ap.add_argument("--temp", type=float, default=1.0, help="Optional logit temperature (>1 softens entropy on --load-best resume)")
    ap.add_argument("--league-dir", type=str, default="", help="Optional dir of other trained *.json specialist brains for cross-species sparring")
    ap.add_argument("--adaptive", action="store_true", default=True, help="Bias opponent/terrain sampling toward weak matchups")
    ap.add_argument("--no-adaptive", dest="adaptive", action="store_false")
    ap.add_argument("--start-tier", type=int, default=0, help="Initial combat max_tier (set 6 when resuming combat)")
    ap.add_argument("--out", type=str, default="../trained/Starfish.json")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    builds = json.load(open(args.builds)) if args.builds else load_roster()
    bot_idx = args.bot
    bot_name = builds[bot_idx]["name"]
    device = pick_device(args.device)
    torch.manual_seed(args.seed + bot_idx * 17)
    rng = np.random.default_rng(args.seed + bot_idx * 17)

    policy = ContraptionPolicy(OBS_DIM, ACT_DIM, hidden=args.hidden, discrete=(not args.continuous)).to(device)
    optimizer = optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)

    best_score = -1.0
    best_policy_sd = None
    prev_steps = 0
    burnin_updates = 0
    n_builds = len(builds)
    opp_probs = np.full(n_builds, 1.0 / n_builds, dtype=np.float64)
    tier_probs = np.full(7, 1.0 / 7.0, dtype=np.float64)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.ckpt:
        os.makedirs(os.path.dirname(os.path.abspath(args.ckpt)), exist_ok=True)

    if args.ckpt and os.path.exists(args.ckpt):
        ck = torch.load(args.ckpt, map_location=device, weights_only=False)
        if args.load_best and ck.get("best_policy") is not None:
            sd = dict(ck["best_policy"])
            if not policy.discrete: sd.pop("mbins", None)
            policy.load_state_dict(sd, strict=policy.discrete)
            burnin_updates = args.critic_burnin
            print(f"Resumed BEST weights from {args.ckpt} (prev_steps={ck.get('total_steps',0):,}, best={ck.get('best_score',-1):.1f}%, temp={args.temp})", flush=True)
        else:
            sd = dict(ck["policy"])
            if not policy.discrete: sd.pop("mbins", None)
            policy.load_state_dict(sd, strict=policy.discrete)
            if "optimizer" in ck:
                try:
                    optimizer.load_state_dict(ck["optimizer"])
                except Exception:
                    pass
            print(f"Resumed full checkpoint {args.ckpt} (prev_steps={ck.get('total_steps',0):,}, best={ck.get('best_score',-1):.1f}%, temp={args.temp})", flush=True)
        if args.temp != 1.0 and policy.discrete:
            with torch.no_grad():
                policy.out.weight.div_(args.temp)
                policy.out.bias.div_(args.temp)
            burnin_updates = max(burnin_updates, args.critic_burnin)
        best_score = -1.0 if args.reset_best else float(ck.get("best_score", -1.0))
        best_policy_sd = None if args.reset_best else ck.get("best_policy")
        prev_steps = int(ck.get("total_steps", 0))
    elif args.resume and os.path.exists(args.resume):
        policy.load_actor_json(args.resume)
        burnin_updates = args.critic_burnin
        print(f"Warm-started {bot_name} actor from {args.resume}", flush=True)
    elif args.bc_steps > 0:
        epct, opp_wr, tier_wr = bc_warmstart(policy, builds, bot_idx, device, rng, bc_steps=args.bc_steps)
        burnin_updates = args.critic_burnin
        if args.adaptive:
            ow = 0.30 + (1.0 - opp_wr) * 1.4
            ow[bot_idx] += 0.25
            opp_probs = ow / ow.sum()
            tw = 0.35 + (1.0 - tier_wr) * 1.2
            tier_probs = tw / tw.sum()
        if epct >= best_score:
            best_score = epct
            best_policy_sd = copy.deepcopy(policy.state_dict())
            policy.export_json(args.out, meta={"bot": bot_idx, "name": bot_name, "steps": 0, "vs_scripts_pct": round(epct, 1)})

    league_peers = {}
    if args.league_dir and os.path.isdir(args.league_dir):
        for bi, b in enumerate(builds):
            p_path = os.path.join(args.league_dir, f"{b['name']}.json")
            if os.path.exists(p_path):
                pw = json.load(open(p_path))
                p_h = int(pw.get("hidden", args.hidden))
                p_d = bool(pw.get("discrete", False))
                peer = ContraptionPolicy(OBS_DIM, ACT_DIM, hidden=p_h, discrete=p_d).to(device).eval()
                peer.load_actor_json(p_path)
                league_peers[bi] = peer
        if league_peers:
            print(f"Loaded {len(league_peers)} cross-species league specialists from {args.league_dir}", flush=True)

    N, H, S = args.envs, args.horizon, args.seq_len
    n_chunks = H // S
    total_updates = max(1, args.steps // (N * H))
    solo_updates = int(total_updates * args.solo_frac)

    print(f"=== Training Specialist [{bot_idx}] {bot_name} | H={args.hidden} | device={device} | envs={N} | steps={args.steps:,} ===", flush=True)
    env = VecContraptionsEnv(builds, n_envs=N)
    snapshots = []

    env_opp_build = np.zeros(N, dtype=np.int32)
    env_script_b = np.full(N, -1, dtype=np.int32)

    def assign_env(i, solo, max_tier):
        if solo:
            t_i = int(rng.integers(0, max_tier + 1))
            ang0 = 0.0
            if rng.random() < 0.22:
                ang0 = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.75, 3.10))
            dx0 = float(rng.uniform(-22.0, 22.0))
            env_opp_build[i] = bot_idx
            env_script_b[i] = -1
            env.reset_one(i, bot_idx, bot_idx, tier=t_i, solo=True, script_b=-1, dx0=dx0, ang0=ang0, dx1=0.0)
            return

        if max_tier >= 6 and args.adaptive:
            t_i = int(rng.choice(7, p=tier_probs))
        else:
            t_i = int(rng.integers(0, max_tier + 1))

        if args.adaptive:
            opp_b = int(rng.choice(n_builds, p=opp_probs))
        else:
            opp_b = bot_idx if rng.random() < 0.25 else int(rng.integers(0, n_builds))
        env_opp_build[i] = opp_b
        r = rng.random()
        if r < args.script_frac:
            env_script_b[i] = opp_b
        else:
            env_script_b[i] = -1
            if opp_b != bot_idx and opp_b not in league_peers:
                env_opp_build[i] = bot_idx

        dx0 = float(rng.uniform(-18.0, 18.0))
        dx1 = float(rng.uniform(-18.0, 18.0))
        ang0 = float(rng.uniform(-0.7, 0.7)) if rng.random() < 0.08 else 0.0
        env.reset_one(i, bot_idx, int(env_opp_build[i]), tier=t_i, solo=False, script_b=int(env_script_b[i]), dx0=dx0, ang0=ang0, dx1=dx1)

    init_tier = 1 if solo_updates > 0 else max(0, args.start_tier)
    for i in range(N):
        assign_env(i, solo=solo_updates > 0, max_tier=init_tier)
    obs_a, obs_b = env.obs_a, env.obs_b
    h_a = policy.init_hidden(N, device)
    h_b_dim = max([args.hidden] + [p.hidden for p in league_peers.values()])
    h_b = (torch.zeros(1, N, h_b_dim, device=device), torch.zeros(1, N, h_b_dim, device=device))

    t0 = time.perf_counter()

    def save_ckpt(steps_now):
        if args.ckpt:
            torch.save({
                "policy": policy.state_dict(),
                "best_policy": best_policy_sd,
                "optimizer": optimizer.state_dict(),
                "best_score": best_score,
                "total_steps": prev_steps + steps_now,
            }, args.ckpt)

    for upd in range(1, total_updates + 1):
        solo = upd <= solo_updates
        prog = 0.0 if solo else (upd - solo_updates) / max(1, total_updates - solo_updates)
        cur_lr = args.lr * (0.45 + 0.55 * 0.5 * (1.0 + np.cos(np.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        if solo:
            max_tier = 1
        elif args.start_tier >= 6 or args.bc_steps > 0:
            max_tier = 6
        else:
            max_tier = 0 if prog < 0.10 else (3 if prog < 0.30 else 6)
        shaping_w = 1.0 if solo else max(0.30, 1.0 - prog * 0.70)

        cur_max_ls = -0.35 if solo else (-0.45 - 1.55 * prog)  # std ceiling: 0.64 -> 0.135!

        if upd == solo_updates + 1 and solo_updates > 0:
            print(f"  -> Switching {bot_name} from Stage A (Solo+SelfRight) to Stage B (Combat League T0-6)", flush=True)
            for i in range(N):
                assign_env(i, solo=False, max_tier=max_tier)
            h_a = policy.init_hidden(N, device)
            h_b = (torch.zeros(1, N, h_b_dim, device=device), torch.zeros(1, N, h_b_dim, device=device))

        mirror_opp = policy
        if not solo and snapshots and rng.random() < 0.30:
            mirror_opp = snapshots[int(rng.integers(0, len(snapshots)))]

        buf_obs = torch.zeros((H, N, OBS_DIM), device=device)
        buf_raw = torch.zeros((H, N, ACT_DIM), device=device)
        buf_lp = torch.zeros((H, N), device=device)
        buf_rew = torch.zeros((H, N), device=device)
        buf_done = torch.zeros((H, N), device=device)
        buf_val = torch.zeros((H, N), device=device)
        h0_a_chunks = torch.zeros((n_chunks, N, policy.hidden), device=device)
        h0_v_chunks = torch.zeros((n_chunks, N, policy.hidden), device=device)

        roll_w = roll_l = 0
        for step in range(H):
            if step % S == 0:
                ci = step // S
                h0_a_chunks[ci] = h_a[0].detach()
                h0_v_chunks[ci] = h_a[1].detach()

            oa_t = torch.from_numpy(obs_a).to(device)
            with torch.no_grad():
                act_a, raw_a, lp_a, v_a, h_a = policy.step_single(oa_t, h_a, max_log_std=cur_max_ls)
                act_b_np = np.zeros((N, ACT_DIM), dtype=np.float32)
                if not solo:
                    neural_idx = np.where(env_script_b < 0)[0]
                    if len(neural_idx) > 0:
                        ob_t = torch.from_numpy(obs_b).to(device)
                        next_hb_a = h_b[0].clone()
                        next_hb_v = h_b[1].clone()
                        for opp_b_id in np.unique(env_opp_build[neural_idx]):
                            sub = neural_idx[env_opp_build[neural_idx] == opp_b_id]
                            sub_t = torch.from_numpy(sub).to(device)
                            opp_net = mirror_opp if opp_b_id == bot_idx else league_peers.get(int(opp_b_id), mirror_opp)
                            oh = opp_net.hidden
                            ab_sub, _, _, _, hb_sub = opp_net.step_single(
                                ob_t[sub_t], (h_b[0][:, sub_t, :oh], h_b[1][:, sub_t, :oh]),
                                deterministic=(opp_b_id != bot_idx), max_log_std=cur_max_ls
                            )
                            act_b_np[sub] = ab_sub.cpu().numpy()
                            next_hb_a[:, sub_t, :oh] = hb_sub[0]
                            next_hb_v[:, sub_t, :oh] = hb_sub[1]
                        h_b = (next_hb_a, next_hb_v)

            buf_obs[step] = oa_t
            buf_raw[step] = raw_a
            buf_lp[step] = lp_a
            buf_val[step] = v_a

            obs_a, obs_b, rew_a, _, done, winner = env.step(act_a.cpu().numpy(), act_b_np, shaping_w=shaping_w)
            buf_rew[step] = torch.from_numpy(rew_a).to(device)
            buf_done[step] = torch.from_numpy(done.astype(np.float32)).to(device)

            done_ids = np.where(done > 0)[0]
            if len(done_ids) > 0:
                for idx in done_ids:
                    if winner[idx] == 0: roll_w += 1
                    elif winner[idx] == 1: roll_l += 1
                    assign_env(int(idx), solo=solo, max_tier=max_tier)
                d_t = torch.from_numpy(done_ids).to(device)
                h_a[0][:, d_t] = 0.0
                h_a[1][:, d_t] = 0.0
                h_b[0][:, d_t] = 0.0
                h_b[1][:, d_t] = 0.0

        with torch.no_grad():
            _, _, _, next_v, _ = policy.step_single(torch.from_numpy(obs_a).to(device), h_a, deterministic=True)
            adv = torch.zeros_like(buf_rew)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(H)):
                nt = 1.0 - buf_done[t]
                nv = next_v if t == H - 1 else buf_val[t + 1]
                delta = buf_rew[t] + 0.996 * nv * nt - buf_val[t]
                last_gae = delta + 0.996 * 0.96 * nt * last_gae
                adv[t] = last_gae
            ret = adv + buf_val

        pg_scale = 0.0 if upd <= burnin_updates else 1.0
        cur_ent = 0.002 if solo else max(0.0, args.ent * (1.0 - prog * 2.2))
        last_kl, last_ent = recurrent_ppo_update(
            policy, optimizer, buf_obs, buf_raw, buf_lp, adv, ret, buf_done, h0_a_chunks, h0_v_chunks,
            seq_len=S, epochs=4, mb=4, ent_coef=cur_ent,
            pg_scale=pg_scale, target_kl=0.022, max_log_std=cur_max_ls,
        )

        if not solo and upd % max(1, total_updates // 8) == 0:
            snap = copy.deepcopy(policy).eval()
            snapshots.append(snap)
            if len(snapshots) > 6:
                snapshots.pop(0)

        eval_every = max(2, total_updates // 15)
        if upd == 1 or upd % eval_every == 0 or upd == total_updates:
            elapsed = time.perf_counter() - t0
            steps_done = upd * N * H
            stage = "SOLO" if solo else f"FIGHT(T0-{max_tier})"
            mean_r = buf_rew.sum(0).mean().item()
            if not solo:
                ew, el, ed, mw, mt, opp_wr, tier_wr = eval_vs_scripts(policy, builds, bot_idx, device)
                epct = 100.0 * (ew + 0.5 * ed) / max(1, ew + el + ed)
                tr_pct = 100.0 * roll_w / max(1, roll_w + roll_l)
                if args.adaptive:
                    ow = 0.30 + (1.0 - opp_wr) * 1.4
                    ow[bot_idx] += 0.25
                    opp_probs = ow / ow.sum()
                    tw = 0.35 + (1.0 - tier_wr) * 1.2
                    tier_probs = tw / tw.sum()
                if epct > best_score or (epct == best_score and upd > burnin_updates):
                    best_score = epct
                    best_policy_sd = copy.deepcopy(policy.state_dict())
                    policy.export_json(args.out, meta={
                        "bot": bot_idx, "name": bot_name,
                        "steps": prev_steps + steps_done,
                        "vs_scripts_pct": round(epct, 1),
                        "mirror": f"{mw}/{mt}",
                    })
                save_ckpt(steps_done)
                bdown = " ".join(f"{builds[o]['name'][:2]}:{int(round(opp_wr[o]*7))}" for o in range(n_builds))
                print(
                    f"  [{upd:3d}/{total_updates}] {stage:11s} | {steps_done:7,d} ({steps_done/elapsed:4,.0f}/s) kl={last_kl:.3f} H={last_ent:.2f} tr={tr_pct:3.0f}% | "
                    f"vs7x7: {ew:2d}W-{el:2d}L ({epct:5.1f}%) mir {mw}/{mt} best {best_score:5.1f}% | {bdown}",
                    flush=True,
                )
            else:
                print(f"  [{upd:3d}/{total_updates}] {stage:11s} | {steps_done:7,d} ({steps_done/elapsed:4,.0f}/s) | ret={mean_r:+.2f}", flush=True)

    save_ckpt(total_updates * N * H)
    if best_score < 0:
        policy.export_json(args.out, meta={"bot": bot_idx, "name": bot_name, "steps": prev_steps + total_updates * N * H})
    print(f"Finished {bot_name}: best deterministic vs-Scripts score = {best_score:.1f}% -> {args.out}\n", flush=True)
    env.close()


if __name__ == "__main__":
    main()
