"""Train 3v3 (and 5v5-compatible!) Hierarchical HeadCortex for Fuel & Bioluminescent Fluid Soccer!

Level 1 (Frozen inside Rust): Our 4 emergent 25-33 part local-segment swimming brains
  (Paramecium, Serpent, Flatworm, Jellyfish) obeying pure anisotropic fluid drag.
Level 2 (Trained here via fast recurrent PPO + self-play league):
  A compact HeadCortex (36 -> 48 -> GRU(48) -> 5 outputs: cmd_fwd, cmd_lat, throttle, light_a, light_b)
  shared across teammates that learns:
    - 3v3 positioning, passing lanes, circling behind the orb, and shooting
    - Rocket-League-style fuel management (detouring to corner/midfield nutrient pads & avoiding limp-home)
    - Unforced emergent bioluminescent light signaling between teammates!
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
from torch.distributions import Normal

from team_env import VecTeamFluidEnv, load_organisms_and_brains, CORTEX_OBS_DIM, CORTEX_ACT_DIM


class HeadCortex(nn.Module):
    def __init__(self, obs_dim=CORTEX_OBS_DIM, act_dim=CORTEX_ACT_DIM, hidden=48):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden = hidden
        self.fc = nn.Linear(obs_dim, hidden)
        self.gru = nn.GRUCell(hidden, hidden)
        self.act_head = nn.Linear(hidden, act_dim)
        self.val_head = nn.Linear(hidden, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.45))

        nn.init.orthogonal_(self.fc.weight, gain=np.sqrt(2.0))
        nn.init.zeros_(self.fc.bias)
        nn.init.orthogonal_(self.act_head.weight, gain=0.15)
        nn.init.zeros_(self.act_head.bias)
        # Start with gentle forward + throttle bias so organisms immediately swim crisply on Update 1
        with torch.no_grad():
            self.act_head.bias[0] = 0.8
            self.act_head.bias[2] = 0.6
        nn.init.orthogonal_(self.val_head.weight, gain=1.0)
        nn.init.zeros_(self.val_head.bias)

    def init_h(self, batch, device):
        return torch.zeros(batch, self.hidden, device=device)

    def step_single(self, obs, h, deterministic=False, max_log_std=-0.30):
        x = torch.tanh(self.fc(obs))
        h_next = self.gru(x, h)
        mean = self.act_head(h_next)
        val = self.val_head(h_next).squeeze(-1)
        std = torch.clamp(self.log_std, -1.65, max_log_std).exp()
        dist = Normal(mean, std)
        raw = mean if deterministic else dist.rsample()
        act = torch.tanh(raw)
        lp = (dist.log_prob(raw) - torch.log(1.0 - act.pow(2) + 1e-6)).sum(dim=-1)
        return act, raw, lp, val, h_next

    def eval_seq(self, obs_seq, raw_seq, done_seq, h0, max_log_std=-0.30):
        T, B, _ = obs_seq.shape
        h = h0
        means, vals = [], []
        for t in range(T):
            x = torch.tanh(self.fc(obs_seq[t]))
            h = self.gru(x, h)
            means.append(self.act_head(h))
            vals.append(self.val_head(h).squeeze(-1))
            keep = (1.0 - done_seq[t]).unsqueeze(-1)
            h = h * keep
        mean_seq = torch.stack(means, dim=0)
        val_seq = torch.stack(vals, dim=0)
        std = torch.clamp(self.log_std, -1.65, max_log_std).exp()
        dist = Normal(mean_seq, std)
        act_seq = torch.tanh(raw_seq)
        lp = (dist.log_prob(raw_seq) - torch.log(1.0 - act_seq.pow(2) + 1e-6)).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        return lp, ent, val_seq

    def export_json(self, path, meta=None):
        def r4(t):
            return np.round(t.detach().cpu().numpy(), 4).tolist()
        data = {
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "hidden": self.hidden,
            "meta": meta or {},
            "w_fc": r4(self.fc.weight), "b_fc": r4(self.fc.bias),
            "w_ih": r4(self.gru.weight_ih), "b_ih": r4(self.gru.bias_ih),
            "w_hh": r4(self.gru.weight_hh), "b_hh": r4(self.gru.bias_hh),
            "w_act": r4(self.act_head.weight), "b_act": r4(self.act_head.bias),
        }
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, separators=(",", ":"))


def ppo_update(policy, opt, obs, raw, old_lp, adv, ret, done, h0, seq_len=32, epochs=4, mb=4, ent_coef=0.002, max_log_std=-0.30):
    H, B_all = raw.shape[:2]
    n_chunks = H // seq_len
    B = n_chunks * B_all
    o_c = obs.view(n_chunks, seq_len, B_all, CORTEX_OBS_DIM).permute(1, 0, 2, 3).reshape(seq_len, B, CORTEX_OBS_DIM)
    r_c = raw.view(n_chunks, seq_len, B_all, CORTEX_ACT_DIM).permute(1, 0, 2, 3).reshape(seq_len, B, CORTEX_ACT_DIM)
    olp_c = old_lp.view(n_chunks, seq_len, B_all).permute(1, 0, 2).reshape(seq_len, B)
    adv_c = adv.view(n_chunks, seq_len, B_all).permute(1, 0, 2).reshape(seq_len, B)
    ret_c = ret.view(n_chunks, seq_len, B_all).permute(1, 0, 2).reshape(seq_len, B)
    dn_c = done.view(n_chunks, seq_len, B_all).permute(1, 0, 2).reshape(seq_len, B)
    h_c = h0.reshape(B, policy.hidden)

    adv_c = (adv_c - adv_c.mean()) / (adv_c.std() + 1e-8)
    bs = max(1, B // mb)
    last_kl = 0.0
    for _ in range(epochs):
        perm = torch.randperm(B, device=raw.device)
        kls = []
        for s0 in range(0, B, bs):
            idx = perm[s0:s0 + bs]
            lp, ent, val = policy.eval_seq(o_c[:, idx], r_c[:, idx], dn_c[:, idx], h_c[idx], max_log_std=max_log_std)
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


def sample_squad(rng, n_per_team, n_bots):
    # Diverse mixed squads so the cortex learns cross-species 3v3 teamwork!
    blue = [int(rng.integers(0, n_bots)) for _ in range(n_per_team)]
    red = [int(rng.integers(0, n_bots)) for _ in range(n_per_team)]
    return blue + red


@torch.no_grad()
def eval_3v3(policy, opp_policy, orgs, brains, n_per_team, device, n_games=8):
    ev = VecTeamFluidEnv(orgs, brains, n_envs=n_games, n_per_team=n_per_team)
    rng = np.random.default_rng(777)
    for i in range(n_games):
        ev.reset_one(i, sample_squad(rng, n_per_team, len(orgs)), seed=101 + i * 29)
    n_ag = n_per_team * 2
    hb = policy.init_h(n_games * n_per_team, device)
    hr = opp_policy.init_h(n_games * n_per_team, device)
    finished = np.zeros(n_games, dtype=bool)

    # Track emergent bioluminescent light correlations with fuel, orb distance, and field half!
    obs_log, light_log = [], []

    for step in range(905):
        obs_t = torch.from_numpy(ev.obs).to(device)
        ob = obs_t[:, :n_per_team].reshape(-1, CORTEX_OBS_DIM)
        or_ = obs_t[:, n_per_team:].reshape(-1, CORTEX_OBS_DIM)
        ab, _, _, _, hb = policy.step_single(ob, hb, deterministic=True)
        ar, _, _, _, hr = opp_policy.step_single(or_, hr, deterministic=True)
        acts = torch.cat([ab.view(n_games, n_per_team, CORTEX_ACT_DIM), ar.view(n_games, n_per_team, CORTEX_ACT_DIM)], dim=1)
        if step % 5 == 0:
            obs_log.append(ob.cpu().numpy())
            light_log.append(ab[:, 3:5].cpu().numpy())
        _, _, done, _ = ev.step(acts.cpu().numpy(), shaping_w=0.0)
        finished |= (done > 0)
        if finished.all():
            break

    st = ev.stats()
    ev.close()
    ob_all = np.concatenate(obs_log, axis=0)
    li_all = np.concatenate(light_log, axis=0)
    fuel_v = ob_all[:, 3]
    orb_d = np.hypot(ob_all[:, 5], ob_all[:, 6])
    atk_x = ob_all[:, 15]
    def corr(a, b):
        if a.std() < 1e-5 or b.std() < 1e-5:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])
    corrs = {
        "la_fuel": round(corr(li_all[:, 0], fuel_v), 2),
        "lb_fuel": round(corr(li_all[:, 1], fuel_v), 2),
        "la_orb": round(corr(li_all[:, 0], orb_d), 2),
        "lb_orb": round(corr(li_all[:, 1], orb_d), 2),
        "la_zone": round(corr(li_all[:, 0], atk_x), 2),
        "light_std": round(float(li_all.std()), 2),
    }
    return (
        float(st[:, 0].mean()), float(st[:, 1].mean()),
        float(st[:, 2].mean()), float(st[:, 3].mean()),
        float(st[:, 4].mean()), float(st[:, 5].mean()),
        corrs,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-team", type=int, default=3)
    ap.add_argument("--envs", type=int, default=20)
    ap.add_argument("--horizon", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--steps", type=int, default=184320)  # agent-team steps (x3 agents = 552,960 agent steps!)
    ap.add_argument("--hidden", type=int, default=48)
    ap.add_argument("--lr", type=float, default=6.0e-4)
    ap.add_argument("--ent", type=float, default=0.0025)
    ap.add_argument("--ckpt", type=str, default="rl/ckpts/team_cortex_3v3.pt")
    ap.add_argument("--out", type=str, default="trained/team_cortex_3v3.json")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=303)
    args = ap.parse_args()

    orgs, brains = load_organisms_and_brains()
    device = torch.device("cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    N = args.envs
    P = args.n_per_team
    H = args.horizon
    S = args.seq_len
    n_chunks = H // S
    B_team = N * P  # all Blue agents trained via parameter-shared recurrent PPO!
    total_upd = max(1, args.steps // (N * H))

    policy = HeadCortex(CORTEX_OBS_DIM, CORTEX_ACT_DIM, hidden=args.hidden).to(device)
    if args.resume and os.path.exists(args.ckpt):
        ck = torch.load(args.ckpt, map_location=device, weights_only=False)
        policy.load_state_dict(ck["policy"])
        print(f"Resumed HeadCortex from {args.ckpt}", flush=True)

    # Opponent league pool (self + past snapshots so strategies keep evolving!)
    opp_pool = [copy.deepcopy(policy)]
    opp_policy = copy.deepcopy(policy)

    opt = optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    os.makedirs(os.path.dirname(os.path.abspath(args.ckpt)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    env = VecTeamFluidEnv(orgs, brains, n_envs=N, n_per_team=P)
    for i in range(N):
        env.reset_one(i, sample_squad(rng, P, len(orgs)), seed=int(rng.integers(1, 500000)))

    hb = policy.init_h(B_team, device)
    hr = opp_policy.init_h(B_team, device)

    print(f"=== 3v3 Fuel & Bioluminescent Fluid Soccer ({P}v{P}, {N} envs, {total_upd} updates, {total_upd*N*H*P:,} agent steps) ===", flush=True)
    t0 = time.perf_counter()

    for upd in range(1, total_upd + 1):
        prog = upd / total_upd
        cur_lr = args.lr * (0.25 + 0.75 * 0.5 * (1.0 + np.cos(np.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        cur_max_ls = -0.35 - 0.70 * prog
        sw = float(1.0 - 0.35 * prog)

        # Periodically refresh opponent from league pool (70% latest self, 30% past snapshot)
        if upd % 4 == 0:
            if rng.random() < 0.70 or len(opp_pool) == 1:
                opp_policy.load_state_dict(policy.state_dict())
            else:
                pick = int(rng.integers(0, len(opp_pool)))
                opp_policy.load_state_dict(opp_pool[pick].state_dict())

        buf_obs = torch.zeros((H, B_team, CORTEX_OBS_DIM), device=device)
        buf_raw = torch.zeros((H, B_team, CORTEX_ACT_DIM), device=device)
        buf_lp = torch.zeros((H, B_team), device=device)
        buf_rew = torch.zeros((H, B_team), device=device)
        buf_val = torch.zeros((H, B_team), device=device)
        buf_done = torch.zeros((H, B_team), device=device)
        h0_buf = torch.zeros((n_chunks, B_team, policy.hidden), device=device)

        for step in range(H):
            if step % S == 0:
                h0_buf[step // S] = hb.detach()
            obs_t = torch.from_numpy(env.obs).to(device)
            ob = obs_t[:, :P].reshape(B_team, CORTEX_OBS_DIM)
            or_ = obs_t[:, P:].reshape(B_team, CORTEX_OBS_DIM)
            with torch.no_grad():
                ab, raw_b, lp_b, val_b, hb = policy.step_single(ob, hb, max_log_std=cur_max_ls)
                ar, _, _, _, hr = opp_policy.step_single(or_, hr, max_log_std=cur_max_ls)
            buf_obs[step] = ob; buf_raw[step] = raw_b; buf_lp[step] = lp_b; buf_val[step] = val_b

            acts = torch.cat([ab.view(N, P, CORTEX_ACT_DIM), ar.view(N, P, CORTEX_ACT_DIM)], dim=1)
            _, rew, done, _ = env.step(acts.cpu().numpy(), shaping_w=sw)
            buf_rew[step] = torch.from_numpy(rew[:, :P].reshape(B_team)).to(device)
            dn_rep = np.repeat(done.astype(np.float32), P)
            buf_done[step] = torch.from_numpy(dn_rep).to(device)

            d_ids = np.where(done > 0)[0]
            if len(d_ids) > 0:
                for ei in d_ids:
                    env.reset_one(int(ei), sample_squad(rng, P, len(orgs)), seed=int(rng.integers(1, 500000)))
                    hb[ei * P:(ei + 1) * P] = 0.0
                    hr[ei * P:(ei + 1) * P] = 0.0

        with torch.no_grad():
            obs_t = torch.from_numpy(env.obs).to(device)
            ob = obs_t[:, :P].reshape(B_team, CORTEX_OBS_DIM)
            _, _, _, nv, _ = policy.step_single(ob, hb, deterministic=True)
            adv = torch.zeros_like(buf_rew)
            last_gae = torch.zeros(B_team, device=device)
            for t in reversed(range(H)):
                nt = 1.0 - buf_done[t]
                nv_t = nv if t == H - 1 else buf_val[t + 1]
                delta = buf_rew[t] + 0.992 * nv_t * nt - buf_val[t]
                last_gae = delta + 0.992 * 0.95 * nt * last_gae
                adv[t] = last_gae
            ret = adv + buf_val

        cur_ent = max(0.0002, args.ent * (1.0 - 0.85 * prog))
        kl = ppo_update(
            policy, opt, buf_obs, buf_raw, buf_lp, adv, ret, buf_done, h0_buf,
            seq_len=S, epochs=6, mb=8, ent_coef=cur_ent, max_log_std=cur_max_ls,
        )

        if upd % 12 == 0:
            opp_pool.append(copy.deepcopy(policy))
            if len(opp_pool) > 6:
                opp_pool.pop(1)

        eval_every = max(8, total_upd // 5)
        if upd == 1 or upd % eval_every == 0 or upd == total_upd:
            elapsed = time.perf_counter() - t0
            ag_steps = upd * N * H * P
            gb, gr, fp, limp, lmag, fmean, corrs = eval_3v3(policy, opp_pool[0], orgs, brains, P, device, n_games=4)
            sb, sr, fp_s, limp_s, lmag_s, _, _ = eval_3v3(policy, policy, orgs, brains, P, device, n_games=4)
            meta = {
                "n_per_team": P, "goals_vs_init": [round(gb, 2), round(gr, 2)],
                "self_goals": [round(sb, 2), round(sr, 2)],
                "fuel_pickups": round(fp_s, 1), "limp_pct": round(100 * limp_s, 1),
                "light_corrs": corrs,
            }
            policy.export_json(args.out, meta=meta)
            torch.save({"policy": policy.state_dict(), "meta": meta}, args.ckpt)
            print(
                f"  [{upd:2d}/{total_upd}] {ag_steps:7,d} ag-steps ({ag_steps/elapsed:5,.0f}/s) kl={kl:.3f} | "
                f"vsInit={gb:.2f}-{gr:.2f} | self={sb:.2f}-{sr:.2f} | pads={fp_s:4.1f} limp={100*limp_s:4.1f}% | "
                f"light(std={corrs['light_std']:.2f}, fuel={corrs['la_fuel']:+.2f}/{corrs['lb_fuel']:+.2f}, orb={corrs['la_orb']:+.2f}/{corrs['lb_orb']:+.2f})",
                flush=True,
            )

    print(f"Finished 3v3 Fuel & Bioluminescent Fluid Soccer training -> {args.out}\n", flush=True)
    env.close()


if __name__ == "__main__":
    main()
