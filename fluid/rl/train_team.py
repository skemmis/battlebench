"""Train 3v3 Interactive Fluid Soccer with MAPPO (Centralized Bird's-Eye Coach Critic + Decentralized Limited-Vision Actor!).

Each creature's HeadCortex (48 -> 96 -> GRU(96) -> 8 actions) ONLY sees:
  - Its own limited local vision (420px radius), tactile touch sensors, fuel, and role slot
  - Long-range bioluminescent light beacons from teammates across the ENTIRE dark dish!
And outputs:
  - Swimming vector + throttle
  - 3 direct limb/appendage channels (Mantis pincers, Thresher whip-tail, Bulwark shields, or swimmer body-whip!)
  - 2 bioluminescent light channels (zero scripted reward -> pure emergent signaling!)

During training ONLY, the Centralized Coach Critic sees the full 68-float omniscient 3v3 board + agent obs
so roles, off-ball positioning, passing, physical tackling, and light communication emerge cleanly!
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

from team_env import (
    VecTeamFluidEnv, load_organisms_and_brains,
    CORTEX_OBS_DIM, CORTEX_ACT_DIM, GLOBAL_STATE_DIM,
)


class HeadCortexMAPPO(nn.Module):
    def __init__(self, obs_dim=CORTEX_OBS_DIM, global_dim=GLOBAL_STATE_DIM, act_dim=CORTEX_ACT_DIM, hidden=96):
        super().__init__()
        self.obs_dim = obs_dim
        self.global_dim = global_dim
        self.act_dim = act_dim
        self.hidden = hidden

        # Rich Decentralized Actor (runs in browser at 60 FPS for 6-10 creatures!)
        self.fc1 = nn.Linear(obs_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.gru = nn.GRUCell(hidden, hidden)
        self.act_head = nn.Linear(hidden, act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.35))

        # Centralized Bird's-Eye Team Coach Critic (training only — not exported to browser!)
        self.v_fc1 = nn.Linear(obs_dim + global_dim, 128)
        self.v_fc2 = nn.Linear(128, 128)
        self.v_gru = nn.GRUCell(128, 128)
        self.v_out = nn.Linear(128, 1)

        for fc in (self.fc1, self.fc2, self.v_fc1, self.v_fc2):
            nn.init.orthogonal_(fc.weight, gain=np.sqrt(2.0))
            nn.init.zeros_(fc.bias)
        nn.init.orthogonal_(self.act_head.weight, gain=0.32)
        nn.init.zeros_(self.act_head.bias)
        with torch.no_grad():
            self.act_head.bias[0] = 0.85  # brisk initial forward swim
            self.act_head.bias[2] = 0.90  # start near full sprint, learn to throttle to save fuel!
        nn.init.orthogonal_(self.v_out.weight, gain=1.0)
        nn.init.zeros_(self.v_out.bias)

    def init_state(self, batch, device):
        return (
            torch.zeros(batch, self.hidden, device=device),
            torch.zeros(batch, 128, device=device),
        )

    def step_actor(self, obs, h_a, deterministic=False, max_log_std=-0.30):
        x = torch.tanh(self.fc2(torch.tanh(self.fc1(obs))))
        h_next = self.gru(x, h_a)
        mean = self.act_head(h_next)
        std = torch.clamp(self.log_std, -1.65, max_log_std).exp()
        dist = Normal(mean, std)
        raw = mean if deterministic else dist.rsample()
        act = torch.tanh(raw)
        lp = (dist.log_prob(raw) - torch.log(1.0 - act.pow(2) + 1e-6)).sum(dim=-1)
        return act, raw, lp, h_next

    def step_critic(self, obs, g_st, h_v):
        v_in = torch.tanh(self.v_fc2(torch.tanh(self.v_fc1(torch.cat([obs, g_st], dim=-1)))))
        hv_next = self.v_gru(v_in, h_v)
        return self.v_out(hv_next).squeeze(-1), hv_next

    def eval_seq(self, obs_seq, g_seq, raw_seq, done_seq, ha0, hv0, max_log_std=-0.30):
        T = obs_seq.shape[0]
        ha, hv = ha0, hv0
        means, vals = [], []
        for t in range(T):
            x = torch.tanh(self.fc2(torch.tanh(self.fc1(obs_seq[t]))))
            ha = self.gru(x, ha)
            means.append(self.act_head(ha))
            v_in = torch.tanh(self.v_fc2(torch.tanh(self.v_fc1(torch.cat([obs_seq[t], g_seq[t]], dim=-1)))))
            hv = self.v_gru(v_in, hv)
            vals.append(self.v_out(hv).squeeze(-1))
            keep = (1.0 - done_seq[t]).unsqueeze(-1)
            ha = ha * keep
            hv = hv * keep
        mean_seq = torch.stack(means, dim=0)
        val_seq = torch.stack(vals, dim=0)
        std = torch.clamp(self.log_std, -1.65, max_log_std).exp()
        dist = Normal(mean_seq, std)
        act_seq = torch.tanh(raw_seq)
        lp = (dist.log_prob(raw_seq) - torch.log(1.0 - act_seq.pow(2) + 1e-6)).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        return lp, ent, val_seq

    def export_json(self, path, meta=None):
        def r3(t):
            return np.round(t.detach().cpu().numpy(), 3).tolist()
        data = {
            "v": 2,
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "hidden": self.hidden,
            "meta": meta or {},
            "w_fc1": r3(self.fc1.weight), "b_fc1": r3(self.fc1.bias),
            "w_fc2": r3(self.fc2.weight), "b_fc2": r3(self.fc2.bias),
            "w_ih": r3(self.gru.weight_ih), "b_ih": r3(self.gru.bias_ih),
            "w_hh": r3(self.gru.weight_hh), "b_hh": r3(self.gru.bias_hh),
            "w_act": r3(self.act_head.weight), "b_act": r3(self.act_head.bias),
        }
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, separators=(",", ":"))


def ppo_update(policy, opt, obs, g_st, raw, old_lp, adv, ret, done, ha0, hv0, seq_len=32, epochs=6, mb=8, ent_coef=0.0025, max_log_std=-0.30):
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
    hv_c = hv0.reshape(B, 128)

    adv_c = (adv_c - adv_c.mean()) / (adv_c.std() + 1e-8)
    bs = max(1, B // mb)
    last_kl = 0.0
    for _ in range(epochs):
        perm = torch.randperm(B, device=raw.device)
        kls = []
        for s0 in range(0, B, bs):
            idx = perm[s0:s0 + bs]
            lp, ent, val = policy.eval_seq(o_c[:, idx], g_c[:, idx], r_c[:, idx], dn_c[:, idx], ha_c[idx], hv_c[idx], max_log_std=max_log_std)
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


def sample_specialist_squad(rng, n_per_team, n_bots):
    # Mix our new interactive archetypes (4=Mantis, 5=Thresher, 6=Bulwark) heavily with our 4 classic swimmers!
    # Slot 0: Striker (Thresher or Serpent), Slot 1: Dribbler (Mantis or Paramecium/Flatworm), Slot 2: Sweeper (Bulwark or Jellyfish)
    def pick_team():
        if n_per_team == 3 and n_bots >= 7:
            s0 = int(rng.choice([5, 5, 1]))       # Thresher whip-tail striker or Serpent
            s1 = int(rng.choice([4, 4, 0, 2]))    # Mantis pincer dribbler or Paramecium/Flatworm
            s2 = int(rng.choice([6, 6, 3]))       # Bulwark armored blocker or Jellyfish
            return [s0, s1, s2]
        return [int(rng.integers(0, n_bots)) for _ in range(n_per_team)]
    return pick_team() + pick_team()


@torch.no_grad()
def eval_3v3(policy, opp_policy, orgs, brains, n_per_team, device, n_games=4):
    ev = VecTeamFluidEnv(orgs, brains, n_envs=n_games, n_per_team=n_per_team)
    rng = np.random.default_rng(777)
    for i in range(n_games):
        ev.reset_one(i, sample_specialist_squad(rng, n_per_team, len(orgs)), seed=101 + i * 29)
    hb, _ = policy.init_state(n_games * n_per_team, device)
    hr, _ = opp_policy.init_state(n_games * n_per_team, device)
    finished = np.zeros(n_games, dtype=bool)
    obs_log, light_log = [], []

    for step in range(905):
        obs_t = torch.from_numpy(ev.obs).to(device)
        ob = obs_t[:, :n_per_team].reshape(-1, CORTEX_OBS_DIM)
        or_ = obs_t[:, n_per_team:].reshape(-1, CORTEX_OBS_DIM)
        ab, _, _, hb = policy.step_actor(ob, hb, deterministic=True)
        ar, _, _, hr = opp_policy.step_actor(or_, hr, deterministic=True)
        acts = torch.cat([ab.view(n_games, n_per_team, CORTEX_ACT_DIM), ar.view(n_games, n_per_team, CORTEX_ACT_DIM)], dim=1)
        if step % 5 == 0:
            obs_log.append(ob.cpu().numpy())
            light_log.append(ab[:, 6:8].cpu().numpy())
        _, _, _, done, _ = ev.step(acts.cpu().numpy(), shaping_w=0.0)
        finished |= (done > 0)
        if finished.all():
            break

    st = ev.stats()
    ev.close()
    ob_all = np.concatenate(obs_log, axis=0)
    li_all = np.concatenate(light_log, axis=0)
    see_orb = ob_all[:, 15]
    fuel_v = ob_all[:, 3]
    touch_o = (ob_all[:, 9] > 0.05).astype(np.float32)

    def corr(a, b):
        if a.std() < 1e-5 or b.std() < 1e-5:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    corrs = {
        "la_see_orb": round(corr(li_all[:, 0], see_orb), 2),
        "lb_see_orb": round(corr(li_all[:, 1], see_orb), 2),
        "la_fuel": round(corr(li_all[:, 0], fuel_v), 2),
        "lb_fuel": round(corr(li_all[:, 1], fuel_v), 2),
        "la_touch": round(corr(li_all[:, 0], touch_o), 2),
        "light_std": round(float(li_all.std()), 2),
    }
    return (
        float(st[:, 0].mean()), float(st[:, 1].mean()),
        float(st[:, 2].mean()), float(st[:, 3].mean()),
        float(st[:, 5].mean()), float(st[:, 6].mean()),
        corrs,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-team", type=int, default=3)
    ap.add_argument("--envs", type=int, default=20)
    ap.add_argument("--horizon", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--steps", type=int, default=76800)
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--ent", type=float, default=0.0025)
    ap.add_argument("--ckpt", type=str, default="rl/ckpts/team_cortex_3v3_v2.pt")
    ap.add_argument("--out", type=str, default="trained/team_cortex_3v3.json")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=707)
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
    B_team = N * P
    total_upd = max(1, args.steps // (N * H))

    policy = HeadCortexMAPPO(CORTEX_OBS_DIM, GLOBAL_STATE_DIM, CORTEX_ACT_DIM, hidden=args.hidden).to(device)
    if args.resume and os.path.exists(args.ckpt):
        ck = torch.load(args.ckpt, map_location=device, weights_only=False)
        policy.load_state_dict(ck["policy"])
        print(f"Resumed MAPPO HeadCortex from {args.ckpt}", flush=True)

    opp_pool = [copy.deepcopy(policy)]
    opp_policy = copy.deepcopy(policy)

    opt = optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    os.makedirs(os.path.dirname(os.path.abspath(args.ckpt)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    env = VecTeamFluidEnv(orgs, brains, n_envs=N, n_per_team=P)
    for i in range(N):
        env.reset_one(i, sample_specialist_squad(rng, P, len(orgs)), seed=int(rng.integers(1, 500000)))

    ha_b, hv_b = policy.init_state(B_team, device)
    ha_r, _ = opp_policy.init_state(B_team, device)

    print(f"=== 3v3 Interactive Fluid Soccer MAPPO ({P}v{P}, {len(orgs)} species, hidden={args.hidden}, {total_upd} upd, {total_upd*N*H*P:,} ag-steps) ===", flush=True)
    t0 = time.perf_counter()

    for upd in range(1, total_upd + 1):
        prog = upd / total_upd
        cur_lr = args.lr * (0.25 + 0.75 * 0.5 * (1.0 + np.cos(np.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        cur_max_ls = -0.25 - 0.70 * prog
        sw = float(1.0 - 0.25 * prog)

        if upd % 4 == 0 and (args.resume or upd >= 10):
            if rng.random() < 0.70 or len(opp_pool) == 1:
                opp_policy.load_state_dict(policy.state_dict())
            else:
                pick = int(rng.integers(0, len(opp_pool)))
                opp_policy.load_state_dict(opp_pool[pick].state_dict())

        buf_obs = torch.zeros((H, B_team, CORTEX_OBS_DIM), device=device)
        buf_g = torch.zeros((H, B_team, GLOBAL_STATE_DIM), device=device)
        buf_raw = torch.zeros((H, B_team, CORTEX_ACT_DIM), device=device)
        buf_lp = torch.zeros((H, B_team), device=device)
        buf_rew = torch.zeros((H, B_team), device=device)
        buf_val = torch.zeros((H, B_team), device=device)
        buf_done = torch.zeros((H, B_team), device=device)
        ha0_buf = torch.zeros((n_chunks, B_team, policy.hidden), device=device)
        hv0_buf = torch.zeros((n_chunks, B_team, 128), device=device)

        for step in range(H):
            if step % S == 0:
                ha0_buf[step // S] = ha_b.detach()
                hv0_buf[step // S] = hv_b.detach()
            obs_t = torch.from_numpy(env.obs).to(device)
            g_rep = torch.from_numpy(np.repeat(env.g_state, P, axis=0)).to(device)
            ob = obs_t[:, :P].reshape(B_team, CORTEX_OBS_DIM)
            or_ = obs_t[:, P:].reshape(B_team, CORTEX_OBS_DIM)
            with torch.no_grad():
                ab, raw_b, lp_b, ha_b = policy.step_actor(ob, ha_b, max_log_std=cur_max_ls)
                val_b, hv_b = policy.step_critic(ob, g_rep, hv_b)
                ar, _, _, ha_r = opp_policy.step_actor(or_, ha_r, max_log_std=cur_max_ls)
            buf_obs[step] = ob; buf_g[step] = g_rep; buf_raw[step] = raw_b; buf_lp[step] = lp_b; buf_val[step] = val_b

            acts = torch.cat([ab.view(N, P, CORTEX_ACT_DIM), ar.view(N, P, CORTEX_ACT_DIM)], dim=1)
            _, _, rew, done, _ = env.step(acts.cpu().numpy(), shaping_w=sw)
            buf_rew[step] = torch.from_numpy(rew[:, :P].reshape(B_team)).to(device)
            buf_done[step] = torch.from_numpy(np.repeat(done.astype(np.float32), P)).to(device)

            d_ids = np.where(done > 0)[0]
            if len(d_ids) > 0:
                for ei in d_ids:
                    env.reset_one(int(ei), sample_specialist_squad(rng, P, len(orgs)), seed=int(rng.integers(1, 500000)))
                    ha_b[ei * P:(ei + 1) * P] = 0.0
                    hv_b[ei * P:(ei + 1) * P] = 0.0
                    ha_r[ei * P:(ei + 1) * P] = 0.0

        with torch.no_grad():
            obs_t = torch.from_numpy(env.obs).to(device)
            g_rep = torch.from_numpy(np.repeat(env.g_state, P, axis=0)).to(device)
            ob = obs_t[:, :P].reshape(B_team, CORTEX_OBS_DIM)
            nv, _ = policy.step_critic(ob, g_rep, hv_b)
            adv = torch.zeros_like(buf_rew)
            last_gae = torch.zeros(B_team, device=device)
            for t in reversed(range(H)):
                nt = 1.0 - buf_done[t]
                nv_t = nv if t == H - 1 else buf_val[t + 1]
                delta = buf_rew[t] + 0.992 * nv_t * nt - buf_val[t]
                last_gae = delta + 0.992 * 0.95 * nt * last_gae
                adv[t] = last_gae
            ret = adv + buf_val

        cur_ent = max(0.0002, args.ent * (1.0 - 0.80 * prog))
        kl = ppo_update(
            policy, opt, buf_obs, buf_g, buf_raw, buf_lp, adv, ret, buf_done, ha0_buf, hv0_buf,
            seq_len=S, epochs=6, mb=8, ent_coef=cur_ent, max_log_std=cur_max_ls,
        )

        if upd % 10 == 0:
            opp_pool.append(copy.deepcopy(policy))
            if len(opp_pool) > 6:
                opp_pool.pop(1)

        eval_every = max(6, total_upd // 5)
        if upd == 1 or upd % eval_every == 0 or upd == total_upd:
            elapsed = time.perf_counter() - t0
            ag_steps = upd * N * H * P
            gb, gr, fp, limp, oh, ph, corrs = eval_3v3(policy, opp_pool[0], orgs, brains, P, device, n_games=4)
            sb, sr, fp_s, limp_s, oh_s, ph_s, _ = eval_3v3(policy, policy, orgs, brains, P, device, n_games=4)
            meta = {
                "n_per_team": P, "goals_vs_init": [round(gb, 2), round(gr, 2)],
                "self_goals": [round(sb, 2), round(sr, 2)],
                "fuel_pickups": round(fp_s, 1), "limp_pct": round(100 * limp_s, 1),
                "orb_hits": round(oh_s, 1), "opp_hits": round(ph_s, 1),
                "light_corrs": corrs,
            }
            policy.export_json(args.out, meta=meta)
            torch.save({"policy": policy.state_dict(), "meta": meta}, args.ckpt)
            print(
                f"  [{upd:2d}/{total_upd}] {ag_steps:7,d} ag ({ag_steps/elapsed:4,.0f}/s) kl={kl:.3f} | "
                f"vsInit={gb:.2f}-{gr:.2f} self={sb:.2f}-{sr:.2f} | pads={fp_s:4.1f} limp={100*limp_s:4.1f}% | "
                f"hits(orb={oh_s:4.0f},opp={ph_s:4.0f}) | light(std={corrs['light_std']:.2f}, seeOrb={corrs['la_see_orb']:+.2f}/{corrs['lb_see_orb']:+.2f}, fuel={corrs['la_fuel']:+.2f})",
                flush=True,
            )

    print(f"Finished 3v3 Interactive Fluid Soccer MAPPO -> {args.out}\n", flush=True)
    env.close()


if __name__ == "__main__":
    main()
