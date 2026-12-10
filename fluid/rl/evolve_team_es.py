"""BattleBench Fluid 3v3 — Vectorized (torch.vmap + Multi-Core Rust) Co-Evolutionary ES League Trainer!

Uses torch.func.vmap across all P candidate actor networks simultaneously (~10x faster than Python loops!)
paired with multi-core Rust physics (std::thread::scope) to evolve coherent 35-45s 3v3 team strategies
across ANY of our 5 brain architectures: flat, rolesplit, attn, dualstream, tectal.

Upgrades for continuous multi-pass overnight evolution:
  - Multi-match Common Random Numbers (--matches-per-gen 2): each candidate plays BOTH Spec_v2 and Swim_v2
    (or HOF self-play) per generation for 2x lower gradient variance and broad anti-baseline dominance.
  - Persistent Adam momentum (m_adam, v_adam, gen_total, best_score) across --resume passes.
  - Seamless warm-start from 7-vector -> 8-vector TectalAttn checkpoints (copies all shared weights!).
  - Blowout-hungry soccer fitness (rewards goal differential + goals scored + clean sheets + dense shaping).
"""
import argparse
import copy
import os
import time
import warnings
import numpy as np
import torch
from torch.func import stack_module_state, functional_call, vmap

from team_env import (
    VecTeamFluidEnv, load_organisms_and_brains,
    CORTEX_OBS_DIM, CORTEX_ACT_DIM,
)
from team_brains import make_team_brain, load_team_brain_ckpt
from train_team_v3 import eval_head_to_head, parse_squad, parse_squad_pool, BASELINE_SQUADS, baseline_squads_for

warnings.filterwarnings("ignore", message=".*aten::gru_cell.*")


class ActorWrap(torch.nn.Module):
    def __init__(self, brain):
        super().__init__()
        self.brain = brain

    def forward(self, obs, h):
        if hasattr(self.brain, "actor_det"):
            return self.brain.actor_det(obs, h)
        mean, hn = self.brain.actor_mean(obs, h)
        return torch.tanh(mean), hn


def get_actor_params(policy, heads_only=False):
    if heads_only:
        return [(n, p) for n, p in policy.named_parameters() if ("role_heads" in n or "ref_out" in n)]
    return [(n, p) for n, p in policy.named_parameters() if not n.startswith("v_") and n != "log_std"]


def pack_actor_vec(policy, heads_only=False):
    return torch.cat([p.detach().reshape(-1) for _, p in get_actor_params(policy, heads_only)]).clone()


def unpack_actor_vec(policy, vec, heads_only=False):
    off = 0
    with torch.no_grad():
        for _, p in get_actor_params(policy, heads_only):
            n = p.numel()
            p.copy_(vec[off:off + n].view_as(p))
            off += n


def load_warm_state(policy, sd):
    """Load checkpoint state_dict with seamless 7-vec (15-out) -> 8-vec (16-out) TectalAttn upgrade."""
    cur = policy.state_dict()
    upgraded = 0
    for k, v in sd.items():
        if k not in cur:
            continue
        if cur[k].shape == v.shape:
            cur[k].copy_(v)
        elif k.startswith("role_heads.") and v.shape[0] == 15 and cur[k].shape[0] == 16:
            cur[k].zero_()
            cur[k][:2].copy_(v[:2])
            cur[k][3:].copy_(v[2:])
            upgraded += 1
    policy.load_state_dict(cur)
    return upgraded


def centered_ranks(x):
    n = len(x)
    order = np.argsort(x)
    ranks = np.empty(n, dtype=np.float32)
    ranks[order] = np.arange(n, dtype=np.float32)
    return (ranks / max(1, n - 1)) - 0.5


@torch.no_grad()
def eval_pop_vmap(ev, w_base, vstep, w_cands, opp_policy, sq_a, sq_b, device, match_steps=820, match_seed=1):
    """Evaluate all P candidates simultaneously in 1 batched vmap + multi-core Rust rollout!"""
    P_pop = len(w_cands)
    n_per_team = len(sq_a)

    for i in range(P_pop):
        ev.reset_one(i, sq_a + sq_b, seed=match_seed)

    params, bufs = stack_module_state(w_cands)
    h_c = torch.zeros(P_pop, n_per_team, w_base.brain.hidden, device=device)
    h_opp, _ = opp_policy.init_state(P_pop * n_per_team, device)
    rew_acc = np.zeros(P_pop, dtype=np.float64)
    finished = np.zeros(P_pop, dtype=bool)
    acts_np = np.zeros((P_pop, 2 * n_per_team, CORTEX_ACT_DIM), dtype=np.float32)

    for _ in range(match_steps):
        obs_t = torch.from_numpy(ev.obs).to(device)  # (P_pop, 2*P, 48)
        o_blue = obs_t[:, :n_per_team, :]            # (P_pop, P, 48)
        o_red = obs_t[:, n_per_team:, :].reshape(-1, CORTEX_OBS_DIM)

        a_blue, h_c = vstep(params, bufs, o_blue, h_c)
        a_red, _, _, h_opp = opp_policy.step_actor(o_red, h_opp, deterministic=True)

        acts_np[:, :n_per_team, :] = a_blue.cpu().numpy()
        acts_np[:, n_per_team:, :] = a_red.view(P_pop, n_per_team, CORTEX_ACT_DIM).cpu().numpy()

        _, _, rew, done, _ = ev.step(acts_np, shaping_w=1.0)
        alive = (~finished).astype(np.float64)
        rew_acc += rew[:, :n_per_team].mean(axis=1) * alive
        finished |= (done > 0)
        if finished.all():
            break

    st = ev.stats()
    gf = st[:, 0]
    ga = st[:, 1]
    gd = gf - ga
    is_nil_nil = ((gf == 0) & (ga == 0)).astype(np.float64)
    # Pure soccer scoring dominance: huge reward for wins & multi-goal finishes, active penalty for passive 0-0 draws!
    fitness = gd * 450.0 + gf * 220.0 - ga * 180.0 - is_nil_nil * 200.0 + rew_acc
    return fitness.astype(np.float32), st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", type=str, default="tectal_micro", choices=["flat", "rolesplit", "attn", "dualstream", "tectal", "tectal_cat", "tectal_micro"])
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--val-hidden", type=int, default=64)
    ap.add_argument("--heads-only", action="store_true", help="Freeze MAPPO perceptual backbone and evolve ONLY role_heads + ref_out (~1,734 params!)")
    ap.add_argument("--squad-pool", type=str, default="14,13,12")
    ap.add_argument("--eval-squad", type=str, default="")
    ap.add_argument("--baseline-ckpt", type=str, default="rl/ckpts/baseline_v2_cortex.pt")
    ap.add_argument("--gens", type=int, default=10)
    ap.add_argument("--pop", type=int, default=20)
    ap.add_argument("--matches-per-gen", type=int, default=1)
    ap.add_argument("--match-steps", type=int, default=820)
    ap.add_argument("--sigma", type=float, default=0.14)
    ap.add_argument("--lr", type=float, default=0.045)
    ap.add_argument("--selfplay-prob", type=float, default=0.15)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-games-spec", type=int, default=6)
    ap.add_argument("--eval-games-swim", type=int, default=6)
    ap.add_argument("--ckpt", type=str, default="rl/ckpts/champ_cat_es.pt")
    ap.add_argument("--init-ckpt", type=str, default="")
    ap.add_argument("--out", type=str, default="trained/champ_cat_es.json")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--reset-adam", action="store_true")
    ap.add_argument("--seed", type=int, default=7001)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    orgs, brains = load_organisms_and_brains()
    squad_pool = parse_squad_pool(args.squad_pool)
    eval_squad = parse_squad(args.eval_squad) if args.eval_squad else squad_pool[0]
    n_per_team = len(eval_squad)
    b_squads = baseline_squads_for(n_per_team)
    b_spec, b_swim, b_mix = b_squads[0], b_squads[1], b_squads[3]

    policy = make_team_brain(arch=args.arch, hidden=args.hidden, val_hidden=args.val_hidden).to(device)
    gen_offset = 0
    best_score = -1e9
    saved_adam = None

    load_path = args.init_ckpt if (args.init_ckpt and os.path.exists(args.init_ckpt)) else (args.ckpt if (args.resume and os.path.exists(args.ckpt)) else "")
    if load_path:
        ck = torch.load(load_path, map_location=device, weights_only=False)
        upg = load_warm_state(policy, ck["policy"])
        meta_old = ck.get("meta", {})
        gen_offset = int(meta_old.get("gen_total", meta_old.get("gen", 0)))
        if "best_score" in ck and not args.init_ckpt:
            best_score = float(ck["best_score"])
        if not args.reset_adam and upg == 0 and "m_adam" in ck and "v_adam" in ck:
            saved_adam = (ck["m_adam"], ck["v_adam"])
        print(f"Loaded ES [{args.arch} h={args.hidden}] from {load_path} (gen_offset={gen_offset}, upgraded_heads={upg}, adam={'kept' if saved_adam else 'fresh'})", flush=True)

    # Also check if *_best.pt already has a higher best_score so we never overwrite a stronger champion!
    best_ckpt_path = args.ckpt.replace(".pt", "_best.pt")
    if os.path.exists(best_ckpt_path) and not args.init_ckpt:
        ck_b = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        if "best_score" in ck_b:
            best_score = max(best_score, float(ck_b["best_score"]))

    baseline_policy, _ = load_team_brain_ckpt(args.baseline_ckpt, device=device)
    hof_pool = [copy.deepcopy(policy).eval()]
    if os.path.exists(best_ckpt_path):
        try:
            b_pol, _ = load_team_brain_ckpt(best_ckpt_path, device=device)
            if b_pol.arch == args.arch and b_pol.hidden == args.hidden:
                hof_pool.append(b_pol.eval())
        except Exception:
            pass

    theta = pack_actor_vec(policy, heads_only=args.heads_only)
    D = theta.numel()
    if saved_adam is not None and saved_adam[0].numel() == D:
        m_adam = saved_adam[0].clone()
        v_adam = saved_adam[1].clone()
    else:
        m_adam = torch.zeros_like(theta)
        v_adam = torch.zeros_like(theta)

    os.makedirs(os.path.dirname(os.path.abspath(args.ckpt)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    half = args.pop // 2
    P_pop = half * 2
    w_base = ActorWrap(make_team_brain(arch=args.arch, hidden=args.hidden, val_hidden=args.val_hidden).to(device).eval())
    w_base.brain.load_state_dict(policy.state_dict())
    w_cands = []
    for _ in range(P_pop):
        cw = ActorWrap(make_team_brain(arch=args.arch, hidden=args.hidden, val_hidden=args.val_hidden).to(device).eval())
        cw.brain.load_state_dict(policy.state_dict())
        w_cands.append(cw)
    vstep = vmap(lambda p, b, o, h: functional_call(w_base, (p, b), (o, h)))
    ev = VecTeamFluidEnv(orgs, brains, n_envs=P_pop, n_per_team=n_per_team)

    mode_str = "HEADS-ONLY" if args.heads_only else "FULL-ACTOR"
    print(
        f"=== Fluid {n_per_team}v{n_per_team} VMAP Co-Evolutionary ES [{args.arch} h={args.hidden} {mode_str}, D={D:,}, dev={device}] | "
        f"squad={eval_squad} | pop={P_pop}x{args.matches_per_gen} gens={args.gens} (from {gen_offset}) steps={args.match_steps} sigma={args.sigma} lr={args.lr} ===",
        flush=True,
    )
    t0 = time.perf_counter()

    def run_eval(tag, gen_i, vec_eval=None):
        nonlocal best_score
        v_use = theta if vec_eval is None else vec_eval
        unpack_actor_vec(policy, v_use, heads_only=args.heads_only)
        m_spec = eval_head_to_head(policy, eval_squad, baseline_policy, b_spec, orgs, brains, device, n_games=args.eval_games_spec, seed_base=7100)
        m_swim = eval_head_to_head(policy, eval_squad, baseline_policy, b_swim, orgs, brains, device, n_games=args.eval_games_swim, seed_base=7600)
        avg_gd = 0.5 * (m_spec["gd"] + m_swim["gd"])
        avg_wr = 0.5 * (m_spec["win_rate"] + m_swim["win_rate"])
        min_wr = min(m_spec["win_rate"], m_swim["win_rate"])
        score = avg_gd * 12.0 + avg_wr * 20.0 + min_wr * 8.0
        meta = {
            "arch": args.arch, "hidden": args.hidden, "squad": eval_squad,
            "vs_spec_v2": m_spec, "vs_swim_v2": m_swim,
            "avg_gd": round(avg_gd, 2), "avg_wr": round(avg_wr, 3),
            "gen": gen_i, "gen_total": gen_offset + gen_i,
        }
        payload = {
            "policy": policy.state_dict(), "arch": args.arch, "hidden": args.hidden,
            "meta": meta, "m_adam": m_adam.detach().cpu().clone(), "v_adam": v_adam.detach().cpu().clone(),
            "best_score": max(best_score, score),
        }
        if vec_eval is None:
            torch.save(payload, args.ckpt)
            policy.export_json(args.out, meta=meta)
        mark = ""
        if score >= best_score:
            best_score = score
            payload["best_score"] = best_score
            torch.save(payload, best_ckpt_path)
            policy.export_json(args.out.replace(".json", "_best.json"), meta=meta)
            mark = " *BEST*"
        elapsed = time.perf_counter() - t0
        print(
            f"  [{tag:7s}] ({elapsed:5.1f}s) | "
            f"vsSpec={m_spec['gf']:.2f}-{m_spec['ga']:.2f} (WR {100*m_spec['win_rate']:4.0f}%) | "
            f"vsSwim={m_swim['gf']:.2f}-{m_swim['ga']:.2f} (WR {100*m_swim['win_rate']:4.0f}%) | "
            f"hits={m_spec['orb_hits']:4.0f} pads={m_spec['pads']:3.1f} limp={m_spec['limp_pct']:4.1f}% | "
            f"light(std={m_spec['light_std']:.2f}, seeOrb={m_spec['light_see_orb']:+.2f}){mark}",
            flush=True,
        )
        return score

    if not args.resume:
        run_eval("Init", 0)
    best_elite_vec = None
    best_elite_gd = -99.0

    for gen in range(1, args.gens + 1):
        g_tot = gen_offset + gen
        prog = (gen - 1) / max(1, args.gens - 1)
        cur_sigma = args.sigma * (0.75 + 0.25 * (1.0 - prog))
        cur_lr = args.lr * (0.55 + 0.45 * 0.5 * (1.0 + np.cos(np.pi * prog)))

        eps = torch.randn(half, D, device=device)
        cand_vecs = []
        for i in range(half):
            vp = theta + cur_sigma * eps[i]
            vm = theta - cur_sigma * eps[i]
            cand_vecs.append(vp)
            cand_vecs.append(vm)
            unpack_actor_vec(w_cands[2 * i].brain, vp, heads_only=args.heads_only)
            unpack_actor_vec(w_cands[2 * i + 1].brain, vm, heads_only=args.heads_only)

        fit_sum = np.zeros(P_pop, dtype=np.float32)
        gf_sum = np.zeros(P_pop, dtype=np.float32)
        ga_sum = np.zeros(P_pop, dtype=np.float32)
        opp_tags = []

        for m_i in range(args.matches_per_gen):
            sq_a = squad_pool[int(rng.integers(0, len(squad_pool)))]
            if args.matches_per_gen == 1:
                if (g_tot + m_i) % 2 == 1:
                    sq_b, opp_pol, tag = b_spec, baseline_policy, "SPEC"
                else:
                    sq_b, opp_pol, tag = b_swim, baseline_policy, "SWIM"
                opp_tags.append(tag)
            elif m_i == 0:
                sq_b = b_spec if (g_tot % 3 != 0) else b_mix
                opp_pol = baseline_policy
                opp_tags.append("SPEC" if sq_b == b_spec else "MIX ")
            else:
                use_base = rng.random() >= args.selfplay_prob
                if use_base:
                    sq_b = b_swim if (m_i % 2 == 1) else b_squads[int(rng.integers(0, len(b_squads)))]
                    opp_pol = baseline_policy
                    opp_tags.append("SWIM" if sq_b == b_swim else "BASE")
                else:
                    sq_b = squad_pool[int(rng.integers(0, len(squad_pool)))]
                    opp_pol = hof_pool[int(rng.integers(0, len(hof_pool)))]
                    opp_tags.append("HOF ")

            m_seed = int(rng.integers(1, 900000))
            fit_m, st_m = eval_pop_vmap(
                ev, w_base, vstep, w_cands, opp_pol, sq_a, sq_b, device,
                match_steps=args.match_steps, match_seed=m_seed,
            )
            fit_sum += fit_m
            gf_sum += st_m[:, 0]
            ga_sum += st_m[:, 1]

        fit = fit_sum / args.matches_per_gen
        gd_avg = (gf_sum - ga_sum) / args.matches_per_gen
        top_i = int(np.argmax(fit))
        if gd_avg[top_i] >= best_elite_gd:
            best_elite_gd = float(gd_avg[top_i])
            best_elite_vec = cand_vecs[top_i].clone()

        # Blend standardized z-score (gives big weight to goal-scoring elites!) + centered ranks (robust)
        z_fit = np.clip((fit - fit.mean()) / (fit.std() + 1e-6), -2.5, 3.0).astype(np.float32)
        ranks = centered_ranks(fit)
        shaped = 0.65 * z_fit + 0.35 * (ranks * 2.0)
        r_diff = torch.from_numpy(shaped[0::2] - shaped[1::2]).float().to(device)
        grad = (r_diff.unsqueeze(1) * eps).mean(dim=0) / cur_sigma
        grad = grad - 0.0008 * theta
        m_adam = 0.85 * m_adam + 0.15 * grad
        v_adam = 0.98 * v_adam + 0.02 * (grad * grad)
        t_step = max(1, g_tot)
        m_hat = m_adam / (1.0 - 0.85 ** t_step)
        v_hat = v_adam / (1.0 - 0.98 ** t_step)
        theta = theta + cur_lr * m_hat / (v_hat.sqrt() + 1e-8)

        elapsed = time.perf_counter() - t0
        print(
            f"    gen {g_tot:3d} ({gen:2d}/{args.gens}, {elapsed:5.1f}s) opp={'+'.join(opp_tags)} | "
            f"pop_fit=[{fit.mean():+6.1f}, max {fit.max():+6.1f}] "
            f"pop_gf={gf_sum.mean()/args.matches_per_gen:.2f} pop_gd={gd_avg.mean():+.2f} (max {gd_avg.max():+.1f})",
            flush=True,
        )
        if gen % args.eval_every == 0 or gen == args.gens:
            run_eval(f"Gen {g_tot:2d}", gen)
            if best_elite_vec is not None and best_elite_gd >= 1.0:
                sc_e = run_eval(f"Elit{g_tot:2d}", gen, vec_eval=best_elite_vec)
                if sc_e >= best_score:
                    # Gently pull theta toward breakthrough elite!
                    theta = 0.65 * theta + 0.35 * best_elite_vec
                best_elite_vec = None
                best_elite_gd = -99.0

    ev.close()
    print(f"Finished ES [{args.arch}] -> best saved to {args.out.replace('.json', '_best.json')}\n", flush=True)


if __name__ == "__main__":
    main()
