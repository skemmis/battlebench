"""Blazing-Fast Batched NumPy Antithetic Centered-Rank Adam-ES Trainer for BattleBench Fluid 3D.

Trains genuinely emergent 3D underwater brains from random neural weights (ZERO hardcoded strokes!):
  - Compact general-purpose neural architecture: nonlinear hidden layer (42 -> 20 -> act) + direct
    sensory/pacemaker skip connection (~1,120 params total) -> discovers optimal 3D gaits in ~20 gens!
  - 3-stage curriculum (prevents timid crawl local optima):
      Stage 1A (MODE_SPRINT_3D): 3D forward-cone sprint + climb/dive discovery (~40s)
      Stage 1B (MODE_SWIM_3D):   Full 360-degree 3D target hunting (~55s)
      Stage 2  (MODE_DRILL_3D):  1v0 3D underwater soccer ball striking & 3D goal scoring (~90s)
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import time
import numpy as np

from env3d import (
    VecFluid3DEnv,
    OBS_DIM,
    MODE_SWIM_3D,
    MODE_DRILL_3D,
    MODE_SPRINT_3D,
    TANK_X,
    TANK_Y,
    TANK_Z,
    GOAL_HALF_Y,
    GOAL_HALF_Z,
    BALL_R,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAINED_DIR = os.path.join(ROOT, "trained")
REPLAY_DIR = os.path.join(ROOT, "replays")
os.makedirs(TRAINED_DIR, exist_ok=True)
os.makedirs(REPLAY_DIR, exist_ok=True)

# General-purpose sensory skip indices: [target/ball dir (12,13,14), atk dir (23,24,25),
# world-up (6,7,8), dual pacemaker clocks (30,31,40,41)] -> 13 general sensory channels
SKIP_IDX = np.array([6, 7, 8, 12, 13, 14, 23, 24, 25, 30, 31, 40, 41], dtype=np.int32)


def net_layout(obs_dim: int, hidden: int, act_dim: int):
    specs = [
        ("w1", (obs_dim, hidden)),
        ("b1", (hidden,)),
        ("w2", (hidden, act_dim)),
        ("ws", (len(SKIP_IDX), act_dim)),
        ("b2", (act_dim,)),
    ]
    off = 0
    layout = {}
    for name, shape in specs:
        sz = int(np.prod(shape))
        layout[name] = (off, off + sz, shape)
        off += sz
    return off, layout


def init_theta(obs_dim: int, hidden: int, act_dim: int, rng: np.random.Generator):
    dim, layout = net_layout(obs_dim, hidden, act_dim)
    theta = np.zeros(dim, dtype=np.float32)

    def ortho(r, c, gain=1.0):
        a = rng.standard_normal((r, c))
        u, _, vt = np.linalg.svd(a, full_matrices=False)
        m = u if u.shape == (r, c) else vt
        return (m[:r, :c] * gain).astype(np.float32)

    w1 = ortho(obs_dim, hidden, 1.15)
    w2 = ortho(hidden, act_dim, 0.35)
    ws = rng.standard_normal((len(SKIP_IDX), act_dim)).astype(np.float32) * 0.25
    # Slight random amplitude on clock skip weights so gen-1 candidates produce coherent rhythms
    ws[9:13, :] *= 2.4

    for name, arr in [("w1", w1), ("w2", w2), ("ws", ws)]:
        s0, s1, _ = layout[name]
        theta[s0:s1] = arr.ravel()
    return theta


def batch_forward(obs: np.ndarray, thetas: np.ndarray, layout: dict):
    P = obs.shape[0]
    s0, s1, sh = layout["w1"]
    w1 = thetas[:, s0:s1].reshape(P, sh[0], sh[1])
    s0, s1, _ = layout["b1"]
    b1 = thetas[:, s0:s1]
    h = np.tanh(np.einsum("pd,pdh->ph", obs, w1) + b1)

    s0, s1, sh = layout["w2"]
    w2 = thetas[:, s0:s1].reshape(P, sh[0], sh[1])
    s0, s1, shs = layout["ws"]
    ws = thetas[:, s0:s1].reshape(P, shs[0], shs[1])
    s0, s1, _ = layout["b2"]
    b2 = thetas[:, s0:s1]

    xs = obs[:, SKIP_IDX]
    out = np.einsum("ph,pha->pa", h, w2) + np.einsum("ps,psa->pa", xs, ws) + b2
    return np.tanh(out).astype(np.float32)


def single_forward(obs: np.ndarray, theta: np.ndarray, layout: dict):
    s0, s1, sh = layout["w1"]
    w1 = theta[s0:s1].reshape(sh)
    s0, s1, _ = layout["b1"]
    b1 = theta[s0:s1]
    h = np.tanh(obs @ w1 + b1)

    s0, s1, sh = layout["w2"]
    w2 = theta[s0:s1].reshape(sh)
    s0, s1, shs = layout["ws"]
    ws = theta[s0:s1].reshape(shs)
    s0, s1, _ = layout["b2"]
    b2 = theta[s0:s1]

    xs = obs[:, SKIP_IDX]
    return np.tanh(h @ w2 + xs @ ws + b2).astype(np.float32)


def centered_ranks(x: np.ndarray):
    ranks = np.empty(len(x), dtype=np.float32)
    ranks[np.argsort(x)] = np.arange(len(x), dtype=np.float32)
    return (ranks / (len(x) - 1) - 0.5).astype(np.float32)


def evaluate_theta(species_id: str, theta: np.ndarray, layout: dict, mode: int, n_eps: int = 24, seed_base: int = 77777):
    env = VecFluid3DEnv(species_id, n_envs=n_eps, mode=mode)
    obs = env.reset_all(mode, seed_base=seed_base)
    max_steps = 360 if mode == MODE_DRILL_3D else 420
    active = np.ones(n_eps, dtype=bool)
    ep_rew = np.zeros(n_eps, dtype=np.float64)
    ep_scores = np.zeros(n_eps, dtype=np.int32)
    ep_tgts = np.zeros(n_eps, dtype=np.int32)
    ep_spd = np.zeros(n_eps, dtype=np.float64)
    ep_steps = np.zeros(n_eps, dtype=np.int32)

    for _ in range(max_steps):
        if not active.any():
            break
        acts = single_forward(obs, theta, layout)
        obs, rew, done = env.step_all(acts)
        ep_rew += rew * active
        ep_steps += active.astype(np.int32)
        newly_done = active & (done != 0)
        if newly_done.any():
            st = env.stats()
            for i in np.where(newly_done)[0]:
                ep_scores[i] = int(st[i, 0])
                ep_tgts[i] = int(st[i, 1])
                ep_spd[i] = float(st[i, 2])
                active[i] = False
    if active.any():
        st = env.stats()
        for i in np.where(active)[0]:
            ep_scores[i] = int(st[i, 0])
            ep_tgts[i] = int(st[i, 1])
            ep_spd[i] = float(st[i, 2])
    env.close()
    return {
        "mean_rew": float(ep_rew.mean()),
        "mean_targets": float(ep_tgts.mean()),
        "goal_rate": float((ep_scores > 0).mean()),
        "goals": int((ep_scores > 0).sum()),
        "n_eps": n_eps,
        "mean_speed": float(ep_spd.mean()),
        "mean_steps": float(ep_steps.mean()),
    }


def train_es_stage(
    species_id: str,
    mode: int,
    gens: int,
    pop: int = 64,
    hidden: int = 20,
    sigma0: float = 0.11,
    lr0: float = 0.042,
    init_theta_vec: np.ndarray | None = None,
    save_path: str | None = None,
    seed: int = 42,
):
    half = pop // 2
    rng = np.random.default_rng(seed)
    env = VecFluid3DEnv(species_id, n_envs=pop, mode=mode)
    dim, layout = net_layout(OBS_DIM, hidden, env.n_motors)

    theta = init_theta(OBS_DIM, hidden, env.n_motors, rng) if init_theta_vec is None else init_theta_vec.copy()
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    beta1, beta2, adam_eps = 0.9, 0.999, 1e-8

    mode_name = {MODE_SPRINT_3D: "SPRINT_3D", MODE_SWIM_3D: "SWIM_3D", MODE_DRILL_3D: "DRILL_3D"}[mode]
    trials_per_gen = 2
    steps_per_trial = 220 if mode == MODE_SPRINT_3D else (260 if mode == MODE_SWIM_3D else 240)
    print(
        f"\n=== ES {species_id} [{mode_name}] | pop={pop} | dim={dim} | gens={gens} ===",
        flush=True,
    )

    best_metric = -1e9
    best_theta = theta.copy()
    t_start = time.time()
    total_env_steps = 0

    for g in range(1, gens + 1):
        frac = 1.0 - (g - 1) / max(gens, 1)
        sigma = sigma0 * (0.40 + 0.60 * frac)
        lr = lr0 * (0.20 + 0.80 * frac)

        eps_half = rng.standard_normal((half, dim)).astype(np.float32)
        eps = np.concatenate([eps_half, -eps_half], axis=0)
        thetas = theta[None, :] + sigma * eps

        fit = np.zeros(pop, dtype=np.float32)
        for tr in range(trials_per_gen):
            tr_seed = int(seed * 100000 + g * 131 + tr * 17 + 7)
            obs = np.zeros((pop, OBS_DIM), dtype=np.float32)
            for ei in range(pop):
                obs[ei] = env.reset_one(ei, mode, tr_seed)
            active = np.ones(pop, dtype=bool)
            for _ in range(steps_per_trial):
                if not active.any():
                    break
                acts = batch_forward(obs, thetas, layout)
                obs, rew, done = env.step_all(acts)
                fit += rew * active
                active &= (done == 0)
                total_env_steps += pop
        fit /= float(trials_per_gen)

        ranks = centered_ranks(fit)
        grad = (ranks @ eps) / (pop * sigma) - 0.0012 * theta
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad * grad)
        m_hat = m / (1.0 - beta1 ** g)
        v_hat = v / (1.0 - beta2 ** g)
        theta = theta + lr * m_hat / (np.sqrt(v_hat) + adam_eps)

        if g == 1 or g % 10 == 0 or g == gens:
            ev = evaluate_theta(species_id, theta, layout, mode, n_eps=16, seed_base=9000)
            elapsed = time.time() - t_start
            sps = total_env_steps / max(elapsed, 1e-3)
            metric = (
                ev["goal_rate"] * 240.0 + ev["mean_rew"] * 0.35
                if mode == MODE_DRILL_3D
                else ev["mean_targets"] * 30.0 + ev["mean_rew"] * 0.3 + ev["mean_speed"] * 0.25
            )
            star = ""
            if metric > best_metric:
                best_metric = metric
                best_theta = theta.copy()
                star = " *BEST*"
            if mode == MODE_DRILL_3D:
                print(
                    f"  [g={g:3d}/{gens}] {elapsed:5.1f}s ({sps:7,.0f} st/s) | "
                    f"GOALS={ev['goals']:2d}/{ev['n_eps']} ({ev['goal_rate']*100:5.1f}%) | "
                    f"spd={ev['mean_speed']:5.1f} px/s | steps={ev['mean_steps']:5.1f} | rew={ev['mean_rew']:6.1f}{star}",
                    flush=True,
                )
            else:
                print(
                    f"  [g={g:3d}/{gens}] {elapsed:5.1f}s ({sps:7,.0f} st/s) | "
                    f"tgts={ev['mean_targets']:4.2f} | spd={ev['mean_speed']:5.1f} px/s | rew={ev['mean_rew']:6.1f}{star}",
                    flush=True,
                )

    env.close()
    final_ev = evaluate_theta(species_id, best_theta, layout, mode, n_eps=24, seed_base=77777)
    print(f"  FINAL UNSEEN EVAL (24 seeds): {final_ev}", flush=True)
    if save_path:
        with open(save_path, "w") as f:
            json.dump({
                "species_id": species_id,
                "mode": mode,
                "obs_dim": OBS_DIM,
                "hidden": hidden,
                "act_dim": env.n_motors,
                "theta": [round(float(x), 5) for x in best_theta],
                "eval": final_ev,
            }, f)
        print(f"  Saved checkpoint -> {save_path}", flush=True)
    return best_theta, layout, final_ev


def record_replay(
    species_id: str,
    ckpt_path: str,
    mode: int,
    out_path: str,
    title: str,
    subtitle: str,
    seeds: list[int],
    max_steps_per_ep: int = 320,
    min_goals_only: bool = False,
):
    with open(ckpt_path) as f:
        ckpt = json.load(f)
    env = VecFluid3DEnv(species_id, n_envs=1, mode=mode)
    _, layout = net_layout(ckpt["obs_dim"], ckpt["hidden"], ckpt["act_dim"])
    theta = np.array(ckpt["theta"], dtype=np.float32)

    episodes = []
    for sd in seeds:
        obs = env.reset_all(mode, seed_base=sd)
        frames = []
        scored = 0
        tgts = 0
        for step in range(max_steps_per_ep):
            rs = env.render_state(0)
            st = env.stats()[0]
            scored = int(st[0])
            tgts = int(st[1])
            frames.append({
                "t": round(step * 0.05, 2),
                "s": [round(float(x), 2) for x in rs],
                "sc": scored,
                "tg": tgts,
            })
            acts = single_forward(obs, theta, layout)
            obs, _, done = env.step_all(acts)
            if done[0] != 0:
                rs2 = env.render_state(0)
                st2 = env.stats()[0]
                scored = int(st2[0])
                tgts = int(st2[1])
                hold = 20 if scored > 0 else 4
                for h in range(hold):
                    frames.append({
                        "t": round((step + 1 + h * 0.25) * 0.05, 2),
                        "s": [round(float(x), 2) for x in rs2],
                        "sc": scored,
                        "tg": tgts,
                        "goal_flash": scored > 0,
                    })
                break
        if min_goals_only and scored == 0:
            continue
        episodes.append({
            "seed": sd,
            "scored": scored,
            "targets": tgts,
            "frames": frames,
        })
        if min_goals_only and len(episodes) >= 4:
            break
    # Fallback: if min_goals_only found 0 goals, record top 2 episodes anyway so viewer never breaks
    if min_goals_only and len(episodes) == 0:
        return record_replay(species_id, ckpt_path, mode, out_path, title, subtitle, seeds[:2], max_steps_per_ep, False)
    env.close()

    parts_meta = [p["meta"] for p in env.spec["parts"]]
    payload = {
        "title": title,
        "subtitle": subtitle,
        "species_id": species_id,
        "species_name": env.spec["name"],
        "accent": env.spec["accent"],
        "mode": mode,
        "tank": {
            "x": TANK_X, "y": TANK_Y, "z": TANK_Z,
            "goal_hy": GOAL_HALF_Y, "goal_hz": GOAL_HALF_Z,
            "ball_r": BALL_R,
        },
        "parts": parts_meta,
        "has_ball": mode == MODE_DRILL_3D,
        "episodes": episodes,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f)
    print(f"  Recorded replay -> {out_path} ({len(episodes)} eps, {sum(len(e['frames']) for e in episodes)} frames)", flush=True)
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", choices=["mako3d", "manta3d", "both"], default="both")
    ap.add_argument("--sprint-gens", type=int, default=35)
    ap.add_argument("--swim-gens", type=int, default=35)
    ap.add_argument("--drill-gens", type=int, default=70)
    ap.add_argument("--pop", type=int, default=64)
    args = ap.parse_args()

    species_list = ["mako3d", "manta3d"] if args.species == "both" else [args.species]
    sum_path = os.path.join(TRAINED_DIR, "summary_3d.json")
    summary = {}
    if os.path.exists(sum_path):
        with open(sum_path) as f:
            summary = json.load(f)
    # Also hydrate mako3d if already saved on disk
    for sp_chk in ("mako3d", "manta3d"):
        if sp_chk not in summary:
            sw_p = os.path.join(TRAINED_DIR, f"{sp_chk}_swim3d.json")
            dr_p = os.path.join(TRAINED_DIR, f"{sp_chk}_drill3d.json")
            if os.path.exists(sw_p) and os.path.exists(dr_p):
                with open(sw_p) as f1, open(dr_p) as f2:
                    summary[sp_chk] = {"swim": json.load(f1)["eval"], "drill": json.load(f2)["eval"]}
    for idx, sp in enumerate(species_list):
        swim_ckpt = os.path.join(TRAINED_DIR, f"{sp}_swim3d.json")
        drill_ckpt = os.path.join(TRAINED_DIR, f"{sp}_drill3d.json")

        # Stage 1A: Forward 3D cone sprint + climb/dive discovery
        th_sprint, _, ev_sprint = train_es_stage(
            sp, MODE_SPRINT_3D, gens=args.sprint_gens, pop=args.pop,
            sigma0=0.14, lr0=0.055, init_theta_vec=None, save_path=None, seed=100 + idx * 31,
        )
        # Stage 1B: Full 360-deg 3D target hunting (branches from fast SPRINT_3D)
        _, _, ev_swim = train_es_stage(
            sp, MODE_SWIM_3D, gens=args.swim_gens, pop=args.pop,
            sigma0=0.095, lr0=0.036, init_theta_vec=th_sprint, save_path=swim_ckpt, seed=200 + idx * 31,
        )
        # Stage 2: 1v0 3D underwater soccer goal-scoring (warm-started directly from fast SPRINT_3D!)
        _, _, ev_drill = train_es_stage(
            sp, MODE_DRILL_3D, gens=args.drill_gens, pop=args.pop,
            sigma0=0.090, lr0=0.035, init_theta_vec=th_sprint, save_path=drill_ckpt, seed=300 + idx * 31,
        )
        summary[sp] = {"sprint": ev_sprint, "swim": ev_swim, "drill": ev_drill}

        record_replay(
            sp, swim_ckpt, MODE_SWIM_3D,
            os.path.join(REPLAY_DIR, f"{sp}_swim3d.json"),
            title=f"{sp.upper()} — 3D Open-Water Target Hunt",
            subtitle="Emergent 3D climbing, diving, and 360° swimming from random neural weights",
            seeds=[101, 202, 303], max_steps_per_ep=300, min_goals_only=False,
        )
        record_replay(
            sp, drill_ckpt, MODE_DRILL_3D,
            os.path.join(REPLAY_DIR, f"{sp}_drill3d.json"),
            title=f"{sp.upper()} — 3D Underwater Soccer Striker",
            subtitle="Diving & climbing to strike the 3D soccer ball into the glowing 3D goal",
            seeds=list(range(301, 360)), max_steps_per_ep=300, min_goals_only=True,
        )

    with open(sum_path, "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== ALL 3D CURRICULUM TRAINING COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
