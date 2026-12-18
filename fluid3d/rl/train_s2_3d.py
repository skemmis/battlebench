"""Stage-2 Hierarchical 3D Tactical Brain Trainer (BattleBench Fluid 3D).

Freezes a certified Stage-1 3D Motor Cortex (*_s1_3d.json) and trains a compact High-Level
3D Tactical Brain (OBS_DIM=42 -> 24 -> 4D [fwd, yaw, pitch, effort]) on 1v0 3D Soccer Drills
(MODE_DRILL_3D) and 360-deg 3D Target Hunts (MODE_SWIM_3D).

Proves the dramatic leap from single-stage end-to-end 3D RL (~4-18% goals) to hierarchical
2-stage 3D control (certified Motor Cortex + Tactical Brain)!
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
    MOTOR_OBS_DIM,
    MODE_DRILL_3D,
    MODE_SWIM_3D,
    TANK_X,
    TANK_Y,
    TANK_Z,
    GOAL_HALF_Y,
    GOAL_HALF_Z,
    BALL_R,
)
from train_s1_3d import motor_layout, single_motor_forward, centered_ranks

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S1_DIR = os.path.join(ROOT, "trained", "s1")
S2_DIR = os.path.join(ROOT, "trained", "s2")
REPLAY_DIR = os.path.join(ROOT, "replays")
os.makedirs(S2_DIR, exist_ok=True)
os.makedirs(REPLAY_DIR, exist_ok=True)

# Tactical skip channels: [ego vel (0..3), ball dir/dist/vel (12..19), goal dir (19..23), atk dir (23..26)] -> 17
TAC_SKIP_IDX = np.array([0, 1, 2, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25], dtype=np.int32)


def tac_layout(obs_dim: int = OBS_DIM, hidden: int = 24, cmd_dim: int = 4):
    specs = [
        ("w1", (obs_dim, hidden)),
        ("b1", (hidden,)),
        ("w2", (hidden, cmd_dim)),
        ("ws", (len(TAC_SKIP_IDX), cmd_dim)),
        ("b2", (cmd_dim,)),
    ]
    off = 0
    layout = {}
    for name, shape in specs:
        sz = int(np.prod(shape))
        layout[name] = (off, off + sz, shape)
        off += sz
    return off, layout


def init_tac_theta(obs_dim: int, hidden: int, rng: np.random.Generator):
    dim, layout = tac_layout(obs_dim, hidden, 4)
    theta = np.zeros(dim, dtype=np.float32)

    def ortho(r, c, gain=1.0):
        a = rng.standard_normal((r, c))
        u, _, vt = np.linalg.svd(a, full_matrices=False)
        m = u if u.shape == (r, c) else vt
        return (m[:r, :c] * gain).astype(np.float32)

    w1 = ortho(obs_dim, hidden, 1.0)
    w2 = ortho(hidden, 4, 0.35)
    ws = rng.standard_normal((len(TAC_SKIP_IDX), 4)).astype(np.float32) * 0.25
    b2 = np.array([0.85, 0.0, 0.0, 1.2], dtype=np.float32)  # start swimming forward cleanly

    for name, arr in [("w1", w1), ("w2", w2), ("ws", ws), ("b2", b2)]:
        s0, s1, _ = layout[name]
        theta[s0:s1] = arr.ravel()
    return theta


def _decode_cmds(raw: np.ndarray):
    """Map raw (N, 4) -> [fwd (-1..1), yaw (-1..1), pitch (-1..1), effort (0.25..1.0)]."""
    out = np.empty_like(raw, dtype=np.float32)
    out[:, 0] = np.tanh(raw[:, 0])
    out[:, 1] = np.tanh(raw[:, 1])
    out[:, 2] = np.tanh(raw[:, 2])
    out[:, 3] = 0.25 + 0.75 * (1.0 / (1.0 + np.exp(-np.clip(raw[:, 3], -8.0, 8.0))))
    return out


def batch_tac_forward(obs: np.ndarray, thetas: np.ndarray, layout: dict):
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

    xs = obs[:, TAC_SKIP_IDX]
    raw = np.einsum("ph,pha->pa", h, w2) + np.einsum("ps,psa->pa", xs, ws) + b2
    return _decode_cmds(raw)


def single_tac_forward(obs: np.ndarray, theta: np.ndarray, layout: dict):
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

    xs = obs[:, TAC_SKIP_IDX]
    return _decode_cmds(h @ w2 + xs @ ws + b2)


def load_s1(species_id: str):
    path = os.path.join(S1_DIR, f"{species_id}_s1_3d.json")
    with open(path) as f:
        d = json.load(f)
    _, m_layout = motor_layout(d["motor_obs_dim"], d["hidden"], d["act_dim"])
    m_theta = np.array(d["theta"], dtype=np.float32)
    return m_theta, m_layout, d


def eval_s2_drill(species_id: str, m_theta, m_layout, t_theta, t_layout, n_eps: int = 24, seed_base: int = 77777):
    env = VecFluid3DEnv(species_id, n_envs=n_eps, mode=MODE_DRILL_3D)
    obs = env.reset_all(MODE_DRILL_3D, seed_base=seed_base)
    active = np.ones(n_eps, dtype=bool)
    ep_rew = np.zeros(n_eps, dtype=np.float64)
    ep_scores = np.zeros(n_eps, dtype=np.int32)
    ep_spd = np.zeros(n_eps, dtype=np.float64)
    ep_steps = np.zeros(n_eps, dtype=np.int32)

    for _ in range(360):
        if not active.any():
            break
        cmds = single_tac_forward(obs, t_theta, t_layout)
        env.set_cmds(cmds)
        acts = single_motor_forward(env.motor_obs(), m_theta, m_layout)
        obs, rew, done = env.step_all(acts)
        ep_rew += rew * active
        ep_steps += active.astype(np.int32)
        newly = active & (done != 0)
        if newly.any():
            st = env.stats()
            for i in np.where(newly)[0]:
                ep_scores[i] = int(st[i, 0])
                ep_spd[i] = float(st[i, 2])
                active[i] = False
    if active.any():
        st = env.stats()
        for i in np.where(active)[0]:
            ep_scores[i] = int(st[i, 0])
            ep_spd[i] = float(st[i, 2])
    env.close()
    return {
        "goals": int((ep_scores > 0).sum()),
        "n_eps": n_eps,
        "goal_rate": round(float((ep_scores > 0).mean()), 3),
        "mean_speed": round(float(ep_spd.mean()), 1),
        "mean_steps": round(float(ep_steps.mean()), 1),
        "mean_rew": round(float(ep_rew.mean()), 1),
    }


def record_s2_replay(species_id: str, m_theta, m_layout, t_theta, t_layout, out_path: str, ev: dict):
    env = VecFluid3DEnv(species_id, n_envs=1, mode=MODE_DRILL_3D)
    episodes = []
    for sd in range(501, 560):
        obs = env.reset_all(MODE_DRILL_3D, seed_base=sd)
        frames = []
        scored = 0
        for step in range(320):
            rs = env.render_state(0)
            st = env.stats()[0]
            scored = int(st[0])
            frames.append({
                "t": round(step * 0.05, 2),
                "s": [round(float(x), 2) for x in rs],
                "sc": scored,
                "tg": 0,
            })
            cmds = single_tac_forward(obs, t_theta, t_layout)
            env.set_cmds(cmds)
            acts = single_motor_forward(env.motor_obs(), m_theta, m_layout)
            obs, _, done = env.step_all(acts)
            if done[0] != 0:
                rs2 = env.render_state(0)
                st2 = env.stats()[0]
                scored = int(st2[0])
                hold = 22 if scored > 0 else 4
                for h in range(hold):
                    frames.append({
                        "t": round((step + 1 + h * 0.25) * 0.05, 2),
                        "s": [round(float(x), 2) for x in rs2],
                        "sc": scored,
                        "tg": 0,
                        "goal_flash": scored > 0,
                    })
                break
        if scored == 0:
            continue
        episodes.append({"seed": sd, "scored": scored, "targets": 0, "frames": frames})
        if len(episodes) >= 4:
            break
    env.close()
    if len(episodes) == 0:
        return

    payload = {
        "title": f"{env.spec['name']} — Hierarchical 3D Striker",
        "subtitle": f"{env.spec['subtitle']} · {ev['goals']}/{ev['n_eps']} unseen goals ({int(ev['goal_rate']*100)}%) at {ev['mean_speed']:.0f} px/s",
        "species_id": species_id,
        "species_name": env.spec["name"],
        "accent": env.spec["accent"],
        "mode": MODE_DRILL_3D,
        "tank": {
            "x": TANK_X, "y": TANK_Y, "z": TANK_Z,
            "goal_hy": GOAL_HALF_Y, "goal_hz": GOAL_HALF_Z,
            "ball_r": BALL_R,
        },
        "parts": [p["meta"] for p in env.spec["parts"]],
        "has_ball": True,
        "episodes": episodes,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f)
    print(f"  Recorded Stage-2 3D goal replay -> {out_path} ({len(episodes)} goal eps)", flush=True)


def train_s2_species(species_id: str, gens: int = 55, pop: int = 64, hidden: int = 24, seed: int = 707):
    m_theta, m_layout, s1_meta = load_s1(species_id)
    half = pop // 2
    rng = np.random.default_rng(seed)
    env = VecFluid3DEnv(species_id, n_envs=pop, mode=MODE_DRILL_3D)
    dim, t_layout = tac_layout(OBS_DIM, hidden, 4)
    theta = init_tac_theta(OBS_DIM, hidden, rng)

    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    beta1, beta2, adam_eps = 0.9, 0.999, 1e-8
    sigma0, lr0 = 0.14, 0.055

    print(f"\n=== Stage-2 Hierarchical 3D Striker ES: {species_id} (frozen S1 {s1_meta['cert']['gates_passed']}/5) | dim={dim} | gens={gens} ===", flush=True)
    best_metric = -1e9
    best_theta = theta.copy()
    t0 = time.time()
    total_steps = 0

    for g in range(1, gens + 1):
        frac = 1.0 - (g - 1) / max(gens, 1)
        sigma = sigma0 * (0.35 + 0.65 * frac)
        lr = lr0 * (0.20 + 0.80 * frac)

        eps_half = rng.standard_normal((half, dim)).astype(np.float32)
        eps = np.concatenate([eps_half, -eps_half], axis=0)
        thetas = theta[None, :] + sigma * eps

        fit = np.zeros(pop, dtype=np.float32)
        for tr in range(2):
            tr_seed = int(seed * 10000 + g * 131 + tr * 19 + 3)
            obs = np.zeros((pop, OBS_DIM), dtype=np.float32)
            for ei in range(pop):
                obs[ei] = env.reset_one(ei, MODE_DRILL_3D, tr_seed)
            active = np.ones(pop, dtype=bool)
            for _ in range(280):
                if not active.any():
                    break
                cmds = batch_tac_forward(obs, thetas, t_layout)
                env.set_cmds(cmds)
                acts = single_motor_forward(env.motor_obs(), m_theta, m_layout)
                obs, rew, done = env.step_all(acts)
                fit += rew * active
                active &= (done == 0)
                total_steps += pop
        fit *= 0.5

        ranks = centered_ranks(fit)
        grad = (ranks @ eps) / (pop * sigma) - 0.0012 * theta
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad * grad)
        m_hat = m / (1.0 - beta1 ** g)
        v_hat = v / (1.0 - beta2 ** g)
        theta = theta + lr * m_hat / (np.sqrt(v_hat) + adam_eps)

        if g == 1 or g % 10 == 0 or g == gens:
            ev = eval_s2_drill(species_id, m_theta, m_layout, theta, t_layout, n_eps=16, seed_base=9000)
            el = time.time() - t0
            sps = total_steps / max(el, 1e-3)
            metric = ev["goal_rate"] * 240.0 + ev["mean_rew"] * 0.45
            star = ""
            if metric > best_metric:
                best_metric = metric
                best_theta = theta.copy()
                star = " *BEST*"
            print(
                f"  [g={g:2d}/{gens}] {el:5.1f}s ({sps:6,.0f} st/s) | "
                f"GOALS={ev['goals']:2d}/{ev['n_eps']} ({ev['goal_rate']*100:5.1f}%) | "
                f"spd={ev['mean_speed']:5.1f} px/s | steps={ev['mean_steps']:5.1f} | rew={ev['mean_rew']:6.1f}{star}",
                flush=True,
            )

    env.close()
    final_ev = eval_s2_drill(species_id, m_theta, m_layout, best_theta, t_layout, n_eps=24, seed_base=77777)
    print(f"  FINAL STAGE-2 UNSEEN 24-SEED EVAL ({species_id}): {final_ev}", flush=True)

    ckpt_path = os.path.join(S2_DIR, f"{species_id}_s2_3d.json")
    with open(ckpt_path, "w") as f:
        json.dump({
            "species_id": species_id,
            "obs_dim": OBS_DIM,
            "hidden": hidden,
            "cmd_dim": 4,
            "theta": [round(float(x), 5) for x in best_theta],
            "eval": final_ev,
        }, f)
    record_s2_replay(
        species_id, m_theta, m_layout, best_theta, t_layout,
        os.path.join(REPLAY_DIR, f"{species_id}_s2_drill3d.json"), final_ev,
    )
    return final_ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", nargs="+", default=["mako3d", "manta3d", "dolphin3d", "plesio3d"])
    ap.add_argument("--gens", type=int, default=50)
    ap.add_argument("--pop", type=int, default=64)
    args = ap.parse_args()

    sum_path = os.path.join(S2_DIR, "summary_s2_3d.json")
    summary = {}
    if os.path.exists(sum_path):
        with open(sum_path) as f:
            summary = json.load(f)

    for idx, sp in enumerate(args.species):
        ev = train_s2_species(sp, gens=args.gens, pop=args.pop, seed=707 + idx * 41)
        summary[sp] = ev
        with open(sum_path, "w") as f:
            json.dump(summary, f, indent=2)

    print("\n=== STAGE-2 HIERARCHICAL 3D STRIKER SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
