"""Stage-1 Command-Conditioned 3D Motor Cortex Trainer & Certifier (BattleBench Fluid 3D).

Trains a compact, zero-free-lunch 3D Motor Cortex (MOTOR_OBS_DIM=28 -> 24 -> n_motors + sensory skip)
for any 3D marine species via Batched NumPy Antithetic Centered-Rank Adam-ES:
  Input:  ego vel/angvel, world-up, external 4D command [fwd, yaw, pitch, effort],
          dual pacemaker clocks (1.6Hz, 2.4Hz), joint proprioception, wall tactile.
  Output: raw joint motor actions in [-1, 1] (ZERO hardcoded strokes!).

Also runs a standardized 5-Gate 3D Agility Certification Suite (Sprint, Left Yaw, Right Yaw,
Steep Climb, Steep Dive + Hydrodynamic Efficiency) AND tests a hierarchical 3D soccer striker
built on top of the certified Motor Cortex!
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import math
import time
import numpy as np

from env3d import (
    VecFluid3DEnv,
    OBS_DIM,
    MOTOR_OBS_DIM,
    MODE_AGILITY_3D,
    MODE_DRILL_3D,
    MODE_SWIM_3D,
    TANK_X,
    TANK_Y,
    TANK_Z,
    GOAL_HALF_Y,
    GOAL_HALF_Z,
    BALL_R,
    SPECIES_3D,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAINED_DIR = os.path.join(ROOT, "trained", "s1")
REPLAY_DIR = os.path.join(ROOT, "replays")
os.makedirs(TRAINED_DIR, exist_ok=True)
os.makedirs(REPLAY_DIR, exist_ok=True)

# Direct skip indices from MOTOR_OBS_DIM (28):
# [up(6,7,8), cmd(9,10,11,12), clocks(13,14,15,16)] -> 11 channels
MOTOR_SKIP_IDX = np.array([6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], dtype=np.int32)


def motor_layout(obs_dim: int, hidden: int, act_dim: int):
    specs = [
        ("w1", (obs_dim, hidden)),
        ("b1", (hidden,)),
        ("w2", (hidden, act_dim)),
        ("ws", (len(MOTOR_SKIP_IDX), act_dim)),
        ("b2", (act_dim,)),
    ]
    off = 0
    layout = {}
    for name, shape in specs:
        sz = int(np.prod(shape))
        layout[name] = (off, off + sz, shape)
        off += sz
    return off, layout


def init_motor_theta(obs_dim: int, hidden: int, act_dim: int, rng: np.random.Generator):
    dim, layout = motor_layout(obs_dim, hidden, act_dim)
    theta = np.zeros(dim, dtype=np.float32)

    def ortho(r, c, gain=1.0):
        a = rng.standard_normal((r, c))
        u, _, vt = np.linalg.svd(a, full_matrices=False)
        m = u if u.shape == (r, c) else vt
        return (m[:r, :c] * gain).astype(np.float32)

    w1 = ortho(obs_dim, hidden, 1.25)
    # Boost command + pacemaker salience at gen 0 (zero hardcoded gaits!)
    w1[9:17, :] *= 1.55
    w2 = ortho(hidden, act_dim, 0.45)
    ws = rng.standard_normal((len(MOTOR_SKIP_IDX), act_dim)).astype(np.float32) * 0.25
    ws[7:11, :] *= 2.4  # clock channels -> coherent gen-1 oscillations

    for name, arr in [("w1", w1), ("w2", w2), ("ws", ws)]:
        s0, s1, _ = layout[name]
        theta[s0:s1] = arr.ravel()
    return theta


def batch_motor_forward(mobs: np.ndarray, thetas: np.ndarray, layout: dict):
    P = mobs.shape[0]
    s0, s1, sh = layout["w1"]
    w1 = thetas[:, s0:s1].reshape(P, sh[0], sh[1])
    s0, s1, _ = layout["b1"]
    b1 = thetas[:, s0:s1]
    h = np.tanh(np.einsum("pd,pdh->ph", mobs, w1) + b1)

    s0, s1, sh = layout["w2"]
    w2 = thetas[:, s0:s1].reshape(P, sh[0], sh[1])
    s0, s1, shs = layout["ws"]
    ws = thetas[:, s0:s1].reshape(P, shs[0], shs[1])
    s0, s1, _ = layout["b2"]
    b2 = thetas[:, s0:s1]

    xs = mobs[:, MOTOR_SKIP_IDX]
    return np.tanh(np.einsum("ph,pha->pa", h, w2) + np.einsum("ps,psa->pa", xs, ws) + b2).astype(np.float32)


def single_motor_forward(mobs: np.ndarray, theta: np.ndarray, layout: dict):
    s0, s1, sh = layout["w1"]
    w1 = theta[s0:s1].reshape(sh)
    s0, s1, _ = layout["b1"]
    b1 = theta[s0:s1]
    h = np.tanh(mobs @ w1 + b1)

    s0, s1, sh = layout["w2"]
    w2 = theta[s0:s1].reshape(sh)
    s0, s1, shs = layout["ws"]
    ws = theta[s0:s1].reshape(shs)
    s0, s1, _ = layout["b2"]
    b2 = theta[s0:s1]

    xs = mobs[:, MOTOR_SKIP_IDX]
    return np.tanh(h @ w2 + xs @ ws + b2).astype(np.float32)


def centered_ranks(x: np.ndarray):
    ranks = np.empty(len(x), dtype=np.float32)
    ranks[np.argsort(x)] = np.arange(len(x), dtype=np.float32)
    return (ranks / (len(x) - 1) - 0.5).astype(np.float32)


def certify_3d_swimmer(species_id: str, theta: np.ndarray, layout: dict):
    """Standardized 5-Gate Open-Ocean 3D Agility Certification!
    Runs 5 isolated command probes simultaneously across 5 envs:
      env 0: Pure Level Sprint   cmd=[+1.0,  0.0,  0.0, 1.0]
      env 1: Left Yaw Turn       cmd=[+0.75,+1.0,  0.0, 1.0]
      env 2: Right Yaw Turn      cmd=[+0.75,-1.0,  0.0, 1.0]
      env 3: Steep Climb UP      cmd=[+0.85, 0.0, +1.0, 1.0]
      env 4: Steep Dive DOWN     cmd=[+0.85, 0.0, -1.0, 1.0]
    """
    env = VecFluid3DEnv(species_id, n_envs=5, mode=MODE_AGILITY_3D)
    env.reset_all(MODE_AGILITY_3D, seed_base=5050)
    cmds = np.array([
        [1.00,  0.0,  0.0, 1.0],
        [0.75,  1.0,  0.0, 1.0],
        [0.75, -1.0,  0.0, 1.0],
        [0.85,  0.0,  1.0, 1.0],
        [0.85,  0.0, -1.0, 1.0],
    ], dtype=np.float32)
    env.set_cmds(cmds)

    vx_sprint, wy_left, wy_right, vy_climb, vy_dive = [], [], [], [], []
    y_start_climb = env.stats()[3, 4]
    y_start_dive = env.stats()[4, 4]

    for step in range(100):  # 5.0 seconds per probe
        mobs = env.motor_obs()
        acts = single_motor_forward(mobs, theta, layout)
        env.step_all(acts)
        if step >= 30:  # Steady-state window (1.5s .. 5.0s)
            m = env.motor_obs()
            vx_sprint.append(float(m[0, 0] * 160.0))
            wy_left.append(float(m[1, 4] * 6.0))
            wy_right.append(float(-m[2, 4] * 6.0))
            st = env.stats()
            if step == 30:
                y_start_climb = float(st[3, 4])
                y_start_dive = float(st[4, 4])

    st_end = env.stats()
    en = env.energy()
    dt_ss = 70 * 0.05  # 3.5s steady state
    climb_rate = float((st_end[3, 4] - y_start_climb) / dt_ss)
    dive_rate = float((y_start_dive - st_end[4, 4]) / dt_ss)
    sprint_spd = float(np.mean(vx_sprint))
    left_yaw = float(np.mean(wy_left))
    right_yaw = float(np.mean(wy_right))
    eff = float((sprint_spd * 5.0) / max(float(en[0]), 1.0))  # px traveled per unit energy
    env.close()

    gates = {
        "sprint": sprint_spd >= 75.0,
        "left_yaw": left_yaw >= 0.70,
        "right_yaw": right_yaw >= 0.70,
        "climb": climb_rate >= 30.0,
        "dive": dive_rate >= 30.0,
    }
    return {
        "sprint_px_s": round(sprint_spd, 1),
        "left_yaw_rad_s": round(left_yaw, 2),
        "right_yaw_rad_s": round(right_yaw, 2),
        "climb_px_s": round(climb_rate, 1),
        "dive_px_s": round(dive_rate, 1),
        "efficiency_px_per_E": round(eff, 3),
        "gates_passed": int(sum(gates.values())),
        "gates_total": len(gates),
        "gates": gates,
    }


def compute_tactical_3d_cmd(obs: np.ndarray):
    """Clean, general-purpose 3D tactical steering controller sitting ABOVE any certified Stage-1 Motor Cortex.
    Uses ONLY ego sensors from obs (42D) to test whether the certified Stage-1 Motor Cortex unlocks
    instant high-percentage 3D soccer goal-scoring!
      obs[12..15]: unit dir to ball/target in ego frame (+X fwd, +Y up, +Z right)
      obs[15]:     distance to ball / 450
      obs[19..22]: unit dir to enemy 3D goal in ego frame
      obs[23..26]: unit dir to 14px-behind-ball attack point in ego frame
    """
    N = obs.shape[0]
    cmds = np.zeros((N, 4), dtype=np.float32)
    for i in range(N):
        # Aim toward 14px-behind-ball attack point when lining up, or directly through ball when aligned!
        bx, by, bz = float(obs[i, 12]), float(obs[i, 13]), float(obs[i, 14])
        ax, ay, az = float(obs[i, 23]), float(obs[i, 24]), float(obs[i, 25])
        gx, gy, gz = float(obs[i, 19]), float(obs[i, 20]), float(obs[i, 21])
        bd = float(obs[i, 15]) * 450.0

        # Blend attack-lineup point with direct ball strike when close & facing goal
        if bd < 95.0 and gx > 0.35 and bx > 0.45:
            tx, ty, tz = bx, by, bz
        else:
            tx, ty, tz = ax, ay, az

        # Right-handed frame: +Y is UP, +Z is RIGHT -> rotating +yaw around +Y turns nose toward -Z (LEFT)!
        # So if target is to the LEFT (tz < 0), we want +yaw! If target is to the RIGHT (tz > 0), we want -yaw!
        yaw_err = math.atan2(-tz, max(tx, 0.05))
        if tx < 0.0:
            yaw_err = math.copysign(math.pi * 0.85, -tz if abs(tz) > 1e-4 else 1.0)
        # Pitch: +Y is UP -> if ty > 0, climb (+pitch)!
        pit_err = math.atan2(ty, max(math.hypot(tx, tz), 0.1))

        yaw_cmd = max(-1.0, min(1.0, yaw_err * 1.45))
        pit_cmd = max(-1.0, min(1.0, pit_err * 1.65))
        # Full sprint when roughly facing target, brisk turning throttle when sharply off-axis
        fwd_cmd = 1.0 if tx > 0.35 else 0.72
        cmds[i] = [fwd_cmd, yaw_cmd, pit_cmd, 1.0]
    return cmds


def eval_hierarchical_drill(species_id: str, theta: np.ndarray, layout: dict, n_eps: int = 24, seed_base: int = 77777):
    """Evaluate 1v0 3D Soccer Goal-Scoring using the certified Stage-1 Motor Cortex + clean 3D tactical steering."""
    env = VecFluid3DEnv(species_id, n_envs=n_eps, mode=MODE_DRILL_3D)
    obs = env.reset_all(MODE_DRILL_3D, seed_base=seed_base)
    active = np.ones(n_eps, dtype=bool)
    ep_scores = np.zeros(n_eps, dtype=np.int32)
    ep_spd = np.zeros(n_eps, dtype=np.float64)
    ep_steps = np.zeros(n_eps, dtype=np.int32)

    for _ in range(360):
        if not active.any():
            break
        cmds = compute_tactical_3d_cmd(obs)
        env.set_cmds(cmds)
        mobs = env.motor_obs()
        acts = single_motor_forward(mobs, theta, layout)
        obs, _, done = env.step_all(acts)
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
    }


def record_hier_replay(species_id: str, theta: np.ndarray, layout: dict, mode: int, out_path: str, title: str, subtitle: str, seeds: list[int], min_goals_only: bool = False):
    env = VecFluid3DEnv(species_id, n_envs=1, mode=mode)
    episodes = []
    for sd in seeds:
        obs = env.reset_all(mode, seed_base=sd)
        frames = []
        scored = 0
        tgts = 0
        for step in range(320):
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
            cmds = compute_tactical_3d_cmd(obs)
            env.set_cmds(cmds)
            acts = single_motor_forward(env.motor_obs(), theta, layout)
            obs, _, done = env.step_all(acts)
            if done[0] != 0:
                rs2 = env.render_state(0)
                st2 = env.stats()[0]
                scored = int(st2[0])
                tgts = int(st2[1])
                hold = 22 if scored > 0 else 4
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
        episodes.append({"seed": sd, "scored": scored, "targets": tgts, "frames": frames})
        if min_goals_only and len(episodes) >= 3:
            break
    if min_goals_only and len(episodes) == 0:
        env.close()
        return record_hier_replay(species_id, theta, layout, mode, out_path, title, subtitle, seeds[:2], False)
    env.close()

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
        "parts": [p["meta"] for p in env.spec["parts"]],
        "has_ball": mode == MODE_DRILL_3D,
        "episodes": episodes,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f)
    print(f"  Recorded replay -> {out_path} ({len(episodes)} eps, {sum(len(e['frames']) for e in episodes)} frames)", flush=True)


def train_s1_species(species_id: str, gens: int = 55, pop: int = 64, hidden: int = 24, seed: int = 42):
    half = pop // 2
    rng = np.random.default_rng(seed)
    env = VecFluid3DEnv(species_id, n_envs=pop, mode=MODE_AGILITY_3D)
    dim, layout = motor_layout(MOTOR_OBS_DIM, hidden, env.n_motors)
    theta = init_motor_theta(MOTOR_OBS_DIM, hidden, env.n_motors, rng)

    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    beta1, beta2, adam_eps = 0.9, 0.999, 1e-8
    sigma0, lr0 = 0.13, 0.052

    print(f"\n=== Stage-1 3D Motor Cortex ES: {species_id} | motors={env.n_motors} | dim={dim} | pop={pop} | gens={gens} ===", flush=True)
    best_score = -1e9
    best_theta = theta.copy()
    best_cert = None
    t0 = time.time()
    total_steps = 0

    for g in range(1, gens + 1):
        frac = 1.0 - (g - 1) / max(gens, 1)
        sigma = sigma0 * (0.35 + 0.65 * frac)
        lr = lr0 * (0.18 + 0.82 * frac)

        eps_half = rng.standard_normal((half, dim)).astype(np.float32)
        eps = np.concatenate([eps_half, -eps_half], axis=0)
        thetas = theta[None, :] + sigma * eps

        # 2 balanced symmetric trials per gen: even seed (+yaw/+climb first), odd seed (-yaw/-dive first)!
        fit = np.zeros(pop, dtype=np.float32)
        for tr in range(2):
            tr_seed = int((seed * 10000 + g * 100) * 2 + tr)
            for ei in range(pop):
                env.reset_one(ei, MODE_AGILITY_3D, tr_seed)
            for _ in range(320):  # full 16s 5-phase agility test!
                mobs = env.motor_obs()
                acts = batch_motor_forward(mobs, thetas, layout)
                _, rew, _ = env.step_all(acts)
                fit += rew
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
            cert = certify_3d_swimmer(species_id, theta, layout)
            el = time.time() - t0
            sps = total_steps / max(el, 1e-3)
            # Softmin-style balanced certification score across all 5 agility axes!
            score = (
                min(cert["sprint_px_s"], 150.0) * 0.9
                + min(cert["left_yaw_rad_s"], 2.2) * 38.0
                + min(cert["right_yaw_rad_s"], 2.2) * 38.0
                + min(cert["climb_px_s"], 90.0) * 1.15
                + min(cert["dive_px_s"], 90.0) * 1.15
                + cert["gates_passed"] * 25.0
            )
            star = ""
            if score > best_score:
                best_score = score
                best_theta = theta.copy()
                best_cert = cert
                star = " *BEST*"
            print(
                f"  [g={g:2d}/{gens}] {el:5.1f}s ({sps:6,.0f} st/s) | "
                f"spd={cert['sprint_px_s']:5.1f} | yaw=({cert['left_yaw_rad_s']:+.2f}/{cert['right_yaw_rad_s']:+.2f}) | "
                f"climb/dive=({cert['climb_px_s']:+5.1f}/{cert['dive_px_s']:+5.1f}) | "
                f"gates={cert['gates_passed']}/5{star}",
                flush=True,
            )

    env.close()
    drill_ev = eval_hierarchical_drill(species_id, best_theta, layout, n_eps=24, seed_base=77777)
    print(f"  CERTIFIED {species_id}: {best_cert}", flush=True)
    print(f"  HIERARCHICAL 1v0 3D SOCCER (24 unseen seeds): {drill_ev}", flush=True)

    ckpt_path = os.path.join(TRAINED_DIR, f"{species_id}_s1_3d.json")
    with open(ckpt_path, "w") as f:
        json.dump({
            "species_id": species_id,
            "motor_obs_dim": MOTOR_OBS_DIM,
            "hidden": hidden,
            "act_dim": env.n_motors,
            "theta": [round(float(x), 5) for x in best_theta],
            "cert": best_cert,
            "hier_drill": drill_ev,
        }, f)
    print(f"  Saved Stage-1 Motor Cortex -> {ckpt_path}", flush=True)

    # Record crisp hierarchical 3D soccer goal-scoring replay!
    record_hier_replay(
        species_id, best_theta, layout, MODE_DRILL_3D,
        os.path.join(REPLAY_DIR, f"{species_id}_hier_drill3d.json"),
        title=f"{env.spec['name']} — Certified 3D Striker",
        subtitle=f"{env.spec['subtitle']} · {drill_ev['goals']}/{drill_ev['n_eps']} goals ({int(drill_ev['goal_rate']*100)}%)",
        seeds=list(range(401, 460)), min_goals_only=True,
    )
    return best_cert, drill_ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", nargs="+", default=["mako3d", "manta3d", "dolphin3d", "plesio3d"])
    ap.add_argument("--gens", type=int, default=55)
    ap.add_argument("--pop", type=int, default=64)
    args = ap.parse_args()

    sum_path = os.path.join(TRAINED_DIR, "summary_s1_3d.json")
    summary = {}
    if os.path.exists(sum_path):
        with open(sum_path) as f:
            summary = json.load(f)

    for idx, sp in enumerate(args.species):
        cert, drill = train_s1_species(sp, gens=args.gens, pop=args.pop, seed=101 + idx * 37)
        summary[sp] = {"cert": cert, "hier_drill": drill}
        with open(sum_path, "w") as f:
            json.dump(summary, f, indent=2)

    print("\n=== STAGE-1 3D CERTIFICATION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
