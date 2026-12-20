"""Python FFI wrapper & 2v2 3D Match Runner for BattleBench Fluid 3D Team (core3d_team).

Runs 4 full articulated 3D marine creatures simultaneously (2 Blue vs 2 Red) with:
  - Full 3D creature-vs-creature & creature-vs-3D-soccer-ball physics
  - 6 floating 3D Nutrient Boost Pods + real mechanical energy burn + limp-home torque floor
  - 2-channel bioluminescent light signaling per creature
  - Strict Draws-as-Loss match outcomes
"""
import ctypes
import json
import math
import os
import numpy as np

from env3d import CPart3D, SPECIES_3D, MOTOR_OBS_DIM
from train_s1_3d import motor_layout, single_motor_forward

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEAM_LIB_PATH = os.path.join(ROOT, "core3d_team", "target", "release", "libbb_fluid_3d_team.so")
S1_DIR = os.path.join(ROOT, "trained", "s1")
REPLAY_DIR = os.path.join(ROOT, "replays")

N_AGENTS = 4
N_PODS = 6
MAX_MOTORS_PER = 12
TEAM_OBS_DIM = 72
SCENARIO_2V2_STD = 0
SCENARIO_1V0_EASY = 1
SCENARIO_1V0_HARD = 2
SCENARIO_1V1_DUEL = 3
SCENARIO_2V2_CORNER = 4
SCENARIO_2V2_SAVE = 5
SCENARIO_2V2_LOW_E = 6
TANK_X = 960.0
TANK_Y = 420.0
TANK_Z = 560.0
GOAL_HALF_Y = 130.0
GOAL_HALF_Z = 165.0
BALL_R = 23.0

_TLIB = None


def get_team_lib():
    global _TLIB
    if _TLIB is None:
        lib = ctypes.CDLL(TEAM_LIB_PATH)
        lib.t3d_create.argtypes = [
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(CPart3D),
        ]
        lib.t3d_create.restype = ctypes.c_void_p
        lib.t3d_destroy.argtypes = [ctypes.c_void_p]
        lib.t3d_reset_all.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_float)]
        lib.t3d_reset_one.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint64, ctypes.POINTER(ctypes.c_float)]
        lib.t3d_stagger_clocks.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
        lib.t3d_set_shaping_weight.argtypes = [ctypes.c_void_p, ctypes.c_float]
        lib.t3d_set_scenario.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
        lib.t3d_set_cmds_lights.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.t3d_motor_obs_all.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
        lib.t3d_step_all.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.t3d_render_state.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_float)]
        lib.t3d_render_state.restype = ctypes.c_int32
        lib.t3d_match_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
        _TLIB = lib
    return _TLIB


class VecTeam3DEnv:
    def __init__(self, roster_ids: list[str], n_envs: int = 8, max_t: float = 45.0):
        assert len(roster_ids) == N_AGENTS
        self.roster_ids = list(roster_ids)
        self.specs = [SPECIES_3D[sp]() for sp in roster_ids]
        self.n_envs = int(n_envs)
        self.max_t = float(max_t)
        self.lib = get_team_lib()

        counts = [len(sp["parts"]) for sp in self.specs]
        flat = [p["c"] for sp in self.specs for p in sp["parts"]]
        c_counts = (ctypes.c_int32 * N_AGENTS)(*counts)
        c_flat = (CPart3D * len(flat))(*flat)
        self._keep = (c_counts, c_flat)
        self.part_counts = counts
        self.total_bodies = sum(counts) + 1  # +1 for 3D soccer ball
        self.ptr = self.lib.t3d_create(self.n_envs, ctypes.c_float(self.max_t), c_counts, c_flat)

        self.obs_buf = np.zeros((self.n_envs, N_AGENTS, TEAM_OBS_DIM), dtype=np.float32)
        self.one_obs_buf = np.zeros((N_AGENTS, TEAM_OBS_DIM), dtype=np.float32)
        self.mobs_buf = np.zeros((self.n_envs, N_AGENTS, MOTOR_OBS_DIM), dtype=np.float32)
        self.rew_buf = np.zeros((self.n_envs, N_AGENTS), dtype=np.float32)
        self.done_buf = np.zeros((self.n_envs,), dtype=np.int32)
        self.stats_buf = np.zeros((self.n_envs, 6), dtype=np.float32)
        self.render_cap = self.total_bodies * 7 + N_PODS * 4 + N_AGENTS * 3 + 4
        self.render_buf = np.zeros((self.render_cap,), dtype=np.float32)

    def close(self):
        if getattr(self, "ptr", None):
            self.lib.t3d_destroy(self.ptr)
            self.ptr = None

    def __del__(self):
        self.close()

    def set_shaping_weight(self, w: float):
        self.lib.t3d_set_shaping_weight(self.ptr, ctypes.c_float(float(w)))

    def set_scenario(self, scenario: int, env_i: int = -1):
        self.lib.t3d_set_scenario(self.ptr, ctypes.c_int32(int(env_i)), ctypes.c_int32(int(scenario)))

    def set_scenarios(self, scenarios: list[int]):
        for i, sc in enumerate(scenarios):
            self.set_scenario(sc, env_i=i)

    def reset_all(self, seed_base: int = 1):
        self.lib.t3d_reset_all(
            self.ptr, ctypes.c_uint64(seed_base),
            self.obs_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return self.obs_buf.copy()

    def reset_one(self, env_i: int, seed: int):
        self.lib.t3d_reset_one(
            self.ptr, ctypes.c_int32(int(env_i)), ctypes.c_uint64(int(seed)),
            self.one_obs_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return self.one_obs_buf.copy()

    def stagger_clocks(self):
        self.lib.t3d_stagger_clocks(
            self.ptr,
            self.obs_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return self.obs_buf.copy()

    def set_cmds_lights(self, cmds: np.ndarray, lights: np.ndarray):
        c = np.ascontiguousarray(cmds, dtype=np.float32)
        l = np.ascontiguousarray(lights, dtype=np.float32)
        assert c.shape == (self.n_envs, N_AGENTS, 4)
        assert l.shape == (self.n_envs, N_AGENTS, 2)
        self.lib.t3d_set_cmds_lights(
            self.ptr,
            c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            l.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )

    def motor_obs(self):
        self.lib.t3d_motor_obs_all(
            self.ptr,
            self.mobs_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return self.mobs_buf

    def step_all(self, motor_acts: np.ndarray):
        a = np.ascontiguousarray(motor_acts, dtype=np.float32)
        assert a.shape == (self.n_envs, N_AGENTS, MAX_MOTORS_PER)
        self.lib.t3d_step_all(
            self.ptr,
            a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.obs_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.rew_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.done_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return self.obs_buf, self.rew_buf, self.done_buf

    def match_stats(self):
        self.lib.t3d_match_stats(self.ptr, self.stats_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        return self.stats_buf.copy()

    def render_state(self, env_i: int = 0):
        n = int(self.lib.t3d_render_state(
            self.ptr, int(env_i),
            self.render_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ))
        return self.render_buf[:n].copy()


def load_s1_bank(roster_ids: list[str]):
    bank = []
    for sp in roster_ids:
        p = os.path.join(S1_DIR, f"{sp}_s1_3d.json")
        with open(p) as f:
            d = json.load(f)
        _, layout = motor_layout(d["motor_obs_dim"], d["hidden"], d["act_dim"])
        theta = np.array(d["theta"], dtype=np.float32)
        bank.append((theta, layout, d["act_dim"]))
    return bank


def scripted_2v2_3d_cmds(obs: np.ndarray, turn_mem: np.ndarray):
    """Smart, boost-aware, role-splitting 2v2 3D tactical controller (1st-man striker / 2nd-man support + pod-recharge).
    Uses ONLY canonical 68D ego sensors — serves as our Milestone-2 2v2 opponent & benchmark anchor!"""
    E, A, _ = obs.shape
    cmds = np.zeros((E, A, 4), dtype=np.float32)
    lights = np.zeros((E, A, 2), dtype=np.float32)

    for e in range(E):
        for a in range(A):
            o = obs[e, a]
            energy = float(o[13])
            bd = float(o[18]) * 500.0
            bx, by, bz = float(o[15]), float(o[16]), float(o[17])
            ax, ay, az = float(o[22]), float(o[23]), float(o[24])
            gx = float(o[25])
            ogx, ogy, ogz = float(o[29]), float(o[30]), float(o[31])
            mx, my, mz = float(o[33]), float(o[34]), float(o[35])
            md = float(o[36]) * 600.0
            pod_x, pod_y, pod_z = float(o[59]), float(o[60]), float(o[61])
            pod_d = float(o[62]) * 600.0
            pod_active = float(o[63]) > 0.5

            # Estimate teammate's distance to ball in our ego frame to split 1st-man vs 2nd-man!
            pb_x, pb_y, pb_z = bx * bd, by * bd, bz * bd
            pm_x, pm_y, pm_z = mx * md, my * md, mz * md
            mate_bd = math.sqrt((pb_x - pm_x) ** 2 + (pb_y - pm_y) ** 2 + (pb_z - pm_z) ** 2)
            is_second_man = (bd > mate_bd + 55.0) and (bd > 130.0)

            # Role & boost decision:
            go_pod = pod_active and (
                energy < 0.34
                or (is_second_man and energy < 0.70 and pod_d < 260.0)
                or (energy < 0.55 and pod_d < 170.0 and bd > 190.0)
            )
            if go_pod:
                tx, ty, tz = pod_x, pod_y, pod_z
                lights[e, a] = [-0.9, 0.9]  # Recharge beacon
            elif is_second_man:
                # 2nd-man support: hold a balanced midpoint between ball and own goal (prevents double-commit!)
                tx = 0.60 * bx + 0.40 * ogx
                ty = 0.60 * by + 0.40 * ogy
                tz = 0.60 * bz + 0.40 * ogz
                nrm = math.sqrt(tx * tx + ty * ty + tz * tz) + 1e-6
                tx, ty, tz = tx / nrm, ty / nrm, tz / nrm
                lights[e, a] = [-0.4, 0.5]  # Support/backpost signal
            elif bd < 95.0 and gx > 0.25 and bx > 0.35:
                # Close & aligned with opponent goal -> strike straight THROUGH the 3D ball!
                tx, ty, tz = bx, by, bz
                lights[e, a] = [1.0, 0.4]   # Strike call
            else:
                # Approach the 14px-behind-ball attack point
                tx, ty, tz = ax, ay, az
                lights[e, a] = [0.6 if bd < 220.0 else -0.1, -0.3]

            # Hysteresis on 180-deg behind-target turns so creatures commit cleanly without jitter!
            if tx < -0.15:
                if abs(turn_mem[e, a]) < 0.5:
                    turn_mem[e, a] = 1.0 if tz <= 0.0 else -1.0
                yaw_cmd = float(turn_mem[e, a])
                fwd_cmd = 0.78
            else:
                turn_mem[e, a] = 0.0
                yaw_err = math.atan2(-tz, max(tx, 0.08))
                yaw_cmd = max(-1.0, min(1.0, yaw_err * 1.45))
                fwd_cmd = 1.0 if tx > 0.35 else 0.78

            pit_err = math.atan2(ty, max(math.hypot(tx, tz), 0.1))
            pit_cmd = max(-1.0, min(1.0, pit_err * 1.65))
            eff_cmd = 0.85 if is_second_man and not go_pod else 1.0
            cmds[e, a] = [fwd_cmd, yaw_cmd, pit_cmd, eff_cmd]

    return cmds, lights


def passive_opponent_3d_cmds(obs_slice: np.ndarray):
    """Low-effort backline patrol for Red during Phase-1 Striker & Boost Warm-Up.
    Keeps the exact 68D 2v2 observation space while giving Blue an open field to master
    fast 3D ball intercepts, aimed shots on goal, and boost-pod pickups."""
    E, A, _ = obs_slice.shape
    cmds = np.zeros((E, A, 4), dtype=np.float32)
    lights = np.zeros((E, A, 2), dtype=np.float32)
    for e in range(E):
        for a in range(A):
            o = obs_slice[e, a]
            # Drift gently toward own goal at low effort (0.30) so midfield & goal mouth stay open
            ogx, ogy, ogz = float(o[29]), float(o[30]), float(o[31])
            yaw_err = math.atan2(-ogz, max(ogx, 0.1))
            pit_err = math.atan2(ogy, max(math.hypot(ogx, ogz), 0.1))
            cmds[e, a] = [
                0.35,
                max(-1.0, min(1.0, yaw_err * 1.2)),
                max(-1.0, min(1.0, pit_err * 1.2)),
                0.30,
            ]
    return cmds, lights


def record_2v2_3d_match(
    roster_ids: list[str],
    out_path: str,
    seed: int = 101,
    max_t: float = 42.0,
    title: str = "2v2 3D Underwater Soccer — Boosts & Bioluminescent Signals",
):
    env = VecTeam3DEnv(roster_ids, n_envs=1, max_t=max_t)
    bank = load_s1_bank(roster_ids)
    obs = env.reset_all(seed_base=seed)
    turn_mem = np.zeros((1, N_AGENTS), dtype=np.float32)

    frames = []
    max_steps = int(max_t * 20) + 10
    for step in range(max_steps):
        rs = env.render_state(0)
        frames.append([round(float(x), 2) for x in rs])
        cmds, lights = scripted_2v2_3d_cmds(obs, turn_mem)
        env.set_cmds_lights(cmds, lights)
        mobs = env.motor_obs()
        motor_acts = np.zeros((1, N_AGENTS, MAX_MOTORS_PER), dtype=np.float32)
        for ai in range(N_AGENTS):
            th, lay, nm = bank[ai]
            a_out = single_motor_forward(mobs[:, ai, :], th, lay)
            motor_acts[:, ai, :nm] = a_out
        obs, _, done = env.step_all(motor_acts)
        if done[0] != 0:
            frames.append([round(float(x), 2) for x in env.render_state(0)])
            break

    st = env.match_stats()[0]
    payload = {
        "title": title,
        "roster": [
            {
                "id": sp["id"],
                "name": sp["name"],
                "team": 0 if i < 2 else 1,
                "accent": "#38bdf8" if i < 2 else "#fb7185",
                "species_accent": sp["accent"],
                "parts": [p["meta"] for p in sp["parts"]],
            }
            for i, sp in enumerate(env.specs)
        ],
        "tank": {
            "x": TANK_X, "y": TANK_Y, "z": TANK_Z,
            "goal_hy": GOAL_HALF_Y, "goal_hz": GOAL_HALF_Z,
            "ball_r": BALL_R,
        },
        "n_pods": N_PODS,
        "stats": {
            "score_blue": int(st[0]),
            "score_red": int(st[1]),
            "blue_pods": int(st[2]),
            "red_pods": int(st[3]),
            "limp_pct": round(float(st[4]) * 100.0, 1),
        },
        "frames": frames,
    }
    env.close()
    with open(out_path, "w") as f:
        json.dump(payload, f)
    print(
        f"Recorded 2v2 3D match -> {out_path} ({len(frames)} frames) | "
        f"Score {int(st[0])}-{int(st[1])} | Pods B:{int(st[2])} R:{int(st[3])} | Limp {st[4]*100:.1f}%",
        flush=True,
    )
    return payload


if __name__ == "__main__":
    import time
    roster = ["mako3d", "manta3d", "mako3d", "manta3d"]
    env = VecTeam3DEnv(roster, n_envs=16, max_t=30.0)
    obs = env.reset_all(1)
    t0 = time.time()
    acts = np.zeros((16, N_AGENTS, MAX_MOTORS_PER), dtype=np.float32)
    for _ in range(100):
        env.step_all(acts)
    dt = time.time() - t0
    print(f"2v2 3D Arena throughput (16 parallel 4-creature matches): {(100*16)/dt:,.0f} match-steps/s ({(100*16*4)/dt:,.0f} agent-steps/s)")
    env.close()
