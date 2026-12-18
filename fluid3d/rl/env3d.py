"""Python FFI wrapper + zero-free-lunch 3D marine species for BattleBench Fluid 3D."""
import ctypes
import math
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB_PATH = os.path.join(ROOT, "core3d", "target", "release", "libbb_fluid_3d.so")

OBS_DIM = 42
MODE_SWIM_3D = 0
MODE_DRILL_3D = 1
MODE_SPRINT_3D = 2
TANK_X = 900.0
TANK_Y = 420.0
TANK_Z = 540.0
GOAL_HALF_Y = 105.0
GOAL_HALF_Z = 125.0
BALL_R = 22.0


class CPart3D(ctypes.Structure):
    _fields_ = [
        ("shape", ctypes.c_int32),
        ("parent_idx", ctypes.c_int32),
        ("jtype", ctypes.c_int32),
        ("lx", ctypes.c_float),
        ("ly", ctypes.c_float),
        ("lz", ctypes.c_float),
        ("r", ctypes.c_float),
        ("ax", ctypes.c_float), ("ay", ctypes.c_float), ("az", ctypes.c_float),
        ("bx", ctypes.c_float), ("by", ctypes.c_float), ("bz", ctypes.c_float),
        ("ux", ctypes.c_float), ("uy", ctypes.c_float), ("uz", ctypes.c_float),
        ("ref_deg", ctypes.c_float),
        ("min_deg", ctypes.c_float),
        ("max_deg", ctypes.c_float),
        ("torque", ctypes.c_float),
        ("speed", ctypes.c_float),
        ("density", ctypes.c_float),
        ("bounce", ctypes.c_float),
    ]


_LIB = None


def get_lib():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(LIB_PATH)
        lib.f3d_create.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(CPart3D)]
        lib.f3d_create.restype = ctypes.c_void_p
        lib.f3d_destroy.argtypes = [ctypes.c_void_p]
        lib.f3d_num_motors.argtypes = [ctypes.c_void_p]
        lib.f3d_num_motors.restype = ctypes.c_int32
        lib.f3d_reset.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64, ctypes.POINTER(ctypes.c_float)]
        lib.f3d_reset_all.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint64, ctypes.POINTER(ctypes.c_float)]
        lib.f3d_step_all.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.f3d_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
        lib.f3d_render_state.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_float)]
        lib.f3d_render_state.restype = ctypes.c_int32
        _LIB = lib
    return _LIB


def _part(
    shape=1, parent=-1, jtype=0,
    lx=20.0, ly=10.0, lz=4.0, r=0.0,
    a=(0.0, 0.0, 0.0), b=(0.0, 0.0, 0.0),
    u=(0.0, 1.0, 0.0),
    ref_deg=0.0, min_deg=-45.0, max_deg=45.0,
    torque=3.0, speed=5.5, density=1.0, bounce=0.95,
    color="#38bdf8", role="body",
):
    return {
        "c": CPart3D(
            shape=shape, parent_idx=parent, jtype=jtype,
            lx=lx, ly=ly, lz=lz, r=r,
            ax=a[0], ay=a[1], az=a[2],
            bx=b[0], by=b[1], bz=b[2],
            ux=u[0], uy=u[1], uz=u[2],
            ref_deg=ref_deg, min_deg=min_deg, max_deg=max_deg,
            torque=torque, speed=speed, density=density, bounce=bounce,
        ),
        "meta": {
            "shape": "sphere" if shape == 0 else "box",
            "lx": float(lx), "ly": float(ly), "lz": float(lz), "r": float(r),
            "color": color, "role": role,
        },
    }


def make_mako3d():
    """Mako3D: 3D Shark-Eel with dorsal stabilizer keel, twin pectoral dive/climb hydrofoils,
    1 pitch spine joint, and 5 vertical-blade S-wave yaw tail segments."""
    parts = []
    # 0: Armored bullet head
    parts.append(_part(
        shape=0, parent=-1, jtype=0, r=12.0, lx=24.0, ly=24.0, lz=24.0,
        density=1.35, bounce=1.05, color="#38bdf8", role="head",
    ))
    # 1: Fixed vertical dorsal keel fin (rigid weld on +Y)
    parts.append(_part(
        shape=1, parent=0, jtype=1, lx=18.0, ly=14.0, lz=3.0,
        a=(-2.0, 11.0, 0.0), b=(0.0, -7.0, 0.0), u=(0.0, 1.0, 0.0),
        density=0.65, bounce=0.9, color="#0284c7", role="fin",
    ))
    # 2 & 3: Twin motorized pectoral hydrofoil wings (pitch around Z -> climb/dive lift!)
    for side, col in [(-1.0, "#7dd3fc"), (1.0, "#7dd3fc")]:
        parts.append(_part(
            shape=1, parent=0, jtype=2, lx=20.0, ly=3.0, lz=22.0,
            a=(-1.0, -3.0, side * 11.0), b=(2.0, 0.0, -side * 11.0),
            u=(0.0, 0.0, 1.0), ref_deg=0.0, min_deg=-42.0, max_deg=42.0,
            torque=2.8, speed=5.5, density=0.65, bounce=0.85, color=col, role="wing",
        ))
    # 4: Pitch-flex torso joint (pitches spine up/down around Z -> enables low-speed climbs/dives!)
    parts.append(_part(
        shape=1, parent=0, jtype=2, lx=20.0, ly=14.0, lz=8.0,
        a=(-12.0, 0.0, 0.0), b=(10.0, 0.0, 0.0),
        u=(0.0, 0.0, 1.0), ref_deg=0.0, min_deg=-35.0, max_deg=35.0,
        torque=4.2, speed=5.0, density=0.95, bounce=0.9, color="#0ea5e9", role="body",
    ))
    # 5..9: 5-segment vertical-blade S-wave yaw spine + tall caudal shark tail fin!
    spine_specs = [
        (21.0, 15.0, 4.5, 3.8, 5.6, "#0ea5e9"),
        (21.0, 16.5, 4.0, 3.6, 5.8, "#0284c7"),
        (21.0, 18.0, 3.5, 3.4, 6.0, "#0284c7"),
        (20.0, 20.5, 3.2, 3.2, 6.2, "#38bdf8"),
        (22.0, 29.0, 2.8, 3.2, 6.4, "#bae6fd"),  # Tall crescent caudal tail fin!
    ]
    for i, (lx, ly, lz, trq, spd, col) in enumerate(spine_specs):
        parent = 4 + i
        ax = -10.0 if i == 0 else -spine_specs[i - 1][0] * 0.5
        parts.append(_part(
            shape=1, parent=parent, jtype=2, lx=lx, ly=ly, lz=lz,
            a=(ax, 0.0, 0.0), b=(lx * 0.5, 0.0, 0.0),
            u=(0.0, 1.0, 0.0), ref_deg=0.0, min_deg=-48.0, max_deg=48.0,
            torque=trq, speed=spd, density=0.85, bounce=0.9, color=col,
            role="tail" if i == len(spine_specs) - 1 else "body",
        ))
    return {
        "id": "mako3d",
        "name": "Mako3D",
        "subtitle": "Shark-Eel (Pectoral Hydrofoils + 3D S-Wave Caudal Tail)",
        "accent": "#38bdf8",
        "parts": parts,
    }


def make_manta3d():
    """Manta3D: 3D Manta Ray / Sea-Wing with authentic 2-DOF underwater flight wings
    (shoulder flapping around X + full wide hydrofoil wing blade feathering around Z)
    plus a 2-axis pitch/yaw tail rudder. Zero free lunches — pure 3D hydrofoil lift & thrust!"""
    parts = []
    # 0: Sleek flattened head core
    parts.append(_part(
        shape=0, parent=-1, jtype=0, r=11.5, lx=23.0, ly=23.0, lz=23.0,
        density=1.3, bounce=1.05, color="#c084fc", role="head",
    ))
    # 1 & 2: Twin fixed cephalic horn fins on front sides (+X, +-Z)
    for side in (-1.0, 1.0):
        parts.append(_part(
            shape=1, parent=0, jtype=1, lx=14.0, ly=3.0, lz=5.0,
            a=(9.0, -1.0, side * 8.0), b=(-5.5, 0.0, 0.0), u=(0.0, 1.0, 0.0),
            density=0.55, bounce=1.0, color="#e9d5ff", role="fin",
        ))
    # 3 & 4: Twin streamlined flapping shoulders (hinged around X for big up/down sweep!)
    for side in (-1.0, 1.0):
        parts.append(_part(
            shape=1, parent=0, jtype=2, lx=12.0, ly=4.5, lz=14.0,
            a=(-1.0, 0.0, side * 11.0), b=(0.0, 0.0, -side * 7.0),
            u=(1.0, 0.0, 0.0), ref_deg=0.0, min_deg=-50.0, max_deg=50.0,
            torque=4.8, speed=7.0, density=0.80, bounce=0.9, color="#9333ea", role="body",
        ))
    # 5 & 6: Twin huge wide thin hydrofoil wing blades attached to shoulders (feathering/pitch around Z!)
    # Flapping shoulder gives massive v_y; feathering around Z converts v_y into huge +X thrust + climb/dive!
    for idx, side in [(3, -1.0), (4, 1.0)]:
        parts.append(_part(
            shape=1, parent=idx, jtype=2, lx=26.0, ly=2.2, lz=36.0,
            a=(0.0, 0.0, side * 7.0), b=(2.0, 0.0, -side * 18.0),
            u=(0.0, 0.0, 1.0), ref_deg=0.0, min_deg=-55.0, max_deg=55.0,
            torque=4.2, speed=7.5, density=0.65, bounce=0.9, color="#e879f9", role="wing",
        ))
    # 7: Tail horizontal pitch elevator (around Z)
    parts.append(_part(
        shape=1, parent=0, jtype=2, lx=22.0, ly=2.8, lz=15.0,
        a=(-11.5, 0.0, 0.0), b=(11.0, 0.0, 0.0),
        u=(0.0, 0.0, 1.0), ref_deg=0.0, min_deg=-45.0, max_deg=45.0,
        torque=3.4, speed=6.5, density=0.75, bounce=0.9, color="#a855f7", role="body",
    ))
    # 8: Rear vertical yaw rudder fin (around Y)
    parts.append(_part(
        shape=1, parent=7, jtype=2, lx=22.0, ly=17.0, lz=2.6,
        a=(-11.0, 0.0, 0.0), b=(11.0, 0.0, 0.0),
        u=(0.0, 1.0, 0.0), ref_deg=0.0, min_deg=-50.0, max_deg=50.0,
        torque=3.2, speed=6.5, density=0.70, bounce=0.9, color="#f0abfc", role="tail",
    ))
    return {
        "id": "manta3d",
        "name": "Manta3D",
        "subtitle": "Manta Ray (Flapping + Feathering Hydrofoil Wings + 2-Axis Tail)",
        "accent": "#c084fc",
        "parts": parts,
    }


SPECIES_3D = {
    "mako3d": make_mako3d,
    "manta3d": make_manta3d,
}


class VecFluid3DEnv:
    def __init__(self, species_id: str, n_envs: int = 32, mode: int = MODE_SWIM_3D):
        self.spec = SPECIES_3D[species_id]()
        self.species_id = species_id
        self.n_envs = int(n_envs)
        self.mode = int(mode)
        self.lib = get_lib()

        c_parts = [p["c"] for p in self.spec["parts"]]
        arr = (CPart3D * len(c_parts))(*c_parts)
        self._arr = arr
        self.n_parts = len(c_parts)
        self.ptr = self.lib.f3d_create(self.n_envs, self.mode, self.n_parts, arr)
        self.n_motors = int(self.lib.f3d_num_motors(self.ptr))

        self.obs_buf = np.zeros((self.n_envs, OBS_DIM), dtype=np.float32)
        self.rew_buf = np.zeros((self.n_envs,), dtype=np.float32)
        self.done_buf = np.zeros((self.n_envs,), dtype=np.int32)
        self.stats_buf = np.zeros((self.n_envs, 6), dtype=np.float32)
        self.render_buf = np.zeros(((self.n_parts + 2) * 7 + 3,), dtype=np.float32)

    def close(self):
        if getattr(self, "ptr", None):
            self.lib.f3d_destroy(self.ptr)
            self.ptr = None

    def __del__(self):
        self.close()

    def reset_all(self, mode=None, seed_base: int = 1):
        if mode is not None:
            self.mode = int(mode)
        self.lib.f3d_reset_all(
            self.ptr, self.mode, ctypes.c_uint64(seed_base),
            self.obs_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return self.obs_buf.copy()

    def reset_one(self, env_i: int, mode=None, seed: int = 1):
        m = self.mode if mode is None else int(mode)
        single = np.zeros((OBS_DIM,), dtype=np.float32)
        self.lib.f3d_reset(
            self.ptr, int(env_i), m, ctypes.c_uint64(seed),
            single.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        self.obs_buf[env_i] = single
        return single

    def step_all(self, actions: np.ndarray):
        acts = np.ascontiguousarray(actions, dtype=np.float32)
        assert acts.shape == (self.n_envs, self.n_motors)
        self.lib.f3d_step_all(
            self.ptr,
            acts.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.obs_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.rew_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.done_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return self.obs_buf, self.rew_buf, self.done_buf

    def stats(self):
        self.lib.f3d_stats(self.ptr, self.stats_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        return self.stats_buf.copy()

    def render_state(self, env_i: int = 0):
        n = int(self.lib.f3d_render_state(
            self.ptr, int(env_i),
            self.render_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ))
        return self.render_buf[:n].copy()


def _probe():
    import time
    print("=== 3D Hydrodynamic Physics & Throughput Probe ===")
    for sp_id in ("mako3d", "manta3d"):
        env = VecFluid3DEnv(sp_id, n_envs=32, mode=MODE_SWIM_3D)
        env.reset_all(MODE_SWIM_3D, seed_base=101)
        st0 = env.stats()
        t0 = time.time()
        steps = 120  # 6 seconds of sim time across 32 envs
        for s in range(steps):
            t = s * 0.05
            acts = np.zeros((32, env.n_motors), dtype=np.float32)
            if sp_id == "mako3d":
                # Pectoral fins (0,1) pitched slightly up in env 1, down in env 2, level in env 0
                acts[0, 0] = 0.0; acts[0, 1] = 0.0; acts[0, 2] = 0.0
                acts[1, 0] = 0.65; acts[1, 1] = 0.65; acts[1, 2] = 0.35   # climb test
                acts[2, 0] = -0.65; acts[2, 1] = -0.65; acts[2, 2] = -0.35  # dive test
                # Traveling S-wave down 5 yaw spine joints (indices 3..8)
                for k in range(5):
                    acts[:, 3 + k] = math.sin(2.0 * math.pi * 2.2 * t - k * 0.85)
            else:
                # Manta3D: inner wings (0,1) flap synchronously in Y (opposite signs because mirrored +-Z!)
                # wait: rotating around +X lifts +Z wing UP and -Z wing DOWN, so opposite signs flap symmetrically!
                flap = math.sin(2.0 * math.pi * 2.2 * t)
                lag = math.sin(2.0 * math.pi * 2.2 * t + 1.45)
                acts[:, 0] = -flap   # left (-Z) inner wing
                acts[:, 1] = flap    # right (+Z) inner wing
                acts[:, 2] = lag     # left trailing pitch foil (pushes water -X!)
                acts[:, 3] = lag     # right trailing pitch foil (pushes water -X!)
                acts[0, 4] = 0.0     # level tail pitch
                acts[1, 4] = 0.65    # climb test
                acts[2, 4] = -0.65   # dive test
            env.step_all(acts)
        dt = time.time() - t0
        st1 = env.stats()
        env_steps_s = (steps * 32) / dt
        dy0 = st1[0, 4] - st0[0, 4]
        dy_up = st1[1, 4] - st0[1, 4]
        dy_dn = st1[2, 4] - st0[2, 4]
        print(
            f"  {sp_id:8s} | motors={env.n_motors} | mean_fwd_speed={st1[:, 2].mean():6.1f} px/s "
            f"(env0={st1[0,2]:5.1f}) | dY(lvl/up/dn)=({dy0:+5.0f}/{dy_up:+5.0f}/{dy_dn:+5.0f}) "
            f"| {env_steps_s:,.0f} env-steps/s"
        )
        env.close()


if __name__ == "__main__":
    _probe()
