"""Python FFI wrapper + 4 distinct zero-free-lunch 3D marine species for BattleBench Fluid 3D.

Species Roster (exact same 3D anisotropic Lighthill hydrodynamic law for every segment):
  1. Mako3D    — Shark-Eel (horizontal S-wave caudal tail + pectoral dive/climb hydrofoils)
  2. Manta3D   — Wing-Flier (2-DOF flapping + feathering hydrofoil wings + 2-axis tail rudder)
  3. Dolphin3D — Cetacean (vertical dorsoventral spine wave + huge horizontal fluke + yaw neck)
  4. Plesio3D  — Quad-Flipper Cruiser (4 independent flapping + feathering underwater wings)
"""
import ctypes
import math
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB_PATH = os.path.join(ROOT, "core3d", "target", "release", "libbb_fluid_3d.so")

OBS_DIM = 42
MOTOR_OBS_DIM = 28
MODE_SWIM_3D = 0
MODE_DRILL_3D = 1
MODE_SPRINT_3D = 2
MODE_AGILITY_3D = 3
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
        lib.f3d_set_cmds.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
        lib.f3d_motor_obs_all.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
        lib.f3d_step_all.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.f3d_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
        lib.f3d_energy_all.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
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
    """Mako3D: 3D Shark-Eel — horizontal S-wave caudal tail + pectoral dive/climb hydrofoils (8 motors)."""
    parts = []
    parts.append(_part(
        shape=0, parent=-1, jtype=0, r=12.0, lx=24.0, ly=24.0, lz=24.0,
        density=1.35, bounce=1.05, color="#38bdf8", role="head",
    ))
    parts.append(_part(
        shape=1, parent=0, jtype=1, lx=18.0, ly=14.0, lz=3.0,
        a=(-2.0, 11.0, 0.0), b=(0.0, -7.0, 0.0), u=(0.0, 1.0, 0.0),
        density=0.65, bounce=0.9, color="#0284c7", role="fin",
    ))
    for side in (-1.0, 1.0):
        parts.append(_part(
            shape=1, parent=0, jtype=2, lx=22.0, ly=2.6, lz=24.0,
            a=(-1.0, -3.0, side * 11.0), b=(2.0, 0.0, -side * 12.0),
            u=(0.0, 0.0, 1.0), ref_deg=0.0, min_deg=-45.0, max_deg=45.0,
            torque=3.4, speed=6.2, density=0.65, bounce=0.85, color="#7dd3fc", role="wing",
        ))
    parts.append(_part(
        shape=1, parent=0, jtype=2, lx=20.0, ly=14.0, lz=8.0,
        a=(-12.0, 0.0, 0.0), b=(10.0, 0.0, 0.0),
        u=(0.0, 0.0, 1.0), ref_deg=0.0, min_deg=-38.0, max_deg=38.0,
        torque=4.5, speed=5.8, density=0.95, bounce=0.9, color="#0ea5e9", role="body",
    ))
    spine_specs = [
        (21.0, 15.0, 4.5, 4.0, 6.0, "#0ea5e9"),
        (21.0, 16.5, 4.0, 3.8, 6.2, "#0284c7"),
        (21.0, 18.0, 3.5, 3.6, 6.4, "#0284c7"),
        (20.0, 20.5, 3.2, 3.4, 6.6, "#38bdf8"),
        (22.0, 29.0, 2.8, 3.4, 6.8, "#bae6fd"),
    ]
    for i, (lx, ly, lz, trq, spd, col) in enumerate(spine_specs):
        parent = 4 + i
        ax = -10.0 if i == 0 else -spine_specs[i - 1][0] * 0.5
        parts.append(_part(
            shape=1, parent=parent, jtype=2, lx=lx, ly=ly, lz=lz,
            a=(ax, 0.0, 0.0), b=(lx * 0.5, 0.0, 0.0),
            u=(0.0, 1.0, 0.0), ref_deg=0.0, min_deg=-50.0, max_deg=50.0,
            torque=trq, speed=spd, density=0.85, bounce=0.9, color=col,
            role="tail" if i == len(spine_specs) - 1 else "body",
        ))
    return {
        "id": "mako3d",
        "name": "Mako3D",
        "subtitle": "Shark-Eel · Horizontal S-Wave Tail + Pectoral Hydrofoils",
        "accent": "#38bdf8",
        "parts": parts,
    }


def make_manta3d():
    """Manta3D: 3D Manta Ray — 2-DOF flapping + feathering hydrofoil wings + 2-axis tail rudder (6 motors)."""
    parts = []
    parts.append(_part(
        shape=0, parent=-1, jtype=0, r=11.5, lx=23.0, ly=23.0, lz=23.0,
        density=1.3, bounce=1.05, color="#c084fc", role="head",
    ))
    for side in (-1.0, 1.0):
        parts.append(_part(
            shape=1, parent=0, jtype=1, lx=14.0, ly=3.0, lz=5.0,
            a=(9.0, -1.0, side * 8.0), b=(-5.5, 0.0, 0.0), u=(0.0, 1.0, 0.0),
            density=0.55, bounce=1.0, color="#e9d5ff", role="fin",
        ))
    for side in (-1.0, 1.0):
        parts.append(_part(
            shape=1, parent=0, jtype=2, lx=12.0, ly=4.5, lz=14.0,
            a=(-1.0, 0.0, side * 11.0), b=(0.0, 0.0, -side * 7.0),
            u=(1.0, 0.0, 0.0), ref_deg=0.0, min_deg=-52.0, max_deg=52.0,
            torque=5.0, speed=7.2, density=0.80, bounce=0.9, color="#9333ea", role="body",
        ))
    for idx, side in [(3, -1.0), (4, 1.0)]:
        parts.append(_part(
            shape=1, parent=idx, jtype=2, lx=26.0, ly=2.2, lz=36.0,
            a=(0.0, 0.0, side * 7.0), b=(2.0, 0.0, -side * 18.0),
            u=(0.0, 0.0, 1.0), ref_deg=0.0, min_deg=-55.0, max_deg=55.0,
            torque=4.5, speed=7.5, density=0.65, bounce=0.9, color="#e879f9", role="wing",
        ))
    parts.append(_part(
        shape=1, parent=0, jtype=2, lx=22.0, ly=2.8, lz=16.0,
        a=(-11.5, 0.0, 0.0), b=(11.0, 0.0, 0.0),
        u=(0.0, 0.0, 1.0), ref_deg=0.0, min_deg=-48.0, max_deg=48.0,
        torque=3.6, speed=6.8, density=0.75, bounce=0.9, color="#a855f7", role="body",
    ))
    parts.append(_part(
        shape=1, parent=7, jtype=2, lx=22.0, ly=19.0, lz=2.6,
        a=(-11.0, 0.0, 0.0), b=(11.0, 0.0, 0.0),
        u=(0.0, 1.0, 0.0), ref_deg=0.0, min_deg=-52.0, max_deg=52.0,
        torque=3.4, speed=6.8, density=0.70, bounce=0.9, color="#f0abfc", role="tail",
    ))
    return {
        "id": "manta3d",
        "name": "Manta3D",
        "subtitle": "Manta Ray · Flapping + Feathering Wings + 2-Axis Tail",
        "accent": "#c084fc",
        "parts": parts,
    }


def make_dolphin3d():
    """Dolphin3D: 3D Cetacean — VERTICAL dorsoventral spine wave + huge horizontal tail fluke
    + yaw-flex neck + motorized pectoral rudders (8 motors)."""
    parts = []
    # 0: Streamlined dolphin head
    parts.append(_part(
        shape=0, parent=-1, jtype=0, r=12.0, lx=24.0, ly=24.0, lz=24.0,
        density=1.35, bounce=1.08, color="#34d399", role="head",
    ))
    # 1: Fixed dorsal fin (keeps yaw/roll clean)
    parts.append(_part(
        shape=1, parent=0, jtype=1, lx=18.0, ly=15.0, lz=3.0,
        a=(-2.0, 11.0, 0.0), b=(0.0, -7.5, 0.0), u=(0.0, 1.0, 0.0),
        density=0.65, bounce=0.9, color="#059669", role="fin",
    ))
    # 2 & 3: Twin motorized pectoral dive/bank fins (pitch around Z -> roll/bank/climb!)
    for side in (-1.0, 1.0):
        parts.append(_part(
            shape=1, parent=0, jtype=2, lx=18.0, ly=2.8, lz=20.0,
            a=(-1.0, -3.5, side * 11.0), b=(2.0, 0.0, -side * 10.0),
            u=(0.0, 0.0, 1.0), ref_deg=0.0, min_deg=-45.0, max_deg=45.0,
            torque=3.2, speed=6.5, density=0.65, bounce=0.9, color="#6ee7b7", role="wing",
        ))
    # 4: Yaw-flex torso joint (turns left/right sharply around Y!)
    parts.append(_part(
        shape=1, parent=0, jtype=2, lx=20.0, ly=12.0, lz=10.0,
        a=(-12.0, 0.0, 0.0), b=(10.0, 0.0, 0.0),
        u=(0.0, 1.0, 0.0), ref_deg=0.0, min_deg=-45.0, max_deg=45.0,
        torque=4.5, speed=6.2, density=0.95, bounce=0.9, color="#10b981", role="body",
    ))
    # 5..9: 5-segment VERTICAL dorsoventral spine (pitch around Z) ending in a HUGE horizontal fluke!
    fluke_specs = [
        (21.0, 4.5, 14.0, 4.2, 6.2, "#10b981"),
        (21.0, 4.0, 15.5, 4.0, 6.4, "#059669"),
        (21.0, 3.5, 17.5, 3.8, 6.6, "#059669"),
        (20.0, 3.0, 21.0, 3.6, 6.8, "#34d399"),
        (23.0, 2.6, 34.0, 3.8, 7.0, "#a7f3d0"),  # Wide horizontal cetacean tail fluke!
    ]
    for i, (lx, ly, lz, trq, spd, col) in enumerate(fluke_specs):
        parent = 4 + i
        ax = -10.0 if i == 0 else -fluke_specs[i - 1][0] * 0.5
        parts.append(_part(
            shape=1, parent=parent, jtype=2, lx=lx, ly=ly, lz=lz,
            a=(ax, 0.0, 0.0), b=(lx * 0.5, 0.0, 0.0),
            u=(0.0, 0.0, 1.0), ref_deg=0.0, min_deg=-50.0, max_deg=50.0,
            torque=trq, speed=spd, density=0.85, bounce=0.9, color=col,
            role="tail" if i == len(fluke_specs) - 1 else "body",
        ))
    return {
        "id": "dolphin3d",
        "name": "Dolphin3D",
        "subtitle": "Cetacean · Vertical Dorsoventral Fluke + Yaw Torso",
        "accent": "#34d399",
        "parts": parts,
    }


def make_plesio3d():
    """Plesio3D: Jurassic Quad-Flipper Cruiser — 4 independent flapping + feathering hydrofoil flippers
    mounted on an armored hull + vertical dorsal tail keel (8 motors)."""
    parts = []
    # 0: Armored head core
    parts.append(_part(
        shape=0, parent=-1, jtype=0, r=11.5, lx=23.0, ly=23.0, lz=23.0,
        density=1.35, bounce=1.08, color="#fbbf24", role="head",
    ))
    # 1: Rigid armored torso hull (jtype=1) extending rearward
    parts.append(_part(
        shape=1, parent=0, jtype=1, lx=42.0, ly=11.0, lz=14.0,
        a=(-11.0, 0.0, 0.0), b=(21.0, 0.0, 0.0), u=(0.0, 1.0, 0.0),
        density=0.90, bounce=0.95, color="#d97706", role="body",
    ))
    # 2: Fixed vertical keel tail fin on rear of hull for crisp tracking stability
    parts.append(_part(
        shape=1, parent=1, jtype=1, lx=24.0, ly=16.0, lz=2.8,
        a=(-21.0, 0.0, 0.0), b=(12.0, 0.0, 0.0), u=(0.0, 1.0, 0.0),
        density=0.60, bounce=0.9, color="#fde68a", role="tail",
    ))
    # Front pair (attached to torso front x=+10) + Rear pair (attached to torso rear x=-14)
    # Each flipper = shoulder flap (u=(1,0,0)) + wide feathering foil blade (u=(0,0,1)) = 8 motors!
    for pair_x, blade_lz, col_sh, col_bl in [
        (10.0, 28.0, "#b45309", "#fcd34d"),
        (-13.0, 26.0, "#b45309", "#fbbf24"),
    ]:
        for side in (-1.0, 1.0):
            sh_idx = len(parts)
            parts.append(_part(
                shape=1, parent=1, jtype=2, lx=10.0, ly=4.0, lz=10.0,
                a=(pair_x, -1.0, side * 7.0), b=(0.0, 0.0, -side * 5.0),
                u=(1.0, 0.0, 0.0), ref_deg=0.0, min_deg=-50.0, max_deg=50.0,
                torque=4.6, speed=7.2, density=0.75, bounce=0.9, color=col_sh, role="body",
            ))
            parts.append(_part(
                shape=1, parent=sh_idx, jtype=2, lx=22.0, ly=2.2, lz=blade_lz,
                a=(0.0, 0.0, side * 5.0), b=(2.0, 0.0, -side * blade_lz * 0.5),
                u=(0.0, 0.0, 1.0), ref_deg=0.0, min_deg=-55.0, max_deg=55.0,
                torque=4.2, speed=7.5, density=0.65, bounce=0.9, color=col_bl, role="wing",
            ))
    return {
        "id": "plesio3d",
        "name": "Plesio3D",
        "subtitle": "Quad-Flipper Cruiser · 4 Independent Flapping + Feathering Wings",
        "accent": "#fbbf24",
        "parts": parts,
    }


SPECIES_3D = {
    "mako3d": make_mako3d,
    "manta3d": make_manta3d,
    "dolphin3d": make_dolphin3d,
    "plesio3d": make_plesio3d,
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
        self.motor_obs_buf = np.zeros((self.n_envs, MOTOR_OBS_DIM), dtype=np.float32)
        self.rew_buf = np.zeros((self.n_envs,), dtype=np.float32)
        self.done_buf = np.zeros((self.n_envs,), dtype=np.int32)
        self.stats_buf = np.zeros((self.n_envs, 6), dtype=np.float32)
        self.energy_buf = np.zeros((self.n_envs,), dtype=np.float32)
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

    def set_cmds(self, cmds: np.ndarray):
        c = np.ascontiguousarray(cmds, dtype=np.float32)
        assert c.shape == (self.n_envs, 4)
        self.lib.f3d_set_cmds(self.ptr, c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))

    def motor_obs(self):
        self.lib.f3d_motor_obs_all(
            self.ptr,
            self.motor_obs_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return self.motor_obs_buf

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

    def energy(self):
        self.lib.f3d_energy_all(self.ptr, self.energy_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        return self.energy_buf.copy()

    def render_state(self, env_i: int = 0):
        n = int(self.lib.f3d_render_state(
            self.ptr, int(env_i),
            self.render_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ))
        return self.render_buf[:n].copy()


def _probe_all():
    import time
    print("=== 4-Species Open-Ocean 3D Hydrodynamics Probe ===")
    for sp_id in ("mako3d", "manta3d", "dolphin3d", "plesio3d"):
        env = VecFluid3DEnv(sp_id, n_envs=16, mode=MODE_AGILITY_3D)
        env.reset_all(MODE_AGILITY_3D, seed_base=11)
        t0 = time.time()
        peak = 0.0
        for s in range(120):
            t = s * 0.05
            acts = np.zeros((16, env.n_motors), dtype=np.float32)
            if sp_id == "mako3d":
                for k in range(5):
                    acts[:, 3 + k] = math.sin(2.0 * math.pi * 1.6 * t - k * 0.8)
            elif sp_id == "manta3d":
                fl = math.sin(2.0 * math.pi * 2.2 * t)
                fe = math.sin(2.0 * math.pi * 2.2 * t - 1.57)
                acts[:, 0] = -fl; acts[:, 1] = fl; acts[:, 2] = fe; acts[:, 3] = fe
            elif sp_id == "dolphin3d":
                for k in range(5):
                    acts[:, 3 + k] = math.sin(2.0 * math.pi * 1.6 * t - k * 0.8)
            elif sp_id == "plesio3d":
                fl1 = math.sin(2.0 * math.pi * 2.2 * t)
                fe1 = math.sin(2.0 * math.pi * 2.2 * t - 1.57)
                fl2 = math.sin(2.0 * math.pi * 2.2 * t - 1.5)
                fe2 = math.sin(2.0 * math.pi * 2.2 * t - 1.5 - 1.57)
                # motors: [FL_sh, FL_bl, FR_sh, FR_bl, RL_sh, RL_bl, RR_sh, RR_bl]
                acts[:, 0] = -fl1; acts[:, 1] = fe1; acts[:, 2] = fl1; acts[:, 3] = fe1
                acts[:, 4] = -fl2; acts[:, 5] = fe2; acts[:, 6] = fl2; acts[:, 7] = fe2
            obs, _, _ = env.step_all(acts)
            peak = max(peak, float(obs[0, 0] * 180.0))
        dt = time.time() - t0
        st = env.stats()
        en = env.energy()
        print(
            f"  {sp_id:10s} | motors={env.n_motors} | mean_fwd={st[0,2]:6.1f} px/s | "
            f"peak={peak:6.1f} px/s | energy={en[0]:6.1f} | {(120*16)/dt:7,.0f} st/s"
        )
        env.close()


if __name__ == "__main__":
    _probe_all()
