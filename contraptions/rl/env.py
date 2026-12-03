"""Zero-copy ctypes wrapper around the fast Rust BattleBench Contraptions physics core."""
import ctypes as C
import json
import os
import platform
import numpy as np

SHAPE_MAP = {"core": 0, "beam": 1, "block": 2, "wedge": 3, "clamp": 4}
MAT_MAP = {"wood": 0, "iron": 1, "rubber": 2}
JOINT_MAP = {"fixed": 0, "hinge": 1, "piston": 2, "spring": 3, "servo": 4}


class CPartDef(C.Structure):
    _fields_ = [
        ("parent_idx", C.c_int32),
        ("shape", C.c_int32),
        ("mat", C.c_int32),
        ("joint", C.c_int32),
        ("carry_boulder", C.c_int32),
        ("has_limits", C.c_int32),
        ("w", C.c_double), ("h", C.c_double),
        ("ax", C.c_double), ("ay", C.c_double),
        ("bx", C.c_double), ("by", C.c_double),
        ("angle_deg", C.c_double), ("axis_deg", C.c_double),
        ("min_a_deg", C.c_double), ("max_a_deg", C.c_double),
        ("min_len", C.c_double), ("max_len", C.c_double),
        ("rest_offset_deg", C.c_double),
        ("k", C.c_double), ("damp", C.c_double),
        ("torque", C.c_double), ("force", C.c_double),
        ("speed", C.c_double), ("strength", C.c_double),
    ]


def _load_lib():
    ext = "dylib" if platform.system() == "Darwin" else "so"
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "..", "core", "target", "release", f"libbb_contraptions.{ext}")
    lib = C.CDLL(path)
    lib.bb_obs_dim.restype = C.c_int32
    lib.bb_act_dim.restype = C.c_int32
    lib.bb_env_create.argtypes = [C.c_int32]
    lib.bb_env_create.restype = C.c_void_p
    lib.bb_env_free.argtypes = [C.c_void_p]
    lib.bb_env_add_build.argtypes = [C.c_void_p, C.POINTER(CPartDef), C.c_int32]
    lib.bb_env_add_build.restype = C.c_int32
    lib.bb_env_reset.argtypes = [
        C.c_void_p, C.c_int32, C.c_int32, C.c_int32, C.c_int32, C.c_int32, C.c_int32,
        C.c_float, C.c_float, C.c_float,
        C.POINTER(C.c_float), C.POINTER(C.c_float),
    ]
    lib.bb_env_coin_stats.argtypes = [C.c_void_p, C.POINTER(C.c_float)]
    lib.bb_env_script_batch.argtypes = [
        C.c_void_p, C.c_int32, C.POINTER(C.c_int32), C.POINTER(C.c_float),
    ]
    lib.bb_env_step_batch.argtypes = [
        C.c_void_p,
        C.POINTER(C.c_float), C.POINTER(C.c_float), C.c_float,
        C.POINTER(C.c_float), C.POINTER(C.c_float),
        C.POINTER(C.c_float), C.POINTER(C.c_float),
        C.POINTER(C.c_int32), C.POINTER(C.c_int32),
    ]
    return lib


LIB = _load_lib()
OBS_DIM = int(LIB.bb_obs_dim())
ACT_DIM = int(LIB.bb_act_dim())


def build_to_cparts(build):
    """Convert a JSON contraption spec into a topologically ordered CPartDef array."""
    parts = build["parts"]
    core = next(p for p in parts if p["shape"] == "core")
    ordered = [core]
    added = {core["id"]}
    while len(ordered) < len(parts):
        prog = False
        for p in parts:
            if p["id"] not in added and p.get("parent") in added:
                ordered.append(p)
                added.add(p["id"])
                prog = True
        if not prog:
            break
    idx_of = {p["id"]: i for i, p in enumerate(ordered)}
    arr = (CPartDef * len(ordered))()
    for i, p in enumerate(ordered):
        has_lim = 1 if (p.get("minA") is not None and p.get("maxA") is not None) else 0
        arr[i] = CPartDef(
            parent_idx=-1 if p is core else idx_of[p["parent"]],
            shape=SHAPE_MAP[p["shape"]],
            mat=MAT_MAP.get(p.get("mat", "wood"), 0),
            joint=JOINT_MAP.get(p.get("joint", "fixed"), 0),
            carry_boulder=1 if p.get("carry") == "boulder" else 0,
            has_limits=has_lim,
            w=float(p.get("w", 0.0)), h=float(p.get("h", 0.0)),
            ax=float(p.get("ax", 0.0)), ay=float(p.get("ay", 0.0)),
            bx=float(p.get("bx", 0.0)), by=float(p.get("by", 0.0)),
            angle_deg=float(p.get("angle", 0.0)), axis_deg=float(p.get("axis", 0.0)),
            min_a_deg=float(p.get("minA", 0.0)) if has_lim else 0.0,
            max_a_deg=float(p.get("maxA", 0.0)) if has_lim else 0.0,
            min_len=float(p.get("minLen", -24.0)), max_len=float(p.get("maxLen", 28.0)),
            rest_offset_deg=float(p.get("restOffset", 0.0)),
            k=float(p.get("k", 0.0)), damp=float(p.get("damp", 0.0)),
            torque=float(p.get("torque", 1.0)), force=float(p.get("force", 1.0)),
            speed=float(p.get("speed", 1.0)), strength=float(p.get("strength", 1.0)),
        )
    return arr


class VecContraptionsEnv:
    def __init__(self, builds, n_envs=64):
        self.builds = builds
        self.n_envs = n_envs
        self._ptr = LIB.bb_env_create(n_envs)
        for b in builds:
            arr = build_to_cparts(b)
            LIB.bb_env_add_build(self._ptr, arr, len(arr))
        self.obs_a = np.zeros((n_envs, OBS_DIM), dtype=np.float32)
        self.obs_b = np.zeros((n_envs, OBS_DIM), dtype=np.float32)
        self.rew_a = np.zeros(n_envs, dtype=np.float32)
        self.rew_b = np.zeros(n_envs, dtype=np.float32)
        self.done = np.zeros(n_envs, dtype=np.int32)
        self.winner = np.zeros(n_envs, dtype=np.int32)
        self._script_out = np.zeros((n_envs, ACT_DIM), dtype=np.float32)
        self._coin_stats = np.zeros((n_envs, 5), dtype=np.float32)

    def reset_one(self, env_idx, build_a, build_b, tier=0, solo=False, script_b=-1, dx0=0.0, ang0=0.0, dx1=0.0):
        solo_mode = int(solo) if isinstance(solo, int) else (1 if solo else 0)
        LIB.bb_env_reset(
            self._ptr, env_idx, build_a, build_b, tier, solo_mode, int(script_b),
            float(dx0), float(ang0), float(dx1),
            self.obs_a[env_idx].ctypes.data_as(C.POINTER(C.c_float)),
            self.obs_b[env_idx].ctypes.data_as(C.POINTER(C.c_float)),
        )

    def reset_all(self, builds_a, builds_b, tiers, solo=False, scripts_b=None):
        for i in range(self.n_envs):
            sb = -1 if scripts_b is None else int(scripts_b[i])
            self.reset_one(i, int(builds_a[i]), int(builds_b[i]), int(tiers[i]), solo=solo, script_b=sb)
        return self.obs_a, self.obs_b

    def coin_stats(self):
        LIB.bb_env_coin_stats(
            self._ptr,
            self._coin_stats.ctypes.data_as(C.POINTER(C.c_float)),
        )
        return self._coin_stats.copy()

    def script_batch(self, side, script_ids):
        sids = np.ascontiguousarray(script_ids, dtype=np.int32)
        LIB.bb_env_script_batch(
            self._ptr, int(side),
            sids.ctypes.data_as(C.POINTER(C.c_int32)),
            self._script_out.ctypes.data_as(C.POINTER(C.c_float)),
        )
        return self._script_out.copy()

    def step(self, act_a, act_b, shaping_w=1.0):
        aa = np.ascontiguousarray(act_a, dtype=np.float32)
        ab = np.ascontiguousarray(act_b, dtype=np.float32)
        LIB.bb_env_step_batch(
            self._ptr,
            aa.ctypes.data_as(C.POINTER(C.c_float)),
            ab.ctypes.data_as(C.POINTER(C.c_float)),
            float(shaping_w),
            self.obs_a.ctypes.data_as(C.POINTER(C.c_float)),
            self.obs_b.ctypes.data_as(C.POINTER(C.c_float)),
            self.rew_a.ctypes.data_as(C.POINTER(C.c_float)),
            self.rew_b.ctypes.data_as(C.POINTER(C.c_float)),
            self.done.ctypes.data_as(C.POINTER(C.c_int32)),
            self.winner.ctypes.data_as(C.POINTER(C.c_int32)),
        )
        return self.obs_a, self.obs_b, self.rew_a, self.rew_b, self.done, self.winner

    def close(self):
        if self._ptr:
            LIB.bb_env_free(self._ptr)
            self._ptr = None

    def __del__(self):
        self.close()


def load_roster():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "roster.json")) as f:
        return json.load(f)


def load_walkers():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "walkers.json")) as f:
        return json.load(f)
