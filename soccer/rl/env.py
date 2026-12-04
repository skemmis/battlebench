"""ctypes binding to the standalone Rust vectorized physics soccer engine (bb_soccer)."""
import ctypes
import json
import os
import numpy as np

OBS_DIM = 134
ACT_DIM = 12

SHAPE_MAP = {"core": 0, "beam": 1, "block": 2, "wedge": 3}
MAT_MAP = {"wood": 0, "iron": 1, "rubber": 2}
JOINT_MAP = {"fixed": 0, "servo": 1}


class CPartDef(ctypes.Structure):
    _fields_ = [
        ("parent_idx", ctypes.c_int32),
        ("shape", ctypes.c_int32),
        ("mat", ctypes.c_int32),
        ("joint", ctypes.c_int32),
        ("w", ctypes.c_double),
        ("h", ctypes.c_double),
        ("ax", ctypes.c_double),
        ("ay", ctypes.c_double),
        ("bx", ctypes.c_double),
        ("by", ctypes.c_double),
        ("angle_deg", ctypes.c_double),
        ("min_a_deg", ctypes.c_double),
        ("max_a_deg", ctypes.c_double),
        ("torque", ctypes.c_double),
        ("speed", ctypes.c_double),
    ]


def _load_lib():
    here = os.path.dirname(os.path.abspath(__file__))
    lib_path = os.path.join(here, "..", "core", "target", "release", "libbb_soccer.so")
    lib = ctypes.CDLL(lib_path)
    lib.svec_create.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(CPartDef)]
    lib.svec_create.restype = ctypes.c_void_p
    lib.svec_destroy.argtypes = [ctypes.c_void_p]
    lib.svec_reset_one.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ]
    lib.svec_step.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_float,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.svec_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
    return lib


_LIB = None


def get_lib():
    global _LIB
    if _LIB is None:
        _LIB = _load_lib()
    return _LIB


def load_players(json_path=None):
    if json_path is None:
        json_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "players.json")
    with open(json_path) as f:
        return json.load(f)


def encode_players(players):
    counts = []
    flat = []
    for p in players:
        parts = p["parts"]
        counts.append(len(parts))
        id_to_idx = {pt["id"]: i for i, pt in enumerate(parts)}
        for pt in parts:
            parent_idx = id_to_idx[pt["parent"]] if pt.get("parent") else -1
            flat.append(CPartDef(
                parent_idx=parent_idx,
                shape=SHAPE_MAP[pt.get("shape", "beam")],
                mat=MAT_MAP[pt.get("mat", "wood")],
                joint=JOINT_MAP[pt.get("joint", "fixed")],
                w=float(pt.get("w", 36.0)),
                h=float(pt.get("h", 10.0)),
                ax=float(pt.get("ax", 0.0)),
                ay=float(pt.get("ay", 0.0)),
                bx=float(pt.get("bx", 0.0)),
                by=float(pt.get("by", 0.0)),
                angle_deg=float(pt.get("angle", 0.0)),
                min_a_deg=float(pt.get("minA", -75.0)),
                max_a_deg=float(pt.get("maxA", 75.0)),
                torque=float(pt.get("torque", 2.0)),
                speed=float(pt.get("speed", 1.5)),
            ))
    c_counts = (ctypes.c_int32 * len(counts))(*counts)
    c_flat = (CPartDef * len(flat))(*flat)
    return len(counts), c_counts, c_flat


class VecSoccerEnv:
    def __init__(self, players, n_envs=64):
        self.lib = get_lib()
        self.n_envs = n_envs
        n_bots, c_counts, c_flat = encode_players(players)
        self.ptr = self.lib.svec_create(n_envs, n_bots, c_counts, c_flat)
        self.obs_a = np.zeros((n_envs, OBS_DIM), dtype=np.float32)
        self.obs_b = np.zeros((n_envs, OBS_DIM), dtype=np.float32)
        self.rew_a = np.zeros(n_envs, dtype=np.float32)
        self.rew_b = np.zeros(n_envs, dtype=np.float32)
        self.done = np.zeros(n_envs, dtype=np.uint8)
        self.winner = np.zeros(n_envs, dtype=np.int32)
        self._stats = np.zeros((n_envs, 6), dtype=np.float32)

    def reset_one(self, i, bot_a, bot_b=0, pitch=0, mode=1, seed=7):
        self.lib.svec_reset_one(
            self.ptr, i, int(bot_a), int(bot_b), int(pitch), int(mode), int(seed),
            self.obs_a[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.obs_b[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )

    def step(self, act_a, act_b, shaping_w=1.0):
        aa = np.ascontiguousarray(act_a, dtype=np.float32)
        ab = np.ascontiguousarray(act_b, dtype=np.float32)
        self.lib.svec_step(
            self.ptr,
            aa.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ab.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            float(shaping_w),
            self.obs_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.obs_b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.rew_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.rew_b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.done.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.winner.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return self.obs_a, self.obs_b, self.rew_a, self.rew_b, self.done, self.winner

    def stats(self):
        self.lib.svec_stats(self.ptr, self._stats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        return self._stats.copy()

    def close(self):
        if getattr(self, "ptr", None):
            self.lib.svec_destroy(self.ptr)
            self.ptr = None

    def __del__(self):
        self.close()
