"""ctypes binding to the standalone Rust top-down anisotropic fluid engine (bb_fluid)."""
import ctypes
import json
import os
import numpy as np

MAX_MOTORS = 28
SEG_OBS_DIM = 20
HEAD_OBS_DIM = 14

SHAPE_MAP = {"cell": 0, "rod": 1}
JOINT_MAP = {"none": 0, "fixed": 1, "servo": 2}


class CSegDef(ctypes.Structure):
    _fields_ = [
        ("parent_idx", ctypes.c_int32),
        ("shape", ctypes.c_int32),
        ("joint", ctypes.c_int32),
        ("role", ctypes.c_int32),
        ("r", ctypes.c_double),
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
        ("density", ctypes.c_double),
        ("flank", ctypes.c_double),
        ("chain_pos", ctypes.c_double),
        ("row_pos", ctypes.c_double),
        ("depth", ctypes.c_double),
    ]


def _load_lib():
    here = os.path.dirname(os.path.abspath(__file__))
    lib_path = os.path.join(here, "..", "core", "target", "release", "libbb_fluid.so")
    lib = ctypes.CDLL(lib_path)
    lib.fvec_create.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(CSegDef)]
    lib.fvec_create.restype = ctypes.c_void_p
    lib.fvec_destroy.argtypes = [ctypes.c_void_p]
    lib.fvec_reset_one.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ]
    lib.fvec_step.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_float,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.fvec_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
    return lib


_LIB = None


def get_lib():
    global _LIB
    if _LIB is None:
        _LIB = _load_lib()
    return _LIB


def load_organisms(json_path=None):
    if json_path is None:
        json_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "organisms.json")
    with open(json_path) as f:
        return json.load(f)


def build_topology(org):
    """Extract propulsor motor count M, active mask, and upstream/downstream neighbor motor index tables."""
    servos = [pt for pt in org["parts"] if pt.get("joint") == "servo" and int(pt.get("role", 0)) == 0]
    id_to_mi = {pt["id"]: i for i, pt in enumerate(servos)}
    M = len(servos)
    up_idx = np.full(MAX_MOTORS, -1, dtype=np.int64)
    dn_idx = np.full(MAX_MOTORS, -1, dtype=np.int64)
    mask = np.zeros(MAX_MOTORS, dtype=np.float32)
    for mi, pt in enumerate(servos[:MAX_MOTORS]):
        mask[mi] = 1.0
        u = pt.get("upNeighbor")
        d = pt.get("dnNeighbor")
        if u in id_to_mi:
            up_idx[mi] = id_to_mi[u]
        if d in id_to_mi:
            dn_idx[mi] = id_to_mi[d]
    return M, mask, up_idx, dn_idx


def encode_organisms(orgs):
    counts, flat = [], []
    for org in orgs:
        parts = org["parts"]
        counts.append(len(parts))
        id_to_idx = {pt["id"]: i for i, pt in enumerate(parts)}
        for pt in parts:
            par_i = id_to_idx[pt["parent"]] if pt.get("parent") else -1
            flat.append(CSegDef(
                parent_idx=par_i,
                shape=SHAPE_MAP[pt.get("shape", "rod")],
                joint=JOINT_MAP[pt.get("joint", "none")],
                role=int(pt.get("role", 0)),
                r=float(pt.get("r", 12.0)),
                w=float(pt.get("w", 16.0)),
                h=float(pt.get("h", 4.0)),
                ax=float(pt.get("ax", 0.0)),
                ay=float(pt.get("ay", 0.0)),
                bx=float(pt.get("bx", 0.0)),
                by=float(pt.get("by", 0.0)),
                angle_deg=float(pt.get("angle", 0.0)),
                min_a_deg=float(pt.get("minA", -65.0)),
                max_a_deg=float(pt.get("maxA", 65.0)),
                torque=float(pt.get("torque", 1.0)),
                speed=float(pt.get("speed", 2.0)),
                density=float(pt.get("density", 1.0)),
                flank=float(pt.get("flank", 0.0)),
                chain_pos=float(pt.get("chainPos", 0.0)),
                row_pos=float(pt.get("rowPos", 0.0)),
                depth=float(pt.get("depth", 0.0)),
            ))
    return len(counts), (ctypes.c_int32 * len(counts))(*counts), (CSegDef * len(flat))(*flat)


class VecFluidEnv:
    def __init__(self, orgs, n_envs=64):
        self.lib = get_lib()
        self.n_envs = n_envs
        n_bots, c_counts, c_flat = encode_organisms(orgs)
        self.ptr = self.lib.fvec_create(n_envs, n_bots, c_counts, c_flat)
        self.seg_a = np.zeros((n_envs, MAX_MOTORS, SEG_OBS_DIM), dtype=np.float32)
        self.head_a = np.zeros((n_envs, HEAD_OBS_DIM), dtype=np.float32)
        self.seg_b = np.zeros((n_envs, MAX_MOTORS, SEG_OBS_DIM), dtype=np.float32)
        self.head_b = np.zeros((n_envs, HEAD_OBS_DIM), dtype=np.float32)
        self.rew_a = np.zeros(n_envs, dtype=np.float32)
        self.rew_b = np.zeros(n_envs, dtype=np.float32)
        self.done = np.zeros(n_envs, dtype=np.uint8)
        self.winner = np.zeros(n_envs, dtype=np.int32)
        self._stats = np.zeros((n_envs, 4), dtype=np.float32)

    def reset_one(self, i, bot_a, bot_b=0, mode=1, seed=7):
        self.lib.fvec_reset_one(
            self.ptr, i, int(bot_a), int(bot_b), int(mode), int(seed),
            self.seg_a[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.head_a[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.seg_b[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.head_b[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )

    def step(self, act_a, act_b, shaping_w=1.0):
        aa = np.ascontiguousarray(act_a, dtype=np.float32)
        ab = np.ascontiguousarray(act_b, dtype=np.float32)
        self.lib.fvec_step(
            self.ptr,
            aa.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ab.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            float(shaping_w),
            self.seg_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.head_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.seg_b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.head_b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.rew_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.rew_b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.done.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.winner.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return self.seg_a, self.head_a, self.seg_b, self.head_b, self.rew_a, self.rew_b, self.done, self.winner

    def stats(self):
        self.lib.fvec_stats(self.ptr, self._stats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        return self._stats.copy()

    def close(self):
        if getattr(self, "ptr", None):
            self.lib.fvec_destroy(self.ptr)
            self.ptr = None

    def __del__(self):
        self.close()
