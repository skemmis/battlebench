"""Python ctypes bridge to Rust 3v3/5v5 Interactive Fluid Soccer Engine v2 (bb_fluid_team)."""
import ctypes
import json
import os
import numpy as np

CORTEX_OBS_DIM = 48
CORTEX_ACT_DIM = 8
GLOBAL_STATE_DIM = 68
SEG_OBS_DIM = 20
MSG_DIM = 2


class CSegDef(ctypes.Structure):
    _fields_ = [
        ("shape", ctypes.c_int32),
        ("parent_idx", ctypes.c_int32),
        ("jtype", ctypes.c_int32),
        ("role", ctypes.c_int32),
        ("w", ctypes.c_float), ("h", ctypes.c_float), ("r", ctypes.c_float),
        ("ax", ctypes.c_float), ("ay", ctypes.c_float), ("bx", ctypes.c_float), ("by", ctypes.c_float),
        ("angle_deg", ctypes.c_float), ("min_deg", ctypes.c_float), ("max_deg", ctypes.c_float),
        ("torque", ctypes.c_float), ("speed", ctypes.c_float),
        ("density", ctypes.c_float), ("bounce", ctypes.c_float), ("grip", ctypes.c_float),
        ("flank", ctypes.c_float), ("chain_pos", ctypes.c_float), ("row_pos", ctypes.c_float), ("depth", ctypes.c_float),
        ("up_mi", ctypes.c_int32), ("dn_mi", ctypes.c_int32),
    ]


_LIB = None


def _get_lib():
    global _LIB
    if _LIB is None:
        here = os.path.dirname(os.path.abspath(__file__))
        so = os.path.join(here, "..", "core_team", "target", "release", "libbb_fluid_team.so")
        lib = ctypes.CDLL(so)
        f32p = ctypes.POINTER(ctypes.c_float)
        i32p = ctypes.POINTER(ctypes.c_int32)
        lib.tvec_create.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            i32p, ctypes.POINTER(CSegDef), ctypes.c_int32, f32p, ctypes.c_int32,
        ]
        lib.tvec_create.restype = ctypes.c_void_p
        lib.tvec_free.argtypes = [ctypes.c_void_p]
        lib.tvec_reset_one.argtypes = [ctypes.c_void_p, ctypes.c_int32, i32p, ctypes.c_uint64, f32p, f32p]
        lib.tvec_step.argtypes = [ctypes.c_void_p, f32p, ctypes.c_float, f32p, f32p, f32p, i32p, i32p]
        lib.tvec_stats.argtypes = [ctypes.c_void_p, f32p]
        _LIB = lib
    return _LIB


def load_organisms_and_brains():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "organisms.json")) as f:
        orgs = json.load(f)
    brains = []
    # For our 3 new cilia/fin-propelled interactive archetypes (Mantis, Thresher, Bulwark),
    # if a dedicated _s1.json isn't present yet, reuse our emergent Paramecium/Flatworm shared local cilia brain zero-shot!
    fallback_map = {
        "Mantis": "Flatworm",
        "Thresher": "Flatworm",
        "Bulwark": "Flatworm",
        "Barracuda": "Jellyfish",
        "Kraken": "Jellyfish",
        "Aegis": "Jellyfish",
        "Moray": "Serpent",
        "Mako": "Serpent",
        "Corsair": "Trident",
    }
    for org in orgs:
        p = os.path.join(here, "..", "trained", f"{org['name']}_s1.json")
        if not os.path.exists(p):
            fb = fallback_map.get(org["name"], "Paramecium")
            p = os.path.join(here, "..", "trained", f"{fb}_s1.json")
        with open(p) as f:
            brains.append(json.load(f))
    return orgs, brains


def pack_brains(brains):
    h = int(brains[0]["seg_hidden"])
    flats = []
    for b in brains:
        parts = [
            np.asarray(b["w_fc"], dtype=np.float32).reshape(-1),
            np.asarray(b["b_fc"], dtype=np.float32).reshape(-1),
            np.asarray(b["w_ih"], dtype=np.float32).reshape(-1),
            np.asarray(b["b_ih"], dtype=np.float32).reshape(-1),
            np.asarray(b["w_hh"], dtype=np.float32).reshape(-1),
            np.asarray(b["b_hh"], dtype=np.float32).reshape(-1),
            np.asarray(b["w_act"], dtype=np.float32).reshape(-1),
            np.asarray(b["b_act"], dtype=np.float32).reshape(-1),
            np.asarray(b["w_msg"], dtype=np.float32).reshape(-1),
            np.asarray(b["b_msg"], dtype=np.float32).reshape(-1),
        ]
        flats.append(np.concatenate(parts))
    arr = np.ascontiguousarray(np.stack(flats, axis=0), dtype=np.float32)
    return h, arr


def pack_orgs(orgs):
    counts = np.array([len(o["parts"]) for o in orgs], dtype=np.int32)
    flat = []
    for org in orgs:
        id_to_idx = {p["id"]: i for i, p in enumerate(org["parts"])}
        prop_servos = [p for p in org["parts"] if p.get("joint") == "servo" and int(p.get("role", 0)) == 0]
        id_to_mi = {p["id"]: i for i, p in enumerate(prop_servos)}
        for p in org["parts"]:
            j = p.get("joint", "none")
            jtype = 2 if j == "servo" else (1 if j == "fixed" else 0)
            role = int(p.get("role", 0))
            par = p.get("parent")
            p_idx = id_to_idx[par] if par in id_to_idx else -1
            up = p.get("upNeighbor")
            dn = p.get("dnNeighbor")
            up_mi = id_to_mi[up] if (role == 0 and up in id_to_mi) else -1
            dn_mi = id_to_mi[dn] if (role == 0 and dn in id_to_mi) else -1
            flat.append(CSegDef(
                0 if p.get("shape") == "cell" else 1,
                p_idx, jtype, role,
                float(p.get("w", 16)), float(p.get("h", 4)), float(p.get("r", 10)),
                float(p.get("ax", 0)), float(p.get("ay", 0)), float(p.get("bx", 0)), float(p.get("by", 0)),
                float(p.get("angle", 0)), float(p.get("minA", -65)), float(p.get("maxA", 65)),
                float(p.get("torque", 1.0)), float(p.get("speed", 2.0)),
                float(p.get("density", 1.0)), float(p.get("bounce", 0.55)), float(p.get("grip", 0.30)),
                float(p.get("flank", 0)), float(p.get("chainPos", 0)), float(p.get("rowPos", 0)), float(p.get("depth", 0)),
                up_mi, dn_mi,
            ))
    c_arr = (CSegDef * len(flat))(*flat)
    return counts, c_arr


class VecTeamFluidEnv:
    def __init__(self, orgs, brains, n_envs=20, n_per_team=3):
        self.lib = _get_lib()
        self.n_envs = n_envs
        self.n_per_team = n_per_team
        self.n_agents = n_per_team * 2
        counts, c_arr = pack_orgs(orgs)
        seg_h, w_arr = pack_brains(brains)
        self._keep = (counts, c_arr, w_arr)
        self.ptr = self.lib.tvec_create(
            n_envs, n_per_team, len(orgs),
            counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            c_arr, seg_h,
            w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            w_arr.shape[1],
        )
        self.obs = np.zeros((n_envs, self.n_agents, CORTEX_OBS_DIM), dtype=np.float32)
        self.g_state = np.zeros((n_envs, 2, GLOBAL_STATE_DIM), dtype=np.float32)
        self.rew = np.zeros((n_envs, self.n_agents), dtype=np.float32)
        self.done = np.zeros((n_envs,), dtype=np.int32)
        self.win = np.zeros((n_envs,), dtype=np.int32)
        self._st = np.zeros((n_envs, 8), dtype=np.float32)

    def reset_one(self, env_i, bot_ids, seed):
        ids = np.ascontiguousarray(bot_ids, dtype=np.int32)
        self.lib.tvec_reset_one(
            self.ptr, int(env_i),
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(seed),
            self.obs[env_i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.g_state[env_i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )

    def step(self, acts, shaping_w=1.0):
        a = np.ascontiguousarray(acts, dtype=np.float32)
        self.lib.tvec_step(
            self.ptr,
            a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            float(shaping_w),
            self.obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.g_state.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.rew.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.done.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.win.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return self.obs, self.g_state, self.rew, self.done, self.win

    def stats(self):
        self.lib.tvec_stats(self.ptr, self._st.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        return self._st.copy()

    def close(self):
        if self.ptr:
            self.lib.tvec_free(self.ptr)
            self.ptr = None
