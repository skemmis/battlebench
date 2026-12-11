"""Python ctypes bridge to Rust Interactive Fluid Soccer Engine v2 & V4 (bb_fluid_team)."""
import ctypes
import json
import os
import numpy as np

# Legacy v2 constants (DO NOT CHANGE — required by legacy callers)
CORTEX_OBS_DIM = 48
CORTEX_ACT_DIM = 8
GLOBAL_STATE_DIM = 68
SEG_OBS_DIM = 20
MSG_DIM = 2

# V4 Engine Constants (PROJECT.md § 6.1–6.4)
MAX_MOTORS = 28
MAX_SEG_H = 48
CORTEX_V4_OBS_DIM = 76
CORTEX_V4_ACT_DIM = 11
GLOBAL_V4_DIM = 88
STATS_V4_DIM = 16
S1_HEAD_OBS_DIM = 14        # Matches LocalFluidPolicy(seg_obs_dim=20, head_obs_dim=14)
S1_TELEM_DIM = 8            # [x, y, a, v_fwd, v_lat, w, d_wall_bevel, speed]

# Match Modes (PROJECT.md § 6.4)
MODE_S1_AGILITY = 0         # Solo agility drill inside core_team (SUB=3/ITER=8)
MODE_DRILL_1V0 = 1          # 1v0 solo striker 4-slice drill (15s cap, ends on 1st goal)
MODE_DUEL_1V1 = 2           # 1v1 duel + fuel pads (30s cap, 5-goal mercy)
MODE_MATCH_2V2 = 3          # 2v2 (or NvN) full match + fuel pads (45s cap, 5-goal mercy)

# Tactical Scenarios (tvec_reset_scenario, scenario_id in 0..6)
SCENARIO_STANDARD = 0
SCENARIO_CORNER_TRAP = 1
SCENARIO_BALL_BEHIND = 2
SCENARIO_CLUTCH_TIED = 3
SCENARIO_ASYMMETRIC_ENDGAME = 4
SCENARIO_BREAKAWAY_SAVE = 5
SCENARIO_LOW_FUEL = 6

# Team Protocol Versions (for mixed-protocol Blue=v4 vs Red=v2)
PROTO_V2 = 2
PROTO_V4 = 4

STATS_V4_NAMES = (
    "score_b", "score_r", "fuel_pickups", "limp_frac",
    "mean_light", "orb_hits", "opp_hits", "mean_fuel",
    "wall_stuck_b", "wall_stuck_r", "shots_on_target_b", "shots_on_target_r",
    "mean_spacing_b", "role_depth_diff_b", "pass_chains_b", "orb_adv_pct_b",
)

FALLBACK_MAP = {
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

        # --- Legacy v2 C ABI (preserved 100% untouched) ---
        lib.tvec_create.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            i32p, ctypes.POINTER(CSegDef), ctypes.c_int32, f32p, ctypes.c_int32,
        ]
        lib.tvec_create.restype = ctypes.c_void_p
        lib.tvec_free.argtypes = [ctypes.c_void_p]
        lib.tvec_reset_one.argtypes = [ctypes.c_void_p, ctypes.c_int32, i32p, ctypes.c_uint64, f32p, f32p]
        lib.tvec_step.argtypes = [ctypes.c_void_p, f32p, ctypes.c_float, f32p, f32p, f32p, i32p, i32p]
        lib.tvec_stats.argtypes = [ctypes.c_void_p, f32p]

        # --- V4 Match / Curriculum / Mixed-Protocol C ABI ---
        lib.tvec_create_v4.argtypes = [
            ctypes.c_int32,               # n_envs
            ctypes.c_int32,               # n_per_team
            ctypes.c_int32,               # mode
            ctypes.c_int32,               # blue_proto (4 or 2)
            ctypes.c_int32,               # red_proto (4 or 2)
            ctypes.c_int32,               # n_bots
            i32p,                         # part_counts
            ctypes.POINTER(CSegDef),      # parts_flat
            ctypes.c_int32,               # seg_h_v4
            f32p,                         # w_flat_v4
            ctypes.c_int32,               # w_stride_v4
            ctypes.c_int32,               # seg_h_v2 (0 if unused)
            f32p,                         # w_flat_v2 (NULL if unused)
            ctypes.c_int32,               # w_stride_v2 (0 if unused)
        ]
        lib.tvec_create_v4.restype = ctypes.c_void_p

        lib.tvec_set_team_protocol.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ]

        lib.tvec_reset_scenario.argtypes = [
            ctypes.c_void_p,              # ptr
            ctypes.c_int32,               # env_idx
            i32p,                         # bot_ids
            ctypes.c_int32,               # scenario_id
            ctypes.c_uint64,              # seed
            f32p,                         # out_obs_v4 (n_agents * 76)
            f32p,                         # out_gstate_v4 (2 * 88)
        ]

        lib.tvec_step_v4.argtypes = [
            ctypes.c_void_p,              # ptr
            f32p,                         # acts_v4 (n_envs * n_agents * 11)
            ctypes.c_float,               # shaping_w
            f32p,                         # obs_v4_out (n_envs * n_agents * 76)
            f32p,                         # gstate_v4_out (n_envs * 2 * 88)
            f32p,                         # rew_out (n_envs * n_agents)
            i32p,                         # done_out (n_envs)
            i32p,                         # win_out (n_envs)
            i32p,                         # kickoff_out (n_envs)
        ]

        lib.tvec_stats_v4.argtypes = [
            ctypes.c_void_p,              # ptr
            f32p,                         # stats_out (n_envs * 16)
        ]

        # --- Mode 0: Stage-1 Agility Drill C ABI (M2 train_s1_v2.py & certify_swimmers.py) ---
        lib.tvec_s1_create.argtypes = [
            ctypes.c_int32,               # n_envs
            ctypes.c_int32,               # n_bots
            i32p,                         # part_counts
            ctypes.POINTER(CSegDef),      # parts_flat
        ]
        lib.tvec_s1_create.restype = ctypes.c_void_p
        lib.tvec_s1_free.argtypes = [ctypes.c_void_p]
        lib.tvec_s1_reset_one.argtypes = [
            ctypes.c_void_p,              # ptr
            ctypes.c_int32,               # env_idx
            ctypes.c_int32,               # bot_id
            ctypes.c_int32,               # task_id
            ctypes.c_uint64,              # seed
            f32p,                         # out_seg_obs (MAX_MOTORS * 20)
            f32p,                         # out_head_obs (14)
        ]
        lib.tvec_s1_step.argtypes = [
            ctypes.c_void_p,              # ptr
            f32p,                         # motor_acts (n_envs * MAX_MOTORS)
            f32p,                         # ext_cmds (NULL or n_envs * 4)
            f32p,                         # out_seg_obs (n_envs * MAX_MOTORS * 20)
            f32p,                         # out_head_obs (n_envs * 14)
            f32p,                         # out_rew (n_envs)
            i32p,                         # out_done (n_envs)
            f32p,                         # out_telem (n_envs * 8)
        ]
        _LIB = lib
    return _LIB


def load_organisms_and_brains(prefer_v2=False, trained_dir=None):
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "organisms.json")) as f:
        orgs = json.load(f)
    tdir = trained_dir or os.path.join(here, "..", "trained")
    brains = []
    for org in orgs:
        name = org["name"]
        fb = FALLBACK_MAP.get(name, "Paramecium")
        candidates = []
        if prefer_v2:
            candidates.append(os.path.join(tdir, f"{name}_s1_v2.json"))
            candidates.append(os.path.join(tdir, f"{fb}_s1_v2.json"))
        candidates.append(os.path.join(tdir, f"{name}_s1.json"))
        candidates.append(os.path.join(tdir, f"{fb}_s1.json"))
        candidates.append(os.path.join(tdir, "Paramecium_s1.json"))
        chosen = next((p for p in candidates if os.path.exists(p)), candidates[-1])
        with open(chosen) as f:
            b = json.load(f)
        b.setdefault("format_version", 2 if chosen.endswith("_s1_v2.json") else 1)
        brains.append(b)
    return orgs, brains


def build_prop_topology(org):
    servos = [pt for pt in org["parts"] if pt.get("joint") == "servo" and int(pt.get("role", 0)) == 0]
    id_to_mi = {pt["id"]: i for i, pt in enumerate(servos)}
    M = min(len(servos), MAX_MOTORS)
    up_idx = np.full(MAX_MOTORS, -1, dtype=np.int64)
    dn_idx = np.full(MAX_MOTORS, -1, dtype=np.int64)
    mask = np.zeros(MAX_MOTORS, dtype=np.float32)
    for mi, pt in enumerate(servos[:MAX_MOTORS]):
        mask[mi] = 1.0
        u, d = pt.get("upNeighbor"), pt.get("dnNeighbor")
        if u in id_to_mi:
            up_idx[mi] = id_to_mi[u]
        if d in id_to_mi:
            dn_idx[mi] = id_to_mi[d]
    return M, mask, up_idx, dn_idx


def pack_brains(brains):
    max_h = max(int(b["seg_hidden"]) for b in brains)
    assert 1 <= max_h <= MAX_SEG_H, f"seg_hidden {max_h} out of range 1..={MAX_SEG_H}"
    in_dim = SEG_OBS_DIM + 2 * MSG_DIM
    flats = []
    for b in brains:
        hb = int(b["seg_hidden"])
        assert 1 <= hb <= max_h, f"Invalid brain seg_hidden {hb} (max_h={max_h})"
        w_fc_src = np.asarray(b["w_fc"], dtype=np.float32).reshape(hb, in_dim)
        b_fc_src = np.asarray(b["b_fc"], dtype=np.float32).reshape(hb)
        w_ih_src = np.asarray(b["w_ih"], dtype=np.float32).reshape(3 * hb, hb)
        b_ih_src = np.asarray(b["b_ih"], dtype=np.float32).reshape(3 * hb)
        w_hh_src = np.asarray(b["w_hh"], dtype=np.float32).reshape(3 * hb, hb)
        b_hh_src = np.asarray(b["b_hh"], dtype=np.float32).reshape(3 * hb)
        w_act_src = np.asarray(b["w_act"], dtype=np.float32).reshape(hb)
        b_act_src = np.asarray(b["b_act"], dtype=np.float32).reshape(1)
        w_msg_src = np.asarray(b["w_msg"], dtype=np.float32).reshape(MSG_DIM, hb)
        b_msg_src = np.asarray(b["b_msg"], dtype=np.float32).reshape(MSG_DIM)

        if hb == max_h:
            w_fc, b_fc = w_fc_src, b_fc_src
            w_ih, b_ih = w_ih_src, b_ih_src
            w_hh, b_hh = w_hh_src, b_hh_src
            w_act, b_act = w_act_src, b_act_src
            w_msg, b_msg = w_msg_src, b_msg_src
        else:
            w_fc = np.zeros((max_h, in_dim), dtype=np.float32)
            w_fc[:hb, :] = w_fc_src
            b_fc = np.zeros((max_h,), dtype=np.float32)
            b_fc[:hb] = b_fc_src

            w_ih = np.zeros((3 * max_h, max_h), dtype=np.float32)
            b_ih = np.zeros((3 * max_h,), dtype=np.float32)
            w_hh = np.zeros((3 * max_h, max_h), dtype=np.float32)
            b_hh = np.zeros((3 * max_h,), dtype=np.float32)
            for g in range(3):
                w_ih[g * max_h : g * max_h + hb, :hb] = w_ih_src[g * hb : (g + 1) * hb, :hb]
                b_ih[g * max_h : g * max_h + hb] = b_ih_src[g * hb : (g + 1) * hb]
                w_hh[g * max_h : g * max_h + hb, :hb] = w_hh_src[g * hb : (g + 1) * hb, :hb]
                b_hh[g * max_h : g * max_h + hb] = b_hh_src[g * hb : (g + 1) * hb]

            w_act = np.zeros((max_h,), dtype=np.float32)
            w_act[:hb] = w_act_src
            b_act = b_act_src

            w_msg = np.zeros((MSG_DIM, max_h), dtype=np.float32)
            w_msg[:, :hb] = w_msg_src
            b_msg = b_msg_src

        parts = [
            w_fc.reshape(-1), b_fc.reshape(-1),
            w_ih.reshape(-1), b_ih.reshape(-1),
            w_hh.reshape(-1), b_hh.reshape(-1),
            w_act.reshape(-1), b_act.reshape(-1),
            w_msg.reshape(-1), b_msg.reshape(-1),
        ]
        flats.append(np.concatenate(parts))
    arr = np.ascontiguousarray(np.stack(flats, axis=0), dtype=np.float32)
    return max_h, arr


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
    """Legacy v2 environment wrapper (preserved 100% backwards-compatible)."""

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
        if getattr(self, "ptr", None):
            self.lib.tvec_free(self.ptr)
            self.ptr = None

    def __del__(self):
        self.close()


class VecTeamFluidEnvV4:
    """V4 multi-mode, multi-scenario, mixed-protocol bridge to Rust bb_fluid_team (rayon)."""

    def __init__(
        self,
        orgs,
        brains,
        n_envs=32,
        n_per_team=2,
        mode=MODE_MATCH_2V2,
        blue_proto=PROTO_V4,
        red_proto=PROTO_V4,
        brains_v2_legacy=None,
    ):
        self.lib = _get_lib()
        self.n_envs = int(n_envs)
        self.mode = int(mode)
        if self.mode == MODE_S1_AGILITY:
            raise ValueError("Use VecS1AgilityEnv for MODE_S1_AGILITY")
        self.n_per_team = 1 if self.mode in (MODE_DRILL_1V0, MODE_DUEL_1V1) else int(n_per_team)
        self.n_agents = 1 if self.mode == MODE_DRILL_1V0 else self.n_per_team * 2
        self.blue_proto = int(blue_proto)
        self.red_proto = int(red_proto)

        counts, c_arr = pack_orgs(orgs)
        seg_h_v4, w_arr_v4 = pack_brains(brains)
        if brains_v2_legacy is not None:
            seg_h_v2, w_arr_v2 = pack_brains(brains_v2_legacy)
            w_v2_ptr = w_arr_v2.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            w_v2_stride = int(w_arr_v2.shape[1])
        else:
            seg_h_v2, w_arr_v2 = 0, None
            w_v2_ptr = ctypes.POINTER(ctypes.c_float)()  # NULL -> Rust reuses v4 brains
            w_v2_stride = 0

        self._keep = (counts, c_arr, w_arr_v4, w_arr_v2)
        self.ptr = self.lib.tvec_create_v4(
            self.n_envs, self.n_per_team, self.mode,
            self.blue_proto, self.red_proto,
            len(orgs),
            counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            c_arr,
            seg_h_v4,
            w_arr_v4.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(w_arr_v4.shape[1]),
            seg_h_v2,
            w_v2_ptr,
            w_v2_stride,
        )
        self.obs = np.zeros((self.n_envs, self.n_agents, CORTEX_V4_OBS_DIM), dtype=np.float32)
        self.g_state = np.zeros((self.n_envs, 2, GLOBAL_V4_DIM), dtype=np.float32)
        self.rew = np.zeros((self.n_envs, self.n_agents), dtype=np.float32)
        self.done = np.zeros((self.n_envs,), dtype=np.int32)
        self.win = np.zeros((self.n_envs,), dtype=np.int32)
        self.kickoff = np.zeros((self.n_envs,), dtype=np.int32)
        self._st = np.zeros((self.n_envs, STATS_V4_DIM), dtype=np.float32)

    def set_team_protocol(self, env_i, blue_proto, red_proto):
        self.lib.tvec_set_team_protocol(self.ptr, int(env_i), int(blue_proto), int(red_proto))

    def reset_scenario(self, env_i, bot_ids, scenario_id=SCENARIO_STANDARD, seed=7):
        ids = np.ascontiguousarray(bot_ids, dtype=np.int32)
        assert len(ids) == self.n_agents, f"Expected {self.n_agents} bot_ids, got {len(ids)}"
        self.lib.tvec_reset_scenario(
            self.ptr, int(env_i),
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(scenario_id), int(seed),
            self.obs[env_i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.g_state[env_i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )

    def reset_one(self, env_i, bot_ids, seed=7):
        """Convenience alias for reset_scenario(..., scenario_id=0)."""
        self.reset_scenario(env_i, bot_ids, scenario_id=SCENARIO_STANDARD, seed=seed)

    def step_v4(self, acts, shaping_w=1.0):
        a = np.ascontiguousarray(acts, dtype=np.float32)
        assert a.shape == (self.n_envs, self.n_agents, CORTEX_V4_ACT_DIM), f"Bad acts shape {a.shape}"
        self.lib.tvec_step_v4(
            self.ptr,
            a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            float(shaping_w),
            self.obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.g_state.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.rew.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.done.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.win.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.kickoff.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return self.obs, self.g_state, self.rew, self.done, self.win, self.kickoff

    def step(self, acts, shaping_w=1.0):
        return self.step_v4(acts, shaping_w=shaping_w)

    def stats_v4(self):
        self.lib.tvec_stats_v4(self.ptr, self._st.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        return self._st.copy()

    def close(self):
        if getattr(self, "ptr", None):
            self.lib.tvec_free(self.ptr)
            self.ptr = None

    def __del__(self):
        self.close()


class VecS1AgilityEnv:
    """Mode-0 Stage-1 agile swimmer environment inside core_team (SUB=3/ITER=8)."""

    def __init__(self, orgs, n_envs=48):
        self.lib = _get_lib()
        self.n_envs = int(n_envs)
        counts, c_arr = pack_orgs(orgs)
        self._keep = (counts, c_arr)
        self.ptr = self.lib.tvec_s1_create(
            self.n_envs, len(orgs),
            counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            c_arr,
        )
        self.seg_obs = np.zeros((self.n_envs, MAX_MOTORS, SEG_OBS_DIM), dtype=np.float32)
        self.head_obs = np.zeros((self.n_envs, S1_HEAD_OBS_DIM), dtype=np.float32)
        self.rew = np.zeros((self.n_envs,), dtype=np.float32)
        self.done = np.zeros((self.n_envs,), dtype=np.int32)
        self.telem = np.zeros((self.n_envs, S1_TELEM_DIM), dtype=np.float32)

    def reset_one(self, env_i, bot_id, seed=7, task_id=0):
        self.lib.tvec_s1_reset_one(
            self.ptr, int(env_i), int(bot_id), int(task_id), int(seed),
            self.seg_obs[env_i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.head_obs[env_i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )

    def step(self, motor_acts, cmds=None):
        ma = np.ascontiguousarray(motor_acts, dtype=np.float32)
        assert ma.shape == (self.n_envs, MAX_MOTORS), f"Bad motor_acts shape {ma.shape}"
        if cmds is not None:
            cm = np.ascontiguousarray(cmds, dtype=np.float32)
            assert cm.shape == (self.n_envs, 4), f"Bad cmds shape {cm.shape}"
            cmd_ptr = cm.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            cmd_ptr = ctypes.POINTER(ctypes.c_float)()  # NULL -> internal multi-phase drill
        self.lib.tvec_s1_step(
            self.ptr,
            ma.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            cmd_ptr,
            self.seg_obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.head_obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.rew.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.done.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.telem.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return self.seg_obs, self.head_obs, self.rew, self.done, self.telem

    def close(self):
        if getattr(self, "ptr", None):
            self.lib.tvec_s1_free(self.ptr)
            self.ptr = None

    def __del__(self):
        self.close()
