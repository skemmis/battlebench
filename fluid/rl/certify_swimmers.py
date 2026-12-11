#!/usr/bin/env python3
"""Automated Stage-1 v2 Swimmer Polarity, Agility & Rust<->JS Parity Certifier.

Enforces all 8 zero-loophole certification gates (PROJECT.md § 6.6 #4, M2 F11):
  Gate 0: Schema, anti-fallback-masking for trained species, compact float64 _r4 format
  Gate 1: Straight sprint     (v_fwd >= 40.0 px/s & net disp >= 50.0 px)
  Gate 2: Pivot Right (+yaw)  (w >= +1.5 rad/s & cum_a >= +pi in <= 2.5s)
  Gate 3: Pivot Left (-yaw)   (w <= -1.5 rad/s & cum_a <= -pi in <= 2.5s)
  Gate 4: Active Stop / Brake (pre_speed > 30, speed@1.2s < 15, hold@1.2..1.6s < 15, min_d_wall > 45)
  Gate 5: Reverse             (v_fwd <= -15.0 px/s & net disp <= -20.0 px)
  Gate 6a: Wall-Escape Straight (all 4 straight walls, init_d_wall < 60, wn_fwd < -0.5 -> d_wall > 80)
  Gate 6b: Wall-Escape Corner   (all 4 45-deg bevels, init_d_wall < 60, wn_fwd < -0.5 -> d_wall > 80)
  Gate 7: Native Rust VecTeamFluidEnvV4 execution & optional Node.js Rust<->JS parity (< 1e-5)

Usage:
  python fluid/rl/certify_swimmers.py --all --verify-js
  python fluid/rl/certify_swimmers.py --species 16,18,12 --verify-js --out-json /tmp/cert.json
  python fluid/rl/certify_swimmers.py --species 16 --json-path /tmp/candidate_s1_v2.json
"""
import os

# Mandatory single-thread BLAS/OpenMP before numpy import to avoid Rayon spin contention on 2 vCPUs.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import math
import subprocess
import sys
import time

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
FLUID_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
DEFAULT_TRAINED_DIR = os.path.join(FLUID_DIR, "trained")
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from team_env import (
    CORTEX_V4_ACT_DIM,
    FALLBACK_MAP,
    MAX_MOTORS,
    MAX_SEG_H,
    MODE_DRILL_1V0,
    MSG_DIM,
    PROTO_V4,
    SCENARIO_STANDARD,
    SEG_OBS_DIM,
    VecS1AgilityEnv,
    VecTeamFluidEnvV4,
    build_prop_topology,
)

# Roster definitions
TRAINED_SPECIES_IDS = [16, 18, 12, 0, 1, 2, 3]
FALLBACK_SPECIES_IDS = [4, 5, 6, 15]
ALL_CERT_SPECIES_IDS = TRAINED_SPECIES_IDS + FALLBACK_SPECIES_IDS

# Empirically verified default certifier seeds (disjoint from test_m2_swimmers unseen 1000+ seeds)
DEFAULT_OPEN_TRIALS = [(1, 1), (0, 8), (0, 17)]
DEFAULT_STRAIGHT_WALL_SEEDS = [4, 5, 9, 15]
DEFAULT_CORNER_SEEDS = [1, 4, 6, 7]

# Unseen test seeds exported for test_m2_swimmers.py
UNSEEN_OPEN_TRIALS = [(0, 1003), (0, 1006), (0, 1010)]
UNSEEN_STRAIGHT_WALL_SEEDS = [1018, 1023, 1033, 1060]
UNSEEN_CORNER_SEEDS = [1001, 1002, 1010, 1018]

THRESHOLDS = {
    "straight_vfwd_min": 40.0,
    "straight_disp_min": 50.0,
    "pivot_r_w_min": 1.5,
    "pivot_l_w_max": -1.5,
    "pivot_cum_angle_min": float(math.pi),
    "stop_pre_speed_min": 30.0,
    "stop_speed_max": 15.0,
    "stop_min_d_wall": 45.0,
    "reverse_vfwd_max": -15.0,
    "reverse_disp_max": -20.0,
    "wall_init_d_max": 60.0,
    "wall_init_wn_fwd_max": -0.5,
    "wall_escape_d_min": 80.0,
    "hot_brk_speed_max": 15.0,
    "hot_rev_vfwd_max": -15.0,
    "hot_pivr_w_min": 1.5,
    "hot_pivl_w_max": -1.5,
    "hot_str2_vfwd_min": 40.0,
    "hot_half_vfwd_min": 10.0,
    "hot_arc_vfwd_min": 25.0,
    "hot_arc_w_min": 0.8,
    "js_parity_max_diff": 1e-5,
    "seg_hidden_min": 14,
    "seg_hidden_max": 24,
    "max_file_bytes": 60_000,
    "r4_tol": 1e-9,
}

ARENA_W = 1280.0
ARENA_H = 720.0
ARENA_MARGIN = 30.0
ARENA_BEVEL = 110.0

WEIGHT_KEYS = (
    "w_fc", "b_fc", "w_ih", "b_ih", "w_hh", "b_hh",
    "w_act", "b_act", "w_msg", "b_msg",
)


def load_organisms():
    with open(os.path.join(THIS_DIR, "organisms.json")) as f:
        return json.load(f)


def get_sym_signs(org):
    """Return float32 array (MAX_MOTORS,) of sym signs (-1 if flank < 0 else +1) for propulsor servos."""
    servos = [pt for pt in org["parts"] if pt.get("joint") == "servo" and int(pt.get("role", 0)) == 0]
    sym = np.ones(MAX_MOTORS, dtype=np.float32)
    for mi, pt in enumerate(servos[:MAX_MOTORS]):
        sym[mi] = -1.0 if float(pt.get("flank", 0.0)) < 0.0 else 1.0
    return sym


def _sigmoid_f32(x):
    # Numerically safe float32 sigmoid matching Rust 1 / (1 + exp(-x))
    x32 = np.clip(x, np.float32(-60.0), np.float32(60.0)).astype(np.float32)
    return (np.float32(1.0) / (np.float32(1.0) + np.exp(-x32))).astype(np.float32)


class BatchedLocalNetStepper:
    """Exact f32 batched mirror of Rust LocalBrainWeights::step and JS localnet.js."""

    def __init__(self, w_dict, org, batch_size):
        self.B = int(batch_size)
        self.H = int(w_dict["seg_hidden"])
        self.S = int(w_dict.get("seg_obs_dim", SEG_OBS_DIM))
        self.D = int(w_dict.get("msg_dim", MSG_DIM))
        self.IN = self.S + 2 * self.D

        M, mask, up_idx, dn_idx = build_prop_topology(org)
        self.M = int(M)
        self.mask = mask[:M].astype(np.float32)
        self.sym = get_sym_signs(org)[:M]

        self.up_valid = (up_idx[:M] >= 0)
        self.dn_valid = (dn_idx[:M] >= 0)
        self.up_safe = np.where(self.up_valid, up_idx[:M], 0).astype(np.int64)
        self.dn_safe = np.where(self.dn_valid, dn_idx[:M], 0).astype(np.int64)
        self.up_mask = self.up_valid.astype(np.float32)[None, :, None]
        self.dn_mask = self.dn_valid.astype(np.float32)[None, :, None]

        H, IN, D = self.H, self.IN, self.D
        w_fc = np.asarray(w_dict["w_fc"], dtype=np.float32).reshape(H, IN)
        b_fc = np.asarray(w_dict["b_fc"], dtype=np.float32).reshape(H)
        w_ih = np.asarray(w_dict["w_ih"], dtype=np.float32).reshape(3 * H, H)
        b_ih = np.asarray(w_dict["b_ih"], dtype=np.float32).reshape(3 * H)
        w_hh = np.asarray(w_dict["w_hh"], dtype=np.float32).reshape(3 * H, H)
        b_hh = np.asarray(w_dict["b_hh"], dtype=np.float32).reshape(3 * H)
        w_act = np.asarray(w_dict["w_act"], dtype=np.float32).reshape(H)
        b_act = np.float32(np.asarray(w_dict["b_act"], dtype=np.float32).reshape(1)[0])
        w_msg = np.asarray(w_dict["w_msg"], dtype=np.float32).reshape(D, H)
        b_msg = np.asarray(w_dict["b_msg"], dtype=np.float32).reshape(D)

        self.w_fc_T = np.ascontiguousarray(w_fc.T, dtype=np.float32)
        self.b_fc = np.ascontiguousarray(b_fc, dtype=np.float32)
        self.w_ih_T = np.ascontiguousarray(w_ih.T, dtype=np.float32)
        self.b_ih = np.ascontiguousarray(b_ih, dtype=np.float32)
        self.w_hh_T = np.ascontiguousarray(w_hh.T, dtype=np.float32)
        self.b_hh = np.ascontiguousarray(b_hh, dtype=np.float32)
        self.w_act = np.ascontiguousarray(w_act, dtype=np.float32)
        self.b_act = b_act
        self.w_msg_T = np.ascontiguousarray(w_msg.T, dtype=np.float32)
        self.b_msg = np.ascontiguousarray(b_msg, dtype=np.float32)

        self.h = np.zeros((self.B, self.M, H), dtype=np.float32)
        self.msg = np.zeros((self.B, self.M, D), dtype=np.float32)
        self._x_in = np.zeros((self.B, self.M, IN), dtype=np.float32)
        self._out_act = np.zeros((self.B, MAX_MOTORS), dtype=np.float32)

    def reset(self, env_mask=None):
        if env_mask is None:
            self.h.fill(0.0)
            self.msg.fill(0.0)
        else:
            self.h[env_mask] = 0.0
            self.msg[env_mask] = 0.0

    def inject_cmd(self, seg_obs, cmds):
        """Overwrite seg_obs[:, :M, 10/11/12/14] in-place for exact 0-lag parity with step_decision_v4."""
        M = self.M
        seg_obs[:, :M, 10] = cmds[:, 0:1]
        seg_obs[:, :M, 11] = cmds[:, 1:2] * self.sym[None, :]
        seg_obs[:, :M, 12] = cmds[:, 2:3] * self.sym[None, :]
        seg_obs[:, :M, 14] = cmds[:, 3:4]

    def step(self, seg_obs):
        M, H, S, D = self.M, self.H, self.S, self.D
        x_in = self._x_in
        x_in[:, :, :S] = seg_obs[:, :M, :S]
        x_in[:, :, S : S + D] = self.msg[:, self.up_safe, :] * self.up_mask
        x_in[:, :, S + D : S + 2 * D] = self.msg[:, self.dn_safe, :] * self.dn_mask

        # Pre-GRU FC + tanh
        x_f = np.tanh(x_in @ self.w_fc_T + self.b_fc).astype(np.float32)

        # GRUCell [r, z, n] with separate b_ih, b_hh
        gi = (x_f @ self.w_ih_T + self.b_ih).astype(np.float32)
        gh = (self.h @ self.w_hh_T + self.b_hh).astype(np.float32)

        r = _sigmoid_f32(gi[:, :, :H] + gh[:, :, :H])
        z = _sigmoid_f32(gi[:, :, H : 2 * H] + gh[:, :, H : 2 * H])
        n = np.tanh(gi[:, :, 2 * H :] + r * gh[:, :, 2 * H :]).astype(np.float32)
        h_next = ((np.float32(1.0) - z) * n + z * self.h).astype(np.float32)
        self.h = h_next

        # Action head + synchronous next-step neighbor messages
        act_m = np.tanh(h_next @ self.w_act + self.b_act).astype(np.float32)
        next_msg = np.tanh(h_next @ self.w_msg_T + self.b_msg).astype(np.float32)
        self.msg = next_msg

        self._out_act.fill(0.0)
        self._out_act[:, :M] = act_m
        return self._out_act


def resolve_brain_path(org_name, trained_dir=None, require_dedicated=False, allow_v1=False):
    """Resolve Stage-1 v2 weight path with strict anti-fallback-masking for trained species."""
    tdir = trained_dir or DEFAULT_TRAINED_DIR
    dedicated_v2 = os.path.join(tdir, f"{org_name}_s1_v2.json")
    if os.path.exists(dedicated_v2):
        return dedicated_v2, False
    if require_dedicated:
        if allow_v1:
            dedicated_v1 = os.path.join(tdir, f"{org_name}_s1.json")
            if os.path.exists(dedicated_v1):
                return dedicated_v1, False
        return None, False

    fb = FALLBACK_MAP.get(org_name, "Paramecium")
    fb_v2 = os.path.join(tdir, f"{fb}_s1_v2.json")
    if os.path.exists(fb_v2):
        return fb_v2, True
    if allow_v1:
        for p, is_fb in (
            (os.path.join(tdir, f"{org_name}_s1.json"), False),
            (os.path.join(tdir, f"{fb}_s1.json"), True),
            (os.path.join(tdir, "Paramecium_s1.json"), True),
        ):
            if os.path.exists(p):
                return p, is_fb
    return None, True


def _iter_scalars(obj):
    if isinstance(obj, (list, tuple)):
        for x in obj:
            yield from _iter_scalars(x)
    else:
        yield obj


def _safe_int(val):
    """Safely parse an integer metadata field, rejecting bool, None, NaN/Inf, and non-integers."""
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            return None
        return int(val)
    if isinstance(val, str):
        try:
            return int(val.strip())
        except ValueError:
            return None
    return None


def validate_schema(brain_dict, path=None, allow_v1=False):
    """Gate 0: validate v2 schema, shapes, finiteness, non-degeneracy, compact _r4 format, size < 60 KB."""
    errors = []
    if not isinstance(brain_dict, dict):
        return {
            "passed": False, "fatal_schema": True, "format_version": 0, "seg_hidden": 0,
            "r4_ok": False, "file_bytes": 0, "errors": ["brain JSON is not a dict"],
        }

    fatal_schema = False

    fv_raw = brain_dict.get("format_version", 1)
    fv = _safe_int(fv_raw)
    if fv is None:
        errors.append(f"format_version={fv_raw!r} is not a valid integer")
        fv_out = 0
    else:
        fv_out = fv
        if not allow_v1 and fv != 2:
            errors.append(f"format_version={fv} != 2")

    s_dim_raw = brain_dict.get("seg_obs_dim", None)
    m_dim_raw = brain_dict.get("msg_dim", None)
    h_raw = brain_dict.get("seg_hidden", None)
    s_dim = _safe_int(s_dim_raw)
    m_dim = _safe_int(m_dim_raw)
    h = _safe_int(h_raw)

    if s_dim is None or s_dim != SEG_OBS_DIM:
        errors.append(f"seg_obs_dim={s_dim_raw!r} != {SEG_OBS_DIM}")
        fatal_schema = True
    if m_dim is None or m_dim != MSG_DIM:
        errors.append(f"msg_dim={m_dim_raw!r} != {MSG_DIM}")
        fatal_schema = True
    if h is None or not (1 <= h <= MAX_SEG_H):
        errors.append(
            f"seg_hidden={h_raw!r} outside valid runtime range [1, {MAX_SEG_H}]"
        )
        fatal_schema = True
    elif not (THRESHOLDS["seg_hidden_min"] <= h <= THRESHOLDS["seg_hidden_max"]):
        errors.append(
            f"seg_hidden={h} outside [{THRESHOLDS['seg_hidden_min']}, {THRESHOLDS['seg_hidden_max']}]"
        )

    h_out = h if (h is not None and h > 0) else 0

    missing = [k for k in WEIGHT_KEYS if k not in brain_dict]
    if missing:
        errors.append(f"missing weight keys: {missing}")
        fatal_schema = True

    in_dim = SEG_OBS_DIM + 2 * MSG_DIM
    expected_shapes = {
        "w_fc": ((h_out, in_dim),),
        "b_fc": ((h_out,),),
        "w_ih": ((3 * h_out, h_out),),
        "b_ih": ((3 * h_out,),),
        "w_hh": ((3 * h_out, h_out),),
        "b_hh": ((3 * h_out,),),
        "w_act": ((1, h_out), (h_out,)),
        "b_act": ((1,), ()),
        "w_msg": ((MSG_DIM, h_out),),
        "b_msg": ((MSG_DIM,),),
    }

    r4_ok = True
    total_sq = 0.0
    if not missing and h is not None and 1 <= h <= MAX_SEG_H:
        for k in WEIGHT_KEYS:
            raw = brain_dict[k]
            try:
                arr = np.asarray(raw, dtype=np.float64)
            except Exception as exc:
                errors.append(f"{k}: failed array conversion ({exc})")
                fatal_schema = True
                r4_ok = False
                continue
            if arr.shape not in expected_shapes[k]:
                errors.append(f"{k}: shape {arr.shape} not in {expected_shapes[k]}")
                fatal_schema = True
            if not np.all(np.isfinite(arr)):
                errors.append(f"{k}: contains NaN/Inf")
                fatal_schema = True
                r4_ok = False
                continue
            total_sq += float(np.sum(arr * arr))
            # Strict _r4 compact float64 check
            for val in _iter_scalars(raw):
                if isinstance(val, bool):
                    errors.append(f"{k}: contains boolean scalar")
                    fatal_schema = True
                    r4_ok = False
                    break
                try:
                    fv_scalar = float(val)
                except (TypeError, ValueError):
                    errors.append(f"{k}: non-numeric scalar {val!r}")
                    fatal_schema = True
                    r4_ok = False
                    break
                if not math.isfinite(fv_scalar) or abs(fv_scalar - round(fv_scalar, 4)) > THRESHOLDS["r4_tol"]:
                    r4_ok = False
                    break
        if total_sq <= 0.0:
            errors.append("zero L2 weight norm (degenerate brain)")
        if not r4_ok:
            errors.append("weights fail _r4 float64 precision check (abs(v - round(v,4)) > 1e-9)")
    else:
        r4_ok = False

    file_bytes = 0
    if path is not None and os.path.exists(path):
        file_bytes = int(os.path.getsize(path))
        if file_bytes >= THRESHOLDS["max_file_bytes"]:
            errors.append(f"file_bytes={file_bytes} >= {THRESHOLDS['max_file_bytes']}")

    return {
        "passed": len(errors) == 0,
        "fatal_schema": bool(fatal_schema),
        "format_version": fv_out,
        "seg_hidden": h_out,
        "r4_ok": r4_ok,
        "file_bytes": file_bytes,
        "errors": errors,
    }


def _ray_clearance_bevel(x, y, heading):
    """Exact ray distance from (x, y) along heading to the beveled arena boundary."""
    ca = math.cos(heading)
    sa = math.sin(heading)
    m = ARENA_MARGIN
    b = ARENA_BEVEL
    w = ARENA_W
    h = ARENA_H
    ts = []
    # Four straight walls
    if ca > 1e-6:
        ts.append((w - m - x) / ca)
    elif ca < -1e-6:
        ts.append((m - x) / ca)
    if sa > 1e-6:
        ts.append((h - m - y) / sa)
    elif sa < -1e-6:
        ts.append((m - y) / sa)
    # Four 45-deg corner bevel half-planes: nx*x + ny*y >= c
    bevels = (
        (1.0, 1.0, 2.0 * m + b),            # TL: x + y >= 2m + b
        (-1.0, 1.0, -(w - m) + m + b),      # TR: -x + y >= -(w-m) + m + b
        (1.0, -1.0, m - (h - m) + b),       # BL: x - y >= m - (h-m) + b
        (-1.0, -1.0, -(w - m) - (h - m) + b),  # BR: -x - y >= -(w-m) - (h-m) + b
    )
    for nx, ny, c in bevels:
        denom = nx * ca + ny * sa
        if denom < -1e-6:
            num = c - (nx * x + ny * y)
            t_hit = num / denom
            if t_hit >= 0.0:
                ts.append(t_hit)
    return min(ts) if ts else 999.0


def _probe_spawn_geom(env, bot_id, seed, task_id):
    """Reset one env and probe exact (x, y, a, dw, wp, wn_fwd, wn_lat, wnx, wny, touch_wall)."""
    env.reset_one(0, bot_id, seed=seed, task_id=task_id)
    h = env.head_obs[0].copy()
    wp = float(h[7])
    wn_f = float(h[8])
    wn_l = float(h[9])
    # Single zero-effort step (body starts at rest -> < 1e-3 px motion) to read exact telem pose & tail wall-contact
    _, h_after, _, _, tel = env.step(
        np.zeros((1, MAX_MOTORS), dtype=np.float32),
        cmds=np.zeros((1, 4), dtype=np.float32),
    )
    x = float(tel[0, 0])
    y = float(tel[0, 1])
    a = float(tel[0, 2])
    dw = float(tel[0, 6])
    touch_w = float(h_after[0, 10])
    ca, sa = math.cos(a), math.sin(a)
    wnx = wn_f * ca - wn_l * sa
    wny = wn_f * sa + wn_l * ca
    return x, y, a, dw, wp, wn_f, wn_l, wnx, wny, touch_w


def select_trials_from_seeds(orgs, bot_id, seed_list):
    """Dynamically construct valid open-water, straight-wall, and corner trials from user --seeds."""
    env = VecS1AgilityEnv(orgs, n_envs=1)
    try:
        open_trials = []
        straight_seeds = []
        corner_seeds = []
        base_seeds = [int(s) for s in seed_list]
        if not base_seeds:
            return DEFAULT_OPEN_TRIALS, DEFAULT_STRAIGHT_WALL_SEEDS, DEFAULT_CORNER_SEEDS

        # Open water: require genuine open-water spawn (no initial tail wall-contact, fwd>=230px, rev>=280px)
        for s in base_seeds:
            x, y, a, dw, wp, _, _, _, _, tw = _probe_spawn_geom(env, bot_id, s, task_id=0)
            fwd_r = _ray_clearance_bevel(x, y, a)
            rev_r = _ray_clearance_bevel(x, y, a + math.pi)
            if wp <= 0.0 and tw < 0.5 and dw >= 150.0 and fwd_r >= 230.0 and rev_r >= 280.0:
                open_trials.append((0, s))
            else:
                open_trials.append((1, s))

        # Straight wall: scan starting at each base seed (true axis-aligned wall, NOT 45-deg bevel!)
        used_sw = set()
        for s in base_seeds:
            found = None
            for cand in range(s, s + 200):
                if cand in used_sw:
                    continue
                _, _, _, dw, _, wn_f, _, wnx, wny, _ = _probe_spawn_geom(env, bot_id, cand, task_id=0)
                is_straight_wall = (abs(wnx) > 0.95 or abs(wny) > 0.95)
                if is_straight_wall and 50.5 <= dw <= 53.5 and wn_f < -0.5:
                    found = cand
                    break
            if found is not None:
                used_sw.add(found)
                straight_seeds.append(found)
        if not straight_seeds:
            straight_seeds = list(DEFAULT_STRAIGHT_WALL_SEEDS)

        # Bevel corner: task_id=2 spawns at 45-deg bevel (abs(|wnx| - |wny|) < 0.1) facing into corner
        for s in base_seeds:
            _, _, _, dw, _, wn_f, _, wnx, wny, _ = _probe_spawn_geom(env, bot_id, s, task_id=2)
            is_bevel = abs(abs(wnx) - abs(wny)) < 0.1
            if is_bevel and dw < THRESHOLDS["wall_init_d_max"] and wn_f < THRESHOLDS["wall_init_wn_fwd_max"]:
                corner_seeds.append(s)
        if not corner_seeds:
            corner_seeds = list(DEFAULT_CORNER_SEEDS)

        return open_trials, straight_seeds, corner_seeds
    finally:
        env.close()


def _wrap_angle_diff(a_new, a_old):
    return math.atan2(math.sin(a_new - a_old), math.cos(a_new - a_old))


def _run_hot_chain_gate(orgs, bot_id, brain_dict, open_t, hot_env=None):
    """Gate 8: Zero-reset hot-chained transitions (Chain A) + cold half-effort & forward-turn arcs (Chain B).

    Chain A (266 ticks, center open-water, NO GRU/msg reset between phases):
      Str1(30) -> Brk1(28) -> Rev(40) -> PivR(40) -> PivL(40) -> Str2(30) -> Half(30) -> Brk2(28)
    Chain B (115 ticks, center + random open-water, NO GRU/msg reset between phases):
      Cold Half(35) -> ArcR[+1,+0.8,0,1](40) -> ArcL[+1,-0.8,0,1](40)
    """
    org = orgs[bot_id]
    owns_hot = hot_env is None or hot_env.n_envs != 3
    if owns_hot:
        hot_env = VecS1AgilityEnv(orgs, n_envs=3)
    try:
        stepper = BatchedLocalNetStepper(brain_dict, org, batch_size=3)
        stepper.reset()

        s0 = int(open_t[0][1]) if open_t else 1
        # Slot 0: Chain A at center (1, s0) for 330px 360-deg clearance after PivR+PivL
        # Slot 1: Chain B at center (1, s0)
        # Slot 2: Chain B at the open-water trial with largest 360-deg clearance (dw >= 250px so fast
        #         125 px/s swimmers don't hit a wall during 5.75s arcs), else center (1, s0 + 1)
        hot_env.reset_one(0, bot_id, seed=s0, task_id=1)
        hot_env.reset_one(1, bot_id, seed=s0, task_id=1)
        b_trial2 = (1, s0 + 1)
        best_dw = 0.0
        for tid_c, sd_c in open_t:
            if int(tid_c) == 0:
                hot_env.reset_one(2, bot_id, seed=int(sd_c), task_id=0)
                _, _, _, _, tel_p = hot_env.step(
                    np.zeros((3, MAX_MOTORS), dtype=np.float32),
                    cmds=np.zeros((3, 4), dtype=np.float32),
                )
                dw_c = float(tel_p[2, 6])
                if dw_c >= 250.0 and dw_c > best_dw:
                    best_dw = dw_c
                    b_trial2 = (0, int(sd_c))
        hot_env.reset_one(0, bot_id, seed=s0, task_id=1)
        hot_env.reset_one(1, bot_id, seed=s0, task_id=1)
        hot_env.reset_one(2, bot_id, seed=int(b_trial2[1]), task_id=int(b_trial2[0]))

        # Chain A phase schedule (266 ticks total)
        #   0..30: Str1, 30..58: Brk1, 58..98: Rev, 98..138: PivR,
        #   138..178: PivL, 178..208: Str2, 208..238: Half, 238..266: Brk2
        n_ticks_a = 266
        telem_h = np.zeros((n_ticks_a, 3, 8), dtype=np.float32)
        cmds = np.zeros((3, 4), dtype=np.float32)
        cur_seg = hot_env.seg_obs

        for t in range(n_ticks_a):
            # Slot 0: Chain A
            if t < 30:
                cmds[0] = [1.0, 0.0, 0.0, 1.0]
            elif t < 58:
                cmds[0] = [0.0, 0.0, 0.0, 0.0]
            elif t < 98:
                cmds[0] = [-1.0, 0.0, 0.0, 1.0]
            elif t < 138:
                cmds[0] = [0.0, 1.0, 0.0, 1.0]
            elif t < 178:
                cmds[0] = [0.0, -1.0, 0.0, 1.0]
            elif t < 208:
                cmds[0] = [1.0, 0.0, 0.0, 1.0]
            elif t < 238:
                cmds[0] = [0.5, 0.0, 0.0, 0.5]
            else:
                cmds[0] = [0.0, 0.0, 0.0, 0.0]

            # Slots 1 & 2: Chain B (115 ticks; coast afterward)
            if t < 35:
                cmds[1:] = [0.5, 0.0, 0.0, 0.5]
            elif t < 75:
                cmds[1:] = [1.0, 0.8, 0.0, 1.0]
            elif t < 115:
                cmds[1:] = [1.0, -0.8, 0.0, 1.0]
            else:
                cmds[1:] = [0.0, 0.0, 0.0, 0.0]

            stepper.inject_cmd(cur_seg, cmds)
            motor_acts = stepper.step(cur_seg)
            cur_seg, _, _, _, telem = hot_env.step(motor_acts, cmds=cmds)
            telem_h[t] = telem

        finite_ok = bool(np.all(np.isfinite(telem_h)))

        # --- Chain A metrics (slot 0) ---
        str1_pre_spd = float(telem_h[29, 0, 7])
        str1_vfwd = float(np.mean(telem_h[15:30, 0, 3]))
        brk1_at24 = float(telem_h[53, 0, 7])         # 24th brake tick (t=30+23=53 -> 1.20s)
        brk1_hold = float(np.max(telem_h[53:58, 0, 7]))
        rev_vfwd = float(np.mean(telem_h[73:98, 0, 3]))    # phase ticks [15:40]
        pivr_w = float(np.mean(telem_h[108:138, 0, 5]))    # phase ticks [10:40]
        pivl_w = float(np.mean(telem_h[148:178, 0, 5]))    # phase ticks [10:40]
        str2_vfwd = float(np.mean(telem_h[190:208, 0, 3])) # phase ticks [12:30]
        hot_half_vfwd = float(np.mean(telem_h[220:238, 0, 3]))  # phase ticks [12:30]
        brk2_at24 = float(telem_h[261, 0, 7])        # 24th brake tick (t=238+23=261 -> 1.20s)
        brk2_hold = float(np.max(telem_h[261:266, 0, 7]))

        sub_fail = []
        if not finite_ok:
            sub_fail.append("non_finite")
        if not (str1_pre_spd > THRESHOLDS["stop_pre_speed_min"] and str1_vfwd >= THRESHOLDS["straight_vfwd_min"]):
            sub_fail.append("str1")
        if not (brk1_at24 < THRESHOLDS["hot_brk_speed_max"] and brk1_hold < THRESHOLDS["hot_brk_speed_max"]):
            sub_fail.append("brk1")
        if not (rev_vfwd <= THRESHOLDS["hot_rev_vfwd_max"]):
            sub_fail.append("rev")
        if not (pivr_w >= THRESHOLDS["hot_pivr_w_min"]):
            sub_fail.append("pivr")
        if not (pivl_w <= THRESHOLDS["hot_pivl_w_max"]):
            sub_fail.append("pivl")
        if not (str2_vfwd >= THRESHOLDS["hot_str2_vfwd_min"]):
            sub_fail.append("str2")
        if not (hot_half_vfwd >= THRESHOLDS["hot_half_vfwd_min"]):
            sub_fail.append("hot_half")
        if not (brk2_at24 < THRESHOLDS["hot_brk_speed_max"] and brk2_hold < THRESHOLDS["hot_brk_speed_max"]):
            sub_fail.append("brk2")
        chain_a_ok = (len(sub_fail) == 0)

        # --- Chain B metrics (worst-case across slots 1 & 2) ---
        cold_half_trials = [float(np.mean(telem_h[12:35, s, 3])) for s in (1, 2)]
        arc_r_vfwd_trials = [float(np.mean(telem_h[47:75, s, 3])) for s in (1, 2)]
        arc_r_w_trials = [float(np.mean(telem_h[47:75, s, 5])) for s in (1, 2)]
        arc_l_vfwd_trials = [float(np.mean(telem_h[87:115, s, 3])) for s in (1, 2)]
        arc_l_w_trials = [float(np.mean(telem_h[87:115, s, 5])) for s in (1, 2)]

        cold_half_min = float(min(cold_half_trials))
        arc_r_vfwd_min = float(min(arc_r_vfwd_trials))
        arc_r_w_min = float(min(arc_r_w_trials))
        arc_l_vfwd_min = float(min(arc_l_vfwd_trials))
        arc_l_w_max = float(max(arc_l_w_trials))

        b_fail = []
        if not (cold_half_min >= THRESHOLDS["hot_half_vfwd_min"]):
            b_fail.append("cold_half")
        if not (arc_r_vfwd_min >= THRESHOLDS["hot_arc_vfwd_min"] and arc_r_w_min >= THRESHOLDS["hot_arc_w_min"]):
            b_fail.append("arc_r")
        if not (arc_l_vfwd_min >= THRESHOLDS["hot_arc_vfwd_min"] and arc_l_w_max <= -THRESHOLDS["hot_arc_w_min"]):
            b_fail.append("arc_l")
        chain_b_ok = finite_ok and (len(b_fail) == 0)
        sub_fail.extend(b_fail)

        return {
            "passed": bool(chain_a_ok and chain_b_ok),
            "chain_a_passed": bool(chain_a_ok),
            "chain_b_passed": bool(chain_b_ok),
            "str1_vfwd": round(str1_vfwd, 3),
            "brk1_spd": round(brk1_hold, 3),
            "rev_vfwd": round(rev_vfwd, 3),
            "pivr_w": round(pivr_w, 4),
            "pivl_w": round(pivl_w, 4),
            "str2_vfwd": round(str2_vfwd, 3),
            "hot_half_vfwd": round(hot_half_vfwd, 3),
            "brk2_spd": round(brk2_hold, 3),
            "cold_half_vfwd": round(cold_half_min, 3),
            "arc_r_vfwd": round(arc_r_vfwd_min, 3),
            "arc_r_w": round(arc_r_w_min, 4),
            "arc_l_vfwd": round(arc_l_vfwd_min, 3),
            "arc_l_w": round(arc_l_w_max, 4),
            "sub_failures": sub_fail,
        }
    finally:
        if owns_hot:
            hot_env.close()


def certify_species(
    orgs,
    bot_id,
    brain_dict,
    brain_path=None,
    is_fallback=False,
    open_trials=None,
    straight_wall_seeds=None,
    corner_seeds=None,
    allow_v1=False,
    env=None,
    hot_env=None,
):
    """Run Gates 0..6b + Gate 8 (hot_chain) for a single species in vectorized VecS1AgilityEnv rollouts.

    Returns a structured dict with per-gate pass/fail flags and worst-case/mean metrics.
    """
    org = orgs[bot_id]
    name = org["name"]
    open_t = list(open_trials if open_trials is not None else DEFAULT_OPEN_TRIALS)
    sw_s = list(straight_wall_seeds if straight_wall_seeds is not None else DEFAULT_STRAIGHT_WALL_SEEDS)
    co_s = list(corner_seeds if corner_seeds is not None else DEFAULT_CORNER_SEEDS)

    schema_res = validate_schema(brain_dict, path=brain_path, allow_v1=allow_v1)

    n_open = len(open_t)
    n_sw = len(sw_s)
    n_co = len(co_s)
    # Slot layout:
    #   [0 .. n_open)               : Straight
    #   [n_open .. 2*n_open)        : Pivot R
    #   [2*n_open .. 3*n_open)      : Pivot L
    #   [3*n_open .. 4*n_open)      : Stop
    #   [4*n_open .. 5*n_open)      : Reverse
    #   [5*n_open .. 5*n_open+n_sw) : Wall Escape Straight
    #   [5*n_open+n_sw .. total)    : Wall Escape Corner
    idx_str = slice(0, n_open)
    idx_pr = slice(n_open, 2 * n_open)
    idx_pl = slice(2 * n_open, 3 * n_open)
    idx_stp = slice(3 * n_open, 4 * n_open)
    idx_rev = slice(4 * n_open, 5 * n_open)
    idx_wsw = slice(5 * n_open, 5 * n_open + n_sw)
    idx_wco = slice(5 * n_open + n_sw, 5 * n_open + n_sw + n_co)
    n_slots = 5 * n_open + n_sw + n_co

    # If schema fails fatally (not a dict, missing keys, bad shape, NaN/Inf, invalid seg_hidden),
    # do NOT instantiate BatchedLocalNetStepper!
    if brain_dict is None or schema_res.get("fatal_schema", False):
        failed = [
            "schema", "straight", "pivot_r", "pivot_l", "stop",
            "reverse", "wall_escape_straight", "wall_escape_corner", "hot_chain",
        ]
        return {
            "bot_id": int(bot_id),
            "name": name,
            "brain_file": os.path.basename(brain_path) if brain_path else None,
            "is_fallback": bool(is_fallback),
            "passed": False,
            "failed_gates": failed,
            "gates": {
                "schema": schema_res,
                "straight": {"passed": False},
                "pivot_r": {"passed": False},
                "pivot_l": {"passed": False},
                "stop": {"passed": False},
                "reverse": {"passed": False},
                "wall_escape_straight": {"passed": False},
                "wall_escape_corner": {"passed": False},
                "hot_chain": {"passed": False},
            },
        }

    owns_env = env is None or env.n_envs != n_slots
    if owns_env:
        env = VecS1AgilityEnv(orgs, n_envs=n_slots)

    try:
        stepper = BatchedLocalNetStepper(brain_dict, org, batch_size=n_slots)
        stepper.reset()

        # Reset all slots deterministically
        for k, (tid, sd) in enumerate(open_t):
            env.reset_one(0 * n_open + k, bot_id, seed=sd, task_id=tid)
            env.reset_one(1 * n_open + k, bot_id, seed=sd, task_id=tid)
            env.reset_one(2 * n_open + k, bot_id, seed=sd, task_id=tid)
            env.reset_one(3 * n_open + k, bot_id, seed=sd, task_id=tid)
            env.reset_one(4 * n_open + k, bot_id, seed=sd, task_id=tid)
        for k, sd in enumerate(sw_s):
            env.reset_one(5 * n_open + k, bot_id, seed=sd, task_id=0)
        for k, sd in enumerate(co_s):
            env.reset_one(5 * n_open + n_sw + k, bot_id, seed=sd, task_id=2)

        # Capture initial pre-conditions immediately after reset_one
        init_head = env.head_obs.copy()
        init_d_wall_est = (1.0 - init_head[:, 7]) * 120.0
        init_wn_fwd = init_head[:, 8].copy()
        init_wn_lat = init_head[:, 9].copy()

        # Lock escape turn direction at t=0 (prevents 180-deg chatter)
        wall_start = 5 * n_open
        turn_dir = np.where(init_wn_lat >= 0.0, 1.0, -1.0).astype(np.float32)

        horizon = 62  # Max ticks required (Gate 4 Stop = 30 accel + 32 brake/hold = 62 ticks)
        telem_hist = np.zeros((horizon, n_slots, 8), dtype=np.float32)
        cmds = np.zeros((n_slots, 4), dtype=np.float32)

        # Constant open-water gate commands
        cmds[idx_str] = [1.0, 0.0, 0.0, 1.0]
        cmds[idx_pr] = [0.0, 1.0, 0.0, 1.0]
        cmds[idx_pl] = [0.0, -1.0, 0.0, 1.0]
        cmds[idx_rev] = [-1.0, 0.0, 0.0, 1.0]

        cur_seg = env.seg_obs
        cur_head = env.head_obs

        for t in range(horizon):
            # Gate 4 Stop command schedule (0..29 accel, 30..61 brake)
            if t < 30:
                cmds[idx_stp] = [1.0, 0.0, 0.0, 1.0]
            else:
                cmds[idx_stp] = [0.0, 0.0, 0.0, 0.0]

            # Gate 6a/6b deterministic species-agnostic 3-phase escape controller
            if t < 6:
                cmds[wall_start:] = [-1.0, 0.0, 0.0, 1.0]
            else:
                for slot in range(wall_start, n_slots):
                    wn_f = float(cur_head[slot, 8])
                    wn_l = float(cur_head[slot, 9])
                    if wn_f < 0.35:
                        cmds[slot] = [0.0, turn_dir[slot], 0.0, 1.0]
                    else:
                        ang = math.atan2(wn_l, wn_f)
                        yaw = max(-0.8, min(0.8, 1.2 * ang))
                        cmds[slot] = [1.0, yaw, 0.0, 1.0]

            # Zero-lag command injection into seg_obs before stepping LocalNet
            stepper.inject_cmd(cur_seg, cmds)
            motor_acts = stepper.step(cur_seg)
            cur_seg, cur_head, _, _, telem = env.step(motor_acts, cmds=cmds)
            telem_hist[t] = telem

        finite_ok = bool(np.all(np.isfinite(telem_hist)))

        # --- Gate 1: Straight Sprint ---
        str_vfwd = []
        str_disp = []
        str_pre_ok = True
        for s in range(idx_str.start, idx_str.stop):
            if float(init_head[s, 7]) > 0.0:
                str_pre_ok = False
            vf = float(np.mean(telem_hist[15:40, s, 3]))
            x0, y0, a0 = float(telem_hist[0, s, 0]), float(telem_hist[0, s, 1]), float(telem_hist[0, s, 2])
            x1, y1 = float(telem_hist[39, s, 0]), float(telem_hist[39, s, 1])
            disp = (x1 - x0) * math.cos(a0) + (y1 - y0) * math.sin(a0)
            str_vfwd.append(vf)
            str_disp.append(disp)
        straight_passed = (
            finite_ok
            and str_pre_ok
            and all(v >= THRESHOLDS["straight_vfwd_min"] for v in str_vfwd)
            and all(d >= THRESHOLDS["straight_disp_min"] for d in str_disp)
        )
        gate_straight = {
            "passed": bool(straight_passed),
            "pre_ok": bool(str_pre_ok),
            "mean_vfwd": round(float(np.mean(str_vfwd)), 3),
            "min_trial_vfwd": round(float(np.min(str_vfwd)), 3),
            "min_disp": round(float(np.min(str_disp)), 3),
            "trial_vfwd": [round(v, 3) for v in str_vfwd],
            "trial_disp": [round(d, 3) for d in str_disp],
        }

        # --- Gate 2: Pivot Right (+yaw) ---
        pr_w = []
        pr_cum = []
        for s in range(idx_pr.start, idx_pr.stop):
            mw = float(np.mean(telem_hist[10:50, s, 5]))
            prev_a = float(telem_hist[0, s, 2])
            cum_a = 0.0
            for t in range(1, 50):
                cur_a = float(telem_hist[t, s, 2])
                cum_a += _wrap_angle_diff(cur_a, prev_a)
                prev_a = cur_a
            pr_w.append(mw)
            pr_cum.append(cum_a)
        pr_passed = (
            finite_ok
            and all(w >= THRESHOLDS["pivot_r_w_min"] for w in pr_w)
            and all(ca >= THRESHOLDS["pivot_cum_angle_min"] for ca in pr_cum)
        )
        gate_pivot_r = {
            "passed": bool(pr_passed),
            "mean_w": round(float(np.mean(pr_w)), 4),
            "min_trial_w": round(float(np.min(pr_w)), 4),
            "min_cum_angle": round(float(np.min(pr_cum)), 4),
            "trial_w": [round(w, 4) for w in pr_w],
            "trial_cum_angle": [round(c, 4) for c in pr_cum],
        }

        # --- Gate 3: Pivot Left (-yaw) ---
        pl_w = []
        pl_cum = []
        for s in range(idx_pl.start, idx_pl.stop):
            mw = float(np.mean(telem_hist[10:50, s, 5]))
            prev_a = float(telem_hist[0, s, 2])
            cum_a = 0.0
            for t in range(1, 50):
                cur_a = float(telem_hist[t, s, 2])
                cum_a += _wrap_angle_diff(cur_a, prev_a)
                prev_a = cur_a
            pl_w.append(mw)
            pl_cum.append(cum_a)
        pl_passed = (
            finite_ok
            and all(w <= THRESHOLDS["pivot_l_w_max"] for w in pl_w)
            and all(ca <= -THRESHOLDS["pivot_cum_angle_min"] for ca in pl_cum)
        )
        gate_pivot_l = {
            "passed": bool(pl_passed),
            "mean_w": round(float(np.mean(pl_w)), 4),
            "max_trial_w": round(float(np.max(pl_w)), 4),
            "max_cum_angle": round(float(np.max(pl_cum)), 4),
            "trial_w": [round(w, 4) for w in pl_w],
            "trial_cum_angle": [round(c, 4) for c in pl_cum],
        }

        # --- Gate 4: Active Stop / Brake ---
        stp_pre = []
        stp_12 = []
        stp_hold = []
        stp_dw = []
        for s in range(idx_stp.start, idx_stp.stop):
            pre_spd = float(telem_hist[29, s, 7])
            spd_12 = float(telem_hist[53, s, 7])
            spd_h = float(np.max(telem_hist[53:62, s, 7]))
            min_dw = float(np.min(telem_hist[0:62, s, 6]))
            stp_pre.append(pre_spd)
            stp_12.append(spd_12)
            stp_hold.append(spd_h)
            stp_dw.append(min_dw)
        stp_passed = (
            finite_ok
            and all(p > THRESHOLDS["stop_pre_speed_min"] for p in stp_pre)
            and all(v < THRESHOLDS["stop_speed_max"] for v in stp_12)
            and all(v < THRESHOLDS["stop_speed_max"] for v in stp_hold)
            and all(d > THRESHOLDS["stop_min_d_wall"] for d in stp_dw)
        )
        gate_stop = {
            "passed": bool(stp_passed),
            "min_pre_speed": round(float(np.min(stp_pre)), 3),
            "max_speed_1_2s": round(float(np.max(stp_12)), 3),
            "max_speed_hold": round(float(np.max(stp_hold)), 3),
            "min_d_wall": round(float(np.min(stp_dw)), 3),
            "trial_pre_speed": [round(v, 3) for v in stp_pre],
            "trial_speed_hold": [round(v, 3) for v in stp_hold],
        }

        # --- Gate 5: Reverse ---
        rev_vfwd = []
        rev_disp = []
        for s in range(idx_rev.start, idx_rev.stop):
            vf = float(np.mean(telem_hist[15:50, s, 3]))
            x0, y0, a0 = float(telem_hist[0, s, 0]), float(telem_hist[0, s, 1]), float(telem_hist[0, s, 2])
            x1, y1 = float(telem_hist[49, s, 0]), float(telem_hist[49, s, 1])
            disp = (x1 - x0) * math.cos(a0) + (y1 - y0) * math.sin(a0)
            rev_vfwd.append(vf)
            rev_disp.append(disp)
        rev_passed = (
            finite_ok
            and all(v <= THRESHOLDS["reverse_vfwd_max"] for v in rev_vfwd)
            and all(d <= THRESHOLDS["reverse_disp_max"] for d in rev_disp)
        )
        gate_reverse = {
            "passed": bool(rev_passed),
            "mean_vfwd": round(float(np.mean(rev_vfwd)), 3),
            "max_trial_vfwd": round(float(np.max(rev_vfwd)), 3),
            "max_disp": round(float(np.max(rev_disp)), 3),
            "trial_vfwd": [round(v, 3) for v in rev_vfwd],
            "trial_disp": [round(d, 3) for d in rev_disp],
        }

        # --- Gate 6a & 6b: Wall Escape (Straight & Corner) ---
        def _eval_wall_slice(sl):
            init_d = []
            init_wn = []
            peak_d = []
            final_d = []
            pre_ok = True
            for s in range(sl.start, sl.stop):
                d0 = float(init_d_wall_est[s])
                wn0 = float(init_wn_fwd[s])
                if not (d0 < THRESHOLDS["wall_init_d_max"] and wn0 < THRESHOLDS["wall_init_wn_fwd_max"]):
                    pre_ok = False
                init_d.append(d0)
                init_wn.append(wn0)
                peak_d.append(float(np.max(telem_hist[0:50, s, 6])))
                final_d.append(float(telem_hist[49, s, 6]))
            ok = (
                finite_ok
                and pre_ok
                and all(p > THRESHOLDS["wall_escape_d_min"] for p in peak_d)
                and all(f > THRESHOLDS["wall_escape_d_min"] for f in final_d)
            )
            return {
                "passed": bool(ok),
                "pre_ok": bool(pre_ok),
                "max_init_d_wall": round(float(np.max(init_d)), 3),
                "max_init_wn_fwd": round(float(np.max(init_wn)), 4),
                "min_final_d_wall": round(float(np.min(final_d)), 3),
                "min_peak_d_wall": round(float(np.min(peak_d)), 3),
                "trial_final_d_wall": [round(v, 3) for v in final_d],
            }

        gate_wall_sw = _eval_wall_slice(idx_wsw)
        gate_wall_co = _eval_wall_slice(idx_wco)
        gate_hot_chain = _run_hot_chain_gate(orgs, bot_id, brain_dict, open_t, hot_env=hot_env)

        gates = {
            "schema": schema_res,
            "straight": gate_straight,
            "pivot_r": gate_pivot_r,
            "pivot_l": gate_pivot_l,
            "stop": gate_stop,
            "reverse": gate_reverse,
            "wall_escape_straight": gate_wall_sw,
            "wall_escape_corner": gate_wall_co,
            "hot_chain": gate_hot_chain,
        }
        failed_gates = [k for k, v in gates.items() if not v["passed"]]
        return {
            "bot_id": int(bot_id),
            "name": name,
            "brain_file": os.path.basename(brain_path) if brain_path else None,
            "is_fallback": bool(is_fallback),
            "passed": len(failed_gates) == 0,
            "failed_gates": failed_gates,
            "gates": gates,
        }
    finally:
        if owns_env:
            env.close()


def _parity_action_schedule(n_steps=120):
    """Exact 120-step deterministic v4 action schedule for Gate 7 native Rust & Rust<->JS parity."""
    acts = np.zeros((n_steps, CORTEX_V4_ACT_DIM), dtype=np.float32)
    acts[0:30] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, -0.5]
    acts[30:60] = [0.0, 1.0, 0.0, 1.0, 0.2, -0.1, 0.3, -0.2, 0.1, 0.2, 0.8]
    acts[60:90] = [0.0, -1.0, 0.0, 1.0, -0.2, 0.1, -0.3, 0.2, -0.1, -0.4, 0.1]
    acts[90:105] = [0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    acts[105:120] = [-1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    return acts


_NODE_PARITY_SCRIPT = r"""
import { readFileSync } from 'node:fs';
import { ORGANISMS } from './src/organisms.js';
import { loadLocalPolicy } from './src/localnet.js';
import {
  createTeamMatch, buildObsForAgent, applyTeamActions, stepTeamDish,
  TDECIDE_EVERY, MODE_DRILL_1V0,
} from './src/team_sim.js';

const cfg = JSON.parse(readFileSync(0, 'utf8'));
const brains = cfg.brains.map(w => loadLocalPolicy(w));
const actsArr = cfg.acts.map(row => Float32Array.from(row));
const out = {};

for (const item of cfg.cases) {
  const botId = item.botId;
  const seed = item.seed;
  // 1) End-to-end 120-step VecTeamFluidEnvV4 parity
  const m = createTeamMatch(ORGANISMS, [botId], 1, seed, {
    mode: MODE_DRILL_1V0,
    scenarioId: 0,
    teamProto: [4, 4],
    instantKickoff: true,
  });
  const localNets = m.agents.map(ag => brains[ag.botId](ag.topo));
  const obsSeq = [Array.from(buildObsForAgent(m, 0))];
  for (let t = 0; t < actsArr.length; t++) {
    applyTeamActions(m, [actsArr[t]], localNets);
    for (let f = 0; f < TDECIDE_EVERY; f++) {
      stepTeamDish(m);
      for (const ev of m.events) {
        if (ev.e === 'kickoff') {
          for (const ln of localNets) ln.reset();
        }
      }
    }
    obsSeq.push(Array.from(buildObsForAgent(m, 0)));
  }

  // 2) Direct 30-step LocalNetStepper vs localnet.js parity
  const topo = m.agents[0].topo;
  const ln = brains[botId](topo);
  ln.reset();
  const actSeq = [];
  for (let t = 0; t < item.segObsSeq.length; t++) {
    const flat = Float32Array.from(item.segObsSeq[t]);
    const a = ln.step(flat);
    actSeq.push(Array.from(a));
  }
  out[String(botId)] = { obsSeq, actSeq };
}
process.stdout.write(JSON.stringify(out));
"""


def verify_rust_js_parity(orgs, brains_full_19, bot_ids, verify_js=True, n_steps=120, n_direct_steps=30):
    """Gate 7: Native Rust VecTeamFluidEnvV4 execution + batched Node.js Rust<->JS & LocalNet parity."""
    acts_sched = _parity_action_schedule(n_steps=n_steps)
    rust_obs_by_bot = {}
    py_act_by_bot = {}
    seg_obs_by_bot = {}
    native_res = {}

    env = VecTeamFluidEnvV4(
        orgs, brains_full_19, n_envs=1, n_per_team=1,
        mode=MODE_DRILL_1V0, blue_proto=PROTO_V4, red_proto=PROTO_V4,
    )
    try:
        for bot_id in bot_ids:
            seed = 77 + int(bot_id)
            env.reset_scenario(0, [int(bot_id)], SCENARIO_STANDARD, seed)
            obs_seq = [env.obs[0, 0].copy()]
            finite_ok = bool(np.all(np.isfinite(env.obs[0])) and np.all(np.isfinite(env.g_state[0])))
            for t in range(n_steps):
                a_step = acts_sched[t].reshape(1, 1, CORTEX_V4_ACT_DIM)
                obs, g_st, rew, _, _, _ = env.step_v4(a_step, shaping_w=0.0)
                if not (np.all(np.isfinite(obs)) and np.all(np.isfinite(g_st)) and np.all(np.isfinite(rew))):
                    finite_ok = False
                obs_seq.append(obs[0, 0].copy())
            obs_arr = np.asarray(obs_seq, dtype=np.float32)  # (n_steps+1, 76)
            rust_obs_by_bot[bot_id] = obs_arr
            # Steps 15..29 -> obs after step 15..29 (indices 16..30 in obs_arr, or 15..30)
            rust_native_vfwd = float(np.mean(obs_arr[16:31, 0] * 200.0))
            native_ok = finite_ok and (rust_native_vfwd >= THRESHOLDS["straight_vfwd_min"])
            native_res[bot_id] = {
                "finite_ok": finite_ok,
                "rust_native_vfwd": round(rust_native_vfwd, 3),
                "rust_native_passed": bool(native_ok),
            }

            # Deterministic 30-step seg_obs for direct LocalNetStepper vs localnet.js parity
            rng = np.random.default_rng(10_000 + int(bot_id))
            seg_seq = rng.uniform(-1.0, 1.0, size=(n_direct_steps, MAX_MOTORS, SEG_OBS_DIM)).astype(np.float32)
            stepper = BatchedLocalNetStepper(brains_full_19[bot_id], orgs[bot_id], batch_size=1)
            stepper.reset()
            py_acts = []
            for t in range(n_direct_steps):
                a_out = stepper.step(seg_seq[t : t + 1])[0].copy()
                py_acts.append(a_out)
            py_act_by_bot[bot_id] = np.asarray(py_acts, dtype=np.float32)
            seg_obs_by_bot[bot_id] = seg_seq
    finally:
        env.close()

    results = {}
    if not verify_js:
        for bot_id in bot_ids:
            nr = native_res[bot_id]
            results[bot_id] = {
                "passed": bool(nr["rust_native_passed"]),
                "rust_native_vfwd": nr["rust_native_vfwd"],
                "rust_native_passed": nr["rust_native_passed"],
                "rust_js_max_diff": None,
                "py_js_localnet_diff": None,
            }
        return results

    # Run ONE batched Node.js subprocess for all species
    cases = [
        {
            "botId": int(bot_id),
            "seed": 77 + int(bot_id),
            "segObsSeq": [seg_obs_by_bot[bot_id][t].reshape(-1).tolist() for t in range(n_direct_steps)],
        }
        for bot_id in bot_ids
    ]
    payload = json.dumps({
        "brains": brains_full_19,
        "acts": acts_sched.tolist(),
        "cases": cases,
    })
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", _NODE_PARITY_SCRIPT],
        input=payload,
        text=True,
        capture_output=True,
        cwd=FLUID_DIR,
        timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Node parity subprocess failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
        )
    js_out = json.loads(proc.stdout)

    for bot_id in bot_ids:
        nr = native_res[bot_id]
        jo = js_out[str(int(bot_id))]
        js_obs = np.asarray(jo["obsSeq"], dtype=np.float32)
        js_act = np.asarray(jo["actSeq"], dtype=np.float32)
        rust_js_diff = float(np.max(np.abs(rust_obs_by_bot[bot_id] - js_obs)))
        py_js_diff = float(np.max(np.abs(py_act_by_bot[bot_id] - js_act)))
        tol = THRESHOLDS["js_parity_max_diff"]
        passed = bool(
            nr["rust_native_passed"]
            and math.isfinite(rust_js_diff)
            and math.isfinite(py_js_diff)
            and rust_js_diff < tol
            and py_js_diff < tol
        )
        results[bot_id] = {
            "passed": passed,
            "rust_native_vfwd": nr["rust_native_vfwd"],
            "rust_native_passed": nr["rust_native_passed"],
            "rust_js_max_diff": float(f"{rust_js_diff:.3e}"),
            "py_js_localnet_diff": float(f"{py_js_diff:.3e}"),
        }
    return results


def certify_roster(
    bot_ids,
    trained_dir=None,
    json_path=None,
    verify_js=False,
    seeds=None,
    allow_v1=False,
    quiet=False,
):
    """Certify a list of species IDs and return the full structured JSON report."""
    t0 = time.perf_counter()
    orgs = load_organisms()
    tdir = trained_dir or DEFAULT_TRAINED_DIR

    if seeds is not None and bot_ids:
        open_t, sw_s, co_s = select_trials_from_seeds(orgs, bot_ids[0], seeds)
    else:
        open_t, sw_s, co_s = DEFAULT_OPEN_TRIALS, DEFAULT_STRAIGHT_WALL_SEEDS, DEFAULT_CORNER_SEEDS

    n_slots = 5 * len(open_t) + len(sw_s) + len(co_s)
    env = VecS1AgilityEnv(orgs, n_envs=n_slots)
    hot_env = VecS1AgilityEnv(orgs, n_envs=3)

    species_reports = {}
    tested_brains = {}
    valid_for_parity = []
    try:
        for bot_id in bot_ids:
            org = orgs[bot_id]
            name = org["name"]
            if json_path is not None:
                bpath = json_path
                is_fb = False
            else:
                req_ded = (bot_id in TRAINED_SPECIES_IDS)
                bpath, is_fb = resolve_brain_path(
                    name, trained_dir=tdir, require_dedicated=req_ded, allow_v1=allow_v1,
                )

            if bpath is None or not os.path.exists(bpath):
                err = (
                    f"missing dedicated {name}_s1_v2.json in {tdir}"
                    if bot_id in TRAINED_SPECIES_IDS
                    else f"missing v2 brain or fallback for {name} in {tdir}"
                )
                species_reports[str(bot_id)] = {
                    "bot_id": int(bot_id),
                    "name": name,
                    "brain_file": None,
                    "is_fallback": bool(is_fb),
                    "passed": False,
                    "failed_gates": [
                        "schema", "straight", "pivot_r", "pivot_l", "stop",
                        "reverse", "wall_escape_straight", "wall_escape_corner",
                        "hot_chain", "rust_js_parity",
                    ],
                    "gates": {
                        "schema": {
                            "passed": False, "fatal_schema": True, "format_version": 0, "seg_hidden": 0,
                            "r4_ok": False, "file_bytes": 0, "errors": [err],
                        },
                        "rust_js_parity": {"passed": False, "skipped_reason": "schema_failed"},
                    },
                }
                continue

            try:
                with open(bpath) as f:
                    brain_dict = json.load(f)
            except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
                species_reports[str(bot_id)] = {
                    "bot_id": int(bot_id),
                    "name": name,
                    "brain_file": os.path.basename(bpath),
                    "is_fallback": bool(is_fb),
                    "passed": False,
                    "failed_gates": [
                        "schema", "straight", "pivot_r", "pivot_l", "stop",
                        "reverse", "wall_escape_straight", "wall_escape_corner",
                        "hot_chain", "rust_js_parity",
                    ],
                    "gates": {
                        "schema": {
                            "passed": False, "fatal_schema": True, "format_version": 0, "seg_hidden": 0,
                            "r4_ok": False, "file_bytes": os.path.getsize(bpath) if os.path.exists(bpath) else 0,
                            "errors": [f"failed to parse JSON: {exc}"],
                        },
                        "rust_js_parity": {"passed": False, "skipped_reason": "schema_failed"},
                    },
                }
                continue

            rep = certify_species(
                orgs, bot_id, brain_dict, brain_path=bpath, is_fallback=is_fb,
                open_trials=open_t, straight_wall_seeds=sw_s, corner_seeds=co_s,
                allow_v1=allow_v1, env=env, hot_env=hot_env,
            )
            species_reports[str(bot_id)] = rep

            # Gate 7 ONLY runs for brains that passed Gate 0 schema validation
            if rep["gates"]["schema"]["passed"]:
                tested_brains[bot_id] = brain_dict
                valid_for_parity.append(bot_id)
            else:
                rep["gates"]["rust_js_parity"] = {"passed": False, "skipped_reason": "schema_failed"}
                if "rust_js_parity" not in rep["failed_gates"]:
                    rep["failed_gates"].append("rust_js_parity")
                rep["passed"] = False
    finally:
        env.close()
        hot_env.close()

    # Gate 7: Lazily assemble 19-slot bank ONLY when valid_for_parity is non-empty (no eager disk load!)
    if valid_for_parity:
        dummy_brain = tested_brains[valid_for_parity[0]]
        full_brains = [tested_brains.get(i, dummy_brain) for i in range(len(orgs))]
        parity_map = verify_rust_js_parity(
            orgs, full_brains, valid_for_parity, verify_js=verify_js,
        )
        for bot_id in valid_for_parity:
            rep = species_reports[str(bot_id)]
            pr = parity_map[bot_id]
            rep["gates"]["rust_js_parity"] = pr
            if not pr["passed"]:
                if "rust_js_parity" not in rep["failed_gates"]:
                    rep["failed_gates"].append("rust_js_parity")
                rep["passed"] = False

    n_tested = len(bot_ids)
    n_passed = sum(1 for bid in bot_ids if species_reports[str(bid)]["passed"])
    overall_passed = (n_tested > 0) and (n_passed == n_tested)
    wall_s = round(time.perf_counter() - t0, 3)

    report = {
        "overall_passed": bool(overall_passed),
        "verify_js": bool(verify_js),
        "n_tested": int(n_tested),
        "n_passed": int(n_passed),
        "wall_s": wall_s,
        "thresholds": THRESHOLDS,
        "species": species_reports,
    }

    if not quiet:
        _print_report_table(report, bot_ids)
    return report


def _print_report_table(report, bot_ids):
    hdr = (
        f"{'ID':>2} {'Species':<11} {'File':<22} {'H':>2} "
        f"{'v_fwd':>6} {'w(+y)':>6} {'w(-y)':>6} {'stop':>5} "
        f"{'v_rev':>6} {'wStr':>5} {'wCor':>5} {'hot':>4} {'JSdiff':>8} {'Status'}"
    )
    print(hdr)
    print("-" * len(hdr))
    for bid in bot_ids:
        r = report["species"][str(bid)]
        g = r["gates"]
        h = g.get("schema", {}).get("seg_hidden", 0)
        bf = (r.get("brain_file") or "MISSING") + ("*" if r.get("is_fallback") else "")
        vf = g.get("straight", {}).get("min_trial_vfwd", float("nan"))
        wp = g.get("pivot_r", {}).get("min_trial_w", float("nan"))
        wm = g.get("pivot_l", {}).get("max_trial_w", float("nan"))
        st = g.get("stop", {}).get("max_speed_hold", float("nan"))
        rv = g.get("reverse", {}).get("max_trial_vfwd", float("nan"))
        ws = g.get("wall_escape_straight", {}).get("min_final_d_wall", float("nan"))
        wc = g.get("wall_escape_corner", {}).get("min_final_d_wall", float("nan"))
        hc = g.get("hot_chain", {})
        hot_str = "PASS" if hc.get("passed") else "FAIL"
        par = g.get("rust_js_parity", {})
        jsd = par.get("rust_js_max_diff")
        js_str = f"{jsd:.1e}" if jsd is not None else "n/a"
        status = "PASS" if r["passed"] else f"FAIL({','.join(r['failed_gates'])})"
        print(
            f"{bid:>2} {r['name']:<11} {bf:<22} {h:>2} "
            f"{vf:>6.1f} {wp:>+6.2f} {wm:>+6.2f} {st:>5.1f} "
            f"{rv:>+6.1f} {ws:>5.1f} {wc:>5.1f} {hot_str:>4} {js_str:>8} {status}"
        )
    print(
        f"\nSummary: {report['n_passed']}/{report['n_tested']} PASSED "
        f"(verify_js={report['verify_js']}, wall={report['wall_s']:.2f}s) "
        f"-> {'CERTIFIED' if report['overall_passed'] else 'FAILED'}"
    )


def _parse_species_arg(spec_str, orgs):
    name_to_id = {o["name"].lower(): i for i, o in enumerate(orgs)}
    ids = []
    for tok in spec_str.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok.isdigit():
            bid = int(tok)
            if not (0 <= bid < len(orgs)):
                raise ValueError(f"Unknown species ID: {bid}")
            ids.append(bid)
        else:
            key = tok.lower()
            if key not in name_to_id:
                raise ValueError(f"Unknown species name: {tok}")
            ids.append(name_to_id[key])
    return ids


def main(argv=None):
    ap = argparse.ArgumentParser(description="Certify Stage-1 v2 agile swimmers in core_team + JS.")
    ap.add_argument("--all", action="store_true", help="Certify all 11 species (7 trained + 4 fallbacks)")
    ap.add_argument("--trained-only", action="store_true", help="Certify only the 7 trained species")
    ap.add_argument("--include-fallbacks", action="store_true", help="Append 4 fallback species (4,5,6,15)")
    ap.add_argument("--species", type=str, default=None, help="Comma-separated species IDs or names")
    ap.add_argument("--json-path", "--file", dest="json_path", type=str, default=None, help="Certify explicit JSON file for single --species")
    ap.add_argument("--trained-dir", type=str, default=None, help="Override fluid/trained directory")
    ap.add_argument("--verify-js", action="store_true", help="Verify Rust<->JS 120-step + LocalNet 30-step parity (<1e-5)")
    ap.add_argument("--seeds", type=str, default=None, help="Optional comma-separated integer seeds override")
    ap.add_argument("--out-json", type=str, default=None, help="Write structured JSON certification report")
    ap.add_argument("--allow-v1-fallback", action="store_true", help="Debug-only: allow v1 format_version")
    ap.add_argument("--quiet", action="store_true", help="Minimal output")
    args = ap.parse_args(argv)

    orgs = load_organisms()
    if args.species is not None:
        try:
            bot_ids = _parse_species_arg(args.species, orgs)
        except ValueError as exc:
            ap.error(str(exc))
        if not bot_ids:
            ap.error("--species requires at least one valid species ID or name")
        if args.include_fallbacks:
            for fid in FALLBACK_SPECIES_IDS:
                if fid not in bot_ids:
                    bot_ids.append(fid)
    elif args.trained_only:
        bot_ids = list(TRAINED_SPECIES_IDS)
    elif args.all:
        bot_ids = list(ALL_CERT_SPECIES_IDS)
    else:
        bot_ids = list(ALL_CERT_SPECIES_IDS)

    if args.json_path is not None and len(bot_ids) != 1:
        ap.error("--json-path requires exactly one --species")

    seeds = None
    if args.seeds is not None:
        toks = [x.strip() for x in args.seeds.split(",") if x.strip()]
        if not toks:
            ap.error("--seeds requires at least one integer seed")
        try:
            seeds = [int(x) for x in toks]
        except ValueError:
            ap.error(f"Invalid --seeds value (expected comma-separated integers): {args.seeds!r}")

    report = certify_roster(
        bot_ids=bot_ids,
        trained_dir=args.trained_dir,
        json_path=args.json_path,
        verify_js=args.verify_js,
        seeds=seeds,
        allow_v1=args.allow_v1_fallback,
        quiet=args.quiet,
    )

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(report, f, indent=2)

    return 0 if report["overall_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
