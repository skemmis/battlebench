"""Deterministic Scripted Heuristic Anchor Bots (F17) for BattleBench Fluid V4.

Provides zero-RNG, purely stateless heuristic controllers operating natively on
the V4 76D egocentric full-field observation vector and emitting the 11D
residual-hybrid motor bus:
  [v_fwd, yaw, v_lat, effort_raw, res_asym, res_curl,
   limb_a, limb_b, limb_c, light_a, light_b] in [-1, 1]^11.

Classes:
  - `ChaserShooterBot`: 1v1 curriculum & benchmark anchor (wall-unstuck,
    attack-pocket wrap-around shooting, fuel-pad detours, manipulator strikes).
  - `RoleSplit2v2Bot`: 2v2 tactical anchor with explicit Striker (`slot=0`)
    and Sweeper/Defender (`slot=1`) specialization, teammate anti-clumping,
    and Draws-as-Loss late-game clutch aggression.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

OBS_DIM_V4 = 76
ACT_DIM_V4 = 11

__all__ = [
    "OBS_DIM_V4",
    "ACT_DIM_V4",
    "ChaserShooterBot",
    "RoleSplit2v2Bot",
]


def _sanitize_obs_1d(obs: np.ndarray) -> np.ndarray:
    """Convert a single observation into a finite float32 vector of length 76."""
    arr = np.asarray(obs, dtype=np.float32).reshape(-1)
    arr = np.nan_to_num(arr, nan=0.0, posinf=2.5, neginf=-2.5)
    if arr.shape[0] < OBS_DIM_V4:
        padded = np.zeros((OBS_DIM_V4,), dtype=np.float32)
        padded[: arr.shape[0]] = arr
        return padded
    if arr.shape[0] > OBS_DIM_V4:
        return arr[:OBS_DIM_V4]
    return arr


def _safe_unit(dx: float, dy: float, fallback_x: float = 1.0, fallback_y: float = 0.0) -> tuple[float, float]:
    n = math.hypot(dx, dy)
    if n > 1e-6:
        return dx / n, dy / n
    fn = math.hypot(fallback_x, fallback_y)
    if fn > 1e-6:
        return fallback_x / fn, fallback_y / fn
    return 1.0, 0.0


def _clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    if not math.isfinite(x):
        return 0.0
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def _steer_to(
    tx: float,
    ty: float,
    w_norm: float,
    desired_effort: float = 1.0,
    brake_dist: float = 0.0,
    face_x: float | None = None,
    face_y: float | None = None,
) -> tuple[float, float, float, float, float, float]:
    """Compute `(v_fwd, yaw, v_lat, effort_raw, res_asym, res_curl)` toward ego `(tx, ty)`.

    Certified `*_s1_v2.json` swimmers obey `+yaw_cmd -> +w` (`da/dt > 0`),
    turning toward `+ego_y`.
    """
    dist = math.hypot(tx, ty)
    if brake_dist > 0.0 and dist < brake_dist:
        fx = tx if face_x is None else face_x
        fy = ty if face_y is None else face_y
        ferr = math.atan2(fy, fx)
        if abs(ferr) > 2.95 and abs(fy) < 1e-4:
            ferr = math.pi
        yaw_hold = _clip(ferr / 0.65 - 0.14 * w_norm, -1.0, 1.0)
        eff_hold = 0.25 if abs(ferr) < 0.45 else 0.45
        return 0.0, yaw_hold, 0.0, _clip(2.0 * eff_hold - 1.0, -1.0, 1.0), 0.0, 0.0

    err = math.atan2(ty, tx)
    # Break exact 180-degree symmetry deterministically so the bot never stalls.
    if abs(err) > 2.95 and abs(ty) < 1e-4:
        err = math.pi

    yaw_cmd = _clip(err / 0.65 - 0.14 * w_norm, -1.0, 1.0)

    if abs(err) > 1.35:
        # Target is behind (> 77 deg): aggressive reverse-pivot for tight U-turn.
        yaw_cmd = 1.0 if err >= 0.0 else -1.0
        v_fwd_cmd = -0.25
        v_lat_cmd = _clip(math.sin(err) * 0.60, -1.0, 1.0)
        eff = max(desired_effort, 0.88)
    else:
        v_fwd_cmd = _clip(math.cos(err), -0.35, 1.0)
        v_lat_cmd = _clip(math.sin(err) * 0.55, -1.0, 1.0)
        eff = desired_effort

    effort_raw = _clip(2.0 * eff - 1.0, -1.0, 1.0)
    if abs(err) > 0.70:
        res_asym = _clip(0.35 * yaw_cmd, -1.0, 1.0)
        res_curl = _clip(0.25 * yaw_cmd, -1.0, 1.0)
    else:
        res_asym = 0.0
        res_curl = 0.0
    return v_fwd_cmd, yaw_cmd, v_lat_cmd, effort_raw, res_asym, res_curl


def _wall_escape_override(o: np.ndarray) -> tuple[float, float, float, float, float, float] | None:
    """Top-priority bevel-aware wall-unstuck maneuver when pinned or grinding a wall."""
    wall_prox = float(o[18])
    wn_fwd = float(o[19])
    wn_lat = float(o[20])
    touch_wall = float(o[27])
    spd_norm = math.hypot(float(o[0]), float(o[1]))

    pinned = (touch_wall > 0.5 and wn_fwd < -0.10) or (
        wall_prox > 0.62 and wn_fwd < -0.30 and spd_norm < 0.25
    )
    if not pinned:
        return None

    turn_dir = 1.0 if wn_lat >= 0.0 else -1.0
    v_fwd_cmd = -0.90 if wn_fwd < -0.25 else 0.35
    yaw_cmd = turn_dir
    v_lat_cmd = _clip(wn_lat, -1.0, 1.0)
    effort_raw = 1.0
    res_asym = _clip(0.55 * turn_dir, -1.0, 1.0)
    res_curl = _clip(0.35 * turn_dir, -1.0, 1.0)
    return v_fwd_cmd, yaw_cmd, v_lat_cmd, effort_raw, res_asym, res_curl


def _compute_limbs_and_lights(o: np.ndarray) -> tuple[float, float, float, float, float]:
    """Compute manipulator strike channels and bioluminescent lights."""
    fuel = float(o[3])
    orb_imp = float(o[21])
    odf = float(o[30])
    odl = float(o[31])
    od = float(o[32]) * 700.0

    if (od < 115.0 and odf > 0.15) or orb_imp > 0.10:
        limb_a = 0.90 if odl <= 0.20 else -0.35
        limb_b = 0.90 if odl >= -0.20 else -0.35
        limb_c = 0.95 if (od < 75.0 or orb_imp > 0.10) else 0.35
    else:
        limb_a = 0.0
        limb_b = 0.0
        limb_c = 0.0

    light_a = _clip(1.0 - 2.0 * fuel, -1.0, 1.0)
    light_b = _clip(1.0 - od / 450.0, -1.0, 1.0)
    return limb_a, limb_b, limb_c, light_a, light_b


def _striker_target(o: np.ndarray, anti_clump_radius: float = 0.0) -> tuple[float, float, float]:
    """Compute offensive attack-pocket / wrap-around / shooting target `(tx, ty, effort)`."""
    fuel = float(o[3])
    wall_prox = float(o[18])
    wn_fwd = float(o[19])
    wn_lat = float(o[20])

    ox = float(o[28]) * 400.0
    oy = float(o[29]) * 400.0
    od = float(o[32]) * 700.0
    ovx = float(o[33]) * 300.0
    ovy = float(o[34]) * 300.0
    ax = float(o[35]) * 400.0
    ay = float(o[36]) * 400.0

    gx = float(o[38]) * 650.0
    gy = float(o[39]) * 650.0
    gdf = float(o[40])
    gdl = float(o[41])

    pad_val = float(o[73])
    pad_x = float(o[74]) * 500.0
    pad_y = float(o[75]) * 500.0

    bgx, bgy = _safe_unit(gx - ox, gy - oy, gdf, gdl)
    orb_r = max(math.hypot(ox, oy), 1.0)
    align = (ox * bgx + oy * bgy) / orb_r
    lead_t = _clip(od / 300.0, 0.0, 0.40)

    if align > 0.50:
        # Clean lane behind the ball -> accelerate through the ball toward opp goal.
        tx = ox + ovx * lead_t + 20.0 * bgx
        ty = oy + ovy * lead_t + 20.0 * bgy
        desired_effort = 1.0 if fuel > 0.22 else 0.72
    elif align > -0.15:
        # Flank approach -> curve into the attack pocket behind the ball.
        tx = ax - 24.0 * bgx + 0.50 * ovx * lead_t
        ty = ay - 24.0 * bgy + 0.50 * ovy * lead_t
        desired_effort = 0.92 if fuel > 0.25 else 0.65
    else:
        # Between ball and opponent goal -> arc wide to avoid own-goal.
        cross = ox * bgy - oy * bgx
        side = 1.0 if cross >= 0.0 else -1.0
        perp_x = -bgy * side
        perp_y = bgx * side
        tx = ox - 70.0 * bgx + 90.0 * perp_x
        ty = oy - 70.0 * bgy + 90.0 * perp_y
        desired_effort = 0.95 if fuel > 0.25 else 0.68

    # Opportunistic fuel pad detour when low on fuel (unless lined up on imminent shot).
    pad_dist = math.hypot(pad_x, pad_y)
    if (
        pad_val > 0.05
        and (fuel < 0.35 or (fuel < 0.45 and pad_dist < 200.0))
        and not (od < 110.0 and align > 0.50)
    ):
        tx = pad_x
        ty = pad_y
        desired_effort = 0.85

    # Teammate anti-clumping repulsion for 2v2 Striker.
    if anti_clump_radius > 0.0 and float(o[46]) > 0.5:
        mx = float(o[47]) * 500.0
        my = float(o[48]) * 500.0
        dm = math.hypot(mx, my)
        if 1e-3 < dm < anti_clump_radius:
            push = ((anti_clump_radius - dm) / anti_clump_radius) * 90.0
            tx -= (mx / dm) * push
            ty -= (my / dm) * push

    # Soft wall deflection to curve smoothly off 45-degree bevels.
    if wall_prox > 0.50:
        defl = 120.0 * (wall_prox - 0.50)
        tx += defl * wn_fwd
        ty += defl * wn_lat

    return tx, ty, desired_effort


def _pack_action(
    steer: tuple[float, float, float, float, float, float],
    limbs_lights: tuple[float, float, float, float, float],
) -> np.ndarray:
    act = np.array(
        [
            steer[0],
            steer[1],
            steer[2],
            steer[3],
            steer[4],
            steer[5],
            limbs_lights[0],
            limbs_lights[1],
            limbs_lights[2],
            limbs_lights[3],
            limbs_lights[4],
        ],
        dtype=np.float32,
    )
    return np.clip(np.nan_to_num(act, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0).astype(
        np.float32
    )


class ChaserShooterBot:
    """Deterministic 1v1 Chaser/Shooter scripted heuristic anchor (F17)."""

    name: str = "scripted_1v1_chaser"

    def reset(self) -> None:
        """Stateless no-op for uniform runner compatibility."""
        return None

    def _act_single(self, obs_1d: np.ndarray) -> np.ndarray:
        o = _sanitize_obs_1d(obs_1d)
        limbs_lights = _compute_limbs_and_lights(o)

        escape = _wall_escape_override(o)
        if escape is not None:
            return _pack_action(escape, limbs_lights)

        tx, ty, desired_effort = _striker_target(o, anti_clump_radius=0.0)
        steer = _steer_to(tx, ty, w_norm=float(o[2]), desired_effort=desired_effort)
        return _pack_action(steer, limbs_lights)

    def act(self, obs: np.ndarray, slot: int | None = 0) -> np.ndarray:
        """Return bounded float32[11] (or [B, 11] for batched 2D obs) action."""
        _ = slot  # 1v1 bot is role-invariant; accepted for uniform contract.
        arr = np.asarray(obs, dtype=np.float32)
        if arr.ndim == 1:
            return self._act_single(arr)
        if arr.ndim == 2:
            return self.act_batch(arr)
        raise ValueError(f"ChaserShooterBot.act expects 1D or 2D obs, got shape {arr.shape}")

    def act_batch(
        self,
        obs: np.ndarray,
        slots: np.ndarray | Sequence[int] | None = None,
    ) -> np.ndarray:
        _ = slots
        arr = np.asarray(obs, dtype=np.float32)
        if arr.ndim == 1:
            return self._act_single(arr)[None, :]
        out = np.zeros((arr.shape[0], ACT_DIM_V4), dtype=np.float32)
        for i in range(arr.shape[0]):
            out[i] = self._act_single(arr[i])
        return out


class RoleSplit2v2Bot:
    """Deterministic 2v2 Striker (`slot=0`) + Sweeper (`slot=1`) heuristic anchor (F17)."""

    name: str = "scripted_2v2_rolesplit"

    def reset(self) -> None:
        """Stateless no-op for uniform runner compatibility."""
        return None

    def _resolve_slot(self, o: np.ndarray, slot: int | None) -> int:
        if slot is not None:
            return 0 if int(slot) == 0 else 1
        return 0 if float(o[5]) >= float(o[6]) else 1

    def _act_single(self, obs_1d: np.ndarray, slot: int | None = None) -> np.ndarray:
        o = _sanitize_obs_1d(obs_1d)
        role_slot = self._resolve_slot(o, slot)
        limbs_lights = _compute_limbs_and_lights(o)

        escape = _wall_escape_override(o)
        if escape is not None:
            return _pack_action(escape, limbs_lights)

        w_norm = float(o[2])

        if role_slot == 0:
            # Slot 0: Primary Striker with teammate anti-clumping.
            tx, ty, desired_effort = _striker_target(o, anti_clump_radius=120.0)
            steer = _steer_to(tx, ty, w_norm=w_norm, desired_effort=desired_effort)
            return _pack_action(steer, limbs_lights)

        # Slot 1: Sweeper / Defensive Guard with Draws-as-Loss clutch surge.
        fuel = float(o[3])
        score_diff_norm = float(o[11])
        time_rem = float(o[12])
        is_tied = float(o[13])
        wall_prox = float(o[18])
        wn_fwd = float(o[19])
        wn_lat = float(o[20])

        ox = float(o[28]) * 400.0
        oy = float(o[29]) * 400.0
        od = float(o[32]) * 700.0
        own_x = float(o[42]) * 650.0
        own_y = float(o[43]) * 650.0
        pad_val = float(o[73])
        pad_x = float(o[74]) * 500.0
        pad_y = float(o[75]) * 500.0

        d_orb_own = math.hypot(ox - own_x, oy - own_y)
        clutch_attack = time_rem < 0.22 and (is_tied > 0.5 or score_diff_norm < -0.1)

        if d_orb_own < 520.0 or od < 175.0 or clutch_attack:
            # Step up to clear danger, contest loose ball, or push for clutch winner.
            tx, ty, desired_effort = _striker_target(o, anti_clump_radius=140.0)
            steer = _steer_to(tx, ty, w_norm=w_norm, desired_effort=desired_effort)
            return _pack_action(steer, limbs_lights)

        # Shadow-guard defensive pocket between own goal and the ball.
        gx_def = own_x + 0.36 * (ox - own_x)
        gy_def = own_y + 0.36 * (oy - own_y)

        if wall_prox > 0.35:
            push_w = 135.0 * (wall_prox - 0.35)
            gx_def += push_w * wn_fwd
            gy_def += push_w * wn_lat

        # Proactive refueling while Striker presses high upfield.
        pad_dist = math.hypot(pad_x, pad_y)
        if pad_val > 0.05 and fuel < 0.45 and pad_dist < 320.0:
            steer = _steer_to(pad_x, pad_y, w_norm=w_norm, desired_effort=0.78)
            return _pack_action(steer, (0.0, 0.0, 0.0, limbs_lights[3], limbs_lights[4]))

        if math.hypot(gx_def, gy_def) > 70.0:
            steer = _steer_to(gx_def, gy_def, w_norm=w_norm, desired_effort=0.68)
            return _pack_action(steer, (0.0, 0.0, 0.0, limbs_lights[3], limbs_lights[4]))

        # Hold defensive pocket and pivot to keep nose facing the ball.
        ferr = math.atan2(oy, ox)
        if abs(ferr) > 2.95 and abs(oy) < 1e-4:
            ferr = math.pi
        yaw_hold = _clip(ferr / 0.65 - 0.14 * w_norm, -1.0, 1.0)
        hold_steer = (0.0, yaw_hold, 0.0, -0.35, 0.0, 0.0)
        return _pack_action(hold_steer, (0.0, 0.0, 0.0, limbs_lights[3], limbs_lights[4]))

    def act(self, obs: np.ndarray, slot: int | None = None) -> np.ndarray:
        """Return bounded float32[11] (or [B, 11] for batched 2D obs) action."""
        arr = np.asarray(obs, dtype=np.float32)
        if arr.ndim == 1:
            return self._act_single(arr, slot=slot)
        if arr.ndim == 2:
            slots = None if slot is None else [int(slot)] * arr.shape[0]
            return self.act_batch(arr, slots=slots)
        raise ValueError(f"RoleSplit2v2Bot.act expects 1D or 2D obs, got shape {arr.shape}")

    def act_batch(
        self,
        obs: np.ndarray,
        slots: np.ndarray | Sequence[int] | None = None,
    ) -> np.ndarray:
        arr = np.asarray(obs, dtype=np.float32)
        if arr.ndim == 1:
            s0 = None if slots is None else int(slots[0])
            return self._act_single(arr, slot=s0)[None, :]
        out = np.zeros((arr.shape[0], ACT_DIM_V4), dtype=np.float32)
        for i in range(arr.shape[0]):
            si = None if slots is None else int(slots[i])
            out[i] = self._act_single(arr[i], slot=si)
        return out
