"""Strict Schema, Anti-Cheat Physics Validator, and Brain Architecture Validator
for BattleBench Fluid 3D AI Model Benchmark submissions.
"""
import importlib.util
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn

from env3d import CPart3D

# --- Anti-Cheat Budgets (identical for every contestant!) ---
MIN_PARTS = 4
MAX_PARTS = 14
MIN_MOTORS = 2
MAX_MOTORS = 10
MAX_TOTAL_TORQUE = 42.0
MAX_TOTAL_AREA = 10000.0
MAX_SPAN_X = 220.0
MAX_SPAN_Y = 120.0
MAX_SPAN_Z = 150.0
MAX_BRAIN_PARAMS = 250_000
MAX_BRAIN_MS_B64 = 15.0  # generous CPU ceiling (target <5ms)

TEAM_OBS_DIM = 68
TEAM_ACT_DIM = 6


def _q_from_axis_deg(u, deg):
    l = math.sqrt(u[0]*u[0] + u[1]*u[1] + u[2]*u[2])
    if l < 1e-9:
        return (1.0, 0.0, 0.0, 0.0)
    ux, uy, uz = u[0]/l, u[1]/l, u[2]/l
    h = 0.5 * math.radians(deg)
    s, c = math.sin(h), math.cos(h)
    return (c, ux*s, uy*s, uz*s)


def _q_mul(a, b):
    return (
        a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3],
        a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2],
        a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1],
        a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0],
    )


def _q_rot(q, v):
    w, x, y, z = q
    vx, vy, vz = v
    tx = 2.0 * (y*vz - z*vy)
    ty = 2.0 * (z*vx - x*vz)
    tz = 2.0 * (x*vy - y*vx)
    return (
        vx + w*tx + (y*tz - z*ty),
        vy + w*ty + (z*tx - x*tz),
        vz + w*tz + (x*ty - y*tx),
    )


def validate_body_spec(body: dict):
    """Validate a contestant body.json against all BattleBench 3D physics & anti-cheat rules.
    Returns (ok: bool, errors: list[str], report: dict, spec_dict: dict | None).
    """
    errors = []
    for req in ("id", "name", "parts"):
        if req not in body:
            errors.append(f"Missing top-level field '{req}'")
    if errors:
        return False, errors, {}, None

    parts = body["parts"]
    if not isinstance(parts, list):
        return False, ["'parts' must be a list"], {}, None
    if not (MIN_PARTS <= len(parts) <= MAX_PARTS):
        errors.append(f"Part count {len(parts)} out of bounds [{MIN_PARTS}, {MAX_PARTS}]")

    n_motors = 0
    total_torque = 0.0
    total_area = 0.0
    total_mass = 0.0
    world_pos = []
    world_q = []
    half_ext = []

    min_x, max_x = 1e9, -1e9
    min_y, max_y = 1e9, -1e9
    min_z, max_z = 1e9, -1e9

    built_parts = []
    for i, p in enumerate(parts):
        try:
            shape = int(p["shape"])
            parent = int(p["parent_idx"])
            jtype = int(p["jtype"])
            lx = float(p.get("lx", 20.0))
            ly = float(p.get("ly", 10.0))
            lz = float(p.get("lz", 4.0))
            r = float(p.get("r", 0.0))
            ax, ay, az = float(p.get("ax", 0.0)), float(p.get("ay", 0.0)), float(p.get("az", 0.0))
            bx, by, bz = float(p.get("bx", 0.0)), float(p.get("by", 0.0)), float(p.get("bz", 0.0))
            ux, uy, uz = float(p.get("ux", 0.0)), float(p.get("uy", 1.0)), float(p.get("uz", 0.0))
            ref_deg = float(p.get("ref_deg", 0.0))
            min_deg = float(p.get("min_deg", -45.0))
            max_deg = float(p.get("max_deg", 45.0))
            torque = float(p.get("torque", 0.0))
            speed = float(p.get("speed", 0.0))
            density = float(p.get("density", 1.0))
            bounce = float(p.get("bounce", 0.95))
            color = str(p.get("color", body.get("accent", "#22d3ee")))
            role = str(p.get("role", "head" if i == 0 else "body"))
        except Exception as e:
            errors.append(f"Part {i}: invalid field type ({e})")
            continue

        for val_name, val in [("lx", lx), ("ly", ly), ("lz", lz), ("r", r), ("density", density), ("torque", torque), ("speed", speed)]:
            if not math.isfinite(val):
                errors.append(f"Part {i}: non-finite {val_name}")

        if i == 0:
            if shape != 0 or parent != -1 or jtype != 0:
                errors.append("Part 0 (head) must have shape=0, parent_idx=-1, jtype=0")
            if not (9.0 <= r <= 15.0):
                errors.append(f"Part 0 radius {r} out of [9.0, 15.0]")
            if not (0.8 <= density <= 2.0):
                errors.append(f"Part 0 density {density} out of [0.8, 2.0]")
            lx = ly = lz = 2.0 * r
            hx = hy = hz = r
            pos = (0.0, 0.0, 0.0)
            q = (1.0, 0.0, 0.0, 0.0)
            m = max(1.2, (4.0 / 3.0) * math.pi * (r ** 3) * 0.00035 * density)
            total_mass += m
        else:
            if shape != 1:
                errors.append(f"Part {i}: child parts must have shape=1 (box)")
            if not (0 <= parent < i):
                errors.append(f"Part {i}: parent_idx={parent} must satisfy 0 <= parent_idx < {i}")
            if jtype not in (1, 2):
                errors.append(f"Part {i}: jtype={jtype} must be 1 (weld) or 2 (motor hinge)")
            if not (6.0 <= lx <= 46.0 and 2.0 <= ly <= 34.0 and 2.0 <= lz <= 42.0):
                errors.append(f"Part {i}: box dims ({lx},{ly},{lz}) out of bounds ([6..46],[2..34],[2..42])")
            if not (0.5 <= density <= 2.0):
                errors.append(f"Part {i}: density {density} out of [0.5, 2.0]")
            if not (0.4 <= bounce <= 1.15):
                errors.append(f"Part {i}: bounce {bounce} out of [0.4, 1.15]")
            if math.sqrt(ux*ux + uy*uy + uz*uz) < 1e-4:
                errors.append(f"Part {i}: hinge axis (ux,uy,uz) must be non-zero")
            if jtype == 2:
                n_motors += 1
                total_torque += torque
                if not (-65.0 <= min_deg <= 0.0 and 0.0 <= max_deg <= 65.0 and (max_deg - min_deg) >= 20.0):
                    errors.append(f"Part {i}: angle limits [{min_deg}, {max_deg}] invalid (need [-65..0], [0..65], span>=20)")
                if not (0.5 <= torque <= 5.5):
                    errors.append(f"Part {i}: torque {torque} out of [0.5, 5.5]")
                if not (1.0 <= speed <= 8.0):
                    errors.append(f"Part {i}: speed {speed} out of [1.0, 8.0]")
            hx, hy, hz = lx * 0.5, ly * 0.5, lz * 0.5
            total_area += (lx * ly + lx * lz + ly * lz)
            total_mass += max(0.28, lx * ly * lz * 0.00045 * density)

            # Physical anchor proximity check (no floating remote paddles!)
            if 0 <= parent < len(half_ext):
                phx, phy, phz = half_ext[parent]
                if abs(ax) > 1.25 * phx + 2.0 or abs(ay) > 1.25 * phy + 2.0 or abs(az) > 1.25 * phz + 2.0:
                    errors.append(f"Part {i}: parent anchor ({ax},{ay},{az}) detaches outside parent half-extents ({phx},{phy},{phz})")
            if abs(bx) > 1.25 * hx + 2.0 or abs(by) > 1.25 * hy + 2.0 or abs(bz) > 1.25 * hz + 2.0:
                errors.append(f"Part {i}: child anchor ({bx},{by},{bz}) detaches outside child half-extents ({hx},{hy},{hz})")

            # Rest-pose world kinematics for bounding-box budget check
            if 0 <= parent < len(world_pos):
                pq = world_q[parent]
                pp = world_pos[parent]
                q_ref = _q_from_axis_deg((ux, uy, uz), ref_deg)
                q = _q_mul(pq, q_ref)
                wa = _q_rot(pq, (ax, ay, az))
                wb = _q_rot(q, (bx, by, bz))
                pos = (pp[0] + wa[0] - wb[0], pp[1] + wa[1] - wb[1], pp[2] + wa[2] - wb[2])
            else:
                pos, q = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)

        world_pos.append(pos)
        world_q.append(q)
        half_ext.append((hx, hy, hz))

        # Accumulate bounding box corners
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                for sz in (-1.0, 1.0):
                    rc = _q_rot(q, (sx * hx, sy * hy, sz * hz))
                    wx, wy, wz = pos[0] + rc[0], pos[1] + rc[1], pos[2] + rc[2]
                    min_x, max_x = min(min_x, wx), max(max_x, wx)
                    min_y, max_y = min(min_y, wy), max(max_y, wy)
                    min_z, max_z = min(min_z, wz), max(max_z, wz)

        built_parts.append({
            "c": CPart3D(
                shape=shape, parent_idx=parent, jtype=jtype,
                lx=lx, ly=ly, lz=lz, r=r,
                ax=ax, ay=ay, az=az, bx=bx, by=by, bz=bz,
                ux=ux, uy=uy, uz=uz, ref_deg=ref_deg, min_deg=min_deg, max_deg=max_deg,
                torque=torque, speed=speed, density=density, bounce=bounce,
            ),
            "meta": {
                "shape": "sphere" if shape == 0 else "box",
                "lx": lx, "ly": ly, "lz": lz, "r": r,
                "color": color, "role": role,
            },
        })

    span_x = max_x - min_x if max_x > min_x else 0.0
    span_y = max_y - min_y if max_y > min_y else 0.0
    span_z = max_z - min_z if max_z > min_z else 0.0

    if not (MIN_MOTORS <= n_motors <= MAX_MOTORS):
        errors.append(f"Motor count {n_motors} out of bounds [{MIN_MOTORS}, {MAX_MOTORS}]")
    if total_torque > MAX_TOTAL_TORQUE:
        errors.append(f"Total motor torque {total_torque:.1f} exceeds budget {MAX_TOTAL_TORQUE}")
    if total_area > MAX_TOTAL_AREA:
        errors.append(f"Total fin surface area {total_area:.0f} exceeds budget {MAX_TOTAL_AREA:.0f}")
    if span_x > MAX_SPAN_X or span_y > MAX_SPAN_Y or span_z > MAX_SPAN_Z:
        errors.append(
            f"Rest-pose span ({span_x:.1f} x {span_y:.1f} x {span_z:.1f}) exceeds "
            f"({MAX_SPAN_X} x {MAX_SPAN_Y} x {MAX_SPAN_Z})"
        )

    report = {
        "id": str(body["id"]),
        "name": str(body["name"]),
        "n_parts": len(parts),
        "n_motors": n_motors,
        "total_torque": round(total_torque, 2),
        "total_area": round(total_area, 1),
        "total_mass": round(total_mass, 2),
        "span_xyz": [round(span_x, 1), round(span_y, 1), round(span_z, 1)],
    }
    spec_dict = {
        "id": str(body["id"]),
        "name": str(body["name"]),
        "subtitle": str(body.get("subtitle", "")),
        "accent": str(body.get("accent", "#22d3ee")),
        "parts": built_parts,
    }
    return len(errors) == 0, errors, report, (spec_dict if len(errors) == 0 else None)


def validate_config(cfg: dict):
    errors = []
    mh = int(cfg.get("motor_hidden", 24))
    if not (16 <= mh <= 40):
        errors.append(f"motor_hidden={mh} out of [16, 40]")
    mappo = cfg.get("mappo", {})
    lr = float(mappo.get("lr", 3e-4))
    gamma = float(mappo.get("gamma", 0.99))
    lam = float(mappo.get("gae_lambda", 0.95))
    clip_eps = float(mappo.get("clip_eps", 0.2))
    ent = float(mappo.get("ent_coef", 0.005))
    vf_coef = float(mappo.get("vf_coef", 0.5))
    if not (5e-5 <= lr <= 1e-3):
        errors.append(f"mappo.lr={lr} out of [5e-5, 1e-3]")
    if not (0.95 <= gamma <= 0.999):
        errors.append(f"mappo.gamma={gamma} out of [0.95, 0.999]")
    if not (0.85 <= lam <= 0.99):
        errors.append(f"mappo.gae_lambda={lam} out of [0.85, 0.99]")
    if not (0.10 <= clip_eps <= 0.30):
        errors.append(f"mappo.clip_eps={clip_eps} out of [0.10, 0.30]")
    if not (0.0005 <= ent <= 0.02):
        errors.append(f"mappo.ent_coef={ent} out of [0.0005, 0.02]")
    if not (0.20 <= vf_coef <= 1.0):
        errors.append(f"mappo.vf_coef={vf_coef} out of [0.20, 1.0]")
    aux = cfg.get("aux_shaping", {})
    for k in ("pod_bonus_scale", "ball_progress_scale", "approach_scale"):
        v = float(aux.get(k, 1.0))
        if not (0.2 <= v <= 2.5):
            errors.append(f"aux_shaping.{k}={v} out of [0.2, 2.5]")
    return len(errors) == 0, errors


def load_and_validate_brain(brain_py_path: str, brain_kwargs: dict | None = None):
    """Dynamically load ContestantBrain3D from brain.py and verify interface, param budget,
    gradient flow, numerical finiteness, and CPU batch latency."""
    errors = []
    if not os.path.exists(brain_py_path):
        return False, [f"Missing {brain_py_path}"], {}, None

    try:
        spec = importlib.util.spec_from_file_location("contestant_brain_mod", brain_py_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cls = getattr(mod, "ContestantBrain3D", None)
        if cls is None or not issubclass(cls, nn.Module):
            return False, ["brain.py must define a PyTorch nn.Module class named ContestantBrain3D"], {}, None
        kw = dict(brain_kwargs or {})
        model = cls(obs_dim=TEAM_OBS_DIM, act_dim=TEAM_ACT_DIM, **kw)
    except Exception as e:
        return False, [f"Failed to instantiate ContestantBrain3D: {e}"], {}, None

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if n_params > MAX_BRAIN_PARAMS:
        errors.append(f"Trainable params {n_params:,} exceeds cap {MAX_BRAIN_PARAMS:,}")
    if not hasattr(model, "log_std") or not isinstance(model.log_std, nn.Parameter) or tuple(model.log_std.shape) != (TEAM_ACT_DIM,):
        errors.append("ContestantBrain3D must define learnable nn.Parameter self.log_std of shape (6,)")

    # Forward + backward + latency verification
    try:
        x = torch.randn(64, TEAM_OBS_DIM)
        mean, val = model(x)
        if tuple(mean.shape) != (64, TEAM_ACT_DIM):
            errors.append(f"action_mean shape {tuple(mean.shape)} != (64, {TEAM_ACT_DIM})")
        if tuple(val.shape) != (64,):
            errors.append(f"value shape {tuple(val.shape)} != (64,)")
        if not torch.isfinite(mean).all() or not torch.isfinite(val).all():
            errors.append("Non-finite output in forward pass")

        loss = mean.pow(2).mean() + val.pow(2).mean() + model.log_std.pow(2).mean()
        loss.backward()
        has_grad = any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
        if not has_grad:
            errors.append("No finite gradients flowed during backward pass")

        # Latency benchmark (median over 20 runs at B=64)
        model.eval()
        times = []
        with torch.no_grad():
            for _ in range(20):
                t0 = time.perf_counter()
                model(x)
                times.append((time.perf_counter() - t0) * 1000.0)
        med_ms = float(np.median(times))
        if med_ms > MAX_BRAIN_MS_B64:
            errors.append(f"CPU latency {med_ms:.2f} ms (B=64) exceeds cap {MAX_BRAIN_MS_B64} ms")
    except Exception as e:
        errors.append(f"Forward/backward test failed: {e}")
        med_ms = -1.0

    report = {
        "n_params": int(n_params),
        "cpu_ms_b64": round(med_ms, 2),
        "class_name": model.__class__.__name__,
    }
    return len(errors) == 0, errors, report, (model if len(errors) == 0 else None)


if __name__ == "__main__":
    # Self-test: validate all 4 reference species against our own anti-cheat spec!
    from env3d import SPECIES_3D
    print("=== Verifying Reference 3D Species Against Contestant Spec Budgets ===")
    for sp_id, fn in SPECIES_3D.items():
        sp = fn()
        body_json = {
            "id": sp["id"], "name": sp["name"], "subtitle": sp["subtitle"], "accent": sp["accent"],
            "parts": [
                {
                    "shape": int(p["c"].shape), "parent_idx": int(p["c"].parent_idx), "jtype": int(p["c"].jtype),
                    "lx": float(p["c"].lx), "ly": float(p["c"].ly), "lz": float(p["c"].lz), "r": float(p["c"].r),
                    "ax": float(p["c"].ax), "ay": float(p["c"].ay), "az": float(p["c"].az),
                    "bx": float(p["c"].bx), "by": float(p["c"].by), "bz": float(p["c"].bz),
                    "ux": float(p["c"].ux), "uy": float(p["c"].uy), "uz": float(p["c"].uz),
                    "ref_deg": float(p["c"].ref_deg), "min_deg": float(p["c"].min_deg), "max_deg": float(p["c"].max_deg),
                    "torque": float(p["c"].torque), "speed": float(p["c"].speed),
                    "density": float(p["c"].density), "bounce": float(p["c"].bounce),
                    "color": p["meta"]["color"], "role": p["meta"]["role"],
                }
                for p in sp["parts"]
            ],
        }
        ok, errs, rep, _ = validate_body_spec(body_json)
        print(f"  {sp_id:10s} | ok={ok} | {rep} | errs={errs}")
