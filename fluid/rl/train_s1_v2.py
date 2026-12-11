#!/usr/bin/env python3
"""Unified core_team Stage-1 v2 Agile Swimmer Trainer (Milestone M2, F10/F12).

Trains omnidirectional LocalNet v2 swimmers directly inside core_team physics
(SUB=3, ITER=8, POS_ITER=2, 20 Hz, 5% coast/brake floor, bevel walls) using
Batched NumPy Antithetic Centered-Rank Momentum OpenAI-ES with:
  - Exact 0-lag external command injection (seg_obs[:, :M, 10/11/12/14])
  - Command-channel boosted orthogonal initialization
  - Multi-primitive Rollout A (fwd -> sprint-gated brake, +/-yaw pivot, reverse)
    + Rollout B (45-deg bevel corner & straight-wall escape + continuous command cube)
  - Bounded tanh + softmin_0.25 bottleneck fitness (prevents do-nothing & blind shortcuts)
  - Multi-body family training for fallback families:
      * 2:Flatworm  -> [2:Flatworm, 4:Mantis, 5:Thresher, 6:Bulwark]
      * 3:Jellyfish -> [3:Jellyfish, 15:Aegis]
  - Hall-of-Fame certification tracking via certify_swimmers.certify_species
  - Compact float64 _r4 JSON export (format_version=2)

Usage:
  python fluid/rl/train_s1_v2.py --species 16 --out fluid/trained/Moray_s1_v2.json
  python fluid/rl/train_s1_v2.py --all-core --out-dir fluid/trained
  python fluid/rl/train_s1_v2.py --species 16 --smoke --out-dir /tmp/smoke_test
"""
import os

# Mandatory single-thread BLAS/OpenMP before numpy import to avoid Rayon spin contention on 2 vCPUs.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import math
import sys
import time

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
FLUID_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
DEFAULT_TRAINED_DIR = os.path.join(FLUID_DIR, "trained")
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from team_env import (
    MAX_MOTORS,
    MSG_DIM,
    SEG_OBS_DIM,
    VecS1AgilityEnv,
    build_prop_topology,
)
from certify_swimmers import (
    DEFAULT_CORNER_SEEDS,
    DEFAULT_OPEN_TRIALS,
    DEFAULT_STRAIGHT_WALL_SEEDS,
    THRESHOLDS,
    TRAINED_SPECIES_IDS,
    _probe_spawn_geom,
    _ray_clearance_bevel,
    certify_species,
    get_sym_signs,
    load_organisms,
)

# Multi-body training families so fallback species certify cleanly on shared weights
FAMILY_MAP = {
    2: [2, 4, 5, 6],   # Flatworm, Mantis, Thresher, Bulwark (identical M=24 topology)
    3: [3, 15],        # Jellyfish (M=28), Aegis (M=22) (shared bell+tendril grammar)
}

IN_DIM = SEG_OBS_DIM + 2 * MSG_DIM  # 24


def param_layout(seg_hidden):
    """Return (total_dim, slices_dict) for flat LocalNet parameter vector."""
    H = int(seg_hidden)
    specs = [
        ("w_fc", (H, IN_DIM)),
        ("b_fc", (H,)),
        ("w_ih", (3 * H, H)),
        ("b_ih", (3 * H,)),
        ("w_hh", (3 * H, H)),
        ("b_hh", (3 * H,)),
        ("w_act", (1, H)),
        ("b_act", (1,)),
        ("w_msg", (MSG_DIM, H)),
        ("b_msg", (MSG_DIM,)),
    ]
    off = 0
    layout = {}
    for name, shape in specs:
        sz = int(np.prod(shape))
        layout[name] = (off, off + sz, shape)
        off += sz
    return off, layout


def _ortho_matrix(rng, rows, cols, gain=1.0):
    """Generate semi-orthogonal matrix of shape (rows, cols) via QR decomposition."""
    a = rng.standard_normal((rows, cols))
    if rows < cols:
        a = a.T
    q, r = np.linalg.qr(a)
    d = np.diag(r)
    q = q * np.sign(np.where(d == 0.0, 1.0, d))
    if rows < cols:
        q = q.T
    return (q * float(gain)).astype(np.float32)


def init_theta_orthogonal(seg_hidden, rng, is_bilateral=False):
    """Command-channel boosted orthogonal initialization for fast multi-primitive discovery."""
    H = int(seg_hidden)
    total_dim, layout = param_layout(H)
    theta = np.zeros(total_dim, dtype=np.float32)

    w_fc = _ortho_matrix(rng, H, IN_DIM, gain=math.sqrt(2.0))
    # Boost command channels [v_fwd_cmd, sym*yaw_cmd, sym*v_lat_cmd, effort],
    # structural coords [chain_pos, row_pos, depth], & heartbeat [18, 19]
    w_fc[:, [10, 11, 12, 14]] *= 2.2
    w_fc[:, [7, 8, 9]] *= 1.4
    w_fc[:, [18, 19]] *= 1.4
    if is_bilateral:
        # Differential thrust prior at gen 0 (unconstrained during ES): left forward + right reverse -> +w
        w_fc[:, 11] = (-0.85 * w_fc[:, 10] + 0.50 * w_fc[:, 11]).astype(np.float32)

    w_ih = np.vstack([_ortho_matrix(rng, H, H, gain=1.0) for _ in range(3)])
    w_hh = np.vstack([_ortho_matrix(rng, H, H, gain=1.0) for _ in range(3)])
    w_act = _ortho_matrix(rng, 1, H, gain=0.30)
    w_msg = _ortho_matrix(rng, MSG_DIM, H, gain=0.50)

    vals = {
        "w_fc": w_fc,
        "b_fc": np.zeros((H,), dtype=np.float32),
        "w_ih": w_ih,
        "b_ih": np.zeros((3 * H,), dtype=np.float32),
        "w_hh": w_hh,
        "b_hh": np.zeros((3 * H,), dtype=np.float32),
        "w_act": w_act,
        "b_act": np.zeros((1,), dtype=np.float32),
        "w_msg": w_msg,
        "b_msg": np.zeros((MSG_DIM,), dtype=np.float32),
    }
    for k, (lo, hi, _) in layout.items():
        theta[lo:hi] = vals[k].reshape(-1)
    return theta


def fit_cpg_prior(seg_hidden, body_kind="spine", rng_seed=101, steps=550):
    """Stage-0 CPG prior warm-start (PyTorch BC, ~1.5s) before full ES in core_team.

    Fits a standard LocalNet GRU to a fast-responding, non-latching, full-command-cube prior
    over synthetic seg_obs vectors for the organism's general locomotion morphology:
      - 'spine':    centerline traveling-wave swimmer (Moray, Serpent) + accordion drag brake
      - 'oar':      bilateral 2-segment feathered rowing oars (Corsair, Trident, Paramecium, Flatworm family)
      - 'tentacle': bilateral multi-segment tentacle chains (Jellyfish, Aegis)
    Includes continuous v_fwd/yaw/effort, half-effort cruise, combined forward+turn arcs,
    zero open-water wn_fwd sensitivity, and 2-step command-switch unrolling so GRU hidden
    states never latch across hot transitions. Always followed by full unconstrained
    Momentum OpenAI-ES optimization inside VecS1AgilityEnv.
    """
    import torch
    import torch.nn as nn

    torch.set_num_threads(1)
    torch.manual_seed(int(rng_seed))
    H = int(seg_hidden)
    is_bilateral = (body_kind != "spine")

    fc = nn.Linear(IN_DIM, H)
    gru = nn.GRUCell(H, H)
    head_act = nn.Linear(H, 1)
    head_msg = nn.Linear(H, MSG_DIM)
    params = list(fc.parameters()) + list(gru.parameters()) + list(head_act.parameters()) + list(head_msg.parameters())
    n_steps = 1500 if body_kind == "spine" else int(steps)
    opt = torch.optim.Adam(params, lr=1.5e-2 if body_kind == "spine" else 8e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-3) if body_kind == "spine" else None

    rng = np.random.default_rng(int(rng_seed))
    B = 1024

    def _sample_batch(ph_arr, ch_arr, dep_arr):
        x = np.zeros((B, IN_DIM), dtype=np.float32)
        sin_t = np.sin(ph_arr)
        cos_t = np.cos(ph_arr)

        # Balanced command regimes spanning the full cube + hot-chain critical points (2x brake weight for spines)
        n_modes = 9 if body_kind == "spine" else 8
        mode = rng.integers(0, n_modes, size=B)
        vf_cmd = np.zeros(B, dtype=np.float32)
        yw_cmd = np.zeros(B, dtype=np.float32)
        vl_cmd = np.zeros(B, dtype=np.float32)
        ef_cmd = np.ones(B, dtype=np.float32)
        vf_vel = rng.uniform(-0.6, 0.9, size=B).astype(np.float32)
        w_vel = rng.uniform(-0.8, 0.8, size=B).astype(np.float32)

        m0 = mode == 0  # full forward sprint
        vf_cmd[m0] = 1.0
        m1 = mode == 1  # full reverse
        vf_cmd[m1] = -1.0
        m2 = mode == 2  # pure +yaw
        yw_cmd[m2] = 1.0
        m3 = mode == 3  # pure -yaw
        yw_cmd[m3] = -1.0
        m4 = (mode == 4) | (mode == 8)  # active brake (effort = 0) from fwd/rev/spin
        ef_cmd[m4] = 0.0
        vf_vel[m4] = rng.uniform(-0.6, 1.0, size=int(np.sum(m4))).astype(np.float32)
        w_vel[m4] = rng.uniform(-1.0, 1.0, size=int(np.sum(m4))).astype(np.float32)
        m5 = mode == 5  # half-effort & intermediate forward cruise (strictly positive!)
        n5 = int(np.sum(m5))
        vf_cmd[m5] = rng.uniform(0.35, 0.75, size=n5).astype(np.float32)
        ef_cmd[m5] = rng.uniform(0.35, 0.75, size=n5).astype(np.float32)
        m6 = mode == 6  # combined forward+turn arcs [+1, +/-0.8, 0, 1]
        n6 = int(np.sum(m6))
        vf_cmd[m6] = rng.uniform(0.75, 1.0, size=n6).astype(np.float32)
        yw_cmd[m6] = rng.choice(np.array([-0.8, 0.8], dtype=np.float32), size=n6) + rng.uniform(-0.15, 0.15, size=n6).astype(np.float32)
        ef_cmd[m6] = rng.uniform(0.8, 1.0, size=n6).astype(np.float32)
        m7 = mode == 7  # full continuous command cube
        n7 = int(np.sum(m7))
        vf_cmd[m7] = rng.uniform(-1.0, 1.0, size=n7).astype(np.float32)
        yw_cmd[m7] = rng.uniform(-1.0, 1.0, size=n7).astype(np.float32)
        vl_cmd[m7] = rng.uniform(-0.7, 0.7, size=n7).astype(np.float32)
        ef_cmd[m7] = rng.uniform(0.0, 1.0, size=n7).astype(np.float32)

        x[:, 0] = rng.uniform(-0.4, 0.4, size=B)
        x[:, 1] = rng.uniform(-0.4, 0.4, size=B)
        x[:, 2] = rng.uniform(-0.8, 0.8, size=B)
        x[:, 3] = vf_vel
        x[:, 4] = rng.uniform(-0.3, 0.3, size=B)
        x[:, 5] = rng.uniform(0.45, 1.0, size=B) if is_bilateral else 0.55
        x[:, 6] = 1.0 if is_bilateral else 0.0
        x[:, 7] = ch_arr
        x[:, 8] = rng.uniform(-0.8, 1.0, size=B) if is_bilateral else (1.0 - 2.0 * ch_arr)
        x[:, 9] = dep_arr
        x[:, 10] = vf_cmd
        x[:, 11] = yw_cmd
        x[:, 12] = vl_cmd
        x[:, 13] = vf_vel
        x[:, 14] = ef_cmd
        x[:, 15] = w_vel
        x[:, 16] = (rng.uniform(0.0, 1.0, size=B) < 0.12).astype(np.float32)
        # Uniform random wn_fwd with ZERO effect on target -> open-water heading invariance!
        x[:, 17] = rng.uniform(-1.0, 1.0, size=B)
        x[:, 18] = sin_t
        x[:, 19] = cos_t
        x[:, 20:24] = rng.uniform(-0.5, 0.5, size=(B, 4))

        # Smooth effort gate: 0 at effort=0 (brake), 1 for effort >= 0.25 (physics scales torque by 0.05+0.95*effort)
        blend = np.clip((ef_cmd - 0.05) / 0.20, 0.0, 1.0)
        if body_kind == "oar":
            eff_d = np.clip(vf_cmd - 1.15 * yw_cmd, -1.0, 1.0)
            pos_d = np.maximum(eff_d, 0.0)
            neg_d = np.maximum(-eff_d, 0.0)
            pos_amp = np.sqrt(pos_d + 1e-6) - 1e-3
            neg_amp = np.sqrt(neg_d + 1e-6) - 1e-3
            is_blade = dep_arr > 0.5
            fwd_w = np.clip(np.where(is_blade, -0.65 + cos_t, -0.55 + sin_t), -1.0, 1.0)
            rev_w = np.clip(np.where(is_blade, -0.65 - cos_t, sin_t), -1.0, 1.0)
            drive_u = 0.96 * pos_amp * fwd_w + 0.96 * neg_amp * rev_w
            tgt = np.clip(blend * drive_u, -0.96, 0.96).astype(np.float32)
        elif body_kind == "tentacle":
            eff_d = np.clip(vf_cmd - 1.25 * yw_cmd, -1.0, 1.0)
            pos_d = np.maximum(eff_d, 0.0)
            neg_d = np.maximum(-eff_d, 0.0)
            pos_amp = np.sqrt(pos_d + 1e-6) - 1e-3
            neg_amp = np.sqrt(neg_d + 1e-6) - 1e-3
            fwd_w = np.sin(ph_arr - 6.0 * ch_arr)
            rev_w = np.sin(ph_arr + 3.0 * ch_arr)
            drive_u = 0.96 * pos_amp * fwd_w + 0.96 * neg_amp * rev_w
            tgt = np.clip(blend * drive_u, -0.96, 0.96).astype(np.float32)
        else:
            # Centerline spine CPG prior (Moray, Serpent):
            # Forward wave sin(wt - 6*ch), Reverse sin(wt + 10*ch), Yaw curvature -0.66*yw,
            # Static accordion hydrodynamic drag pose at effort=0 (31x normal drag, works from fwd/rev/pivot!)
            fwd_w = np.sin(ph_arr - 6.0 * ch_arr)
            rev_w = np.sin(ph_arr + 10.0 * ch_arr)
            pos_vf = np.maximum(vf_cmd, 0.0)
            neg_vf = np.maximum(-vf_cmd, 0.0)
            pos_amp = np.sqrt(pos_vf + 1e-6) - 1e-3
            neg_amp = np.sqrt(neg_vf + 1e-6) - 1e-3
            yaw_w = -0.66 * yw_cmd + 0.24 * np.sin(ph_arr - 5.0 * ch_arr) * np.abs(yw_cmd)
            drive_u = 0.48 * pos_amp * fwd_w + 0.90 * neg_amp * rev_w + yaw_w
            brk_u = 0.96 * np.sin(2.0 * math.pi * 2.8 * ch_arr + 0.6)
            tgt = np.clip(blend * drive_u + (1.0 - blend) * brk_u, -0.96, 0.96).astype(np.float32)
        return x, tgt

    for step in range(n_steps):
        if body_kind == "oar":
            dep = (rng.uniform(0.0, 1.0, size=B) > 0.5).astype(np.float32)
            ch = np.where(dep > 0.5, 0.90, 0.27).astype(np.float32)
        elif body_kind == "tentacle":
            dep = (rng.uniform(0.0, 1.0, size=B) > 0.5).astype(np.float32)
            ch = rng.uniform(0.0, 1.0, size=B).astype(np.float32)
        else:
            dep = (rng.uniform(0.0, 1.0, size=B) > 0.5).astype(np.float32)
            ch = rng.uniform(0.0, 1.0, size=B).astype(np.float32)

        ph1 = rng.uniform(0.0, 2.0 * math.pi, size=B).astype(np.float32)
        ph2 = ph1 + float(2.0 * math.pi * 2.2 * 0.05)

        # Two consecutive steps with independent commands -> teaches instant non-latching GRU transitions!
        x1, y1 = _sample_batch(ph1, ch, dep)
        x2, y2 = _sample_batch(ph2, ch, dep)

        xt1 = torch.from_numpy(x1)
        yt1 = torch.from_numpy(y1).unsqueeze(-1)
        xt2 = torch.from_numpy(x2)
        yt2 = torch.from_numpy(y2).unsqueeze(-1)

        # Mix cold h0=0 and arbitrary hot h0 ~ Uniform[-0.9, 0.9]
        h0 = torch.empty((B, H), dtype=torch.float32).uniform_(-0.9, 0.9)
        h0[: B // 4].zero_()

        h1 = gru(torch.tanh(fc(xt1)), h0)
        pred1 = torch.tanh(head_act(h1))
        h2 = gru(torch.tanh(fc(xt2)), h1)
        pred2 = torch.tanh(head_act(h2))

        loss = (
            0.45 * torch.mean((pred1 - yt1) ** 2)
            + 0.55 * torch.mean((pred2 - yt2) ** 2)
            + 0.002 * (torch.mean(head_msg(h1) ** 2) + torch.mean(head_msg(h2) ** 2))
            + 0.005 * torch.mean(fc.weight[:, 17] ** 2)  # suppress open-water wn_fwd leakage
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()

    w_dict = {
        "seg_hidden": H,
        "w_fc": fc.weight.detach().cpu().numpy(),
        "b_fc": fc.bias.detach().cpu().numpy(),
        "w_ih": gru.weight_ih.detach().cpu().numpy(),
        "b_ih": gru.bias_ih.detach().cpu().numpy(),
        "w_hh": gru.weight_hh.detach().cpu().numpy(),
        "b_hh": gru.bias_hh.detach().cpu().numpy(),
        "w_act": head_act.weight.detach().cpu().numpy(),
        "b_act": head_act.bias.detach().cpu().numpy(),
        "w_msg": head_msg.weight.detach().cpu().numpy(),
        "b_msg": head_msg.bias.detach().cpu().numpy(),
    }
    theta, _ = pack_dict_to_theta(w_dict)
    print(f"[cpg-init] Fitted Stage-0 non-latching {body_kind} CPG prior (H={H}, final_mse={float(loss.item()):.5f})", flush=True)
    return theta


def pack_dict_to_theta(w_dict):
    """Convert a LocalNet JSON weight dict to flat float32 theta vector."""
    H = int(w_dict["seg_hidden"])
    total_dim, layout = param_layout(H)
    theta = np.zeros(total_dim, dtype=np.float32)
    for k, (lo, hi, shape) in layout.items():
        theta[lo:hi] = np.asarray(w_dict[k], dtype=np.float32).reshape(shape).reshape(-1)
    return theta, H


def _r4_list(arr):
    return np.round(np.asarray(arr, dtype=np.float64), 4).tolist()


def theta_to_json_dict(theta, seg_hidden, meta=None):
    """Convert flat theta vector into compact float64 _r4 format_version=2 JSON dict."""
    H = int(seg_hidden)
    _, layout = param_layout(H)
    out = {
        "format_version": 2,
        "seg_obs_dim": SEG_OBS_DIM,
        "msg_dim": MSG_DIM,
        "seg_hidden": H,
        "meta": meta or {},
    }
    for k, (lo, hi, shape) in layout.items():
        arr = theta[lo:hi].reshape(shape)
        out[k] = _r4_list(arr)
    return out


class BodySpec:
    """Precomputed topology and symmetry masks for fast batched NumPy rollout on a body."""

    def __init__(self, org, bot_id):
        self.bot_id = int(bot_id)
        self.name = org["name"]
        M, mask, up_idx, dn_idx = build_prop_topology(org)
        self.M = int(M)
        self.sym = get_sym_signs(org)[: self.M]
        servos = [pt for pt in org["parts"] if pt.get("joint") == "servo" and int(pt.get("role", 0)) == 0]
        self.is_bilateral = all(float(pt.get("flank", 0.0)) != 0.0 for pt in servos[: self.M])
        unique_ch = len({round(float(pt.get("chainPos", pt.get("chain_pos", 0.0))), 2) for pt in servos[: self.M]})
        if not self.is_bilateral:
            self.body_kind = "spine"
        elif unique_ch >= 4:
            self.body_kind = "tentacle"
        else:
            self.body_kind = "oar"
        self.up_valid = (up_idx[: self.M] >= 0)
        self.dn_valid = (dn_idx[: self.M] >= 0)
        self.up_safe = np.where(self.up_valid, up_idx[: self.M], 0).astype(np.int64)
        self.dn_safe = np.where(self.dn_valid, dn_idx[: self.M], 0).astype(np.int64)
        self.up_mask = self.up_valid.astype(np.float32)[None, :, None]
        self.dn_mask = self.dn_valid.astype(np.float32)[None, :, None]


def _sigmoid_f32(x):
    x32 = np.clip(x, np.float32(-60.0), np.float32(60.0)).astype(np.float32)
    return (np.float32(1.0) / (np.float32(1.0) + np.exp(-x32))).astype(np.float32)


class BatchedPopulationPolicy:
    """Evaluates P distinct LocalNet parameter vectors simultaneously using batched NumPy @."""

    def __init__(self, thetas, seg_hidden):
        P = thetas.shape[0]
        H = int(seg_hidden)
        self.P = P
        self.H = H
        _, layout = param_layout(H)

        def _get(k):
            lo, hi, shape = layout[k]
            return thetas[:, lo:hi].reshape((P,) + shape)

        self.w_fc_T = np.ascontiguousarray(np.swapaxes(_get("w_fc"), 1, 2), dtype=np.float32)  # (P, 24, H)
        self.b_fc = np.ascontiguousarray(_get("b_fc")[:, None, :], dtype=np.float32)          # (P, 1, H)
        self.w_ih_T = np.ascontiguousarray(np.swapaxes(_get("w_ih"), 1, 2), dtype=np.float32) # (P, H, 3H)
        self.b_ih = np.ascontiguousarray(_get("b_ih")[:, None, :], dtype=np.float32)          # (P, 1, 3H)
        self.w_hh_T = np.ascontiguousarray(np.swapaxes(_get("w_hh"), 1, 2), dtype=np.float32) # (P, H, 3H)
        self.b_hh = np.ascontiguousarray(_get("b_hh")[:, None, :], dtype=np.float32)          # (P, 1, 3H)
        self.w_act = np.ascontiguousarray(np.swapaxes(_get("w_act"), 1, 2), dtype=np.float32) # (P, H, 1)
        self.b_act = np.ascontiguousarray(_get("b_act"), dtype=np.float32)                    # (P, 1)
        self.w_msg_T = np.ascontiguousarray(np.swapaxes(_get("w_msg"), 1, 2), dtype=np.float32) # (P, H, 2)
        self.b_msg = np.ascontiguousarray(_get("b_msg")[:, None, :], dtype=np.float32)        # (P, 1, 2)

    def run_episode(self, env, body, task_id, seed, n_steps, cmd_fn):
        """Run one n_steps episode across all P envs with 0-lag command injection.

        cmd_fn(t, cur_head, init_head) -> cmds array of shape (P, 4) float32.
        Returns (telem_hist (n_steps, P, 8), mean_da_sq (P,), init_head (P, 14)).
        """
        P, M, H = self.P, body.M, self.H
        for e in range(P):
            env.reset_one(e, body.bot_id, seed=seed, task_id=task_id)

        init_head = env.head_obs.copy()
        cur_seg = env.seg_obs
        cur_head = env.head_obs

        h = np.zeros((P, M, H), dtype=np.float32)
        msg = np.zeros((P, M, MSG_DIM), dtype=np.float32)
        x_in = np.zeros((P, M, IN_DIM), dtype=np.float32)
        out_act = np.zeros((P, MAX_MOTORS), dtype=np.float32)
        prev_act = np.zeros((P, M), dtype=np.float32)
        da_sq_sum = np.zeros((P,), dtype=np.float32)
        telem_hist = np.zeros((n_steps, P, 8), dtype=np.float32)

        sym_row = body.sym[None, :]
        up_safe, dn_safe = body.up_safe, body.dn_safe
        up_mask, dn_mask = body.up_mask, body.dn_mask

        for t in range(n_steps):
            cmds = cmd_fn(t, cur_head, init_head)
            # Zero-lag command injection into seg_obs
            cur_seg[:, :M, 10] = cmds[:, 0:1]
            cur_seg[:, :M, 11] = cmds[:, 1:2] * sym_row
            cur_seg[:, :M, 12] = cmds[:, 2:3] * sym_row
            cur_seg[:, :M, 14] = cmds[:, 3:4]

            x_in[:, :, :SEG_OBS_DIM] = cur_seg[:, :M, :SEG_OBS_DIM]
            x_in[:, :, SEG_OBS_DIM : SEG_OBS_DIM + MSG_DIM] = msg[:, up_safe, :] * up_mask
            x_in[:, :, SEG_OBS_DIM + MSG_DIM :] = msg[:, dn_safe, :] * dn_mask

            x_f = np.tanh(x_in @ self.w_fc_T + self.b_fc)
            gi = x_f @ self.w_ih_T + self.b_ih
            gh = h @ self.w_hh_T + self.b_hh

            rz = _sigmoid_f32(gi[:, :, : 2 * H] + gh[:, :, : 2 * H])
            r = rz[:, :, :H]
            z = rz[:, :, H:]
            n = np.tanh(gi[:, :, 2 * H :] + r * gh[:, :, 2 * H :])
            h = ((np.float32(1.0) - z) * n + z * h).astype(np.float32)

            act_m = np.tanh((h @ self.w_act).squeeze(-1) + self.b_act)
            msg = np.tanh(h @ self.w_msg_T + self.b_msg).astype(np.float32)

            if t > 0:
                diff = act_m - prev_act
                da_sq_sum += np.mean(diff * diff, axis=1)
            prev_act = act_m

            out_act[:, :M] = act_m
            cur_seg, cur_head, _, _, telem = env.step(out_act, cmds=cmds)
            telem_hist[t] = telem

        mean_da_sq = da_sq_sum / max(1, n_steps - 1)
        return telem_hist, mean_da_sq, init_head


def _softmin(arr, tau=0.25):
    """Smooth soft-min along axis=0 for array of shape (K, P)."""
    scaled = -arr / tau
    m = np.max(scaled, axis=0, keepdims=True)
    lse = m + np.log(np.mean(np.exp(scaled - m), axis=0, keepdims=True))
    return -(tau * lse).squeeze(0)


def _scan_training_seeds(orgs, bot_id):
    """Pre-scan diverse training-only seeds in [200..750] (strictly disjoint from cert 1..17 & unseen 1000+).

    Collects 24 random-heading task_id=0 open-water seeds (with generous 360-deg wall clearance so
    hot-chained rollouts span full wn_fwd in [-1, 1] without false wall hits), plus 12 true
    axis-aligned straight-wall seeds and 12 45-deg bevel corner seeds.
    """
    env = VecS1AgilityEnv(orgs, n_envs=1)
    open_pool = []
    sw_pool = []
    co_pool = []
    try:
        for s in range(200, 750):
            if len(open_pool) >= 24 and len(sw_pool) >= 12:
                break
            x, y, a, dw, wp, wn_f, _, wnx, wny, tw = _probe_spawn_geom(env, bot_id, s, task_id=0)
            if wp == 0.0 and tw < 0.5 and dw >= 220.0 and len(open_pool) < 24:
                fwd_r = _ray_clearance_bevel(x, y, a)
                rev_r = _ray_clearance_bevel(x, y, a + math.pi)
                if fwd_r >= 260.0 and rev_r >= 280.0:
                    open_pool.append((0, s))
            elif (abs(wnx) > 0.95 or abs(wny) > 0.95) and 50.5 <= dw <= 53.5 and wn_f < -0.5 and len(sw_pool) < 12:
                sw_pool.append(s)
        for s in range(200, 240):
            if len(co_pool) >= 12:
                break
            _, _, _, dw, _, wn_f, _, wnx, wny, _ = _probe_spawn_geom(env, bot_id, s, task_id=2)
            if abs(abs(wnx) - abs(wny)) < 0.1 and dw < 60.0 and wn_f < -0.5:
                co_pool.append(s)
    finally:
        env.close()
    if not open_pool:
        open_pool = [(1, 200)]
    return open_pool, sw_pool or [204, 205, 209, 215], co_pool or [200, 201, 202, 203]


def evaluate_population_on_body(env, pop_pol, body, gen, rng, total_gens=120, seed_pools=None, warm_start=False):
    """Evaluate population of P policies on one body using hot-chained & random-heading CRN rollouts.

    Rollout A (252 ticks, 1 continuous episode on random-heading task_id=0 open-water seed, ZERO reset!):
      Str1(30) -> Brk1(26) -> Rev(38) -> PivR(38) -> PivL(38) -> Str2(28) -> Half[0.5,0,0,0.5](28) -> Brk2(26)
    Rollout B (45 ticks, alternating 45-deg bevel corner & true straight-wall escape)
    Rollout C (85 ticks on a 2nd random-heading task_id=0 open-water seed, ZERO reset!):
      Cold Half[0.5,0,0,0.5](25) -> ArcR[+1,+0.8,0,1](30) -> ArcL[+1,-0.8,0,1](30)

    Returns (fitness (P,), diag_dict).
    """
    P = pop_pol.P
    prog = 1.0 if warm_start else min(1.0, (gen - 1) / 30.0)

    if seed_pools is not None:
        open_pool, sw_pool, co_pool = seed_pools
        open_tid_a, open_seed_a = open_pool[(gen * 5) % len(open_pool)]
        open_tid_c, open_seed_c = open_pool[(gen * 5 + 7) % len(open_pool)]
        sw_seed = sw_pool[(gen // 2) % len(sw_pool)]
        co_seed = co_pool[(gen // 2) % len(co_pool)]
    else:
        open_tid_a, open_seed_a = 1, int(200 + gen * 31)
        open_tid_c, open_seed_c = 1, int(201 + gen * 31)
        sw_seed = int(DEFAULT_STRAIGHT_WALL_SEEDS[(gen // 2) % len(DEFAULT_STRAIGHT_WALL_SEEDS)])
        co_seed = int(DEFAULT_CORNER_SEEDS[(gen // 2) % len(DEFAULT_CORNER_SEEDS)])

    da_accum = np.zeros((P,), dtype=np.float32)

    c_fwd = np.tile(np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32), (P, 1))
    c_brk = np.tile(np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32), (P, 1))
    c_rev = np.tile(np.array([-1.0, 0.0, 0.0, 1.0], dtype=np.float32), (P, 1))
    c_yp = np.tile(np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32), (P, 1))
    c_ym = np.tile(np.array([0.0, -1.0, 0.0, 1.0], dtype=np.float32), (P, 1))
    c_half = np.tile(np.array([0.5, 0.0, 0.0, 0.5], dtype=np.float32), (P, 1))
    c_arcr = np.tile(np.array([1.0, 0.8, 0.0, 1.0], dtype=np.float32), (P, 1))
    c_arcl = np.tile(np.array([1.0, -0.8, 0.0, 1.0], dtype=np.float32), (P, 1))

    # ------------------------------------------------------------------
    # Rollout A (260 ticks, ZERO GRU/msg reset between phases, random-heading open water!)
    #   0..30: Str1 | 30..62: Brk1 (32t, exact Gate 4 [53:62] phase!) | 62..100: Rev | 100..138: PivR
    #   138..176: PivL | 176..204: Str2 | 204..232: Half | 232..260: Brk2 (28t, exact Gate 8 phase!)
    # ------------------------------------------------------------------
    def _chain_a_cmd(t, ch, ih):
        if t < 30:
            return c_fwd
        if t < 62:
            return c_brk
        if t < 100:
            return c_rev
        if t < 138:
            return c_yp
        if t < 176:
            return c_ym
        if t < 204:
            return c_fwd
        if t < 232:
            return c_half
        return c_brk

    telem_a, da_a, _ = pop_pol.run_episode(
        env, body, task_id=open_tid_a, seed=open_seed_a, n_steps=260,
        cmd_fn=_chain_a_cmd,
    )
    da_accum += da_a

    # 1. Str1 (0..30) — plus 40t cold Straight for centerline spines so disp@39 matches Gate 1 1:1!
    v_f1 = np.mean(telem_a[12:30, :, 3], axis=0)
    dw_f1 = np.abs(np.mean(telem_a[10:30, :, 5], axis=0))
    vl_f1 = np.abs(np.mean(telem_a[12:30, :, 4], axis=0))
    a0_f1 = telem_a[0, :, 2]
    disp_f1 = (telem_a[29, :, 0] - telem_a[0, :, 0]) * np.cos(a0_f1) + (telem_a[29, :, 1] - telem_a[0, :, 1]) * np.sin(a0_f1)
    v_proj_f1 = disp_f1 / 1.45
    if not body.is_bilateral:
        telem_cs, da_cs, _ = pop_pol.run_episode(
            env, body, task_id=open_tid_c, seed=open_seed_c, n_steps=40,
            cmd_fn=lambda t, ch, ih: c_fwd,
        )
        da_accum += 0.5 * da_cs
        v_cs = np.mean(telem_cs[15:40, :, 3], axis=0)
        a0_cs = telem_cs[0, :, 2]
        disp_cs = (telem_cs[39, :, 0] - telem_cs[0, :, 0]) * np.cos(a0_cs) + (telem_cs[39, :, 1] - telem_cs[0, :, 1]) * np.sin(a0_cs)
        dw_cs = np.abs(np.mean(telem_cs[10:40, :, 5], axis=0))
        v_f1 = np.minimum(v_f1, v_cs)
        disp_f1 = np.minimum(disp_f1, disp_cs)
        v_proj_f1 = np.minimum(v_proj_f1, disp_cs / 1.95)
        dw_f1 = np.maximum(dw_f1, dw_cs)
    w_drift_pen = 0.25 if body.is_bilateral else 0.70
    p_str1 = (
        0.65 * np.tanh(v_f1 / 80.0)
        + 0.65 * np.tanh(v_proj_f1 / 75.0)
        - w_drift_pen * np.minimum(dw_f1, 3.0)
        - 0.10 * np.minimum(vl_f1 / 80.0, 1.5)
    )

    # 2. Brk1 (30..62) — sprint-gated by signed forward velocity at t=29; checks full 1.2..1.6s hold window [53:62]!
    v_pre1 = np.maximum(telem_a[29, :, 3], 0.0)
    gate_brk1 = np.clip(v_pre1 / 45.0, 0.0, 1.0)
    spd_end1 = np.mean(telem_a[53:62, :, 7], axis=0)
    spd_max1 = np.max(telem_a[53:62, :, 7], axis=0)
    brk_spd1 = 0.30 * spd_end1 + 0.70 * spd_max1
    p_brk1 = gate_brk1 * (1.30 * np.exp(-np.maximum(brk_spd1 - 3.0, 0.0) / 8.0))

    # 3. Hot Rev (62..100) right out of brake!
    v_r = np.mean(telem_a[76:100, :, 3], axis=0)
    dw_r = np.abs(np.mean(telem_a[74:100, :, 5], axis=0))
    vl_r = np.abs(np.mean(telem_a[76:100, :, 4], axis=0))
    a0_r = telem_a[62, :, 2]
    disp_r = (telem_a[99, :, 0] - telem_a[62, :, 0]) * np.cos(a0_r) + (telem_a[99, :, 1] - telem_a[62, :, 1]) * np.sin(a0_r)
    v_proj_r = -disp_r / 1.85
    w_rev_pen = 0.22 if body.is_bilateral else 0.40
    p_rev = (
        0.65 * np.tanh(-v_r / 35.0)
        + 0.65 * np.tanh(v_proj_r / 35.0)
        - w_rev_pen * np.minimum(dw_r, 3.0)
        - 0.08 * np.minimum(vl_r / 80.0, 1.5)
    )

    # 4. Hot PivR (100..138) right out of reverse!
    w_pos = np.mean(telem_a[110:138, :, 5], axis=0)

    # 5. Hot PivL (138..176) right out of PivR!
    w_neg = np.mean(telem_a[148:176, :, 5], axis=0)

    # For centerline spines (no L/R symmetry), also evaluate cold PivR & cold PivL so cold pivots never drift!
    if not body.is_bilateral:
        telem_cp, da_cp, _ = pop_pol.run_episode(
            env, body, task_id=open_tid_c, seed=open_seed_c, n_steps=40,
            cmd_fn=lambda t, ch, ih: c_yp,
        )
        telem_cm, da_cm, _ = pop_pol.run_episode(
            env, body, task_id=open_tid_c, seed=open_seed_c, n_steps=40,
            cmd_fn=lambda t, ch, ih: c_ym,
        )
        da_accum += 0.5 * (da_cp + da_cm)
        w_pos_cold = np.mean(telem_cp[10:40, :, 5], axis=0)
        w_neg_cold = np.mean(telem_cm[10:40, :, 5], axis=0)
        w_pos_eff = np.minimum(w_pos, w_pos_cold)
        w_neg_eff = np.maximum(w_neg, w_neg_cold)
    else:
        w_pos_eff = w_pos
        w_neg_eff = w_neg

    p_yp = 1.30 * np.tanh(w_pos_eff / 2.2)
    p_ym = 1.30 * np.tanh(-w_neg_eff / 2.2)

    # 6. Hot Str2 (176..204) right out of PivL!
    v_f2 = np.mean(telem_a[188:204, :, 3], axis=0)
    dw_f2 = np.abs(np.mean(telem_a[186:204, :, 5], axis=0))
    p_str2 = 1.25 * np.tanh(v_f2 / 80.0) - w_drift_pen * np.minimum(dw_f2, 3.0)

    # 7. Hot Half-Effort Cruise (204..232) — strictly positive nose-first!
    v_half_hot = np.mean(telem_a[216:232, :, 3], axis=0)
    p_half_hot = 1.20 * np.tanh(v_half_hot / 40.0)

    # 8. Hot Brk2 (232..260) — gated by positive half-effort speed; checks [255:260] hold window!
    v_pre2 = np.maximum(telem_a[231, :, 3], 0.0)
    gate_brk2 = np.clip(v_pre2 / 15.0, 0.0, 1.0)
    spd_end2 = np.mean(telem_a[255:260, :, 7], axis=0)
    spd_max2 = np.max(telem_a[255:260, :, 7], axis=0)
    brk_spd2 = 0.30 * spd_end2 + 0.70 * spd_max2
    p_brk2 = gate_brk2 * (1.25 * np.exp(-np.maximum(brk_spd2 - 3.0, 0.0) / 8.0))

    # ------------------------------------------------------------------
    # Rollout B (45 ticks): Wall/Bevel Escape (alternating corner & straight wall)
    # ------------------------------------------------------------------
    if gen % 2 == 0:
        w_task = 2
        w_seed = int(co_seed)
    else:
        w_task = 0
        w_seed = int(sw_seed)

    cmd_buf = np.zeros((P, 4), dtype=np.float32)

    def _wall_cmd(t, cur_head, init_head):
        if t < 6:
            return c_rev
        turn_d = np.where(init_head[:, 9] >= 0.0, 1.0, -1.0).astype(np.float32)
        wn_f = cur_head[:, 8]
        wn_l = cur_head[:, 9]
        piv = wn_f < 0.35
        ang = np.arctan2(wn_l, wn_f)
        yaw_spr = np.clip(1.2 * ang, -0.8, 0.8)
        cmd_buf[:, 0] = np.where(piv, 0.0, 1.0)
        cmd_buf[:, 1] = np.where(piv, turn_d, yaw_spr)
        cmd_buf[:, 2] = 0.0
        cmd_buf[:, 3] = 1.0
        return cmd_buf

    telem_b, da_b, init_head_b = pop_pol.run_episode(
        env, body, task_id=w_task, seed=w_seed, n_steps=45,
        cmd_fn=_wall_cmd,
    )
    da_accum += da_b

    dw_0 = (1.0 - init_head_b[:, 7]) * 120.0
    dw_end = telem_b[44, :, 6]
    dw_max = np.max(telem_b[0:45, :, 6], axis=0)
    gain = np.maximum(dw_end - dw_0, 0.5 * (dw_max - dw_0))
    p_esc = (
        1.15 * np.tanh(gain / 65.0)
        + 0.30 * np.clip((dw_end - 80.0) / 40.0, -0.5, 0.5)
    )

    # ------------------------------------------------------------------
    # Rollout C (85 ticks, 2nd random open-water seed, ZERO reset):
    #   0..25: Cold Half [0.5, 0, 0, 0.5]
    #   25..55: Arc R [+1.0, +0.8, 0, 1.0]
    #   55..85: Arc L [+1.0, -0.8, 0, 1.0]
    # ------------------------------------------------------------------
    def _chain_c_cmd(t, ch, ih):
        if t < 25:
            return c_half
        if t < 55:
            return c_arcr
        return c_arcl

    telem_c, da_c, _ = pop_pol.run_episode(
        env, body, task_id=open_tid_c, seed=open_seed_c, n_steps=85,
        cmd_fn=_chain_c_cmd,
    )
    da_accum += da_c

    v_half_cold = np.mean(telem_c[10:25, :, 3], axis=0)
    p_half_cold = 1.20 * np.tanh(v_half_cold / 40.0)

    vf_arcr = np.mean(telem_c[37:55, :, 3], axis=0)
    w_arcr = np.mean(telem_c[37:55, :, 5], axis=0)
    p_arcr = 0.65 * np.tanh(vf_arcr / 55.0) + 0.65 * np.tanh(w_arcr / 1.6)

    vf_arcl = np.mean(telem_c[67:85, :, 3], axis=0)
    w_arcl = np.mean(telem_c[67:85, :, 5], axis=0)
    p_arcl = 0.65 * np.tanh(vf_arcl / 55.0) + 0.65 * np.tanh(-w_arcl / 1.6)

    # Margin shortfall hinges with generous safety targets across ALL 8 gates!
    h_pre = np.maximum(0.0, (48.0 - telem_a[29, :, 7]) / 48.0)
    cum_a_f1 = np.abs(np.sum(telem_a[0:30, :, 5], axis=0) * 0.05)
    cum_a_f2 = np.abs(np.sum(telem_a[176:204, :, 5], axis=0) * 0.05)
    h_drift1 = np.minimum(2.0, np.maximum(0.0, (cum_a_f1 - 0.35) / 0.45))
    h_drift2 = np.minimum(2.0, np.maximum(0.0, (cum_a_f2 - 0.45) / 0.50))
    h_str1 = np.minimum(2.0, np.maximum(0.0, (55.0 - v_f1) / 55.0)) + np.minimum(2.5, np.maximum(0.0, (80.0 - disp_f1) / 50.0)) + 1.2 * h_pre + 1.4 * h_drift1
    h_str2 = np.minimum(2.0, np.maximum(0.0, (52.0 - v_f2) / 52.0)) + 1.0 * h_drift2
    h_yp = np.minimum(2.0, np.maximum(0.0, (1.95 - w_pos_eff) / 1.95))
    h_ym = np.minimum(2.0, np.maximum(0.0, (1.95 + w_neg_eff) / 1.95))
    h_rev = np.minimum(2.0, np.maximum(0.0, (24.0 + v_r) / 24.0)) + np.minimum(2.0, np.maximum(0.0, (28.0 + disp_r) / 28.0))
    h_brk1 = gate_brk1 * np.minimum(2.5, np.maximum(0.0, (brk_spd1 - 8.5) / 8.0))
    h_brk2 = gate_brk2 * np.minimum(2.5, np.maximum(0.0, (brk_spd2 - 8.5) / 8.0))
    h_esc = np.minimum(2.0, np.maximum(0.0, (105.0 - dw_end) / 105.0))
    h_half = (
        np.minimum(2.0, np.maximum(0.0, (18.0 - v_half_hot) / 18.0))
        + np.minimum(2.0, np.maximum(0.0, (18.0 - v_half_cold) / 18.0))
    )
    h_arcr = np.minimum(2.0, np.maximum(0.0, (36.0 - vf_arcr) / 36.0)) + np.minimum(2.0, np.maximum(0.0, (1.15 - w_arcr) / 1.15))
    h_arcl = np.minimum(2.0, np.maximum(0.0, (36.0 - vf_arcl) / 36.0)) + np.minimum(2.0, np.maximum(0.0, (1.15 + w_arcl) / 1.15))

    p_fwd = 0.65 * (p_str1 - 1.6 * h_str1) + 0.35 * (p_str2 - 1.3 * h_str2)
    p_yp = p_yp - 2.0 * h_yp
    p_ym = p_ym - 2.0 * h_ym
    p_rev = p_rev - 1.5 * h_rev
    p_brk = 0.65 * (p_brk1 - 2.2 * h_brk1) + 0.35 * (p_brk2 - 2.0 * h_brk2)
    p_esc = p_esc - 1.2 * h_esc
    p_half = 0.5 * (p_half_hot + p_half_cold) - 1.5 * h_half
    p_arc = 0.5 * (p_arcr - 1.4 * h_arcr) + 0.5 * (p_arcl - 1.4 * h_arcl)

    p_core = np.stack([p_fwd, p_yp, p_ym, p_rev, p_brk, p_esc, p_half, p_arc], axis=0)
    w_soft = 0.35 + 0.30 * prog
    tau_soft = 0.35 - 0.17 * prog
    fit = (
        (1.0 - w_soft) * np.mean(p_core, axis=0)
        + w_soft * _softmin(p_core, tau=tau_soft)
        - 0.010 * (da_accum / 3.0)
    )
    fit = np.where(np.isfinite(fit), fit, -5.0).astype(np.float64)

    best_i = int(np.argmax(fit))
    diag = {
        "best_fit": float(fit[best_i]),
        "mean_fit": float(np.mean(fit)),
        "v_fwd": float(v_f1[best_i]),
        "w_pos": float(w_pos[best_i]),
        "w_neg": float(w_neg[best_i]),
        "stop": float(max(spd_max1[best_i], spd_max2[best_i])),
        "v_rev": float(v_r[best_i]),
        "esc": float(dw_end[best_i]),
        "half": float(min(v_half_hot[best_i], v_half_cold[best_i])),
        "arc_vf": float(min(vf_arcr[best_i], vf_arcl[best_i])),
        "arc_w": float(min(w_arcr[best_i], -w_arcl[best_i])),
    }
    return fit, diag


def _centered_ranks(x):
    """Map fitness vector x (P,) to centered ranks in [-1.0, +1.0] (matches train_fluid.py)."""
    n = len(x)
    order = np.argsort(x)
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    return ((ranks / max(1, n - 1)) - 0.5) * 2.0


def compute_cert_margin(rep):
    """Compute worst normalized gate margin for one certify_species report (>0 iff all gates pass)."""
    g = rep["gates"]
    if not g["schema"]["passed"]:
        return -10.0, 0
    hc = g["hot_chain"]
    margins = [
        min(
            (g["straight"]["min_trial_vfwd"] - THRESHOLDS["straight_vfwd_min"]) / 40.0,
            (g["straight"]["min_disp"] - THRESHOLDS["straight_disp_min"]) / 50.0,
        ),
        min(
            (g["pivot_r"]["min_trial_w"] - THRESHOLDS["pivot_r_w_min"]) / 1.5,
            (g["pivot_r"]["min_cum_angle"] - math.pi) / math.pi,
        ),
        min(
            (-g["pivot_l"]["max_trial_w"] - THRESHOLDS["pivot_r_w_min"]) / 1.5,
            (-g["pivot_l"]["max_cum_angle"] - math.pi) / math.pi,
        ),
        min(
            (g["stop"]["min_pre_speed"] - THRESHOLDS["stop_pre_speed_min"]) / 30.0,
            (THRESHOLDS["stop_speed_max"] - g["stop"]["max_speed_hold"]) / 15.0,
            (g["stop"]["min_d_wall"] - THRESHOLDS["stop_min_d_wall"]) / 45.0,
        ),
        min(
            (-g["reverse"]["max_trial_vfwd"] - 15.0) / 15.0,
            (-g["reverse"]["max_disp"] - 20.0) / 20.0,
        ),
        (g["wall_escape_straight"]["min_final_d_wall"] - THRESHOLDS["wall_escape_d_min"]) / 80.0,
        (g["wall_escape_corner"]["min_final_d_wall"] - THRESHOLDS["wall_escape_d_min"]) / 80.0,
        min(
            (hc["str1_vfwd"] - THRESHOLDS["straight_vfwd_min"]) / 40.0,
            (THRESHOLDS["hot_brk_speed_max"] - hc["brk1_spd"]) / 15.0,
            (-hc["rev_vfwd"] - 15.0) / 15.0,
            (hc["pivr_w"] - THRESHOLDS["hot_pivr_w_min"]) / 1.5,
            (-hc["pivl_w"] - THRESHOLDS["hot_pivr_w_min"]) / 1.5,
            (hc["str2_vfwd"] - THRESHOLDS["hot_str2_vfwd_min"]) / 40.0,
            (hc["hot_half_vfwd"] - THRESHOLDS["hot_half_vfwd_min"]) / 10.0,
            (THRESHOLDS["hot_brk_speed_max"] - hc["brk2_spd"]) / 15.0,
            (hc["cold_half_vfwd"] - THRESHOLDS["hot_half_vfwd_min"]) / 10.0,
            (hc["arc_r_vfwd"] - THRESHOLDS["hot_arc_vfwd_min"]) / 25.0,
            (hc["arc_r_w"] - THRESHOLDS["hot_arc_w_min"]) / 0.8,
            (hc["arc_l_vfwd"] - THRESHOLDS["hot_arc_vfwd_min"]) / 25.0,
            (-hc["arc_l_w"] - THRESHOLDS["hot_arc_w_min"]) / 0.8,
        ),
    ]
    gate_names = (
        "schema", "straight", "pivot_r", "pivot_l", "stop",
        "reverse", "wall_escape_straight", "wall_escape_corner", "hot_chain",
    )
    n_passed = sum(1 for k in gate_names if g[k]["passed"])
    return float(min(margins)), int(n_passed)


def has_safe_early_stop_margins(reports):
    """Require comfortable unseen-seed safety margins across all family bodies before early-stopping."""
    for rep in reports.values():
        if not rep["passed"]:
            return False
        g = rep["gates"]
        hc = g["hot_chain"]
        if g["straight"]["min_trial_vfwd"] < 55.0:
            return False
        if g["pivot_r"]["min_trial_w"] < 1.85 or g["pivot_r"]["min_cum_angle"] < 3.55:
            return False
        if g["pivot_l"]["max_trial_w"] > -1.85 or g["pivot_l"]["max_cum_angle"] > -3.55:
            return False
        if g["stop"]["max_speed_hold"] > 10.5:
            return False
        if g["reverse"]["max_trial_vfwd"] > -22.0:
            return False
        if g["wall_escape_straight"]["min_final_d_wall"] < 100.0:
            return False
        if g["wall_escape_corner"]["min_final_d_wall"] < 100.0:
            return False
        if hc["brk1_spd"] > 10.5 or hc["brk2_spd"] > 10.5:
            return False
        if hc["str2_vfwd"] < 50.0:
            return False
        if hc["hot_half_vfwd"] < 15.0 or hc["cold_half_vfwd"] < 15.0:
            return False
        if hc["arc_r_vfwd"] < 35.0 or hc["arc_l_vfwd"] < 35.0:
            return False
        if hc["arc_r_w"] < 1.1 or hc["arc_l_w"] > -1.1:
            return False
    return True


def evaluate_family_cert(orgs, family_ids, theta, seg_hidden, cert_env, hot_env=None):
    """Certify rounded _r4 theta across every body in family_ids (including Gate 8 hot_chain).

    Returns (score_tuple, all_passed, worst_margin, weakest_bot_id, reports_by_id).
    """
    bdict = theta_to_json_dict(theta, seg_hidden)
    reports = {}
    all_passed = True
    total_gates = 0
    worst_margin = 1e9
    weakest_id = family_ids[0]
    sum_margins = 0.0

    for bid in family_ids:
        rep = certify_species(
            orgs, bid, bdict, brain_path=None, is_fallback=(bid != family_ids[0]),
            open_trials=DEFAULT_OPEN_TRIALS,
            straight_wall_seeds=DEFAULT_STRAIGHT_WALL_SEEDS,
            corner_seeds=DEFAULT_CORNER_SEEDS,
            env=cert_env,
            hot_env=hot_env,
        )
        reports[bid] = rep
        m, ng = compute_cert_margin(rep)
        total_gates += ng
        sum_margins += m
        if not rep["passed"]:
            all_passed = False
        if m < worst_margin:
            worst_margin = m
            weakest_id = bid

    # Lexicographic HOF ranking: all_passed first, then worst_margin (prefers balanced progress!)
    score = (
        1 if all_passed else 0,
        round(worst_margin, 6),
        total_gates,
        round(sum_margins / max(1, len(family_ids)), 6),
    )
    return score, all_passed, worst_margin, weakest_id, reports


def train_single_attempt(
    orgs,
    primary_bot_id,
    family_ids,
    seg_hidden=16,
    pop=48,
    gens=120,
    min_gens=40,
    eval_every=5,
    sigma_start=0.22,
    sigma_end=0.06,
    lr_start=0.15,
    lr_end=0.04,
    seed=101,
    resume_path=None,
    early_stop=True,
    margin_target=0.40,
    smoke=False,
    fresh_hof=False,
    cpg_init=False,
    checkpoint_fn=None,
):
    """Run one Momentum OpenAI-ES training attempt for primary_bot_id (and its family)."""
    t0 = time.perf_counter()
    pop = max(4, (int(pop) // 2) * 2)
    half = pop // 2
    rng = np.random.default_rng(int(seed))

    bodies = {bid: BodySpec(orgs[bid], bid) for bid in family_ids}
    if resume_path is not None and os.path.exists(resume_path):
        with open(resume_path) as f:
            rdict = json.load(f)
        theta, r_h = pack_dict_to_theta(rdict)
        if r_h != seg_hidden:
            raise ValueError(f"Resume seg_hidden={r_h} != requested --seg-hidden={seg_hidden}")
        print(f"[resume] Loaded warm-start from {resume_path} (H={r_h})")
    elif cpg_init:
        theta = fit_cpg_prior(seg_hidden, body_kind=bodies[primary_bot_id].body_kind, rng_seed=seed)
    else:
        theta = init_theta_orthogonal(seg_hidden, rng, is_bilateral=bodies[primary_bot_id].is_bilateral)

    init_theta = theta.copy()
    total_dim = theta.shape[0]
    vel = np.zeros(total_dim, dtype=np.float32)

    seed_pools = _scan_training_seeds(orgs, primary_bot_id)
    env = VecS1AgilityEnv(orgs, n_envs=pop)
    n_cert_slots = 5 * len(DEFAULT_OPEN_TRIALS) + len(DEFAULT_STRAIGHT_WALL_SEEDS) + len(DEFAULT_CORNER_SEEDS)
    cert_env = VecS1AgilityEnv(orgs, n_envs=n_cert_slots)
    hot_env = VecS1AgilityEnv(orgs, n_envs=3)

    best_theta = theta.copy()
    best_score, best_passed, best_margin, weakest_id, best_reports = evaluate_family_cert(
        orgs, family_ids, theta, seg_hidden, cert_env, hot_env=hot_env,
    )
    if fresh_hof:
        best_score = (-1, -1e9, 0, -1e9)
        best_passed = False
        best_margin = -1e9
    # Initial deterministic fitness baseline (for --smoke improvement check & logging)
    init_fit = None
    final_fit = None
    gens_since_best = 0
    consec_margin_hits = 0
    gens_run = 0

    fam_str = ",".join(f"{bid}:{orgs[bid]['name']}" for bid in family_ids)
    print(
        f"=== Train S1 v2 | primary={primary_bot_id}:{orgs[primary_bot_id]['name']} "
        f"| family=[{fam_str}] | H={seg_hidden} ({total_dim}p) | pop={pop} | gens={gens} | seed={seed} ===",
        flush=True,
    )

    try:
        for gen in range(1, gens + 1):
            gens_run = gen
            frac = (gen - 1) / max(1, gens - 1)
            cos_w = 0.5 * (1.0 + math.cos(math.pi * frac))
            sigma = sigma_end + (sigma_start - sigma_end) * cos_w
            lr = lr_end + (lr_start - lr_end) * cos_w

            # Antithetic Gaussian perturbations
            eps_half = rng.standard_normal((half, total_dim)).astype(np.float32)
            eps = np.concatenate([eps_half, -eps_half], axis=0)
            thetas = theta[None, :] + np.float32(sigma) * eps
            pop_pol = BatchedPopulationPolicy(thetas, seg_hidden)

            # Select active bodies for this generation:
            #   - 1 or 2 bodies: evaluate ALL every gen
            #   - 4 bodies (Flatworm family): evaluate [primary, weakest_or_heavy] alternating cleanly
            if len(family_ids) <= 2:
                active_bids = list(family_ids)
            else:
                if gen % 2 == 0:
                    pair = [family_ids[0], family_ids[-1]]  # Flatworm + Bulwark
                else:
                    pair = [family_ids[2], family_ids[1]]   # Thresher + Mantis
                # Always include the current bottleneck body if family isn't yet certified
                if (not best_passed or best_margin < margin_target) and weakest_id not in pair:
                    pair[1] = weakest_id
                active_bids = pair

            is_warm = (resume_path is not None and not fresh_hof) or cpg_init
            body_fits = []
            diags = {}
            for bid in active_bids:
                f_b, d_b = evaluate_population_on_body(
                    env, pop_pol, bodies[bid], gen=gen, rng=rng, total_gens=gens,
                    seed_pools=seed_pools, warm_start=is_warm,
                )
                body_fits.append(f_b)
                diags[bid] = d_b

            if len(body_fits) == 1:
                fit = body_fits[0]
            else:
                bf_arr = np.stack(body_fits, axis=0)  # (K, P)
                b_prog = 1.0 if is_warm else min(1.0, (gen - 1) / 30.0)
                bw_soft = 0.45 + 0.25 * b_prog
                btau = 0.30 - 0.16 * b_prog
                fit = (1.0 - bw_soft) * np.mean(bf_arr, axis=0) + bw_soft * _softmin(bf_arr, tau=btau)

            mean_fit_gen = float(np.mean(fit))
            best_fit_gen = float(np.max(fit))
            if init_fit is None:
                init_fit = mean_fit_gen
            final_fit = mean_fit_gen

            # Antithetic centered-rank Momentum OpenAI-ES update
            u = _centered_ranks(fit).astype(np.float32)
            grad = (u @ eps) / float(pop)
            vel = np.float32(0.65) * vel + np.float32(lr) * grad
            theta = theta * np.float32(0.9985) + vel

            # Periodic Hall-of-Fame certification check (plus every-gen elite check when near threshold)
            do_eval = (gen % eval_every == 0) or (gen == gens)
            if not do_eval and not smoke and best_margin > -0.15:
                top_idx = int(np.argmax(fit))
                sc_e, pass_e, marg_e, wk_e, reps_e = evaluate_family_cert(
                    orgs, family_ids, thetas[top_idx], seg_hidden, cert_env, hot_env=hot_env,
                )
                if sc_e > best_score:
                    best_score = sc_e
                    best_passed = pass_e
                    best_margin = marg_e
                    weakest_id = wk_e
                    best_reports = reps_e
                    best_theta = thetas[top_idx].copy()
                    gens_since_best = 0
                    if checkpoint_fn is not None and best_margin > -1e8:
                        checkpoint_fn(best_theta, best_passed, best_margin, best_reports, gen, time.perf_counter() - t0)
            if do_eval:
                top_idx = int(np.argmax(fit))
                candidates = [("mean", theta), ("elite", thetas[top_idx])]
                improved = False
                mean_reps = None
                mean_margin = -10.0
                mean_wk = family_ids[0]
                for cname, c_theta in candidates:
                    sc, passed, margin, wk_id, reps = evaluate_family_cert(
                        orgs, family_ids, c_theta, seg_hidden, cert_env, hot_env=hot_env,
                    )
                    if cname == "mean":
                        mean_reps = reps
                        mean_margin = margin
                        mean_wk = wk_id
                    if sc > best_score:
                        best_score = sc
                        best_passed = passed
                        best_margin = margin
                        weakest_id = wk_id
                        best_reports = reps
                        best_theta = c_theta.copy()
                        improved = True

                if improved:
                    gens_since_best = 0
                    if checkpoint_fn is not None and not smoke and best_margin > -1e8:
                        checkpoint_fn(best_theta, best_passed, best_margin, best_reports, gen, time.perf_counter() - t0)
                else:
                    gens_since_best += eval_every

                # Soft pullback ONLY if we already have a certified HOF solution and mean drifted away
                if best_passed and gens_since_best >= max(15, 3 * eval_every) and not smoke:
                    theta = (np.float32(0.75) * theta + np.float32(0.25) * best_theta).astype(np.float32)
                    vel *= np.float32(0.25)
                    gens_since_best = 0

                elapsed = time.perf_counter() - t0
                mg = mean_reps[mean_wk]["gates"]
                hc = mg["hot_chain"]
                fg = ",".join(mean_reps[mean_wk]["failed_gates"]) or "ALL_OK"
                print(
                    f"  gen {gen:3d}/{gens} ({elapsed:5.1f}s) | fit={mean_fit_gen:+.3f}/{best_fit_gen:+.3f} "
                    f"| HOF={'PASS' if best_passed else 'FAIL'}({best_margin:+.2f}) "
                    f"| cur({orgs[mean_wk]['name']} m={mean_margin:+.2f} {fg}) "
                    f"[vf={mg['straight']['min_trial_vfwd']:+.1f} "
                    f"w+={mg['pivot_r']['min_trial_w']:+.2f} w-={mg['pivot_l']['max_trial_w']:+.2f} "
                    f"st={mg['stop']['max_speed_hold']:.1f} rv={mg['reverse']['max_trial_vfwd']:+.1f} "
                    f"wS={mg['wall_escape_straight']['min_final_d_wall']:.0f} "
                    f"wC={mg['wall_escape_corner']['min_final_d_wall']:.0f} "
                    f"hot={'OK' if hc['passed'] else ','.join(hc.get('sub_failures', ['?'])[:3])}]",
                    flush=True,
                )

                if early_stop and not smoke and gen >= min_gens:
                    if best_passed and best_margin >= margin_target and has_safe_early_stop_margins(best_reports):
                        consec_margin_hits += 1
                        if consec_margin_hits >= 2:
                            print(
                                f"  [early-stop] Certified with safe margins (worst_margin={best_margin:+.2f} >= {margin_target:.2f}) "
                                f"for 2 consecutive checks at gen {gen} ({elapsed:.1f}s)!",
                                flush=True,
                            )
                            break
                    else:
                        consec_margin_hits = 0

        # In smoke mode, compare final mean theta against true saved init_theta on exact CRN training seed_pools
        if smoke:
            smoke_rng = np.random.default_rng(int(seed) + 777)
            eval_thetas = np.stack([init_theta, theta], axis=0)
            chk_env = VecS1AgilityEnv(orgs, n_envs=2)
            try:
                chk_pol = BatchedPopulationPolicy(eval_thetas, seg_hidden)
                chk_fit, _ = evaluate_population_on_body(
                    chk_env, chk_pol, bodies[primary_bot_id], gen=1, rng=smoke_rng,
                    total_gens=gens, seed_pools=seed_pools,
                )
                init_fit = float(chk_fit[0])
                final_fit = float(chk_fit[1])
                print(
                    f"  [smoke CRN check] init_fit={init_fit:+.4f} -> final_fit={final_fit:+.4f} "
                    f"(delta={final_fit - init_fit:+.4f})",
                    flush=True,
                )
            finally:
                chk_env.close()
    finally:
        env.close()
        cert_env.close()
        hot_env.close()

    wall_s = time.perf_counter() - t0
    return {
        "best_theta": best_theta,
        "final_theta": theta,
        "best_passed": bool(best_passed),
        "best_margin": float(best_margin),
        "best_score": best_score,
        "best_reports": best_reports,
        "weakest_id": int(weakest_id),
        "init_fit": float(init_fit if init_fit is not None else 0.0),
        "final_fit": float(final_fit if final_fit is not None else 0.0),
        "gens_run": int(gens_run),
        "wall_s": round(wall_s, 2),
    }


def save_swimmer_json(out_path, theta, seg_hidden, orgs, primary_bot_id, family_ids, res):
    """Export compact float64 _r4 Stage-1 v2 swimmer JSON."""
    org = orgs[primary_bot_id]
    M, _, _, _ = build_prop_topology(org)
    prep = res["best_reports"][primary_bot_id]
    pg = prep["gates"]
    hc = pg["hot_chain"]
    meta = {
        "bot": int(primary_bot_id),
        "bots": [int(b) for b in family_ids],
        "name": org["name"],
        "stage": "s1_v2",
        "format_version": 2,
        "seg_hidden": int(seg_hidden),
        "parts": len(org["parts"]),
        "motors": int(M),
        "certified": bool(res["best_passed"]),
        "worst_margin": round(float(res["best_margin"]), 4),
        "v_fwd": pg["straight"]["min_trial_vfwd"],
        "w_pos": pg["pivot_r"]["min_trial_w"],
        "w_neg": pg["pivot_l"]["max_trial_w"],
        "stop_spd": pg["stop"]["max_speed_hold"],
        "v_rev": pg["reverse"]["max_trial_vfwd"],
        "wall_esc_str": pg["wall_escape_straight"]["min_final_d_wall"],
        "wall_esc_cor": pg["wall_escape_corner"]["min_final_d_wall"],
        "hot_chain_passed": bool(hc["passed"]),
        "hot_half_vfwd": hc.get("hot_half_vfwd"),
        "cold_half_vfwd": hc.get("cold_half_vfwd"),
        "arc_r_vfwd": hc.get("arc_r_vfwd"),
        "arc_r_w": hc.get("arc_r_w"),
        "gens": int(res["gens_run"]),
        "wall_s": float(res["wall_s"]),
    }
    if len(family_ids) > 1:
        meta["family_metrics"] = {
            orgs[bid]["name"]: {
                "passed": res["best_reports"][bid]["passed"],
                "v_fwd": res["best_reports"][bid]["gates"]["straight"]["min_trial_vfwd"],
                "w_pos": res["best_reports"][bid]["gates"]["pivot_r"]["min_trial_w"],
                "w_neg": res["best_reports"][bid]["gates"]["pivot_l"]["max_trial_w"],
                "stop_spd": res["best_reports"][bid]["gates"]["stop"]["max_speed_hold"],
                "v_rev": res["best_reports"][bid]["gates"]["reverse"]["max_trial_vfwd"],
                "wall_str": res["best_reports"][bid]["gates"]["wall_escape_straight"]["min_final_d_wall"],
                "wall_cor": res["best_reports"][bid]["gates"]["wall_escape_corner"]["min_final_d_wall"],
                "hot_chain_passed": bool(res["best_reports"][bid]["gates"]["hot_chain"]["passed"]),
            }
            for bid in family_ids
        }

    payload = theta_to_json_dict(theta, seg_hidden, meta=meta)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f, separators=(",", ":"))
    fsize = os.path.getsize(out_path)
    print(f"[saved] {out_path} ({fsize:,} bytes, certified={res['best_passed']}, margin={res['best_margin']:+.3f})", flush=True)
    return payload


def _parse_bot_list(spec, orgs):
    name_to_id = {o["name"].lower(): i for i, o in enumerate(orgs)}
    ids = []
    for tok in str(spec).split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok.isdigit():
            bid = int(tok)
            if not (0 <= bid < len(orgs)):
                raise ValueError(f"Unknown bot ID: {bid}")
            ids.append(bid)
        else:
            key = tok.lower()
            if key not in name_to_id:
                raise ValueError(f"Unknown species name: {tok}")
            ids.append(name_to_id[key])
    return ids


def train_species_with_retries(orgs, primary_bot_id, args, out_path):
    """Train primary_bot_id (with family if configured) and retry on new seeds if needed."""
    if args.no_family or args.smoke:
        family_ids = [primary_bot_id]
    else:
        family_ids = list(FAMILY_MAP.get(primary_bot_id, [primary_bot_id]))

    bounded_smoke = bool((not args.smoke) and int(args.gens) <= 5 and (not getattr(args, "require_cert", False)))
    best_overall = None
    max_attempts = 1 if (args.smoke or bounded_smoke) else (1 + int(args.retries))

    for attempt in range(max_attempts):
        att_seed = int(args.seed) + primary_bot_id * 17 + attempt * 1000
        # On retry >= 1, if previous attempt had positive progress, either fresh seed or warm polish
        resume = args.resume if attempt == 0 else None
        sigma_s = args.sigma
        def _ckpt(b_theta, b_passed, b_margin, b_reps, g_now, w_now):
            if best_overall is None or (1 if b_passed else 0, round(b_margin, 6)) > (
                best_overall["best_score"][0], best_overall["best_score"][1],
            ):
                save_swimmer_json(
                    out_path, b_theta, args.seg_hidden, orgs, primary_bot_id, family_ids,
                    {"best_passed": b_passed, "best_margin": b_margin, "best_reports": b_reps, "gens_run": g_now, "wall_s": round(w_now, 2)},
                )

        if attempt > 0 and best_overall is not None and (best_overall["best_score"][2] >= 6 * len(family_ids) or best_overall["best_score"][1] > -0.5):
            # Almost certified: warm-start polish from best_theta on fresh seed with gentle sigma
            near_cert = best_overall["best_score"][1] > -0.15
            tmp_res = train_single_attempt(
                orgs, primary_bot_id, family_ids,
                seg_hidden=args.seg_hidden, pop=args.pop, gens=args.gens,
                min_gens=args.min_gens, eval_every=args.eval_every,
                sigma_start=0.07 if near_cert else 0.14, sigma_end=0.02 if near_cert else 0.04,
                lr_start=0.09 if near_cert else 0.12, lr_end=0.02 if near_cert else 0.03,
                seed=att_seed, resume_path=out_path if os.path.exists(out_path) else None,
                early_stop=(not args.no_early_stop),
                margin_target=args.margin_target,
                smoke=args.smoke,
                cpg_init=args.cpg_init,
                checkpoint_fn=_ckpt,
            )
        else:
            cross_species = bool(resume is not None and os.path.abspath(resume) != os.path.abspath(out_path))
            tmp_res = train_single_attempt(
                orgs, primary_bot_id, family_ids,
                seg_hidden=args.seg_hidden, pop=args.pop, gens=args.gens,
                min_gens=args.min_gens, eval_every=args.eval_every,
                sigma_start=sigma_s, sigma_end=args.sigma_end,
                lr_start=args.lr, lr_end=args.lr_end,
                seed=att_seed, resume_path=resume,
                early_stop=(not args.no_early_stop),
                margin_target=args.margin_target,
                smoke=args.smoke,
                fresh_hof=cross_species,
                cpg_init=args.cpg_init,
                checkpoint_fn=_ckpt,
            )

        if best_overall is None or tmp_res["best_score"] > best_overall["best_score"]:
            best_overall = tmp_res
            chosen_theta = tmp_res["final_theta"] if args.smoke else tmp_res["best_theta"]
            save_swimmer_json(out_path, chosen_theta, args.seg_hidden, orgs, primary_bot_id, family_ids, best_overall)

        if args.smoke or bounded_smoke or best_overall["best_passed"]:
            break
        if attempt + 1 < max_attempts:
            print(
                f"[retry {attempt + 1}/{args.retries}] {orgs[primary_bot_id]['name']} did not fully certify "
                f"(score={best_overall['best_score']}); retrying...",
                flush=True,
            )

    return best_overall


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train Stage-1 v2 agile swimmers inside core_team.")
    ap.add_argument("--species", type=str, default=None, help="Species ID(s) or name(s), comma-separated")
    ap.add_argument("--bot", type=int, default=None, help="Single species ID (alias for --species)")
    ap.add_argument("--bots", type=str, default=None, help="Comma-separated species IDs (alias for --species)")
    ap.add_argument("--all-core", action="store_true", help="Train all 7 core species (16,18,12,0,1,2,3)")
    ap.add_argument("--no-family", action="store_true", help="Disable multi-body family training for Flatworm/Jellyfish")
    ap.add_argument("--seg-hidden", type=int, default=16, help="LocalNet GRU hidden size (default 16, range 14..24)")
    ap.add_argument("--pop", type=int, default=48, help="ES population size (forced even, default 48)")
    ap.add_argument("--envs", type=int, default=None, help="Optional parallel envs budget (sets --pop if --pop not explicit)")
    ap.add_argument("--gens", type=int, default=120, help="Max ES generations per attempt (default 120)")
    ap.add_argument("--min-gens", type=int, default=40, help="Minimum gens before early-stop (default 40)")
    ap.add_argument("--eval-every", type=int, default=5, help="Certifier HOF evaluation cadence (default 5)")
    ap.add_argument("--sigma", type=float, default=0.22, help="Initial ES noise sigma (default 0.22)")
    ap.add_argument("--sigma-end", type=float, default=0.06, help="Final ES noise sigma (default 0.06)")
    ap.add_argument("--lr", type=float, default=0.15, help="Initial ES learning rate (default 0.15)")
    ap.add_argument("--lr-end", type=float, default=0.04, help="Final ES learning rate (default 0.04)")
    ap.add_argument("--margin-target", type=float, default=0.25, help="Early-stop worst gate margin (default 0.25)")
    ap.add_argument("--seed", type=int, default=101, help="Base RNG seed (default 101)")
    ap.add_argument("--retries", type=int, default=2, help="Automatic retries if a seed fails to certify")
    ap.add_argument("--out", type=str, default=None, help="Explicit output JSON path (single species only)")
    ap.add_argument("--out-dir", type=str, default=DEFAULT_TRAINED_DIR, help="Output directory for {Name}_s1_v2.json")
    ap.add_argument("--resume", type=str, default=None, help="Warm-start from existing *_s1_v2.json")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test (pop=16, gens=8, proves fitness gain)")
    ap.add_argument("--require-cert", action="store_true", help="Require full certification even for small --gens")
    ap.add_argument("--no-early-stop", action="store_true", help="Run all --gens without early stopping")
    ap.add_argument("--cpg-init", action="store_true", help="Use Stage-0 non-latching CPG prior warm-start before full ES")
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = ap.parse_args(raw_argv)

    pop_explicit = any(tok == "--pop" or tok.startswith("--pop=") for tok in raw_argv)
    if args.envs is not None and not pop_explicit:
        args.pop = max(2, (int(args.envs) + 1) & ~1)

    orgs = load_organisms()
    try:
        if args.all_core:
            bot_ids = list(TRAINED_SPECIES_IDS)
        elif args.species is not None:
            bot_ids = _parse_bot_list(args.species, orgs)
        elif args.bots is not None:
            bot_ids = _parse_bot_list(args.bots, orgs)
        elif args.bot is not None:
            if int(args.bot) < 0 or int(args.bot) >= len(orgs):
                raise ValueError(f"Unknown species ID: {args.bot}")
            bot_ids = [int(args.bot)]
        else:
            bot_ids = [16]
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.out is not None and len(bot_ids) != 1:
        print("ERROR: --out can only be used when training a single species", file=sys.stderr)
        return 1

    # Validate every target output path upfront BEFORE starting training
    target_paths: list[tuple[int, str, str]] = []
    for bid in bot_ids:
        name = orgs[bid]["name"]
        out_path = args.out if args.out is not None else os.path.join(args.out_dir, f"{name}_s1_v2.json")
        abs_out = os.path.abspath(out_path)
        if os.path.isdir(abs_out):
            print(f"ERROR: Output path is a directory: {abs_out}", file=sys.stderr)
            return 1
        parent = os.path.dirname(abs_out)
        try:
            if parent:
                if os.path.exists(parent) and not os.path.isdir(parent):
                    raise OSError(f"Parent path is not a directory: {parent}")
                os.makedirs(parent, exist_ok=True)
            if not os.access(parent or ".", os.W_OK):
                raise PermissionError(f"Output directory is not writable: {parent}")
        except OSError as exc:
            print(f"ERROR: Invalid --out path '{out_path}': {exc}", file=sys.stderr)
            return 1
        target_paths.append((bid, name, out_path))

    if args.smoke:
        args.pop = 16
        args.gens = 8
        args.eval_every = 8
        args.no_early_stop = True
        args.retries = 0
        args.sigma = 0.20
        args.sigma_end = 0.14
        args.lr = 0.15
        args.lr_end = 0.10

    bounded_budget = bool((not args.smoke) and int(args.gens) <= 5 and (not args.require_cert))
    if bounded_budget:
        args.no_early_stop = True
        args.retries = 0

    all_ok = True
    for bid, name, out_path in target_paths:
        res = train_species_with_retries(orgs, bid, args, out_path)
        if args.smoke:
            if not (res["final_fit"] > res["init_fit"]):
                print(
                    f"[SMOKE FAIL] {name}: final_fit={res['final_fit']:.4f} <= init_fit={res['init_fit']:.4f}",
                    file=sys.stderr,
                )
                all_ok = False
        elif bounded_budget:
            if not os.path.isfile(out_path):
                print(f"[BOUNDED FAIL] {name}: output JSON missing at {out_path}", file=sys.stderr)
                all_ok = False
            else:
                print(
                    f"[BOUNDED RUN] {name}: gens={args.gens}, certified={bool(res['best_passed'])}, "
                    f"wrote {out_path}",
                    flush=True,
                )
        else:
            if not res["best_passed"]:
                print(f"[CERT FAIL] {name} did not pass all certification gates!", file=sys.stderr)
                all_ok = False

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
