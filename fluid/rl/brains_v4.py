"""BattleBench Fluid 2v2 — V4 Brain Architectures (Track A: attn_v4, Track B: film_res_v4).

Two genuinely distinct compact recurrent architectures designed for the V4 76D
full-field observation space and 11D residual-hybrid motor bus:
  - Track A (`attn_v4` / `TypedEntityAttnGRU`):
      8 typed entity encoders (`self`, `ball`, `opp_goal`, `own_goal`, `mate`,
      shared `opp0`/`opp1`, `pad`) + learned type embeddings + zero-leakage
      validity masking -> Pre-LN 4-head Self-Attention (`d_emb=48, n_heads=4`)
      -> Post-LN masked readout `[r_self, r_ball, r_pool]` -> `fuse(144->32)`
      + LN + SiLU -> fused `nn.GRU(32, 96)` -> zero-bias 11D action head.
      (56,555 exported actor params, ~418 KB compact `_r4` JSON.)
  - Track B (`film_res_v4` / `SpeciesFiLMResGRU`):
      `in_proj(76->128)` -> 2x Pre-LN + Species-FiLM (`obs[5:11]` -> near-identity
      `(1 + dg, db)`) + SiLU bottleneck residual blocks (`128->12->128`) ->
      `ln_out(128)` + SiLU + `proj_gru(128->16)` + SiLU -> fused `nn.GRU(16, 96)`
      -> zero-bias 11D action head.
      (56,571 exported actor params, ~421 KB compact `_r4` JSON.)

Training-only modules (strictly excluded from JSON export):
  - Centralized CTDE PopArt Critic over `obs(76) + gstate(88) = 164` with
    debiased EMA normalization, output-preserving weight/bias rescaling, and
    clipped Huber value loss.
  - Auxiliary ball-intercept prediction head (`96 -> 48 -> 4`) with reset-safe
    multi-step Huber loss.
"""
from __future__ import annotations

import json
import math
import os
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from team_env import (
    CORTEX_V4_ACT_DIM,
    CORTEX_V4_OBS_DIM,
    GLOBAL_V4_DIM,
)

# ---------------------------------------------------------------------------
# Public V4 Constants
# ---------------------------------------------------------------------------
BRAIN_V4_VERSION = 4
ARCH_ATTN_V4 = "attn_v4"
ARCH_FILM_RES_V4 = "film_res_v4"
VALID_ARCHS_V4 = (ARCH_ATTN_V4, ARCH_FILM_RES_V4)

LN_EPS = 1e-5
AUX_TARGET_IDX = (28, 29, 33, 34)  # [orb_ego_x/400, orb_ego_y/400, orb_vel_ego_x/300, orb_vel_ego_y/300]
SPECIES_OBS_SLICE = slice(5, 11)   # [slot_is_0, slot_is_1, has_manip, prop_frac, manip_frac, species_id_norm]
RESIDUAL_ACT_SLICE = slice(4, 6)   # [res_asym, res_curl]

DEFAULT_LOG_STD_INIT = -0.55       # exp(-0.55) ~= 0.5769
DEFAULT_MIN_LOG_STD = -2.0         # exp(-2.0) ~= 0.1353
DEFAULT_MAX_LOG_STD = 0.1          # exp(+0.1) ~= 1.1052


# ---------------------------------------------------------------------------
# Serialization & Math Helpers
# ---------------------------------------------------------------------------
def _r4(t: torch.Tensor):
    """Round tensor to 4 decimal places in float64 to avoid float32 JSON bloat and -0.0."""
    return (np.round(t.detach().cpu().numpy().astype(np.float64), 4) + 0.0).tolist()


def tanh_gaussian_log_prob(dist: Normal, raw: torch.Tensor) -> torch.Tensor:
    """Numerically stable log-probability of tanh-squashed diagonal Gaussian.

    Uses the exact identity:
        log(1 - tanh(x)^2) == 2 * (log(2) - x - softplus(-2 * x))
    which never underflows or produces NaNs for large |x|.
    """
    log_det = 2.0 * (math.log(2.0) - raw - F.softplus(-2.0 * raw))
    return (dist.log_prob(raw) - log_det).sum(dim=-1)


def _init_act_head_v4(
    layer: nn.Linear,
    primary_gain: float = 0.15,
    residual_gain: float = 0.05,
) -> None:
    """Zero-bias orthogonal init with reduced gain on propulsor residual channels [4:6]."""
    nn.init.orthogonal_(layer.weight, gain=primary_gain)
    with torch.no_grad():
        if layer.weight.shape[0] >= RESIDUAL_ACT_SLICE.stop:
            layer.weight[RESIDUAL_ACT_SLICE].mul_(residual_gain / primary_gain)
    nn.init.zeros_(layer.bias)


def _init_gru_v4(gru: nn.GRU) -> None:
    """Clean orthogonal recurrent init and zero biases for fused nn.GRU."""
    nn.init.orthogonal_(gru.weight_ih_l0, gain=1.0)
    nn.init.orthogonal_(gru.weight_hh_l0, gain=1.0)
    nn.init.zeros_(gru.bias_ih_l0)
    nn.init.zeros_(gru.bias_hh_l0)


def run_gru_segmented(
    gru: nn.GRU,
    x: torch.Tensor,
    h0: torch.Tensor,
    reset_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute fused `nn.GRU` over `(T, B, D)` with arbitrary mid-sequence resets.

    Reset timing semantics:
        `reset_mask[t, b] == 1` means step `t` uses `h[t]`, and then `h` is
        zeroed AFTER step `t` so step `t + 1` receives `h = 0`.
        `reset_mask[T - 1, b]` zeroes only the returned `h_final[:, b, :]`.
    """
    T, B, _ = x.shape
    H = gru.hidden_size
    h0_3d = h0.unsqueeze(0) if h0.dim() == 2 else h0
    h0_3d = h0_3d.contiguous()

    if T == 0:
        return x.new_empty((0, B, H)), h0_3d

    if reset_mask is None:
        return gru(x, h0_3d)

    rm = reset_mask > 0.5
    if T == 1 or not bool(rm[: T - 1].any()):
        out, h_last = gru(x, h0_3d)
        if bool(rm[T - 1].any()):
            keep_last = (~rm[T - 1]).to(dtype=h_last.dtype).view(1, B, 1)
            h_last = h_last * keep_last
        return out, h_last

    has_mid_reset = rm[: T - 1].any(dim=0)
    clean_idx = (~has_mid_reset).nonzero(as_tuple=False).squeeze(-1)
    rst_idx = has_mid_reset.nonzero(as_tuple=False).squeeze(-1)

    # Reset trajectories: segment by unique mid-sequence reset timestamps
    xr = x[:, rst_idx]
    hr = h0_3d[:, rst_idx]
    rmr = rm[:, rst_idx]
    t_breaks = rmr[: T - 1].any(dim=1).nonzero(as_tuple=False).squeeze(-1).tolist()

    r_segs: list[torch.Tensor] = []
    t0 = 0
    for tb in t_breaks:
        t1 = tb + 1
        seg_o, hr = gru(xr[t0:t1], hr)
        r_segs.append(seg_o)
        keep_tb = (~rmr[tb]).to(dtype=hr.dtype).view(1, -1, 1)
        hr = hr * keep_tb
        t0 = t1
    if t0 < T:
        seg_o, hr = gru(xr[t0:T], hr)
        r_segs.append(seg_o)
    if bool(rmr[T - 1].any()):
        keep_end = (~rmr[T - 1]).to(dtype=hr.dtype).view(1, -1, 1)
        hr = hr * keep_end
    out_r = torch.cat(r_segs, dim=0)

    if clean_idx.numel() == 0:
        return out_r, hr

    # Clean trajectories: single fused GRU call across full length T
    out_c, hc = gru(x[:, clean_idx], h0_3d[:, clean_idx])
    if bool(rm[T - 1, clean_idx].any()):
        keep_c = (~rm[T - 1, clean_idx]).to(dtype=hc.dtype).view(1, -1, 1)
        hc = hc * keep_c

    out = x.new_empty((T, B, H))
    out[:, clean_idx] = out_c
    out[:, rst_idx] = out_r

    h_last = h0_3d.new_empty((1, B, H))
    h_last[:, clean_idx] = hc
    h_last[:, rst_idx] = hr
    return out, h_last


# ---------------------------------------------------------------------------
# PopArt Value Head (Training-Only)
# ---------------------------------------------------------------------------
class PopArtHead(nn.Module):
    """PopArt adaptive return normalization with exact output-preserving rescaling."""

    def __init__(
        self,
        in_dim: int,
        beta: float = 5e-3,
        min_std: float = 1e-2,
        max_std: float = 1e6,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.beta = float(beta)
        self.min_std = float(min_std)
        self.max_std = float(max_std)

        self.linear = nn.Linear(self.in_dim, 1)
        nn.init.orthogonal_(self.linear.weight, gain=0.1)
        nn.init.zeros_(self.linear.bias)

        self.register_buffer("mu", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("nu", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("sigma", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("debias", torch.tensor(0.0, dtype=torch.float32))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Return normalized value prediction `v_norm` (squeezed on last dim)."""
        return self.linear(h).squeeze(-1)

    def normalize(self, x_raw: torch.Tensor) -> torch.Tensor:
        return (x_raw - self.mu) / self.sigma

    def denormalize(self, x_norm: torch.Tensor) -> torch.Tensor:
        return x_norm * self.sigma + self.mu

    @torch.no_grad()
    def update_stats(self, targets_raw: torch.Tensor) -> None:
        """Update debiased EMA `(mu, nu, sigma)` and rescale `(W, b)` preserving unnormalized output."""
        y64 = targets_raw.detach().reshape(-1).to(device=self.mu.device, dtype=torch.float64)
        if y64.numel() == 0 or not bool(torch.isfinite(y64).all()):
            return

        batch_mean64 = y64.mean()
        batch_sq64 = y64.pow(2).mean()
        if not (
            bool(torch.isfinite(batch_mean64))
            and bool(torch.isfinite(batch_sq64))
            and float(batch_sq64.item()) <= 1e30
        ):
            return

        mu_old = self.mu.clone()
        sigma_old = self.sigma.clone()

        debias_new = (1.0 - self.beta) * self.debias + self.beta
        eff_beta = self.beta / debias_new

        batch_mean = batch_mean64.to(dtype=self.mu.dtype)
        batch_sq = batch_sq64.to(dtype=self.nu.dtype)

        mu_new = (1.0 - eff_beta) * mu_old + eff_beta * batch_mean
        nu_new = (1.0 - eff_beta) * self.nu + eff_beta * batch_sq
        var_new = torch.clamp(
            nu_new - mu_new.pow(2),
            min=self.min_std * self.min_std,
            max=self.max_std * self.max_std,
        )
        sigma_new = torch.sqrt(var_new)
        if not (
            bool(torch.isfinite(mu_new))
            and bool(torch.isfinite(nu_new))
            and bool(torch.isfinite(sigma_new))
        ):
            return

        # Output-preserving ART step:
        # sigma_new * (W_new h + b_new) + mu_new == sigma_old * (W_old h + b_old) + mu_old
        scale = sigma_old / sigma_new
        self.linear.weight.mul_(scale)
        self.linear.bias.copy_((sigma_old * self.linear.bias + mu_old - mu_new) / sigma_new)

        self.mu.copy_(mu_new)
        self.nu.copy_(nu_new)
        self.sigma.copy_(sigma_new)
        self.debias.copy_(debias_new)

    def value_loss(
        self,
        pred_norm: torch.Tensor,
        target_raw: torch.Tensor,
        old_val_unnorm: torch.Tensor | None = None,
        clip_eps: float | None = 0.2,
        huber_delta: float | None = 1.0,
    ) -> torch.Tensor:
        """Clipped Huber (or 0.5*MSE when `huber_delta is None`) loss in normalized PopArt space."""
        target_norm = self.normalize(target_raw.detach().to(dtype=pred_norm.dtype))

        def _err_loss(pred: torch.Tensor) -> torch.Tensor:
            if huber_delta is None:
                return 0.5 * (pred - target_norm).pow(2)
            return F.huber_loss(pred, target_norm, reduction="none", delta=float(huber_delta))

        loss_unclipped = _err_loss(pred_norm)
        if old_val_unnorm is not None and clip_eps is not None and clip_eps > 0.0:
            old_norm = self.normalize(old_val_unnorm.detach().to(dtype=pred_norm.dtype))
            pred_clipped = old_norm + torch.clamp(pred_norm - old_norm, -float(clip_eps), float(clip_eps))
            loss_clipped = _err_loss(pred_clipped)
            return torch.maximum(loss_unclipped, loss_clipped).mean()
        return loss_unclipped.mean()


# ---------------------------------------------------------------------------
# Base V4 Brain (Shared CTDE PopArt Critic, Aux Head, Vectorized eval_seq)
# ---------------------------------------------------------------------------
class BaseBrainV4(nn.Module):
    """Base class for V4 decentralized actors with PopArt CTDE critic & Aux head."""

    version: int = BRAIN_V4_VERSION
    arch: str = "base_v4"

    def __init__(
        self,
        obs_dim: int = CORTEX_V4_OBS_DIM,
        global_dim: int = GLOBAL_V4_DIM,
        act_dim: int = CORTEX_V4_ACT_DIM,
        hidden: int = 96,
        val_hidden: int = 128,
        popart_beta: float = 5e-3,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.global_dim = int(global_dim)
        self.act_dim = int(act_dim)
        self.hidden = int(hidden)
        self.val_hidden = int(val_hidden)
        self.popart_beta = float(popart_beta)

        # Learned per-dimension action log-std (wide healthy exploration, zero crushing clamp)
        self.log_std = nn.Parameter(torch.full((self.act_dim,), DEFAULT_LOG_STD_INIT))

        # Training-only Centralized Critic (CTDE) with LayerNorm + SiLU + fused nn.GRU + PopArt
        self.v_fc1 = nn.Linear(self.obs_dim + self.global_dim, self.val_hidden)
        self.v_ln1 = nn.LayerNorm(self.val_hidden, eps=LN_EPS)
        self.v_fc2 = nn.Linear(self.val_hidden, self.val_hidden)
        self.v_ln2 = nn.LayerNorm(self.val_hidden, eps=LN_EPS)
        self.v_gru = nn.GRU(self.val_hidden, self.val_hidden)
        self.v_popart = PopArtHead(self.val_hidden, beta=self.popart_beta)

        for fc in (self.v_fc1, self.v_fc2):
            nn.init.orthogonal_(fc.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(fc.bias)
        _init_gru_v4(self.v_gru)

        # Training-only Auxiliary Ball-Intercept Head (strictly excluded from JSON export)
        self.aux_head = nn.Sequential(
            nn.Linear(self.hidden, 48),
            nn.SiLU(),
            nn.Linear(48, len(AUX_TARGET_IDX)),
        )
        nn.init.orthogonal_(self.aux_head[0].weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.aux_head[0].bias)
        nn.init.orthogonal_(self.aux_head[2].weight, gain=0.1)
        nn.init.zeros_(self.aux_head[2].bias)

    def init_state(
        self,
        batch: int,
        device: torch.device | str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = self.log_std.device if device is None else torch.device(device)
        return (
            torch.zeros((batch, self.hidden), device=dev),
            torch.zeros((batch, self.val_hidden), device=dev),
        )

    def arch_config(self) -> dict[str, Any]:
        raise NotImplementedError

    def encode_actor_features(self, obs_flat: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def actor_parameters(self):
        """Yield exported actor parameters (excluding critic `v_*`, `aux_head`, and `log_std`)."""
        for name, p in self.named_parameters():
            if name == "log_std" or name.startswith("v_") or name.startswith("aux_head"):
                continue
            yield p

    def actor_param_count(self) -> int:
        """Count exported actor parameters (excluding critic `v_*`, `aux_head`, and `log_std`)."""
        return int(sum(p.numel() for p in self.actor_parameters()))

    def _encode_critic_features(self, obs_flat: torch.Tensor, gstate_flat: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs_flat, gstate_flat], dim=-1)
        x = F.silu(self.v_ln1(self.v_fc1(x)))
        x = F.silu(self.v_ln2(self.v_fc2(x)))
        return x

    def actor_mean(self, obs: torch.Tensor, h_a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_in = self.encode_actor_features(obs)
        h_in = h_a.unsqueeze(0) if h_a.dim() == 2 else h_a
        o, h_next = self.gru(x_in.unsqueeze(0), h_in.contiguous())
        h_out = h_next.squeeze(0)
        mean = self.act_head(o.squeeze(0))
        return mean, h_out

    def forward_actor(
        self,
        obs: torch.Tensor,
        h: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Deterministic grad-enabled actor forward supporting `(76,)`, `(B, 76)`, or `(B, T, 76)`."""
        if obs.dim() == 1:
            h_in = obs.new_zeros((1, self.hidden)) if h is None else (h.unsqueeze(0) if h.dim() == 1 else h)
            mean, h_next = self.actor_mean(obs.unsqueeze(0), h_in)
            act = torch.tanh(mean).squeeze(0)
            return act, (h_next.squeeze(0) if (h is not None and h.dim() == 1) else h_next)
        if obs.dim() == 2:
            B = obs.shape[0]
            h_in = obs.new_zeros((B, self.hidden)) if h is None else h
            mean, h_next = self.actor_mean(obs, h_in)
            return torch.tanh(mean), h_next
        if obs.dim() == 3:
            B, T, _ = obs.shape
            a_feat = self.encode_actor_features(obs.reshape(B * T, self.obs_dim)).reshape(B, T, -1)
            a_feat_tb = a_feat.transpose(0, 1).contiguous()
            if h is None:
                h_in = obs.new_zeros((1, B, self.hidden))
            elif h.dim() == 2:
                h_in = h.unsqueeze(0).contiguous()
            else:
                h_in = h.contiguous()
            o_tb, h_next = self.gru(a_feat_tb, h_in)
            mean_bt = self.act_head(o_tb.transpose(0, 1))
            return torch.tanh(mean_bt), h_next.squeeze(0)
        raise ValueError(f"forward_actor expects 1D/2D/3D obs tensor, got shape {tuple(obs.shape)}")

    def act_deterministic(
        self,
        obs: torch.Tensor,
        h: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_actor(obs, h)

    def forward(
        self,
        obs: torch.Tensor,
        h: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_actor(obs, h)

    def forward_critic(
        self,
        gstate: torch.Tensor,
        obs: torch.Tensor | None = None,
        h_v: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Grad-enabled critic forward supporting `(B, 88)` -> `(B,)` and `(B, T, 88)` -> `(B, T)`."""
        if obs is None:
            obs = torch.zeros(
                (*gstate.shape[:-1], self.obs_dim),
                device=gstate.device,
                dtype=gstate.dtype,
            )
        if gstate.dim() == 1:
            hv_in = gstate.new_zeros((1, self.val_hidden)) if h_v is None else (
                h_v.unsqueeze(0) if h_v.dim() == 1 else h_v
            )
            val, _ = self.step_critic(obs.unsqueeze(0), gstate.unsqueeze(0), hv_in)
            return val.squeeze(0)
        if gstate.dim() == 2:
            B = gstate.shape[0]
            hv_in = gstate.new_zeros((B, self.val_hidden)) if h_v is None else h_v
            val, _ = self.step_critic(obs, gstate, hv_in)
            return val
        if gstate.dim() == 3:
            B, T, _ = gstate.shape
            v_feat = self._encode_critic_features(
                obs.reshape(B * T, self.obs_dim),
                gstate.reshape(B * T, self.global_dim),
            ).reshape(B, T, self.val_hidden)
            v_feat_tb = v_feat.transpose(0, 1).contiguous()
            if h_v is None:
                hv_in = gstate.new_zeros((1, B, self.val_hidden))
            elif h_v.dim() == 2:
                hv_in = h_v.unsqueeze(0).contiguous()
            else:
                hv_in = h_v.contiguous()
            o_tb, _ = self.v_gru(v_feat_tb, hv_in)
            val_norm = self.v_popart(o_tb.transpose(0, 1))
            return self.v_popart.denormalize(val_norm)
        raise ValueError(f"forward_critic expects 1D/2D/3D gstate tensor, got shape {tuple(gstate.shape)}")

    def forward_seq(
        self,
        obs_seq: torch.Tensor,
        gstate_seq: torch.Tensor | None = None,
        h_a: torch.Tensor | None = None,
        h_v: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Batch-first `(B, T, 76)` sequence forward returning `(act_seq (B, T, 11), val_seq (B, T) or None)`."""
        act_seq, _ = self.forward_actor(obs_seq, h_a)
        val_seq = (
            self.forward_critic(gstate_seq, obs=obs_seq, h_v=h_v)
            if gstate_seq is not None
            else None
        )
        return act_seq, val_seq

    def step_actor(
        self,
        obs: torch.Tensor,
        h_a: torch.Tensor,
        deterministic: bool = False,
        min_log_std: float = DEFAULT_MIN_LOG_STD,
        max_log_std: float = DEFAULT_MAX_LOG_STD,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, h_next = self.actor_mean(obs, h_a)
        std = torch.clamp(self.log_std, min_log_std, max_log_std).exp()
        dist = Normal(mean, std)
        raw = mean if deterministic else dist.rsample()
        act = torch.tanh(raw)
        lp = tanh_gaussian_log_prob(dist, raw)
        return act, raw, lp, h_next

    def step_critic(
        self,
        obs: torch.Tensor,
        gstate: torch.Tensor,
        h_v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-step critic inference returning unnormalized value in raw reward units."""
        v_in = self._encode_critic_features(obs, gstate)
        hv_in = h_v.unsqueeze(0) if h_v.dim() == 2 else h_v
        o, hv_next = self.v_gru(v_in.unsqueeze(0), hv_in.contiguous())
        val_norm = self.v_popart(o.squeeze(0))
        val_unnorm = self.v_popart.denormalize(val_norm)
        return val_unnorm, hv_next.squeeze(0)

    def eval_seq(
        self,
        obs_seq: torch.Tensor,
        gstate_seq: torch.Tensor,
        act_seq: torch.Tensor,
        h_actor_init: torch.Tensor,
        h_critic_init: torch.Tensor,
        reset_mask: torch.Tensor | None = None,
        min_log_std: float = DEFAULT_MIN_LOG_STD,
        max_log_std: float = DEFAULT_MAX_LOG_STD,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized `(T, B)` PPO evaluation via single batched encoder + segmented fused `nn.GRU`.

        Args:
            obs_seq: `(T, B, 76)` actor observations.
            gstate_seq: `(T, B, 88)` centralized global state.
            act_seq: `(T, B, 11)` pre-tanh raw actions sampled by `step_actor`.
            h_actor_init: `(B, hidden)` or `(1, B, hidden)` initial actor GRU hidden state.
            h_critic_init: `(B, val_hidden)` or `(1, B, val_hidden)` initial critic GRU hidden state.
            reset_mask: Optional `(T, B)` bool/float tensor (`1` = reset AFTER step `t`).
            min_log_std: Lower clamp bound on `log_std`.
            max_log_std: Upper clamp bound on `log_std`.

        Returns:
            `(log_prob (T, B), entropy (T, B), val_norm (T, B), aux_pred (T, B, 4))`
        """
        T, B, _ = obs_seq.shape
        obs_flat = obs_seq.reshape(T * B, self.obs_dim)
        g_flat = gstate_seq.reshape(T * B, self.global_dim)

        # Single batched actor feature encode + segmented fused GRU
        a_feat = self.encode_actor_features(obs_flat).reshape(T, B, -1)
        ha_seq, _ = run_gru_segmented(self.gru, a_feat, h_actor_init, reset_mask=reset_mask)

        # Actor action distribution & auxiliary ball-intercept prediction
        mean_seq = self.act_head(ha_seq)
        std = torch.clamp(self.log_std, min_log_std, max_log_std).exp()
        dist = Normal(mean_seq, std)
        log_prob = tanh_gaussian_log_prob(dist, act_seq)
        entropy = dist.entropy().sum(dim=-1)
        aux_pred = self.aux_head(ha_seq)

        # Single batched critic trunk + segmented fused GRU + PopArt normalized value
        v_feat = self._encode_critic_features(obs_flat, g_flat).reshape(T, B, self.val_hidden)
        hv_seq, _ = run_gru_segmented(self.v_gru, v_feat, h_critic_init, reset_mask=reset_mask)
        val_norm = self.v_popart(hv_seq)

        return log_prob, entropy, val_norm, aux_pred

    # --- PopArt Convenience Wrappers ---
    def update_popart(self, targets_raw: torch.Tensor) -> None:
        self.v_popart.update_stats(targets_raw)

    def normalize_value(self, x_raw: torch.Tensor) -> torch.Tensor:
        return self.v_popart.normalize(x_raw)

    def denormalize_value(self, x_norm: torch.Tensor) -> torch.Tensor:
        return self.v_popart.denormalize(x_norm)

    def value_loss(
        self,
        pred_norm: torch.Tensor,
        target_raw: torch.Tensor,
        old_val_unnorm: torch.Tensor | None = None,
        clip_eps: float | None = 0.2,
        huber_delta: float | None = 1.0,
    ) -> torch.Tensor:
        return self.v_popart.value_loss(
            pred_norm,
            target_raw,
            old_val_unnorm=old_val_unnorm,
            clip_eps=clip_eps,
            huber_delta=huber_delta,
        )

    # --- Reset-Safe Auxiliary Ball-Intercept Loss ---
    def aux_loss(
        self,
        aux_pred: torch.Tensor,
        obs_seq: torch.Tensor,
        reset_mask: torch.Tensor | None = None,
        horizon_k: int = 5,
        huber_delta: float = 1.0,
    ) -> torch.Tensor:
        """Predict future egocentric orb `[28, 29, 33, 34]` without crossing done/kickoff boundaries."""
        T, B, _ = obs_seq.shape
        k = int(horizon_k)
        if k <= 0 or T <= k:
            return (aux_pred * 0.0).sum()

        pred = aux_pred[:-k]  # (T - k, B, 4)
        target = obs_seq[k:, :, AUX_TARGET_IDX].detach().to(dtype=pred.dtype)

        if reset_mask is None:
            return F.huber_loss(pred, target, reduction="mean", delta=float(huber_delta))

        rm = (reset_mask > 0.5).to(device=pred.device, dtype=pred.dtype)
        zeros = torch.zeros((1, B), device=pred.device, dtype=pred.dtype)
        cs = torch.cat([zeros, rm.cumsum(dim=0)], dim=0)  # (T + 1, B)
        # Window [t, t + k] crosses a reset iff any rm[t .. t + k - 1] is 1
        valid = ((cs[k:T] - cs[: T - k]) < 0.5).to(dtype=pred.dtype)  # (T - k, B)
        valid_count = valid.sum()
        if float(valid_count.item()) < 0.5:
            return (pred * 0.0).sum()

        per_step = F.huber_loss(pred, target, reduction="none", delta=float(huber_delta)).mean(dim=-1)
        return (per_step * valid).sum() / valid_count.clamp(min=1.0)

    # --- Plasticity & Export Methods ---
    def shrink_and_perturb(
        self,
        alpha: float = 0.8,
        seed: int | None = None,
        include_critic: bool = True,
        include_log_std: bool = False,
    ) -> "BaseBrainV4":
        return shrink_and_perturb(
            self,
            alpha=alpha,
            seed=seed,
            include_critic=include_critic,
            include_log_std=include_log_std,
        )

    def export_payload(self, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        raise NotImplementedError

    def export_json(self, path: str, meta: dict[str, Any] | None = None) -> int:
        return export_brain_v4_json(self, path, meta=meta)

    def load_actor_weights_from_dict(self, weights: dict[str, Any]) -> None:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Track A: TypedEntityAttnGRU (`arch = "attn_v4"`)
# ---------------------------------------------------------------------------
class TypedEntityAttnGRU(BaseBrainV4):
    """Track A: Typed entity encoders + Pre-LN 4-head Self-Attention + fused nn.GRU."""

    arch = ARCH_ATTN_V4

    def __init__(
        self,
        obs_dim: int = CORTEX_V4_OBS_DIM,
        global_dim: int = GLOBAL_V4_DIM,
        act_dim: int = CORTEX_V4_ACT_DIM,
        hidden: int = 96,
        d_emb: int = 48,
        n_heads: int = 4,
        gru_in: int = 32,
        val_hidden: int = 128,
        popart_beta: float = 5e-3,
    ) -> None:
        super().__init__(
            obs_dim=obs_dim,
            global_dim=global_dim,
            act_dim=act_dim,
            hidden=hidden,
            val_hidden=val_hidden,
            popart_beta=popart_beta,
        )
        if obs_dim != CORTEX_V4_OBS_DIM:
            raise ValueError(f"TypedEntityAttnGRU requires obs_dim={CORTEX_V4_OBS_DIM}, got {obs_dim}")
        if d_emb % n_heads != 0:
            raise ValueError(f"d_emb ({d_emb}) must be divisible by n_heads ({n_heads})")

        self.d_emb = int(d_emb)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_emb // self.n_heads
        self.gru_in = int(gru_in)

        # 7 typed encoders producing 8 tokens (opp0 and opp1 share e_opp)
        self.e_self = nn.Linear(28, self.d_emb)
        self.e_ball = nn.Linear(10, self.d_emb)
        self.e_opp_goal = nn.Linear(4, self.d_emb)
        self.e_own_goal = nn.Linear(4, self.d_emb)
        self.e_mate = nn.Linear(9, self.d_emb)
        self.e_opp = nn.Linear(9, self.d_emb)
        self.e_pad = nn.Linear(3, self.d_emb)
        self.type_emb = nn.Parameter(torch.empty(8, self.d_emb))

        # Pre-LN 4-head self-attention + Post-LN
        self.ln_attn = nn.LayerNorm(self.d_emb, eps=LN_EPS)
        self.w_q = nn.Linear(self.d_emb, self.d_emb, bias=False)
        self.w_k = nn.Linear(self.d_emb, self.d_emb, bias=False)
        self.w_v = nn.Linear(self.d_emb, self.d_emb, bias=False)
        self.w_o = nn.Linear(self.d_emb, self.d_emb, bias=False)
        self.ln_post = nn.LayerNorm(self.d_emb, eps=LN_EPS)

        # Masked readout [r_self, r_ball, r_pool] (3*d_emb=144) -> fuse(32) -> GRU(32, 96) -> 11D
        self.fuse = nn.Linear(3 * self.d_emb, self.gru_in)
        self.ln_fuse = nn.LayerNorm(self.gru_in, eps=LN_EPS)
        self.gru = nn.GRU(self.gru_in, self.hidden)
        self.act_head = nn.Linear(self.hidden, self.act_dim)

        self._init_actor_weights()

    def _init_actor_weights(self) -> None:
        for enc in (
            self.e_self,
            self.e_ball,
            self.e_opp_goal,
            self.e_own_goal,
            self.e_mate,
            self.e_opp,
            self.e_pad,
            self.fuse,
        ):
            nn.init.orthogonal_(enc.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(enc.bias)
        nn.init.normal_(self.type_emb, mean=0.0, std=0.02)
        for proj in (self.w_q, self.w_k, self.w_v):
            nn.init.orthogonal_(proj.weight, gain=1.0)
        nn.init.orthogonal_(self.w_o.weight, gain=0.5)
        _init_gru_v4(self.gru)
        _init_act_head_v4(self.act_head)

    def arch_config(self) -> dict[str, Any]:
        return {
            "obs_dim": self.obs_dim,
            "global_dim": self.global_dim,
            "act_dim": self.act_dim,
            "hidden": self.hidden,
            "d_emb": self.d_emb,
            "n_heads": self.n_heads,
            "gru_in": self.gru_in,
            "val_hidden": self.val_hidden,
            "popart_beta": self.popart_beta,
        }

    def encode_actor_features(self, obs_flat: torch.Tensor) -> torch.Tensor:
        N = obs_flat.shape[0]
        dtype = obs_flat.dtype
        device = obs_flat.device

        # Exact validity mask for the 8 tokens (tokens 0..3 are always valid -> sum >= 4)
        v_mate = obs_flat[:, 46] > 0.5
        v_opp0 = obs_flat[:, 55] > 0.5
        v_opp1 = obs_flat[:, 64] > 0.5
        v_pad = obs_flat[:, 73] > 0.01

        ones4 = torch.ones((N, 4), device=device, dtype=dtype)
        valid = torch.cat(
            [
                ones4,
                v_mate.to(dtype).unsqueeze(-1),
                v_opp0.to(dtype).unsqueeze(-1),
                v_opp1.to(dtype).unsqueeze(-1),
                v_pad.to(dtype).unsqueeze(-1),
            ],
            dim=1,
        )  # (N, 8)
        valid_u = valid.unsqueeze(-1)  # (N, 8, 1)

        # Zero optional entity input slices via torch.where BEFORE encoding so extreme
        # garbage (even +/-1e6 or Inf) in masked entity slots produces 0.0 leakage & zero NaNs.
        s_mate = torch.where(v_mate.unsqueeze(-1), obs_flat[:, 46:55], obs_flat.new_zeros((N, 9)))
        s_opp0 = torch.where(v_opp0.unsqueeze(-1), obs_flat[:, 55:64], obs_flat.new_zeros((N, 9)))
        s_opp1 = torch.where(v_opp1.unsqueeze(-1), obs_flat[:, 64:73], obs_flat.new_zeros((N, 9)))
        s_pad = torch.where(v_pad.unsqueeze(-1), obs_flat[:, 73:76], obs_flat.new_zeros((N, 3)))

        t0 = F.silu(self.e_self(obs_flat[:, 0:28])) + self.type_emb[0]
        t1 = F.silu(self.e_ball(obs_flat[:, 28:38])) + self.type_emb[1]
        t2 = F.silu(self.e_opp_goal(obs_flat[:, 38:42])) + self.type_emb[2]
        t3 = F.silu(self.e_own_goal(obs_flat[:, 42:46])) + self.type_emb[3]
        t4 = F.silu(self.e_mate(s_mate)) + self.type_emb[4]
        t5 = F.silu(self.e_opp(s_opp0)) + self.type_emb[5]
        t6 = F.silu(self.e_opp(s_opp1)) + self.type_emb[6]
        t7 = F.silu(self.e_pad(s_pad)) + self.type_emb[7]

        tokens = torch.stack([t0, t1, t2, t3, t4, t5, t6, t7], dim=1) * valid_u  # (N, 8, D)

        # Pre-LN 4-head Self-Attention with exact -inf key masking (valid.sum() >= 4 -> NaN-free!)
        tn = self.ln_attn(tokens)
        q = self.w_q(tn).view(N, 8, self.n_heads, self.head_dim).transpose(1, 2)  # (N, H, 8, dh)
        k = self.w_k(tn).view(N, 8, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(tn).view(N, 8, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(float(self.head_dim)))
        key_invalid = (valid < 0.5).unsqueeze(1).unsqueeze(2)  # (N, 1, 1, 8)
        scores = scores.masked_fill(key_invalid, float("-inf"))
        attn = F.softmax(scores, dim=-1)

        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(N, 8, self.d_emb)
        t_res = (tokens + self.w_o(ctx)) * valid_u
        t_post = self.ln_post(t_res) * valid_u

        # Readout: [r_self, r_ball, r_pool] -> 3 * d_emb = 144D
        r_self = t_post[:, 0, :]
        r_ball = t_post[:, 1, :]
        r_pool = t_post.sum(dim=1) / valid.sum(dim=1, keepdim=True)
        readout = torch.cat([r_self, r_ball, r_pool], dim=-1)

        return F.silu(self.ln_fuse(self.fuse(readout)))

    def export_payload(self, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "version": BRAIN_V4_VERSION,
            "arch": self.arch,
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "hidden": self.hidden,
            "d_emb": self.d_emb,
            "n_heads": self.n_heads,
            "gru_in": self.gru_in,
            "weights": {
                "w_eself": _r4(self.e_self.weight),
                "b_eself": _r4(self.e_self.bias),
                "w_eball": _r4(self.e_ball.weight),
                "b_eball": _r4(self.e_ball.bias),
                "w_eoppg": _r4(self.e_opp_goal.weight),
                "b_eoppg": _r4(self.e_opp_goal.bias),
                "w_eowng": _r4(self.e_own_goal.weight),
                "b_eowng": _r4(self.e_own_goal.bias),
                "w_emate": _r4(self.e_mate.weight),
                "b_emate": _r4(self.e_mate.bias),
                "w_eopp": _r4(self.e_opp.weight),
                "b_eopp": _r4(self.e_opp.bias),
                "w_epad": _r4(self.e_pad.weight),
                "b_epad": _r4(self.e_pad.bias),
                "type_emb": _r4(self.type_emb),
                "ln_attn_w": _r4(self.ln_attn.weight),
                "ln_attn_b": _r4(self.ln_attn.bias),
                "w_q": _r4(self.w_q.weight),
                "w_k": _r4(self.w_k.weight),
                "w_v": _r4(self.w_v.weight),
                "w_o": _r4(self.w_o.weight),
                "ln_post_w": _r4(self.ln_post.weight),
                "ln_post_b": _r4(self.ln_post.bias),
                "w_fuse": _r4(self.fuse.weight),
                "b_fuse": _r4(self.fuse.bias),
                "ln_fuse_w": _r4(self.ln_fuse.weight),
                "ln_fuse_b": _r4(self.ln_fuse.bias),
                "w_ih": _r4(self.gru.weight_ih_l0),
                "b_ih": _r4(self.gru.bias_ih_l0),
                "w_hh": _r4(self.gru.weight_hh_l0),
                "b_hh": _r4(self.gru.bias_hh_l0),
                "w_act": _r4(self.act_head.weight),
                "b_act": _r4(self.act_head.bias),
            },
            "meta": meta or {},
        }

    @torch.no_grad()
    def load_actor_weights_from_dict(self, weights: dict[str, Any]) -> None:
        dev = self.act_head.weight.device
        dt = self.act_head.weight.dtype

        def _set(param: torch.Tensor, key: str) -> None:
            t = torch.tensor(weights[key], dtype=dt, device=dev)
            if tuple(t.shape) != tuple(param.shape):
                raise ValueError(f"Weight '{key}' shape mismatch: got {tuple(t.shape)}, expected {tuple(param.shape)}")
            param.copy_(t)

        _set(self.e_self.weight, "w_eself")
        _set(self.e_self.bias, "b_eself")
        _set(self.e_ball.weight, "w_eball")
        _set(self.e_ball.bias, "b_eball")
        _set(self.e_opp_goal.weight, "w_eoppg")
        _set(self.e_opp_goal.bias, "b_eoppg")
        _set(self.e_own_goal.weight, "w_eowng")
        _set(self.e_own_goal.bias, "b_eowng")
        _set(self.e_mate.weight, "w_emate")
        _set(self.e_mate.bias, "b_emate")
        _set(self.e_opp.weight, "w_eopp")
        _set(self.e_opp.bias, "b_eopp")
        _set(self.e_pad.weight, "w_epad")
        _set(self.e_pad.bias, "b_epad")
        _set(self.type_emb, "type_emb")
        _set(self.ln_attn.weight, "ln_attn_w")
        _set(self.ln_attn.bias, "ln_attn_b")
        _set(self.w_q.weight, "w_q")
        _set(self.w_k.weight, "w_k")
        _set(self.w_v.weight, "w_v")
        _set(self.w_o.weight, "w_o")
        _set(self.ln_post.weight, "ln_post_w")
        _set(self.ln_post.bias, "ln_post_b")
        _set(self.fuse.weight, "w_fuse")
        _set(self.fuse.bias, "b_fuse")
        _set(self.ln_fuse.weight, "ln_fuse_w")
        _set(self.ln_fuse.bias, "ln_fuse_b")
        _set(self.gru.weight_ih_l0, "w_ih")
        _set(self.gru.bias_ih_l0, "b_ih")
        _set(self.gru.weight_hh_l0, "w_hh")
        _set(self.gru.bias_hh_l0, "b_hh")
        _set(self.act_head.weight, "w_act")
        _set(self.act_head.bias, "b_act")


# ---------------------------------------------------------------------------
# Track B: SpeciesFiLMResGRU (`arch = "film_res_v4"`)
# ---------------------------------------------------------------------------
class SpeciesFiLMResGRU(BaseBrainV4):
    """Track B: Species-FiLM Pre-LN Bottleneck ResMLP + fused nn.GRU."""

    arch = ARCH_FILM_RES_V4

    def __init__(
        self,
        obs_dim: int = CORTEX_V4_OBS_DIM,
        global_dim: int = GLOBAL_V4_DIM,
        act_dim: int = CORTEX_V4_ACT_DIM,
        hidden: int = 96,
        mlp_hidden: int = 128,
        block_bottleneck: int = 12,
        gru_in: int = 16,
        val_hidden: int = 128,
        popart_beta: float = 5e-3,
    ) -> None:
        super().__init__(
            obs_dim=obs_dim,
            global_dim=global_dim,
            act_dim=act_dim,
            hidden=hidden,
            val_hidden=val_hidden,
            popart_beta=popart_beta,
        )
        if obs_dim != CORTEX_V4_OBS_DIM:
            raise ValueError(f"SpeciesFiLMResGRU requires obs_dim={CORTEX_V4_OBS_DIM}, got {obs_dim}")

        self.mlp_hidden = int(mlp_hidden)
        self.block_bottleneck = int(block_bottleneck)
        self.gru_in = int(gru_in)
        spec_dim = SPECIES_OBS_SLICE.stop - SPECIES_OBS_SLICE.start  # 6

        self.in_proj = nn.Linear(self.obs_dim, self.mlp_hidden)

        # Residual Bottleneck Block 1
        self.ln1 = nn.LayerNorm(self.mlp_hidden, eps=LN_EPS)
        self.film1 = nn.Linear(spec_dim, 2 * self.mlp_hidden)
        self.down1 = nn.Linear(self.mlp_hidden, self.block_bottleneck, bias=False)
        self.up1 = nn.Linear(self.block_bottleneck, self.mlp_hidden, bias=True)

        # Residual Bottleneck Block 2
        self.ln2 = nn.LayerNorm(self.mlp_hidden, eps=LN_EPS)
        self.film2 = nn.Linear(spec_dim, 2 * self.mlp_hidden)
        self.down2 = nn.Linear(self.mlp_hidden, self.block_bottleneck, bias=False)
        self.up2 = nn.Linear(self.block_bottleneck, self.mlp_hidden, bias=True)

        # Output Norm -> GRU projection -> GRU -> 11D Action Head
        self.ln_out = nn.LayerNorm(self.mlp_hidden, eps=LN_EPS)
        self.proj_gru = nn.Linear(self.mlp_hidden, self.gru_in)
        self.gru = nn.GRU(self.gru_in, self.hidden)
        self.act_head = nn.Linear(self.hidden, self.act_dim)

        self._init_actor_weights()

    def _init_actor_weights(self) -> None:
        nn.init.orthogonal_(self.in_proj.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.in_proj.bias)

        for film in (self.film1, self.film2):
            nn.init.normal_(film.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(film.bias)

        for down in (self.down1, self.down2):
            nn.init.orthogonal_(down.weight, gain=math.sqrt(2.0))

        for up in (self.up1, self.up2):
            nn.init.orthogonal_(up.weight, gain=0.5)
            nn.init.zeros_(up.bias)

        nn.init.orthogonal_(self.proj_gru.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.proj_gru.bias)

        _init_gru_v4(self.gru)
        _init_act_head_v4(self.act_head)

    def arch_config(self) -> dict[str, Any]:
        return {
            "obs_dim": self.obs_dim,
            "global_dim": self.global_dim,
            "act_dim": self.act_dim,
            "hidden": self.hidden,
            "mlp_hidden": self.mlp_hidden,
            "block_bottleneck": self.block_bottleneck,
            "gru_in": self.gru_in,
            "val_hidden": self.val_hidden,
            "popart_beta": self.popart_beta,
        }

    def encode_actor_features(self, obs_flat: torch.Tensor) -> torch.Tensor:
        H = self.mlp_hidden
        spec = obs_flat[:, SPECIES_OBS_SLICE]  # (N, 6)
        h = self.in_proj(obs_flat)

        # Block 1: Pre-LN + Species-FiLM + SiLU Bottleneck Residual
        f1 = self.film1(spec)
        dg1, db1 = f1[:, :H], f1[:, H:]
        x1 = (1.0 + dg1) * self.ln1(h) + db1
        h = h + self.up1(F.silu(self.down1(F.silu(x1))))

        # Block 2: Pre-LN + Species-FiLM + SiLU Bottleneck Residual
        f2 = self.film2(spec)
        dg2, db2 = f2[:, :H], f2[:, H:]
        x2 = (1.0 + dg2) * self.ln2(h) + db2
        h = h + self.up2(F.silu(self.down2(F.silu(x2))))

        return F.silu(self.proj_gru(F.silu(self.ln_out(h))))

    def export_payload(self, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "version": BRAIN_V4_VERSION,
            "arch": self.arch,
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "hidden": self.hidden,
            "mlp_hidden": self.mlp_hidden,
            "block_bottleneck": self.block_bottleneck,
            "gru_in": self.gru_in,
            "weights": {
                "w_in": _r4(self.in_proj.weight),
                "b_in": _r4(self.in_proj.bias),
                "ln1_w": _r4(self.ln1.weight),
                "ln1_b": _r4(self.ln1.bias),
                "w_film1": _r4(self.film1.weight),
                "b_film1": _r4(self.film1.bias),
                "w_down1": _r4(self.down1.weight),
                "w_up1": _r4(self.up1.weight),
                "b_up1": _r4(self.up1.bias),
                "ln2_w": _r4(self.ln2.weight),
                "ln2_b": _r4(self.ln2.bias),
                "w_film2": _r4(self.film2.weight),
                "b_film2": _r4(self.film2.bias),
                "w_down2": _r4(self.down2.weight),
                "w_up2": _r4(self.up2.weight),
                "b_up2": _r4(self.up2.bias),
                "ln_out_w": _r4(self.ln_out.weight),
                "ln_out_b": _r4(self.ln_out.bias),
                "w_proj_gru": _r4(self.proj_gru.weight),
                "b_proj_gru": _r4(self.proj_gru.bias),
                "w_ih": _r4(self.gru.weight_ih_l0),
                "b_ih": _r4(self.gru.bias_ih_l0),
                "w_hh": _r4(self.gru.weight_hh_l0),
                "b_hh": _r4(self.gru.bias_hh_l0),
                "w_act": _r4(self.act_head.weight),
                "b_act": _r4(self.act_head.bias),
            },
            "meta": meta or {},
        }

    @torch.no_grad()
    def load_actor_weights_from_dict(self, weights: dict[str, Any]) -> None:
        dev = self.act_head.weight.device
        dt = self.act_head.weight.dtype

        def _set(param: torch.Tensor, key: str) -> None:
            t = torch.tensor(weights[key], dtype=dt, device=dev)
            if tuple(t.shape) != tuple(param.shape):
                raise ValueError(f"Weight '{key}' shape mismatch: got {tuple(t.shape)}, expected {tuple(param.shape)}")
            param.copy_(t)

        _set(self.in_proj.weight, "w_in")
        _set(self.in_proj.bias, "b_in")
        _set(self.ln1.weight, "ln1_w")
        _set(self.ln1.bias, "ln1_b")
        _set(self.film1.weight, "w_film1")
        _set(self.film1.bias, "b_film1")
        _set(self.down1.weight, "w_down1")
        _set(self.up1.weight, "w_up1")
        _set(self.up1.bias, "b_up1")
        _set(self.ln2.weight, "ln2_w")
        _set(self.ln2.bias, "ln2_b")
        _set(self.film2.weight, "w_film2")
        _set(self.film2.bias, "b_film2")
        _set(self.down2.weight, "w_down2")
        _set(self.up2.weight, "w_up2")
        _set(self.up2.bias, "b_up2")
        _set(self.ln_out.weight, "ln_out_w")
        _set(self.ln_out.bias, "ln_out_b")
        _set(self.proj_gru.weight, "w_proj_gru")
        _set(self.proj_gru.bias, "b_proj_gru")
        _set(self.gru.weight_ih_l0, "w_ih")
        _set(self.gru.bias_ih_l0, "b_ih")
        _set(self.gru.weight_hh_l0, "w_hh")
        _set(self.gru.bias_hh_l0, "b_hh")
        _set(self.act_head.weight, "w_act")
        _set(self.act_head.bias, "b_act")


# ---------------------------------------------------------------------------
# Factory, Checkpoint, Plasticity & Export/Load APIs
# ---------------------------------------------------------------------------
def make_brain_v4(arch: str = ARCH_ATTN_V4, **kwargs: Any) -> BaseBrainV4:
    """Instantiate a V4 brain by architecture name (`attn_v4` or `film_res_v4`)."""
    if arch == ARCH_ATTN_V4:
        return TypedEntityAttnGRU(**kwargs)
    if arch == ARCH_FILM_RES_V4:
        return SpeciesFiLMResGRU(**kwargs)
    raise ValueError(f"Unknown V4 brain architecture '{arch}'. Valid: {VALID_ARCHS_V4}")


def build_brain_v4(
    arch: str = ARCH_ATTN_V4,
    *,
    gstate_dim: int | None = None,
    **kwargs: Any,
) -> BaseBrainV4:
    """Public factory alias mapping `gstate_dim` -> `global_dim` for `make_brain_v4`."""
    if gstate_dim is not None and "global_dim" not in kwargs:
        kwargs["global_dim"] = int(gstate_dim)
    return make_brain_v4(arch=arch, **kwargs)


def save_brain_v4_ckpt(
    brain: BaseBrainV4,
    path: str,
    opt: torch.optim.Optimizer | None = None,
    meta: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Save full V4 PyTorch checkpoint including architecture config & PopArt buffers."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload: dict[str, Any] = {
        "version": BRAIN_V4_VERSION,
        "arch": brain.arch,
        "config": brain.arch_config(),
        "policy": brain.state_dict(),
        "meta": meta or {},
    }
    if opt is not None:
        payload["opt"] = opt.state_dict()
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_brain_v4_ckpt(
    path: str,
    device: torch.device | str = "cpu",
) -> tuple[BaseBrainV4, dict[str, Any]]:
    """Load V4 PyTorch checkpoint, returning `(brain_in_eval_mode, meta)`."""
    ck = torch.load(path, map_location=device, weights_only=False)
    ver = ck.get("version")
    if ver != BRAIN_V4_VERSION:
        raise ValueError(f"Expected V4 checkpoint (version={BRAIN_V4_VERSION}), got version={ver!r}")
    arch = ck["arch"]
    cfg = dict(ck.get("config", {}))
    if not cfg:
        for k in ("obs_dim", "act_dim", "hidden"):
            if k in ck and ck[k] is not None:
                cfg[k] = int(ck[k])
        if "global_dim" in ck and ck["global_dim"] is not None:
            cfg["global_dim"] = int(ck["global_dim"])
        elif "gstate_dim" in ck and ck["gstate_dim"] is not None:
            cfg["global_dim"] = int(ck["gstate_dim"])
    sd = ck.get("policy")
    if sd is None:
        sd = ck.get("state_dict")
    if sd is None:
        sd = ck.get("model")
    if sd is None:
        raise KeyError(
            f"V4 checkpoint missing state dict ('policy'/'state_dict'/'model'): {list(ck.keys())}"
        )
    brain = make_brain_v4(arch=arch, **cfg).to(device)
    brain.load_state_dict(sd)
    brain.eval()
    return brain, dict(ck.get("meta", {}))


def export_brain_v4_json(
    brain: BaseBrainV4,
    path: str,
    meta: dict[str, Any] | None = None,
) -> int:
    """Export actor-only compact `_r4` JSON to `path` and return bytes written."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload = brain.export_payload(meta=meta)
    text = json.dumps(payload, separators=(",", ":"))
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return len(text.encode("utf-8"))


def load_brain_v4_json(
    path_or_dict: str | dict[str, Any],
    device: torch.device | str = "cpu",
) -> tuple[BaseBrainV4, dict[str, Any]]:
    """Load exported V4 actor JSON back into a PyTorch brain in `.eval()` mode."""
    if isinstance(path_or_dict, str):
        with open(path_or_dict, "r", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        payload = path_or_dict

    ver = payload.get("version")
    if ver != BRAIN_V4_VERSION:
        raise ValueError(f"Expected V4 JSON (version={BRAIN_V4_VERSION}), got version={ver!r}")
    arch = payload.get("arch")
    weights = payload["weights"]
    common = {
        "obs_dim": int(payload["obs_dim"]),
        "act_dim": int(payload["act_dim"]),
        "hidden": int(payload["hidden"]),
    }

    if arch == ARCH_ATTN_V4:
        d_emb = int(payload.get("d_emb", len(weights["type_emb"][0])))
        n_heads = int(payload.get("n_heads", 4))
        gru_in = int(payload.get("gru_in", len(weights["w_ih"][0])))
        brain = TypedEntityAttnGRU(**common, d_emb=d_emb, n_heads=n_heads, gru_in=gru_in).to(device)
    elif arch == ARCH_FILM_RES_V4:
        mlp_hidden = int(payload.get("mlp_hidden", len(weights["b_in"])))
        block_bottleneck = int(payload.get("block_bottleneck", len(weights["w_down1"])))
        gru_in = int(payload.get("gru_in", len(weights["w_ih"][0])))
        brain = SpeciesFiLMResGRU(
            **common,
            mlp_hidden=mlp_hidden,
            block_bottleneck=block_bottleneck,
            gru_in=gru_in,
        ).to(device)
    else:
        raise ValueError(f"Unsupported V4 JSON arch: {arch!r}")

    brain.load_actor_weights_from_dict(weights)
    brain.eval()
    return brain, dict(payload.get("meta", {}))


@torch.no_grad()
def load_legacy_v2_json(
    path_or_dict: str | dict[str, Any],
    device: torch.device | str = "cpu",
):
    """Load legacy v2 `flat` cortex JSON (e.g. `baseline_v2_cortex.json`) into `FlatGRUBrain`."""
    from team_brains import FlatGRUBrain

    if isinstance(path_or_dict, str):
        with open(path_or_dict, "r", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        payload = path_or_dict

    arch = payload.get("arch", "flat")
    if arch != "flat":
        raise ValueError(f"load_legacy_v2_json only supports legacy 'flat' arch, got {arch!r}")

    obs_dim = int(payload["obs_dim"])
    act_dim = int(payload["act_dim"])
    hidden = int(payload["hidden"])
    brain = FlatGRUBrain(obs_dim=obs_dim, act_dim=act_dim, hidden=hidden).to(device)

    dt = brain.act_head.weight.dtype
    dev = brain.act_head.weight.device

    def _copy(param: torch.Tensor, key: str) -> None:
        param.copy_(torch.tensor(payload[key], dtype=dt, device=dev))

    _copy(brain.fc1.weight, "w_fc1")
    _copy(brain.fc1.bias, "b_fc1")
    _copy(brain.fc2.weight, "w_fc2")
    _copy(brain.fc2.bias, "b_fc2")
    _copy(brain.gru.weight_ih, "w_ih")
    _copy(brain.gru.bias_ih, "b_ih")
    _copy(brain.gru.weight_hh, "w_hh")
    _copy(brain.gru.bias_hh, "b_hh")
    _copy(brain.act_head.weight, "w_act")
    _copy(brain.act_head.bias, "b_act")

    brain.eval()
    return brain, dict(payload.get("meta", {}))


@torch.no_grad()
def shrink_and_perturb(
    brain: BaseBrainV4,
    alpha: float = 0.8,
    seed: int | None = None,
    include_critic: bool = True,
    include_log_std: bool = False,
) -> BaseBrainV4:
    """Plateau plasticity recovery: blend parameters toward a freshly initialized network.

    PopArt running buffers (`mu`, `nu`, `sigma`, `debias`) are never modified.
    Deterministic when `seed` is provided (uses isolated `torch.random.fork_rng()`).
    """
    a = float(alpha)
    if not (0.0 <= a <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
    if a == 1.0:
        return brain

    device = brain.log_std.device
    devices = [device] if device.type == "cuda" else []

    if seed is not None:
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(int(seed))
            if device.type == "cuda":
                torch.cuda.manual_seed_all(int(seed))
            fresh = make_brain_v4(brain.arch, **brain.arch_config()).to(device)
    else:
        fresh = make_brain_v4(brain.arch, **brain.arch_config()).to(device)

    fresh_params = dict(fresh.named_parameters())
    for name, p in brain.named_parameters():
        if not include_critic and name.startswith("v_"):
            continue
        if not include_log_std and name == "log_std":
            continue
        p.mul_(a).add_(fresh_params[name], alpha=1.0 - a)

    return brain
