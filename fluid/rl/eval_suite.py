"""4-Tier Quantitative Evaluation Suite (F18 & F21) for BattleBench Fluid V4.

Evaluates V4 (`attn_v4`, `film_res_v4`) and legacy v2 (`baseline_v2_cortex`)
policies under universal Draws-as-Loss strict win rate (`strict_wr = wins / total`,
ZERO draw credit):
  - Tier 1: 24 deterministic 1v0 4-slice striker drills (`ball_behind`,
    `wall_pinned`, `corner_orb`, `moving_orb`) across Gen-3 species.
  - Tier 2: Side-swapped 1v1 duels vs `ChaserShooterBot`, legacy `baseline_v2`,
    and optional Stage-1 snapshot.
  - Tier 3: Side-swapped 2v2 championship gauntlet vs `RoleSplit2v2Bot`,
    native mixed-protocol legacy `baseline_v2` (`PROTO_V4` vs `PROTO_V2`),
    optional exploiters, cross-gen payoff matrix, full-field light correlations,
    and all 5 paradigm-shift indicators.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Sequence

import numpy as np
import torch

_RL_DIR = os.path.dirname(os.path.abspath(__file__))
_FLUID_DIR = os.path.dirname(_RL_DIR)

if _RL_DIR not in sys.path:
    sys.path.append(_RL_DIR)

if __package__:
    from .team_env import (
        CORTEX_ACT_DIM,
        CORTEX_OBS_DIM,
        CORTEX_V4_ACT_DIM,
        CORTEX_V4_OBS_DIM,
        MODE_DRILL_1V0,
        MODE_DUEL_1V1,
        MODE_MATCH_2V2,
        PROTO_V2,
        PROTO_V4,
        SCENARIO_STANDARD,
        STATS_V4_NAMES,
        VecTeamFluidEnvV4,
        load_organisms_and_brains,
    )
    from .brains_v4 import (
        BaseBrainV4,
        load_brain_v4_ckpt,
        load_brain_v4_json,
        load_legacy_v2_json,
    )
    from .team_brains import BaseTeamBrain, load_team_brain_ckpt
    from .scripted_bots import ChaserShooterBot, RoleSplit2v2Bot
    from .league import (
        compute_payoff_matrix,
        extract_behavioral_descriptor,
        payoff_entry,
        selection_score,
        strict_win_rate,
    )
else:
    from team_env import (
        CORTEX_ACT_DIM,
        CORTEX_OBS_DIM,
        CORTEX_V4_ACT_DIM,
        CORTEX_V4_OBS_DIM,
        MODE_DRILL_1V0,
        MODE_DUEL_1V1,
        MODE_MATCH_2V2,
        PROTO_V2,
        PROTO_V4,
        SCENARIO_STANDARD,
        STATS_V4_NAMES,
        VecTeamFluidEnvV4,
        load_organisms_and_brains,
    )
    from brains_v4 import (
        BaseBrainV4,
        load_brain_v4_ckpt,
        load_brain_v4_json,
        load_legacy_v2_json,
    )
    from team_brains import BaseTeamBrain, load_team_brain_ckpt
    from scripted_bots import ChaserShooterBot, RoleSplit2v2Bot
    from league import (
        compute_payoff_matrix,
        extract_behavioral_descriptor,
        payoff_entry,
        selection_score,
        strict_win_rate,
    )

SLICE_NAMES = ("ball_behind", "wall_pinned", "corner_orb", "moving_orb")

__all__ = [
    "SLICE_NAMES",
    "strict_win_rate",
    "payoff_entry",
    "selection_score",
    "compute_payoff_matrix",
    "parse_squad",
    "resolve_default_baseline",
    "PolicyAdapter",
    "load_eval_policy",
    "eval_matchup_v4",
    "eval_tier1_drills",
    "eval_tier2_duels",
    "eval_tier3_gauntlet",
    "run_eval_suite",
]


def parse_squad(spec: str | Sequence[int]) -> list[int]:
    """Parse `'16,18'` or an int sequence into a list of organism IDs."""
    if isinstance(spec, str):
        parts = [p.strip() for p in spec.replace(";", ",").split(",") if p.strip()]
        if not parts:
            raise ValueError(f"Empty squad specification: {spec!r}")
        return [int(p) for p in parts]
    ids = [int(x) for x in spec]
    if not ids:
        raise ValueError("Empty squad sequence")
    return ids


def resolve_default_baseline(explicit_path: str | None = None) -> str | None:
    """Resolve legacy `baseline_v2_cortex` JSON (preferred) or PT path if available."""
    if explicit_path:
        if os.path.isfile(explicit_path):
            return explicit_path
        return None
    candidates = [
        os.path.join(_FLUID_DIR, "trained", "baseline_v2_cortex.json"),
        os.path.join(_RL_DIR, "ckpts", "baseline_v2_cortex.pt"),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


def _resolve_device(device: str | torch.device = "auto") -> torch.device:
    if isinstance(device, torch.device):
        return device
    if str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(str(device))


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Constant-safe, NaN-proof Pearson correlation clamped to `[-1.0, 1.0]`."""
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    n = min(xa.size, ya.size)
    if n < 2:
        return 0.0
    xa = xa[:n]
    ya = ya[:n]
    mask = np.isfinite(xa) & np.isfinite(ya)
    if int(mask.sum()) < 2:
        return 0.0
    xm = xa[mask]
    ym = ya[mask]
    if float(xm.std()) < 1e-6 or float(ym.std()) < 1e-6:
        return 0.0
    c = float(np.corrcoef(xm, ym)[0, 1])
    if not math.isfinite(c):
        return 0.0
    return float(max(-1.0, min(1.0, c)))


class PolicyAdapter:
    """Unified deterministic inference wrapper for V4 brains, legacy v2 brains, and scripted bots."""

    def __init__(
        self,
        brain: Any,
        protocol: int,
        arch: str,
        path: str | None = None,
        is_scripted: bool = False,
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.brain = brain
        self.protocol = int(protocol)
        self.arch = str(arch)
        self.path = path
        self.is_scripted = bool(is_scripted)
        self.meta = dict(meta or {})

    def init_state(self, batch: int, device: torch.device) -> torch.Tensor | None:
        if self.is_scripted or batch <= 0:
            return None
        h_a, _ = self.brain.init_state(batch, device)
        return h_a

    def reset_mask(self, h: torch.Tensor | None, env_reset_mask: np.ndarray, n_per_team: int) -> None:
        """Zero GRU hidden states for envs where `env_reset_mask` is True."""
        if h is None or h.shape[0] == 0:
            return
        for e_idx, should_reset in enumerate(env_reset_mask):
            if should_reset:
                h[e_idx * n_per_team : (e_idx + 1) * n_per_team].zero_()

    @torch.no_grad()
    def act_deterministic(
        self,
        obs_np: np.ndarray,
        h: torch.Tensor | None,
        device: torch.device,
        slots: np.ndarray | Sequence[int] | None = None,
    ) -> tuple[np.ndarray, torch.Tensor | None]:
        """Compute deterministic `(B, 11)` float32 action array and updated hidden state."""
        batch = int(obs_np.shape[0])
        if batch == 0:
            return np.zeros((0, CORTEX_V4_ACT_DIM), dtype=np.float32), h

        if self.is_scripted:
            act11 = self.brain.act_batch(obs_np, slots=slots)
            return np.asarray(act11, dtype=np.float32), None

        if self.protocol == PROTO_V4:
            o_t = torch.from_numpy(np.ascontiguousarray(obs_np[:, :CORTEX_V4_OBS_DIM], dtype=np.float32)).to(device)
            act_t, _, _, h_next = self.brain.step_actor(o_t, h, deterministic=True)
            act11 = act_t.detach().cpu().numpy().astype(np.float32)
            return np.clip(np.nan_to_num(act11, nan=0.0), -1.0, 1.0), h_next

        # Legacy PROTO_V2: 48D obs -> 8D act, zero-padded to 11D for VecTeamFluidEnvV4
        o_t = torch.from_numpy(np.ascontiguousarray(obs_np[:, :CORTEX_OBS_DIM], dtype=np.float32)).to(device)
        act8_t, _, _, h_next = self.brain.step_actor(o_t, h, deterministic=True)
        act8 = np.clip(np.nan_to_num(act8_t.detach().cpu().numpy().astype(np.float32), nan=0.0), -1.0, 1.0)
        act11 = np.zeros((batch, CORTEX_V4_ACT_DIM), dtype=np.float32)
        act11[:, :CORTEX_ACT_DIM] = act8[:, :CORTEX_ACT_DIM]
        return act11, h_next


def load_eval_policy(spec: Any, device: str | torch.device = "cpu") -> PolicyAdapter:
    """Load any V4/v2 checkpoint, JSON, brain instance, or scripted bot into `PolicyAdapter`."""
    dev = _resolve_device(device)

    if isinstance(spec, PolicyAdapter):
        return spec
    if isinstance(spec, (ChaserShooterBot, RoleSplit2v2Bot)):
        return PolicyAdapter(spec, protocol=PROTO_V4, arch=spec.name, path=None, is_scripted=True)
    if isinstance(spec, BaseBrainV4):
        spec.eval()
        return PolicyAdapter(spec.to(dev), protocol=PROTO_V4, arch=spec.arch, path=None)
    if isinstance(spec, BaseTeamBrain):
        spec.eval()
        return PolicyAdapter(spec.to(dev), protocol=PROTO_V2, arch=spec.arch, path=None)

    if not isinstance(spec, str):
        raise TypeError(f"Unsupported policy spec type: {type(spec)!r}")

    low = spec.lower()
    if low in ("scripted_1v1", "chaser", "chaser_shooter"):
        bot = ChaserShooterBot()
        return PolicyAdapter(bot, protocol=PROTO_V4, arch=bot.name, path=None, is_scripted=True)
    if low in ("scripted_2v2", "rolesplit", "role_split"):
        bot = RoleSplit2v2Bot()
        return PolicyAdapter(bot, protocol=PROTO_V4, arch=bot.name, path=None, is_scripted=True)

    if not os.path.isfile(spec):
        raise FileNotFoundError(f"Policy checkpoint/JSON not found: {spec}")

    if low.endswith(".json"):
        with open(spec, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if int(payload.get("version", payload.get("v", 2))) == 4:
            brain, meta = load_brain_v4_json(payload, device=dev)
            return PolicyAdapter(brain, protocol=PROTO_V4, arch=brain.arch, path=spec, meta=meta)
        brain, meta = load_legacy_v2_json(payload, device=dev)
        return PolicyAdapter(brain, protocol=PROTO_V2, arch=brain.arch, path=spec, meta=meta)

    ck = torch.load(spec, map_location=dev, weights_only=False)
    if isinstance(ck, dict) and int(ck.get("version", 0)) == 4:
        brain, meta = load_brain_v4_ckpt(spec, device=dev)
        return PolicyAdapter(brain, protocol=PROTO_V4, arch=brain.arch, path=spec, meta=meta)

    brain, meta = load_team_brain_ckpt(spec, device=dev)
    return PolicyAdapter(brain, protocol=PROTO_V2, arch=brain.arch, path=spec, meta=meta)


def _compute_light_metrics(
    obs_list: list[np.ndarray],
    act_list: list[np.ndarray],
    protocol: int,
) -> dict[str, Any]:
    """Compute constant-safe finite full-field bioluminescent light correlations."""
    if not obs_list or not act_list:
        return {
            "light_std": 0.0,
            "light_fuel": 0.0,
            "light_orb_dist": 0.0,
            "light_score_urgency": 0.0,
            "light_teammate_dist": 0.0,
            "light_corrs": {
                "light_a_fuel": 0.0,
                "light_b_fuel": 0.0,
                "light_mag_fuel": 0.0,
                "light_a_orb_dist": 0.0,
                "light_b_orb_dist": 0.0,
                "light_mag_orb_dist": 0.0,
                "light_a_urgency": 0.0,
                "light_b_urgency": 0.0,
                "light_a_mate_dist": 0.0,
                "light_b_mate_dist": 0.0,
            },
        }

    obs_all = np.concatenate(obs_list, axis=0)
    act_all = np.concatenate(act_list, axis=0)
    if protocol == PROTO_V4:
        la = act_all[:, 9]
        lb = act_all[:, 10]
    else:
        la = act_all[:, 6]
        lb = act_all[:, 7]
    lmag = np.hypot(la, lb)
    lights_2d = np.stack([la, lb], axis=-1)
    light_std = float(lights_2d.std()) if lights_2d.size else 0.0
    if not math.isfinite(light_std):
        light_std = 0.0

    fuel = obs_all[:, 3]
    la_fuel = _safe_corr(la, fuel)
    lb_fuel = _safe_corr(lb, fuel)
    lm_fuel = _safe_corr(lmag, fuel)

    if protocol == PROTO_V4:
        orb_dist = obs_all[:, 32]
        urgency = obs_all[:, 13] * (1.0 - obs_all[:, 12])
        mate_mask = obs_all[:, 46] > 0.5
        mate_dist = np.hypot(obs_all[:, 47], obs_all[:, 48])

        la_od = _safe_corr(la, orb_dist)
        lb_od = _safe_corr(lb, orb_dist)
        lm_od = _safe_corr(lmag, orb_dist)

        la_urg = _safe_corr(la, urgency)
        lb_urg = _safe_corr(lb, urgency)

        if int(mate_mask.sum()) >= 2:
            la_md = _safe_corr(la[mate_mask], mate_dist[mate_mask])
            lb_md = _safe_corr(lb[mate_mask], mate_dist[mate_mask])
        else:
            la_md = 0.0
            lb_md = 0.0
    else:
        la_od = lb_od = lm_od = 0.0
        la_urg = lb_urg = 0.0
        la_md = lb_md = 0.0

    def _strongest(a: float, b: float) -> float:
        return a if abs(a) >= abs(b) else b

    return {
        "light_std": round(light_std, 6),
        "light_fuel": round(_strongest(la_fuel, lb_fuel), 6),
        "light_orb_dist": round(_strongest(la_od, lb_od), 6),
        "light_score_urgency": round(_strongest(la_urg, lb_urg), 6),
        "light_teammate_dist": round(_strongest(la_md, lb_md), 6),
        "light_corrs": {
            "light_a_fuel": round(la_fuel, 6),
            "light_b_fuel": round(lb_fuel, 6),
            "light_mag_fuel": round(lm_fuel, 6),
            "light_a_orb_dist": round(la_od, 6),
            "light_b_orb_dist": round(lb_od, 6),
            "light_mag_orb_dist": round(lm_od, 6),
            "light_a_urgency": round(la_urg, 6),
            "light_b_urgency": round(lb_urg, 6),
            "light_a_mate_dist": round(la_md, 6),
            "light_b_mate_dist": round(lb_md, 6),
        },
    }


@torch.no_grad()
def eval_matchup_v4(
    pol_a: Any,
    squad_a: Sequence[int],
    pol_b: Any,
    squad_b: Sequence[int],
    orgs: list[dict[str, Any]],
    brains_v4: list[dict[str, Any]],
    brains_v2: list[dict[str, Any]] | None,
    device: str | torch.device = "cpu",
    mode: int = MODE_MATCH_2V2,
    n_games: int = 8,
    seed_base: int = 5000,
    scenario_id: int = SCENARIO_STANDARD,
) -> dict[str, Any]:
    """Run `n_games` side-swapped matches between Candidate A and Opponent B.

    Supports any `n_games >= 1` (odd or even) and native mixed-protocol matches
    (e.g., `PROTO_V4` vs `PROTO_V2` in both Blue and Red sides).
    """
    dev = _resolve_device(device)
    pa = load_eval_policy(pol_a, device=dev)
    pb = load_eval_policy(pol_b, device=dev)

    n = max(1, int(n_games))
    # Guarantee half >= 1 so Candidate A always has >= 1 Blue game (even for n=1).
    half = (n + 1) // 2
    n_swapped = n - half

    p = 1 if int(mode) == MODE_DUEL_1V1 else len(squad_a)
    sq_a = [int(x) for x in squad_a[:p]]
    sq_b = [int(x) for x in squad_b[:p]]
    if len(sq_a) < p:
        sq_a = (sq_a + [sq_a[-1]] * p)[:p]
    if len(sq_b) < p:
        sq_b = (sq_b + [sq_b[-1]] * p)[:p]

    ev = VecTeamFluidEnvV4(
        orgs,
        brains_v4,
        n_envs=n,
        n_per_team=p,
        mode=int(mode),
        blue_proto=PROTO_V4,
        red_proto=PROTO_V4,
        brains_v2_legacy=brains_v2,
    )
    try:
        for i in range(half):
            ev.set_team_protocol(i, pa.protocol, pb.protocol)
            ev.reset_scenario(i, sq_a + sq_b, scenario_id=int(scenario_id), seed=int(seed_base) + i * 37)
        for j in range(n_swapped):
            ei = half + j
            ev.set_team_protocol(ei, pb.protocol, pa.protocol)
            ev.reset_scenario(ei, sq_b + sq_a, scenario_id=int(scenario_id), seed=int(seed_base) + j * 37)

        ha_1 = pa.init_state(half * p, dev)
        hb_1 = pb.init_state(half * p, dev)
        hb_2 = pb.init_state(n_swapped * p, dev)
        ha_2 = pa.init_state(n_swapped * p, dev)

        slots_half = np.tile(np.arange(p, dtype=np.int32), half)
        slots_swap = np.tile(np.arange(p, dtype=np.int32), n_swapped)

        acts = np.zeros((n, 2 * p, CORTEX_V4_ACT_DIM), dtype=np.float32)
        done_flags = np.zeros((n,), dtype=bool)
        final_win = np.full((n,), -1, dtype=np.int32)

        obs_samples: list[np.ndarray] = []
        act_samples: list[np.ndarray] = []

        max_steps = 620 if int(mode) == MODE_DUEL_1V1 else 920

        for step in range(max_steps):
            if bool(done_flags.all()):
                break

            o_a1 = ev.obs[:half, :p].reshape(half * p, CORTEX_V4_OBS_DIM)
            o_b1 = ev.obs[:half, p:].reshape(half * p, CORTEX_V4_OBS_DIM)
            act_a1, ha_1 = pa.act_deterministic(o_a1, ha_1, dev, slots=slots_half)
            act_b1, hb_1 = pb.act_deterministic(o_b1, hb_1, dev, slots=slots_half)
            acts[:half, :p] = act_a1.reshape(half, p, CORTEX_V4_ACT_DIM)
            acts[:half, p:] = act_b1.reshape(half, p, CORTEX_V4_ACT_DIM)

            if n_swapped > 0:
                o_b2 = ev.obs[half:, :p].reshape(n_swapped * p, CORTEX_V4_OBS_DIM)
                o_a2 = ev.obs[half:, p:].reshape(n_swapped * p, CORTEX_V4_OBS_DIM)
                act_b2, hb_2 = pb.act_deterministic(o_b2, hb_2, dev, slots=slots_swap)
                act_a2, ha_2 = pa.act_deterministic(o_a2, ha_2, dev, slots=slots_swap)
                acts[half:, :p] = act_b2.reshape(n_swapped, p, CORTEX_V4_ACT_DIM)
                acts[half:, p:] = act_a2.reshape(n_swapped, p, CORTEX_V4_ACT_DIM)

            if step % 4 == 0:
                active_1 = np.repeat(~done_flags[:half], p)
                if bool(active_1.any()):
                    obs_samples.append(o_a1[active_1].copy())
                    act_samples.append(act_a1[active_1].copy())
                if n_swapped > 0:
                    active_2 = np.repeat(~done_flags[half:], p)
                    if bool(active_2.any()):
                        obs_samples.append(o_a2[active_2].copy())
                        act_samples.append(act_a2[active_2].copy())

            _, _, _, done, win, kickoff = ev.step_v4(acts, shaping_w=0.0)

            newly_done = (done > 0) & (~done_flags)
            if bool(newly_done.any()):
                final_win[newly_done] = win[newly_done]
                done_flags |= newly_done

            reset_ev = (done > 0) | (kickoff > 0)
            if bool(reset_ev.any()):
                pa.reset_mask(ha_1, reset_ev[:half], p)
                pb.reset_mask(hb_1, reset_ev[:half], p)
                if n_swapped > 0:
                    pb.reset_mask(hb_2, reset_ev[half:], p)
                    pa.reset_mask(ha_2, reset_ev[half:], p)

        st = ev.stats_v4()
    finally:
        ev.close()

    # Aggregate swap-aware per-team outcomes (Candidate A = Blue on [:half], Red on [half:]).
    wins_a = 0
    draws = 0
    losses_a = 0
    gf_list: list[float] = []
    ga_list: list[float] = []
    ws_a_list: list[float] = []
    ws_b_list: list[float] = []
    shots_a_list: list[float] = []
    shots_b_list: list[float] = []

    for i in range(n):
        sb = float(st[i, 0])
        sr = float(st[i, 1])
        w_code = int(final_win[i]) if done_flags[i] else (0 if sb > sr else (1 if sr > sb else -1))
        if i < half:
            gf_list.append(sb)
            ga_list.append(sr)
            ws_a_list.append(float(st[i, 8]))
            ws_b_list.append(float(st[i, 9]))
            shots_a_list.append(float(st[i, 10]))
            shots_b_list.append(float(st[i, 11]))
            if w_code == 0:
                wins_a += 1
            elif w_code == 1:
                losses_a += 1
            else:
                draws += 1
        else:
            gf_list.append(sr)
            ga_list.append(sb)
            ws_a_list.append(float(st[i, 9]))
            ws_b_list.append(float(st[i, 8]))
            shots_a_list.append(float(st[i, 11]))
            shots_b_list.append(float(st[i, 10]))
            if w_code == 1:
                wins_a += 1
            elif w_code == 0:
                losses_a += 1
            else:
                draws += 1

    swr = strict_win_rate(wins_a, draws, losses_a)
    swr_b = strict_win_rate(losses_a, draws, wins_a)
    dr = float(draws) / float(n)
    gf_mean = float(np.mean(gf_list))
    ga_mean = float(np.mean(ga_list))
    gd_mean = gf_mean - ga_mean

    # Blue-only stats_v4[:, 12:16] MUST be aggregated strictly over Candidate A's Blue games [:half].
    blue_st = st[:half]
    mean_spacing_a = float(blue_st[:, 12].mean())
    role_depth_diff_a = float(blue_st[:, 13].mean())
    pass_chains_a = float(blue_st[:, 14].mean())
    orb_adv_pct_a = float(blue_st[:, 15].mean()) * 100.0

    bd_vec = extract_behavioral_descriptor(blue_st)
    light_info = _compute_light_metrics(obs_samples, act_samples, protocol=pa.protocol)

    stats_v4_mean = {
        STATS_V4_NAMES[k]: round(float(st[:, k].mean()), 6) for k in range(len(STATS_V4_NAMES))
    }

    return {
        "games": int(n),
        "strict_wr": round(swr, 6),
        "strict_wr_b": round(swr_b, 6),
        "draw_rate": round(dr, 6),
        "payoff": round(payoff_entry(swr), 6),
        "w_d_l": [int(wins_a), int(draws), int(losses_a)],
        "gf": round(gf_mean, 4),
        "ga": round(ga_mean, 4),
        "gd": round(gd_mean, 4),
        "goals_per_match": round(gf_mean + ga_mean, 4),
        "wall_stuck_pct": round(float(np.mean(ws_a_list)) * 100.0, 4),
        "wall_stuck_pct_b": round(float(np.mean(ws_b_list)) * 100.0, 4),
        "shots_on_target": round(float(np.mean(shots_a_list)), 4),
        "shots_on_target_b": round(float(np.mean(shots_b_list)), 4),
        "limp_pct": round(float(st[:, 3].mean()) * 100.0, 4),
        "fuel_pickups": round(float(st[:, 2].mean()), 4),
        "orb_hits": round(float(st[:, 5].mean()), 4),
        "opp_hits": round(float(st[:, 6].mean()), 4),
        "mean_fuel": round(float(st[:, 7].mean()), 4),
        "mean_spacing": round(mean_spacing_a, 4),
        "role_depth_diff": round(role_depth_diff_a, 4),
        "pass_chains": round(pass_chains_a, 4),
        "orb_adv_pct": round(orb_adv_pct_a, 4),
        "bd_6d": [round(float(x), 6) for x in bd_vec],
        "stats_v4_mean": stats_v4_mean,
        **light_info,
    }


@torch.no_grad()
def eval_tier1_drills(
    policy: Any,
    species_ids: Sequence[int] = (16, 18, 12),
    n_per_slice: int = 6,
    seed_base: int = 1000,
    orgs: list[dict[str, Any]] | None = None,
    brains_v4: list[dict[str, Any]] | None = None,
    brains_v2: list[dict[str, Any]] | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Tier 1: 24 deterministic 1v0 4-slice striker drills across Gen-3 species."""
    dev = _resolve_device(device)
    pa = load_eval_policy(policy, device=dev)
    if orgs is None or brains_v4 is None:
        orgs, brains_v4 = load_organisms_and_brains(prefer_v2=True)
    if brains_v2 is None:
        _, brains_v2 = load_organisms_and_brains(prefer_v2=False)

    nps = max(1, int(n_per_slice))
    sp_list = [int(s) for s in species_ids] or [16]
    n_total = 4 * nps

    ev = VecTeamFluidEnvV4(
        orgs,
        brains_v4,
        n_envs=n_total,
        n_per_team=1,
        mode=MODE_DRILL_1V0,
        blue_proto=pa.protocol,
        red_proto=PROTO_V4,
        brains_v2_legacy=brains_v2,
    )
    try:
        for s in range(4):
            for j in range(nps):
                k = s * nps + j
                sp = sp_list[j % len(sp_list)]
                ev.set_team_protocol(k, pa.protocol, PROTO_V4)
                ev.reset_scenario(k, [sp], scenario_id=s, seed=int(seed_base) + s * 100 + j * 17)

        h = pa.init_state(n_total, dev)
        slots = np.zeros((n_total,), dtype=np.int32)
        done_flags = np.zeros((n_total,), dtype=bool)
        finish_step = np.full((n_total,), 300, dtype=np.int32)

        for step in range(1, 306):
            if bool(done_flags.all()):
                break
            o = ev.obs[:, 0, :]
            act11, h = pa.act_deterministic(o, h, dev, slots=slots)
            _, _, _, done, _, kickoff = ev.step_v4(act11[:, None, :], shaping_w=0.0)
            newly_done = (done > 0) & (~done_flags)
            if bool(newly_done.any()):
                finish_step[newly_done] = step
                done_flags |= newly_done
            reset_ev = (done > 0) | (kickoff > 0)
            if bool(reset_ev.any()):
                pa.reset_mask(h, reset_ev, 1)

        st = ev.stats_v4()
    finally:
        ev.close()

    scored_mask = st[:, 0] > 0.5
    total_scored = int(scored_mask.sum())
    goal_rate = float(total_scored) / float(n_total)
    goal_times = [float(finish_step[i]) / 20.0 for i in range(n_total) if scored_mask[i]]
    mean_ttg = float(np.mean(goal_times)) if goal_times else 15.0

    per_slice: dict[str, dict[str, Any]] = {}
    slice_goal_rates: dict[str, float] = {}
    for s, sname in enumerate(SLICE_NAMES):
        lo = s * nps
        hi = lo + nps
        s_scored = scored_mask[lo:hi]
        cnt = int(s_scored.sum())
        rate = float(cnt) / float(nps)
        s_times = [float(finish_step[lo + j]) / 20.0 for j in range(nps) if s_scored[j]]
        slice_goal_rates[sname] = round(rate, 6)
        per_slice[sname] = {
            "drills": int(nps),
            "scored": int(cnt),
            "goal_rate": round(rate, 6),
            "mean_time_to_goal": round(float(np.mean(s_times)) if s_times else 15.0, 4),
            "wall_stuck_pct": round(float(st[lo:hi, 8].mean()) * 100.0, 4),
        }

    return {
        "drills_total": int(n_total),
        "drills_scored": int(total_scored),
        "goal_rate": round(goal_rate, 6),
        "strict_wr": round(goal_rate, 6),
        "mean_time_to_goal": round(mean_ttg, 4),
        "wall_stuck_pct": round(float(st[:, 8].mean()) * 100.0, 4),
        "wall_stuck": round(float(st[:, 8].mean()), 6),
        "shots_on_target": round(float(st[:, 10].mean()), 4),
        "slice_goal_rates": slice_goal_rates,
        "per_slice": per_slice,
    }


def eval_tier2_duels(
    policy: Any,
    squad: Sequence[int] = (16,),
    n_games: int = 8,
    seed_base: int = 3000,
    baseline_path: str | None = None,
    stage1_ckpt: str | None = None,
    orgs: list[dict[str, Any]] | None = None,
    brains_v4: list[dict[str, Any]] | None = None,
    brains_v2: list[dict[str, Any]] | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Tier 2: Side-swapped 1v1 duels vs scripted anchor, legacy baseline_v2, and Stage-1."""
    dev = _resolve_device(device)
    pa = load_eval_policy(policy, device=dev)
    if orgs is None or brains_v4 is None:
        orgs, brains_v4 = load_organisms_and_brains(prefer_v2=True)
    if brains_v2 is None:
        _, brains_v2 = load_organisms_and_brains(prefer_v2=False)

    sq1 = [int(squad[0])]
    matchups: dict[str, dict[str, Any]] = {}

    matchups["vs_scripted_1v1"] = eval_matchup_v4(
        pa, sq1, ChaserShooterBot(), sq1,
        orgs, brains_v4, brains_v2, device=dev,
        mode=MODE_DUEL_1V1, n_games=n_games, seed_base=seed_base,
    )

    bpath = resolve_default_baseline(baseline_path)
    if bpath is not None:
        pol_base = load_eval_policy(bpath, device=dev)
        matchups["vs_baseline_v2"] = eval_matchup_v4(
            pa, sq1, pol_base, [5],
            orgs, brains_v4, brains_v2, device=dev,
            mode=MODE_DUEL_1V1, n_games=n_games, seed_base=seed_base + 500,
        )

    if stage1_ckpt and os.path.isfile(stage1_ckpt):
        pol_s1 = load_eval_policy(stage1_ckpt, device=dev)
        matchups["vs_stage1"] = eval_matchup_v4(
            pa, sq1, pol_s1, sq1,
            orgs, brains_v4, brains_v2, device=dev,
            mode=MODE_DUEL_1V1, n_games=n_games, seed_base=seed_base + 1000,
        )

    vals = list(matchups.values())
    mean_wr = float(np.mean([m["strict_wr"] for m in vals]))
    mean_dr = float(np.mean([m["draw_rate"] for m in vals]))
    mean_gd = float(np.mean([m["gd"] for m in vals]))
    mean_ws = float(np.mean([m["wall_stuck_pct"] for m in vals]))
    mean_limp = float(np.mean([m["limp_pct"] for m in vals]))

    return {
        "strict_wr": round(mean_wr, 6),
        "draw_rate": round(mean_dr, 6),
        "gd": round(mean_gd, 4),
        "wall_stuck_pct": round(mean_ws, 4),
        "wall_stuck": round(mean_ws / 100.0, 6),
        "limp_pct": round(mean_limp, 4),
        "limp_frac": round(mean_limp / 100.0, 6),
        **matchups,
    }


def _merge_matchup_results(res_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge two or more `eval_matchup_v4` dicts (exact W/D/L sums & game-weighted means)."""
    if len(res_list) == 1:
        return dict(res_list[0])
    total_games = sum(int(r["games"]) for r in res_list)
    w = sum(int(r["w_d_l"][0]) for r in res_list)
    d = sum(int(r["w_d_l"][1]) for r in res_list)
    l = sum(int(r["w_d_l"][2]) for r in res_list)
    swr = strict_win_rate(w, d, l)
    swr_b = strict_win_rate(l, d, w)
    dr = float(d) / float(max(1, total_games))

    def _wavg(key: str) -> float:
        return sum(float(r[key]) * int(r["games"]) for r in res_list) / float(max(1, total_games))

    merged = dict(res_list[0])
    merged.update(
        {
            "games": int(total_games),
            "strict_wr": round(swr, 6),
            "strict_wr_b": round(swr_b, 6),
            "draw_rate": round(dr, 6),
            "payoff": round(payoff_entry(swr), 6),
            "w_d_l": [int(w), int(d), int(l)],
            "gf": round(_wavg("gf"), 4),
            "ga": round(_wavg("ga"), 4),
            "gd": round(_wavg("gd"), 4),
            "goals_per_match": round(_wavg("goals_per_match"), 4),
            "wall_stuck_pct": round(_wavg("wall_stuck_pct"), 4),
            "wall_stuck_pct_b": round(_wavg("wall_stuck_pct_b"), 4),
            "shots_on_target": round(_wavg("shots_on_target"), 4),
            "shots_on_target_b": round(_wavg("shots_on_target_b"), 4),
            "limp_pct": round(_wavg("limp_pct"), 4),
            "fuel_pickups": round(_wavg("fuel_pickups"), 4),
            "orb_hits": round(_wavg("orb_hits"), 4),
            "opp_hits": round(_wavg("opp_hits"), 4),
            "mean_fuel": round(_wavg("mean_fuel"), 4),
            "mean_spacing": round(_wavg("mean_spacing"), 4),
            "role_depth_diff": round(_wavg("role_depth_diff"), 4),
            "pass_chains": round(_wavg("pass_chains"), 4),
            "orb_adv_pct": round(_wavg("orb_adv_pct"), 4),
            "light_std": round(_wavg("light_std"), 6),
            "light_fuel": round(_wavg("light_fuel"), 6),
            "light_orb_dist": round(_wavg("light_orb_dist"), 6),
            "light_score_urgency": round(_wavg("light_score_urgency"), 6),
            "light_teammate_dist": round(_wavg("light_teammate_dist"), 6),
        }
    )
    return merged


def eval_tier3_gauntlet(
    policy: Any,
    squad: Sequence[int] = (16, 18),
    n_games: int = 8,
    seed_base: int = 5000,
    baseline_path: str | None = None,
    hist_ckpts: Sequence[str] | None = None,
    exploiter_ckpts: Sequence[str] | None = None,
    orgs: list[dict[str, Any]] | None = None,
    brains_v4: list[dict[str, Any]] | None = None,
    brains_v2: list[dict[str, Any]] | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Tier 3: 2v2 gauntlet vs RoleSplit2v2Bot, legacy baseline_v2, exploiters, cross-gen matrix."""
    dev = _resolve_device(device)
    pa = load_eval_policy(policy, device=dev)
    if orgs is None or brains_v4 is None:
        orgs, brains_v4 = load_organisms_and_brains(prefer_v2=True)
    if brains_v2 is None:
        _, brains_v2 = load_organisms_and_brains(prefer_v2=False)

    sq2 = [int(x) for x in squad[:2]]
    if len(sq2) == 1:
        sq2 = [sq2[0], sq2[0]]

    vs_scripted = eval_matchup_v4(
        pa, sq2, RoleSplit2v2Bot(), sq2,
        orgs, brains_v4, brains_v2, device=dev,
        mode=MODE_MATCH_2V2, n_games=n_games, seed_base=seed_base,
    )

    baseline_res: dict[str, Any] = {}
    bpath = resolve_default_baseline(baseline_path)
    if bpath is not None:
        pol_base = load_eval_policy(bpath, device=dev)
        if int(n_games) >= 4:
            g1 = int(n_games) // 2
            g2 = int(n_games) - g1
            r_spec = eval_matchup_v4(
                pa, sq2, pol_base, [5, 4],
                orgs, brains_v4, brains_v2, device=dev,
                mode=MODE_MATCH_2V2, n_games=g1, seed_base=seed_base + 500,
            )
            r_swim = eval_matchup_v4(
                pa, sq2, pol_base, [1, 0],
                orgs, brains_v4, brains_v2, device=dev,
                mode=MODE_MATCH_2V2, n_games=g2, seed_base=seed_base + 800,
            )
            baseline_res = _merge_matchup_results([r_spec, r_swim])
            baseline_res["vs_specialists_5_4"] = r_spec
            baseline_res["vs_swimmers_1_0"] = r_swim
        else:
            baseline_res = eval_matchup_v4(
                pa, sq2, pol_base, [5, 4],
                orgs, brains_v4, brains_v2, device=dev,
                mode=MODE_MATCH_2V2, n_games=n_games, seed_base=seed_base + 500,
            )

    vs_exploiters: dict[str, dict[str, Any]] = {}
    for idx, epath in enumerate(exploiter_ckpts or []):
        if epath and os.path.isfile(epath):
            epol = load_eval_policy(epath, device=dev)
            ename = os.path.splitext(os.path.basename(epath))[0] or f"exploiter_{idx}"
            vs_exploiters[ename] = eval_matchup_v4(
                pa, sq2, epol, sq2,
                orgs, brains_v4, brains_v2, device=dev,
                mode=MODE_MATCH_2V2, n_games=n_games, seed_base=seed_base + 1200 + idx * 100,
            )

    cross_gen_matrix: dict[str, Any] = {}
    valid_hists = [p for p in (hist_ckpts or []) if p and os.path.isfile(p)]
    if valid_hists:
        pols = [load_eval_policy(p, device=dev) for p in valid_hists] + [pa]
        ids = [
            f"{i}_{os.path.splitext(os.path.basename(p))[0]}" for i, p in enumerate(valid_hists)
        ] + ["current"]
        m_n = len(pols)
        wr_mat = np.zeros((m_n, m_n), dtype=np.float64)
        for i in range(m_n):
            for j in range(i + 1, m_n):
                r_ij = eval_matchup_v4(
                    pols[i], sq2, pols[j], sq2,
                    orgs, brains_v4, brains_v2, device=dev,
                    mode=MODE_MATCH_2V2, n_games=n_games, seed_base=seed_base + 2000 + i * 53 + j * 19,
                )
                wr_mat[i, j] = float(r_ij["strict_wr"])
                wr_mat[j, i] = float(r_ij["strict_wr_b"])
        c_ids, payoff_mat = compute_payoff_matrix(wr_mat, agent_ids=ids)
        cross_gen_matrix = {
            "agent_ids": c_ids,
            "strict_wr_matrix": np.round(wr_mat, 6).tolist(),
            "payoff_matrix": np.round(payoff_mat, 6).tolist(),
        }

    core_matchups = [vs_scripted]
    if baseline_res:
        core_matchups.append(baseline_res)
    core_matchups.extend(vs_exploiters.values())

    mean_wr = float(np.mean([m["strict_wr"] for m in core_matchups]))
    min_wr = float(np.min([m["strict_wr"] for m in core_matchups]))
    mean_dr = float(np.mean([m["draw_rate"] for m in core_matchups]))
    mean_gd = float(np.mean([m["gd"] for m in core_matchups]))
    mean_gf = float(np.mean([m["gf"] for m in core_matchups]))
    mean_shots = float(np.mean([m["shots_on_target"] for m in core_matchups]))
    mean_spacing = float(np.mean([m["mean_spacing"] for m in core_matchups]))
    mean_role_diff = float(np.mean([m["role_depth_diff"] for m in core_matchups]))
    mean_passes = float(np.mean([m["pass_chains"] for m in core_matchups]))
    mean_limp = float(np.mean([m["limp_pct"] for m in core_matchups]))
    mean_ws = float(np.mean([m["wall_stuck_pct"] for m in core_matchups]))
    mean_orb_adv = float(np.mean([m["orb_adv_pct"] for m in core_matchups]))
    mean_gpm = float(np.mean([m["goals_per_match"] for m in core_matchups]))

    light_signal = max(
        abs(float(vs_scripted["light_fuel"])),
        abs(float(vs_scripted["light_orb_dist"])),
        abs(float(vs_scripted["light_score_urgency"])),
        abs(float(vs_scripted["light_teammate_dist"])),
    )

    paradigm_indicators = {
        "role_differentiation": round(mean_role_diff, 4),
        "team_spacing": round(mean_spacing, 4),
        "passing_rate": round(mean_passes, 4),
        "shooting_efficiency": {
            "shots_on_target": round(mean_shots, 4),
            "goals_per_shot": round(mean_gf / max(mean_shots, 1e-6), 4),
        },
        "fuel_and_control": {
            "limp_pct": round(mean_limp, 4),
            "wall_stuck_pct": round(mean_ws, 4),
            "orb_adv_pct": round(mean_orb_adv, 4),
            "light_signal_strength": round(light_signal, 6),
        },
    }

    return {
        "strict_wr": round(mean_wr, 6),
        "min_strict_wr": round(min_wr, 6),
        "draw_rate": round(mean_dr, 6),
        "gd": round(mean_gd, 4),
        "goals_per_match": round(mean_gpm, 4),
        "selection_score": round(selection_score(mean_wr, min_wr, mean_gd), 4),
        "wall_stuck_pct": round(mean_ws, 4),
        "limp_pct": round(mean_limp, 4),
        "vs_scripted_2v2": vs_scripted,
        "baseline_v2": baseline_res,
        "vs_exploiters": vs_exploiters,
        "cross_gen_matrix": cross_gen_matrix,
        "paradigm_indicators": paradigm_indicators,
        "light_std": vs_scripted["light_std"],
        "light_fuel": vs_scripted["light_fuel"],
        "light_orb_dist": vs_scripted["light_orb_dist"],
        "light_score_urgency": vs_scripted["light_score_urgency"],
        "light_teammate_dist": vs_scripted["light_teammate_dist"],
        "light_corrs": vs_scripted["light_corrs"],
    }


def run_eval_suite(
    ckpt: str,
    games: int = 8,
    tier: str = "all",
    squad: Sequence[int] = (16, 18),
    baseline_path: str | None = None,
    stage1_ckpt: str | None = None,
    hist_ckpts: Sequence[str] | None = None,
    exploiter_ckpts: Sequence[str] | None = None,
    drill_per_slice: int = 6,
    seed_base: int = 5000,
    device: str | torch.device = "auto",
) -> dict[str, Any]:
    """Run requested eval tiers and assemble standardized JSON report."""
    dev = _resolve_device(device)
    orgs, brains_v4 = load_organisms_and_brains(prefer_v2=True)
    _, brains_v2 = load_organisms_and_brains(prefer_v2=False)
    pol = load_eval_policy(ckpt, device=dev)

    sq = [int(x) for x in squad]
    run_t1 = tier in ("all", "1")
    run_t2 = tier in ("all", "2")
    run_t3 = tier in ("all", "3")

    t1 = (
        eval_tier1_drills(
            pol, species_ids=(16, 18, 12), n_per_slice=drill_per_slice,
            seed_base=seed_base - 4000 if seed_base >= 4000 else 1000,
            orgs=orgs, brains_v4=brains_v4, brains_v2=brains_v2, device=dev,
        )
        if run_t1
        else {}
    )
    t2 = (
        eval_tier2_duels(
            pol, squad=sq[:1], n_games=games,
            seed_base=seed_base - 2000 if seed_base >= 2000 else 3000,
            baseline_path=baseline_path, stage1_ckpt=stage1_ckpt,
            orgs=orgs, brains_v4=brains_v4, brains_v2=brains_v2, device=dev,
        )
        if run_t2
        else {}
    )
    t3 = (
        eval_tier3_gauntlet(
            pol, squad=sq, n_games=games, seed_base=seed_base,
            baseline_path=baseline_path, hist_ckpts=hist_ckpts,
            exploiter_ckpts=exploiter_ckpts,
            orgs=orgs, brains_v4=brains_v4, brains_v2=brains_v2, device=dev,
        )
        if run_t3
        else {}
    )

    if t3:
        top_wr = float(t3["strict_wr"])
        top_dr = float(t3["draw_rate"])
        light_src = t3
        base_top = t3.get("baseline_v2", {})
    elif t2:
        top_wr = float(t2["strict_wr"])
        top_dr = float(t2["draw_rate"])
        light_src = t2.get("vs_scripted_1v1", {})
        base_top = t2.get("vs_baseline_v2", {})
    else:
        top_wr = float(t1.get("strict_wr", 0.0))
        top_dr = 0.0
        light_src = {}
        base_top = {}

    return {
        "ckpt": str(ckpt),
        "arch": pol.arch,
        "protocol": int(pol.protocol),
        "squad": sq,
        "games_per_matchup": int(games),
        "strict_wr": round(top_wr, 6),
        "draw_rate": round(top_dr, 6),
        "tier1": t1,
        "tier2": t2,
        "tier3": t3,
        "baseline_v2": base_top,
        "light_std": float(light_src.get("light_std", 0.0)),
        "light_fuel": float(light_src.get("light_fuel", 0.0)),
        "light_orb_dist": float(light_src.get("light_orb_dist", 0.0)),
        "light_score_urgency": float(light_src.get("light_score_urgency", 0.0)),
        "light_teammate_dist": float(light_src.get("light_teammate_dist", 0.0)),
        "light_corrs": dict(light_src.get("light_corrs", {})),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="BattleBench Fluid V4 4-Tier Quantitative Eval Suite")
    ap.add_argument("--ckpt", required=True, help="Path to V4 or legacy v2 .pt/.json checkpoint")
    ap.add_argument("--games", type=int, default=8, help="Side-swapped games per matchup")
    ap.add_argument("--out-json", type=str, default="", help="Optional output JSON report path")
    ap.add_argument("--tier", type=str, default="all", choices=("all", "1", "2", "3"))
    ap.add_argument("--squad", type=str, default="16,18", help="Comma-separated organism IDs")
    ap.add_argument("--baseline", type=str, default="", help="Optional legacy baseline_v2 path")
    ap.add_argument("--stage1-ckpt", type=str, default="", help="Optional Stage-1 snapshot path")
    ap.add_argument("--hist-ckpts", type=str, default="", help="Comma-separated historical ckpts")
    ap.add_argument("--exploiter-ckpts", type=str, default="", help="Comma-separated exploiter ckpts")
    ap.add_argument("--drill-per-slice", type=int, default=6, help="Drills per slice (x4 slices)")
    ap.add_argument("--seed-base", type=int, default=5000)
    ap.add_argument("--device", type=str, default="auto")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    sq = parse_squad(args.squad)
    hists = [p.strip() for p in args.hist_ckpts.split(",") if p.strip()]
    exps = [p.strip() for p in args.exploiter_ckpts.split(",") if p.strip()]

    report = run_eval_suite(
        ckpt=args.ckpt,
        games=args.games,
        tier=args.tier,
        squad=sq,
        baseline_path=args.baseline or None,
        stage1_ckpt=args.stage1_ckpt or None,
        hist_ckpts=hists or None,
        exploiter_ckpts=exps or None,
        drill_per_slice=args.drill_per_slice,
        seed_base=args.seed_base,
        device=args.device,
    )

    if args.out_json:
        parent = os.path.dirname(os.path.abspath(args.out_json))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
