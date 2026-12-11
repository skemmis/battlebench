"""3-Stage Auto-Gated Curriculum & 4-Pillar League MAPPO Trainer (F20).

Implements the ground-up BattleBench Fluid V4 training pipeline:
  - Stage 1 (`MODE_DRILL_1V0`): 360-degree 4-slice solo striker drills
  - Stage 2 (`MODE_DUEL_1V1`): 1v1 duel + fuel economy vs SP, PFSP, & ChaserShooterBot
  - Stage 3 (`MODE_MATCH_2V2`): 2v2 4-Pillar Anti-Local-Maxima League:
      1. Alternating Main + Main Exploiter + League Exploiter (`shaping_w = 0.0` on exploiters)
         with strict-win PFSP `(1 - p_win)^2 + 0.02`
      2. Metric-gated shaping annealing strictly to `0.0` by 40% of Stage 3
      3. 6D Behavioral Descriptor Archive (`K_max = 24`) + Plateau Shrink-and-Perturb
      4. 25% Rust tactical scenario injection (`1..6`) + FailureReplayBuffer
  - ZERO training environments against `baseline_v2` (held-out eval ONLY!).
  - PopArt CTDE Critic + clipped Huber VF + reset-safe Aux ball-intercept head +
    adaptive entropy floor + full actor/critic updates from update 1.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

_RL_DIR = os.path.dirname(os.path.abspath(__file__))
if _RL_DIR not in sys.path:
    sys.path.append(_RL_DIR)

if __package__:
    from .team_env import (
        CORTEX_V4_ACT_DIM,
        CORTEX_V4_OBS_DIM,
        GLOBAL_V4_DIM,
        MODE_DRILL_1V0,
        MODE_DUEL_1V1,
        MODE_MATCH_2V2,
        PROTO_V4,
        SCENARIO_STANDARD,
        VecTeamFluidEnvV4,
        load_organisms_and_brains,
    )
    from .brains_v4 import (
        ARCH_ATTN_V4,
        DEFAULT_MAX_LOG_STD,
        DEFAULT_MIN_LOG_STD,
        VALID_ARCHS_V4,
        BaseBrainV4,
        export_brain_v4_json,
        make_brain_v4,
        save_brain_v4_ckpt,
    )
    from .scripted_bots import ChaserShooterBot, RoleSplit2v2Bot
    from .league import (
        BehavioralArchive,
        EXPLOITER_ROLES,
        LeagueScheduler,
        PlateauDetector,
        ROLE_LEAGUE_EXPLOITER,
        ROLE_MAIN,
        ROLE_MAIN_EXPLOITER,
        ScenarioDispatcher,
        ShapingAnnealer,
        compute_shaping_weight,
        extract_behavioral_descriptor,
        shrink_and_perturb,
        strict_win_rate,
    )
    from .eval_suite import (
        eval_tier1_drills,
        eval_tier2_duels,
        eval_tier3_gauntlet,
        parse_squad,
    )
else:
    from team_env import (
        CORTEX_V4_ACT_DIM,
        CORTEX_V4_OBS_DIM,
        GLOBAL_V4_DIM,
        MODE_DRILL_1V0,
        MODE_DUEL_1V1,
        MODE_MATCH_2V2,
        PROTO_V4,
        SCENARIO_STANDARD,
        VecTeamFluidEnvV4,
        load_organisms_and_brains,
    )
    from brains_v4 import (
        ARCH_ATTN_V4,
        DEFAULT_MAX_LOG_STD,
        DEFAULT_MIN_LOG_STD,
        VALID_ARCHS_V4,
        BaseBrainV4,
        export_brain_v4_json,
        make_brain_v4,
        save_brain_v4_ckpt,
    )
    from scripted_bots import ChaserShooterBot, RoleSplit2v2Bot
    from league import (
        BehavioralArchive,
        EXPLOITER_ROLES,
        LeagueScheduler,
        PlateauDetector,
        ROLE_LEAGUE_EXPLOITER,
        ROLE_MAIN,
        ROLE_MAIN_EXPLOITER,
        ScenarioDispatcher,
        ShapingAnnealer,
        compute_shaping_weight,
        extract_behavioral_descriptor,
        shrink_and_perturb,
        strict_win_rate,
    )
    from eval_suite import (
        eval_tier1_drills,
        eval_tier2_duels,
        eval_tier3_gauntlet,
        parse_squad,
    )

PRESETS: dict[str, dict[str, Any]] = {
    "quick": {
        "envs": 4,
        "horizon": 64,
        "seq_len": 32,
        "updates": 6,
        "eval_every": 3,
        "eval_games": 4,
        "save_every": 3,
    },
    "pilot": {
        "envs": 16,
        "horizon": 256,
        "seq_len": 64,
        "updates": 80,
        "eval_every": 10,
        "eval_games": 8,
        "save_every": 10,
    },
    "full": {
        "envs": 32,
        "horizon": 256,
        "seq_len": 64,
        "updates": 400,
        "eval_every": 20,
        "eval_games": 16,
        "save_every": 20,
    },
    "colab": {
        "envs": 64,
        "horizon": 256,
        "seq_len": 64,
        "updates": 800,
        "eval_every": 25,
        "eval_games": 20,
        "save_every": 25,
    },
}

GEN3_SPECIES_IDS = (16, 18, 12)  # 16:Moray, 18:Corsair, 12:Trident

__all__ = [
    "PRESETS",
    "GEN3_SPECIES_IDS",
    "compute_shaping_weight",
    "CurriculumController",
    "build_arg_parser",
    "parse_args",
    "ppo_update_v4",
    "train",
]


# ---------------------------------------------------------------------------
# CurriculumController (Objective Stage 1 -> 2 -> 3 Auto-Promotion Gates)
# ---------------------------------------------------------------------------
def _as_frac(val: Any, is_pct_key: bool = False) -> float:
    f = float(val)
    if not math.isfinite(f):
        return float("nan")
    if is_pct_key and f > 1.0:
        return f / 100.0
    return f


def _safe_min_finite(vals: Sequence[Any]) -> float:
    """Return `min(vals)` iff `vals` is non-empty and every entry is finite, else `NaN`."""
    if not vals:
        return float("nan")
    floats = [float(v) for v in vals]
    if any(not math.isfinite(v) for v in floats):
        return float("nan")
    return min(floats)


def _extract_wall_stuck(m: Mapping[str, Any]) -> float:
    for k, is_pct in (
        ("wall_stuck", False),
        ("wall_stuck_rate", False),
        ("wall_stuck_b", False),
        ("wall_stuck_pct", True),
    ):
        if k in m and m[k] is not None:
            return _as_frac(m[k], is_pct_key=is_pct)
    return 0.0


def _extract_limp(m: Mapping[str, Any]) -> float:
    for k, is_pct in (
        ("limp", False),
        ("limp_frac", False),
        ("limp_rate", False),
        ("limp_pct", True),
    ):
        if k in m and m[k] is not None:
            return _as_frac(m[k], is_pct_key=is_pct)
    return 0.0


class CurriculumController:
    """Objective-gated 3-stage curriculum state machine (`1 -> 2 -> 3`, capped at `3`)."""

    def __init__(
        self,
        stage: int = 1,
        s1_goal_rate: float = 0.85,
        s1_slice_min: float = 0.80,
        s1_wall_stuck_max: float = 0.03,
        s2_strict_wr: float = 0.70,
        s2_draw_rate_max: float = 0.20,
        s2_wall_stuck_max: float = 0.03,
        s2_limp_max: float = 0.08,
        auto_promote: bool = True,
        max_updates_per_stage: int | None = None,
    ) -> None:
        if isinstance(stage, (bool, np.bool_)):
            raise TypeError(f"stage must be an int in {{1, 2, 3}}, got bool {stage!r}")
        s_int = int(stage)
        self._stage: int = max(1, min(3, s_int))
        self.s1_goal_rate = float(s1_goal_rate)
        self.s1_slice_min = float(s1_slice_min)
        self.s1_wall_stuck_max = float(s1_wall_stuck_max)
        self.s2_strict_wr = float(s2_strict_wr)
        self.s2_draw_rate_max = float(s2_draw_rate_max)
        self.s2_wall_stuck_max = float(s2_wall_stuck_max)
        self.s2_limp_max = float(s2_limp_max)
        self.auto_promote = bool(auto_promote)
        self.max_updates_per_stage = (
            None if max_updates_per_stage is None else max(1, int(max_updates_per_stage))
        )
        self.stage_updates: int = 0
        self.history: list[dict[str, Any]] = []

    @property
    def stage(self) -> int:
        return int(self._stage)

    @property
    def current_stage(self) -> int:
        return int(self._stage)

    def update(self, metrics: Mapping[str, Any] | None = None) -> bool:
        """Evaluate promotion gate on `metrics`; return True iff stage incremented."""
        self.stage_updates += 1
        if self._stage >= 3 or not self.auto_promote:
            return False

        m = metrics or {}
        promoted = False
        reason = ""

        if self._stage == 1:
            goal_rate = float(
                m.get(
                    "goal_rate",
                    m.get("s1_goal_rate", m.get("drill_goal_rate", m.get("strict_wr", 0.0))),
                )
            )
            sr = m.get("slice_goal_rates")
            sr_vals = (
                list(sr.values())
                if isinstance(sr, Mapping)
                else (list(sr) if sr is not None else [])
            )
            if sr_vals:
                slice_min = _safe_min_finite(sr_vals)
            elif "per_slice" in m and isinstance(m["per_slice"], Mapping) and m["per_slice"]:
                ps_vals = [
                    v["goal_rate"]
                    for v in m["per_slice"].values()
                    if isinstance(v, Mapping) and "goal_rate" in v and v["goal_rate"] is not None
                ]
                slice_min = _safe_min_finite(ps_vals) if ps_vals else goal_rate
            else:
                explicit_slices = [
                    m[k]
                    for k in (
                        "behind_goal_rate",
                        "wall_goal_rate",
                        "ball_behind_rate",
                        "wall_pinned_rate",
                        "corner_goal_rate",
                        "moving_goal_rate",
                    )
                    if k in m and m[k] is not None
                ]
                slice_min = _safe_min_finite(explicit_slices) if explicit_slices else goal_rate

            wall_stuck = _extract_wall_stuck(m)
            if (
                math.isfinite(goal_rate)
                and math.isfinite(slice_min)
                and math.isfinite(wall_stuck)
                and goal_rate >= self.s1_goal_rate
                and slice_min >= self.s1_slice_min
                and wall_stuck < self.s1_wall_stuck_max
            ):
                promoted = True
                reason = "stage1_gate_passed"

        elif self._stage == 2:
            strict_wr = float(m.get("strict_wr", m.get("strict_win_rate", m.get("win_rate", 0.0))))
            draw_rate = float(m.get("draw_rate", m.get("draw_frac", 0.0)))
            wall_stuck = _extract_wall_stuck(m)
            limp = _extract_limp(m)
            if (
                math.isfinite(strict_wr)
                and math.isfinite(draw_rate)
                and math.isfinite(wall_stuck)
                and math.isfinite(limp)
                and strict_wr >= self.s2_strict_wr
                and draw_rate < self.s2_draw_rate_max
                and wall_stuck < self.s2_wall_stuck_max
                and limp < self.s2_limp_max
            ):
                promoted = True
                reason = "stage2_gate_passed"

        if (
            not promoted
            and self.max_updates_per_stage is not None
            and self.stage_updates >= self.max_updates_per_stage
        ):
            promoted = True
            reason = "max_updates_per_stage"

        if promoted:
            old_stage = self._stage
            self._stage = min(3, self._stage + 1)
            self.history.append(
                {
                    "from_stage": int(old_stage),
                    "to_stage": int(self._stage),
                    "stage_updates": int(self.stage_updates),
                    "reason": reason,
                    "metrics": {
                        k: v for k, v in m.items() if isinstance(v, (int, float, str, bool))
                    },
                }
            )
            self.stage_updates = 0
            return True
        return False

    def state_dict(self) -> dict[str, Any]:
        return {
            "stage": int(self._stage),
            "auto_promote": self.auto_promote,
            "stage_updates": int(self.stage_updates),
            "history": copy.deepcopy(self.history),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if "stage" in state:
            if isinstance(state["stage"], (bool, np.bool_)):
                raise TypeError(
                    f"stage must be an int in {{1, 2, 3}}, got bool {state['stage']!r}"
                )
            self._stage = max(1, min(3, int(state["stage"])))
        if "auto_promote" in state:
            self.auto_promote = bool(state["auto_promote"])
        self.stage_updates = int(state.get("stage_updates", 0))
        if "history" in state:
            self.history = copy.deepcopy(list(state["history"]))


# ---------------------------------------------------------------------------
# CLI Parsing, Presets & Path Resolution
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="BattleBench Fluid V4 3-Stage Auto-Gated Curriculum & 4-Pillar League Trainer"
    )
    ap.add_argument("--arch", type=str, default=ARCH_ATTN_V4, choices=VALID_ARCHS_V4)
    ap.add_argument("--start-stage", type=int, default=1, choices=(1, 2, 3))
    ap.add_argument("--stage", type=str, default=None, choices=("1", "2", "3", "all"))
    ap.add_argument(
        "--preset",
        type=str,
        default="custom",
        choices=("custom", "quick", "pilot", "full", "colab"),
    )
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--horizon", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--gamma", type=float, default=0.996)
    ap.add_argument("--gae-lambda", type=float, default=0.96)
    ap.add_argument("--updates", type=int, default=100)
    ap.add_argument("--resume", nargs="?", const="__USE_CKPT__", default=None)
    ap.add_argument("--ckpt", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--ent-coef", type=float, default=0.0025)
    ap.add_argument("--ent-floor", type=float, default=0.0005)
    ap.add_argument("--aux-coef", type=float, default=0.10)
    ap.add_argument("--vf-coef", type=float, default=0.50)
    ap.add_argument("--clip-eps", type=float, default=0.20)
    ap.add_argument("--max-grad-norm", type=float, default=0.50)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--squad-pool", type=str, default="16,18;16,12;18,12")
    ap.add_argument("--eval-squad", type=str, default="16,18")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-games", type=int, default=8)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--stage3-total-updates", type=int, default=0)
    ap.add_argument("--tactical-frac", type=float, default=0.25)
    ap.add_argument("--no-auto-promote", action="store_true")
    ap.add_argument("--s1-goal-rate", type=float, default=0.85)
    ap.add_argument("--s1-slice-min", type=float, default=0.80)
    ap.add_argument("--max-evals-per-stage", type=int, default=0, help="Safety cap on eval cycles per stage before forced promotion (0=auto when updates>=40)")
    ap.add_argument("--trained-dir", type=str, default=None)
    return ap


def _explicit_flags(argv: Sequence[str]) -> set[str]:
    flags: set[str] = set()
    for tok in argv:
        if tok.startswith("--"):
            key = tok.split("=", 1)[0].lstrip("-").replace("-", "_")
            flags.add(key)
    return flags


def _apply_preset(args: argparse.Namespace, argv: Sequence[str]) -> argparse.Namespace:
    if args.preset in PRESETS:
        explicit = _explicit_flags(argv)
        for k, v in PRESETS[args.preset].items():
            if k not in explicit:
                setattr(args, k, v)
    return args


def parse_args(argv: Sequence[str] | None = None) -> tuple[argparse.Namespace, set[str]]:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    ap = build_arg_parser()
    args = ap.parse_args(raw_argv)
    _apply_preset(args, raw_argv)
    return args, _explicit_flags(raw_argv)


def _with_suffix(path: str, suffix: str, ext: str) -> str:
    root, cur_ext = os.path.splitext(path)
    use_ext = cur_ext if cur_ext else ext
    if root.endswith("_latest"):
        root = root[: -len("_latest")]
    return f"{root}{suffix}{use_ext}"


def _resolve_paths(args: argparse.Namespace) -> dict[str, str]:
    if args.out_dir:
        out_dir = os.path.abspath(args.out_dir)
    elif args.ckpt:
        out_dir = os.path.dirname(os.path.abspath(args.ckpt))
    elif args.out:
        out_dir = (
            os.path.dirname(os.path.abspath(args.out))
            if args.out.lower().endswith(".json")
            else os.path.abspath(args.out)
        )
    elif args.resume is not None and args.resume != "__USE_CKPT__":
        out_dir = os.path.dirname(os.path.abspath(args.resume))
    else:
        out_dir = os.path.join(_RL_DIR, "ckpts", f"v4_{args.arch}")

    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.abspath(args.ckpt) if args.ckpt else os.path.join(out_dir, f"{args.arch}_latest.pt")

    if args.out:
        if args.out.lower().endswith(".json"):
            out_json_path = os.path.abspath(args.out)
        else:
            os.makedirs(os.path.abspath(args.out), exist_ok=True)
            out_json_path = os.path.join(os.path.abspath(args.out), f"{args.arch}.json")
    else:
        out_json_path = os.path.join(out_dir, f"{args.arch}_latest.json")

    return {
        "out_dir": out_dir,
        "ckpt": ckpt_path,
        "out_json": out_json_path,
        "best_ckpt": _with_suffix(ckpt_path, "_best", ".pt"),
        "best_json": _with_suffix(out_json_path, "_best", ".json"),
        "stage1_ckpt": os.path.join(out_dir, f"{args.arch}_stage1.pt"),
        "stage2_ckpt": os.path.join(out_dir, f"{args.arch}_stage2_base.pt"),
        "metrics_jsonl": os.path.join(out_dir, "metrics.jsonl"),
    }


def _parse_squad_pool(spec: str, n_orgs: int) -> list[list[int]]:
    groups = [g.strip() for g in spec.split(";") if g.strip()]
    pool: list[list[int]] = []
    for g in groups:
        sq = [int(x.strip()) for x in g.split(",") if x.strip()]
        if len(sq) == 1:
            sq = [sq[0], sq[0]]
        elif len(sq) > 2:
            sq = sq[:2]
        for bid in sq:
            if not (0 <= bid < n_orgs):
                raise ValueError(f"Invalid organism ID {bid}; expected 0..{n_orgs - 1}")
        pool.append(sq)
    if not pool:
        pool = [[16, 18]]
    return pool


# ---------------------------------------------------------------------------
# PPO Update Core (PopArt + Clipped Huber VF + Reset-Safe Aux + Adaptive Ent)
# ---------------------------------------------------------------------------
def ppo_update_v4(
    policy: BaseBrainV4,
    opt: torch.optim.Optimizer,
    buf_obs: torch.Tensor,
    buf_gstate: torch.Tensor,
    buf_raw: torch.Tensor,
    buf_lp: torch.Tensor,
    buf_val: torch.Tensor,
    buf_ret: torch.Tensor,
    buf_adv: torch.Tensor,
    buf_reset: torch.Tensor,
    ha0_buf: torch.Tensor,
    hv0_buf: torch.Tensor,
    *,
    seq_len: int,
    ppo_epochs: int = 4,
    minibatches: int = 4,
    clip_eps: float = 0.20,
    vf_coef: float = 0.50,
    aux_coef: float = 0.10,
    ent_coef: float = 0.01,
    max_grad_norm: float = 0.50,
) -> dict[str, float]:
    """Run vectorized segmented-GRU MAPPO update with PopArt, Huber VF, and Aux loss."""
    policy.train()
    h_tot, b_train, _ = buf_obs.shape
    s = max(1, min(int(seq_len), int(h_tot)))
    n_chunks = h_tot // s
    h_use = n_chunks * s
    b_chunks = n_chunks * b_train

    # Update PopArt running normalization ONCE before PPO epochs (output-preserving ART).
    policy.update_popart(buf_ret[:h_use])

    def _chunk(t: torch.Tensor) -> torch.Tensor:
        tail = t.shape[2:]
        return (
            t[:h_use]
            .reshape(n_chunks, s, b_train, *tail)
            .permute(1, 0, 2, *range(3, 3 + len(tail)))
            .reshape(s, b_chunks, *tail)
            .contiguous()
        )

    o_c = _chunk(buf_obs)
    g_c = _chunk(buf_gstate)
    r_c = _chunk(buf_raw)
    olp_c = _chunk(buf_lp)
    oval_c = _chunk(buf_val)
    ret_c = _chunk(buf_ret)
    adv_c = _chunk(buf_adv)
    rst_c = _chunk(buf_reset)
    ha_c = ha0_buf[:n_chunks].reshape(b_chunks, policy.hidden).contiguous()
    hv_c = hv0_buf[:n_chunks].reshape(b_chunks, policy.val_hidden).contiguous()

    adv_c = (adv_c - adv_c.mean()) / (adv_c.std() + 1e-8)

    eff_mb = max(1, min(int(minibatches), int(b_chunks)))
    bs = max(1, b_chunks // eff_mb)

    pg_acc = 0.0
    vf_acc = 0.0
    aux_acc = 0.0
    ent_acc = 0.0
    kl_acc = 0.0
    gn_acc = 0.0
    n_steps = 0

    for ep in range(max(1, int(ppo_epochs))):
        perm = torch.randperm(b_chunks, device=buf_obs.device)
        ep_kl_sum = 0.0
        ep_mb = 0
        for start in range(0, b_chunks, bs):
            idx = perm[start : start + bs]
            if idx.numel() == 0:
                continue

            lp, ent, val_norm, aux_pred = policy.eval_seq(
                o_c[:, idx],
                g_c[:, idx],
                r_c[:, idx],
                ha_c[idx],
                hv_c[idx],
                reset_mask=rst_c[:, idx],
                min_log_std=DEFAULT_MIN_LOG_STD,
                max_log_std=DEFAULT_MAX_LOG_STD,
            )
            logr = (lp - olp_c[:, idx]).clamp(-10.0, 10.0)
            ratio = logr.exp()
            ai = adv_c[:, idx]
            pg_loss = torch.max(
                -ai * ratio,
                -ai * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps),
            ).mean()

            vf_loss = policy.value_loss(
                val_norm,
                ret_c[:, idx],
                old_val_unnorm=oval_c[:, idx],
                clip_eps=clip_eps,
                huber_delta=1.0,
            )
            aux_l = policy.aux_loss(
                aux_pred,
                o_c[:, idx],
                reset_mask=rst_c[:, idx],
                horizon_k=5,
                huber_delta=1.0,
            )
            mean_ent = ent.mean()
            loss = pg_loss + vf_coef * vf_loss + aux_coef * aux_l - ent_coef * mean_ent

            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = float(nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm))
            opt.step()

            # Clamp log_std safely within [DEFAULT_MIN_LOG_STD, DEFAULT_MAX_LOG_STD] (never crushing).
            with torch.no_grad():
                policy.log_std.clamp_(DEFAULT_MIN_LOG_STD, DEFAULT_MAX_LOG_STD)

            approx_kl = float(((ratio - 1.0) - logr).mean().item())
            pg_acc += float(pg_loss.item())
            vf_acc += float(vf_loss.item())
            aux_acc += float(aux_l.item())
            ent_acc += float(mean_ent.item())
            kl_acc += approx_kl
            gn_acc += grad_norm
            ep_kl_sum += approx_kl
            ep_mb += 1
            n_steps += 1

        if ep >= 0 and ep_mb > 0 and (ep_kl_sum / ep_mb) > 0.04:
            break

    denom = float(max(1, n_steps))
    return {
        "pg_loss": pg_acc / denom,
        "vf_loss": vf_acc / denom,
        "aux_loss": aux_acc / denom,
        "entropy": ent_acc / denom,
        "kl": kl_acc / denom,
        "grad_norm": gn_acc / denom,
        "popart_mu": float(policy.v_popart.mu.item()),
        "popart_sigma": float(policy.v_popart.sigma.item()),
    }


# ---------------------------------------------------------------------------
# Environment Partitioning & Reset Helpers
# ---------------------------------------------------------------------------
def _partition_envs(
    n_envs: int,
    stage: int,
    role: str,
    has_archive: bool,
    upd_idx: int,
    sp_frac: float = 0.35,
    bot_frac: float = 0.25,
) -> tuple[int, int, int]:
    """Return `(n_sp, n_pfsp, n_bot)` summing to `n_envs` (0% baseline_v2!)."""
    n = max(1, int(n_envs))
    if stage == 1:
        return 0, 0, 0
    if role == ROLE_MAIN_EXPLOITER:
        return 0, n, 0
    if role == ROLE_LEAGUE_EXPLOITER:
        if not has_archive:
            return 0, 0, n
        n_bot = max(1 if n >= 4 else 0, int(round(n * 0.25)))
        n_bot = min(n - 1, n_bot)
        return 0, n - n_bot, n_bot

    # Stage 2 or Stage 3 Main Agent
    if n == 1:
        slot = upd_idx % 3
        if slot == 0:
            return 1, 0, 0
        if slot == 1 and has_archive:
            return 0, 1, 0
        return 0, 0, 1
    if n == 2:
        if has_archive and (upd_idx % 2 == 0):
            return 1, 1, 0
        return 1, 0, 1

    n_sp = max(1, int(round(n * sp_frac)))
    n_bot = max(1, int(round(n * bot_frac)))
    if n_sp + n_bot > n:
        n_bot = max(0, n - n_sp)
    n_pfsp = max(0, n - n_sp - n_bot)
    if not has_archive:
        n_sp += n_pfsp
        n_pfsp = 0
    return n_sp, n_pfsp, n_bot


def _mode_for_stage(stage: int) -> tuple[int, int, int]:
    """Return `(mode, n_per_team, n_agents)` for curriculum stage `1..3`."""
    if stage == 1:
        return MODE_DRILL_1V0, 1, 1
    if stage == 2:
        return MODE_DUEL_1V1, 1, 2
    return MODE_MATCH_2V2, 2, 4


def _clone_cpu_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


# ---------------------------------------------------------------------------
# Main 3-Stage Auto-Gated Training Loop
# ---------------------------------------------------------------------------
def train(
    args: argparse.Namespace,
    explicit_flags: set[str] | None = None,
) -> dict[str, Any]:
    """Run the V4 3-stage auto-gated curriculum & 4-pillar league training loop."""
    explicit = explicit_flags or set()
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )

    torch.manual_seed(int(args.seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(args.seed))
    rng = np.random.default_rng(int(args.seed))

    paths = _resolve_paths(args)
    orgs, brains_v4 = load_organisms_and_brains(prefer_v2=True, trained_dir=args.trained_dir)
    # Legacy v2 swimmer bank is strictly for held-out eval_suite calls, NEVER for training!
    _, brains_v2_legacy = load_organisms_and_brains(prefer_v2=False, trained_dir=args.trained_dir)

    squad_pool = _parse_squad_pool(args.squad_pool, len(orgs))
    eval_squad = parse_squad(args.eval_squad)
    for bid in eval_squad:
        if not (0 <= bid < len(orgs)):
            raise ValueError(f"Invalid eval_squad organism ID {bid}")

    # Stage & auto-promotion resolution
    if args.stage in ("1", "2", "3"):
        init_stage = int(args.stage)
        auto_promote = False
    else:
        init_stage = int(args.start_stage)
        auto_promote = not bool(args.no_auto_promote)

    max_evals_cap = int(getattr(args, "max_evals_per_stage", 0) or 0)
    if max_evals_cap <= 0 and auto_promote and int(args.updates) >= 40:
        # Never let Stage 1 or Stage 2 consume more than ~22% of total updates each,
        # guaranteeing at least >55% of training budget reaches Stage 3 2v2 4-pillar league!
        eval_ev = max(1, int(args.eval_every))
        max_evals_cap = max(2, int(round(0.22 * int(args.updates) / eval_ev)))
    curriculum = CurriculumController(
        stage=init_stage,
        s1_goal_rate=float(getattr(args, "s1_goal_rate", 0.85)),
        s1_slice_min=float(getattr(args, "s1_slice_min", 0.80)),
        auto_promote=auto_promote,
        max_updates_per_stage=max_evals_cap if max_evals_cap > 0 else None,
    )
    shaping_annealer = ShapingAnnealer()
    stage3_horizon_updates = (
        int(args.stage3_total_updates)
        if int(args.stage3_total_updates) > 0
        else max(1, int(args.updates))
    )
    league_scheduler = LeagueScheduler(
        seed=int(args.seed),
        shaping_annealer=shaping_annealer,
        stage3_total_updates=stage3_horizon_updates,
    )
    archive_s2 = BehavioralArchive(k_max=12)
    archive_s3 = BehavioralArchive(k_max=24)
    dispatcher = ScenarioDispatcher(
        tactical_frac=float(args.tactical_frac),
        failure_capacity=256,
        failure_replay_frac=0.10,
        seed=int(args.seed) + 17,
    )
    plateau_detector = PlateauDetector()

    policy = make_brain_v4(arch=args.arch).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=float(args.lr), eps=1e-5)

    # Persistent exploiter brains (trained with exact shaping_w = 0.0)
    main_exploiter = make_brain_v4(arch=args.arch).to(device)
    opt_main_exp = torch.optim.Adam(main_exploiter.parameters(), lr=float(args.lr), eps=1e-5)
    league_exploiter = make_brain_v4(arch=args.arch).to(device)
    opt_league_exp = torch.optim.Adam(league_exploiter.parameters(), lr=float(args.lr), eps=1e-5)

    stage2_base_sd: dict[str, torch.Tensor] = _clone_cpu_state_dict(policy)
    stage1_saved = False

    total_updates = 0
    stage_train_updates = 0
    stage3_updates = 0
    ag_steps = 0
    best_strict_wr = -1.0
    best_gd = -1e9
    cur_ent_coef = float(args.ent_coef)
    ent_boost_rem = 0
    last_s1_goal_rate = 0.0
    last_s2_strict_wr = 0.0
    last_eval_metrics: dict[str, Any] = {}
    t_start = time.time()

    # Optional --resume restoration (supports both `--resume --ckpt x.pt` and `--resume x.pt`)
    resume_path: str | None = None
    if args.resume is not None:
        if args.resume == "__USE_CKPT__":
            resume_path = paths["ckpt"]
        else:
            resume_path = os.path.abspath(args.resume)
        if not os.path.isfile(resume_path):
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        if int(ck.get("version", 0)) != 4:
            raise ValueError(f"Cannot resume non-V4 checkpoint: {resume_path}")
        ck_cfg = dict(ck.get("config", {}))
        if ck.get("arch") != args.arch or (ck_cfg and ck_cfg != policy.arch_config()):
            policy = make_brain_v4(arch=ck["arch"], **ck_cfg).to(device)
            opt = torch.optim.Adam(policy.parameters(), lr=float(args.lr), eps=1e-5)
            main_exploiter = make_brain_v4(arch=ck["arch"], **ck_cfg).to(device)
            opt_main_exp = torch.optim.Adam(main_exploiter.parameters(), lr=float(args.lr), eps=1e-5)
            league_exploiter = make_brain_v4(arch=ck["arch"], **ck_cfg).to(device)
            opt_league_exp = torch.optim.Adam(league_exploiter.parameters(), lr=float(args.lr), eps=1e-5)
        ck_sd = ck.get("policy")
        if ck_sd is None:
            ck_sd = ck.get("state_dict")
        if ck_sd is None:
            ck_sd = ck.get("model")
        if ck_sd is None:
            raise KeyError(
                f"Resume checkpoint missing state dict ('policy'/'state_dict'/'model'): {list(ck.keys())}"
            )
        policy.load_state_dict(ck_sd)
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        tr = ck.get("trainer_state", {})
        total_updates = int(tr.get("total_updates", 0))
        stage_train_updates = int(tr.get("stage_train_updates", 0))
        stage3_updates = int(tr.get("stage3_updates", 0))
        ag_steps = int(tr.get("ag_steps", 0))
        best_strict_wr = float(tr.get("best_strict_wr", -1.0))
        best_gd = float(tr.get("best_gd", -1e9))
        cur_ent_coef = float(tr.get("cur_ent_coef", cur_ent_coef))
        ent_boost_rem = int(tr.get("ent_boost_rem", 0))
        last_s1_goal_rate = float(tr.get("last_s1_goal_rate", 0.0))
        last_s2_strict_wr = float(tr.get("last_s2_strict_wr", 0.0))
        stage1_saved = bool(tr.get("stage1_saved", False))
        if "curriculum" in tr:
            curriculum.load_state_dict(tr["curriculum"])
            prev_stage = curriculum.stage
            # Honor explicit CLI stage override if user passed --stage or --start-stage
            if "stage" in explicit and args.stage in ("1", "2", "3"):
                curriculum._stage = int(args.stage)
                curriculum.auto_promote = False
            elif "start_stage" in explicit:
                curriculum._stage = int(args.start_stage)
            if curriculum.stage != prev_stage:
                stage_train_updates = 0
        if "shaping_annealer" in tr:
            shaping_annealer.load_state_dict(tr["shaping_annealer"])
        if "league_scheduler" in tr:
            league_scheduler.load_state_dict(tr["league_scheduler"])
        if "archive_s2" in tr:
            archive_s2.load_state_dict(tr["archive_s2"])
        if "archive_s3" in tr:
            archive_s3.load_state_dict(tr["archive_s3"])
        if "dispatcher" in tr:
            dispatcher.load_state_dict(tr["dispatcher"])
        if "plateau_detector" in tr:
            plateau_detector.load_state_dict(tr["plateau_detector"])
        if "stage2_base_sd" in tr and tr["stage2_base_sd"] is not None:
            stage2_base_sd = tr["stage2_base_sd"]
        if "main_exploiter" in tr:
            main_exploiter.load_state_dict(tr["main_exploiter"])
        if "opt_main_exp" in tr:
            opt_main_exp.load_state_dict(tr["opt_main_exp"])
        if "league_exploiter" in tr:
            league_exploiter.load_state_dict(tr["league_exploiter"])
        if "opt_league_exp" in tr:
            opt_league_exp.load_state_dict(tr["opt_league_exp"])
        # When resuming directly into Stage 3 (before any Stage 3 updates), anchor
        # stage2_base_sd to the loaded trained policy instead of update-0 random init!
        if curriculum.stage == 3 and stage3_updates == 0:
            stage2_base_sd = _clone_cpu_state_dict(policy)
            main_exploiter.load_state_dict(stage2_base_sd)
            league_exploiter.load_state_dict(stage2_base_sd)
            if len(archive_s3) == 0:
                archive_s3.add(
                    entry_id="stage2_base_anchor",
                    bd=np.array([0.4, 0.4, 0.2, 0.4, 0.6, 0.4], dtype=np.float64),
                    strict_wr=float(last_s2_strict_wr),
                    state_dict=copy.deepcopy(stage2_base_sd),
                    arch=policy.arch,
                    role=ROLE_MAIN,
                    is_anchor=True,
                    generation=total_updates,
                )

    # Frozen opponent model buffer (evaluated in .eval() mode on Red side)
    frozen_opp = make_brain_v4(arch=policy.arch, **policy.arch_config()).to(device)
    frozen_opp.eval()
    bot_1v1 = ChaserShooterBot()
    bot_2v2 = RoleSplit2v2Bot()

    n_envs = max(1, int(args.envs))
    horizon = max(2, int(args.horizon))
    seq_len = max(1, min(int(args.seq_len), horizon))

    env: VecTeamFluidEnvV4 | None = None
    active_env_stage = -1
    env_scenario_ids = [SCENARIO_STANDARD] * n_envs
    env_seeds = [int(args.seed) + i for i in range(n_envs)]
    env_bot_ids: list[list[int]] = [[16] for _ in range(n_envs)]
    ha_env: torch.Tensor | None = None
    hv_env: torch.Tensor | None = None
    ha_opp: torch.Tensor | None = None
    s1_slice_cursor = 0

    def _pick_default_bot_ids(st: int) -> list[int]:
        if st == 1:
            return [int(GEN3_SPECIES_IDS[int(rng.integers(0, len(GEN3_SPECIES_IDS)))])]
        if st == 2:
            b = int(GEN3_SPECIES_IDS[int(rng.integers(0, len(GEN3_SPECIES_IDS)))])
            r = int(GEN3_SPECIES_IDS[int(rng.integers(0, len(GEN3_SPECIES_IDS)))])
            return [b, r]
        sq_b = squad_pool[int(rng.integers(0, len(squad_pool)))]
        sq_r = squad_pool[int(rng.integers(0, len(squad_pool)))]
        return [int(sq_b[0]), int(sq_b[1]), int(sq_r[0]), int(sq_r[1])]

    def _reset_single_env(ei: int, st: int, allow_replay: bool) -> None:
        nonlocal s1_slice_cursor
        assert env is not None
        bids = _pick_default_bot_ids(st)
        if st == 1:
            p_open = 0.40 if last_s1_goal_rate < 0.35 else 0.20
            if float(rng.random()) < p_open:
                sid = 4  # DRILL_OPEN_SHOT bootstrap slice
            else:
                sid = s1_slice_cursor % 4
                s1_slice_cursor += 1
            sd = int(rng.integers(1, 2**31 - 1))
        else:
            rec = dispatcher.sample_reset(bids, allow_failure_replay=allow_replay)
            sid = int(rec["scenario_id"])
            sd = int(rec["seed"])
            bids = list(rec["bot_ids"])
        env_scenario_ids[ei] = sid
        env_seeds[ei] = sd
        env_bot_ids[ei] = bids
        env.reset_scenario(ei, bids, scenario_id=sid, seed=sd)

    def _ensure_env_for_stage(st: int) -> None:
        nonlocal env, active_env_stage, ha_env, hv_env
        if env is not None and active_env_stage == st:
            return
        if env is not None:
            env.close()
        mode, n_per_team, n_agents = _mode_for_stage(st)
        env = VecTeamFluidEnvV4(
            orgs,
            brains_v4,
            n_envs=n_envs,
            n_per_team=n_per_team,
            mode=mode,
            blue_proto=PROTO_V4,
            red_proto=PROTO_V4,
            brains_v2_legacy=None,
        )
        active_env_stage = st
        for ei in range(n_envs):
            _reset_single_env(ei, st, allow_replay=False)
        ha_env = torch.zeros((n_envs, n_agents, policy.hidden), device=device)
        hv_env = torch.zeros((n_envs, n_agents, policy.val_hidden), device=device)

    def _trainer_state_payload() -> dict[str, Any]:
        return {
            "total_updates": int(total_updates),
            "stage_train_updates": int(stage_train_updates),
            "stage3_updates": int(stage3_updates),
            "ag_steps": int(ag_steps),
            "best_strict_wr": float(best_strict_wr),
            "best_gd": float(best_gd),
            "cur_ent_coef": float(cur_ent_coef),
            "ent_boost_rem": int(ent_boost_rem),
            "last_s1_goal_rate": float(last_s1_goal_rate),
            "last_s2_strict_wr": float(last_s2_strict_wr),
            "stage1_saved": bool(stage1_saved),
            "curriculum": curriculum.state_dict(),
            "shaping_annealer": shaping_annealer.state_dict(),
            "league_scheduler": league_scheduler.state_dict(),
            "archive_s2": archive_s2.state_dict(),
            "archive_s3": archive_s3.state_dict(),
            "dispatcher": dispatcher.state_dict(),
            "plateau_detector": plateau_detector.state_dict(),
            "stage2_base_sd": stage2_base_sd,
            "main_exploiter": _clone_cpu_state_dict(main_exploiter),
            "opt_main_exp": opt_main_exp.state_dict(),
            "league_exploiter": _clone_cpu_state_dict(league_exploiter),
            "opt_league_exp": opt_league_exp.state_dict(),
        }

    def _save_latest(meta_extra: dict[str, Any] | None = None) -> None:
        meta = {
            "arch": policy.arch,
            "stage": curriculum.stage,
            "total_updates": int(total_updates),
            "stage3_updates": int(stage3_updates),
            "ag_steps": int(ag_steps),
            "best_strict_wr": float(max(0.0, best_strict_wr)),
            "best_gd": float(best_gd if best_gd > -1e8 else 0.0),
            "baseline_v2_train_envs": 0,
        }
        if meta_extra:
            meta.update(meta_extra)
        save_brain_v4_ckpt(
            policy,
            paths["ckpt"],
            opt=opt,
            meta=meta,
            extra={"trainer_state": _trainer_state_payload()},
        )
        export_brain_v4_json(policy, paths["out_json"], meta=meta)

    def _save_best(eval_wr: float, eval_gd: float, eval_meta: dict[str, Any]) -> None:
        json_meta = {
            "arch": policy.arch,
            "stage": curriculum.stage,
            "total_updates": int(total_updates),
            "ag_steps": int(ag_steps),
            "strict_wr": round(float(eval_wr), 6),
            "gd": round(float(eval_gd), 4),
        }
        ckpt_meta = dict(json_meta)
        ckpt_meta["eval"] = eval_meta
        save_brain_v4_ckpt(
            policy,
            paths["best_ckpt"],
            opt=opt,
            meta=ckpt_meta,
            extra={"trainer_state": _trainer_state_payload()},
        )
        export_brain_v4_json(policy, paths["best_json"], meta=json_meta)

    def _append_metric_line(rec: dict[str, Any]) -> None:
        with open(paths["metrics_jsonl"], "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def _run_stage_eval(st: int) -> dict[str, Any]:
        policy.eval()
        if st == 1:
            return eval_tier1_drills(
                policy,
                species_ids=GEN3_SPECIES_IDS,
                n_per_slice=max(1, min(6, int(args.eval_games))),
                seed_base=1000 + total_updates * 13,
                orgs=orgs,
                brains_v4=brains_v4,
                brains_v2=brains_v2_legacy,
                device=device,
            )
        if st == 2:
            return eval_tier2_duels(
                policy,
                squad=eval_squad[:1],
                n_games=max(2, int(args.eval_games)),
                seed_base=3000 + total_updates * 13,
                baseline_path=None,
                stage1_ckpt=paths["stage1_ckpt"] if stage1_saved else None,
                orgs=orgs,
                brains_v4=brains_v4,
                brains_v2=brains_v2_legacy,
                device=device,
            )
        return eval_tier3_gauntlet(
            policy,
            squad=eval_squad,
            n_games=max(2, int(args.eval_games)),
            seed_base=5000 + total_updates * 13,
            baseline_path=None,
            orgs=orgs,
            brains_v4=brains_v4,
            brains_v2=brains_v2_legacy,
            device=device,
        )

    last_role = ""
    last_opp_id = ""
    last_ppo_stats: dict[str, float] = {}
    last_shaping_w = 0.0

    n_updates = max(1, int(args.updates))
    try:
        for run_upd in range(n_updates):
            st = curriculum.stage
            _ensure_env_for_stage(st)
            assert env is not None and ha_env is not None and hv_env is not None
            _, p, n_agents = _mode_for_stage(st)

            # Determine active role, optimizer, archive, and shaping weight
            active_archive = archive_s3 if st == 3 else archive_s2
            if st == 3:
                s3_frac = min(1.0, float(stage3_updates) / float(stage3_horizon_updates))
                if stage3_horizon_updates > 12 and stage3_updates < 8:
                    role = ROLE_MAIN
                    cur_shaping_w = shaping_annealer.weight(
                        stage=3, stage_frac=s3_frac, role=ROLE_MAIN
                    )
                    reset_exp = False
                else:
                    role_info = league_scheduler.next_role(
                        update_idx=stage3_updates,
                        stage3_frac=s3_frac,
                    )
                    role = str(role_info["role"])
                    cur_shaping_w = float(role_info["shaping_w"])
                    reset_exp = bool(role_info["reset_exploiter"])
            else:
                role = ROLE_MAIN
                if st == 1:
                    stage_frac = min(
                        1.0,
                        float(last_s1_goal_rate) / max(1e-6, float(curriculum.s1_goal_rate)),
                    )
                else:
                    stage_frac = min(
                        1.0,
                        float(last_s2_strict_wr) / max(1e-6, float(curriculum.s2_strict_wr)),
                    )
                cur_shaping_w = shaping_annealer.weight(stage=st, stage_frac=stage_frac, role=ROLE_MAIN)
                reset_exp = False

            last_shaping_w = cur_shaping_w

            if role == ROLE_MAIN:
                active_policy = policy
                active_opt = opt
            elif role == ROLE_MAIN_EXPLOITER:
                if reset_exp:
                    main_exploiter.load_state_dict(stage2_base_sd)
                    opt_main_exp.state.clear()
                active_policy = main_exploiter
                active_opt = opt_main_exp
            else:
                if reset_exp:
                    league_exploiter.load_state_dict(stage2_base_sd)
                    opt_league_exp.state.clear()
                active_policy = league_exploiter
                active_opt = opt_league_exp

            # Cosine LR decay with 0.30*lr floor
            prog = float(run_upd) / float(max(1, int(args.updates)))
            lr_now = float(args.lr) * (0.30 + 0.70 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in active_opt.param_groups:
                pg["lr"] = lr_now

            # Partition envs (ZERO baseline_v2 training envs!)
            has_arch = len(active_archive) > 0
            n_sp, n_pfsp, n_bot = _partition_envs(
                n_envs, st, role, has_archive=has_arch, upd_idx=total_updates
            )

            # Load frozen opponent for 1-sided PFSP / Main-Exploiter envs
            opp_id = "none"
            if n_pfsp > 0:
                if role == ROLE_MAIN_EXPLOITER:
                    frozen_opp.load_state_dict(policy.state_dict())
                    frozen_opp.eval()
                    opp_id = f"frozen_main_{total_updates}"
                else:
                    sampled_entry, _ = league_scheduler.sample_opponent(active_archive, role=role)
                    if sampled_entry is not None and sampled_entry.state_dict is not None:
                        frozen_opp.load_state_dict(sampled_entry.state_dict)
                        frozen_opp.eval()
                        opp_id = sampled_entry.entry_id
                    else:
                        frozen_opp.load_state_dict(policy.state_dict())
                        frozen_opp.eval()
                        opp_id = "frozen_self"

            # Zero hidden states whenever role or frozen opponent changes to prevent RNN leak
            if role != last_role or opp_id != last_opp_id:
                ha_env.zero_()
                hv_env.zero_()
                ha_opp = (
                    torch.zeros((n_pfsp * p, frozen_opp.hidden), device=device)
                    if n_pfsp > 0
                    else None
                )
                last_role = role
                last_opp_id = opp_id
            elif n_pfsp > 0 and (ha_opp is None or ha_opp.shape[0] != n_pfsp * p):
                ha_opp = torch.zeros((n_pfsp * p, frozen_opp.hidden), device=device)
            elif n_pfsp == 0:
                ha_opp = None

            b_train = n_envs if st == 1 else (n_envs + n_sp) * p
            n_chunks_max = (horizon + seq_len - 1) // seq_len

            buf_obs = torch.zeros((horizon, b_train, CORTEX_V4_OBS_DIM), device=device)
            buf_gstate = torch.zeros((horizon, b_train, GLOBAL_V4_DIM), device=device)
            buf_raw = torch.zeros((horizon, b_train, CORTEX_V4_ACT_DIM), device=device)
            buf_lp = torch.zeros((horizon, b_train), device=device)
            buf_val = torch.zeros((horizon, b_train), device=device)
            buf_rew = torch.zeros((horizon, b_train), device=device)
            buf_done = torch.zeros((horizon, b_train), device=device)
            buf_reset = torch.zeros((horizon, b_train), device=device)
            ha0_buf = torch.zeros((n_chunks_max, b_train, active_policy.hidden), device=device)
            hv0_buf = torch.zeros((n_chunks_max, b_train, active_policy.val_hidden), device=device)

            acts_all = np.zeros((n_envs, n_agents, CORTEX_V4_ACT_DIM), dtype=np.float32)
            slots_bot = np.tile(np.arange(p, dtype=np.int32), n_bot) if n_bot > 0 else None

            # Episode outcome trackers for PFSP, FailureReplayBuffer, BD archive
            ep_w = 0
            ep_d = 0
            ep_l = 0
            pfsp_w = 0
            pfsp_d = 0
            pfsp_l = 0
            ep_stats_list: list[np.ndarray] = []

            def _gather_train_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                assert env is not None and ha_env is not None and hv_env is not None
                if st == 1:
                    o_np = env.obs[:, 0, :]
                    g_np = env.g_state[:, 0, :]
                    return (
                        torch.from_numpy(np.ascontiguousarray(o_np, dtype=np.float32)).to(device),
                        torch.from_numpy(np.ascontiguousarray(g_np, dtype=np.float32)).to(device),
                        ha_env[:, 0, :],
                        hv_env[:, 0, :],
                    )
                blue_o = env.obs[:, :p].reshape(n_envs * p, CORTEX_V4_OBS_DIM)
                blue_g = np.repeat(env.g_state[:, 0:1, :], p, axis=1).reshape(n_envs * p, GLOBAL_V4_DIM)
                blue_ha = ha_env[:, :p].reshape(n_envs * p, active_policy.hidden)
                blue_hv = hv_env[:, :p].reshape(n_envs * p, active_policy.val_hidden)
                if n_sp > 0:
                    red_o = env.obs[:n_sp, p:].reshape(n_sp * p, CORTEX_V4_OBS_DIM)
                    red_g = np.repeat(env.g_state[:n_sp, 1:2, :], p, axis=1).reshape(n_sp * p, GLOBAL_V4_DIM)
                    red_ha = ha_env[:n_sp, p:].reshape(n_sp * p, active_policy.hidden)
                    red_hv = hv_env[:n_sp, p:].reshape(n_sp * p, active_policy.val_hidden)
                    o_cat = np.concatenate([blue_o, red_o], axis=0)
                    g_cat = np.concatenate([blue_g, red_g], axis=0)
                    ha_cat = torch.cat([blue_ha, red_ha], dim=0)
                    hv_cat = torch.cat([blue_hv, red_hv], dim=0)
                else:
                    o_cat = blue_o
                    g_cat = blue_g
                    ha_cat = blue_ha
                    hv_cat = blue_hv
                return (
                    torch.from_numpy(np.ascontiguousarray(o_cat, dtype=np.float32)).to(device),
                    torch.from_numpy(np.ascontiguousarray(g_cat, dtype=np.float32)).to(device),
                    ha_cat,
                    hv_cat,
                )

            def _scatter_train_hidden(ha_next: torch.Tensor, hv_next: torch.Tensor) -> None:
                assert ha_env is not None and hv_env is not None
                if st == 1:
                    ha_env[:, 0, :] = ha_next
                    hv_env[:, 0, :] = hv_next
                    return
                nb = n_envs * p
                ha_env[:, :p, :] = ha_next[:nb].reshape(n_envs, p, active_policy.hidden)
                hv_env[:, :p, :] = hv_next[:nb].reshape(n_envs, p, active_policy.val_hidden)
                if n_sp > 0:
                    ha_env[:n_sp, p:, :] = ha_next[nb:].reshape(n_sp, p, active_policy.hidden)
                    hv_env[:n_sp, p:, :] = hv_next[nb:].reshape(n_sp, p, active_policy.val_hidden)

            # ---- Rollout Phase ----
            active_policy.eval()
            with torch.no_grad():
                for step in range(horizon):
                    o_tr, g_tr, ha_tr, hv_tr = _gather_train_inputs()
                    if step % seq_len == 0:
                        c_idx = step // seq_len
                        ha0_buf[c_idx] = ha_tr
                        hv0_buf[c_idx] = hv_tr

                    act_t, raw_t, lp_t, ha_next = active_policy.step_actor(
                        o_tr,
                        ha_tr,
                        deterministic=False,
                        min_log_std=DEFAULT_MIN_LOG_STD,
                        max_log_std=DEFAULT_MAX_LOG_STD,
                    )
                    val_t, hv_next = active_policy.step_critic(o_tr, g_tr, hv_tr)

                    buf_obs[step] = o_tr
                    buf_gstate[step] = g_tr
                    buf_raw[step] = raw_t
                    buf_lp[step] = lp_t
                    buf_val[step] = val_t

                    act_np = act_t.detach().cpu().numpy().astype(np.float32)
                    if st == 1:
                        acts_all[:, 0, :] = act_np
                    else:
                        nb = n_envs * p
                        acts_all[:, :p, :] = act_np[:nb].reshape(n_envs, p, CORTEX_V4_ACT_DIM)
                        if n_sp > 0:
                            acts_all[:n_sp, p:, :] = act_np[nb:].reshape(n_sp, p, CORTEX_V4_ACT_DIM)

                        if n_pfsp > 0 and ha_opp is not None:
                            o_opp_np = env.obs[n_sp : n_sp + n_pfsp, p:].reshape(
                                n_pfsp * p, CORTEX_V4_OBS_DIM
                            )
                            o_opp_t = torch.from_numpy(
                                np.ascontiguousarray(o_opp_np, dtype=np.float32)
                            ).to(device)
                            a_opp_t, _, _, ha_opp = frozen_opp.step_actor(
                                o_opp_t, ha_opp, deterministic=False
                            )
                            acts_all[n_sp : n_sp + n_pfsp, p:, :] = (
                                a_opp_t.detach().cpu().numpy().astype(np.float32).reshape(
                                    n_pfsp, p, CORTEX_V4_ACT_DIM
                                )
                            )

                        if n_bot > 0:
                            o_bot_np = env.obs[n_sp + n_pfsp :, p:].reshape(
                                n_bot * p, CORTEX_V4_OBS_DIM
                            )
                            bot = bot_1v1 if st == 2 else bot_2v2
                            a_bot = bot.act_batch(o_bot_np, slots=slots_bot)
                            acts_all[n_sp + n_pfsp :, p:, :] = a_bot.reshape(
                                n_bot, p, CORTEX_V4_ACT_DIM
                            )

                    _, _, rew, done, win, kickoff = env.step_v4(acts_all, shaping_w=cur_shaping_w)
                    ag_steps += b_train
                    _scatter_train_hidden(ha_next, hv_next)

                    # Store rewards, done (GAE cutoff), and reset_mask = done | kickoff (RNN/Aux)
                    reset_ev = (done > 0) | (kickoff > 0)
                    done_f = (done > 0).astype(np.float32)
                    rst_f = reset_ev.astype(np.float32)

                    if st == 1:
                        rew_tr = rew[:, 0]
                        done_tr = done_f
                        rst_tr = rst_f
                    else:
                        blue_r = rew[:, :p].reshape(n_envs * p)
                        blue_d = np.repeat(done_f, p)
                        blue_rst = np.repeat(rst_f, p)
                        if n_sp > 0:
                            red_r = rew[:n_sp, p:].reshape(n_sp * p)
                            red_d = np.repeat(done_f[:n_sp], p)
                            red_rst = np.repeat(rst_f[:n_sp], p)
                            rew_tr = np.concatenate([blue_r, red_r], axis=0)
                            done_tr = np.concatenate([blue_d, red_d], axis=0)
                            rst_tr = np.concatenate([blue_rst, red_rst], axis=0)
                        else:
                            rew_tr = blue_r
                            done_tr = blue_d
                            rst_tr = blue_rst

                    buf_rew[step] = torch.from_numpy(np.ascontiguousarray(rew_tr, dtype=np.float32)).to(device)
                    buf_done[step] = torch.from_numpy(np.ascontiguousarray(done_tr, dtype=np.float32)).to(device)
                    buf_reset[step] = torch.from_numpy(np.ascontiguousarray(rst_tr, dtype=np.float32)).to(device)

                    # CRITICAL: Read env.stats_v4() BEFORE calling env.reset_scenario()!
                    if bool((done > 0).any()):
                        st_snap = env.stats_v4()
                        for ei in range(n_envs):
                            if done[ei] > 0:
                                w_code = int(win[ei])
                                ep_stats_list.append(st_snap[ei].copy())
                                if st >= 2:
                                    is_pfsp_env = n_sp <= ei < (n_sp + n_pfsp)
                                    if w_code == 0:
                                        ep_w += 1
                                        if is_pfsp_env:
                                            pfsp_w += 1
                                    elif w_code == 1:
                                        ep_l += 1
                                        if is_pfsp_env:
                                            pfsp_l += 1
                                    else:
                                        ep_d += 1
                                        if is_pfsp_env:
                                            pfsp_d += 1
                                    # Record failure/draw seeds for Main into FailureReplayBuffer
                                    if role == ROLE_MAIN:
                                        dispatcher.record_episode_outcome(
                                            scenario_id=env_scenario_ids[ei],
                                            seed=env_seeds[ei],
                                            bot_ids=env_bot_ids[ei],
                                            score_b=float(st_snap[ei, 0]),
                                            score_r=float(st_snap[ei, 1]),
                                            win=w_code,
                                            opponent_id=opp_id if n_sp <= ei < n_sp + n_pfsp else None,
                                            wall_stuck_b=float(st_snap[ei, 8]),
                                        )
                                _reset_single_env(ei, st, allow_replay=(role == ROLE_MAIN and st >= 2))

                    # Zero ALL actor, critic, and frozen-opponent GRU states on BOTH done | kickoff!
                    if bool(reset_ev.any()):
                        reset_idx = torch.from_numpy(reset_ev).to(device=device)
                        ha_env[reset_idx] = 0.0
                        hv_env[reset_idx] = 0.0
                        if n_pfsp > 0 and ha_opp is not None:
                            opp_rst = reset_ev[n_sp : n_sp + n_pfsp]
                            if bool(opp_rst.any()):
                                ha_opp_view = ha_opp.view(n_pfsp, p, frozen_opp.hidden)
                                ha_opp_view[torch.from_numpy(opp_rst).to(device=device)] = 0.0

                # Bootstrap value for GAE (uses post-kickoff state & already-zeroed hv on kickoff)
                o_last, g_last, _, hv_last = _gather_train_inputs()
                next_val, _ = active_policy.step_critic(o_last, g_last, hv_last)

                # GAE: nt = 1.0 - done (bootstraps across mid-match kickoffs, cuts off on done!)
                buf_adv = torch.zeros_like(buf_rew)
                last_gae = torch.zeros((b_train,), device=device)
                gamma = float(args.gamma)
                lam = float(args.gae_lambda)
                for t in reversed(range(horizon)):
                    nt = 1.0 - buf_done[t]
                    nv_t = next_val if t == horizon - 1 else buf_val[t + 1]
                    delta = buf_rew[t] + gamma * nv_t * nt - buf_val[t]
                    last_gae = delta + gamma * lam * nt * last_gae
                    buf_adv[t] = last_gae
                buf_ret = buf_adv + buf_val

            # ---- PPO Update Phase (Actor & Critic trained from update 1!) ----
            eff_ent = cur_ent_coef if role == ROLE_MAIN else float(args.ent_coef)
            ppo_stats = ppo_update_v4(
                active_policy,
                active_opt,
                buf_obs,
                buf_gstate,
                buf_raw,
                buf_lp,
                buf_val,
                buf_ret,
                buf_adv,
                buf_reset,
                ha0_buf,
                hv0_buf,
                seq_len=seq_len,
                ppo_epochs=int(args.ppo_epochs),
                minibatches=int(args.minibatches),
                clip_eps=float(args.clip_eps),
                vf_coef=float(args.vf_coef),
                aux_coef=float(args.aux_coef),
                ent_coef=eff_ent,
                max_grad_norm=float(args.max_grad_norm),
            )
            last_ppo_stats = ppo_stats

            # Adaptive entropy controller (no crushing max_log_std clamp!)
            if role == ROLE_MAIN:
                mean_ent = ppo_stats["entropy"]
                target_low = 0.25 * CORTEX_V4_ACT_DIM
                target_high = 0.85 * CORTEX_V4_ACT_DIM
                if ent_boost_rem > 0:
                    ent_boost_rem -= 1
                else:
                    if mean_ent < target_low:
                        cur_ent_coef = min(0.015, cur_ent_coef * 1.10)
                    elif mean_ent > target_high:
                        cur_ent_coef = max(float(args.ent_floor), cur_ent_coef * 0.96)

            total_updates += 1
            stage_train_updates += 1
            if st == 3:
                stage3_updates += 1

            # Update PFSP EMA (strictly from PFSP envs!) & exploiter graduation
            if st >= 2 and n_pfsp > 0 and opp_id != "none" and (pfsp_w + pfsp_d + pfsp_l) > 0:
                league_scheduler.update_match_result(opp_id, pfsp_w, pfsp_d, pfsp_l, role=role)
            if st >= 2 and role in EXPLOITER_ROLES:
                graduated = league_scheduler.check_exploiter_graduation(role, ep_w, ep_d, ep_l)
                if graduated:
                    bd_exp = (
                        extract_behavioral_descriptor(np.stack(ep_stats_list, axis=0))
                        if ep_stats_list
                        else np.full((6,), 0.5, dtype=np.float64)
                    )
                    active_archive.add(
                        entry_id=f"{role}_u{total_updates}",
                        bd=bd_exp,
                        strict_wr=strict_win_rate(ep_w, ep_d, ep_l),
                        state_dict=_clone_cpu_state_dict(active_policy),
                        arch=active_policy.arch,
                        role=role,
                        generation=total_updates,
                    )

            # Periodic archive snapshot of Main (and seed immediately if archive is empty)
            snapshot_every = max(2, int(args.eval_every))
            if st >= 2 and role == ROLE_MAIN and (
                len(active_archive) == 0 or (total_updates % snapshot_every == 0)
            ):
                bd_main = (
                    extract_behavioral_descriptor(np.stack(ep_stats_list, axis=0))
                    if ep_stats_list
                    else np.full((6,), 0.5, dtype=np.float64)
                )
                active_archive.add(
                    entry_id=f"main_s{st}_u{total_updates}",
                    bd=bd_main,
                    strict_wr=strict_win_rate(ep_w, ep_d, ep_l),
                    state_dict=_clone_cpu_state_dict(policy),
                    arch=policy.arch,
                    role=ROLE_MAIN,
                    generation=total_updates,
                )

            # Periodic Evaluation, Promotion, Shaping Gate & Plateau Recovery
            is_last = run_upd == n_updates - 1
            should_eval = (
                (int(args.eval_every) > 0 and (total_updates % int(args.eval_every) == 0))
                or is_last
            )
            if should_eval:
                eval_res = _run_stage_eval(st)
                last_eval_metrics = eval_res
                eval_wr = float(eval_res.get("strict_wr", eval_res.get("goal_rate", 0.0)))
                eval_dr = float(eval_res.get("draw_rate", 0.0))
                eval_gd = float(eval_res.get("gd", 0.0))
                if st == 1:
                    last_s1_goal_rate = eval_wr
                elif st == 2:
                    last_s2_strict_wr = eval_wr

                if st == 3:
                    gpm = float(eval_res.get("goals_per_match", 0.0))
                    shaping_annealer.on_eval_gate(gpm, eval_dr)

                    # Best-checkpoint selection strictly by (strict_wr, gd) — ZERO draw credit!
                    if (eval_wr > best_strict_wr) or (
                        abs(eval_wr - best_strict_wr) < 1e-9 and eval_gd > best_gd
                    ):
                        best_strict_wr = eval_wr
                        best_gd = eval_gd
                        _save_best(eval_wr, eval_gd, eval_res)

                    # Plateau Shrink-and-Perturb plasticity recovery
                    p_res = plateau_detector.observe(
                        strict_wr=eval_wr,
                        entropy=ppo_stats["entropy"],
                        eval_step=total_updates,
                    )
                    if p_res["triggered"]:
                        shrink_and_perturb(
                            policy,
                            alpha=p_res["alpha"],
                            beta=p_res["beta"],
                            seed=int(args.seed) + total_updates,
                            include_critic=True,
                            include_log_std=False,
                        )
                        opt.state.clear()
                        cur_ent_coef = min(
                            0.05, max(cur_ent_coef * p_res["ent_boost_mult"], 0.015)
                        )
                        ent_boost_rem = int(p_res["ent_boost_updates"])

                # Stage promotion check (1 -> 2 -> 3)
                promoted = curriculum.update(eval_res)
                if promoted:
                    stage_train_updates = 0
                    new_st = curriculum.stage
                    if new_st == 2:
                        save_brain_v4_ckpt(
                            policy,
                            paths["stage1_ckpt"],
                            meta={"arch": policy.arch, "stage": 1, "eval": eval_res},
                        )
                        stage1_saved = True
                        archive_s2.add(
                            entry_id="stage1_striker_anchor",
                            bd=np.array([0.2, 0.2, 0.1, 0.2, 0.5, 0.2], dtype=np.float64),
                            strict_wr=eval_wr,
                            state_dict=_clone_cpu_state_dict(policy),
                            arch=policy.arch,
                            role=ROLE_MAIN,
                            is_anchor=True,
                            generation=total_updates,
                        )
                    elif new_st == 3:
                        stage2_base_sd = _clone_cpu_state_dict(policy)
                        save_brain_v4_ckpt(
                            policy,
                            paths["stage2_ckpt"],
                            meta={"arch": policy.arch, "stage": 2, "eval": eval_res},
                        )
                        archive_s3.add(
                            entry_id="stage2_base_anchor",
                            bd=np.array([0.4, 0.4, 0.2, 0.4, 0.6, 0.4], dtype=np.float64),
                            strict_wr=eval_wr,
                            state_dict=copy.deepcopy(stage2_base_sd),
                            arch=policy.arch,
                            role=ROLE_MAIN,
                            is_anchor=True,
                            generation=total_updates,
                        )

                # Write structured telemetry record with all 5 paradigm-shift indicators
                spread = active_archive.diversity_spread()
                ep_bd = (
                    extract_behavioral_descriptor(np.stack(ep_stats_list, axis=0)).tolist()
                    if ep_stats_list
                    else [0.0] * 6
                )
                elapsed = max(1e-6, time.time() - t_start)
                vs_sc = eval_res.get("vs_scripted_2v2", eval_res.get("vs_scripted_1v1", {}))
                vs_b2 = eval_res.get("baseline_v2", eval_res.get("vs_baseline_v2", {}))
                p_ind = eval_res.get("paradigm_indicators", {})

                metric_rec = {
                    "update": int(run_upd + 1),
                    "total_updates": int(total_updates),
                    "stage": int(st),
                    "role": role,
                    "ag_steps": int(ag_steps),
                    "fps": round(float(ag_steps) / elapsed, 2),
                    "elapsed_s": round(elapsed, 2),
                    "strict_wr": round(eval_wr, 6),
                    "draw_rate": round(eval_dr, 6),
                    "gd": round(eval_gd, 4),
                    "vs_scripted": float(vs_sc.get("strict_wr", 0.0)) if isinstance(vs_sc, dict) else 0.0,
                    "vs_baseline_v2": float(vs_b2.get("strict_wr", 0.0)) if isinstance(vs_b2, dict) else 0.0,
                    "baseline_v2_train_envs": 0,
                    "bd_6d": [round(float(x), 5) for x in ep_bd],
                    "archive_size": len(active_archive),
                    "archive_mean_nn_dist": round(float(spread["mean_nn_dist"]), 6),
                    "wall_stuck_pct": float(eval_res.get("wall_stuck_pct", 0.0)),
                    "limp_pct": float(eval_res.get("limp_pct", 0.0)),
                    "shots_on_target": float(
                        p_ind.get("shooting_efficiency", {}).get(
                            "shots_on_target", eval_res.get("shots_on_target", 0.0)
                        )
                    ),
                    "pass_chains": float(p_ind.get("passing_rate", 0.0)),
                    "role_differentiation": float(p_ind.get("role_differentiation", 0.0)),
                    "team_spacing": float(p_ind.get("team_spacing", 0.0)),
                    "orb_adv_pct": float(p_ind.get("fuel_and_control", {}).get("orb_adv_pct", 0.0)),
                    "paradigm_indicators": p_ind,
                    "shaping_w": round(float(cur_shaping_w), 6),
                    "entropy": round(float(ppo_stats["entropy"]), 6),
                    "kl": round(float(ppo_stats["kl"]), 6),
                    "pg_loss": round(float(ppo_stats["pg_loss"]), 6),
                    "vf_loss": round(float(ppo_stats["vf_loss"]), 6),
                    "aux_loss": round(float(ppo_stats["aux_loss"]), 6),
                    "grad_norm": round(float(ppo_stats["grad_norm"]), 6),
                    "popart_mu": round(float(ppo_stats["popart_mu"]), 6),
                    "popart_sigma": round(float(ppo_stats["popart_sigma"]), 6),
                    "plateau_triggers": int(plateau_detector.triggers_count),
                    "light_corr": {
                        "light_std": float(eval_res.get("light_std", 0.0)),
                        "light_fuel": float(eval_res.get("light_fuel", 0.0)),
                        "light_orb_dist": float(eval_res.get("light_orb_dist", 0.0)),
                        "light_score_urgency": float(eval_res.get("light_score_urgency", 0.0)),
                        "light_teammate_dist": float(eval_res.get("light_teammate_dist", 0.0)),
                    },
                }
                _append_metric_line(metric_rec)

            # Periodic checkpoint + compact _r4 JSON save
            if int(args.save_every) > 0 and (total_updates % int(args.save_every) == 0):
                _save_latest()

        # Guaranteed end-of-run .pt + compact _r4 .json write even for --updates 1..2
        _save_latest()
    finally:
        if env is not None:
            env.close()

    return {
        "arch": policy.arch,
        "stage": curriculum.stage,
        "total_updates": int(total_updates),
        "stage3_updates": int(stage3_updates),
        "ag_steps": int(ag_steps),
        "ckpt": paths["ckpt"],
        "out_json": paths["out_json"],
        "best_ckpt": paths["best_ckpt"],
        "best_json": paths["best_json"],
        "metrics_jsonl": paths["metrics_jsonl"],
        "last_shaping_w": float(last_shaping_w),
        "last_ppo": last_ppo_stats,
        "last_eval": last_eval_metrics,
        "baseline_v2_train_envs": 0,
    }


def main(argv: list[str] | None = None) -> int:
    args, explicit = parse_args(argv)
    summary = train(args, explicit_flags=explicit)
    print(
        json.dumps(
            {
                "arch": summary["arch"],
                "stage": summary["stage"],
                "total_updates": summary["total_updates"],
                "ag_steps": summary["ag_steps"],
                "ckpt": summary["ckpt"],
                "out_json": summary["out_json"],
                "metrics_jsonl": summary["metrics_jsonl"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
