"""4-Pillar Anti-Local-Maxima League & Universal Strict-Win Math (F18 & F19).

Implements:
  - F18: Universal strict win rate (`strict_win_rate`, ZERO draw credit),
    negative-sum Draws-as-Loss payoff (`payoff_entry`, `compute_payoff_matrix`,
    `payoff_summary`), and multi-objective `selection_score`.
  - F19 Pillar 1: Strict-Win PFSP (`pfsp_probabilities`) & Alternating Main /
    Main Exploiter / League Exploiter scheduling (`LeagueScheduler`, with exact
    `shaping_w == 0.0` enforced on all exploiter roles).
  - F19 Pillar 2: Metric-gated shaping annealing strictly to `0.0` by 40% of
    Stage 3 (`compute_shaping_weight`, `ShapingAnnealer`).
  - F19 Pillar 3: 6D Behavioral Descriptor extraction (`extract_behavioral_descriptor`),
    diversity-preserving nearest-neighbor archive (`BehavioralArchive(k_max=24)`),
    plateau detection (`PlateauDetector`), and PopArt-safe `shrink_and_perturb`.
  - F19 Pillar 4: 25% tactical scenario sampling (`sample_scenario_id`,
    `ScenarioDispatcher`) and prioritized `FailureReplayBuffer`.
"""
from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass, field
import math
import os
import random
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

_RL_DIR = os.path.dirname(os.path.abspath(__file__))

if __package__:
    from .team_env import STATS_V4_NAMES
else:
    from team_env import STATS_V4_NAMES

# ---------------------------------------------------------------------------
# Public Constants
# ---------------------------------------------------------------------------
BD_DIM = 6
BD_NAMES = ("spacing", "role_asym", "pass_rate", "flank_var", "fuel_mgmt", "physicality")

ROLE_MAIN = "main"
ROLE_MAIN_EXPLOITER = "main_exploiter"
ROLE_LEAGUE_EXPLOITER = "league_exploiter"
VALID_ROLES = (ROLE_MAIN, ROLE_MAIN_EXPLOITER, ROLE_LEAGUE_EXPLOITER)
EXPLOITER_ROLES = (ROLE_MAIN_EXPLOITER, ROLE_LEAGUE_EXPLOITER)

SCENARIO_STANDARD = 0
TACTICAL_SCENARIO_IDS = (1, 2, 3, 4, 5, 6)

__all__ = [
    "BD_DIM",
    "BD_NAMES",
    "ROLE_MAIN",
    "ROLE_MAIN_EXPLOITER",
    "ROLE_LEAGUE_EXPLOITER",
    "VALID_ROLES",
    "EXPLOITER_ROLES",
    "SCENARIO_STANDARD",
    "TACTICAL_SCENARIO_IDS",
    # F18
    "strict_win_rate",
    "payoff_entry",
    "selection_score",
    "compute_payoff_matrix",
    "payoff_summary",
    # F19 Pillar 1
    "pfsp_probabilities",
    "LeagueScheduler",
    # F19 Pillar 2
    "compute_shaping_weight",
    "ShapingAnnealer",
    # F19 Pillar 3
    "extract_behavioral_descriptor",
    "ArchiveEntry",
    "BehavioralArchive",
    "PlateauDetector",
    "shrink_and_perturb",
    # F19 Pillar 4
    "FailureReplayBuffer",
    "sample_scenario_id",
    "ScenarioDispatcher",
]


# ---------------------------------------------------------------------------
# RNG Compatibility Helpers
# ---------------------------------------------------------------------------
def _rand_float(rng: Any = None) -> float:
    """Draw a uniform float in [0.0, 1.0) from any supported RNG or None."""
    if rng is None:
        return float(np.random.random())
    if isinstance(rng, np.random.Generator):
        return float(rng.random())
    if isinstance(rng, np.random.RandomState):
        return float(rng.rand())
    if isinstance(rng, random.Random):
        return float(rng.random())
    if isinstance(rng, (int, np.integer)):
        return float(np.random.default_rng(int(rng)).random())
    if hasattr(rng, "random"):
        return float(rng.random())
    raise TypeError(f"Unsupported rng type: {type(rng)!r}")


def _rand_int(high: int, rng: Any = None) -> int:
    """Draw an integer in [0, high) from any supported RNG or None."""
    h = int(high)
    if h <= 1:
        return 0
    if rng is None:
        return int(np.random.randint(0, h))
    if isinstance(rng, np.random.Generator):
        return int(rng.integers(0, h))
    if isinstance(rng, np.random.RandomState):
        return int(rng.randint(0, h))
    if isinstance(rng, random.Random):
        return int(rng.randrange(h))
    if isinstance(rng, (int, np.integer)):
        return int(np.random.default_rng(int(rng)).integers(0, h))
    if hasattr(rng, "integers"):
        return int(rng.integers(0, h))
    if hasattr(rng, "randint"):
        return int(rng.randint(0, h - 1))
    raise TypeError(f"Unsupported rng type: {type(rng)!r}")


def _weighted_choice_index(probs: np.ndarray, rng: Any = None) -> int:
    """Sample a single index from normalized probability vector `probs`."""
    n = int(probs.size)
    if n <= 1:
        return 0
    u = _rand_float(rng)
    cdf = np.cumsum(probs)
    idx = int(np.searchsorted(cdf, u, side="right"))
    return min(idx, n - 1)


def _import_make_brain_v4():
    """Dual-path lazy import of `make_brain_v4` without mutating caller env unexpectedly."""
    try:
        from brains_v4 import make_brain_v4

        return make_brain_v4
    except ImportError:
        if _RL_DIR not in sys.path:
            sys.path.insert(0, _RL_DIR)
        from brains_v4 import make_brain_v4

        return make_brain_v4


# ---------------------------------------------------------------------------
# F18 — Universal Strict Win Rate & Negative-Sum Payoff Matrix
# ---------------------------------------------------------------------------
def strict_win_rate(wins: float, draws: float, losses: float) -> float:
    """Strict win rate `wins / (wins + draws + losses)` with ZERO draw credit."""
    w, d, l = float(wins), float(draws), float(losses)
    if not (math.isfinite(w) and math.isfinite(d) and math.isfinite(l)):
        raise ValueError(
            f"strict_win_rate requires finite counts, got ({wins!r}, {draws!r}, {losses!r})"
        )
    w = max(0.0, w)
    d = max(0.0, d)
    l = max(0.0, l)
    total = w + d + l
    if total <= 0.0:
        return 0.0
    return float(min(1.0, max(0.0, w / total)))


def payoff_entry(strict_wr: float) -> float:
    """Negative-sum Draws-as-Loss payoff entry `M[i, j] = 2 * strict_wr - 1`."""
    w = float(strict_wr)
    if not math.isfinite(w):
        raise ValueError(f"strict_wr must be finite, got {strict_wr!r}")
    w = min(1.0, max(0.0, w))
    return float(2.0 * w - 1.0)


def selection_score(mean_strict_wr: float, min_strict_wr: float, mean_gd: float) -> float:
    """Strict-win-dominated league selection score: `100*mean_wr + 15*min_wr + 4*mean_gd`."""
    m_wr = float(mean_strict_wr)
    min_wr = float(min_strict_wr)
    gd = float(mean_gd)
    if not (math.isfinite(m_wr) and math.isfinite(min_wr) and math.isfinite(gd)):
        raise ValueError("selection_score inputs must be finite")
    return float(100.0 * m_wr + 15.0 * min_wr + 4.0 * gd)


def _extract_strict_wr(val: Any) -> float:
    if isinstance(val, (int, float, np.floating, np.integer)):
        return float(val)
    if isinstance(val, Mapping):
        if "strict_wr" in val:
            return float(val["strict_wr"])
        if "w_d_l" in val:
            w, d, l = val["w_d_l"]
            return strict_win_rate(w, d, l)
        if "wins" in val and "draws" in val and "losses" in val:
            return strict_win_rate(val["wins"], val["draws"], val["losses"])
        raise ValueError(f"Unsupported pairwise result mapping keys: {list(val.keys())}")
    if isinstance(val, (tuple, list, np.ndarray)) and len(val) == 3:
        return strict_win_rate(val[0], val[1], val[2])
    raise TypeError(f"Unsupported pairwise result value: {val!r}")


def compute_payoff_matrix(
    results: Mapping[tuple[str, str], Any] | np.ndarray | Sequence[Sequence[float]],
    agent_ids: Sequence[str] | None = None,
    missing_fill: float = float("nan"),
) -> tuple[list[str], np.ndarray]:
    """Compute negative-sum Draws-as-Loss payoff matrix `M[i, j] = 2 * strict_wr - 1`.

    Supports either:
      1. A 2D `(N, N)` matrix of strict win rates, OR
      2. A pairwise dict `{(id_a, id_b): strict_wr | (w, d, l) | result_dict}`.
    """
    if isinstance(results, Mapping):
        if agent_ids is None:
            id_set: set[str] = set()
            for a, b in results.keys():
                id_set.add(str(a))
                id_set.add(str(b))
            ids = sorted(id_set)
        else:
            ids = [str(x) for x in agent_ids]
        idx_map = {aid: i for i, aid in enumerate(ids)}
        n = len(ids)
        mat = np.full((n, n), float(missing_fill), dtype=np.float64)
        for (a, b), val in results.items():
            sa, sb = str(a), str(b)
            if sa in idx_map and sb in idx_map:
                mat[idx_map[sa], idx_map[sb]] = payoff_entry(_extract_strict_wr(val))
        return ids, mat

    arr = np.asarray(results, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Expected square 2D win-rate matrix, got shape {arr.shape}")
    n = int(arr.shape[0])
    ids = [str(x) for x in agent_ids] if agent_ids is not None else [str(i) for i in range(n)]
    if len(ids) != n:
        raise ValueError(f"agent_ids length ({len(ids)}) != matrix dimension ({n})")
    mat = np.full((n, n), float(missing_fill), dtype=np.float64)
    finite_mask = np.isfinite(arr)
    mat[finite_mask] = 2.0 * np.clip(arr[finite_mask], 0.0, 1.0) - 1.0
    return ids, mat


def payoff_summary(agent_ids: Sequence[str], matrix: np.ndarray) -> dict[str, Any]:
    """Summarize per-agent mean/min payoff and off-diagonal pair sums `M[i,j] + M[j,i]`."""
    m = np.asarray(matrix, dtype=np.float64)
    ids = [str(x) for x in agent_ids]
    n = len(ids)
    per_agent: dict[str, dict[str, float]] = {}
    for i, aid in enumerate(ids):
        row = m[i]
        valid = row[np.isfinite(row)]
        if valid.size == 0:
            per_agent[aid] = {"mean_payoff": 0.0, "min_payoff": 0.0}
        else:
            per_agent[aid] = {
                "mean_payoff": float(valid.mean()),
                "min_payoff": float(valid.min()),
            }

    pair_sums: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            if math.isfinite(float(m[i, j])) and math.isfinite(float(m[j, i])):
                pair_sums.append(float(m[i, j] + m[j, i]))

    return {
        "agents": per_agent,
        "mean_pair_sum": float(np.mean(pair_sums)) if pair_sums else 0.0,
        "observed_pairs": len(pair_sums),
    }


# ---------------------------------------------------------------------------
# F19 Pillar 1 — Strict-Win PFSP & Alternating Exploiters
# ---------------------------------------------------------------------------
def pfsp_probabilities(
    win_rates: Sequence[float] | np.ndarray | Mapping[Any, float],
    p: float = 2.0,
    eps: float = 0.02,
) -> np.ndarray:
    """Prioritized Fictitious Self-Play probabilities proportional to `(1 - strict_wr)^p + eps`.

    Under strict win rate, a 100%-draw opponent has `strict_wr == 0.0` and receives
    maximum sampling weight `1.0 + eps`.
    """
    if isinstance(win_rates, Mapping):
        vals = list(win_rates.values())
    else:
        vals = win_rates
    arr = np.asarray(vals, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return np.empty((0,), dtype=np.float64)
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("pfsp_probabilities requires finite win rates")
    p_f = float(p)
    eps_f = float(eps)
    if p_f < 0.0 or eps_f < 0.0 or not (math.isfinite(p_f) and math.isfinite(eps_f)):
        raise ValueError(f"p and eps must be finite non-negative, got p={p!r}, eps={eps!r}")
    w = np.clip(arr, 0.0, 1.0)
    raw = np.power(1.0 - w, p_f) + eps_f
    total = float(raw.sum())
    if total <= 0.0 or not math.isfinite(total):
        return np.full(arr.shape, 1.0 / arr.size, dtype=np.float64)
    return raw / total


# ---------------------------------------------------------------------------
# F19 Pillar 2 — Metric-Gated Shaping Annealing Strictly to 0.0
# ---------------------------------------------------------------------------
def compute_shaping_weight(
    stage3_frac: float,
    start_w: float = 0.25,
    zero_at_frac: float = 0.40,
) -> float:
    """Stage-3 shaping upper-bound envelope: `0.25` at `0.0`, exact `0.0` for `>= 0.40`."""
    f = float(stage3_frac)
    if not math.isfinite(f):
        raise ValueError(f"stage3_frac must be finite, got {stage3_frac!r}")
    sw_raw = float(start_w)
    if not math.isfinite(sw_raw):
        raise ValueError(f"start_w must be finite, got {start_w!r}")
    zf = float(zero_at_frac)
    if not math.isfinite(zf):
        raise ValueError(f"zero_at_frac must be finite, got {zero_at_frac!r}")
    sw0 = max(0.0, sw_raw)
    if zf <= 0.0 or f >= zf:
        return 0.0
    if f <= 0.0:
        return sw0
    return float(sw0 * (1.0 - f / zf))


class ShapingAnnealer:
    """Cross-stage shaping schedule with Stage-3 metric gate + exact `0.0` ceiling.

    - Stage 1: linear `1.00 -> 0.25`
    - Stage 2: linear `0.40 -> 0.05`
    - Stage 3 (`main`): starts at `0.25`, steps `-0.05` each eval passing
      `goals_per_match >= 1.4 and draw_rate <= 0.30`, hard-capped by
      `compute_shaping_weight(stage3_frac)` so it hits exact `0.0` by `>= 0.40`.
    - Exploiters (`main_exploiter`, `league_exploiter`): exact `0.0` unconditionally.
    """

    def __init__(
        self,
        stage1_range: tuple[float, float] = (1.00, 0.25),
        stage2_range: tuple[float, float] = (0.40, 0.05),
        stage3_start: float = 0.25,
        stage3_zero_frac: float = 0.40,
        stage3_step: float = 0.05,
        gate_min_goals: float = 1.4,
        gate_max_draw_rate: float = 0.30,
    ) -> None:
        self.stage1_range = (float(stage1_range[0]), float(stage1_range[1]))
        self.stage2_range = (float(stage2_range[0]), float(stage2_range[1]))
        self.stage3_start = max(0.0, float(stage3_start))
        self.stage3_zero_frac = float(stage3_zero_frac)
        self.stage3_step = max(0.0, float(stage3_step))
        self.gate_min_goals = float(gate_min_goals)
        self.gate_max_draw_rate = float(gate_max_draw_rate)
        self.stage3_metric_w = float(self.stage3_start)
        self.gate_passes = 0

    def on_eval_gate(self, goals_per_match: float, draw_rate: float) -> float:
        """Advance Stage-3 metric-gated shaping weight if scoring/draw criteria pass."""
        gpm = float(goals_per_match)
        dr = float(draw_rate)
        if math.isfinite(gpm) and math.isfinite(dr):
            if gpm >= self.gate_min_goals and dr <= self.gate_max_draw_rate:
                self.gate_passes += 1
                self.stage3_metric_w = max(0.0, round(self.stage3_metric_w - self.stage3_step, 10))
        return float(self.stage3_metric_w)

    def weight(self, stage: int, stage_frac: float, role: str = ROLE_MAIN) -> float:
        """Compute active `shaping_w` for `(stage, stage_frac, role)`."""
        if role in EXPLOITER_ROLES:
            return 0.0
        s = int(stage)
        f = float(stage_frac)
        if not math.isfinite(f):
            raise ValueError(f"stage_frac must be finite, got {stage_frac!r}")
        f_clamped = min(1.0, max(0.0, f))
        if s <= 1:
            s0, s1 = self.stage1_range
            return float(s0 + (s1 - s0) * f_clamped)
        if s == 2:
            s0, s1 = self.stage2_range
            return float(s0 + (s1 - s0) * f_clamped)
        cap = compute_shaping_weight(
            f,
            start_w=self.stage3_start,
            zero_at_frac=self.stage3_zero_frac,
        )
        return float(min(self.stage3_metric_w, cap))

    def state_dict(self) -> dict[str, Any]:
        return {
            "stage1_range": list(self.stage1_range),
            "stage2_range": list(self.stage2_range),
            "stage3_start": self.stage3_start,
            "stage3_zero_frac": self.stage3_zero_frac,
            "stage3_step": self.stage3_step,
            "gate_min_goals": self.gate_min_goals,
            "gate_max_draw_rate": self.gate_max_draw_rate,
            "stage3_metric_w": self.stage3_metric_w,
            "gate_passes": self.gate_passes,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.stage3_metric_w = float(state.get("stage3_metric_w", self.stage3_start))
        self.gate_passes = int(state.get("gate_passes", 0))


class LeagueScheduler:
    """Alternating Main / Main Exploiter / League Exploiter scheduler with strict-win PFSP."""

    def __init__(
        self,
        seed: int = 42,
        main_updates: int = 3,
        main_exploiter_updates: int = 1,
        league_exploiter_updates: int = 1,
        exploiter_grad_wr: float = 0.65,
        exploiter_max_updates: int = 12,
        main_selfplay_frac: float = 0.35,
        pfsp_p: float = 2.0,
        pfsp_eps: float = 0.02,
        ema_alpha: float = 0.20,
        new_opp_init_wr: float = 0.25,
        shaping_annealer: ShapingAnnealer | None = None,
        stage3_total_updates: int = 100,
    ) -> None:
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.main_updates = max(1, int(main_updates))
        self.main_exploiter_updates = max(0, int(main_exploiter_updates))
        self.league_exploiter_updates = max(0, int(league_exploiter_updates))
        self.exploiter_grad_wr = float(exploiter_grad_wr)
        self.exploiter_max_updates = max(1, int(exploiter_max_updates))
        self.main_selfplay_frac = min(1.0, max(0.0, float(main_selfplay_frac)))
        self.pfsp_p = float(pfsp_p)
        self.pfsp_eps = float(pfsp_eps)
        self.ema_alpha = min(1.0, max(0.01, float(ema_alpha)))
        self.new_opp_init_wr = min(1.0, max(0.0, float(new_opp_init_wr)))
        self.shaping_annealer = shaping_annealer
        self.stage3_total_updates = max(1, int(stage3_total_updates))

        self._step_count = 0
        self._pending_reset: dict[str, bool] = {
            ROLE_MAIN_EXPLOITER: True,
            ROLE_LEAGUE_EXPLOITER: True,
        }
        self._exploiter_age: dict[str, int] = {
            ROLE_MAIN_EXPLOITER: 0,
            ROLE_LEAGUE_EXPLOITER: 0,
        }
        self._opp_stats: dict[str, dict[str, float]] = {}

    def _opp_key(self, opponent_id: str, role: str) -> str:
        return f"{role}::{opponent_id}"

    def next_role(
        self,
        update_idx: int | None = None,
        stage3_frac: float | None = None,
    ) -> dict[str, Any]:
        """Return active role, opponent mode, and exact `shaping_w` for this update."""
        if update_idx is None:
            u = self._step_count
            self._step_count += 1
        else:
            u = int(update_idx)
            if u < 0:
                raise ValueError(f"update_idx must be >= 0, got {update_idx}")
            self._step_count = max(self._step_count, u + 1)

        cycle_len = (
            self.main_updates + self.main_exploiter_updates + self.league_exploiter_updates
        )
        pos = u % cycle_len
        cycle_idx = u // cycle_len

        if pos < self.main_updates:
            role = ROLE_MAIN
            opponent_mode = "pfsp_and_selfplay"
            selfplay_frac = self.main_selfplay_frac
        elif pos < self.main_updates + self.main_exploiter_updates:
            role = ROLE_MAIN_EXPLOITER
            opponent_mode = "frozen_main"
            selfplay_frac = 0.0
        else:
            role = ROLE_LEAGUE_EXPLOITER
            opponent_mode = "pfsp_archive"
            selfplay_frac = 0.0

        reset_exploiter = False
        age = 0
        if role in EXPLOITER_ROLES:
            shaping_w = 0.0
            if self._pending_reset.get(role, True):
                reset_exploiter = True
                self._pending_reset[role] = False
                self._exploiter_age[role] = 1
            else:
                self._exploiter_age[role] = self._exploiter_age.get(role, 0) + 1
            age = self._exploiter_age[role]
            if age >= self.exploiter_max_updates:
                self._pending_reset[role] = True
        else:
            f = (
                float(stage3_frac)
                if stage3_frac is not None
                else min(1.0, float(u) / float(self.stage3_total_updates))
            )
            if self.shaping_annealer is not None:
                shaping_w = self.shaping_annealer.weight(stage=3, stage_frac=f, role=ROLE_MAIN)
            else:
                shaping_w = compute_shaping_weight(f)

        return {
            "role": role,
            "shaping_w": float(shaping_w),
            "opponent_mode": opponent_mode,
            "selfplay_frac": float(selfplay_frac),
            "reset_exploiter": bool(reset_exploiter),
            "update_idx": int(u),
            "cycle_idx": int(cycle_idx),
            "exploiter_age": int(age),
        }

    def update_match_result(
        self,
        opponent_id: str,
        wins: int,
        draws: int,
        losses: int,
        role: str = ROLE_MAIN,
    ) -> float:
        """Update strict-win-rate EMA for `(role, opponent_id)` (draws count as 0.0 wins)."""
        w_f = float(wins)
        d_f = float(draws)
        l_f = float(losses)
        if not (math.isfinite(w_f) and math.isfinite(d_f) and math.isfinite(l_f)):
            raise ValueError(f"Match counts must be finite, got {(wins, draws, losses)!r}")
        w_pos = max(0.0, w_f)
        d_pos = max(0.0, d_f)
        l_pos = max(0.0, l_f)
        total = w_pos + d_pos + l_pos
        if total <= 0.0:
            return self.get_opponent_wr(opponent_id, role=role)
        wr = strict_win_rate(wins, draws, losses)
        key = self._opp_key(str(opponent_id), str(role))
        rec = self._opp_stats.get(key)
        if rec is None:
            ema = wr
            rec = {
                "ema": float(ema),
                "wins": w_pos,
                "draws": d_pos,
                "losses": l_pos,
                "games": total,
            }
            self._opp_stats[key] = rec
        else:
            ema = (1.0 - self.ema_alpha) * rec["ema"] + self.ema_alpha * wr
            rec["ema"] = float(ema)
            rec["wins"] += w_pos
            rec["draws"] += d_pos
            rec["losses"] += l_pos
            rec["games"] += total
        return float(rec["ema"])

    def get_opponent_wr(self, opponent_id: str, role: str = ROLE_MAIN) -> float:
        """Return tracked strict-WR EMA for `opponent_id`, defaulting to `new_opp_init_wr`."""
        rec = self._opp_stats.get(self._opp_key(str(opponent_id), str(role)))
        if rec is None:
            return float(self.new_opp_init_wr)
        return float(rec["ema"])

    def sample_opponent(
        self,
        archive: "BehavioralArchive",
        role: str = ROLE_MAIN,
        rng: Any = None,
    ) -> tuple["ArchiveEntry | None", np.ndarray]:
        """Sample an opponent from `archive` using strict-win PFSP probabilities."""
        entries = archive.entries
        if not entries:
            return None, np.empty((0,), dtype=np.float64)
        wrs = [self.get_opponent_wr(e.entry_id, role=role) for e in entries]
        probs = pfsp_probabilities(wrs, p=self.pfsp_p, eps=self.pfsp_eps)
        r = self.rng if rng is None else rng
        idx = _weighted_choice_index(probs, rng=r)
        return entries[idx], probs

    def check_exploiter_graduation(
        self,
        role: str,
        wins: int,
        draws: int,
        losses: int,
    ) -> bool:
        """Graduate exploiter when strict WR >= threshold or max age reached."""
        total = max(0, int(wins)) + max(0, int(draws)) + max(0, int(losses))
        wr = strict_win_rate(wins, draws, losses)
        age = self._exploiter_age.get(role, 0)
        graduated = (total > 0 and wr >= self.exploiter_grad_wr) or (
            age >= self.exploiter_max_updates
        )
        if graduated and role in EXPLOITER_ROLES:
            self._pending_reset[role] = True
        return bool(graduated)

    def state_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "rng_state": self.rng.bit_generator.state,
            "step_count": self._step_count,
            "pending_reset": dict(self._pending_reset),
            "exploiter_age": dict(self._exploiter_age),
            "opp_stats": {k: dict(v) for k, v in self._opp_stats.items()},
            "stage3_total_updates": self.stage3_total_updates,
            "shaping_annealer": (
                self.shaping_annealer.state_dict() if self.shaping_annealer is not None else None
            ),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if "rng_state" in state and state["rng_state"] is not None:
            self.rng.bit_generator.state = copy.deepcopy(state["rng_state"])
        self._step_count = int(state.get("step_count", 0))
        if "pending_reset" in state:
            self._pending_reset = {str(k): bool(v) for k, v in state["pending_reset"].items()}
        if "exploiter_age" in state:
            self._exploiter_age = {str(k): int(v) for k, v in state["exploiter_age"].items()}
        if "opp_stats" in state:
            self._opp_stats = {
                str(k): {str(sk): float(sv) for sk, sv in v.items()}
                for k, v in state["opp_stats"].items()
            }
        if "stage3_total_updates" in state:
            self.stage3_total_updates = max(1, int(state["stage3_total_updates"]))
        if self.shaping_annealer is not None and state.get("shaping_annealer") is not None:
            self.shaping_annealer.load_state_dict(state["shaping_annealer"])


# ---------------------------------------------------------------------------
# F19 Pillar 3 — 6D Behavioral Descriptor, Diversity Archive, Plateau & S&P
# ---------------------------------------------------------------------------
def extract_behavioral_descriptor(
    stats_v4: np.ndarray | Sequence[float] | Mapping[str, float],
    rollout_telemetry: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Extract normalized 6D behavioral descriptor in `[0.0, 1.0]^6` from `tvec_stats_v4`.

    Dimensions (`BD_NAMES`):
      0. `spacing`     — mean teammate separation (`mean_spacing_b / 500`)
      1. `role_asym`   — mean longitudinal role depth spread (`role_depth_diff_b / 400`)
      2. `pass_rate`   — pass chains relative to ball touches
      3. `flank_var`   — lateral spread / flank utilization
      4. `fuel_mgmt`   — composite fuel reserve, non-limp uptime, pad collection
      5. `physicality` — opponent contact rate & physical-vs-ball touch ratio
    """
    if isinstance(stats_v4, Mapping):
        vec = np.array([float(stats_v4.get(name, 0.0)) for name in STATS_V4_NAMES], dtype=np.float64)
    else:
        arr = np.asarray(stats_v4, dtype=np.float64)
        if arr.ndim == 2:
            if arr.shape[0] == 0:
                vec = np.zeros((16,), dtype=np.float64)
            else:
                clean = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                vec = clean.mean(axis=0)
        else:
            vec = arr.reshape(-1)
        if vec.size < 16:
            padded = np.zeros((16,), dtype=np.float64)
            padded[: vec.size] = vec
            vec = padded

    vec = np.nan_to_num(vec[:16], nan=0.0, posinf=0.0, neginf=0.0)
    fuel_pickups = max(0.0, float(vec[2]))
    limp_frac = min(1.0, max(0.0, float(vec[3])))
    orb_hits = max(0.0, float(vec[5]))
    opp_hits = max(0.0, float(vec[6]))
    mean_fuel = min(1.0, max(0.0, float(vec[7])))
    mean_spacing_b = max(0.0, float(vec[12]))
    role_depth_diff_b = max(0.0, float(vec[13]))
    pass_chains_b = max(0.0, float(vec[14]))

    telem = rollout_telemetry or {}

    spacing = float(np.clip(mean_spacing_b / 500.0, 0.0, 1.0))
    role_asym = float(np.clip(role_depth_diff_b / 400.0, 0.0, 1.0))

    if "pass_rate" in telem and math.isfinite(float(telem["pass_rate"])):
        pass_rate = float(np.clip(float(telem["pass_rate"]), 0.0, 1.0))
    else:
        pass_rate = float(np.clip(pass_chains_b / max(4.0, 0.35 * orb_hits), 0.0, 1.0))

    if "flank_var" in telem and math.isfinite(float(telem["flank_var"])):
        flank_var = float(np.clip(float(telem["flank_var"]), 0.0, 1.0))
    elif "y_std" in telem and math.isfinite(float(telem["y_std"])):
        flank_var = float(np.clip(float(telem["y_std"]) / 0.70, 0.0, 1.0))
    else:
        lat_px = math.sqrt(max(0.0, mean_spacing_b * mean_spacing_b - role_depth_diff_b * role_depth_diff_b))
        flank_var = float(np.clip(lat_px / 360.0, 0.0, 1.0))

    fuel_mgmt = float(
        np.clip(
            0.50 * mean_fuel + 0.30 * (1.0 - limp_frac) + 0.20 * min(1.0, fuel_pickups / 10.0),
            0.0,
            1.0,
        )
    )
    physicality = float(
        np.clip(
            0.50 * min(1.0, opp_hits / 25.0) + 0.50 * (opp_hits / max(1.0, opp_hits + orb_hits)),
            0.0,
            1.0,
        )
    )

    return np.array(
        [spacing, role_asym, pass_rate, flank_var, fuel_mgmt, physicality],
        dtype=np.float64,
    )


@dataclass
class ArchiveEntry:
    """Single frozen opponent snapshot stored in `BehavioralArchive`."""

    entry_id: str
    bd: np.ndarray
    strict_wr: float = 0.0
    ckpt_path: str | None = None
    state_dict: dict[str, Any] | None = None
    arch: str = "attn_v4"
    role: str = ROLE_MAIN
    is_anchor: bool = False
    generation: int = 0
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        arr = np.asarray(self.bd, dtype=np.float64).reshape(-1)
        if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"ArchiveEntry bd must be non-empty finite vector, got {self.bd!r}")
        self.bd = np.clip(arr, 0.0, 1.0)
        self.entry_id = str(self.entry_id)
        swr = float(self.strict_wr)
        if not math.isfinite(swr):
            raise ValueError(f"ArchiveEntry strict_wr must be finite, got {self.strict_wr!r}")
        self.strict_wr = float(min(1.0, max(0.0, swr)))
        self.is_anchor = bool(self.is_anchor)
        self.generation = int(self.generation)

    @property
    def id(self) -> str:
        return self.entry_id

    def __getitem__(self, key: str) -> Any:
        if key == "id":
            return self.entry_id
        if hasattr(self, key):
            return getattr(self, key)
        return self.meta[key]

    def get(self, key: str, default: Any = None) -> Any:
        if key == "id":
            return self.entry_id
        if hasattr(self, key):
            return getattr(self, key)
        return self.meta.get(key, default)


class BehavioralArchive:
    """Diversity-preserving behavioral archive (`K_max = 24`) with nearest-neighbor eviction.

    Unlike FIFO queues that collapse into cyclic forgetting, overflow eviction
    protects anchors (`is_anchor=True`) and top strict-WR champions, then removes
    the evictable member with the smallest nearest-neighbor Euclidean distance in
    6D behavioral descriptor space (tie-breaking by weaker `strict_wr`, then older
    `generation`).
    """

    def __init__(
        self,
        k_max: int = 24,
        top_k_protected: int | None = None,
        bd_dim: int | None = None,
    ) -> None:
        self.k_max = max(1, int(k_max))
        self.top_k_protected = (
            min(3, self.k_max // 4) if top_k_protected is None else max(0, int(top_k_protected))
        )
        self._bd_dim: int | None = None if bd_dim is None else max(1, int(bd_dim))
        self._entries: list[ArchiveEntry] = []
        self._next_seq = 0

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def entries(self) -> list[ArchiveEntry]:
        return list(self._entries)

    def get(self, entry_id: str) -> ArchiveEntry | None:
        target = str(entry_id)
        for e in self._entries:
            if e.entry_id == target:
                return e
        return None

    def _next_id(self) -> str:
        eid = f"entry_{self._next_seq}"
        self._next_seq += 1
        return eid

    def add(
        self,
        entry_or_id: Any = None,
        bd: Sequence[float] | np.ndarray | None = None,
        strict_wr: float = 0.0,
        *,
        entry_id: str | None = None,
        ckpt_path: str | None = None,
        state_dict: dict[str, Any] | None = None,
        arch: str = "attn_v4",
        role: str = ROLE_MAIN,
        is_anchor: bool = False,
        generation: int | None = None,
        meta: dict[str, Any] | None = None,
        replace_existing: bool = False,
        **extra: Any,
    ) -> ArchiveEntry:
        """Insert a snapshot into the archive and run diversity eviction if over `k_max`."""
        if isinstance(entry_or_id, ArchiveEntry):
            entry = entry_or_id
            if entry.generation == 0 and self._next_seq > 0 and generation is not None:
                entry.generation = int(generation)
            self._next_seq = max(self._next_seq, entry.generation + 1)
        elif isinstance(entry_or_id, Mapping):
            d = dict(entry_or_id)
            eid = d.get("entry_id", d.get("id", d.get("name", entry_id)))
            if eid is None:
                eid = self._next_id()
            raw_bd = d.get("bd", d.get("descriptor", d.get("behavior", bd)))
            if raw_bd is None:
                raise ValueError("Archive dict entry must provide 'bd' / 'descriptor'")
            gen = d.get("generation", generation)
            if gen is None:
                gen = self._next_seq
                self._next_seq += 1
            else:
                self._next_seq = max(self._next_seq, int(gen) + 1)
            entry_meta = dict(d.get("meta", meta or {}))
            for k, v in d.items():
                if k not in {
                    "entry_id", "id", "name", "bd", "descriptor", "behavior",
                    "strict_wr", "wr", "ckpt_path", "ckpt", "path",
                    "state_dict", "arch", "role", "is_anchor", "generation", "meta",
                }:
                    entry_meta[k] = v
            entry = ArchiveEntry(
                entry_id=str(eid),
                bd=np.asarray(raw_bd, dtype=np.float64),
                strict_wr=float(d.get("strict_wr", d.get("wr", strict_wr))),
                ckpt_path=d.get("ckpt_path", d.get("ckpt", d.get("path", ckpt_path))),
                state_dict=d.get("state_dict", state_dict),
                arch=str(d.get("arch", arch)),
                role=str(d.get("role", role)),
                is_anchor=bool(d.get("is_anchor", is_anchor)),
                generation=int(gen),
                meta=entry_meta,
            )
        else:
            if isinstance(entry_or_id, str):
                eid = entry_or_id
                raw_bd = bd if bd is not None else extra.pop("descriptor", None)
            elif entry_or_id is not None and bd is None:
                eid = entry_id if entry_id is not None else self._next_id()
                raw_bd = entry_or_id
            else:
                eid = entry_id if entry_id is not None else self._next_id()
                raw_bd = bd if bd is not None else extra.pop("descriptor", None)
            if raw_bd is None:
                raise ValueError("BehavioralArchive.add requires a behavioral descriptor `bd`")
            if generation is None:
                gen = self._next_seq
                self._next_seq += 1
            else:
                gen = int(generation)
                self._next_seq = max(self._next_seq, gen + 1)
            entry_meta = dict(meta or {})
            entry_meta.update(extra)
            entry = ArchiveEntry(
                entry_id=str(eid),
                bd=np.asarray(raw_bd, dtype=np.float64),
                strict_wr=float(strict_wr),
                ckpt_path=ckpt_path,
                state_dict=state_dict,
                arch=str(arch),
                role=str(role),
                is_anchor=bool(is_anchor),
                generation=gen,
                meta=entry_meta,
            )

        if self._bd_dim is None:
            self._bd_dim = int(entry.bd.size)
        elif int(entry.bd.size) != self._bd_dim:
            raise ValueError(
                f"Inconsistent BD dimension: expected {self._bd_dim}, got {entry.bd.size}"
            )

        if replace_existing:
            for i, existing in enumerate(self._entries):
                if existing.entry_id == entry.entry_id:
                    self._entries[i] = entry
                    return entry

        self._entries.append(entry)
        self._evict_if_needed()
        return entry

    def _evict_if_needed(self) -> None:
        while len(self._entries) > self.k_max:
            n = len(self._entries)
            protected: set[int] = {i for i, e in enumerate(self._entries) if e.is_anchor}

            # Protect top-k strict-WR champions while leaving at least 1 evictable entry.
            if self.top_k_protected > 0:
                ranked = sorted(
                    range(n),
                    key=lambda i: (
                        -self._entries[i].strict_wr,
                        -self._entries[i].generation,
                        i,
                    ),
                )
                added = 0
                for idx in ranked:
                    if added >= self.top_k_protected:
                        break
                    if idx not in protected:
                        if len(protected) + 1 < n:
                            protected.add(idx)
                            added += 1

            evictable = [i for i in range(n) if i not in protected]
            if not evictable:
                evictable = list(range(n))

            bds = np.stack([e.bd for e in self._entries], axis=0)  # (n, D)
            diff = bds[:, None, :] - bds[None, :, :]
            dist_mat = np.sqrt(np.sum(diff * diff, axis=-1))
            np.fill_diagonal(dist_mat, np.inf)
            nn_dists = dist_mat.min(axis=1)

            victim = min(
                evictable,
                key=lambda i: (
                    round(float(nn_dists[i]), 9),  # 1st: densest cluster member
                    self._entries[i].strict_wr,    # 2nd: weaker strict WR
                    self._entries[i].generation,   # 3rd: older generation
                    i,                             # 4th: deterministic tie-break
                ),
            )
            self._entries.pop(victim)

    def diversity_spread(self) -> dict[str, float]:
        """Compute quantitative 6D behavioral diversity spread metrics."""
        n = len(self._entries)
        if n == 0:
            return {
                "count": 0.0,
                "mean_nn_dist": 0.0,
                "mean_pairwise_dist": 0.0,
                "bd_std_mean": 0.0,
                "bd_range_mean": 0.0,
            }
        bds = np.stack([e.bd for e in self._entries], axis=0)
        if n == 1:
            return {
                "count": 1.0,
                "mean_nn_dist": 0.0,
                "mean_pairwise_dist": 0.0,
                "bd_std_mean": 0.0,
                "bd_range_mean": 0.0,
            }
        diff = bds[:, None, :] - bds[None, :, :]
        dist_mat = np.sqrt(np.sum(diff * diff, axis=-1))
        tri_u = dist_mat[np.triu_indices(n, k=1)]
        np.fill_diagonal(dist_mat, np.inf)
        nn_dists = dist_mat.min(axis=1)
        return {
            "count": float(n),
            "mean_nn_dist": float(nn_dists.mean()),
            "mean_pairwise_dist": float(tri_u.mean()) if tri_u.size else 0.0,
            "bd_std_mean": float(bds.std(axis=0).mean()),
            "bd_range_mean": float((bds.max(axis=0) - bds.min(axis=0)).mean()),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "k_max": self.k_max,
            "top_k_protected": self.top_k_protected,
            "bd_dim": self._bd_dim,
            "next_seq": self._next_seq,
            "entries": [
                {
                    "entry_id": e.entry_id,
                    "bd": e.bd.tolist(),
                    "strict_wr": e.strict_wr,
                    "ckpt_path": e.ckpt_path,
                    "state_dict": e.state_dict,
                    "arch": e.arch,
                    "role": e.role,
                    "is_anchor": e.is_anchor,
                    "generation": e.generation,
                    "meta": dict(e.meta),
                }
                for e in self._entries
            ],
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.k_max = max(1, int(state.get("k_max", self.k_max)))
        self.top_k_protected = max(0, int(state.get("top_k_protected", self.top_k_protected)))
        bd_dim = state.get("bd_dim", None)
        self._bd_dim = None if bd_dim is None else max(1, int(bd_dim))
        self._next_seq = int(state.get("next_seq", 0))
        self._entries = []
        for raw in state.get("entries", []):
            self._entries.append(
                ArchiveEntry(
                    entry_id=str(raw["entry_id"]),
                    bd=np.asarray(raw["bd"], dtype=np.float64),
                    strict_wr=float(raw.get("strict_wr", 0.0)),
                    ckpt_path=raw.get("ckpt_path"),
                    state_dict=raw.get("state_dict"),
                    arch=str(raw.get("arch", "attn_v4")),
                    role=str(raw.get("role", ROLE_MAIN)),
                    is_anchor=bool(raw.get("is_anchor", False)),
                    generation=int(raw.get("generation", 0)),
                    meta=dict(raw.get("meta", {})),
                )
            )


class PlateauDetector:
    """Detects strict-win-rate stagnation + low entropy to trigger Shrink-and-Perturb."""

    def __init__(
        self,
        patience: int = 4,
        min_wr_gain: float = 0.02,
        entropy_low_threshold: float = 5.0,
        entropy_drop_ratio: float = 0.70,
        cooldown_evals: int = 3,
        shrink_alpha: float = 0.80,
        shrink_beta: float = 0.20,
        ent_boost_mult: float = 2.0,
        ent_boost_updates: int = 6,
    ) -> None:
        self.patience = max(1, int(patience))
        self.min_wr_gain = float(min_wr_gain)
        self.entropy_low_threshold = float(entropy_low_threshold)
        self.entropy_drop_ratio = float(entropy_drop_ratio)
        self.cooldown_evals = max(0, int(cooldown_evals))
        self.shrink_alpha = float(shrink_alpha)
        self.shrink_beta = float(shrink_beta)
        self.ent_boost_mult = float(ent_boost_mult)
        self.ent_boost_updates = max(0, int(ent_boost_updates))

        self.best_wr = -1.0
        self.peak_entropy = 0.0
        self.stagnant_evals = 0
        self.cooldown_remaining = 0
        self.triggers_count = 0
        self.last_eval_step: int | None = None

    def observe(
        self,
        strict_wr: float,
        entropy: float | None = None,
        eval_step: int | None = None,
    ) -> dict[str, Any]:
        """Record an eval observation and report whether plasticity recovery triggered."""
        wr = float(strict_wr)
        if not math.isfinite(wr):
            wr = 0.0
        ent = None if entropy is None else float(entropy)
        if ent is not None and math.isfinite(ent):
            self.peak_entropy = max(self.peak_entropy, ent)
        else:
            ent = None
        self.last_eval_step = None if eval_step is None else int(eval_step)

        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1

        if self.best_wr < 0.0:
            self.best_wr = wr
            self.stagnant_evals = 0
        elif wr >= self.best_wr + self.min_wr_gain:
            self.best_wr = wr
            self.stagnant_evals = 0
        else:
            self.stagnant_evals += 1

        low_ent = (
            ent is None
            or ent <= self.entropy_low_threshold
            or (self.peak_entropy > 0.0 and ent <= self.entropy_drop_ratio * self.peak_entropy)
        )
        triggered = (
            self.cooldown_remaining == 0
            and self.stagnant_evals >= self.patience
            and low_ent
        )
        if triggered:
            self.stagnant_evals = 0
            self.cooldown_remaining = self.cooldown_evals
            self.triggers_count += 1

        return {
            "triggered": bool(triggered),
            "alpha": float(self.shrink_alpha),
            "beta": float(self.shrink_beta),
            "ent_boost_mult": float(self.ent_boost_mult),
            "ent_boost_updates": int(self.ent_boost_updates),
            "best_wr": float(self.best_wr),
            "stagnant_evals": int(self.stagnant_evals),
            "triggers_count": int(self.triggers_count),
        }

    # Alias so callers using `.update(...)` or `.observe(...)` both work identically.
    def update(
        self,
        strict_wr: float,
        entropy: float | None = None,
        eval_step: int | None = None,
    ) -> dict[str, Any]:
        return self.observe(strict_wr=strict_wr, entropy=entropy, eval_step=eval_step)

    def state_dict(self) -> dict[str, Any]:
        return {
            "best_wr": self.best_wr,
            "peak_entropy": self.peak_entropy,
            "stagnant_evals": self.stagnant_evals,
            "cooldown_remaining": self.cooldown_remaining,
            "triggers_count": self.triggers_count,
            "last_eval_step": self.last_eval_step,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.best_wr = float(state.get("best_wr", -1.0))
        self.peak_entropy = float(state.get("peak_entropy", 0.0))
        self.stagnant_evals = int(state.get("stagnant_evals", 0))
        self.cooldown_remaining = int(state.get("cooldown_remaining", 0))
        self.triggers_count = int(state.get("triggers_count", 0))
        les = state.get("last_eval_step", None)
        self.last_eval_step = None if les is None else int(les)


def _reset_generic_module(fresh: nn.Module) -> None:
    """Re-initialize all parameters of an arbitrary `torch.nn.Module` in place."""
    reset_param_ids: set[int] = set()
    for mod in fresh.modules():
        if hasattr(mod, "reset_parameters") and callable(mod.reset_parameters):
            mod.reset_parameters()
            for p in mod.parameters(recurse=False):
                reset_param_ids.add(id(p))
    for p in fresh.parameters():
        if id(p) not in reset_param_ids:
            std = float(p.std().item()) if p.numel() > 1 else 0.02
            if not math.isfinite(std) or std < 1e-3:
                std = 0.02
            nn.init.normal_(p, mean=0.0, std=std)


@torch.no_grad()
def shrink_and_perturb(
    model: nn.Module,
    alpha: float = 0.8,
    beta: float | None = None,
    seed: int | None = None,
    include_critic: bool = True,
    include_log_std: bool = False,
) -> nn.Module:
    """Plasticity recovery: `p <- alpha * p + beta * p_fresh` in place.

    - `beta` defaults to `1.0 - alpha` when `None`, and is applied faithfully when
      explicitly provided (e.g., `shrink_and_perturb(model, alpha=0.8, beta=0.2)`).
    - Works cleanly for BOTH `BaseBrainV4` (re-instantiating via `make_brain_v4`
      and leaving `PopArtHead` running buffers `mu, nu, sigma, debias` bitwise
      untouched) AND arbitrary `torch.nn.Module`s.
    """
    a = float(alpha)
    b = float(1.0 - a) if beta is None else float(beta)
    if not (math.isfinite(a) and math.isfinite(b)):
        raise ValueError(f"alpha and beta must be finite, got alpha={alpha!r}, beta={beta!r}")
    if not (0.0 <= a <= 1.0 and 0.0 <= b <= 1.0):
        raise ValueError(f"alpha and beta must be in [0.0, 1.0], got alpha={a}, beta={b}")

    if a == 1.0 and b == 0.0:
        return model

    first_param = next(model.parameters(), None)
    if first_param is None:
        return model
    device = first_param.device
    devices = [device] if device.type == "cuda" else []

    if b == 0.0:
        for name, p in model.named_parameters():
            if not include_critic and name.startswith("v_"):
                continue
            if not include_log_std and name == "log_std":
                continue
            p.mul_(a)
        return model

    is_v4_brain = hasattr(model, "arch") and hasattr(model, "arch_config") and callable(
        getattr(model, "arch_config")
    )

    def _build_fresh() -> nn.Module:
        if is_v4_brain:
            make_brain_v4 = _import_make_brain_v4()
            return make_brain_v4(model.arch, **model.arch_config()).to(device)
        fresh_mod = copy.deepcopy(model).to(device)
        _reset_generic_module(fresh_mod)
        return fresh_mod

    if seed is not None:
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(int(seed))
            if device.type == "cuda":
                torch.cuda.manual_seed_all(int(seed))
            fresh = _build_fresh()
    else:
        fresh = _build_fresh()

    fresh_params = dict(fresh.named_parameters())
    for name, p in model.named_parameters():
        if not include_critic and name.startswith("v_"):
            continue
        if not include_log_std and name == "log_std":
            continue
        if name in fresh_params:
            p.mul_(a).add_(fresh_params[name].to(device=p.device, dtype=p.dtype), alpha=b)

    return model


# ---------------------------------------------------------------------------
# F19 Pillar 4 — 25% Tactical Scenarios & Failure-State Replay Buffer
# ---------------------------------------------------------------------------
class FailureReplayBuffer:
    """Bounded ring buffer storing draws, losses, and wall-stuck seeds for replay."""

    def __init__(self, capacity: int = 256) -> None:
        self.capacity = max(1, int(capacity))
        self._buf: deque[dict[str, Any]] = deque(maxlen=self.capacity)

    def __len__(self) -> int:
        return len(self._buf)

    @property
    def items(self) -> list[dict[str, Any]]:
        return [copy.deepcopy(x) for x in self._buf]

    def clear(self) -> None:
        self._buf.clear()

    def push(
        self,
        item: Mapping[str, Any] | None = None,
        *,
        scenario_id: int | None = None,
        seed: int | None = None,
        bot_ids: Sequence[int] | None = None,
        reason: str = "loss",
        priority: float = 1.0,
        opponent_id: str | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """Store a failure/draw scenario seed record in the ring buffer."""
        if item is not None:
            if not isinstance(item, Mapping):
                raise TypeError(f"FailureReplayBuffer.push expects a Mapping, got {type(item)!r}")
            rec = dict(item)
            sid = int(rec.get("scenario_id", 0 if scenario_id is None else scenario_id))
            sd = rec.get("seed", seed)
            bids = rec.get("bot_ids", bot_ids)
            rsn = str(rec.get("reason", reason))
            prio = float(rec.get("priority", priority))
            opp = rec.get("opponent_id", opponent_id)
            rec.update(extra)
        else:
            rec = dict(extra)
            sid = int(0 if scenario_id is None else scenario_id)
            sd = seed
            bids = bot_ids
            rsn = str(reason)
            prio = float(priority)
            opp = opponent_id

        if not math.isfinite(prio):
            prio = 1.0
        rec["scenario_id"] = int(sid)
        rec["seed"] = None if sd is None else int(sd)
        rec["bot_ids"] = None if bids is None else [int(x) for x in bids]
        rec["reason"] = rsn
        rec["priority"] = max(1e-6, prio)
        if opp is not None:
            rec["opponent_id"] = str(opp)

        self._buf.append(rec)
        return copy.deepcopy(rec)

    def _sample_from_list(
        self,
        records: list[dict[str, Any]],
        rng: Any = None,
        k: int | None = None,
    ) -> dict[str, Any] | list[dict[str, Any]] | None:
        if not records:
            return None if k is None else []
        weights = np.array([max(1e-6, float(r.get("priority", 1.0))) for r in records], dtype=np.float64)
        probs = weights / weights.sum()
        if k is None:
            idx = _weighted_choice_index(probs, rng=rng)
            return copy.deepcopy(records[idx])
        count = int(k)
        if count <= 0:
            return []
        return [copy.deepcopy(records[_weighted_choice_index(probs, rng=rng)]) for _ in range(count)]

    def sample(
        self,
        rng: Any = None,
        k: int | None = None,
    ) -> dict[str, Any] | list[dict[str, Any]] | None:
        """Sample a single record (`k=None`) or `k` records with priority weighting."""
        return self._sample_from_list(list(self._buf), rng=rng, k=k)

    def sample_filtered(
        self,
        allowed_scenarios: Sequence[int],
        rng: Any = None,
    ) -> dict[str, Any] | None:
        """Sample a single record whose `scenario_id` is in `allowed_scenarios`."""
        allowed = {int(x) for x in allowed_scenarios}
        matching = [r for r in self._buf if int(r.get("scenario_id", 0)) in allowed]
        out = self._sample_from_list(matching, rng=rng, k=None)
        return out if isinstance(out, dict) else None

    def state_dict(self) -> dict[str, Any]:
        return {
            "capacity": self.capacity,
            "items": self.items,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.capacity = max(1, int(state.get("capacity", self.capacity)))
        self._buf = deque(maxlen=self.capacity)
        for item in state.get("items", []):
            self.push(item)


def sample_scenario_id(
    tactical_frac: float = 0.25,
    rng: Any = None,
    failure_buffer: FailureReplayBuffer | None = None,
    failure_replay_frac: float = 0.35,
    tactical_ids: Sequence[int] = TACTICAL_SCENARIO_IDS,
) -> int:
    """Sample `SCENARIO_STANDARD (0)` with prob `1 - tactical_frac`, else tactical `1..6`."""
    tf = float(tactical_frac)
    if not math.isfinite(tf):
        raise ValueError(f"tactical_frac must be finite, got {tactical_frac!r}")
    tf = min(1.0, max(0.0, tf))
    tids = [int(x) for x in tactical_ids]
    if not tids or _rand_float(rng) >= tf:
        return int(SCENARIO_STANDARD)

    if (
        failure_buffer is not None
        and len(failure_buffer) > 0
        and _rand_float(rng) < float(failure_replay_frac)
    ):
        rec = failure_buffer.sample_filtered(tids, rng=rng)
        if rec is not None:
            return int(rec["scenario_id"])

    return int(tids[_rand_int(len(tids), rng=rng)])


class ScenarioDispatcher:
    """Coordinates 75% standard / 25% tactical scenario resets and failure-state replay."""

    def __init__(
        self,
        tactical_frac: float = 0.25,
        failure_capacity: int = 256,
        failure_replay_frac: float = 0.10,
        seed: int = 42,
        failure_buffer: FailureReplayBuffer | None = None,
    ) -> None:
        self.tactical_frac = min(1.0, max(0.0, float(tactical_frac)))
        self.failure_replay_frac = min(1.0, max(0.0, float(failure_replay_frac)))
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.failure_buffer = (
            failure_buffer
            if failure_buffer is not None
            else FailureReplayBuffer(capacity=failure_capacity)
        )

    def sample_scenario_id(
        self,
        tactical_frac: float | None = None,
        rng: Any = None,
    ) -> int:
        tf = self.tactical_frac if tactical_frac is None else float(tactical_frac)
        r = self.rng if rng is None else rng
        return sample_scenario_id(
            tactical_frac=tf,
            rng=r,
            failure_buffer=self.failure_buffer,
            failure_replay_frac=self.failure_replay_frac,
        )

    def sample_reset(
        self,
        default_bot_ids: Sequence[int],
        rng: Any = None,
        allow_failure_replay: bool = True,
    ) -> dict[str, Any]:
        """Return `{scenario_id, seed, bot_ids, from_failure_replay, reason}` for env reset."""
        r = self.rng if rng is None else rng
        if (
            allow_failure_replay
            and len(self.failure_buffer) > 0
            and _rand_float(r) < self.failure_replay_frac
        ):
            rec = self.failure_buffer.sample(rng=r)
            if isinstance(rec, dict):
                bids = rec.get("bot_ids")
                if not bids or len(bids) != len(default_bot_ids):
                    bids = [int(x) for x in default_bot_ids]
                sd = rec.get("seed")
                if sd is None:
                    sd = _rand_int(2**31 - 1, rng=r) + 1
                return {
                    "scenario_id": int(rec.get("scenario_id", SCENARIO_STANDARD)),
                    "seed": int(sd),
                    "bot_ids": [int(x) for x in bids],
                    "from_failure_replay": True,
                    "reason": str(rec.get("reason", "failure_replay")),
                }

        sid = sample_scenario_id(tactical_frac=self.tactical_frac, rng=r, failure_buffer=None)
        sd = _rand_int(2**31 - 1, rng=r) + 1
        return {
            "scenario_id": int(sid),
            "seed": int(sd),
            "bot_ids": [int(x) for x in default_bot_ids],
            "from_failure_replay": False,
            "reason": "scheduled",
        }

    def record_episode_outcome(
        self,
        scenario_id: int,
        seed: int,
        bot_ids: Sequence[int],
        score_b: float,
        score_r: float,
        win: int,
        opponent_id: str | None = None,
        wall_stuck_b: float = 0.0,
    ) -> bool:
        """Push draws, Blue losses, and high wall-stuck episodes into `failure_buffer`."""
        w = int(win)
        ws = float(wall_stuck_b)
        reason: str | None = None
        priority = 1.0
        if w == -1:
            reason = "draw"
            priority = 1.5
        elif w == 1:
            reason = "loss"
            priority = 1.2
        elif math.isfinite(ws) and ws >= 0.20:
            reason = "wall_stuck"
            priority = 1.3

        if reason is None:
            return False

        self.failure_buffer.push(
            scenario_id=int(scenario_id),
            seed=int(seed),
            bot_ids=[int(x) for x in bot_ids],
            reason=reason,
            priority=priority,
            opponent_id=opponent_id,
            score_b=float(score_b),
            score_r=float(score_r),
            wall_stuck_b=ws,
        )
        return True

    def state_dict(self) -> dict[str, Any]:
        return {
            "tactical_frac": self.tactical_frac,
            "failure_replay_frac": self.failure_replay_frac,
            "seed": self.seed,
            "rng_state": self.rng.bit_generator.state,
            "failure_buffer": self.failure_buffer.state_dict(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.tactical_frac = min(1.0, max(0.0, float(state.get("tactical_frac", self.tactical_frac))))
        self.failure_replay_frac = min(
            1.0, max(0.0, float(state.get("failure_replay_frac", self.failure_replay_frac)))
        )
        if "rng_state" in state and state["rng_state"] is not None:
            self.rng.bit_generator.state = copy.deepcopy(state["rng_state"])
        if "failure_buffer" in state and state["failure_buffer"] is not None:
            self.failure_buffer.load_state_dict(state["failure_buffer"])
