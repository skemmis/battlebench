"""Canonical PROJECT.md § 6 constants, strict schema validators, and fail-fast contract adapters.

HARD RULE: Zero skips, zero xfails, zero silent fallback to legacy v2.
Whenever a required M1-M5 file, module, symbol, CLI flag, or schema field is missing
or violates PROJECT.md § 6, these helpers raise AssertionError with a clear diagnostic.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Repository Paths & Runtime Tooling
# ---------------------------------------------------------------------------

E2E_DIR = Path(__file__).resolve().parent
FLUID_DIR = E2E_DIR.parent
REPO_ROOT = FLUID_DIR.parent
FLUID_RL_DIR = FLUID_DIR / "rl"
FLUID_SRC_DIR = FLUID_DIR / "src"
FLUID_TRAINED_DIR = FLUID_DIR / "trained"
FLUID_SCRIPTS_DIR = FLUID_DIR / "scripts"
FLUID_DIST_DIR = FLUID_DIR / "dist"
FLUID_DOCS_QA_DIR = FLUID_DIR / "docs" / "qa"
CORE_TEAM_DIR = FLUID_DIR / "core_team"
CORE_TEAM_SO = CORE_TEAM_DIR / "target" / "release" / "libbb_fluid_team.so"
COLAB_NOTEBOOK_PATH = FLUID_DIR / "colab_2v2_gpu_trainer.ipynb"
REWORK_GUIDE_PATH = FLUID_DIR / "TRAINING_REWORK_GUIDE.md"

VENV_PYTHON = REPO_ROOT / "contraptions" / "rl" / ".venv" / "bin" / "python"
PIPX_PYTEST_SITE = Path("/opt/pipx/venvs/pytest/lib/python3.12/site-packages")
SYS_PYTHON_SITE = Path("/opt/pyenv/versions/3.12.16/lib/python3.12/site-packages")
SYS_PYTHON = (
    Path("/opt/pyenv/shims/python3")
    if Path("/opt/pyenv/shims/python3").exists()
    else Path(shutil.which("python3") or sys.executable)
)
NODE_BIN = shutil.which("node") or "/opt/nvm/current/bin/node"
CARGO_BIN = shutil.which("cargo") or "/opt/cargo/bin/cargo"


def get_python_for_rl() -> str:
    """Return Python executable with torch + numpy available."""
    if VENV_PYTHON.exists():
        return str(VENV_PYTHON)
    return sys.executable


def get_python_for_browser() -> str:
    """Return Python executable with Playwright + PIL available."""
    return str(SYS_PYTHON)


def get_rl_subprocess_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Build subprocess env with REPO_ROOT and fluid/rl on PYTHONPATH."""
    env = os.environ.copy()
    parts = [str(FLUID_RL_DIR), str(REPO_ROOT)]
    if env.get("PYTHONPATH"):
        parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    if extra:
        env.update(extra)
    return env


def ensure_rl_on_sys_path() -> None:
    for p in (str(FLUID_RL_DIR), str(REPO_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)


# ---------------------------------------------------------------------------
# Canonical PROJECT.md § 6 Constants
# ---------------------------------------------------------------------------

CORTEX_V4_OBS_DIM = 76
GLOBAL_V4_DIM = 88
CORTEX_V4_ACT_DIM = 11
CORTEX_V4_HIDDEN = 96
SEG_OBS_DIM = 20
STATS_V4_DIM = 16

LEGACY_OBS_DIM = 48
LEGACY_ACT_DIM = 8
LEGACY_GLOBAL_DIM = 68

TW = 1280
TH = 720
TMARGIN = 30
TBEVEL = 110
TGOAL_HALF_H = 130
TORB_R = 20
THZ = 60
TSUB = 3
TITER = 8
TDECIDE_EVERY = 3
DECISION_HZ = THZ // TDECIDE_EVERY  # 20 Hz

REGULATION_2V2_S = 45.0
REGULATION_1V1_S = 30.0
MERCY_GOALS = 5

WIN_PAYOFF = 10.0
LOSS_PAYOFF = -10.0
DRAW_PAYOFF = -10.0
GOAL_ANCHOR = 2.0
MIN_WIN_OVER_DRAW_GAP = (WIN_PAYOFF + GOAL_ANCHOR) - DRAW_PAYOFF  # +22.0

PFSP_FLOOR = 0.02
ARCHIVE_K_MAX = 24
BD_DIM = 6
SHAPING_ZERO_STAGE3_FRAC = 0.40

V4_ARCHS = ("attn_v4", "film_res_v4")

REQUIRED_CERTIFIED_SPECIES: tuple[str, ...] = (
    "Moray",
    "Corsair",
    "Trident",
    "Paramecium",
    "Serpent",
    "Flatworm",
    "Jellyfish",
)

SPECIES_ID_MAP: dict[str, int] = {
    "Paramecium": 0,
    "Serpent": 1,
    "Flatworm": 2,
    "Jellyfish": 3,
    "Mantis": 4,
    "Thresher": 5,
    "Bulwark": 6,
    "Viper": 7,
    "Hammerhead": 8,
    "Scorpion": 9,
    "Squid": 10,
    "Manta": 11,
    "Trident": 12,
    "Barracuda": 13,
    "Kraken": 14,
    "Aegis": 15,
    "Moray": 16,
    "Mako": 17,
    "Corsair": 18,
}

# Swimmer agility certification thresholds (PROJECT.md § 6.6 #4)
SWIMMER_MIN_FWD_SPEED = 40.0
SWIMMER_MIN_POS_YAW = 1.5
SWIMMER_MAX_NEG_YAW = -1.5
SWIMMER_MAX_STOP_SPEED = 15.0
SWIMMER_MAX_REV_SPEED = -15.0
SWIMMER_MIN_WALL_ESCAPE = 80.0

# Parity & compute thresholds (PROJECT.md § 6.6)
PARITY_TOL = 1e-5
R4_VS_FP32_TOL = 1e-4
JS_FRAME_BUDGET_MS = 5.0
MAX_COMPACT_BRAIN_BYTES = 450 * 1024  # < 450 KB vs legacy 2.56 MB

# Canonical reference math (used by tests & selfcheck)
def ref_strict_win_rate(wins: int, draws: int, losses: int) -> float:
    total = int(wins) + int(draws) + int(losses)
    if total <= 0:
        return 0.0
    return float(wins) / float(total)


def ref_payoff_entry(wins: int, draws: int, losses: int) -> float:
    return 2.0 * ref_strict_win_rate(wins, draws, losses) - 1.0


def ref_pfsp_priorities(win_rates: Iterable[float], floor: float = PFSP_FLOOR) -> np.ndarray:
    p = np.asarray(list(win_rates), dtype=np.float64)
    return (1.0 - p) ** 2 + float(floor)


# ---------------------------------------------------------------------------
# Strict Schema Validators (Raise AssertionError on Any Contract Violation)
# ---------------------------------------------------------------------------

def _is_real_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _iter_leaf_numbers(obj: Any, ctx: str = "weights") -> Iterable[float]:
    if isinstance(obj, bool):
        raise AssertionError(f"Non-numeric bool leaf {obj!r} found inside {ctx}")
    if isinstance(obj, (int, float)):
        yield float(obj)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            yield from _iter_leaf_numbers(item, f"{ctx}[{idx}]")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _iter_leaf_numbers(v, f"{ctx}.{k}")
    else:
        raise AssertionError(
            f"Non-numeric leaf of type {type(obj).__name__} ({obj!r}) found inside {ctx}"
        )


def validate_v4_brain_json(
    data: dict[str, Any],
    expected_arch: str | None = None,
    check_r4_precision: bool = True,
    max_bytes: int | None = None,
    raw_text: str | None = None,
) -> None:
    """Validate exported v4 brain JSON against PROJECT.md § 6.5."""
    assert isinstance(data, dict), f"v4 brain JSON must be a dict, got {type(data).__name__}"
    required = ("version", "arch", "obs_dim", "act_dim", "hidden", "weights", "meta")
    missing = [k for k in required if k not in data]
    assert not missing, f"v4 brain JSON missing required § 6.5 keys: {missing}"

    assert _is_real_int(data["version"]) and data["version"] == 4, (
        f"Expected int version == 4, got {data['version']!r}"
    )
    assert data["arch"] in V4_ARCHS, f"Unsupported v4 arch {data['arch']!r}; expected one of {V4_ARCHS}"
    if expected_arch is not None:
        assert data["arch"] == expected_arch, (
            f"Expected arch == {expected_arch!r}, got {data['arch']!r}"
        )
    assert _is_real_int(data["obs_dim"]) and data["obs_dim"] == CORTEX_V4_OBS_DIM, (
        f"Expected int obs_dim == {CORTEX_V4_OBS_DIM}, got {data['obs_dim']!r}"
    )
    assert _is_real_int(data["act_dim"]) and data["act_dim"] == CORTEX_V4_ACT_DIM, (
        f"Expected int act_dim == {CORTEX_V4_ACT_DIM}, got {data['act_dim']!r}"
    )
    assert _is_real_int(data["hidden"]) and data["hidden"] == CORTEX_V4_HIDDEN, (
        f"Expected int hidden == {CORTEX_V4_HIDDEN}, got {data['hidden']!r}"
    )
    assert isinstance(data["weights"], dict) and len(data["weights"]) > 0, (
        "v4 brain JSON 'weights' must be a non-empty dict"
    )
    assert isinstance(data["meta"], dict), "v4 brain JSON 'meta' must be a dict"

    n_nums = 0
    for val in _iter_leaf_numbers(data["weights"], ctx="weights"):
        assert math.isfinite(val), f"Non-finite weight value found in v4 brain JSON: {val!r}"
        if check_r4_precision:
            assert abs(val - round(val, 4)) < 1e-9, (
                f"Weight value {val!r} violates float64 _r4 4-decimal rounding contract"
            )
        n_nums += 1
    assert n_nums > 0, "v4 brain JSON 'weights' contains zero numeric parameters"

    if max_bytes is not None:
        serialized = raw_text if raw_text is not None else json.dumps(data, separators=(",", ":"))
        size_b = len(serialized.encode("utf-8"))
        assert size_b <= max_bytes, (
            f"v4 brain JSON size {size_b} bytes exceeds limit {max_bytes} bytes"
        )
    if check_r4_precision:
        # Always inspect weights JSON representation (even when raw_text is None) to catch
        # float32 tail noise such as float32(0.0001) -> 9.999999747378752e-05.
        w_text = json.dumps(data["weights"])
        noisy = re.search(r"-?\d+\.\d{7,}", w_text)
        assert noisy is None, (
            f"Float32 tail noise detected in v4 weights JSON: {noisy.group(0)!r}"
        )


def validate_playoff_result_json(data: dict[str, Any]) -> None:
    """Validate playoff_result.json against PROJECT.md § 6.5 and strict-win math."""
    assert isinstance(data, dict), f"playoff_result.json must be a dict, got {type(data).__name__}"
    required = (
        "winner_id",
        "winner_arch",
        "winner_ckpt",
        "winner_json",
        "candidates",
        "head_to_head",
        "qa_passed",
    )
    missing = [k for k in required if k not in data]
    assert not missing, f"playoff_result.json missing required § 6.5 keys: {missing}"

    assert isinstance(data["winner_id"], str) and data["winner_id"].strip(), (
        f"winner_id must be a non-empty string, got {data['winner_id']!r}"
    )
    assert data["winner_arch"] in V4_ARCHS, (
        f"winner_arch must be one of {V4_ARCHS}, got {data['winner_arch']!r}"
    )
    assert isinstance(data["winner_ckpt"], str) and data["winner_ckpt"].strip(), (
        f"winner_ckpt must be a non-empty string, got {data['winner_ckpt']!r}"
    )
    assert isinstance(data["winner_json"], str) and data["winner_json"].strip(), (
        f"winner_json must be a non-empty string, got {data['winner_json']!r}"
    )
    assert isinstance(data["head_to_head"], dict), (
        f"head_to_head must be a dict, got {type(data['head_to_head']).__name__}"
    )
    assert isinstance(data["qa_passed"], bool), (
        f"qa_passed must be a bool, got {type(data['qa_passed']).__name__}"
    )

    cands = data["candidates"]
    assert isinstance(cands, list) and len(cands) >= 2, (
        f"candidates must be a list of >= 2 entries, got {cands!r}"
    )
    cand_by_id: dict[str, dict[str, Any]] = {}
    for idx, c in enumerate(cands):
        assert isinstance(c, dict), f"candidates[{idx}] must be a dict"
        for ck in ("id", "strict_wr", "draw_rate", "w_d_l", "gd", "selection_score"):
            assert ck in c, f"candidates[{idx}] missing key {ck!r}"
        assert isinstance(c["id"], str) and c["id"].strip(), f"candidates[{idx}].id invalid"
        cid = c["id"].strip()
        assert cid not in cand_by_id, f"Duplicate candidate id {cid!r} in playoff_result.json"
        cand_by_id[cid] = c

        wdl = c["w_d_l"]
        assert isinstance(wdl, list) and len(wdl) == 3, (
            f"candidates[{idx}].w_d_l must be [W, D, L], got {wdl!r}"
        )
        assert all(_is_real_int(v) for v in wdl), (
            f"candidates[{idx}].w_d_l entries must be strict ints (not bool/float/str), got {wdl!r}"
        )
        w, d, l = wdl[0], wdl[1], wdl[2]
        assert w >= 0 and d >= 0 and l >= 0, f"Negative W/D/L in candidates[{idx}]: {wdl}"
        total = w + d + l
        assert total > 0, (
            f"candidates[{idx}] ({cid!r}) has zero games played (w_d_l={wdl}); playoff requires >= 1 game"
        )

        expected_wr = w / total
        expected_dr = d / total
        assert _is_real_number(c["strict_wr"]), (
            f"candidates[{idx}].strict_wr must be a finite non-bool number: {c['strict_wr']!r}"
        )
        assert abs(float(c["strict_wr"]) - expected_wr) < 1e-6, (
            f"candidates[{idx}] strict_wr={c['strict_wr']} violates strict W/(W+D+L)={expected_wr} "
            f"for w_d_l={wdl} (draws MUST receive 0 credit!)"
        )
        assert _is_real_number(c["draw_rate"]), (
            f"candidates[{idx}].draw_rate must be a finite non-bool number: {c['draw_rate']!r}"
        )
        assert abs(float(c["draw_rate"]) - expected_dr) < 1e-6, (
            f"candidates[{idx}] draw_rate={c['draw_rate']} != D/(W+D+L)={expected_dr}"
        )
        assert _is_real_number(c["gd"]), (
            f"candidates[{idx}].gd must be a finite non-bool number: {c['gd']!r}"
        )
        assert _is_real_number(c["selection_score"]), (
            f"candidates[{idx}].selection_score must be a finite non-bool number: {c['selection_score']!r}"
        )

    winner_id = data["winner_id"].strip()
    assert winner_id in cand_by_id, (
        f"winner_id {winner_id!r} not present in candidates {sorted(cand_by_id)}"
    )
    winner = cand_by_id[winner_id]
    max_wr = max(float(c["strict_wr"]) for c in cands)
    assert float(winner["strict_wr"]) + 1e-9 >= max_wr, (
        f"winner_id={winner_id!r} has strict_wr={winner['strict_wr']} < max candidate strict_wr={max_wr}; "
        f"playoff winner must achieve highest strict win rate!"
    )
    max_sel = max(float(c["selection_score"]) for c in cands)
    assert float(winner["selection_score"]) + 1e-9 >= max_sel, (
        f"winner_id={winner_id!r} has selection_score={winner['selection_score']} < max selection_score={max_sel}"
    )
    tied_top = [
        c
        for c in cands
        if abs(float(c["strict_wr"]) - max_wr) <= 1e-9
        and abs(float(c["selection_score"]) - max_sel) <= 1e-9
    ]
    if len(tied_top) > 1 and not data["head_to_head"]:
        max_gd = max(float(c["gd"]) for c in tied_top)
        assert float(winner["gd"]) + 1e-9 >= max_gd, (
            f"Tied winner_id={winner_id!r} has gd={winner['gd']} < max tied gd={max_gd}"
        )


def validate_swimmer_v2_json(data: dict[str, Any], species_name: str = "") -> None:
    """Validate certified *_s1_v2.json swimmer weights against PROJECT.md § 6.3."""
    label = f" ({species_name})" if species_name else ""
    assert isinstance(data, dict), f"Swimmer v2 JSON{label} must be a dict"
    assert "format_version" in data, (
        f"Swimmer v2 JSON{label} missing 'format_version' marker (legacy v1 swimmers omit it)"
    )
    fv = data["format_version"]
    valid_fv = (
        _is_real_number(fv) and float(fv) >= 2.0
    ) or (isinstance(fv, str) and fv.strip().lower() in ("2", "v2", "2.0"))
    assert valid_fv, f"Swimmer v2 JSON{label} invalid format_version={fv!r}; expected finite >= 2 or 'v2'"

    seg_obs_dim = data.get("seg_obs_dim")
    assert _is_real_int(seg_obs_dim) and seg_obs_dim == SEG_OBS_DIM, (
        f"Swimmer v2 JSON{label} seg_obs_dim must be int {SEG_OBS_DIM}, got {seg_obs_dim!r}"
    )
    msg_dim = data.get("msg_dim")
    assert _is_real_int(msg_dim) and msg_dim >= 1, (
        f"Swimmer v2 JSON{label} msg_dim must be int >= 1, got {msg_dim!r}"
    )
    seg_hidden = data.get("seg_hidden")
    assert _is_real_int(seg_hidden) and seg_hidden >= 4, (
        f"Swimmer v2 JSON{label} seg_hidden must be int >= 4, got {seg_hidden!r}"
    )
    tensor_keys = ("w_fc", "b_fc", "w_ih", "b_ih", "w_hh", "b_hh", "w_act", "b_act", "w_msg", "b_msg")
    for k in tensor_keys:
        assert k in data, f"Swimmer v2 JSON{label} missing tensor key {k!r}"
        vals = list(_iter_leaf_numbers(data[k], ctx=f"swimmer{label}.{k}"))
        assert len(vals) > 0, f"Swimmer v2 JSON{label} tensor {k!r} is empty"
        assert all(math.isfinite(v) for v in vals), f"Swimmer v2 JSON{label} tensor {k!r} has non-finite values"


# ---------------------------------------------------------------------------
# Fail-Fast Public Module / Symbol / Signature Adapters (Zero Skips!)
# ---------------------------------------------------------------------------

def require_file(path: Path | str, context: str = "") -> Path:
    p = Path(path)
    if not p.exists():
        hint = f" ({context})" if context else ""
        raise AssertionError(f"Required artifact missing{hint}: {p}")
    return p


def require_module(mod_name: str, context: str = "") -> Any:
    ensure_rl_on_sys_path()
    try:
        return importlib.import_module(mod_name)
    except Exception as exc:
        hint = f" ({context})" if context else ""
        raise AssertionError(f"Required module '{mod_name}' could not be imported{hint}: {exc}") from exc


def require_attr(obj: Any, names: str | tuple[str, ...], context: str = "") -> Any:
    cand_names = (names,) if isinstance(names, str) else names
    for name in cand_names:
        if hasattr(obj, name):
            return getattr(obj, name)
    hint = f" ({context})" if context else ""
    raise AssertionError(
        f"Required public symbol {cand_names} not found on {getattr(obj, '__name__', type(obj).__name__)}{hint}"
    )


def call_with_signature(fn: Callable[..., Any], /, *pos_args: Any, **kw_candidates: Any) -> Any:
    """Invoke `fn` passing `*pos_args` plus accepted unbound kwargs, with single-required positional fallback."""
    sig = inspect.signature(fn)
    params = sig.parameters
    param_list = list(params.values())
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in param_list)

    pos_bound: set[str] = set()
    pos_idx = 0
    next_pos_param: inspect.Parameter | None = None
    for p in param_list:
        if p.kind == inspect.Parameter.VAR_POSITIONAL:
            break
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            if pos_idx < len(pos_args):
                pos_bound.add(p.name)
                pos_idx += 1
            else:
                next_pos_param = p
                break

    if has_var_kw:
        filtered = {k: v for k, v in kw_candidates.items() if k not in pos_bound}
        return fn(*pos_args, **filtered)

    filtered = {
        k: v
        for k, v in kw_candidates.items()
        if k in params
        and k not in pos_bound
        and params[k].kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }

    unbound_required_pos = [
        p
        for p in param_list
        if p.name not in pos_bound
        and p.name not in filtered
        and p.default is inspect.Parameter.empty
        and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    final_pos = list(pos_args)
    if len(unbound_required_pos) == 1 and unbound_required_pos[0] is next_pos_param:
        unused_vals = [v for k, v in kw_candidates.items() if k not in filtered and k not in pos_bound]
        if unused_vals:
            final_pos.append(unused_vals[0])

    return fn(*final_pos, **filtered)


def read_curriculum_stage(ctrl: Any, step_ret: Any = None) -> int:
    """Extract explicit integer stage from a CurriculumController or its return value.

    NEVER defaults to an expected answer: raises AssertionError if neither an
    explicit non-bool int attribute (`stage` / `current_stage`) nor a non-bool
    int return value (or dict with `stage`/`current_stage`) is present.
    """
    for attr in ("stage", "current_stage"):
        if hasattr(ctrl, attr):
            val = getattr(ctrl, attr)
            if _is_real_int(val):
                return int(val)
            raise AssertionError(
                f"Curriculum controller attribute '{attr}' must be an int (not bool), "
                f"got {val!r} ({type(val).__name__})"
            )
    if _is_real_int(step_ret):
        return int(step_ret)
    if isinstance(step_ret, dict):
        for key in ("stage", "current_stage"):
            if key in step_ret:
                val = step_ret[key]
                if _is_real_int(val):
                    return int(val)
    raise AssertionError(
        f"Could not read integer curriculum stage from {type(ctrl).__name__} "
        f"(missing int 'stage'/'current_stage' attribute and non-bool int return; step_ret={step_ret!r})"
    )


def collect_dict_keys(obj: Any) -> set[str]:
    """Recursively collect all lowercased dict keys inside a JSON-like structure."""
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k).lower())
            keys.update(collect_dict_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.update(collect_dict_keys(item))
    return keys


# ---------------------------------------------------------------------------
# M1 / M2 Engine & Swimmer Public-Contract Wrappers
# ---------------------------------------------------------------------------

def load_organisms_json() -> list[dict[str, Any]]:
    p = require_file(FLUID_RL_DIR / "organisms.json", "Organisms blueprint JSON")
    return json.loads(p.read_text(encoding="utf-8"))


def load_certified_swimmers_for_all_orgs(orgs: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Load certified *_s1_v2.json swimmers (failing fast if any required species is missing)."""
    if orgs is None:
        orgs = load_organisms_json()
    for name in REQUIRED_CERTIFIED_SPECIES:
        require_file(FLUID_TRAINED_DIR / f"{name}_s1_v2.json", f"M2 certified swimmer for {name}")
    team_env = require_module("team_env", "M1 engine wrapper")
    for loader_name in ("load_organisms_and_brains_v2", "load_organisms_and_brains_v4", "load_v2_swimmers"):
        if hasattr(team_env, loader_name):
            res = getattr(team_env, loader_name)()
            if isinstance(res, tuple) and len(res) == 2:
                return res[1]
            return res
    # Fallback: load directly from fluid/trained/*_s1_v2.json with documented baseline mapping
    fallback = {
        "Mantis": "Flatworm",
        "Thresher": "Flatworm",
        "Bulwark": "Flatworm",
        "Barracuda": "Jellyfish",
        "Kraken": "Jellyfish",
        "Aegis": "Jellyfish",
        "Viper": "Serpent",
        "Hammerhead": "Serpent",
        "Scorpion": "Flatworm",
        "Squid": "Jellyfish",
        "Manta": "Flatworm",
        "Mako": "Moray",
    }
    swimmers = []
    for org in orgs:
        p = FLUID_TRAINED_DIR / f"{org['name']}_s1_v2.json"
        if not p.exists():
            fb = fallback.get(org["name"], "Paramecium")
            p = require_file(FLUID_TRAINED_DIR / f"{fb}_s1_v2.json", f"M2 swimmer fallback for {org['name']}")
        swimmers.append(json.loads(p.read_text(encoding="utf-8")))
    return swimmers


def create_v4_env(
    n_envs: int = 2,
    mode: int = 3,
    n_per_team: int | None = None,
    protocol_v: tuple[int, int] | list[int] | int | None = None,
    use_v2_swimmers: bool = True,
) -> Any:
    """Instantiate VecTeamFluidEnvV4 through public team_env.py contract."""
    team_env = require_module("team_env", "M1 v4 environment")
    cls = require_attr(team_env, ("VecTeamFluidEnvV4",), "M1 F1-F7 v4 engine wrapper")
    orgs = load_organisms_json()
    if use_v2_swimmers:
        # If certified v2 swimmers exist use them; otherwise still allow M1 engine-only tests
        # that explicitly pass use_v2_swimmers=False to load legacy swimmers.
        brains = load_certified_swimmers_for_all_orgs(orgs)
    else:
        _, brains = team_env.load_organisms_and_brains()

    if n_per_team is None:
        n_per_team = 1 if mode in (0, 1, 2) else 2

    sig = inspect.signature(cls.__init__)
    params = list(sig.parameters.keys())[1:]  # skip self
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    kwargs: dict[str, Any] = {}
    cand: dict[str, Any] = {
        "orgs": orgs,
        "brains": brains,
        "swimmers": brains,
        "brains_v2": brains,
        "n_envs": n_envs,
        "mode": mode,
        "n_per_team": n_per_team,
    }

    proto_pair_keys = ("protocol_v", "team_protocols")
    proto_split_pairs = (("blue_proto", "red_proto"), ("protocol_blue", "protocol_red"))
    all_proto_keys = (*proto_pair_keys, "blue_proto", "red_proto", "protocol_blue", "protocol_red")

    if protocol_v is not None:
        if isinstance(protocol_v, (tuple, list)):
            assert len(protocol_v) == 2, f"protocol_v tuple/list must have length 2, got {protocol_v!r}"
            b_proto, r_proto = int(protocol_v[0]), int(protocol_v[1])
        else:
            b_proto = r_proto = int(protocol_v)

        cand["protocol_v"] = protocol_v
        cand["team_protocols"] = [b_proto, r_proto]
        cand["blue_proto"] = b_proto
        cand["red_proto"] = r_proto
        cand["protocol_blue"] = b_proto
        cand["protocol_red"] = r_proto

        if 2 in (b_proto, r_proto) and (has_var_kw or "brains_v2_legacy" in params):
            if not use_v2_swimmers:
                legacy_brains = brains
            else:
                _, legacy_brains = call_with_signature(team_env.load_organisms_and_brains, prefer_v2=False)
            cand["brains_v2_legacy"] = legacy_brains

        has_pair = any(k in params for k in proto_pair_keys)
        has_split = any((bk in params and rk in params) for bk, rk in proto_split_pairs)
        assert has_var_kw or has_pair or has_split, (
            f"VecTeamFluidEnvV4.__init__ has no matching protocol parameter for protocol_v={protocol_v!r} "
            f"(accepted params={params}; expected one of {proto_pair_keys} or {proto_split_pairs})"
        )

    for k, v in cand.items():
        if k in params:
            kwargs[k] = v

    if has_var_kw:
        kwargs.setdefault("orgs", orgs)
        if not any(k in kwargs for k in ("brains", "swimmers", "brains_v2")):
            kwargs["brains"] = brains
        for ck, cv in (("n_envs", n_envs), ("mode", mode), ("n_per_team", n_per_team)):
            kwargs.setdefault(ck, cv)
        if protocol_v is not None and not any(k in kwargs for k in all_proto_keys):
            kwargs["protocol_v"] = protocol_v

    return cls(**kwargs)


def reset_v4_env(
    env: Any,
    env_i: int,
    bot_ids: list[int] | np.ndarray,
    seed: int,
    scenario_id: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Reset one v4 environment (standard or tactical scenario 0..6)."""
    if scenario_id != 0 or hasattr(env, "reset_scenario"):
        fn = require_attr(env, ("reset_scenario", "reset_one"), "M1 F5 scenario reset")
        if scenario_id != 0 and fn.__name__ != "reset_scenario":
            sig = inspect.signature(fn)
            assert "scenario_id" in sig.parameters or "scenario" in sig.parameters, (
                "VecTeamFluidEnvV4 does not expose reset_scenario(env_i, bot_ids, scenario_id, seed)"
            )
        sig = inspect.signature(fn)
        pnames = list(sig.parameters.keys())
        if "scenario_id" in pnames:
            res = fn(env_i, bot_ids, scenario_id=scenario_id, seed=seed)
        elif "scenario" in pnames:
            res = fn(env_i, bot_ids, scenario=scenario_id, seed=seed)
        elif len(pnames) >= 4:
            res = fn(env_i, bot_ids, scenario_id, seed)
        else:
            res = fn(env_i, bot_ids, seed)
    else:
        res = env.reset_one(env_i, bot_ids, seed)

    if isinstance(res, tuple) and len(res) >= 2:
        return np.asarray(res[0]), np.asarray(res[1])
    obs = getattr(env, "obs", getattr(env, "obs_v4", None))
    gs = getattr(env, "g_state", getattr(env, "gstate", getattr(env, "gstate_v4", None)))
    assert obs is not None and gs is not None, "VecTeamFluidEnvV4 did not populate obs/g_state on reset"
    return np.asarray(obs[env_i]).copy(), np.asarray(gs[env_i]).copy()


def step_v4_env(
    env: Any,
    acts: np.ndarray,
    shaping_w: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Step VecTeamFluidEnvV4 and normalize output to (obs, gstate, rew, done, win, kickoff)."""
    fn = require_attr(env, ("step_v4", "step"), "M1 v4 step")
    res = call_with_signature(fn, acts, shaping_w=shaping_w)
    assert isinstance(res, tuple) and len(res) >= 5, (
        f"VecTeamFluidEnvV4.step must return >= 5-tuple, got {type(res)}"
    )
    obs, gstate, rew, done, win = res[:5]
    kickoff = res[5] if len(res) >= 6 else np.zeros_like(done)
    return (
        np.asarray(obs),
        np.asarray(gstate),
        np.asarray(rew),
        np.asarray(done),
        np.asarray(win),
        np.asarray(kickoff),
    )


def get_v4_stats(env: Any) -> np.ndarray:
    """Return 16-float per-env telemetry array from VecTeamFluidEnvV4."""
    fn = require_attr(env, ("stats_v4", "stats"), "M1 F7 16-float stats")
    st = np.asarray(fn(), dtype=np.float32)
    assert st.ndim == 2 and st.shape[1] == STATS_V4_DIM, (
        f"Expected stats shape (n_envs, {STATS_V4_DIM}), got {st.shape}"
    )
    return st


# ---------------------------------------------------------------------------
# M3 V4 Brains Public-Contract Wrappers
# ---------------------------------------------------------------------------

def load_v4_brain_class(arch: str) -> Any:
    brains_v4 = require_module("brains_v4", "M3 F13-F15 v4 brain module")
    if arch == "attn_v4":
        return require_attr(brains_v4, ("TypedEntityAttnGRU", "AttnV4Brain"), "M3 F13 Track A brain")
    if arch == "film_res_v4":
        return require_attr(brains_v4, ("SpeciesFiLMResGRU", "FiLMResV4Brain"), "M3 F14 Track B brain")
    raise ValueError(f"Unknown v4 arch: {arch}")


def instantiate_v4_brain(arch: str) -> Any:
    brains_v4 = require_module("brains_v4", "M3 F13-F15 v4 brain module")
    if hasattr(brains_v4, "build_brain_v4"):
        return call_with_signature(
            brains_v4.build_brain_v4,
            arch=arch,
            obs_dim=CORTEX_V4_OBS_DIM,
            gstate_dim=GLOBAL_V4_DIM,
            act_dim=CORTEX_V4_ACT_DIM,
            hidden=CORTEX_V4_HIDDEN,
        )
    cls = load_v4_brain_class(arch)
    return call_with_signature(
        cls,
        obs_dim=CORTEX_V4_OBS_DIM,
        gstate_dim=GLOBAL_V4_DIM,
        global_dim=GLOBAL_V4_DIM,
        act_dim=CORTEX_V4_ACT_DIM,
        hidden=CORTEX_V4_HIDDEN,
    )


def step_v4_brain_deterministic(brain: Any, x: Any, h: Any = None) -> tuple[Any, Any]:
    """Run one deterministic actor step and safely unpack (action_mean, h_next).

    Handles 2-tuple `(act, h_next)`, 3-tuple `(mean, log_std, h_next)`, or bare tensor.
    """
    if hasattr(brain, "act_deterministic"):
        res = brain.act_deterministic(x, h)
    elif hasattr(brain, "forward_actor"):
        res = brain.forward_actor(x, h)
    else:
        res = brain(x, h)
    if isinstance(res, tuple):
        if len(res) >= 2:
            return res[0], res[-1]
        return res[0], None
    return res, None


_EXPORT_PATH_PARAM_NAMES: tuple[str, ...] = (
    "path",
    "out_path",
    "filepath",
    "file_path",
    "output_path",
    "json_path",
)


def _invoke_brain_exporter(
    fn: Callable[..., Any],
    base_pos: tuple[Any, ...],
    out_path_str: str,
    meta_dict: dict[str, Any],
) -> Any:
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    remaining = params[len(base_pos):]
    kw_eligible = {
        p.name: p
        for p in remaining
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in remaining)
    has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in remaining)

    kw: dict[str, Any] = {}
    if "meta" in kw_eligible or has_var_kw:
        kw["meta"] = meta_dict

    matched_path_kw = next((name for name in _EXPORT_PATH_PARAM_NAMES if name in kw_eligible), None)
    if matched_path_kw is not None:
        kw[matched_path_kw] = out_path_str
        return fn(*base_pos, **kw)

    pos_candidates = [
        p
        for p in remaining
        if p.name != "meta"
        and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if pos_candidates or has_var_pos:
        return fn(*base_pos, out_path_str, **kw)

    return fn(*base_pos, **kw)


def export_v4_brain_json(brain: Any, out_path: Path, meta: dict[str, Any] | None = None) -> Path:
    """Export a v4 brain to compact float64 _r4 JSON using public brains_v4 exporter."""
    brains_v4 = require_module("brains_v4", "M3 F15 JSON exporter")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_dict = meta or {}
    if hasattr(brain, "export_json"):
        res = _invoke_brain_exporter(brain.export_json, (), str(out_path), meta_dict)
    else:
        fn = require_attr(brains_v4, ("export_brain_v4_json", "export_v4_json", "export_json"), "M3 F15 exporter")
        res = _invoke_brain_exporter(fn, (brain,), str(out_path), meta_dict)
    if not out_path.exists() and isinstance(res, dict):
        out_path.write_text(json.dumps(res), encoding="utf-8")
    assert out_path.exists(), f"Exporter did not write JSON file at {out_path}"
    return out_path


def load_v4_brain_from_json(json_path: Path) -> Any:
    """Reload a PyTorch v4 brain from an exported _r4 JSON file."""
    brains_v4 = require_module("brains_v4", "M3 F15 JSON loader")
    fn = require_attr(
        brains_v4,
        ("load_brain_v4_json", "load_v4_json", "load_from_json", "from_json"),
        "M3 F15 JSON loader",
    )
    res = fn(str(json_path))
    return res[0] if isinstance(res, tuple) else res


def save_v4_checkpoint(brain: Any, ckpt_path: Path, arch: str) -> Path:
    """Save a minimal PyTorch checkpoint compatible with brains_v4/arena_bench."""
    import torch

    ckpt_path = Path(ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 4,
        "arch": arch,
        "obs_dim": CORTEX_V4_OBS_DIM,
        "gstate_dim": GLOBAL_V4_DIM,
        "act_dim": CORTEX_V4_ACT_DIM,
        "hidden": CORTEX_V4_HIDDEN,
        "state_dict": brain.state_dict(),
        "model": brain.state_dict(),
    }
    torch.save(payload, str(ckpt_path))
    return ckpt_path


# ---------------------------------------------------------------------------
# Colab Notebook AST & Cell 4 Dry-Run Validator (No nbformat Required!)
# ---------------------------------------------------------------------------

def load_notebook_dict(nb_path: Path | dict[str, Any]) -> dict[str, Any]:
    if isinstance(nb_path, dict):
        return nb_path
    p = require_file(nb_path, "Colab notebook")
    data = json.loads(p.read_text(encoding="utf-8"))
    assert isinstance(data, dict), "Notebook root must be a JSON object"
    assert int(data.get("nbformat", 0)) >= 4, f"Expected nbformat >= 4, got {data.get('nbformat')!r}"
    assert isinstance(data.get("cells"), list) and len(data["cells"]) >= 1, "Notebook has no cells"
    return data


def strip_ipython_magics(source: str) -> str:
    """Replace IPython/Colab `!` shell lines and `%` magic lines with indentation-safe `pass`."""
    out_lines: list[str] = []
    in_shell_continuation = False
    for line in source.splitlines():
        stripped = line.lstrip()
        indent = line[: len(line) - len(stripped)]
        if in_shell_continuation:
            out_lines.append(f"{indent}# magic_cont")
            if not stripped.rstrip().endswith("\\"):
                in_shell_continuation = False
            continue
        if stripped.startswith("!") or stripped.startswith("%"):
            out_lines.append(f"{indent}pass  # stripped magic")
            if stripped.rstrip().endswith("\\"):
                in_shell_continuation = True
        else:
            out_lines.append(line)
    return "\n".join(out_lines) + "\n"


def compile_notebook_code_cells(nb_path_or_dict: Path | dict[str, Any]) -> list[str]:
    """Validate nbformat >= 4 and ast.parse every code cell after stripping magics."""
    nb = load_notebook_dict(nb_path_or_dict)
    code_sources: list[str] = []
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        raw = "".join(cell.get("source", []))
        cleaned = strip_ipython_magics(raw)
        try:
            ast.parse(cleaned, filename=f"colab_cell_{idx}.py")
        except SyntaxError as exc:
            raise AssertionError(
                f"Colab notebook code cell #{idx} failed ast.parse: {exc}\n"
                f"--- cleaned source ---\n{cleaned}"
            ) from exc
        code_sources.append(raw)
    assert len(code_sources) >= 1, "Notebook contains zero code cells"
    return code_sources


def find_packaging_cell_source(nb_path_or_dict: Path | dict[str, Any]) -> str:
    """Locate Cell 4 (the playoff & HTML packaging cell) in the notebook."""
    nb = load_notebook_dict(nb_path_or_dict)
    code_cells = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 1, "Notebook has no code cells"
    # Prefer cell mentioning build_team.mjs or playoff_result.json; else last code cell
    for src in reversed(code_cells):
        if "build_team.mjs" in src or "playoff_result.json" in src:
            return src
    return code_cells[-1]


def _extract_shell_commands_with_lines(src: str) -> list[tuple[int, str]]:
    """Return list of (1-indexed start_lineno, joined_command) for IPython `!` shell lines."""
    lines = src.splitlines()
    cmds: list[tuple[int, str]] = []
    i = 0
    while i < len(lines):
        stripped = lines[i].lstrip()
        if stripped.startswith("!"):
            start_lineno = i + 1
            parts = [stripped[1:].rstrip()]
            while parts[-1].endswith("\\") and i + 1 < len(lines):
                parts[-1] = parts[-1][:-1].rstrip()
                i += 1
                parts.append(lines[i].strip())
            cmds.append((start_lineno, " ".join(parts)))
        i += 1
    return cmds


def _parse_shell_brain_arg_expr(cmd_str: str) -> ast.expr:
    """Extract the dynamic --brain expression AST from a `!` build_team.mjs command."""
    try:
        tokens = shlex.split(cmd_str)
    except ValueError:
        tokens = cmd_str.split()
    brain_raw: str | None = None
    for idx, tok in enumerate(tokens):
        if tok == "--brain" and idx + 1 < len(tokens):
            brain_raw = tokens[idx + 1]
            break
        if tok.startswith("--brain="):
            brain_raw = tok.split("=", 1)[1]
            break
    assert brain_raw is not None, (
        f"Colab Cell 4 build_team.mjs command is missing --brain flag: {cmd_str!r}"
    )

    m_brace = re.search(r"\{([^{}]+)\}", brain_raw)
    if m_brace:
        expr_src = m_brace.group(1).strip()
        try:
            return ast.parse(expr_src, mode="eval").body
        except SyntaxError as exc:
            raise AssertionError(
                f"Invalid Python expression {{{expr_src}}} in Cell 4 --brain argument: {cmd_str!r}"
            ) from exc

    m_dollar = re.search(r"(?<!\$)\$\{([A-Za-z_][A-Za-z0-9_]*)\}|(?<!\$)\$([A-Za-z_][A-Za-z0-9_]*)", brain_raw)
    if m_dollar:
        var_name = m_dollar.group(1) or m_dollar.group(2)
        return ast.Name(id=var_name, ctx=ast.Load())

    raise AssertionError(
        f"Colab Cell 4 build_team.mjs passes hardcoded literal --brain {brain_raw!r} "
        f"(must dynamically pass winner_json from playoff_result.json!)"
    )


def _extract_python_call_brain_expr(call_node: ast.Call) -> ast.expr | None:
    """If call_node is subprocess.*/os.system invoking build_team.mjs, return its --brain AST expr."""
    func = call_node.func
    fn_name = ""
    if isinstance(func, ast.Attribute):
        fn_name = func.attr
    elif isinstance(func, ast.Name):
        fn_name = func.id
    if fn_name not in ("run", "check_call", "call", "check_output", "Popen", "system"):
        return None
    if not call_node.args:
        return None
    arg0 = call_node.args[0]

    # Case A: subprocess.run(['node', 'scripts/build_team.mjs', '--brain', expr, ...])
    if isinstance(arg0, (ast.List, ast.Tuple)):
        elts = list(arg0.elts)
        mentions_builder = any(
            isinstance(e, ast.Constant) and isinstance(e.value, str) and "build_team.mjs" in e.value
            for e in elts
        )
        if not mentions_builder:
            return None
        for idx, e in enumerate(elts):
            if isinstance(e, ast.Constant) and e.value == "--brain" and idx + 1 < len(elts):
                val = elts[idx + 1]
                assert not (isinstance(val, ast.Constant) and isinstance(val.value, str)), (
                    f"Colab Cell 4 subprocess call hardcodes literal --brain {val.value!r}"
                )
                return val
            if isinstance(e, ast.JoinedStr):
                lit = "".join(p.value for p in e.values if isinstance(p, ast.Constant) and isinstance(p.value, str))
                if "--brain=" in lit:
                    fvals = [p.value for p in e.values if isinstance(p, ast.FormattedValue)]
                    assert fvals, "Colab Cell 4 subprocess --brain= f-string has no dynamic expression"
                    return fvals[0]
            if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Add):
                if isinstance(e.left, ast.Constant) and e.left.value == "--brain=":
                    assert not isinstance(e.right, ast.Constant), (
                        f"Colab Cell 4 subprocess call hardcodes --brain={e.right.value!r}"
                    )
                    return e.right
        raise AssertionError("Colab Cell 4 subprocess build_team.mjs invocation is missing dynamic --brain argument")

    # Case B: f-string command e.g. os.system(f"node scripts/build_team.mjs --brain {best_json} ...")
    if isinstance(arg0, ast.JoinedStr):
        joined_lit = "".join(
            p.value for p in arg0.values if isinstance(p, ast.Constant) and isinstance(p.value, str)
        )
        if "build_team.mjs" not in joined_lit:
            return None
        expect_brain_val = False
        for part in arg0.values:
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                expect_brain_val = bool(re.search(r"(?:^|\s)--brain(?:=|\s+)['\"]?$", part.value))
            elif isinstance(part, ast.FormattedValue):
                if expect_brain_val:
                    return part.value
                expect_brain_val = False
        raise AssertionError("Colab Cell 4 f-string build_team.mjs invocation is missing dynamic --brain expression")

    # Case C: plain literal string command
    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str) and "build_team.mjs" in arg0.value:
        raise AssertionError(
            f"Colab Cell 4 passes hardcoded literal string to {fn_name}(): {arg0.value!r}"
        )
    return None


def check_cell4_no_hardcoded_track_a(nb_path_or_dict: Path | dict[str, Any]) -> None:
    """AST + branch-aware dataflow check that Cell 4 packages playoff_result.json['winner_json']."""
    src = find_packaging_cell_source(nb_path_or_dict)
    cleaned = strip_ipython_magics(src)
    try:
        tree = ast.parse(cleaned, filename="colab_cell4.py")
    except SyntaxError as exc:
        raise AssertionError(f"Colab Cell 4 failed ast.parse: {exc}") from exc

    shell_cmds = _extract_shell_commands_with_lines(src)
    shell_build_by_line: dict[int, tuple[str, ast.expr]] = {}
    for lineno, cmd_str in shell_cmds:
        assert "gpu_2v2_attn_best.json" not in cmd_str, (
            f"Colab Cell 4 shell command contains forbidden legacy hardcoded Track A file: {cmd_str!r}"
        )
        if "build_team.mjs" in cmd_str:
            shell_build_by_line[lineno] = (cmd_str, _parse_shell_brain_arg_expr(cmd_str))

    # Collect executable Python strings & verify no legacy hardcoded Track A file or comment-only stubs
    exec_strings: list[str] = []
    has_playoff_exec = False
    has_winner_json_access = False

    def _walk_non_docstring(node: ast.AST) -> None:
        nonlocal has_playoff_exec, has_winner_json_access
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return  # Skip standalone string statements / docstrings
        if isinstance(node, ast.If) and isinstance(node.test, ast.Constant):
            active_stmts = node.body if node.test.value else node.orelse
            for s in active_stmts:
                _walk_non_docstring(s)
            return
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            exec_strings.append(node.value)
            assert "gpu_2v2_attn_best.json" not in node.value, (
                f"Colab Cell 4 contains forbidden legacy hardcoded Track A literal: {node.value!r}"
            )
            if "playoff_result.json" in node.value:
                has_playoff_exec = True
        elif isinstance(node, ast.Name) and node.id == "PLAYOFF_JSON":
            has_playoff_exec = True
        elif isinstance(node, ast.Subscript):
            sl = node.slice
            if isinstance(sl, ast.Constant) and sl.value == "winner_json":
                has_winner_json_access = True
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get":
            if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "winner_json":
                has_winner_json_access = True
        for child in ast.iter_child_nodes(node):
            _walk_non_docstring(child)

    _walk_non_docstring(tree)

    assert has_playoff_exec, (
        "Colab Cell 4 must read winner metadata from 'playoff_result.json' in executable Python code "
        "(comments/docstrings do not count; F23)"
    )
    assert has_winner_json_access, (
        "Colab Cell 4 must index or .get('winner_json') from loaded playoff_result.json in executable code (F23)"
    )

    def _names_in(node: ast.AST) -> set[str]:
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}

    def _expr_reads_playoff(node: ast.AST, p_vars: set[str]) -> bool:
        for n in ast.walk(node):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and "playoff_result.json" in n.value:
                return True
            if isinstance(n, ast.Name) and (n.id == "PLAYOFF_JSON" or n.id in p_vars):
                return True
        return False

    def _expr_reads_winner_json(node: ast.AST, p_vars: set[str], w_vars: set[str]) -> bool:
        for n in ast.walk(node):
            if isinstance(n, ast.Name) and n.id in w_vars:
                return True
            if isinstance(n, ast.Subscript):
                sl = n.slice
                if isinstance(sl, ast.Constant) and sl.value == "winner_json" and _expr_reads_playoff(n.value, p_vars):
                    return True
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "get":
                if (
                    n.args
                    and isinstance(n.args[0], ast.Constant)
                    and n.args[0].value == "winner_json"
                    and _expr_reads_playoff(n.func.value, p_vars)
                ):
                    return True
        return False

    def _extract_target_names(target: ast.AST) -> list[str]:
        if isinstance(target, ast.Name):
            return [target.id]
        if isinstance(target, (ast.Tuple, ast.List)):
            names: list[str] = []
            for elt in target.elts:
                names.extend(_extract_target_names(elt))
            return names
        return []

    def _assign_pair(
        target: ast.AST,
        value: ast.AST,
        p_vars: set[str],
        w_vars: set[str],
        overwrites: dict[str, str],
    ) -> None:
        if (
            isinstance(target, (ast.Tuple, ast.List))
            and isinstance(value, (ast.Tuple, ast.List))
            and len(target.elts) == len(value.elts)
        ):
            for t_elt, v_elt in zip(target.elts, value.elts):
                _assign_pair(t_elt, v_elt, p_vars, w_vars, overwrites)
            return
        names = _extract_target_names(target)
        is_winner = _expr_reads_winner_json(value, p_vars, w_vars)
        is_playoff = _expr_reads_playoff(value, p_vars)
        val_src = ast.unparse(value)
        for nm in names:
            if is_winner:
                w_vars.add(nm)
                overwrites.pop(nm, None)
            elif is_playoff:
                p_vars.add(nm)
                w_vars.discard(nm)
                overwrites.pop(nm, None)
            else:
                if nm in w_vars or nm in ("best_json", "winner_json"):
                    overwrites[nm] = val_src
                w_vars.discard(nm)

    invocations_checked: list[bool] = []

    def _check_brain_expr_at_site(
        brain_expr: ast.expr,
        p_vars: set[str],
        w_vars: set[str],
        overwrites: dict[str, str],
        desc: str,
    ) -> None:
        used_names = _names_in(brain_expr)
        assert "TRACK_A_JSON" not in used_names, (
            f"Colab Cell 4 {desc} directly references TRACK_A_JSON instead of playoff winner_json"
        )
        ok_winner = _expr_reads_winner_json(brain_expr, p_vars, w_vars)
        invocations_checked.append(ok_winner)
        if p_vars and not ok_winner:
            ow_notes = [f"{nm} overwritten with {overwrites[nm]}" for nm in sorted(used_names) if nm in overwrites]
            hint = f" ({'; '.join(ow_notes)})" if ow_notes else ""
            raise AssertionError(
                f"Colab Cell 4 {desc} --brain expression {ast.unparse(brain_expr)!r} is NOT derived from "
                f"playoff_result.json['winner_json']{hint}"
            )

    def _eval_stmts(
        stmts: list[ast.stmt],
        p_vars: set[str],
        w_vars: set[str],
        overwrites: dict[str, str],
    ) -> tuple[set[str], set[str], dict[str, str]]:
        p_cur = set(p_vars)
        w_cur = set(w_vars)
        ow_cur = dict(overwrites)
        for stmt in stmts:
            # Check stripped `!node scripts/build_team.mjs` placeholder at this lineno
            if isinstance(stmt, ast.Pass) and stmt.lineno in shell_build_by_line:
                cmd_str, brain_expr = shell_build_by_line[stmt.lineno]
                _check_brain_expr_at_site(brain_expr, p_cur, w_cur, ow_cur, f"shell `{cmd_str}`")
                continue

            # Check Python subprocess.*/os.system calls inside non-compound statements
            # (compound statements are scanned sequentially when recursing into their active branches)
            if not isinstance(stmt, (ast.If, ast.With, ast.Try, ast.For, ast.While)):
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.Call):
                        py_brain_expr = _extract_python_call_brain_expr(sub)
                        if py_brain_expr is not None:
                            _check_brain_expr_at_site(
                                py_brain_expr, p_cur, w_cur, ow_cur, f"Python call `{ast.unparse(sub)}`"
                            )

            if isinstance(stmt, ast.Assign):
                for tgt in stmt.targets:
                    _assign_pair(tgt, stmt.value, p_cur, w_cur, ow_cur)
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                _assign_pair(stmt.target, stmt.value, p_cur, w_cur, ow_cur)
            elif isinstance(stmt, ast.With):
                p_with = set(p_cur)
                w_with = set(w_cur)
                for item in stmt.items:
                    if item.optional_vars is not None and _expr_reads_playoff(item.context_expr, p_with):
                        for nm in _extract_target_names(item.optional_vars):
                            p_with.add(nm)
                p_cur, w_cur, ow_cur = _eval_stmts(stmt.body, p_with, w_with, ow_cur)
            elif isinstance(stmt, ast.If):
                if isinstance(stmt.test, ast.Constant) and not stmt.test.value:
                    p_cur, w_cur, ow_cur = _eval_stmts(stmt.orelse, p_cur, w_cur, ow_cur)
                elif isinstance(stmt.test, ast.Constant) and stmt.test.value:
                    p_cur, w_cur, ow_cur = _eval_stmts(stmt.body, p_cur, w_cur, ow_cur)
                else:
                    p_b, w_b, ow_b = _eval_stmts(stmt.body, set(p_cur), set(w_cur), dict(ow_cur))
                    p_e, w_e, ow_e = _eval_stmts(stmt.orelse, set(p_cur), set(w_cur), dict(ow_cur))
                    p_cur = p_b | p_e
                    w_cur = w_b | w_e
                    # Propagate overwrite diagnostics for variables not preserved as winner_vars in any branch
                    merged_ow = dict(ow_cur)
                    for k, v in {**ow_b, **ow_e}.items():
                        if k not in w_cur:
                            merged_ow[k] = v
                    ow_cur = merged_ow
            elif isinstance(stmt, ast.Try):
                p_t, w_t, ow_t = _eval_stmts(stmt.body, set(p_cur), set(w_cur), dict(ow_cur))
                p_cur, w_cur, ow_cur = p_t, w_t, ow_t
                if stmt.finalbody:
                    p_cur, w_cur, ow_cur = _eval_stmts(stmt.finalbody, p_cur, w_cur, ow_cur)
            elif isinstance(stmt, (ast.For, ast.While)):
                p_cur, w_cur, ow_cur = _eval_stmts(stmt.body, p_cur, w_cur, ow_cur)
        return p_cur, w_cur, ow_cur

    _eval_stmts(tree.body, set(), set(), {})

    assert len(invocations_checked) > 0, (
        "Colab Cell 4 must invoke build_team.mjs with a dynamic --brain argument (F16/F23)"
    )
    assert any(invocations_checked), (
        "Colab Cell 4 build_team.mjs invocation did not pass a --brain path derived from "
        "playoff_result.json['winner_json'] (F23)"
    )


def _rewrite_cell4_for_sandbox(src: str, sandbox_dir: Path, build_real_html: bool) -> str:
    """Convert Cell 4 shell magics into safe sandboxed Python calls supporting `{expr}` and `$var`."""
    lines = src.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.lstrip()
        indent = line[: len(line) - len(stripped)]
        if stripped.startswith("!"):
            cmd_parts = [stripped[1:].rstrip()]
            while cmd_parts[-1].endswith("\\") and i + 1 < len(lines):
                cmd_parts[-1] = cmd_parts[-1][:-1].rstrip()
                i += 1
                cmd_parts.append(lines[i].strip())
            full_cmd = " ".join(cmd_parts)
            if "arena_bench.py" in full_cmd or "team_strip.py" in full_cmd:
                out.append(f"{indent}pass  # arena_bench/team_strip stubbed for synthetic playoff_result.json dry-run")
            elif "build_team.mjs" in full_cmd:
                out.append(f"{indent}_run_shell_build({full_cmd!r}, locals())")
            else:
                out.append(f"{indent}pass  # skipped shell command: {full_cmd[:60]}")
        elif stripped.startswith("%"):
            out.append(f"{indent}pass  # skipped line magic")
        else:
            out.append(line)
        i += 1
    return "\n".join(out) + "\n"


def run_cell4_packaging_dry_run(
    nb_path_or_dict: Path | dict[str, Any],
    sandbox_dir: Path,
    playoff_data: dict[str, Any] | None,
    track_a_json: Path | None = None,
    track_b_json: Path | None = None,
    build_real_html: bool = False,
    write_corrupt_playoff: str | None = None,
) -> dict[str, Any]:
    """Execute Colab Cell 4's selection & packaging code inside an isolated sandbox.

    Supports both IPython `!` shell invocations (`{expr}`, `$var`, `${var}`) and Python
    `subprocess.run`/`check_call`/`call`/`check_output`/`os.system` invocations without
    ever mutating tracked repo files or Google Drive.
    """
    sandbox_dir = Path(sandbox_dir).resolve()
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("dist", "trained", "rl/ckpts"):
        (sandbox_dir / sub).mkdir(parents=True, exist_ok=True)

    playoff_path = sandbox_dir / "playoff_result.json"
    if write_corrupt_playoff is not None:
        playoff_path.write_text(write_corrupt_playoff, encoding="utf-8")
    elif playoff_data is not None:
        playoff_path.write_text(json.dumps(playoff_data, indent=2), encoding="utf-8")

    if build_real_html:
        baseline_src = FLUID_TRAINED_DIR / "baseline_v2_cortex.json"
        if baseline_src.exists():
            shutil.copy(baseline_src, sandbox_dir / "trained" / "baseline_v2_cortex.json")

    src = find_packaging_cell_source(nb_path_or_dict)
    py_code = _rewrite_cell4_for_sandbox(src, sandbox_dir, build_real_html=build_real_html)

    built_html_paths: list[Path] = []
    chosen_brain_paths: list[str] = []

    orig_run = subprocess.run
    orig_check_call = subprocess.check_call
    orig_call = subprocess.call
    orig_check_output = subprocess.check_output
    orig_os_system = os.system

    def _extract_flag(tokens: list[str], flag: str) -> str | None:
        for idx, tok in enumerate(tokens):
            if tok == flag and idx + 1 < len(tokens):
                return tokens[idx + 1]
            if tok.startswith(flag + "="):
                return tok.split("=", 1)[1]
        return None

    def _tokenize_cmd(cmd: str | Sequence[str]) -> list[str]:
        if isinstance(cmd, str):
            return shlex.split(cmd)
        return [str(c) for c in cmd]

    def _run_mock_build(cmd: str | Sequence[str]) -> None:
        tokens = _tokenize_cmd(cmd)
        brain_arg = _extract_flag(tokens, "--brain")
        out_arg = _extract_flag(tokens, "--out") or "dist/fluid_team.html"
        assert brain_arg is not None, f"Cell 4 build_team.mjs command missing --brain flag: {cmd!r}"
        brain_p = Path(brain_arg)
        if not brain_p.is_absolute():
            brain_p = sandbox_dir / brain_p
        assert brain_p.exists(), f"Cell 4 passed nonexistent --brain path: {brain_p}"
        brain_obj = json.loads(brain_p.read_text(encoding="utf-8"))
        out_p = Path(out_arg)
        if not out_p.is_absolute():
            out_p = sandbox_dir / out_p
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            f"<!doctype html><script>globalThis.__TEAM_CORTEX = {json.dumps(brain_obj)};</script>",
            encoding="utf-8",
        )
        chosen_brain_paths.append(str(brain_p))
        built_html_paths.append(out_p)

    def _run_sandbox_build(cmd: str | Sequence[str]) -> None:
        from fluid.e2e_tests.helpers.browser_bridge import (
            TRACKED_DIST_HTML,
            _file_fingerprint,
            assert_build_team_supports_out,
        )

        build_script = assert_build_team_supports_out()
        tokens = _tokenize_cmd(cmd)
        brain_arg = _extract_flag(tokens, "--brain")
        out_arg = _extract_flag(tokens, "--out") or "dist/fluid_team.html"
        baseline_arg = _extract_flag(tokens, "--baseline")
        assert brain_arg is not None, f"Cell 4 build_team.mjs command missing --brain flag: {cmd!r}"
        brain_p = Path(brain_arg)
        if not brain_p.is_absolute():
            brain_p = sandbox_dir / brain_p
        assert brain_p.exists(), f"Cell 4 passed nonexistent --brain path: {brain_p}"
        out_p = Path(out_arg)
        if not out_p.is_absolute():
            out_p = sandbox_dir / out_p
        assert out_p.resolve() != TRACKED_DIST_HTML, (
            f"Cell 4 dry-run refused to overwrite tracked {TRACKED_DIST_HTML}"
        )
        out_p.parent.mkdir(parents=True, exist_ok=True)
        real_cmd = [NODE_BIN, str(build_script), "--brain", str(brain_p), "--out", str(out_p)]
        if baseline_arg:
            bp = Path(baseline_arg)
            if not bp.is_absolute():
                bp = (sandbox_dir / bp) if (sandbox_dir / bp).exists() else (FLUID_DIR / bp)
            real_cmd.extend(["--baseline", str(bp)])
        before_fp = _file_fingerprint(TRACKED_DIST_HTML)
        proc = orig_run(real_cmd, cwd=str(FLUID_DIR), text=True, capture_output=True, timeout=30)
        after_fp = _file_fingerprint(TRACKED_DIST_HTML)
        assert after_fp == before_fp, (
            f"build_team.mjs mutated tracked {TRACKED_DIST_HTML} despite --out {out_p}!"
        )
        assert proc.returncode == 0, (
            f"Real build_team.mjs failed during Cell 4 dry-run (rc={proc.returncode}):\n"
            f"stderr={proc.stderr}\nstdout={proc.stdout}"
        )
        chosen_brain_paths.append(str(brain_p))
        built_html_paths.append(out_p)

    ns: dict[str, Any] = {
        "__name__": "__main__",
        "TRACK": "both",
        "SQUAD_2V2": "16,18",
        "SAVE_TO_DRIVE": False,
        "DRIVE_DIR": str(sandbox_dir / "drive_unused"),
        "PLAYOFF_JSON": str(playoff_path),
        "_run_mock_build": _run_mock_build,
        "_run_sandbox_build": _run_sandbox_build,
    }
    if track_a_json is not None:
        ns["TRACK_A_JSON"] = str(track_a_json)
    if track_b_json is not None:
        ns["TRACK_B_JSON"] = str(track_b_json)

    def _expand_ipython_cmd(cmd_template: str, local_ns: dict[str, Any]) -> str:
        env_ns = {**ns, **local_ns}

        def _sub_dollar(m: re.Match[str]) -> str:
            name = m.group(1) or m.group(2)
            if name in env_ns:
                return str(env_ns[name])
            if name in os.environ:
                return os.environ[name]
            return m.group(0)

        expanded = re.sub(
            r"(?<!\$)\$\{([A-Za-z_][A-Za-z0-9_]*)\}|(?<!\$)\$([A-Za-z_][A-Za-z0-9_]*)",
            _sub_dollar,
            cmd_template,
        )

        def _sub_brace(m: re.Match[str]) -> str:
            expr = m.group(1)
            return str(eval(expr, ns, local_ns))

        return re.sub(r"\{([^{}]+)\}", _sub_brace, expanded)

    def _run_shell_build(cmd_template: str, local_ns: dict[str, Any]) -> None:
        expanded = _expand_ipython_cmd(cmd_template, local_ns)
        if build_real_html:
            _run_sandbox_build(expanded)
        else:
            _run_mock_build(expanded)

    ns["_run_shell_build"] = _run_shell_build

    def _sandbox_run(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        tokens = _tokenize_cmd(cmd) if isinstance(cmd, (str, list, tuple)) else [str(cmd)]
        joined = " ".join(tokens)
        if "arena_bench.py" in joined or "team_strip.py" in joined:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if "build_team.mjs" in joined:
            if build_real_html:
                _run_sandbox_build(tokens)
            else:
                _run_mock_build(tokens)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return orig_run(cmd, *args, **kwargs)

    def _sandbox_check_call(cmd: Any, *args: Any, **kwargs: Any) -> int:
        res = _sandbox_run(cmd, *args, **kwargs)
        if res.returncode != 0:
            raise subprocess.CalledProcessError(res.returncode, cmd)
        return 0

    def _sandbox_call(cmd: Any, *args: Any, **kwargs: Any) -> int:
        res = _sandbox_run(cmd, *args, **kwargs)
        return int(res.returncode)

    def _sandbox_check_output(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        res = _sandbox_run(cmd, *args, **kwargs)
        if res.returncode != 0:
            raise subprocess.CalledProcessError(res.returncode, cmd, output=res.stdout, stderr=res.stderr)
        return res.stdout if kwargs.get("text") or kwargs.get("universal_newlines") else (
            res.stdout.encode("utf-8") if isinstance(res.stdout, str) else res.stdout
        )

    def _sandbox_os_system(cmd: str) -> int:
        res = _sandbox_run(cmd)
        return int(res.returncode)

    prev_cwd = os.getcwd()
    try:
        subprocess.run = _sandbox_run  # type: ignore[assignment]
        subprocess.check_call = _sandbox_check_call  # type: ignore[assignment]
        subprocess.call = _sandbox_call  # type: ignore[assignment]
        subprocess.check_output = _sandbox_check_output  # type: ignore[assignment]
        os.system = _sandbox_os_system  # type: ignore[assignment]
        os.chdir(str(sandbox_dir))
        exec(compile(py_code, "colab_cell4_sandbox.py", "exec"), ns)
    finally:
        subprocess.run = orig_run  # type: ignore[assignment]
        subprocess.check_call = orig_check_call  # type: ignore[assignment]
        subprocess.call = orig_call  # type: ignore[assignment]
        subprocess.check_output = orig_check_output  # type: ignore[assignment]
        os.system = orig_os_system  # type: ignore[assignment]
        os.chdir(prev_cwd)

    out_html = built_html_paths[-1] if built_html_paths else None
    embedded_cortex = None
    if out_html and out_html.exists():
        html_txt = out_html.read_text(encoding="utf-8")
        decoder = json.JSONDecoder()
        for m in re.finditer(r"__TEAM_CORTEX\s*=\s*", html_txt):
            try:
                obj, _ = decoder.raw_decode(html_txt, m.end())
                if isinstance(obj, dict):
                    embedded_cortex = obj
                    break
            except json.JSONDecodeError:
                continue

    return {
        "out_html": out_html,
        "chosen_brain_paths": chosen_brain_paths,
        "embedded_cortex": embedded_cortex,
        "locals": ns,
    }
