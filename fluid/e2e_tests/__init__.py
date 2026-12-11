"""Independent Opaque-Box E2E Test Suite for BattleBench Fluid 2v2 Rework.

Derived exclusively from ORIGINAL_REQUEST.md and PROJECT.md § 4 & § 6.
Zero reliance on private M1-M5 implementation internals.
"""

from __future__ import annotations

ALL_FEATURES: tuple[str, ...] = tuple(f"F{i}" for i in range(1, 26))

FEATURE_AREAS: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G")

AREA_NAMES: dict[str, str] = {
    "A": "Engine Core & Rules (F1, F2, F5, F6, F7, F8)",
    "B": "V4 Obs, Action Bus, Parity & Browser Viewer (F3, F4, F9)",
    "C": "Agile Swimmers & Certification (F10, F11, F12)",
    "D": "V4 Brains, _r4 Export, JS Cortex & Bundler (F13, F14, F15, F16)",
    "E": "Scripted Anchors, Strict-Win Scoring & 4-Pillar League (F17, F18, F19)",
    "F": "3-Stage Curriculum Trainer, Eval Suite & Playoff (F20, F21)",
    "G": "Visual QA Harness, Colab Notebook, Guide & Pilot Artifacts (F22, F23, F24, F25)",
}

FEATURE_AREA_MAP: dict[str, str] = {
    "F1": "A",
    "F2": "A",
    "F3": "B",
    "F4": "B",
    "F5": "A",
    "F6": "A",
    "F7": "A",
    "F8": "A",
    "F9": "B",
    "F10": "C",
    "F11": "C",
    "F12": "C",
    "F13": "D",
    "F14": "D",
    "F15": "D",
    "F16": "D",
    "F17": "E",
    "F18": "E",
    "F19": "E",
    "F20": "F",
    "F21": "F",
    "F22": "G",
    "F23": "G",
    "F24": "G",
    "F25": "G",
}

FEATURE_TITLES: dict[str, str] = {
    "F1": "Unified Rust<->JS Match Rules & Cadence",
    "F2": "Strict Draws-as-Loss Terminal Payoff",
    "F3": "V4 Typed Full-Field 2v2 Obs & Global State",
    "F4": "V4 11D Residual-Hybrid Action Bus & True Braking",
    "F5": "Multi-Mode Curriculum & 6 Tactical Scenarios in Rust",
    "F6": "Potential-Based & Anti-Clumping/Unstuck Shaping",
    "F7": "Persistent rayon Thread Pool & 16-Float tvec_stats",
    "F8": "Legacy v2 Baseline Compatibility Mode",
    "F9": "Browser Viewer Kickoff Fix & Draw-as-Loss Telemetry",
    "F10": "Unified core_team Stage-1 Agility Swimmer Trainer",
    "F11": "Automated Swimmer Polarity & Agility Certifier",
    "F12": "Certified *_s1_v2.json Swimmer Weights",
    "F13": "Track A Brain: TypedEntityAttnGRU (attn_v4)",
    "F14": "Track B Brain: SpeciesFiLMResGRU (film_res_v4)",
    "F15": "Compact Float64 _r4 JSON Export & JS cortex.js Parity",
    "F16": "Flexible Browser HTML Bundler (build_team.mjs)",
    "F17": "Deterministic Scripted Heuristic Anchors",
    "F18": "Universal Strict Win Rate & Payoff Matrix",
    "F19": "4-Pillar Anti-Local-Maxima & Paradigm-Shift Engine",
    "F20": "3-Stage Auto-Gated Curriculum Trainer (train_team_v4.py)",
    "F21": "4-Tier Quantitative Eval Suite & Auto-Playoff",
    "F22": "Upgraded Visual QA Strip Harness (team_strip.py)",
    "F23": "Fixed & Verified Colab L4/A100 GPU Notebook",
    "F24": "Theory, Architecture Debate & User Guide",
    "F25": "Local Verified Pilot Run + Rendered Visual QA Strips",
}
