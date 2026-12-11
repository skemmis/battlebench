"""Single-command CLI runner and 3-way Python environment bootstrapper for fluid/e2e_tests.

Invocable via BOTH:
  /home/antigravity/skemmis/battlebench/contraptions/rl/.venv/bin/python -m fluid.e2e_tests.run_e2e --tier <1|2|3|4|all>
  python3 -m fluid.e2e_tests.run_e2e --tier <1|2|3|4|all>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

E2E_DIR = Path(__file__).resolve().parent
FLUID_DIR = E2E_DIR.parent
REPO_ROOT = FLUID_DIR.parent
FLUID_RL_DIR = FLUID_DIR / "rl"

VENV_PYTHON = REPO_ROOT / "contraptions" / "rl" / ".venv" / "bin" / "python"
PIPX_PYTEST_SITE = Path("/opt/pipx/venvs/pytest/lib/python3.12/site-packages")
SYS_PYTHON_SITE = Path("/opt/pyenv/versions/3.12.16/lib/python3.12/site-packages")

TIER_DIRS: dict[str, Path] = {
    "1": E2E_DIR / "tier1_features",
    "2": E2E_DIR / "tier2_boundaries",
    "3": E2E_DIR / "tier3_combinations",
    "4": E2E_DIR / "tier4_scenarios",
}
SELFCHECK_DIR = E2E_DIR / "selfcheck"


def _bootstrap_runtime() -> None:
    """Auto-unify the 3-way Python runtime (torch venv + pipx pytest + system site)."""
    has_torch = importlib.util.find_spec("torch") is not None
    has_numpy = importlib.util.find_spec("numpy") is not None

    if (not has_torch or not has_numpy) and VENV_PYTHON.exists() and os.environ.get("_E2E_BOOTSTRAPPED") != "1":
        env = os.environ.copy()
        env["_E2E_BOOTSTRAPPED"] = "1"
        py_parts: list[str] = [str(REPO_ROOT), str(FLUID_RL_DIR)]
        if PIPX_PYTEST_SITE.exists():
            py_parts.append(str(PIPX_PYTEST_SITE))
        if SYS_PYTHON_SITE.exists():
            py_parts.append(str(SYS_PYTHON_SITE))
        if env.get("PYTHONPATH"):
            py_parts.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(py_parts)
        os.execve(
            str(VENV_PYTHON),
            [str(VENV_PYTHON), "-m", "fluid.e2e_tests.run_e2e", *sys.argv[1:]],
            env,
        )

    extra_paths: list[str] = [str(REPO_ROOT), str(FLUID_RL_DIR)]
    if importlib.util.find_spec("pytest") is None and PIPX_PYTEST_SITE.exists():
        extra_paths.append(str(PIPX_PYTEST_SITE))
    if (
        importlib.util.find_spec("playwright") is None or importlib.util.find_spec("PIL") is None
    ) and SYS_PYTHON_SITE.exists():
        extra_paths.append(str(SYS_PYTHON_SITE))

    for p in reversed(extra_paths):
        if p not in sys.path:
            sys.path.insert(0, p)

    existing_pp = os.environ.get("PYTHONPATH", "")
    merged = [p for p in extra_paths if p not in existing_pp.split(os.pathsep)]
    if merged:
        os.environ["PYTHONPATH"] = os.pathsep.join(merged + ([existing_pp] if existing_pp else []))


_bootstrap_runtime()

import pytest  # noqa: E402
from fluid.e2e_tests import ALL_FEATURES, AREA_NAMES, FEATURE_AREAS  # noqa: E402


class _CollectionAndReportPlugin:
    """In-process pytest plugin for --list coverage auditing and --json-report telemetry."""

    def __init__(self, area_filter: str | None = None, feature_filter: str | None = None) -> None:
        self.area_filter = area_filter.upper() if area_filter else None
        self.feature_filter = feature_filter.upper() if feature_filter else None
        self.collected_items: list[dict[str, Any]] = []
        self.outcomes: dict[str, dict[str, Any]] = {}
        self.item_meta: dict[str, dict[str, Any]] = {}
        self.extra_teardown_errors: list[str] = []

    def _extract_meta(self, item: pytest.Item) -> dict[str, Any]:
        tiers: list[str] = []
        for t in ("tier1", "tier2", "tier3", "tier4", "selfcheck"):
            if item.get_closest_marker(t) is not None:
                tiers.append(t)
        areas: list[str] = []
        for m in item.iter_markers(name="area"):
            for a in m.args:
                areas.append(str(a).upper())
        features: list[str] = []
        for m in item.iter_markers(name="feature"):
            for f in m.args:
                features.append(str(f).upper())
        return {
            "nodeid": item.nodeid,
            "name": item.name,
            "tiers": tiers,
            "areas": areas,
            "features": features,
        }

    def pytest_collection_modifyitems(self, config: pytest.Config, items: list[pytest.Item]) -> None:
        kept: list[pytest.Item] = []
        deselected: list[pytest.Item] = []
        for item in items:
            meta = self._extract_meta(item)
            ok = True
            if self.area_filter and self.area_filter not in meta["areas"]:
                ok = False
            if self.feature_filter and self.feature_filter not in meta["features"]:
                ok = False
            if ok:
                kept.append(item)
                self.item_meta[item.nodeid] = meta
            else:
                deselected.append(item)
        if deselected:
            config.hook.pytest_deselected(items=deselected)
            items[:] = kept

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        self.collected_items = []
        for item in session.items:
            meta = self.item_meta.get(item.nodeid) or self._extract_meta(item)
            self.item_meta[item.nodeid] = meta
            self.collected_items.append(meta)

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        nid = report.nodeid
        dur = round(float(getattr(report, "duration", 0.0)), 4)
        if report.when == "call" or (report.when == "setup" and (report.failed or report.skipped)):
            outcome = "error" if (report.when == "setup" and report.failed) else report.outcome
            self.outcomes[nid] = {
                "nodeid": nid,
                "outcome": outcome,
                "duration_s": dur,
                "meta": self.item_meta.get(nid, {}),
            }
        elif report.when == "teardown" and report.failed:
            prev = self.outcomes.get(nid)
            if prev is None or prev["outcome"] in ("passed", "skipped"):
                self.outcomes[nid] = {
                    "nodeid": nid,
                    "outcome": "error",
                    "duration_s": round((prev["duration_s"] if prev else 0.0) + dur, 4),
                    "teardown_error": True,
                    "meta": self.item_meta.get(nid, {}),
                }
            else:
                prev["teardown_error"] = True
                prev["duration_s"] = round(prev["duration_s"] + dur, 4)
                if prev["outcome"] == "failed":
                    self.extra_teardown_errors.append(nid)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m fluid.e2e_tests.run_e2e",
        description="BattleBench Fluid 2v2 Opaque-Box 4-Tier E2E Test Runner",
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--tier",
        choices=("1", "2", "3", "4", "all"),
        help="Run Tier 1, 2, 3, 4, or all sequentially (1 -> 2 -> 3 -> 4)",
    )
    mode.add_argument(
        "--self-test",
        action="store_true",
        help="Run harness self-check & fault-injection suite (fluid/e2e_tests/selfcheck/)",
    )
    mode.add_argument(
        "--list",
        action="store_true",
        help="Collect tests, print Tier x Area x F1..F25 coverage matrix, and audit completeness",
    )
    p.add_argument(
        "--area",
        choices=FEATURE_AREAS,
        help="Filter tests by feature area (A..G)",
    )
    p.add_argument(
        "--feature",
        help="Filter tests by feature ID (e.g., F1..F25)",
    )
    p.add_argument(
        "--json-report",
        type=Path,
        help="Write machine-readable JSON summary report to path",
    )
    p.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately on first failure (passes -x and stops tier progression in --tier all)",
    )
    return p


def _has_pytest_filter_args(extra_args: list[str]) -> bool:
    return any(tok.startswith(("-k", "-m")) for tok in extra_args)


def _run_list_and_audit(area_filter: str | None, feature_filter: str | None, extra_args: list[str]) -> int:
    plugin = _CollectionAndReportPlugin(area_filter=area_filter, feature_filter=feature_filter)
    target_paths = [str(TIER_DIRS[t]) for t in ("1", "2", "3", "4")] + [str(SELFCHECK_DIR)]
    pytest_args = ["--collect-only", "-q", "-o", "addopts=", *target_paths, *extra_args]
    rc = int(pytest.main(pytest_args, plugins=[plugin]))
    if rc != 0:
        print(f"[E2E --list] Pytest collection failed with exit code {rc}", file=sys.stderr)
        return rc

    items = plugin.collected_items
    if len(items) == 0:
        print("[E2E --list] 0 tests matched filters.", file=sys.stderr)
        return 5

    is_filtered = bool(area_filter or feature_filter or _has_pytest_filter_args(extra_args))
    tier_counts: dict[str, int] = defaultdict(int)
    area_tier_counts: dict[str, dict[str, int]] = {a: defaultdict(int) for a in FEATURE_AREAS}
    feat_tier_counts: dict[str, dict[str, int]] = {f: defaultdict(int) for f in ALL_FEATURES}

    for it in items:
        for t in it["tiers"]:
            tier_counts[t] += 1
        for a in it["areas"]:
            if a in area_tier_counts:
                for t in it["tiers"]:
                    area_tier_counts[a][t] += 1
        for f in it["features"]:
            if f in feat_tier_counts:
                for t in it["tiers"]:
                    feat_tier_counts[f][t] += 1

    print("\n=== BattleBench Fluid E2E Test Inventory ===")
    print(f"Total collected tests: {len(items)}")
    for t in ("tier1", "tier2", "tier3", "tier4", "selfcheck"):
        print(f"  {t:10s}: {tier_counts[t]}")

    print("\n--- Area Coverage Matrix (Required: >= 5 Tier 1 and >= 5 Tier 2 per Area A..G) ---")
    print(f"{'Area':6s} | {'T1':>4s} | {'T2':>4s} | {'T3':>4s} | {'T4':>4s} | Description")
    print("-" * 88)
    audit_errors: list[str] = []
    for a in FEATURE_AREAS:
        c = area_tier_counts[a]
        print(f"{a:6s} | {c['tier1']:4d} | {c['tier2']:4d} | {c['tier3']:4d} | {c['tier4']:4d} | {AREA_NAMES[a]}")
        if not is_filtered:
            if c["tier1"] < 5:
                audit_errors.append(f"Area {a} has only {c['tier1']} Tier 1 tests (required >= 5)")
            if c["tier2"] < 5:
                audit_errors.append(f"Area {a} has only {c['tier2']} Tier 2 tests (required >= 5)")

    print("\n--- Feature Coverage Matrix (F1..F25) ---")
    print(f"{'Feature':7s} | {'T1':>3s} | {'T2':>3s} | {'T3':>3s} | {'T4':>3s} | {'Total':>5s}")
    print("-" * 44)
    for f in ALL_FEATURES:
        c = feat_tier_counts[f]
        tot = c["tier1"] + c["tier2"] + c["tier3"] + c["tier4"]
        print(f"{f:7s} | {c['tier1']:3d} | {c['tier2']:3d} | {c['tier3']:3d} | {c['tier4']:3d} | {tot:5d}")
        if not is_filtered:
            if tot == 0:
                audit_errors.append(f"Feature {f} has 0 covering tests")
            elif c["tier1"] == 0:
                audit_errors.append(f"Feature {f} has 0 Tier 1 happy-path tests")

    if is_filtered:
        active = []
        if area_filter:
            active.append(f"area={area_filter}")
        if feature_filter:
            active.append(f"feature={feature_filter}")
        if _has_pytest_filter_args(extra_args):
            active.append(f"pytest_filter={' '.join(extra_args)}")
        print(
            f"\n[FILTERED LIST] Showing {len(items)} matching tests ({', '.join(active)}); "
            "full F1..F25 coverage audit skipped."
        )
        return 0

    if audit_errors:
        print("\n[AUDIT FAILED]", file=sys.stderr)
        for err in audit_errors:
            print(f"  - {err}", file=sys.stderr)
        return 2

    print("\n[AUDIT PASSED] 100% of F1..F25 covered; all Areas A..G have >= 5 Tier 1 & >= 5 Tier 2 tests.")
    return 0


def _run_pytest_target(
    label: str,
    target_dir: Path,
    area_filter: str | None,
    feature_filter: str | None,
    fail_fast: bool,
    extra_args: list[str],
) -> tuple[int, dict[str, Any]]:
    plugin = _CollectionAndReportPlugin(area_filter=area_filter, feature_filter=feature_filter)
    args = ["-v", "--tb=short", "-o", "addopts=", str(target_dir)]
    if fail_fast:
        args.append("-x")
    args.extend(extra_args)

    t0 = time.perf_counter()
    rc = int(pytest.main(args, plugins=[plugin]))
    dur = round(time.perf_counter() - t0, 3)

    if len(plugin.collected_items) == 0 and rc == 0:
        rc = 5  # pytest EXIT_NOTESTSCOLLECTED — never silently succeed on 0 tests

    counts = {"passed": 0, "failed": 0, "skipped": 0, "error": 0}
    per_feature: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "failed": 0, "skipped": 0, "error": 0})
    tests_list = list(plugin.outcomes.values())
    for rec in tests_list:
        out = rec["outcome"]
        counts[out] = counts.get(out, 0) + 1
        for f in rec.get("meta", {}).get("features", []):
            per_feature[f][out] = per_feature[f].get(out, 0) + 1
    for nid in plugin.extra_teardown_errors:
        counts["error"] += 1
        for f in plugin.item_meta.get(nid, {}).get("features", []):
            per_feature[f]["error"] += 1

    summary = {
        "label": label,
        "target": str(target_dir),
        "exit_code": rc,
        "collected": len(plugin.collected_items),
        "passed": counts["passed"],
        "failed": counts["failed"],
        "skipped": counts["skipped"],
        "errors": counts["error"],
        "duration_s": dur,
        "per_feature": dict(per_feature),
        "tests": tests_list,
    }
    return rc, summary


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args, extra = parser.parse_known_args(argv)
    extra = [tok for tok in extra if tok != "--"]

    if args.feature:
        feat = args.feature.upper()
        if feat not in ALL_FEATURES:
            parser.error(f"Unknown feature {args.feature!r}; expected F1..F25")
        args.feature = feat

    if args.list:
        return _run_list_and_audit(args.area, args.feature, extra)

    t0_all = time.perf_counter()
    runs: list[dict[str, Any]] = []
    overall_rc = 0

    if args.self_test:
        rc, rep = _run_pytest_target("selfcheck", SELFCHECK_DIR, args.area, args.feature, args.fail_fast, extra)
        runs.append(rep)
        overall_rc = rc
    elif args.tier == "all":
        for t in ("1", "2", "3", "4"):
            print(f"\n==================== E2E TIER {t} ====================", flush=True)
            rc, rep = _run_pytest_target(f"tier{t}", TIER_DIRS[t], args.area, args.feature, args.fail_fast, extra)
            runs.append(rep)
            if rc != 0 and overall_rc == 0:
                overall_rc = rc
            if rc != 0 and args.fail_fast:
                break
    else:
        rc, rep = _run_pytest_target(
            f"tier{args.tier}", TIER_DIRS[args.tier], args.area, args.feature, args.fail_fast, extra
        )
        runs.append(rep)
        overall_rc = rc

    total_dur = round(time.perf_counter() - t0_all, 3)
    agg_feature: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "failed": 0, "skipped": 0, "error": 0})
    for r in runs:
        for f, fc in r["per_feature"].items():
            for k, v in fc.items():
                agg_feature[f][k] += v

    final_report = {
        "mode": "self-test" if args.self_test else f"tier-{args.tier}",
        "exit_code": overall_rc,
        "duration_s": total_dur,
        "collected": sum(r["collected"] for r in runs),
        "passed": sum(r["passed"] for r in runs),
        "failed": sum(r["failed"] for r in runs),
        "skipped": sum(r["skipped"] for r in runs),
        "errors": sum(r["errors"] for r in runs),
        "per_feature": dict(sorted(agg_feature.items())),
        "runs": runs,
    }

    if args.json_report:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(json.dumps(final_report, indent=2), encoding="utf-8")

    return overall_rc


if __name__ == "__main__":
    sys.exit(main())
