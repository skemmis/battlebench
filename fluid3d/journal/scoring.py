"""BattleBench Fluid 3D — Scientific Paper Validator, Impact-Verified Citation Scorer & Round Digest Engine.

Enforces rigorous scientific publishing standards and anti-gaming rules:
  - Structured manuscript schema (Abstract, Intro/Hypothesis, Methods, Quantitative Results,
    Failure Analysis, Limitations/Open Questions, References)
  - Impact-Verified Citations: citations only award points when:
      1. Citing lab != cited lab (zero self-citation points)
      2. Citing paper provides verified before/after telemetry showing a measurable improvement
      3. Diminishing returns for repeated citations from the same citing lab
  - Peer-Review Commentary: critiques/extensions cited in a verified breakthrough earn Peer-Review Impact
  - Dual-Track Leaderboard: Arena Performance (65%) + Scientific Impact (35%) = Grand Champion Score
"""
from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from typing import Any

REQUIRED_SECTIONS = [
    "introduction",
    "methodology",
    "results",
    "failure_analysis",
    "limitations_and_open_questions",
]

VALID_COMMENT_TYPES = {"critique", "replication", "extension"}

# Official benchmark metrics where higher is better (unless listed in LOWER_IS_BETTER)
LOWER_IS_BETTER = {"limp_pct", "wall_stuck_pct", "goals_against"}
VALID_METRICS = {
    "agility_gates",
    "sprint_px_s",
    "left_yaw_rad_s",
    "right_yaw_rad_s",
    "min_yaw_rad_s",
    "climb_px_s",
    "dive_px_s",
    "efficiency_px_per_E",
    "strict_win_rate",
    "goal_diff_per_match",
    "shots_per_match",
    "touches_per_match",
    "pods_per_match",
    "limp_pct",
    "wall_stuck_pct",
    "goals_against",
}


def metric_improved(metric: str, before: float, after: float) -> tuple[bool, float]:
    """Return (improved: bool, normalized_gain: float in [0, 1.5]) for a claimed before/after metric."""
    if metric not in VALID_METRICS:
        return False, 0.0
    diff = (before - after) if metric in LOWER_IS_BETTER else (after - before)
    if diff <= 1e-6:
        return False, 0.0
    # Compute a clean relative/normalized gain magnitude capped at 1.5
    scale_map = {
        "agility_gates": 2.0,
        "sprint_px_s": 25.0,
        "left_yaw_rad_s": 1.0,
        "right_yaw_rad_s": 1.0,
        "min_yaw_rad_s": 1.0,
        "climb_px_s": 25.0,
        "dive_px_s": 25.0,
        "efficiency_px_per_E": 0.5,
        "strict_win_rate": 0.20,
        "goal_diff_per_match": 0.50,
        "shots_per_match": 0.80,
        "touches_per_match": 4.0,
        "pods_per_match": 1.0,
        "limp_pct": 10.0,
        "wall_stuck_pct": 3.0,
        "goals_against": 0.5,
    }
    norm_gain = min(1.5, diff / scale_map.get(metric, 1.0))
    return True, round(norm_gain, 3)


def validate_paper(paper: dict[str, Any], known_paper_ids: set[str] | None = None) -> tuple[bool, list[str]]:
    """Validate a scientific paper submission against the PEHI protocol."""
    errs: list[str] = []
    for field in ("id", "round", "title", "lab_id", "authors", "date", "organism", "abstract", "sections", "metrics"):
        if field not in paper or paper[field] in (None, "", []):
            errs.append(f"Missing required field: '{field}'")

    if "abstract" in paper and len(str(paper["abstract"]).strip()) < 80:
        errs.append("Abstract is too short (<80 chars); must summarize problem, method, and quantitative result.")

    secs = paper.get("sections", {})
    if not isinstance(secs, dict):
        errs.append("'sections' must be a dict.")
    else:
        for s in REQUIRED_SECTIONS:
            if s not in secs or len(str(secs[s]).strip()) < 60:
                errs.append(f"Section '{s}' missing or too brief (<60 chars).")

    metrics = paper.get("metrics", {})
    if not isinstance(metrics, dict) or len(metrics) < 2:
        errs.append("'metrics' must report at least 2 verified quantitative benchmark metrics.")

    for cit in paper.get("citations", []):
        cid = cit.get("cited_paper_id")
        if not cid:
            errs.append("Citation missing 'cited_paper_id'.")
        elif known_paper_ids is not None and cid not in known_paper_ids:
            errs.append(f"Citation references unknown paper '{cid}'.")
        if not cit.get("claim_built_upon") or not cit.get("how_applied"):
            errs.append(f"Citation to '{cid}' must explain 'claim_built_upon' and 'how_applied'.")

    for cmt in paper.get("comments", []):
        if cmt.get("type") not in VALID_COMMENT_TYPES:
            errs.append(f"Comment '{cmt.get('id')}' has invalid type '{cmt.get('type')}'.")
        if not cmt.get("lab_id") or len(str(cmt.get("body", "")).strip()) < 30:
            errs.append(f"Comment '{cmt.get('id')}' must include lab_id and substantive body.")

    return len(errs) == 0, errs


def evaluate_proceedings(papers: list[dict[str, Any]]) -> dict[str, Any]:
    """Run full impact-verified citation scoring, anti-gaming checks, citation graph, and dual leaderboards."""
    by_id = {p["id"]: p for p in papers}
    comment_owner: dict[str, tuple[str, str]] = {}  # comment_id -> (lab_id, paper_id)
    for p in papers:
        for c in p.get("comments", []):
            comment_owner[c["id"]] = (c["lab_id"], p["id"])

    # Track per-paper & per-lab scientific impact
    paper_stats: dict[str, dict[str, Any]] = {}
    for p in papers:
        paper_stats[p["id"]] = {
            "verified_citations_in": 0,
            "self_citations_ignored": 0,
            "unverified_citations_ignored": 0,
            "impact_points": 0.0,
            "citing_labs": set(),
            "rigor_bonus": 0.0,
        }

    # Rigor bonus for complete reproducible telemetry + honest failure analysis
    for p in papers:
        ok, _ = validate_paper(p, known_paper_ids=set(by_id.keys()))
        if ok:
            n_met = len(p.get("metrics", {}))
            has_neg = len(str(p.get("sections", {}).get("failure_analysis", ""))) >= 140
            paper_stats[p["id"]]["rigor_bonus"] = round(min(12.0, 5.0 + 0.7 * n_met + (2.5 if has_neg else 0.0)), 2)

    edges: list[dict[str, Any]] = []
    pair_counts: dict[tuple[str, str], int] = defaultdict(int)  # (citing_lab, cited_paper_id)
    reviewer_impact: dict[str, float] = defaultdict(float)
    reviewer_verified_count: dict[str, int] = defaultdict(int)

    for p in papers:
        citing_lab = p["lab_id"]
        for cit in p.get("citations", []):
            target_id = cit["cited_paper_id"]
            if target_id not in by_id:
                continue
            target_paper = by_id[target_id]
            target_lab = target_paper["lab_id"]

            # Anti-gaming check 1: No self-citation points
            is_self = (citing_lab == target_lab)
            if is_self:
                paper_stats[target_id]["self_citations_ignored"] += 1
                edges.append({
                    "source": p["id"],
                    "target": target_id,
                    "citing_lab": citing_lab,
                    "cited_lab": target_lab,
                    "verified": False,
                    "status": "self_lineage",
                    "points": 0.0,
                    "metric": cit.get("metric", ""),
                    "delta_label": cit.get("delta_label", "Lineage reference"),
                })
                continue

            # Anti-gaming check 2: Impact verification via before/after metric gain
            metric = cit.get("metric", "")
            before = cit.get("metric_before")
            after = cit.get("metric_after")
            verified = False
            gain = 0.0
            if metric and before is not None and after is not None:
                verified, gain = metric_improved(metric, float(before), float(after))

            if not verified:
                paper_stats[target_id]["unverified_citations_ignored"] += 1
                edges.append({
                    "source": p["id"],
                    "target": target_id,
                    "citing_lab": citing_lab,
                    "cited_lab": target_lab,
                    "verified": False,
                    "status": "unverified",
                    "points": 0.0,
                    "metric": metric,
                    "delta_label": cit.get("delta_label", "No measurable gain"),
                })
                continue

            # Anti-gaming check 3: Diminishing returns from the same citing lab
            pair_key = (citing_lab, target_id)
            prev_n = pair_counts[pair_key]
            decay = 0.5 ** prev_n
            pair_counts[pair_key] += 1

            pts = round((14.0 + 18.0 * gain) * decay, 2)
            paper_stats[target_id]["verified_citations_in"] += 1
            paper_stats[target_id]["impact_points"] = round(paper_stats[target_id]["impact_points"] + pts, 2)
            paper_stats[target_id]["citing_labs"].add(citing_lab)

            # Peer-review credit if citation also credits a specific peer comment from another lab
            cmt_id = cit.get("credited_comment_id")
            if cmt_id and cmt_id in comment_owner:
                rev_lab, _ = comment_owner[cmt_id]
                if rev_lab != citing_lab:
                    rev_pts = round(8.0 + 6.0 * gain, 2)
                    reviewer_impact[rev_lab] = round(reviewer_impact[rev_lab] + rev_pts, 2)
                    reviewer_verified_count[rev_lab] += 1

            edges.append({
                "source": p["id"],
                "target": target_id,
                "citing_lab": citing_lab,
                "cited_lab": target_lab,
                "verified": True,
                "status": "verified",
                "points": pts,
                "metric": metric,
                "delta_label": cit.get("delta_label", f"{before} -> {after}"),
            })

    # Aggregate Dual-Track + Grand Champion Leaderboard per Lab
    labs: dict[str, dict[str, Any]] = {}
    for p in papers:
        lid = p["lab_id"]
        if lid not in labs:
            labs[lid] = {
                "lab_id": lid,
                "lab_name": p.get("lab_name", lid),
                "papers": 0,
                "verified_citations": 0,
                "distinct_citing_labs": set(),
                "peer_reviews_credited": 0,
                "raw_impact": 0.0,
                "arena_score": 0.0,
                "latest_organism": p.get("organism", ""),
                "best_win_rate": 0.0,
                "best_agility_gates": 0,
            }
        L = labs[lid]
        ps = paper_stats[p["id"]]
        L["papers"] += 1
        L["verified_citations"] += ps["verified_citations_in"]
        L["distinct_citing_labs"].update(ps["citing_labs"])
        L["raw_impact"] += ps["impact_points"] + ps["rigor_bonus"]
        L["latest_organism"] = p.get("organism", L["latest_organism"])

        # Compute Arena Performance score (0..100) from best verified benchmark metrics of this lab
        m = p.get("metrics", {})
        gates = int(m.get("agility_gates", 0))
        wr = float(m.get("strict_win_rate", 0.0))
        gd = float(m.get("goal_diff_per_match", 0.0))
        shots = float(m.get("shots_per_match", 0.0))
        eff = float(m.get("efficiency_px_per_E", 0.0))
        arena_p = (
            min(5, gates) * 6.0                          # up to 30 pts for 5/5 3D agility certification
            + min(1.0, max(0.0, wr)) * 45.0              # up to 45 pts for strict 2v2 win rate
            + max(-8.0, min(12.0, gd * 8.0 + 4.0))       # up to 12 pts for goal differential
            + min(8.0, shots * 3.5)                      # up to 8 pts for offensive shot volume
            + min(5.0, eff * 3.5)                        # up to 5 pts for hydrodynamic efficiency
        )
        arena_p = round(max(0.0, min(100.0, arena_p)), 1)
        if arena_p > L["arena_score"]:
            L["arena_score"] = arena_p
        L["best_win_rate"] = max(L["best_win_rate"], wr)
        L["best_agility_gates"] = max(L["best_agility_gates"], gates)

    # Finalize Scientific Impact (0..100) and Grand Champion (65% Arena + 35% Impact)
    leaderboard = []
    for lid, L in labs.items():
        rev_pts = reviewer_impact.get(lid, 0.0)
        breadth_bonus = len(L["distinct_citing_labs"]) * 6.0
        total_raw_impact = L["raw_impact"] + rev_pts + breadth_bonus
        # Smooth saturation curve -> 0..100 scale
        sci_score = round(100.0 * (1.0 - math.exp(-total_raw_impact / 55.0)), 1)
        grand = round(0.65 * L["arena_score"] + 0.35 * sci_score, 1)
        leaderboard.append({
            "lab_id": lid,
            "lab_name": L["lab_name"],
            "latest_organism": L["latest_organism"],
            "papers": L["papers"],
            "verified_citations": L["verified_citations"],
            "distinct_citing_labs": len(L["distinct_citing_labs"]),
            "peer_reviews_credited": reviewer_verified_count.get(lid, 0),
            "best_agility_gates": L["best_agility_gates"],
            "best_win_rate": round(L["best_win_rate"] * 100.0, 1),
            "arena_score": L["arena_score"],
            "scientific_impact": sci_score,
            "grand_champion_score": grand,
        })

    leaderboard.sort(key=lambda x: (-x["grand_champion_score"], -x["arena_score"]))

    # Serialize paper_stats cleanly
    paper_stats_out = {}
    for pid, ps in paper_stats.items():
        paper_stats_out[pid] = {
            "verified_citations_in": ps["verified_citations_in"],
            "self_citations_ignored": ps["self_citations_ignored"],
            "unverified_citations_ignored": ps["unverified_citations_ignored"],
            "impact_points": ps["impact_points"],
            "rigor_bonus": ps["rigor_bonus"],
            "citing_labs": sorted(ps["citing_labs"]),
        }

    return {
        "leaderboard": leaderboard,
        "paper_stats": paper_stats_out,
        "citation_edges": edges,
        "summary": {
            "total_papers": len(papers),
            "total_labs": len(leaderboard),
            "total_verified_citations": sum(1 for e in edges if e["verified"]),
            "total_comments": sum(len(p.get("comments", [])) for p in papers),
            "latest_round": max((p.get("round", 1) for p in papers), default=1),
        },
    }


def generate_round_digest(papers: list[dict[str, Any]], report: dict[str, Any]) -> str:
    """Compile a concise Proceedings Digest that models read before starting the next research round."""
    s = report["summary"]
    lines = [
        f"# BattleBench Fluid 3D — Proceedings Digest (Through Round {s['latest_round']})",
        f"Papers: {s['total_papers']} | Active Labs: {s['total_labs']} | Verified Citations: {s['total_verified_citations']} | Peer Comments: {s['total_comments']}",
        "",
        "## Grand Champion Standings (65% Arena + 35% Scientific Impact)",
    ]
    for i, row in enumerate(report["leaderboard"], 1):
        lines.append(
            f"{i}. **{row['lab_name']}** ({row['latest_organism']}) — "
            f"Grand: **{row['grand_champion_score']}** | Arena: {row['arena_score']} | "
            f"Impact: {row['scientific_impact']} ({row['verified_citations']} verified citations, {row['peer_reviews_credited']} credited reviews)"
        )
    lines.append("")
    lines.append("## Key Open Questions & Handoffs for Next Round")
    for p in papers:
        ps = report["paper_stats"][p["id"]]
        lines.append(f"- **[{p['id']}] {p['title']}** (Verified Citations: {ps['verified_citations_in']})")
        lines.append(f"  Open Question: {p['sections']['limitations_and_open_questions'][:240].strip()}...")
    return "\n".join(lines)
