"""Standardized Side-Swapped Head-to-Head Playoff & Strict-Win Selector (F18 & F21).

Runs deterministic side-swapped playoffs between any pair of V4 (`attn_v4`,
`film_res_v4`) or legacy v2 (`baseline_v2_cortex`) checkpoints/JSONs under
universal Draws-as-Loss strict win rate (`strict_wr = wins / total`, ZERO draw
credit) and emits `playoff_result.json` conforming to `PROJECT.md § 6.5`.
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
if _RL_DIR not in sys.path:
    sys.path.append(_RL_DIR)

if __package__:
    from .team_env import MODE_DUEL_1V1, MODE_MATCH_2V2, load_organisms_and_brains
    from .brains_v4 import BaseBrainV4, export_brain_v4_json
    from .league import strict_win_rate
    from .eval_suite import eval_matchup_v4, load_eval_policy, parse_squad
else:
    from team_env import MODE_DUEL_1V1, MODE_MATCH_2V2, load_organisms_and_brains
    from brains_v4 import BaseBrainV4, export_brain_v4_json
    from league import strict_win_rate
    from eval_suite import eval_matchup_v4, load_eval_policy, parse_squad

__all__ = [
    "strict_win_rate",
    "compute_playoff_selection_score",
    "select_playoff_winner",
    "run_playoff",
    "build_arg_parser",
]


def _resolve_device(device: str | torch.device = "auto") -> torch.device:
    if isinstance(device, torch.device):
        return device
    if str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(str(device))


def compute_playoff_selection_score(
    strict_wr: float,
    gd: float = 0.0,
    draw_rate: float = 0.0,
) -> float:
    """Strict-WR-dominated playoff score so `argmax(score) == argmax((strict_wr, gd, -draw_rate))`."""
    swr = float(strict_wr)
    g = float(gd)
    dr = float(draw_rate)
    if not (math.isfinite(swr) and math.isfinite(g) and math.isfinite(dr)):
        raise ValueError(
            f"Playoff score requires finite metrics, got strict_wr={strict_wr!r}, gd={gd!r}, draw_rate={draw_rate!r}"
        )
    return round(swr * 1000.0 + float(np.clip(g, -50.0, 50.0)) * 0.01 - dr * 1e-4, 6)


def select_playoff_winner(
    candidates: Sequence[dict[str, Any]],
    head_to_head: dict[str, Any] | None = None,
    qa_passed: bool | None = None,
) -> dict[str, Any]:
    """Select the playoff winner strictly by `(strict_wr, gd, -draw_rate)` with zero draw credit.

    Validates non-empty `candidates` and unique `"id"` values. Enriches each
    candidate dict (in a shallow copy) with computed `strict_wr`, `draw_rate`,
    and `selection_score`, returning a unified dict containing both the winning
    candidate's fields and the full `PROJECT.md § 6.5` playoff result schema.
    """
    if not candidates:
        raise ValueError("select_playoff_winner requires at least one candidate")

    seen_ids: set[str] = set()
    enriched: list[dict[str, Any]] = []

    for idx, raw in enumerate(candidates):
        if not isinstance(raw, dict):
            raise TypeError(f"Candidate at index {idx} must be a dict, got {type(raw)!r}")
        cid = str(raw.get("id", f"candidate_{idx}"))
        if not cid:
            raise ValueError(f"Candidate at index {idx} has empty 'id'")
        if cid in seen_ids:
            raise ValueError(f"Duplicate candidate id in playoff: {cid!r}")
        seen_ids.add(cid)

        c = dict(raw)
        c["id"] = cid
        wdl = c.get("w_d_l")
        if wdl is not None and len(wdl) == 3:
            w, d, l = int(wdl[0]), int(wdl[1]), int(wdl[2])
            tot = w + d + l
            swr = float(c["strict_wr"]) if "strict_wr" in c else strict_win_rate(w, d, l)
            dr = float(c["draw_rate"]) if "draw_rate" in c else (float(d) / float(tot) if tot > 0 else 0.0)
            c["w_d_l"] = [w, d, l]
        else:
            if "strict_wr" not in c:
                raise ValueError(f"Candidate {cid!r} must specify 'strict_wr' or 'w_d_l'")
            swr = float(c["strict_wr"])
            dr = float(c.get("draw_rate", 0.0))

        gd = float(c.get("gd", 0.0))
        score = compute_playoff_selection_score(swr, gd=gd, draw_rate=dr)

        c["strict_wr"] = round(swr, 6)
        c["draw_rate"] = round(dr, 6)
        c["gd"] = round(gd, 4)
        c["selection_score"] = score
        enriched.append(c)

    best_idx = max(
        range(len(enriched)),
        key=lambda i: (
            float(enriched[i]["strict_wr"]),
            float(enriched[i]["gd"]),
            -float(enriched[i]["draw_rate"]),
            -i,
        ),
    )
    best = enriched[best_idx]
    out = dict(best)
    out.update(
        {
            "winner_id": str(best["id"]),
            "winner_arch": str(best.get("arch", "")),
            "winner_ckpt": str(best.get("ckpt", "")),
            "winner_json": str(best.get("json", "")),
            "candidates": enriched,
            "head_to_head": dict(head_to_head) if head_to_head is not None else {},
            "qa_passed": True if qa_passed is None else bool(qa_passed),
        }
    )
    return out


def _default_candidate_id(ckpt_path: str, arch: str, fallback_suffix: str) -> str:
    stem = os.path.splitext(os.path.basename(ckpt_path))[0].strip()
    if stem:
        return stem
    return f"{arch}_{fallback_suffix}"


def _resolve_candidate_json(
    explicit_json: str,
    ckpt_path: str,
    pol: Any,
    cand_id: str,
    out_json: str,
    allow_export: bool = False,
) -> str:
    if explicit_json:
        return str(explicit_json)
    if ckpt_path.lower().endswith(".json"):
        return str(ckpt_path)
    sibling = os.path.splitext(ckpt_path)[0] + ".json"
    if os.path.isfile(sibling):
        return sibling
    if allow_export and out_json and isinstance(pol.brain, BaseBrainV4):
        out_dir = os.path.dirname(os.path.abspath(out_json))
        os.makedirs(out_dir, exist_ok=True)
        exported = os.path.join(out_dir, f"{cand_id}_winner.json")
        export_brain_v4_json(
            pol.brain,
            exported,
            meta={"source_ckpt": ckpt_path, "playoff_winner_id": cand_id},
        )
        return exported
    return ""


def run_playoff(
    ckpt_a: str,
    ckpt_b: str,
    squad_a: Sequence[int] = (16, 18),
    squad_b: Sequence[int] = (16, 18),
    games: int = 20,
    seed_base: int = 9000,
    label: str = "Playoff",
    id_a: str = "",
    id_b: str = "",
    json_a: str = "",
    json_b: str = "",
    device: str | torch.device = "auto",
    out_json: str = "",
) -> dict[str, Any]:
    """Execute side-swapped playoff and return `PROJECT.md § 6.5` schema dict."""
    dev = _resolve_device(device)
    orgs, brains_v4 = load_organisms_and_brains(prefer_v2=True)
    _, brains_v2 = load_organisms_and_brains(prefer_v2=False)

    pol_a = load_eval_policy(ckpt_a, device=dev)
    pol_b = load_eval_policy(ckpt_b, device=dev)
    sq_a = [int(x) for x in squad_a]
    sq_b = [int(x) for x in squad_b]
    n_games = max(1, int(games))
    mode = MODE_DUEL_1V1 if len(sq_a) == 1 else MODE_MATCH_2V2

    h2h = eval_matchup_v4(
        pol_a,
        sq_a,
        pol_b,
        sq_b,
        orgs,
        brains_v4,
        brains_v2,
        device=dev,
        mode=mode,
        n_games=n_games,
        seed_base=int(seed_base),
    )

    cid_a = id_a.strip() if id_a else _default_candidate_id(ckpt_a, pol_a.arch, "a")
    cid_b = id_b.strip() if id_b else _default_candidate_id(ckpt_b, pol_b.arch, "b")
    if cid_a == cid_b:
        cid_a = f"{cid_a}_a"
        cid_b = f"{cid_b}_b"

    w_a, d, l_a = int(h2h["w_d_l"][0]), int(h2h["w_d_l"][1]), int(h2h["w_d_l"][2])
    swr_a = strict_win_rate(w_a, d, l_a)
    swr_b = strict_win_rate(l_a, d, w_a)
    dr = float(d) / float(n_games)
    gd_a = float(h2h["gd"])
    gd_b = -gd_a

    cand_a_json = _resolve_candidate_json(json_a, ckpt_a, pol_a, cid_a, out_json, allow_export=False)
    cand_b_json = _resolve_candidate_json(json_b, ckpt_b, pol_b, cid_b, out_json, allow_export=False)

    cand_a: dict[str, Any] = {
        "id": cid_a,
        "arch": pol_a.arch,
        "ckpt": str(ckpt_a),
        "json": cand_a_json,
        "squad": sq_a,
        "strict_wr": round(swr_a, 6),
        "draw_rate": round(dr, 6),
        "w_d_l": [w_a, d, l_a],
        "gd": round(gd_a, 4),
        "selection_score": compute_playoff_selection_score(swr_a, gd=gd_a, draw_rate=dr),
    }
    cand_b: dict[str, Any] = {
        "id": cid_b,
        "arch": pol_b.arch,
        "ckpt": str(ckpt_b),
        "json": cand_b_json,
        "squad": sq_b,
        "strict_wr": round(swr_b, 6),
        "draw_rate": round(dr, 6),
        "w_d_l": [l_a, d, w_a],
        "gd": round(gd_b, 4),
        "selection_score": compute_playoff_selection_score(swr_b, gd=gd_b, draw_rate=dr),
    }

    candidates = [cand_a, cand_b]
    winner = select_playoff_winner(candidates)

    winner_is_a = winner["id"] == cid_a
    winner_pol = pol_a if winner_is_a else pol_b
    winner_ckpt = str(ckpt_a if winner_is_a else ckpt_b)
    winner_json = winner["json"]
    if not winner_json:
        winner_json = _resolve_candidate_json(
            json_a if winner_is_a else json_b,
            winner_ckpt,
            winner_pol,
            winner["id"],
            out_json,
            allow_export=True,
        )
        if winner_is_a:
            cand_a["json"] = winner_json
        else:
            cand_b["json"] = winner_json

    winner_ws = float(h2h["wall_stuck_pct"] if winner_is_a else h2h["wall_stuck_pct_b"])
    qa_passed = bool(winner_ws < 25.0 and math.isfinite(float(winner["strict_wr"])))

    result: dict[str, Any] = {
        "label": str(label),
        "games": int(n_games),
        "seed_base": int(seed_base),
        "winner_id": str(winner["id"]),
        "winner_arch": str(winner["arch"]),
        "winner_ckpt": winner_ckpt,
        "winner_json": str(winner_json),
        "candidates": candidates,
        "head_to_head": h2h,
        "qa_passed": qa_passed,
    }

    if out_json:
        parent = os.path.dirname(os.path.abspath(out_json))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

    return result


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="BattleBench Fluid V4 Side-Swapped Head-to-Head Playoff & Selector"
    )
    ap.add_argument("--ckpt-a", required=True, help="Candidate A checkpoint or JSON")
    ap.add_argument("--squad-a", type=str, default="16,18", help="Candidate A squad IDs")
    ap.add_argument("--id-a", type=str, default="", help="Optional Candidate A unique ID")
    ap.add_argument("--json-a", type=str, default="", help="Optional Candidate A exported JSON")
    ap.add_argument("--ckpt-b", required=True, help="Candidate B checkpoint or JSON")
    ap.add_argument("--squad-b", type=str, default="16,18", help="Candidate B squad IDs")
    ap.add_argument("--id-b", type=str, default="", help="Optional Candidate B unique ID")
    ap.add_argument("--json-b", type=str, default="", help="Optional Candidate B exported JSON")
    ap.add_argument("--games", type=int, default=20, help="Side-swapped games to play")
    ap.add_argument("--seed-base", type=int, default=9000, help="Base RNG seed")
    ap.add_argument("--label", type=str, default="Playoff", help="Playoff label")
    ap.add_argument("--device", type=str, default="auto", help="Torch device (auto/cpu/cuda)")
    ap.add_argument("--out-json", type=str, default="", help="Write playoff_result.json here")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    sq_a = parse_squad(args.squad_a)
    sq_b = parse_squad(args.squad_b)
    res = run_playoff(
        ckpt_a=args.ckpt_a,
        ckpt_b=args.ckpt_b,
        squad_a=sq_a,
        squad_b=sq_b,
        games=args.games,
        seed_base=args.seed_base,
        label=args.label,
        id_a=args.id_a,
        id_b=args.id_b,
        json_a=args.json_a,
        json_b=args.json_b,
        device=args.device,
        out_json=args.out_json,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
