"""Standardized, side-swapped Head-to-Head Tournament & Ablation Evaluator for BattleBench Fluid 3v3."""
import argparse
import json
import torch
from team_env import load_organisms_and_brains
from team_brains import load_team_brain_ckpt
from train_team_v3 import eval_head_to_head, parse_squad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-a", required=True)
    ap.add_argument("--squad-a", required=True)
    ap.add_argument("--ckpt-b", required=True)
    ap.add_argument("--squad-b", required=True)
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--seed-base", type=int, default=9000)
    ap.add_argument("--label", type=str, default="Matchup")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    orgs, brains = load_organisms_and_brains()
    pol_a, _ = load_team_brain_ckpt(args.ckpt_a, device=device)
    pol_b, _ = load_team_brain_ckpt(args.ckpt_b, device=device)
    sq_a = parse_squad(args.squad_a)
    sq_b = parse_squad(args.squad_b)
    res = eval_head_to_head(pol_a, sq_a, pol_b, sq_b, orgs, brains, device, n_games=args.games, seed_base=args.seed_base)
    names_a = "/".join(orgs[i]["name"] for i in sq_a)
    names_b = "/".join(orgs[i]["name"] for i in sq_b)
    print(f"[{args.label}] {names_a} ({pol_a.arch}) vs {names_b} ({pol_b.arch}) over {args.games} side-swapped games:")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
