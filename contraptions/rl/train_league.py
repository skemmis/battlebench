"""Trains dedicated stateful GRU specialist brains for ALL 7 wheel-free creatures in a 2-pass co-evolution league!
  Pass 1: Train every creature's dedicated brain from scratch (Solo Locomotion -> Combat vs Self + Scripts across all 7 terrains).
  Pass 2: Co-evolution refinement — every creature sharpens against ALL 7 species' trained brains + scripts!
  Final:  Full 343-fight deterministic tournament (7 specialists x 7 hand-crafted scripts x 7 terrains) + per-creature mirror report!

Usage:
  python train_league.py --pass1-steps 1200000 --pass2-steps 500000
"""
import argparse
import os
import subprocess
import sys
import time
import numpy as np
import torch

from env import load_roster, OBS_DIM, ACT_DIM
from model import ContraptionPolicy
from train import eval_vs_scripts, pick_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pass1-steps", type=int, default=1_200_000)
    ap.add_argument("--pass2-steps", type=int, default=450_000)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--out-dir", type=str, default="../trained")
    ap.add_argument("--bots", type=str, default="0,1,2,3,4,5,6")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.abspath(os.path.join(here, args.out_dir))
    os.makedirs(out_dir, exist_ok=True)
    roster = load_roster()
    bot_ids = [int(x) for x in args.bots.split(",") if x.strip()]
    py = sys.executable
    t_start = time.perf_counter()

    print(f"================ PASS 1: DEDICATED SPECIALIST TRAINING ({len(bot_ids)} creatures x {args.pass1_steps:,} steps) ================", flush=True)
    for bi in bot_ids:
        name = roster[bi]["name"]
        out_path = os.path.join(out_dir, f"{name}.json")
        cmd = [
            py, os.path.join(here, "train.py"),
            "--bot", str(bi),
            "--envs", str(args.envs),
            "--hidden", str(args.hidden),
            "--steps", str(args.pass1_steps),
            "--solo-frac", "0.14",
            "--script-frac", "0.50",
            "--device", args.device,
            "--out", out_path,
        ]
        subprocess.run(cmd, check=True)

    if args.pass2_steps > 0:
        print(f"\n================ PASS 2: CROSS-SPECIES CO-EVOLUTION LEAGUE ({len(bot_ids)} creatures x {args.pass2_steps:,} steps) ================", flush=True)
        for bi in bot_ids:
            name = roster[bi]["name"]
            out_path = os.path.join(out_dir, f"{name}.json")
            cmd = [
                py, os.path.join(here, "train.py"),
                "--bot", str(bi),
                "--envs", str(args.envs),
                "--hidden", str(args.hidden),
                "--steps", str(args.pass2_steps),
                "--solo-frac", "0.0",
                "--script-frac", "0.35",
                "--lr", "1.8e-4",
                "--resume", out_path,
                "--league-dir", out_dir,
                "--device", args.device,
                "--out", out_path,
            ]
            subprocess.run(cmd, check=True)

    # Final official 343-fight benchmark against ALL 7 hand-crafted starter scripts across ALL 7 terrains!
    print(f"\n================ FINAL BENCHMARK: TRAINED SPECIALISTS vs HAND-CRAFTED SCRIPTS (All 7 Terrains) ================", flush=True)
    device = pick_device(args.device)
    tot_w = tot_l = tot_d = tot_mw = tot_mt = 0
    for bi in bot_ids:
        name = roster[bi]["name"]
        p = ContraptionPolicy(OBS_DIM, ACT_DIM, hidden=args.hidden).to(device).eval()
        p.load_actor_json(os.path.join(out_dir, f"{name}.json"))
        w, l, d, mw, mt = eval_vs_scripts(p, roster, bi, device)
        pct = 100.0 * (w + 0.5 * d) / max(1, w + l + d)
        tot_w += w; tot_l += l; tot_d += d; tot_mw += mw; tot_mt += mt
        print(f"  {name:12s} [GRU] vs ALL 7 Scripts: {w:2d}W - {l:2d}L - {d:2d}D ({pct:5.1f}%) | Mirror vs own script: {mw}/{mt}", flush=True)
    ov = 100.0 * (tot_w + 0.5 * tot_d) / max(1, tot_w + tot_l + tot_d)
    print(f"\nOVERALL ({tot_w+tot_l+tot_d} fights across all 7 terrains): {tot_w}W - {tot_l}L - {tot_d}D ({ov:.1f}%) | Mirrors: {tot_mw}/{tot_mt} ({100*tot_mw/max(1,tot_mt):.1f}%)", flush=True)
    print(f"Total wall time: {(time.perf_counter()-t_start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
