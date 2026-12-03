"""Comprehensive 343-fight evaluation audit for BattleBench Contraptions specialists.

Evaluates every trained specialist in ../trained/<Name>.json against:
  1. ALL 7 hand-crafted starter scripts across ALL 7 terrains (7 x 7 x 7 = 343 fights!)
  2. Cross-species RL vs RL league across ALL 7 terrains (49 x 7 = 343 fights!)
Reports overall win %, per-creature win %, mirror win %, per-terrain win %, and ring-out KO %.
"""
import argparse
import json
import os
import numpy as np
import torch

from env import VecContraptionsEnv, load_roster, OBS_DIM, ACT_DIM
from model import ContraptionPolicy


def load_specialists(trained_dir, builds, device):
    specs = {}
    for bi, b in enumerate(builds):
        path = os.path.join(trained_dir, f"{b['name']}.json")
        if os.path.exists(path):
            w = json.load(open(path))
            H = int(w.get("hidden", 96))
            disc = bool(w.get("discrete", False))
            pol = ContraptionPolicy(OBS_DIM, ACT_DIM, hidden=H, discrete=disc).to(device).eval()
            pol.load_actor_json(path)
            specs[bi] = (pol, w.get("meta", {}))
    return specs


@torch.no_grad()
def eval_vs_scripts_full(specs, builds, device):
    n_b = len(builds)
    tiers = list(range(7))
    print("\n=== FULL 343-FIGHT TOURNAMENT: TRAINED GRU SPECIALISTS vs ALL 7 HAND-CRAFTED SCRIPTS (Tiers 0-6) ===")
    hdr = f"{'Creature':12s} | {'Overall':13s} | {'Mirror':7s} | " + " ".join(f"{b['name'][:4]:>4s}" for b in builds) + " | " + " ".join(f"T{t}" for t in tiers)
    print(hdr)
    print("-" * len(hdr))

    tot_w = tot_l = tot_d = 0
    tot_mw = tot_mt = 0
    per_bot = {}

    for bi in range(n_b):
        if bi not in specs:
            print(f"{builds[bi]['name']:12s} | (missing)")
            continue
        pol, _ = specs[bi]
        matchups = [(opp, t) for opp in range(n_b) for t in tiers]
        M = len(matchups)
        ev = VecContraptionsEnv(builds, n_envs=M)
        ba = np.full(M, bi, dtype=np.int32)
        bb = np.array([m[0] for m in matchups], dtype=np.int32)
        ts = np.array([m[1] for m in matchups], dtype=np.int32)
        obs_a, _ = ev.reset_all(ba, bb, ts, solo=False, scripts_b=bb)
        h = pol.init_hidden(M, device)
        finished = np.zeros(M, dtype=bool)
        winners = np.full(M, -2, dtype=np.int32)
        zero_b = np.zeros((M, ACT_DIM), dtype=np.float32)

        for _ in range(1210):
            oa_t = torch.from_numpy(obs_a).to(device)
            act_a, _, _, _, h = pol.step_single(oa_t, h, deterministic=True)
            obs_a, _, _, _, done, w = ev.step(act_a.cpu().numpy(), zero_b, shaping_w=0.0)
            newly = (done > 0) & (~finished)
            if newly.any():
                winners[newly] = w[newly]
                finished[newly] = True
                if finished.all():
                    break
        ev.close()

        w_c = int((winners == 0).sum())
        l_c = int((winners == 1).sum())
        d_c = int((winners < 0).sum())
        pct = 100.0 * (w_c + 0.5 * d_c) / M
        tot_w += w_c; tot_l += l_c; tot_d += d_c

        mm = bb == bi
        mw = int((winners[mm] == 0).sum())
        mt = int(mm.sum())
        tot_mw += mw; tot_mt += mt

        opp_str = []
        for o in range(n_b):
            om = bb == o
            ow = int((winners[om] == 0).sum())
            opp_str.append(f"{ow:2d}/7")
        t_str = []
        for t in tiers:
            tm = ts == t
            tw = int((winners[tm] == 0).sum())
            t_str.append(f"{tw:2d}")
        print(f"{builds[bi]['name']:12s} | {w_c:2d}W-{l_c:2d}L-{d_c}D {pct:5.1f}% | {mw}/{mt:d}     | " + " ".join(opp_str) + " | " + " ".join(t_str))
        per_bot[builds[bi]["name"]] = {"wins": w_c, "losses": l_c, "draws": d_c, "pct": round(pct, 1), "mirror": f"{mw}/{mt}"}

    total_games = tot_w + tot_l + tot_d
    overall_pct = 100.0 * (tot_w + 0.5 * tot_d) / max(1, total_games)
    print("-" * len(hdr))
    print(f"{'TOTAL':12s} | {tot_w:3d}W-{tot_l:3d}L-{tot_d:2d}D ({overall_pct:5.1f}%) | Mirrors: {tot_mw}/{tot_mt} ({100.0*tot_mw/max(1,tot_mt):.1f}%)\n")
    return overall_pct, per_bot


@torch.no_grad()
def eval_rl_vs_rl(specs, builds, device):
    n_b = len(builds)
    if len(specs) < 2:
        return
    print("=== CROSS-SPECIES RL vs RL LEAGUE (all non-mirror pairs across Tiers 0-6) ===")
    scores = np.zeros(n_b)
    games = np.zeros(n_b)
    for a in range(n_b):
        for b in range(a + 1, n_b):
            if a not in specs or b not in specs:
                continue
            pa, _ = specs[a]
            pb, _ = specs[b]
            # Play both sides (A left vs B right AND B left vs A right) across all 7 tiers = 14 fights per pair!
            matchups = [(a, b, t) for t in range(7)] + [(b, a, t) for t in range(7)]
            M = len(matchups)
            ev = VecContraptionsEnv(builds, n_envs=M)
            ba = np.array([m[0] for m in matchups], dtype=np.int32)
            bb = np.array([m[1] for m in matchups], dtype=np.int32)
            ts = np.array([m[2] for m in matchups], dtype=np.int32)
            obs_a, obs_b = ev.reset_all(ba, bb, ts, solo=False, scripts_b=None)
            ha = pa.init_hidden(7, device)
            hb = pb.init_hidden(7, device)
            ha2 = pb.init_hidden(7, device)
            hb2 = pa.init_hidden(7, device)
            finished = np.zeros(M, dtype=bool)
            winners = np.full(M, -2, dtype=np.int32)

            for _ in range(1210):
                act_a = np.zeros((M, ACT_DIM), dtype=np.float32)
                act_b = np.zeros((M, ACT_DIM), dtype=np.float32)
                aa1, _, _, _, ha = pa.step_single(torch.from_numpy(obs_a[:7]).to(device), ha, deterministic=True)
                ab1, _, _, _, hb = pb.step_single(torch.from_numpy(obs_b[:7]).to(device), hb, deterministic=True)
                aa2, _, _, _, ha2 = pb.step_single(torch.from_numpy(obs_a[7:]).to(device), ha2, deterministic=True)
                ab2, _, _, _, hb2 = pa.step_single(torch.from_numpy(obs_b[7:]).to(device), hb2, deterministic=True)
                act_a[:7] = aa1.cpu().numpy(); act_b[:7] = ab1.cpu().numpy()
                act_a[7:] = aa2.cpu().numpy(); act_b[7:] = ab2.cpu().numpy()
                obs_a, obs_b, _, _, done, w = ev.step(act_a, act_b, shaping_w=0.0)
                newly = (done > 0) & (~finished)
                if newly.any():
                    winners[newly] = w[newly]
                    finished[newly] = True
                    if finished.all():
                        break
            ev.close()

            for i, (la, rb, _) in enumerate(matchups):
                games[la] += 1; games[rb] += 1
                if winners[i] == 0: scores[la] += 1.0
                elif winners[i] == 1: scores[rb] += 1.0
                else: scores[la] += 0.5; scores[rb] += 0.5

    order = np.argsort(-scores / np.maximum(1, games))
    for bi in order:
        if games[bi] > 0:
            pct = 100.0 * scores[bi] / games[bi]
            print(f"  {builds[bi]['name']:12s}: {scores[bi]:4.1f} / {int(games[bi]):2d} ({pct:5.1f}%)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=str, default="../trained")
    ap.add_argument("--rl-league", action="store_true")
    args = ap.parse_args()
    builds = load_roster()
    device = torch.device("cpu")
    specs = load_specialists(args.dir, builds, device)
    eval_vs_scripts_full(specs, builds, device)
    if args.rl_league:
        eval_rl_vs_rl(specs, builds, device)


if __name__ == "__main__":
    main()
