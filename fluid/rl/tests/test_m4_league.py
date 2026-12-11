"""Milestone M4 (`league_trainer`, F17–F21) Unit & Live-Env Integration Tests.

Split cleanly into:
  - `TestM4UnitFast`: Deterministic, zero-physics unit tests (~2-4s) covering
    scripted bots, strict win rate & payoff matrix, PFSP, 6D BD archive vs FIFO,
    LeagueScheduler & exploiter zero shaping, ShapingAnnealer & compute_shaping_weight,
    PlateauDetector & PopArt-safe shrink_and_perturb, ScenarioDispatcher &
    FailureReplayBuffer, CurriculumController gates & cap, select_playoff_winner,
    train_team_v4 CLI defaults & presets, and dual-path imports.
  - `TestM4LiveEnvIntegration`: Real `core_team` Rust physics & CLI subprocess
    integration tests (scripted bots 1v1/2v2, train_team_v4 Stages 1/2/3 + resume
    + exports for attn_v4 & film_res_v4, eval_suite Tiers 1/2/3 + mixed-protocol v2,
    arena_bench playoff v4-vs-v4 & v4-vs-v2).

Run fast unit suite:
    python fluid/rl/tests/test_m4_league.py TestM4UnitFast -v

Run complete M4 suite:
    python fluid/rl/tests/test_m4_league.py -v
"""
from __future__ import annotations

import importlib
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
RL_DIR = os.path.dirname(TESTS_DIR)
FLUID_DIR = os.path.dirname(RL_DIR)
REPO_ROOT = os.path.dirname(FLUID_DIR)

for p in (RL_DIR, REPO_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import arena_bench
import brains_v4
import eval_suite
import league
import scripted_bots
import team_env
import train_team_v4


class TestM4UnitFast(unittest.TestCase):
    """Fast deterministic unit tests for M4 F17–F21 (zero physics simulation)."""

    def test_01_scripted_bots_contract_determinism_nan_wall_rolesplit(self):
        cbot = scripted_bots.ChaserShooterBot()
        rbot = scripted_bots.RoleSplit2v2Bot()

        rng = np.random.default_rng(123)
        obs = rng.uniform(-1.0, 1.0, size=(76,)).astype(np.float32)
        obs[3] = 0.75  # fuel
        obs[18] = 0.10  # away from wall
        obs[27] = 0.0   # not touching wall
        obs[28] = 0.40  # ball ahead
        obs[29] = 0.15
        obs[32] = 0.30

        a1 = cbot.act(obs, slot=0)
        a2 = cbot.act(obs, slot=0)
        self.assertEqual(a1.shape, (11,))
        self.assertEqual(a1.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(a1)))
        self.assertTrue(np.all(a1 >= -1.0) and np.all(a1 <= 1.0))
        np.testing.assert_array_equal(a1, a2)

        # NaN / Inf resilience
        bad_obs = np.full((76,), np.nan, dtype=np.float32)
        bad_obs[0] = np.inf
        bad_obs[1] = -np.inf
        for bot in (cbot, rbot):
            out = bot.act(bad_obs, slot=0)
            self.assertEqual(out.shape, (11,))
            self.assertEqual(out.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(out)))
            self.assertTrue(np.all(out >= -1.0) and np.all(out <= 1.0))

        # Wall-stuck obs (touch_wall=1, wall_prox=0.92, wn_fwd=-0.85 -> nose pinned in wall)
        wall_obs = np.zeros((76,), dtype=np.float32)
        wall_obs[3] = 0.80
        wall_obs[18] = 0.92
        wall_obs[19] = -0.85
        wall_obs[20] = 0.52
        wall_obs[27] = 1.0
        wall_obs[28] = 0.50
        wall_obs[32] = 0.40
        for bot in (cbot, rbot):
            w_act = bot.act(wall_obs, slot=0)
            self.assertLess(float(w_act[0]), 0.0, "Wall-stuck bot must reverse away from wall")
            self.assertGreater(abs(float(w_act[1])), 0.5, "Wall-stuck bot must pivot away from wall")

        # RoleSplit2v2Bot produces distinct actions for slot=0 (Striker) vs slot=1 (Sweeper)
        mid_obs = np.zeros((76,), dtype=np.float32)
        mid_obs[3] = 0.85   # plenty of fuel
        mid_obs[12] = 0.70  # plenty of time remaining
        mid_obs[28] = 0.80  # ball +320 px ahead
        mid_obs[29] = 0.10
        mid_obs[30] = 0.99
        mid_obs[32] = 0.55  # orb_dist ~ 385 px
        mid_obs[38] = 0.95  # opp goal ahead
        mid_obs[40] = 1.0
        mid_obs[42] = -0.80  # own goal -520 px behind -> d_orb_own ~ 840 px >= 520 px
        mid_obs[46] = 1.0    # teammate present
        mid_obs[47] = 0.40
        act_s0 = rbot.act(mid_obs, slot=0)
        act_s1 = rbot.act(mid_obs, slot=1)
        self.assertGreater(
            float(np.linalg.norm(act_s0 - act_s1)),
            0.25,
            "Striker (slot=0) and Sweeper (slot=1) must produce distinct actions",
        )

    def test_02_strict_win_rate_and_payoff_matrix(self):
        # Exact zero-draw-credit checks
        self.assertAlmostEqual(league.strict_win_rate(2, 17, 1), 0.10, places=9)
        self.assertEqual(league.strict_win_rate(0, 20, 0), 0.0)
        self.assertEqual(league.strict_win_rate(0, 0, 0), 0.0)
        self.assertEqual(league.strict_win_rate(10, 0, 0), 1.0)
        self.assertIs(eval_suite.strict_win_rate, league.strict_win_rate)
        self.assertIs(arena_bench.strict_win_rate, league.strict_win_rate)

        self.assertAlmostEqual(league.payoff_entry(0.10), -0.80, places=9)
        self.assertAlmostEqual(league.payoff_entry(0.0), -1.0, places=9)
        self.assertAlmostEqual(league.payoff_entry(0.5), 0.0, places=9)
        self.assertAlmostEqual(league.payoff_entry(1.0), 1.0, places=9)

        # Negative-sum Draws-as-Loss payoff matrix
        ids, mat = league.compute_payoff_matrix(
            {
                ("A", "B"): (0, 20, 0),
                ("B", "A"): (0, 20, 0),
                ("A", "A"): (0, 20, 0),
                ("B", "B"): (0, 20, 0),
            }
        )
        self.assertEqual(ids, ["A", "B"])
        self.assertAlmostEqual(float(mat[0, 1]), -1.0, places=9)
        self.assertAlmostEqual(float(mat[1, 0]), -1.0, places=9)
        self.assertLess(float(mat[0, 1] + mat[1, 0]), 0.0)

        # Exact league selection_score formula
        self.assertAlmostEqual(
            league.selection_score(0.60, 0.40, 1.5),
            100.0 * 0.60 + 15.0 * 0.40 + 4.0 * 1.5,
            places=9,
        )

    def test_03_pfsp_probabilities_draw_priority(self):
        p = league.pfsp_probabilities([0.0, 0.5, 0.9])
        self.assertEqual(p.shape, (3,))
        self.assertAlmostEqual(float(p.sum()), 1.0, places=9)
        self.assertTrue(np.all(p > 0.0))
        self.assertGreater(float(p[0]), float(p[1]))
        self.assertGreater(float(p[1]), float(p[2]))

        # Empty, single, uniform, and out-of-range clamped inputs
        self.assertEqual(league.pfsp_probabilities([]).size, 0)
        p1 = league.pfsp_probabilities([0.4])
        self.assertAlmostEqual(float(p1[0]), 1.0, places=9)
        pu = league.pfsp_probabilities([1.0, 1.0, 1.0, 1.0], eps=0.0)
        np.testing.assert_allclose(pu, np.full((4,), 0.25))
        p_dict = league.pfsp_probabilities({"a": -0.5, "b": 1.5})
        self.assertGreater(float(p_dict[0]), float(p_dict[1]))

    def test_04_behavioral_archive_diversity_eviction_vs_fifo(self):
        arch = league.BehavioralArchive(k_max=24)
        # 1 protected anchor
        arch.add("anchor_0", [0.10, 0.10, 0.10, 0.10, 0.10, 0.10], strict_wr=0.30, is_anchor=True)
        # 3 top-WR champions
        for k in range(3):
            arch.add(
                f"champ_{k}",
                [0.50 + 0.02 * k, 0.50, 0.50, 0.50, 0.50, 0.50],
                strict_wr=0.90 + 0.02 * k,
            )
        # 5 distinct high-diversity early outliers (low WR, early insertion)
        outliers = [
            ("outlier_0", [0.98, 0.02, 0.98, 0.02, 0.98, 0.02]),
            ("outlier_1", [0.02, 0.98, 0.02, 0.98, 0.02, 0.98]),
            ("outlier_2", [0.98, 0.98, 0.02, 0.02, 0.98, 0.98]),
            ("outlier_3", [0.02, 0.02, 0.98, 0.98, 0.02, 0.02]),
            ("outlier_4", [0.98, 0.02, 0.02, 0.98, 0.98, 0.02]),
        ]
        for oid, obd in outliers:
            arch.add(oid, obd, strict_wr=0.15)

        # Now flood with 30 tightly clustered entries around [0.35, 0.35, ...]
        rng = np.random.default_rng(7)
        fifo_bds = []
        for i in range(30):
            cbd = np.clip(np.full((6,), 0.35) + rng.normal(0.0, 0.008, size=(6,)), 0.0, 1.0)
            arch.add(f"cluster_{i}", cbd, strict_wr=0.45)
            fifo_bds.append(cbd)

        self.assertEqual(len(arch), 24)
        ids_present = {e.entry_id for e in arch.entries}
        self.assertIn("anchor_0", ids_present)
        for k in range(3):
            self.assertIn(f"champ_{k}", ids_present)
        for oid, _ in outliers:
            self.assertIn(oid, ids_present, f"Distinct outlier {oid} should survive diversity eviction")

        # Compare mean NN distance against naive FIFO keeping last 24 clustered entries
        spread = arch.diversity_spread()
        fifo_last24 = np.stack(fifo_bds[-24:], axis=0)
        diff = fifo_last24[:, None, :] - fifo_last24[None, :, :]
        dmat = np.sqrt(np.sum(diff * diff, axis=-1))
        np.fill_diagonal(dmat, np.inf)
        fifo_nn = float(dmat.min(axis=1).mean())
        self.assertGreater(spread["mean_nn_dist"], fifo_nn * 5.0)

        # Round-trip state_dict / load_state_dict
        sd = arch.state_dict()
        arch2 = league.BehavioralArchive(k_max=24)
        arch2.load_state_dict(sd)
        self.assertEqual([e.entry_id for e in arch2.entries], [e.entry_id for e in arch.entries])

    def test_05_league_scheduler_and_exploiter_zero_shaping(self):
        sched_a = league.LeagueScheduler(seed=42)
        sched_b = league.LeagueScheduler(seed=42)
        roles_seen: set[str] = set()
        for u in range(40):
            info_a = sched_a.next_role(update_idx=u)
            info_b = sched_b.next_role(update_idx=u)
            self.assertEqual(info_a, info_b)
            role = info_a["role"]
            roles_seen.add(role)
            if u == 0:
                self.assertEqual(role, league.ROLE_MAIN)
            if role in (league.ROLE_MAIN_EXPLOITER, league.ROLE_LEAGUE_EXPLOITER):
                self.assertEqual(info_a["shaping_w"], 0.0)

        self.assertEqual(
            roles_seen,
            {league.ROLE_MAIN, league.ROLE_MAIN_EXPLOITER, league.ROLE_LEAGUE_EXPLOITER},
        )

        # Draws drive opponent EMA toward 0.0
        ema1 = sched_a.update_match_result("opp_draw", 0, 10, 0)
        self.assertEqual(ema1, 0.0)
        # Exploiter graduation triggers reset_exploiter
        grad = sched_a.check_exploiter_graduation(league.ROLE_MAIN_EXPLOITER, 7, 1, 2)
        self.assertTrue(grad)

        # State dict round-trip
        st = sched_a.state_dict()
        sched_c = league.LeagueScheduler(seed=999)
        sched_c.load_state_dict(st)
        self.assertEqual(sched_c.get_opponent_wr("opp_draw"), 0.0)

    def test_06_shaping_annealer_and_compute_shaping_weight(self):
        self.assertIs(train_team_v4.compute_shaping_weight, league.compute_shaping_weight)
        self.assertAlmostEqual(league.compute_shaping_weight(0.0), 0.25, places=9)
        self.assertAlmostEqual(league.compute_shaping_weight(-0.1), 0.25, places=9)

        fracs = [0.0, 0.10, 0.20, 0.30, 0.39, 0.40, 0.50, 1.0]
        vals = [league.compute_shaping_weight(f) for f in fracs]
        for i in range(len(vals) - 1):
            self.assertGreaterEqual(vals[i], vals[i + 1])
        for f in (0.40, 0.50, 0.80, 1.0):
            self.assertEqual(league.compute_shaping_weight(f), 0.0)

        ann = league.ShapingAnnealer()
        self.assertAlmostEqual(ann.weight(1, 0.0), 1.00, places=9)
        self.assertAlmostEqual(ann.weight(1, 1.0), 0.25, places=9)
        self.assertAlmostEqual(ann.weight(2, 0.0), 0.40, places=9)
        self.assertAlmostEqual(ann.weight(2, 1.0), 0.05, places=9)
        self.assertAlmostEqual(ann.weight(3, 0.0, role="main"), 0.25, places=9)
        self.assertEqual(ann.weight(3, 0.40, role="main"), 0.0)
        self.assertEqual(ann.weight(3, 0.0, role="main_exploiter"), 0.0)
        self.assertEqual(ann.weight(3, 0.0, role="league_exploiter"), 0.0)

        # Metric gate steps down by 0.05 only when goals >= 1.4 and draw_rate <= 0.30
        w_before = ann.stage3_metric_w
        ann.on_eval_gate(goals_per_match=1.0, draw_rate=0.50)
        self.assertEqual(ann.stage3_metric_w, w_before)
        ann.on_eval_gate(goals_per_match=1.8, draw_rate=0.20)
        self.assertAlmostEqual(ann.stage3_metric_w, w_before - 0.05, places=9)

    def test_07_plateau_detector_and_shrink_and_perturb(self):
        det = league.PlateauDetector(patience=3, min_wr_gain=0.02, cooldown_evals=2)
        # Improving series never triggers
        for wr in (0.20, 0.30, 0.40, 0.50):
            self.assertFalse(det.observe(wr, entropy=4.0)["triggered"])
        # Stagnant series triggers on 3rd stagnant eval via alias `.update()`
        self.assertFalse(det.update(0.50, entropy=4.0)["triggered"])
        self.assertFalse(det.update(0.51, entropy=4.0)["triggered"])
        res = det.update(0.50, entropy=4.0)
        self.assertTrue(res["triggered"])
        self.assertEqual(res["triggers_count"], 1)
        # Respects cooldown
        self.assertFalse(det.observe(0.50, entropy=4.0)["triggered"])

        # Shrink-and-perturb on BOTH attn_v4 and film_res_v4 preserving PopArt buffers
        for arch in brains_v4.VALID_ARCHS_V4:
            b1 = brains_v4.make_brain_v4(arch=arch)
            b1.update_popart(torch.tensor([10.0, -5.0, 2.0, 8.0]))
            b2 = brains_v4.make_brain_v4(arch=arch)
            b2.load_state_dict(b1.state_dict())

            mu_before = b1.v_popart.mu.clone()
            nu_before = b1.v_popart.nu.clone()
            sig_before = b1.v_popart.sigma.clone()
            deb_before = b1.v_popart.debias.clone()
            w_before = b1.act_head.weight.detach().clone()

            league.shrink_and_perturb(b1, alpha=0.8, beta=0.2, seed=7)
            league.shrink_and_perturb(b2, alpha=0.8, beta=0.2, seed=7)

            # Bitwise PopArt preservation
            self.assertTrue(torch.equal(b1.v_popart.mu, mu_before))
            self.assertTrue(torch.equal(b1.v_popart.nu, nu_before))
            self.assertTrue(torch.equal(b1.v_popart.sigma, sig_before))
            self.assertTrue(torch.equal(b1.v_popart.debias, deb_before))
            # Parameters changed and deterministic across identical seed
            self.assertFalse(torch.allclose(b1.act_head.weight.detach(), w_before))
            for (n1, p1), (_, p2) in zip(b1.named_parameters(), b2.named_parameters()):
                self.assertTrue(torch.equal(p1, p2), f"Mismatch on param {n1}")

            # Finite forward + backward after S&P
            obs_t = torch.randn(4, 2, 76)
            gs_t = torch.randn(4, 2, 88)
            raw_t = torch.randn(4, 2, 11)
            ha0, hv0 = b1.init_state(2, torch.device("cpu"))
            lp, ent, vn, aux = b1.eval_seq(obs_t, gs_t, raw_t, ha0, hv0)
            loss = -lp.mean() + vn.pow(2).mean() + aux.pow(2).mean() - 0.01 * ent.mean()
            loss.backward()
            for p in b1.parameters():
                if p.grad is not None:
                    self.assertTrue(torch.all(torch.isfinite(p.grad)))

        # Generic torch.nn.Module support + pure shrink beta=0.0
        lin = nn.Linear(8, 4)
        w0 = lin.weight.detach().clone()
        league.shrink_and_perturb(lin, alpha=0.5, beta=0.0, seed=11)
        self.assertTrue(torch.allclose(lin.weight.detach(), 0.5 * w0))
        league.shrink_and_perturb(lin, alpha=0.8, beta=0.2, seed=11)
        self.assertTrue(torch.all(torch.isfinite(lin.weight)))

    def test_08_scenario_dispatcher_and_failure_replay_buffer(self):
        rng = np.random.default_rng(2025)
        n = 10000
        draws = [league.sample_scenario_id(tactical_frac=0.25, rng=rng) for _ in range(n)]
        tactical_count = sum(1 for x in draws if x != 0)
        frac = tactical_count / n
        self.assertGreaterEqual(frac, 0.22)
        self.assertLessEqual(frac, 0.28)
        for sid in range(1, 7):
            cnt = sum(1 for x in draws if x == sid)
            self.assertGreater(cnt, 250, f"Tactical scenario {sid} underrepresented: {cnt}")

        self.assertEqual(league.sample_scenario_id(tactical_frac=0.0, rng=rng), 0)
        self.assertIn(league.sample_scenario_id(tactical_frac=1.0, rng=rng), range(1, 7))

        # FailureReplayBuffer capacity & sampling
        buf = league.FailureReplayBuffer(capacity=8)
        self.assertIsNone(buf.sample(rng=rng))
        for i in range(15):
            buf.push(scenario_id=(i % 6) + 1, seed=100 + i, bot_ids=[16, 18, 16, 18], reason="draw")
        self.assertEqual(len(buf), 8)
        one = buf.sample(rng=rng)
        self.assertIsInstance(one, dict)
        self.assertIn(one["scenario_id"], range(1, 7))
        batch = buf.sample(rng=rng, k=4)
        self.assertEqual(len(batch), 4)

        # ScenarioDispatcher records draws & losses, ignores clean wins
        disp = league.ScenarioDispatcher(tactical_frac=0.25, failure_capacity=8, seed=99)
        self.assertFalse(disp.record_episode_outcome(0, 1, [16, 18, 16, 18], 2, 0, win=0, wall_stuck_b=0.01))
        self.assertTrue(disp.record_episode_outcome(3, 2, [16, 18, 16, 18], 0, 0, win=-1, wall_stuck_b=0.01))
        self.assertEqual(len(disp.failure_buffer), 1)

    def test_09_curriculum_controller_gates_and_cap(self):
        ctrl = train_team_v4.CurriculumController(stage=1)
        self.assertIs(type(ctrl.stage), int)
        self.assertIs(type(ctrl.current_stage), int)
        self.assertEqual(ctrl.stage, 1)
        self.assertEqual(ctrl.current_stage, 1)

        with self.assertRaises(TypeError):
            train_team_v4.CurriculumController(stage=True)  # type: ignore[arg-type]

        # 30 weak updates must NEVER promote
        for _ in range(30):
            self.assertFalse(ctrl.update({"goal_rate": 0.40, "wall_stuck": 0.10}))
        self.assertEqual(ctrl.stage, 1)

        # High overall goal_rate but weak slice or high wall_stuck must hold at 1
        self.assertFalse(ctrl.update({"goal_rate": 0.92, "behind_goal_rate": 0.50, "wall_stuck": 0.01}))
        self.assertFalse(ctrl.update({"goal_rate": 0.92, "wall_stuck": 0.05}))
        self.assertEqual(ctrl.stage, 1)

        # Strong Stage 1 promotes 1 -> 2
        self.assertTrue(
            ctrl.update(
                {
                    "goal_rate": 0.90,
                    "slice_goal_rates": {"a": 0.85, "b": 0.90, "c": 0.90, "d": 0.95},
                    "wall_stuck": 0.01,
                }
            )
        )
        self.assertEqual(ctrl.stage, 2)
        self.assertEqual(ctrl.current_stage, 2)

        # Weak Stage 2 metrics hold at 2
        self.assertFalse(ctrl.update({"strict_wr": 0.75, "draw_rate": 0.25, "wall_stuck": 0.01, "limp_frac": 0.02}))
        self.assertFalse(ctrl.update({"strict_wr": 0.75, "draw_rate": 0.10, "wall_stuck": 0.01, "limp_frac": 0.12}))
        self.assertFalse(ctrl.update({"strict_wr": 0.55, "draw_rate": 0.10, "wall_stuck": 0.01, "limp_frac": 0.02}))
        self.assertEqual(ctrl.stage, 2)

        # Strong Stage 2 promotes 2 -> 3
        self.assertTrue(ctrl.update({"strict_wr": 0.75, "draw_rate": 0.10, "wall_stuck": 0.01, "limp_frac": 0.04}))
        self.assertEqual(ctrl.stage, 3)

        # Capped at 3
        for _ in range(5):
            self.assertFalse(ctrl.update({"strict_wr": 1.0, "draw_rate": 0.0, "wall_stuck": 0.0, "limp_frac": 0.0}))
        self.assertEqual(ctrl.stage, 3)

    def test_10_select_playoff_winner_strict_wr_and_gd_tiebreak(self):
        # 3W-0D-17L (strict_wr=0.15, gd=-1.0) MUST beat 2W-17D-1L (strict_wr=0.10, gd=+0.05)
        c_draw_farmer = {"id": "draw_farmer", "w_d_l": [2, 17, 1], "gd": 0.05}
        c_real_winner = {"id": "real_winner", "w_d_l": [3, 0, 17], "gd": -1.0}
        win = arena_bench.select_playoff_winner([c_draw_farmer, c_real_winner])
        self.assertEqual(win["id"], "real_winner")
        self.assertAlmostEqual(win["strict_wr"], 0.15, places=6)

        # Exact strict_wr tie breaks deterministically by higher GD
        t1 = {"id": "low_gd", "w_d_l": [6, 4, 10], "gd": -0.20}
        t2 = {"id": "high_gd", "w_d_l": [6, 4, 10], "gd": 0.80}
        win_tie = arena_bench.select_playoff_winner([t1, t2])
        self.assertEqual(win_tie["id"], "high_gd")

        # Empty list or duplicate IDs raise ValueError
        with self.assertRaises(ValueError):
            arena_bench.select_playoff_winner([])
        with self.assertRaises(ValueError):
            arena_bench.select_playoff_winner([{"id": "dup", "strict_wr": 0.5}, {"id": "dup", "strict_wr": 0.6}])

    def test_11_train_team_v4_cli_defaults_presets_and_dual_imports(self):
        ap = train_team_v4.build_arg_parser()
        defaults = ap.parse_args([])
        self.assertEqual(defaults.horizon, 256)
        self.assertEqual(defaults.seq_len, 64)
        self.assertAlmostEqual(defaults.gamma, 0.996, places=9)
        self.assertAlmostEqual(defaults.gae_lambda, 0.96, places=9)
        self.assertEqual(defaults.arch, "attn_v4")
        self.assertEqual(defaults.start_stage, 1)

        # Dual --resume syntax
        r_flag, _ = train_team_v4.parse_args(["--resume", "--ckpt", "foo.pt"])
        self.assertEqual(r_flag.resume, "__USE_CKPT__")
        self.assertEqual(r_flag.ckpt, "foo.pt")
        r_path, _ = train_team_v4.parse_args(["--resume", "bar.pt"])
        self.assertEqual(r_path.resume, "bar.pt")

        # Stage lock & preset override
        p_args, _ = train_team_v4.parse_args(["--preset", "quick", "--updates", "3", "--stage", "2"])
        self.assertEqual(p_args.envs, 4)
        self.assertEqual(p_args.horizon, 64)
        self.assertEqual(p_args.updates, 3)
        self.assertEqual(p_args.stage, "2")

        # Package-style dual-path imports
        for mod_name in (
            "fluid.rl.scripted_bots",
            "fluid.rl.league",
            "fluid.rl.eval_suite",
            "fluid.rl.train_team_v4",
            "fluid.rl.arena_bench",
        ):
            mod = importlib.import_module(mod_name)
            self.assertIsNotNone(mod)

    def test_11b_hardening_regressions_nonfinite_gates_and_league_guards(self):
        # 1 & 2. CurriculumController Stage 1->2 must block on ANY NaN/Inf metric or non-leading NaN slice
        c1 = train_team_v4.CurriculumController(stage=1)
        self.assertFalse(
            c1.update({"goal_rate": 0.95, "slice_goal_rates": [0.95] * 4, "wall_stuck": float("nan")})
        )
        self.assertFalse(
            c1.update({"goal_rate": 0.95, "slice_goal_rates": [0.95] * 4, "wall_stuck": float("inf")})
        )
        self.assertFalse(
            c1.update({"goal_rate": 0.95, "slice_goal_rates": [0.95] * 4, "wall_stuck": float("-inf")})
        )
        self.assertFalse(
            c1.update({"goal_rate": float("nan"), "slice_goal_rates": [0.95] * 4, "wall_stuck": 0.01})
        )
        self.assertFalse(
            c1.update({"goal_rate": float("inf"), "slice_goal_rates": [0.95] * 4, "wall_stuck": 0.01})
        )
        # Non-leading NaN inside slice_goal_rates / per_slice / explicit slice keys
        self.assertFalse(
            c1.update(
                {
                    "goal_rate": 0.95,
                    "slice_goal_rates": [0.95, float("nan"), 0.95, 0.95],
                    "wall_stuck": 0.01,
                }
            )
        )
        self.assertFalse(
            c1.update(
                {
                    "goal_rate": 0.95,
                    "per_slice": {
                        "s0": {"goal_rate": 0.95},
                        "s1": {"goal_rate": float("nan")},
                    },
                    "wall_stuck": 0.01,
                }
            )
        )
        self.assertFalse(
            c1.update(
                {
                    "goal_rate": 0.95,
                    "behind_goal_rate": 0.95,
                    "wall_goal_rate": float("nan"),
                    "wall_stuck": 0.01,
                }
            )
        )
        self.assertEqual(c1.stage, 1)

        # Stage 2->3 must block on NaN/Inf in strict_wr, draw_rate, wall_stuck, or limp
        c2 = train_team_v4.CurriculumController(stage=2)
        for bad_metrics in (
            {"strict_wr": 0.85, "draw_rate": 0.05, "wall_stuck": 0.01, "limp": float("inf")},
            {"strict_wr": 0.85, "draw_rate": 0.05, "wall_stuck": 0.01, "limp": float("nan")},
            {"strict_wr": 0.85, "draw_rate": 0.05, "wall_stuck": float("nan"), "limp": 0.01},
            {"strict_wr": 0.85, "draw_rate": float("nan"), "wall_stuck": 0.01, "limp": 0.01},
            {"strict_wr": float("nan"), "draw_rate": 0.05, "wall_stuck": 0.01, "limp": 0.01},
            {"strict_wr": float("inf"), "draw_rate": 0.05, "wall_stuck": 0.01, "limp": 0.01},
        ):
            self.assertFalse(c2.update(bad_metrics), f"Must block on {bad_metrics}")
        self.assertEqual(c2.stage, 2)

        # 3. per_slice lacking "goal_rate" must NOT raise ValueError (falls back cleanly to goal_rate)
        c1_ps = train_team_v4.CurriculumController(stage=1)
        self.assertFalse(
            c1_ps.update({"goal_rate": 0.60, "per_slice": {"s0": {"other": 1.0}}, "wall_stuck": 0.01})
        )
        self.assertEqual(c1_ps.stage, 1)
        self.assertTrue(
            c1_ps.update({"goal_rate": 0.90, "per_slice": {"s0": {"other": 1.0}}, "wall_stuck": 0.01})
        )
        self.assertEqual(c1_ps.stage, 2)

        # 4. np.bool_ rejection in both __init__ and load_state_dict
        with self.assertRaises(TypeError):
            train_team_v4.CurriculumController(stage=np.bool_(True))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            c1.load_state_dict({"stage": np.bool_(True)})
        with self.assertRaises(TypeError):
            c1.load_state_dict({"stage": True})

        # 5. ScenarioDispatcher(failure_replay_frac=0.0) strictly disables failure replay
        disp = league.ScenarioDispatcher(tactical_frac=1.0, failure_replay_frac=0.0, seed=11)
        for i in range(64):
            disp.failure_buffer.push(scenario_id=6, seed=100 + i, bot_ids=[16, 18, 16, 18], reason="draw")
        draws = [disp.sample_scenario_id() for _ in range(3000)]
        sid6_frac = sum(1 for x in draws if x == 6) / len(draws)
        self.assertLess(
            sid6_frac,
            0.22,
            f"failure_replay_frac=0.0 leaked failure buffer bias into sample_scenario_id: {sid6_frac:.3f}",
        )
        self.assertGreater(sid6_frac, 0.12)

        # 6. LeagueScheduler.update_match_result(opp, 0, 0, 0) preserves EMA unchanged
        sched = league.LeagueScheduler(seed=42)
        self.assertAlmostEqual(sched.update_match_result("opp_a", 10, 0, 0), 1.0, places=9)
        self.assertAlmostEqual(sched.update_match_result("opp_a", 0, 0, 0), 1.0, places=9)
        self.assertAlmostEqual(sched.get_opponent_wr("opp_a"), 1.0, places=9)
        self.assertAlmostEqual(
            sched.update_match_result("opp_unseen", 0, 0, 0),
            sched.new_opp_init_wr,
            places=9,
        )

        # 7. compute_shaping_weight rejects non-finite start_w and zero_at_frac
        for bad_kwargs in (
            {"zero_at_frac": float("nan")},
            {"zero_at_frac": float("inf")},
            {"start_w": float("nan")},
            {"start_w": float("inf")},
        ):
            with self.assertRaises(ValueError):
                league.compute_shaping_weight(0.1, **bad_kwargs)

        # 8. ArchiveEntry rejects non-finite strict_wr
        for bad_wr in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                league.ArchiveEntry(entry_id="bad_wr", bd=[0.5] * 6, strict_wr=bad_wr)

        # 9. Bare --resume <path> defaults out_dir to dirname(resume)
        with tempfile.TemporaryDirectory() as tmpd:
            fake_ckpt = os.path.join(tmpd, "model.pt")
            r_args, _ = train_team_v4.parse_args(["--resume", fake_ckpt])
            resolved = train_team_v4._resolve_paths(r_args)
            self.assertEqual(resolved["out_dir"], os.path.abspath(tmpd))


class TestM4LiveEnvIntegration(unittest.TestCase):
    """Live `core_team` physics & CLI subprocess integration tests (all outputs in tmpdir)."""

    def test_12_live_env_scripted_bots_1v1_and_2v2(self):
        orgs, brains_v4 = team_env.load_organisms_and_brains(prefer_v2=True)

        # 1v1 ChaserShooterBot
        cbot = scripted_bots.ChaserShooterBot()
        ev1 = team_env.VecTeamFluidEnvV4(orgs, brains_v4, n_envs=2, n_per_team=1, mode=team_env.MODE_DUEL_1V1)
        try:
            ev1.reset_scenario(0, [16, 18], scenario_id=0, seed=101)
            ev1.reset_scenario(1, [18, 12], scenario_id=0, seed=102)
            for _ in range(160):
                acts = np.zeros((2, 2, 11), dtype=np.float32)
                for e in range(2):
                    for a in range(2):
                        acts[e, a] = cbot.act(ev1.obs[e, a], slot=0)
                obs, gs, rew, done, win, ko = ev1.step_v4(acts, shaping_w=0.0)
                self.assertTrue(np.all(np.isfinite(obs)))
                self.assertTrue(np.all(np.isfinite(rew)))
            st1 = ev1.stats_v4()
            self.assertTrue(np.all(np.isfinite(st1)))
            self.assertGreater(float(st1[:, 5].sum()), 0.0, "1v1 scripted bots must contact the orb")
        finally:
            ev1.close()

        # 2v2 RoleSplit2v2Bot
        rbot = scripted_bots.RoleSplit2v2Bot()
        ev2 = team_env.VecTeamFluidEnvV4(orgs, brains_v4, n_envs=2, n_per_team=2, mode=team_env.MODE_MATCH_2V2)
        try:
            ev2.reset_scenario(0, [16, 18, 16, 18], scenario_id=0, seed=201)
            ev2.reset_scenario(1, [18, 12, 16, 12], scenario_id=0, seed=202)
            slots = np.array([0, 1, 0, 1], dtype=np.int32)
            for _ in range(220):
                acts = np.zeros((2, 4, 11), dtype=np.float32)
                for e in range(2):
                    acts[e] = rbot.act_batch(ev2.obs[e], slots=slots)
                obs, gs, rew, done, win, ko = ev2.step_v4(acts, shaping_w=0.0)
                self.assertTrue(np.all(np.isfinite(obs)))
            st2 = ev2.stats_v4()
            self.assertGreater(float(st2[:, 5].sum()), 0.0, "2v2 scripted bots must contact the orb")
            self.assertGreater(float(st2[:, 12].mean()), 40.0, "2v2 bots must maintain teammate spacing")
            self.assertGreater(float(st2[:, 13].mean()), 15.0, "2v2 bots must differentiate Striker/Sweeper depth")
        finally:
            ev2.close()

    def test_13_train_team_v4_stages_1_2_3_resume_and_exports(self):
        py = sys.executable
        trainer = os.path.join(RL_DIR, "train_team_v4.py")
        with tempfile.TemporaryDirectory() as td:
            # Stage 1
            ck1 = os.path.join(td, "s1.pt")
            js1 = os.path.join(td, "s1.json")
            r1 = subprocess.run(
                [py, trainer, "--arch", "attn_v4", "--stage", "1", "--envs", "2",
                 "--horizon", "32", "--seq-len", "16", "--updates", "2", "--eval-games", "2",
                 "--ckpt", ck1, "--out", js1, "--device", "cpu"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r1.returncode, 0, msg=f"Stage 1 failed:\n{r1.stdout}\n{r1.stderr}")
            self.assertTrue(os.path.isfile(ck1))
            self.assertTrue(os.path.isfile(js1))

            # Stage 2
            ck2 = os.path.join(td, "s2.pt")
            js2 = os.path.join(td, "s2.json")
            r2 = subprocess.run(
                [py, trainer, "--arch", "attn_v4", "--stage", "2", "--envs", "2",
                 "--horizon", "32", "--seq-len", "16", "--updates", "2", "--eval-games", "2",
                 "--ckpt", ck2, "--out", js2, "--device", "cpu"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r2.returncode, 0, msg=f"Stage 2 failed:\n{r2.stdout}\n{r2.stderr}")
            self.assertTrue(os.path.isfile(ck2))
            self.assertTrue(os.path.isfile(js2))

            # Stage 3 + Resume
            s3_dir = os.path.join(td, "s3_attn")
            ck3 = os.path.join(s3_dir, "attn_s3.pt")
            js3 = os.path.join(s3_dir, "attn_s3.json")
            r3 = subprocess.run(
                [py, trainer, "--arch", "attn_v4", "--start-stage", "3", "--envs", "4",
                 "--horizon", "32", "--seq-len", "16", "--updates", "2", "--eval-games", "2",
                 "--out-dir", s3_dir, "--ckpt", ck3, "--out", js3, "--device", "cpu"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r3.returncode, 0, msg=f"Stage 3 failed:\n{r3.stdout}\n{r3.stderr}")
            b_before, meta_before = brains_v4.load_brain_v4_ckpt(ck3, device="cpu")
            self.assertEqual(meta_before["total_updates"], 2)
            self.assertEqual(meta_before["baseline_v2_train_envs"], 0)
            w_mid = b_before.act_head.weight.detach().clone()

            # Resume for 2 more updates
            r3_res = subprocess.run(
                [py, trainer, "--arch", "attn_v4", "--resume", "--ckpt", ck3, "--out", js3,
                 "--out-dir", s3_dir, "--envs", "4", "--horizon", "32", "--seq-len", "16",
                 "--updates", "2", "--eval-games", "2", "--device", "cpu"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r3_res.returncode, 0, msg=f"Resume failed:\n{r3_res.stdout}\n{r3_res.stderr}")
            b_after, meta_after = brains_v4.load_brain_v4_ckpt(ck3, device="cpu")
            self.assertEqual(meta_after["total_updates"], 4)
            self.assertFalse(torch.allclose(b_after.act_head.weight.detach(), w_mid))
            self.assertLess(os.path.getsize(js3), 500 * 1024)
            b_json, _ = brains_v4.load_brain_v4_json(js3, device="cpu")
            self.assertEqual(b_json.arch, "attn_v4")

            metrics_path = os.path.join(s3_dir, "metrics.jsonl")
            self.assertTrue(os.path.isfile(metrics_path))
            with open(metrics_path, "r", encoding="utf-8") as f:
                lines = [json.loads(line) for line in f if line.strip()]
            self.assertGreaterEqual(len(lines), 2)
            self.assertEqual(lines[-1]["baseline_v2_train_envs"], 0)
            self.assertIn("paradigm_indicators", lines[-1])

            # Track B (film_res_v4) Stage 3
            fb_dir = os.path.join(td, "s3_film")
            r_fb = subprocess.run(
                [py, trainer, "--arch", "film_res_v4", "--start-stage", "3", "--envs", "2",
                 "--horizon", "32", "--seq-len", "16", "--updates", "2", "--eval-games", "2",
                 "--out-dir", fb_dir, "--device", "cpu"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_fb.returncode, 0, msg=f"film_res_v4 failed:\n{r_fb.stdout}\n{r_fb.stderr}")
            fb_json = os.path.join(fb_dir, "film_res_v4_latest.json")
            self.assertTrue(os.path.isfile(fb_json))
            self.assertLess(os.path.getsize(fb_json), 500 * 1024)

    def test_14_eval_suite_tiers_1_2_3_and_mixed_protocol_v2(self):
        py = sys.executable
        ev_script = os.path.join(RL_DIR, "eval_suite.py")
        with tempfile.TemporaryDirectory() as td:
            ck = os.path.join(td, "eval_attn.pt")
            out_json = os.path.join(td, "eval_report.json")
            b = brains_v4.make_brain_v4("attn_v4")
            brains_v4.save_brain_v4_ckpt(b, ck, meta={"arch": "attn_v4"})

            r = subprocess.run(
                [py, ev_script, "--ckpt", ck, "--games", "4", "--drill-per-slice", "2",
                 "--out-json", out_json, "--device", "cpu"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r.returncode, 0, msg=f"eval_suite failed:\n{r.stdout}\n{r.stderr}")
            with open(out_json, "r", encoding="utf-8") as f:
                rep = json.load(f)
            self.assertIn("tier1", rep)
            self.assertIn("tier2", rep)
            self.assertIn("tier3", rep)
            self.assertIn("per_slice", rep["tier1"])
            self.assertIn("strict_wr", rep["tier2"])
            self.assertIn("vs_scripted_2v2", rep["tier3"])
            self.assertIn("baseline_v2", rep["tier3"])
            for k in ("light_std", "light_fuel", "light_orb_dist", "light_score_urgency", "light_teammate_dist"):
                self.assertTrue(math.isfinite(float(rep[k])), f"{k} must be finite")

    def test_15_arena_bench_playoff_v4_vs_v4_and_v4_vs_v2(self):
        py = sys.executable
        ab_script = os.path.join(RL_DIR, "arena_bench.py")
        with tempfile.TemporaryDirectory() as td:
            ck_a = os.path.join(td, "cand_attn.pt")
            ck_b = os.path.join(td, "cand_film.pt")
            out_ab = os.path.join(td, "playoff_result.json")
            brains_v4.save_brain_v4_ckpt(brains_v4.make_brain_v4("attn_v4"), ck_a)
            brains_v4.save_brain_v4_ckpt(brains_v4.make_brain_v4("film_res_v4"), ck_b)

            r1 = subprocess.run(
                [py, ab_script, "--ckpt-a", ck_a, "--squad-a", "16,18",
                 "--ckpt-b", ck_b, "--squad-b", "16,18", "--games", "4",
                 "--seed-base", "9000", "--out-json", out_ab, "--device", "cpu"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r1.returncode, 0, msg=f"arena_bench v4 vs v4 failed:\n{r1.stdout}\n{r1.stderr}")
            with open(out_ab, "r", encoding="utf-8") as f:
                res = json.load(f)
            for req_key in ("winner_id", "winner_arch", "winner_ckpt", "winner_json", "candidates", "head_to_head", "qa_passed"):
                self.assertIn(req_key, res)
            self.assertEqual(len(res["candidates"]), 2)
            self.assertNotEqual(res["candidates"][0]["id"], res["candidates"][1]["id"])
            for c in res["candidates"]:
                self.assertEqual(sum(c["w_d_l"]), 4)
            expected_winner = arena_bench.select_playoff_winner(res["candidates"])
            self.assertEqual(res["winner_id"], expected_winner["id"])
            self.assertTrue(os.path.isfile(res["winner_json"]))

            # Mixed-protocol V4 vs legacy baseline_v2_cortex.json
            base_v2 = os.path.join(FLUID_DIR, "trained", "baseline_v2_cortex.json")
            out_v2 = os.path.join(td, "playoff_v2.json")
            r2 = subprocess.run(
                [py, ab_script, "--ckpt-a", ck_a, "--squad-a", "16,18",
                 "--ckpt-b", base_v2, "--squad-b", "5,4", "--games", "2",
                 "--seed-base", "9100", "--out-json", out_v2, "--device", "cpu"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r2.returncode, 0, msg=f"arena_bench v4 vs v2 failed:\n{r2.stdout}\n{r2.stderr}")
            with open(out_v2, "r", encoding="utf-8") as f:
                res2 = json.load(f)
            self.assertEqual(sum(res2["candidates"][0]["w_d_l"]), 2)


if __name__ == "__main__":
    unittest.main()
