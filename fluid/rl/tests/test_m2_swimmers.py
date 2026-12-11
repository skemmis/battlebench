"""Milestone M2 Certified Agile Stage-1 Swimmers Verification Suite.

Runs directly via stdlib unittest:
    /home/antigravity/skemmis/battlebench/contraptions/rl/.venv/bin/python fluid/rl/tests/test_m2_swimmers.py -v
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import math
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
RL_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
FLUID_DIR = os.path.abspath(os.path.join(RL_DIR, ".."))
TRAINED_DIR = os.path.join(FLUID_DIR, "trained")
if RL_DIR not in sys.path:
    sys.path.insert(0, RL_DIR)

from team_env import (
    CORTEX_V4_ACT_DIM,
    MODE_DRILL_1V0,
    MODE_MATCH_2V2,
    PROTO_V2,
    PROTO_V4,
    SCENARIO_STANDARD,
    VecS1AgilityEnv,
    VecTeamFluidEnvV4,
    load_organisms_and_brains,
    pack_brains,
)
from certify_swimmers import (
    ALL_CERT_SPECIES_IDS,
    FALLBACK_SPECIES_IDS,
    TRAINED_SPECIES_IDS,
    UNSEEN_CORNER_SEEDS,
    UNSEEN_OPEN_TRIALS,
    UNSEEN_STRAIGHT_WALL_SEEDS,
    certify_species,
    resolve_brain_path,
    validate_schema,
    verify_rust_js_parity,
)
from train_s1_v2 import (
    BatchedPopulationPolicy,
    BodySpec,
    evaluate_population_on_body,
    init_theta_orthogonal,
    pack_dict_to_theta,
    theta_to_json_dict,
)


_NODE_2V2_PARITY_SCRIPT = r"""
import { readFileSync } from 'node:fs';
import { ORGANISMS } from './src/organisms.js';
import { loadLocalPolicy } from './src/localnet.js';
import {
  createTeamMatch, buildObsForAgent, applyTeamActions, stepTeamDish,
  TDECIDE_EVERY, MODE_MATCH_2V2,
} from './src/team_sim.js';

const cfg = JSON.parse(readFileSync(0, 'utf8'));
const brains = cfg.brains.map(w => loadLocalPolicy(w));
const out = {};

for (const item of cfg.matches) {
  const m = createTeamMatch(ORGANISMS, item.squad, 2, item.seed, {
    mode: MODE_MATCH_2V2,
    teamProto: [4, 4],
    instantKickoff: true,
  });
  const localNets = m.agents.map(ag => brains[ag.botId](ag.topo));
  const obsSeq = [m.agents.map((_, ai) => Array.from(buildObsForAgent(m, ai)))];
  for (let t = 0; t < item.nSteps; t++) {
    const acts = m.agents.map((_, a) => {
      const arr = new Float32Array(11);
      for (let k = 0; k < 11; k++) {
        arr[k] = k === 3 ? 0.7 * Math.cos(0.08 * t + a) : Math.sin(0.15 * t + 1.2 * a + 0.6 * k);
      }
      return arr;
    });
    applyTeamActions(m, acts, localNets);
    for (let f = 0; f < TDECIDE_EVERY; f++) {
      stepTeamDish(m);
      for (const ev of m.events) {
        if (ev.e === 'kickoff') {
          for (const ln of localNets) ln.reset();
        }
      }
    }
    obsSeq.push(m.agents.map((_, ai) => Array.from(buildObsForAgent(m, ai))));
  }
  out[item.key] = obsSeq;
}
process.stdout.write(JSON.stringify(out));
"""


class TestM2Swimmers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orgs, cls.brains_v2 = load_organisms_and_brains(prefer_v2=True)
        _, cls.brains_v1 = load_organisms_and_brains(prefer_v2=False)

    # ------------------------------------------------------------------
    # Test 1: Schema, _r4 Format & Legacy Untouched
    # ------------------------------------------------------------------
    def test_01_schema_r4_format_and_legacy_untouched(self):
        for bid in TRAINED_SPECIES_IDS:
            name = self.orgs[bid]["name"]
            path = os.path.join(TRAINED_DIR, f"{name}_s1_v2.json")
            self.assertTrue(os.path.exists(path), f"Missing trained v2 file: {path}")
            with open(path) as f:
                bdict = json.load(f)
            res = validate_schema(bdict, path=path, allow_v1=False)
            self.assertTrue(
                res["passed"],
                f"Schema failed for {name}_s1_v2.json: {res['errors']}",
            )
            self.assertEqual(res["format_version"], 2)
            self.assertTrue(14 <= res["seg_hidden"] <= 24)
            self.assertTrue(res["r4_ok"])
            self.assertLess(res["file_bytes"], 60_000)

        # Verify legacy *_s1.json loader untouched
        self.assertEqual(len(self.brains_v1), 19)
        for i, b in enumerate(self.brains_v1):
            self.assertEqual(
                int(b.get("format_version", 1)), 1,
                f"Legacy brain for species {i} ({self.orgs[i]['name']}) must remain v1",
            )
            self.assertEqual(int(b["seg_hidden"]), 14)

    # ------------------------------------------------------------------
    # Test 2: prefer_v2 Loader, Fallbacks & Heterogeneous seg_hidden
    # ------------------------------------------------------------------
    def test_02_prefer_v2_loader_fallbacks_and_mixed_seg_hidden(self):
        self.assertEqual(len(self.brains_v2), 19)
        for i, b in enumerate(self.brains_v2):
            self.assertEqual(
                int(b.get("format_version", 0)), 2,
                f"prefer_v2=True did not resolve v2 brain for species {i} ({self.orgs[i]['name']})",
            )

        # Dedicated files for all 7 trained species (no fallback masking)
        for bid in TRAINED_SPECIES_IDS:
            name = self.orgs[bid]["name"]
            p, is_fb = resolve_brain_path(name, trained_dir=TRAINED_DIR, require_dedicated=True)
            self.assertIsNotNone(p, f"Missing dedicated {name}_s1_v2.json")
            self.assertFalse(is_fb)

        # Fallback mapping verification
        expected_fb = {
            4: "Flatworm_s1_v2.json",
            5: "Flatworm_s1_v2.json",
            6: "Flatworm_s1_v2.json",
            15: "Jellyfish_s1_v2.json",
        }
        for bid, exp_fname in expected_fb.items():
            name = self.orgs[bid]["name"]
            p, is_fb = resolve_brain_path(name, trained_dir=TRAINED_DIR, require_dedicated=False)
            self.assertIsNotNone(p)
            self.assertEqual(os.path.basename(p), exp_fname)
            self.assertTrue(is_fb)

        # pack_brains on v2 bank AND heterogeneous mix (v2 h=16 + v1 h=14)
        max_h, w_arr = pack_brains(self.brains_v2)
        self.assertTrue(14 <= max_h <= 24)
        self.assertEqual(w_arr.shape[0], 19)
        mixed_bank = list(self.brains_v2)
        mixed_bank[0] = self.brains_v1[0]
        max_h_mix, w_mix = pack_brains(mixed_bank)
        self.assertEqual(max_h_mix, max_h)
        self.assertTrue(np.all(np.isfinite(w_mix)))

        # Mixed-protocol VecTeamFluidEnvV4 (Blue=v4 w/ v2 swimmers vs Red=v2 w/ legacy v1 swimmers)
        env = VecTeamFluidEnvV4(
            self.orgs, self.brains_v2, n_envs=2, n_per_team=2,
            mode=MODE_MATCH_2V2, blue_proto=PROTO_V4, red_proto=PROTO_V2,
            brains_v2_legacy=self.brains_v1,
        )
        try:
            env.reset_scenario(0, [16, 18, 4, 5], SCENARIO_STANDARD, 2026)
            env.reset_scenario(1, [12, 3, 6, 15], SCENARIO_STANDARD, 2027)
            rng = np.random.default_rng(77)
            for _ in range(30):
                acts = rng.uniform(-1.0, 1.0, size=(2, 4, CORTEX_V4_ACT_DIM)).astype(np.float32)
                obs, gst, rew, _, _, _ = env.step_v4(acts, shaping_w=1.0)
                self.assertTrue(np.all(np.isfinite(obs)))
                self.assertTrue(np.all(np.isfinite(gst)))
                self.assertTrue(np.all(np.isfinite(rew)))
        finally:
            env.close()

    # ------------------------------------------------------------------
    # Test 3: All 6 Agility Gates on UNSEEN 1000+ Seeds (7 Trained Species)
    # ------------------------------------------------------------------
    def test_03_all_six_agility_gates_unseen_seeds_trained_species(self):
        n_slots = 5 * len(UNSEEN_OPEN_TRIALS) + len(UNSEEN_STRAIGHT_WALL_SEEDS) + len(UNSEEN_CORNER_SEEDS)
        env = VecS1AgilityEnv(self.orgs, n_envs=n_slots)
        try:
            for bid in TRAINED_SPECIES_IDS:
                name = self.orgs[bid]["name"]
                bpath, is_fb = resolve_brain_path(name, trained_dir=TRAINED_DIR, require_dedicated=True)
                self.assertIsNotNone(bpath)
                with open(bpath) as f:
                    bdict = json.load(f)
                rep = certify_species(
                    self.orgs, bid, bdict, brain_path=bpath, is_fallback=is_fb,
                    open_trials=UNSEEN_OPEN_TRIALS,
                    straight_wall_seeds=UNSEEN_STRAIGHT_WALL_SEEDS,
                    corner_seeds=UNSEEN_CORNER_SEEDS,
                    env=env,
                )
                self.assertTrue(
                    rep["passed"],
                    f"Trained species {bid}:{name} FAILED on unseen 1000+ seeds: "
                    f"failed={rep['failed_gates']} gates={json.dumps(rep['gates'])}",
                )
                hc = rep["gates"]["hot_chain"]
                self.assertTrue(hc["passed"], f"Gate 8 hot_chain failed for {bid}:{name}: {hc}")
                self.assertGreaterEqual(hc["hot_half_vfwd"], 10.0)
                self.assertGreaterEqual(hc["cold_half_vfwd"], 10.0)
                self.assertGreaterEqual(hc["arc_r_vfwd"], 25.0)
                self.assertGreaterEqual(hc["arc_r_w"], 0.8)
                self.assertGreaterEqual(hc["arc_l_vfwd"], 25.0)
                self.assertLessEqual(hc["arc_l_w"], -0.8)
        finally:
            env.close()

    # ------------------------------------------------------------------
    # Test 4: All 6 Agility Gates on UNSEEN 1000+ Seeds (4 Fallback Species)
    # ------------------------------------------------------------------
    def test_04_all_six_agility_gates_unseen_seeds_fallback_species(self):
        n_slots = 5 * len(UNSEEN_OPEN_TRIALS) + len(UNSEEN_STRAIGHT_WALL_SEEDS) + len(UNSEEN_CORNER_SEEDS)
        env = VecS1AgilityEnv(self.orgs, n_envs=n_slots)
        try:
            for bid in FALLBACK_SPECIES_IDS:
                name = self.orgs[bid]["name"]
                bpath, is_fb = resolve_brain_path(name, trained_dir=TRAINED_DIR, require_dedicated=False)
                self.assertIsNotNone(bpath)
                with open(bpath) as f:
                    bdict = json.load(f)
                rep = certify_species(
                    self.orgs, bid, bdict, brain_path=bpath, is_fallback=is_fb,
                    open_trials=UNSEEN_OPEN_TRIALS,
                    straight_wall_seeds=UNSEEN_STRAIGHT_WALL_SEEDS,
                    corner_seeds=UNSEEN_CORNER_SEEDS,
                    env=env,
                )
                self.assertTrue(
                    rep["passed"],
                    f"Fallback species {bid}:{name} ({os.path.basename(bpath)}) FAILED on unseen 1000+ seeds: "
                    f"failed={rep['failed_gates']} gates={json.dumps(rep['gates'])}",
                )
                hc = rep["gates"]["hot_chain"]
                self.assertTrue(hc["passed"], f"Gate 8 hot_chain failed for {bid}:{name}: {hc}")
                self.assertGreaterEqual(hc["hot_half_vfwd"], 10.0)
                self.assertGreaterEqual(hc["cold_half_vfwd"], 10.0)
                self.assertGreaterEqual(hc["arc_r_vfwd"], 25.0)
                self.assertGreaterEqual(hc["arc_r_w"], 0.8)
                self.assertGreaterEqual(hc["arc_l_vfwd"], 25.0)
                self.assertLessEqual(hc["arc_l_w"], -0.8)
        finally:
            env.close()

    # ------------------------------------------------------------------
    # Test 5: Rust <-> JS Parity (1v0 + Direct localnet.js + 2v2) & Native Rust Polarity
    # ------------------------------------------------------------------
    def test_05_rust_js_parity_and_native_rust_verification(self):
        # (a) 1v0 120-step + direct localnet.js 30-step across all 11 species
        par = verify_rust_js_parity(self.orgs, self.brains_v2, ALL_CERT_SPECIES_IDS, verify_js=True)
        for bid in ALL_CERT_SPECIES_IDS:
            r = par[bid]
            self.assertTrue(r["passed"], f"Parity/native failed for {bid}: {r}")
            self.assertGreaterEqual(r["rust_native_vfwd"], 40.0)
            self.assertLess(r["rust_js_max_diff"], 1e-5)
            self.assertLess(r["py_js_localnet_diff"], 1e-5)

        # (b) 200-step 2v2 full match Rust <-> JS parity on unseen seed 2026
        squads = [
            ("s1", [16, 18, 12, 4], 2026),
            ("s2", [0, 1, 2, 3], 2026),
            ("s3", [5, 6, 15, 16], 2026),
        ]
        n_steps = 200
        rust_obs_map = {}
        env = VecTeamFluidEnvV4(
            self.orgs, self.brains_v2, n_envs=1, n_per_team=2,
            mode=MODE_MATCH_2V2, blue_proto=PROTO_V4, red_proto=PROTO_V4,
        )
        try:
            for key, squad, seed in squads:
                env.reset_scenario(0, squad, SCENARIO_STANDARD, seed)
                seq = [env.obs[0].copy()]
                for t in range(n_steps):
                    acts = np.zeros((1, 4, CORTEX_V4_ACT_DIM), dtype=np.float32)
                    for a in range(4):
                        for k in range(CORTEX_V4_ACT_DIM):
                            val = 0.7 * math.cos(0.08 * t + a) if k == 3 else math.sin(0.15 * t + 1.2 * a + 0.6 * k)
                            acts[0, a, k] = np.float32(val)
                    obs, _, _, _, _, _ = env.step_v4(acts, shaping_w=0.0)
                    seq.append(obs[0].copy())
                rust_obs_map[key] = np.asarray(seq, dtype=np.float32)
        finally:
            env.close()

        payload = json.dumps({
            "brains": self.brains_v2,
            "matches": [{"key": k, "squad": sq, "seed": sd, "nSteps": n_steps} for k, sq, sd in squads],
        })
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", _NODE_2V2_PARITY_SCRIPT],
            input=payload, text=True, capture_output=True, cwd=FLUID_DIR, timeout=120,
        )
        self.assertEqual(proc.returncode, 0, f"Node 2v2 parity failed:\n{proc.stderr}")
        js_obs_map = json.loads(proc.stdout)
        for key, squad, _ in squads:
            js_arr = np.asarray(js_obs_map[key], dtype=np.float32)
            diff = float(np.max(np.abs(rust_obs_map[key] - js_arr)))
            self.assertLess(diff, 1e-5, f"2v2 Rust<->JS diff {diff:.3e} >= 1e-5 on squad {squad}")

        # (c) Native Rust VecTeamFluidEnvV4 canonical yaw polarity check on Gen-3 (16, 18, 12)
        env_pol = VecTeamFluidEnvV4(
            self.orgs, self.brains_v2, n_envs=1, n_per_team=1,
            mode=MODE_DRILL_1V0, blue_proto=PROTO_V4, red_proto=PROTO_V4,
        )
        try:
            for bid in (16, 18, 12):
                for yaw_cmd in (1.0, -1.0):
                    env_pol.reset_scenario(0, [bid], SCENARIO_STANDARD, 300 + bid)
                    ws = []
                    act = np.zeros((1, 1, CORTEX_V4_ACT_DIM), dtype=np.float32)
                    act[0, 0, 1] = yaw_cmd
                    act[0, 0, 3] = 1.0
                    for t in range(45):
                        obs, _, _, _, _, _ = env_pol.step_v4(act, shaping_w=0.0)
                        if t >= 10:
                            ws.append(float(obs[0, 0, 2]) * 6.0)
                    mean_w = float(np.mean(ws))
                    if yaw_cmd > 0:
                        self.assertGreaterEqual(
                            mean_w, 1.5,
                            f"Native Rust +yaw failed for {bid}: mean_w={mean_w:.3f}",
                        )
                    else:
                        self.assertLessEqual(
                            mean_w, -1.5,
                            f"Native Rust -yaw failed for {bid}: mean_w={mean_w:.3f}",
                        )
        finally:
            env_pol.close()

    # ------------------------------------------------------------------
    # Test 6: Negative Controls & CLI Exit Codes / --out-json
    # ------------------------------------------------------------------
    def test_06_certifier_negative_controls_and_cli(self):
        rng = np.random.default_rng(4242)
        with tempfile.TemporaryDirectory() as tmpd:
            # (a) Random-init v2 JSON for Moray (16) & Corsair (18) must FAIL certification
            for bid in (16, 18):
                theta = init_theta_orthogonal(16, rng)
                rdict = theta_to_json_dict(theta, 16)
                rpath = os.path.join(tmpd, f"rand_{bid}_s1_v2.json")
                with open(rpath, "w") as f:
                    json.dump(rdict, f)
                rep = certify_species(self.orgs, bid, rdict, brain_path=rpath)
                self.assertFalse(
                    rep["passed"],
                    f"Negative control FAILED: random-init brain for {bid} unexpectedly passed!",
                )

            # (b) Legacy Corsair_s1.json patched with format_version=2 must FAIL behavioral gates
            with open(os.path.join(TRAINED_DIR, "Corsair_s1.json")) as f:
                leg_corsair = json.load(f)
            leg_corsair["format_version"] = 2
            leg_path = os.path.join(tmpd, "legacy_corsair_v2.json")
            with open(leg_path, "w") as f:
                json.dump(leg_corsair, f)
            rep_leg = certify_species(self.orgs, 18, leg_corsair, brain_path=leg_path)
            self.assertFalse(rep_leg["passed"], "Legacy Corsair must FAIL behavioral gates!")
            self.assertIn("pivot_r", rep_leg["failed_gates"])
            self.assertIn("pivot_l", rep_leg["failed_gates"])

            # (c) CLI exits non-zero on random-init JSON
            rand_16_path = os.path.join(tmpd, "rand_16_s1_v2.json")
            proc_fail = subprocess.run(
                [
                    sys.executable, os.path.join(RL_DIR, "certify_swimmers.py"),
                    "--species", "16", "--json-path", rand_16_path, "--quiet",
                ],
                capture_output=True, text=True, cwd=FLUID_DIR, timeout=60,
            )
            self.assertNotEqual(proc_fail.returncode, 0, "CLI must exit non-zero on failing swimmer")

            # (d) CLI exits 0 on certified species with --verify-js --out-json
            out_json = os.path.join(tmpd, "cert_report.json")
            proc_ok = subprocess.run(
                [
                    sys.executable, os.path.join(RL_DIR, "certify_swimmers.py"),
                    "--species", "16,18", "--verify-js", "--out-json", out_json, "--quiet",
                ],
                capture_output=True, text=True, cwd=FLUID_DIR, timeout=60,
            )
            self.assertEqual(
                proc_ok.returncode, 0,
                f"CLI failed on certified 16,18:\nSTDOUT:\n{proc_ok.stdout}\nSTDERR:\n{proc_ok.stderr}",
            )
            with open(out_json) as f:
                rpt = json.load(f)
            self.assertTrue(rpt["overall_passed"])
            self.assertEqual(rpt["n_tested"], 2)
            self.assertEqual(rpt["n_passed"], 2)
            self.assertTrue(rpt["verify_js"])

    # ------------------------------------------------------------------
    # Test 7: train_s1_v2.py --smoke E2E in TemporaryDirectory (Zero Repo Writes)
    # ------------------------------------------------------------------
    def test_07_train_s1_v2_smoke_e2e(self):
        with tempfile.TemporaryDirectory() as tmpd:
            t0 = time.perf_counter()
            proc = subprocess.run(
                [
                    sys.executable, os.path.join(RL_DIR, "train_s1_v2.py"),
                    "--smoke", "--species", "16", "--seed", "101", "--out-dir", tmpd,
                ],
                capture_output=True, text=True, cwd=FLUID_DIR, timeout=120,
            )
            elapsed = time.perf_counter() - t0
            self.assertEqual(
                proc.returncode, 0,
                f"train_s1_v2.py --smoke failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            self.assertLess(elapsed, 90.0, f"--smoke took too long: {elapsed:.1f}s")

            out_path = os.path.join(tmpd, "Moray_s1_v2.json")
            self.assertTrue(os.path.exists(out_path), "Smoke test did not produce Moray_s1_v2.json")
            with open(out_path) as f:
                smoke_dict = json.load(f)
            s_res = validate_schema(smoke_dict, path=out_path, allow_v1=False)
            self.assertTrue(s_res["passed"], f"Smoke JSON schema failed: {s_res['errors']}")

            # Independently verify exported smoke weights outperform random-init on fixed unseen seed
            smoke_theta, h = pack_dict_to_theta(smoke_dict)
            att_seed = 101 + 16 * 17
            rand_theta = init_theta_orthogonal(h, np.random.default_rng(att_seed))
            body = BodySpec(self.orgs[16], 16)
            env = VecS1AgilityEnv(self.orgs, n_envs=2)
            try:
                pol = BatchedPopulationPolicy(np.stack([rand_theta, smoke_theta], axis=0), h)
                fits, _ = evaluate_population_on_body(
                    env, pol, body, gen=3, rng=np.random.default_rng(9999), total_gens=10,
                )
                self.assertGreater(
                    float(fits[1]), float(fits[0]),
                    f"Smoke weights did not improve over random init: smoke={fits[1]:.4f} <= rand={fits[0]:.4f}",
                )
            finally:
                env.close()

    # ------------------------------------------------------------------
    # Test 8: Hardened Negative Controls (Partial Dir, Malformed/NaN/Inf, Invalid CLI)
    # ------------------------------------------------------------------
    def test_08_hardened_negative_controls_and_cli_safety(self):
        import shutil

        cert_py = os.path.join(RL_DIR, "certify_swimmers.py")

        def _run(cli_args):
            p = subprocess.run(
                [sys.executable, cert_py] + cli_args,
                capture_output=True, text=True, cwd=FLUID_DIR, timeout=60,
            )
            self.assertNotIn("Traceback", p.stderr, f"Unhandled traceback on {cli_args}:\n{p.stderr}")
            self.assertNotIn("Traceback", p.stdout, f"Unhandled traceback on {cli_args}:\n{p.stdout}")
            return p

        with tempfile.TemporaryDirectory() as tmpd:
            # (a) Partial --trained-dir lacking Paramecium must cleanly fail Gate 0 (NO FileNotFoundError!)
            shutil.copy(os.path.join(TRAINED_DIR, "Serpent_s1_v2.json"), tmpd)
            shutil.copy(os.path.join(TRAINED_DIR, "Trident_s1_v2.json"), tmpd)
            p_partial = _run(["--species", "16,18", "--trained-dir", tmpd])
            self.assertEqual(p_partial.returncode, 1)
            self.assertIn("MISSING", p_partial.stdout)

            # (b) Tampered / malformed / NaN / Inf / seg_hidden / non-dict JSONs with --verify-js
            with open(os.path.join(TRAINED_DIR, "Corsair_s1_v2.json")) as f:
                base = json.load(f)

            tampered_cases = [
                ("null_fv.json", {**base, "format_version": None}),
                ("bool_fv.json", {**base, "format_version": True}),
                ("h0.json", {**base, "seg_hidden": 0}),
                ("h52.json", {**base, "seg_hidden": 52}),
            ]
            for val, fname in ((float("nan"), "nan_w.json"), (float("inf"), "inf_w.json")):
                b_copy = json.loads(json.dumps(base))
                b_copy["b_fc"][0] = val
                tampered_cases.append((fname, b_copy))

            for fname, obj in tampered_cases:
                fpath = os.path.join(tmpd, fname)
                with open(fpath, "w") as f:
                    json.dump(obj, f)
                p = _run(["--species", "18", "--json-path", fpath, "--verify-js", "--quiet"])
                self.assertEqual(p.returncode, 1, f"{fname} must exit 1 cleanly")

            # Non-dict JSON root [] and broken syntax {broken
            for fname, raw_txt in (("root_list.json", "[]"), ("broken.json", "{broken")):
                fpath = os.path.join(tmpd, fname)
                with open(fpath, "w") as f:
                    f.write(raw_txt)
                p = _run(["--species", "18", "--json-path", fpath, "--verify-js", "--quiet"])
                self.assertEqual(p.returncode, 1, f"{fname} must exit 1 cleanly")

            # (c) Invalid CLI arguments must exit 2 via ap.error() with zero tracebacks
            for bad_args in (
                ["--species", "Unicorn"],
                ["--species", "999"],
                ["--species", "", "--seeds", "5001,5002"],
                ["--seeds", "abc"],
            ):
                p = _run(bad_args)
                self.assertEqual(p.returncode, 2, f"Expected argparse rc=2 for {bad_args}, got {p.returncode}")


if __name__ == "__main__":
    unittest.main()
