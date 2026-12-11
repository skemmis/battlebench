"""Milestone M3 Verification Suite — V4 Brains, JS Cortex Parity & Flexible Bundler.

Run with:
    /home/antigravity/skemmis/battlebench/contraptions/rl/.venv/bin/python \
        /home/antigravity/skemmis/battlebench/fluid/rl/tests/test_m3_brains_parity.py -v
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np
import torch

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
RL_DIR = os.path.dirname(TESTS_DIR)
FLUID_DIR = os.path.dirname(RL_DIR)
TRAINED_DIR = os.path.join(FLUID_DIR, "trained")
DIST_HTML = os.path.join(FLUID_DIR, "dist", "fluid_team.html")
BUILD_SCRIPT = os.path.join(FLUID_DIR, "scripts", "build_team.mjs")
BASELINE_V2_JSON = os.path.join(TRAINED_DIR, "baseline_v2_cortex.json")

if RL_DIR not in sys.path:
    sys.path.insert(0, RL_DIR)

from brains_v4 import (
    ARCH_ATTN_V4,
    ARCH_FILM_RES_V4,
    BRAIN_V4_VERSION,
    CORTEX_V4_ACT_DIM,
    CORTEX_V4_OBS_DIM,
    DEFAULT_LOG_STD_INIT,
    GLOBAL_V4_DIM,
    RESIDUAL_ACT_SLICE,
    SpeciesFiLMResGRU,
    TypedEntityAttnGRU,
    VALID_ARCHS_V4,
    export_brain_v4_json,
    load_brain_v4_ckpt,
    load_brain_v4_json,
    load_legacy_v2_json,
    make_brain_v4,
    save_brain_v4_ckpt,
    shrink_and_perturb,
)
from team_env import (
    MODE_DRILL_1V0,
    MODE_DUEL_1V1,
    MODE_MATCH_2V2,
    VecTeamFluidEnvV4,
    load_organisms_and_brains,
)


def _run_node(js_code: str, payload: dict | None = None, timeout: int = 60) -> str:
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js_code],
        input=json.dumps(payload) if payload is not None else None,
        cwd=FLUID_DIR,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Node failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout.strip()


def _find_playwright_python() -> str:
    candidates = []
    which_py = shutil.which("python3")
    if which_py:
        candidates.append(which_py)
    for p in ("/opt/pyenv/shims/python3", "/usr/bin/python3"):
        if p not in candidates and os.path.exists(p):
            candidates.append(p)
    for py in candidates:
        probe = subprocess.run(
            [py, "-c", "import playwright"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if probe.returncode == 0:
            return py
    raise RuntimeError(f"No python3 interpreter with playwright found among {candidates}")


def _snapshot_file(path: str) -> tuple[bool, int, int, str]:
    if not os.path.exists(path):
        return (False, 0, 0, "")
    st = os.stat(path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return (True, st.st_size, st.st_mtime_ns, h.hexdigest())


def _make_synthetic_obs_batch(rng: np.random.Generator, batch: int, mode: str = "2v2") -> np.ndarray:
    obs = rng.uniform(-1.5, 1.5, size=(batch, CORTEX_V4_OBS_DIM)).astype(np.float32)
    # Species slice [5:11] in realistic ranges
    obs[:, 5:11] = rng.uniform(0.0, 1.0, size=(batch, 6)).astype(np.float32)
    if mode == "1v0":
        obs[:, 46:73] = 0.0
        obs[:, 73:76] = 0.0
    elif mode == "1v1":
        obs[:, 46:55] = 0.0
        obs[:, 55] = 1.0
        obs[:, 64:73] = 0.0
        obs[:, 73] = 0.40
    elif mode == "2v2":
        obs[:, 46] = 1.0
        obs[:, 55] = 1.0
        obs[:, 64] = 1.0
        obs[:, 73] = 0.65
    else:
        raise ValueError(mode)
    return obs


def _perturb_brain_weights(brain, seed: int = 1234, scale: float = 0.25) -> None:
    """Give all actor weights non-trivial values so LN, FiLM, Attention, and GRU are fully exercised."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in brain.named_parameters():
            if name == "log_std" or name.startswith("v_") or name.startswith("aux_head"):
                continue
            p.add_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * scale)


class TestM3BrainsParity(unittest.TestCase):
    def test_01_init_invariants_and_param_budgets(self):
        expected_params = {
            ARCH_ATTN_V4: 56555,
            ARCH_FILM_RES_V4: 56571,
        }
        with self.assertRaises(ValueError):
            make_brain_v4("nonexistent_arch")

        for arch in VALID_ARCHS_V4:
            torch.manual_seed(42)
            brain = make_brain_v4(arch)
            self.assertEqual(brain.version, BRAIN_V4_VERSION)
            self.assertEqual(brain.arch, arch)
            self.assertEqual(brain.obs_dim, 76)
            self.assertEqual(brain.act_dim, 11)
            self.assertEqual(brain.global_dim, 88)
            self.assertEqual(brain.hidden, 96)

            # Zero-bias action head across ALL 11 channels (no +0.80 forward-bias lock-in!)
            self.assertTrue(
                torch.equal(brain.act_head.bias.detach(), torch.zeros(11)),
                f"{arch}: act_head.bias is not exact zero",
            )

            # Residual channels [4:6] initialized with gain ~0.05 < primary rows ~0.15
            row_norms = brain.act_head.weight.detach().norm(dim=1)
            res_norms = row_norms[RESIDUAL_ACT_SLICE]
            prim_norms = torch.cat([row_norms[:4], row_norms[6:]])
            self.assertTrue(
                torch.allclose(res_norms, torch.full_like(res_norms, 0.05), atol=1e-5),
                f"{arch}: residual row norms {res_norms.tolist()} != 0.05",
            )
            self.assertTrue(
                torch.allclose(prim_norms, torch.full_like(prim_norms, 0.15), atol=1e-5),
                f"{arch}: primary row norms {prim_norms.tolist()} != 0.15",
            )
            self.assertLess(float(res_norms.max()), float(prim_norms.min()))

            # Healthy exploration log_std == -0.2 (no crushing clamp)
            self.assertTrue(
                torch.allclose(
                    brain.log_std.detach(),
                    torch.full((11,), DEFAULT_LOG_STD_INIT),
                    atol=1e-6,
                ),
                f"{arch}: log_std != {DEFAULT_LOG_STD_INIT}",
            )

            # Verify stochastic sampling preserves full exp(-0.2) std (unclamped!)
            ha, _ = brain.init_state(2048, "cpu")
            obs_zero = torch.zeros(2048, 76)
            with torch.no_grad():
                _, raw, _, _ = brain.step_actor(obs_zero, ha, deterministic=False)
            emp_std = float(raw.std(dim=0).mean().item())
            self.assertAlmostEqual(emp_std, math.exp(DEFAULT_LOG_STD_INIT), delta=0.06)

            # Exact reconciled compact actor parameter count
            n_params = brain.actor_param_count()
            self.assertEqual(n_params, expected_params[arch], f"{arch}: unexpected actor param count")
            self.assertGreaterEqual(n_params, 50000)
            self.assertLessEqual(n_params, 65000)
            print(f"  [test_01] {arch}: actor_params={n_params:,}, emp_std={emp_std:.4f}")

    def test_02_forward_step_actor_and_mask_nan_safety(self):
        rng = np.random.default_rng(77)

        # Synthetic 1v0 (all maskable entities invalid), 1v1, 2v2 forward + backward checks
        for arch in VALID_ARCHS_V4:
            torch.manual_seed(11)
            brain = make_brain_v4(arch)
            brain.train()

            for mode in ("1v0", "1v1", "2v2"):
                B = 6
                obs_np = _make_synthetic_obs_batch(rng, B, mode=mode)
                obs_t = torch.from_numpy(obs_np)
                g_t = torch.randn(B, GLOBAL_V4_DIM)
                ha0, hv0 = brain.init_state(B, "cpu")

                mean, ha1 = brain.actor_mean(obs_t, ha0)
                self.assertEqual(tuple(mean.shape), (B, 11))
                self.assertEqual(tuple(ha1.shape), (B, 96))
                self.assertTrue(torch.isfinite(mean).all())
                self.assertTrue(torch.isfinite(ha1).all())

                act_d, raw_d, lp_d, ha_d = brain.step_actor(obs_t, ha0, deterministic=True)
                act_s, raw_s, lp_s, ha_s = brain.step_actor(obs_t, ha0, deterministic=False)
                val, hv1 = brain.step_critic(obs_t, g_t, hv0)

                for t in (act_d, raw_d, lp_d, ha_d, act_s, raw_s, lp_s, ha_s, val, hv1):
                    self.assertTrue(torch.isfinite(t).all(), f"{arch}/{mode}: non-finite output")
                self.assertEqual(tuple(act_d.shape), (B, 11))
                self.assertEqual(tuple(lp_d.shape), (B,))
                self.assertEqual(tuple(val.shape), (B,))
                self.assertEqual(tuple(hv1.shape), (B, 128))
                self.assertTrue(bool((act_d.abs() <= 1.0).all()))
                self.assertTrue(bool((act_s.abs() <= 1.0).all()))

                # Verify finite backward gradients
                brain.zero_grad()
                loss = act_s.pow(2).mean() + lp_s.mean() * 0.01 + val.pow(2).mean()
                loss.backward()
                for name, p in brain.named_parameters():
                    if p.grad is not None:
                        self.assertTrue(
                            torch.isfinite(p.grad).all(),
                            f"{arch}/{mode}: non-finite grad on {name}",
                        )

        # attn_v4 zero-leakage garbage test on masked slots (both +/-1e3 and +/-1e6!)
        torch.manual_seed(99)
        attn = make_brain_v4(ARCH_ATTN_V4)
        _perturb_brain_weights(attn, seed=99)
        attn.eval()
        obs_clean = _make_synthetic_obs_batch(rng, 4, mode="1v0")
        obs_junk = obs_clean.copy()
        # Keep present flags strictly 0.0 while filling payload slots with huge garbage
        obs_junk[:, 47:55] = rng.choice([-1e6, 1e6], size=(4, 8)).astype(np.float32)
        obs_junk[:, 56:64] = rng.choice([-1e3, 1e3], size=(4, 8)).astype(np.float32)
        obs_junk[:, 65:73] = rng.choice([-1e6, 1e6], size=(4, 8)).astype(np.float32)
        obs_junk[:, 74:76] = rng.choice([-1e5, 1e5], size=(4, 2)).astype(np.float32)
        obs_junk[:, 46] = 0.0
        obs_junk[:, 55] = 0.0
        obs_junk[:, 64] = 0.0
        obs_junk[:, 73] = 0.0

        obs_clean_t = torch.from_numpy(obs_clean)
        obs_junk_t = torch.from_numpy(obs_junk).requires_grad_(True)
        ha0, _ = attn.init_state(4, "cpu")
        out_clean, h_clean = attn.actor_mean(obs_clean_t, ha0)
        out_junk, h_junk = attn.actor_mean(obs_junk_t, ha0)
        self.assertTrue(torch.isfinite(out_junk).all())
        self.assertTrue(torch.isfinite(h_junk).all())
        leak = float((out_clean - out_junk).abs().max().item())
        self.assertLess(leak, 1e-6, f"attn_v4 masked slot leakage: {leak}")
        # Verify gradient wrt masked payload slots is finite and exact 0.0
        out_junk.sum().backward()
        self.assertTrue(torch.isfinite(obs_junk_t.grad).all())
        masked_grad = max(
            float(obs_junk_t.grad[:, 47:55].abs().max().item()),
            float(obs_junk_t.grad[:, 56:64].abs().max().item()),
            float(obs_junk_t.grad[:, 65:73].abs().max().item()),
            float(obs_junk_t.grad[:, 74:76].abs().max().item()),
        )
        self.assertEqual(masked_grad, 0.0, f"attn_v4 non-zero grad on masked payload: {masked_grad}")

        # Live observations from VecTeamFluidEnvV4 across 1v0, 1v1, 2v2
        orgs, brains_s1 = load_organisms_and_brains(prefer_v2=False)
        for mode, n_per_team, bot_ids in (
            (MODE_DRILL_1V0, 1, [16]),
            (MODE_DUEL_1V1, 1, [16, 18]),
            (MODE_MATCH_2V2, 2, [16, 18, 12, 16]),
        ):
            env = VecTeamFluidEnvV4(orgs, brains_s1, n_envs=2, n_per_team=n_per_team, mode=mode)
            try:
                env.reset_one(0, bot_ids, seed=101 + mode)
                env.reset_one(1, bot_ids, seed=202 + mode)
                obs_live = env.obs.reshape(-1, CORTEX_V4_OBS_DIM)
                g_live = np.repeat(env.g_state[:, 0:1, :], env.n_agents, axis=1).reshape(-1, GLOBAL_V4_DIM)
                for arch in VALID_ARCHS_V4:
                    b = make_brain_v4(arch).eval()
                    ha, hv = b.init_state(obs_live.shape[0], "cpu")
                    with torch.no_grad():
                        act, _, lp, ha = b.step_actor(torch.from_numpy(obs_live), ha, deterministic=True)
                        val, hv = b.step_critic(torch.from_numpy(obs_live), torch.from_numpy(g_live), hv)
                    self.assertTrue(torch.isfinite(act).all())
                    self.assertTrue(torch.isfinite(lp).all())
                    self.assertTrue(torch.isfinite(val).all())
                    acts_np = act.numpy().reshape(env.n_envs, env.n_agents, CORTEX_V4_ACT_DIM)
                    obs2, _, rew2, _, _, _ = env.step_v4(acts_np)
                    self.assertTrue(np.isfinite(obs2).all())
                    self.assertTrue(np.isfinite(rew2).all())
            finally:
                env.close()
        print(f"  [test_02] mask_leak={leak:.2e}, masked_grad={masked_grad:.2e}, live 1v0/1v1/2v2 OK")

    def test_03_vectorized_eval_seq_equivalence_and_speed(self):
        T, B = 64, 16
        rng = np.random.default_rng(303)

        for arch in VALID_ARCHS_V4:
            torch.manual_seed(33)
            brain = make_brain_v4(arch)
            _perturb_brain_weights(brain, seed=33, scale=0.15)
            brain.update_popart(torch.randn(128) * 3.5 + 2.0)

            obs_seq = torch.from_numpy(
                np.stack([_make_synthetic_obs_batch(rng, B, mode=("2v2" if t % 3 == 0 else "1v1" if t % 3 == 1 else "1v0")) for t in range(T)], axis=0)
            )
            g_seq = torch.randn(T, B, GLOBAL_V4_DIM)
            raw_seq = torch.randn(T, B, CORTEX_V4_ACT_DIM) * 0.8
            ha0 = torch.randn(B, brain.hidden) * 0.5
            hv0 = torch.randn(B, brain.val_hidden) * 0.5

            # Dense mid-sequence resets at t in {0, 13, 29, 30, 63}, plus clean columns & every-step reset col
            rm = torch.zeros(T, B)
            rm[0, 1] = 1.0
            rm[13, 1] = 1.0
            rm[29, 1] = 1.0
            rm[30, 1] = 1.0
            rm[63, 1] = 1.0
            rm[0, 2] = 1.0
            rm[13, 3] = 1.0
            rm[29, 4] = 1.0
            rm[30, 5] = 1.0
            rm[63, 6] = 1.0
            rm[:, 7] = 1.0  # reset every single step
            # Columns 0, 8..15 remain clean (zero resets)

            # 1) Vectorized forward + backward
            brain.zero_grad()
            lp_vec, ent_vec, vn_vec, aux_vec = brain.eval_seq(obs_seq, g_seq, raw_seq, ha0, hv0, reset_mask=rm)
            vu_vec = brain.denormalize_value(vn_vec)
            loss_vec = lp_vec.mean() + 0.1 * ent_vec.mean() + vn_vec.pow(2).mean() + aux_vec.pow(2).mean()
            loss_vec.backward()
            grads_vec = {k: p.grad.detach().clone() for k, p in brain.named_parameters() if p.grad is not None}

            # 2) Step-by-step reference forward + backward
            brain.zero_grad()
            ha, hv = ha0, hv0
            lps, ents, vns, vus, auxs = [], [], [], [], []
            std = torch.clamp(brain.log_std, -2.0, 0.5).exp()
            for t in range(T):
                mean_t, ha = brain.actor_mean(obs_seq[t], ha)
                dist_t = torch.distributions.Normal(mean_t, std)
                raw_t = raw_seq[t]
                log_det = 2.0 * (math.log(2.0) - raw_t - torch.nn.functional.softplus(-2.0 * raw_t))
                lps.append((dist_t.log_prob(raw_t) - log_det).sum(dim=-1))
                ents.append(dist_t.entropy().sum(dim=-1))
                auxs.append(brain.aux_head(ha))
                vu_t, hv = brain.step_critic(obs_seq[t], g_seq[t], hv)
                vus.append(vu_t)
                vns.append(brain.normalize_value(vu_t))
                keep = (1.0 - rm[t]).unsqueeze(-1)
                ha = ha * keep
                hv = hv * keep

            lp_ref = torch.stack(lps, dim=0)
            ent_ref = torch.stack(ents, dim=0)
            vn_ref = torch.stack(vns, dim=0)
            vu_ref = torch.stack(vus, dim=0)
            aux_ref = torch.stack(auxs, dim=0)
            loss_ref = lp_ref.mean() + 0.1 * ent_ref.mean() + vn_ref.pow(2).mean() + aux_ref.pow(2).mean()
            loss_ref.backward()

            diff_lp = float((lp_vec - lp_ref).abs().max().item())
            diff_ent = float((ent_vec - ent_ref).abs().max().item())
            diff_vu = float((vu_vec - vu_ref).abs().max().item())
            diff_aux = float((aux_vec - aux_ref).abs().max().item())

            self.assertLess(diff_lp, 1e-5, f"{arch}: log_prob diff {diff_lp}")
            self.assertLess(diff_ent, 1e-5, f"{arch}: entropy diff {diff_ent}")
            self.assertLess(diff_vu, 1e-5, f"{arch}: val_unnorm diff {diff_vu}")
            self.assertLess(diff_aux, 1e-5, f"{arch}: aux_pred diff {diff_aux}")

            max_grad_diff = 0.0
            for k, p in brain.named_parameters():
                self.assertIsNotNone(p.grad, f"{arch}: missing grad for {k}")
                self.assertTrue(torch.isfinite(p.grad).all(), f"{arch}: non-finite grad for {k}")
                self.assertIn(k, grads_vec, f"{arch}: missing vec grad for {k}")
                gd = float((grads_vec[k] - p.grad.detach()).abs().max().item())
                if gd > max_grad_diff:
                    max_grad_diff = gd
            self.assertLess(max_grad_diff, 1e-4, f"{arch}: backward grad diff {max_grad_diff}")

            # 3) Contention-resilient single-thread CPU Speed Benchmark on (T=64, B=64)
            obs_b = torch.randn(64, 64, 76)
            g_b = torch.randn(64, 64, 88)
            raw_b = torch.randn(64, 64, 11)
            rm_b = (torch.rand(64, 64) < 0.03).float()
            ha_b, hv_b = brain.init_state(64, "cpu")
            orig_threads = torch.get_num_threads()
            try:
                torch.set_num_threads(1)
                # Warmup
                with torch.no_grad():
                    brain.eval_seq(obs_b, g_b, raw_b, ha_b, hv_b, reset_mask=rm_b)
                cpu_t0 = time.process_time()
                wall_t0 = time.perf_counter()
                lp_b, ent_b, vn_b, aux_b = brain.eval_seq(obs_b, g_b, raw_b, ha_b, hv_b, reset_mask=rm_b)
                (lp_b.mean() + vn_b.pow(2).mean() + aux_b.pow(2).mean()).backward()
                cpu_elapsed = time.process_time() - cpu_t0
                wall_elapsed = time.perf_counter() - wall_t0
            finally:
                torch.set_num_threads(orig_threads)
            self.assertLess(
                cpu_elapsed,
                1.5,
                f"{arch}: eval_seq (64x64) CPU time too slow: cpu={cpu_elapsed:.3f}s (wall={wall_elapsed:.3f}s)",
            )
            print(
                f"  [test_03] {arch}: fwd_diffs=(lp={diff_lp:.2e}, ent={diff_ent:.2e}, "
                f"v={diff_vu:.2e}, aux={diff_aux:.2e}), grad_diff={max_grad_diff:.2e}, "
                f"64x64_fwd_bwd=(cpu={cpu_elapsed * 1000:.1f} ms, wall={wall_elapsed * 1000:.1f} ms)"
            )

    def test_04_popart_huber_aux_and_shrink_perturb(self):
        for arch in VALID_ARCHS_V4:
            torch.manual_seed(44)
            brain = make_brain_v4(arch)

            # (1) PopArt update & output invariance
            obs_p = torch.randn(16, 76)
            g_p = torch.randn(16, 88)
            _, hv_p = brain.init_state(16, "cpu")
            with torch.no_grad():
                v_before, _ = brain.step_critic(obs_p, g_p, hv_p)

            # Shift targets to mean=+8.5, std=4.2 and then +50, std=25
            t1 = torch.randn(256) * 4.2 + 8.5
            brain.update_popart(t1)
            self.assertGreater(float(brain.v_popart.mu.item()), 5.0)
            self.assertGreater(float(brain.v_popart.sigma.item()), 2.0)

            with torch.no_grad():
                v_after_1, _ = brain.step_critic(obs_p, g_p, hv_p)
            inv_diff_1 = float((v_before - v_after_1).abs().max().item())
            self.assertLess(inv_diff_1, 1e-4, f"{arch}: PopArt invariance violated: {inv_diff_1}")

            t2 = torch.randn(256) * 25.0 + 50.0
            brain.update_popart(t2)
            with torch.no_grad():
                v_after_2, _ = brain.step_critic(obs_p, g_p, hv_p)
            inv_diff_2 = float((v_before - v_after_2).abs().max().item())
            self.assertLess(inv_diff_2, 1e-4, f"{arch}: PopArt large-shift invariance violated: {inv_diff_2}")

            # normalize / denormalize round-trip
            probe = torch.tensor([-12.5, 0.0, 8.5, 42.3])
            rt_diff = float((brain.denormalize_value(brain.normalize_value(probe)) - probe).abs().max().item())
            self.assertLess(rt_diff, 1e-5)

            # PopArt float64 overflow & non-finite target guard (1e20 must not corrupt mu/nu/sigma/weights)
            snap_mu = brain.v_popart.mu.clone()
            snap_nu = brain.v_popart.nu.clone()
            snap_sigma = brain.v_popart.sigma.clone()
            snap_debias = brain.v_popart.debias.clone()
            snap_w = brain.v_popart.linear.weight.detach().clone()
            snap_b = brain.v_popart.linear.bias.detach().clone()
            for bad_targets in (
                torch.tensor([1e20, -1e20, 1e20], dtype=torch.float32),
                torch.tensor([1e25], dtype=torch.float32),
                torch.tensor([float("nan"), 1.0], dtype=torch.float32),
                torch.tensor([float("inf"), -float("inf")], dtype=torch.float32),
            ):
                brain.update_popart(bad_targets)
            self.assertTrue(torch.isfinite(brain.v_popart.mu).all())
            self.assertTrue(torch.isfinite(brain.v_popart.nu).all())
            self.assertTrue(torch.isfinite(brain.v_popart.sigma).all())
            self.assertTrue(torch.equal(brain.v_popart.mu, snap_mu))
            self.assertTrue(torch.equal(brain.v_popart.nu, snap_nu))
            self.assertTrue(torch.equal(brain.v_popart.sigma, snap_sigma))
            self.assertTrue(torch.equal(brain.v_popart.debias, snap_debias))
            self.assertTrue(torch.equal(brain.v_popart.linear.weight.detach(), snap_w))
            self.assertTrue(torch.equal(brain.v_popart.linear.bias.detach(), snap_b))

            # (2) Huber linear-tail vs MSE & clipped VF branch
            pred_norm = torch.tensor([0.0, 0.0], requires_grad=True)
            outlier_raw = brain.denormalize_value(torch.tensor([100.0, -100.0]))
            loss_huber = brain.value_loss(pred_norm, outlier_raw, old_val_unnorm=None, huber_delta=1.0)
            loss_mse = brain.value_loss(pred_norm, outlier_raw, old_val_unnorm=None, huber_delta=None)
            self.assertLess(float(loss_huber.item()), float(loss_mse.item()) * 0.05)
            loss_huber.backward()
            # Huber delta=1.0 gradient magnitude per element (mean over 2) is 0.5
            self.assertLessEqual(float(pred_norm.grad.abs().max().item()), 1.0 + 1e-5)

            # Verify clipped VF increases loss when pred moves far from old_val toward target
            old_u = brain.denormalize_value(torch.tensor([0.0]))
            tgt_u = brain.denormalize_value(torch.tensor([1.0]))
            pred_moved = torch.tensor([0.8])
            loss_unclipped = brain.value_loss(pred_moved, tgt_u, old_val_unnorm=None, clip_eps=0.2, huber_delta=1.0)
            loss_clipped = brain.value_loss(pred_moved, tgt_u, old_val_unnorm=old_u, clip_eps=0.2, huber_delta=1.0)
            self.assertGreater(float(loss_clipped.item()), float(loss_unclipped.item()))

            # (3) Aux ball-intercept head & reset boundary safety
            T_a, B_a = 12, 4
            obs_a = torch.randn(T_a, B_a, 76)
            g_a = torch.randn(T_a, B_a, 88)
            raw_a = torch.randn(T_a, B_a, 11)
            ha_a, hv_a = brain.init_state(B_a, "cpu")
            rm_all = torch.ones(T_a, B_a)
            _, _, _, aux_p = brain.eval_seq(obs_a, g_a, raw_a, ha_a, hv_a, reset_mask=rm_all)
            loss_all_reset = brain.aux_loss(aux_p, obs_a, reset_mask=rm_all, horizon_k=5)
            self.assertTrue(torch.isfinite(loss_all_reset))
            self.assertEqual(float(loss_all_reset.item()), 0.0)

            # Reset at t=5: only windows starting at t=6 (6..11) are valid for k=5, wait:
            # t=0..5 -> t+5=5..10 crosses reset at t=5 (since rm[5]=1 is between step 5 and 6).
            # Actually t=0 has window [0,5], checks rm[0..4] (all 0) -> VALID!
            # t=1..5 check rm[5] -> INVALID! t=6 checks rm[6..10] (all 0) -> VALID!
            rm_mid = torch.zeros(T_a, B_a)
            rm_mid[5, :] = 1.0
            obs_a2 = obs_a.clone()
            # Perturb obs at t=7 (which is target of t=2, crossing reset at t=5 -> masked out!)
            obs_a2[7, :, :] += 999.0
            # Wait: t=7 is also target of t=2 (invalid), NOT target of t=0 (target=5) or t=6 (target=11).
            loss_mid_1 = brain.aux_loss(aux_p, obs_a, reset_mask=rm_mid, horizon_k=5)
            loss_mid_2 = brain.aux_loss(aux_p, obs_a2, reset_mask=rm_mid, horizon_k=5)
            self.assertAlmostEqual(float(loss_mid_1.item()), float(loss_mid_2.item()), places=6)
            self.assertGreater(float(loss_mid_1.item()), 0.0)
            brain.zero_grad()
            loss_mid_1.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in brain.aux_head.parameters()))

            # (4) shrink_and_perturb determinism, alpha=1 no-op, PopArt buffer preservation
            mu_before = brain.v_popart.mu.clone()
            sigma_before = brain.v_popart.sigma.clone()
            w_before = brain.act_head.weight.detach().clone()

            # alpha=1.0 is exact no-op
            shrink_and_perturb(brain, alpha=1.0, seed=7)
            self.assertTrue(torch.equal(brain.act_head.weight.detach(), w_before))

            # Deterministic across identical seeds
            b_copy1 = make_brain_v4(arch)
            b_copy2 = make_brain_v4(arch)
            b_copy1.load_state_dict(brain.state_dict())
            b_copy2.load_state_dict(brain.state_dict())
            b_copy1.shrink_and_perturb(alpha=0.8, seed=2026)
            b_copy2.shrink_and_perturb(alpha=0.8, seed=2026)

            for (n1, p1), (_, p2) in zip(b_copy1.named_parameters(), b_copy2.named_parameters()):
                self.assertTrue(torch.equal(p1.detach(), p2.detach()), f"{arch}: non-deterministic S&P on {n1}")
                self.assertTrue(torch.isfinite(p1).all())

            moved = float((b_copy1.act_head.weight.detach() - w_before).abs().max().item())
            self.assertGreater(moved, 1e-4)
            self.assertTrue(torch.equal(b_copy1.v_popart.mu, mu_before))
            self.assertTrue(torch.equal(b_copy1.v_popart.sigma, sigma_before))
            print(
                f"  [test_04] {arch}: popart_inv=({inv_diff_1:.2e}, {inv_diff_2:.2e}), "
                f"sp_moved={moved:.4f}, aux_reset_safe=OK"
            )

    def test_05_ckpt_roundtrip_and_compact_r4_json_export(self):
        forbidden_substrings = ("v_fc", "v_ln", "v_gru", "v_popart", "aux_head", "log_std")
        long_float_re = re.compile(r"\d+\.\d{5,}")

        with tempfile.TemporaryDirectory() as tmpdir:
            for arch in VALID_ARCHS_V4:
                torch.manual_seed(55)
                brain = make_brain_v4(arch)
                _perturb_brain_weights(brain, seed=55, scale=0.35)
                brain.update_popart(torch.randn(128) * 6.0 - 3.5)
                brain.eval()

                # (1) Checkpoint round-trip
                ckpt_path = os.path.join(tmpdir, f"{arch}.pt")
                meta_in = {"arch": arch, "stage": 3, "strict_wr": 0.72}
                save_brain_v4_ckpt(brain, ckpt_path, meta=meta_in)
                loaded_ck, meta_out = load_brain_v4_ckpt(ckpt_path, device="cpu")
                self.assertEqual(meta_out, meta_in)
                self.assertEqual(loaded_ck.arch, arch)
                self.assertFalse(loaded_ck.training)

                # Verify bit-exact actor, critic, PopArt buffers, and log_std
                for k, v in brain.state_dict().items():
                    diff = float((v - loaded_ck.state_dict()[k]).abs().max().item())
                    self.assertLess(diff, 1e-6, f"{arch} ckpt mismatch on {k}: {diff}")

                obs = torch.randn(4, 76)
                gs = torch.randn(4, 88)
                ha, hv = brain.init_state(4, "cpu")
                with torch.no_grad():
                    a1, _, _, _ = brain.step_actor(obs, ha, deterministic=True)
                    a2, _, _, _ = loaded_ck.step_actor(obs, ha, deterministic=True)
                    v1, _ = brain.step_critic(obs, gs, hv)
                    v2, _ = loaded_ck.step_critic(obs, gs, hv)
                self.assertLess(float((a1 - a2).abs().max().item()), 1e-6)
                self.assertLess(float((v1 - v2).abs().max().item()), 1e-6)

                # (2) Compact float64 _r4 JSON export
                json_path = os.path.join(tmpdir, f"{arch}.json")
                n_bytes = export_brain_v4_json(brain, json_path, meta={"tag": "m3_test"})
                self.assertEqual(n_bytes, os.path.getsize(json_path))
                self.assertLessEqual(
                    n_bytes,
                    450 * 1024,
                    f"{arch}: exported JSON too large: {n_bytes:,} bytes (> 450 KiB)",
                )

                with open(json_path, "r", encoding="utf-8") as f:
                    raw_text = f.read()
                payload = json.loads(raw_text)
                for req_key in ("version", "arch", "obs_dim", "act_dim", "hidden", "weights", "meta"):
                    self.assertIn(req_key, payload)
                self.assertEqual(payload["version"], 4)
                self.assertEqual(payload["arch"], arch)
                self.assertEqual(payload["obs_dim"], 76)
                self.assertEqual(payload["act_dim"], 11)
                self.assertEqual(payload["hidden"], 96)

                # Zero critic/aux/log_std keys anywhere in JSON
                all_keys = list(payload.keys()) + list(payload["weights"].keys())
                for fk in forbidden_substrings:
                    for k in all_keys:
                        self.assertNotIn(fk, k, f"{arch}: forbidden key {k!r} leaked into JSON")

                # Zero float32 long-tail artifacts in weights JSON
                weights_text = json.dumps(payload["weights"], separators=(",", ":"))
                bad_matches = long_float_re.findall(weights_text)
                self.assertEqual(
                    len(bad_matches),
                    0,
                    f"{arch}: found float32 artifacts in _r4 weights: {bad_matches[:5]}",
                )

                # load_brain_v4_json round-trip
                brain_j, meta_j = load_brain_v4_json(json_path, device="cpu")
                self.assertEqual(meta_j, {"tag": "m3_test"})
                with torch.no_grad():
                    aj1, _, _, _ = brain_j.step_actor(obs, ha, deterministic=True)
                    brain_j2, _ = load_brain_v4_json(payload, device="cpu")
                    aj2, _, _, _ = brain_j2.step_actor(obs, ha, deterministic=True)
                self.assertEqual(float((aj1 - aj2).abs().max().item()), 0.0)
                print(
                    f"  [test_05] {arch}: json_size={n_bytes:,} B ({n_bytes / 1024:.1f} KB < 500 KB), "
                    f"float32_artifacts=0"
                )

    def test_06_pytorch_js_parity_25_step_gru_and_legacy_v2(self):
        rng = np.random.default_rng(606)

        # Build 25-step 76D sequence: 0..7 = 2v2, reset@8, 8..15 = 1v1 with junk in masked slots, reset@16, 16..24 = 1v0
        seq_v4 = []
        reset_before = {8, 16}
        for t in range(25):
            if t < 8:
                o = _make_synthetic_obs_batch(rng, 1, mode="2v2")[0]
            elif t < 16:
                o = _make_synthetic_obs_batch(rng, 1, mode="1v1")[0]
                # Inject +/-1e3 junk in masked mate & opp1 slots (present flags remain 0.0)
                o[47:55] = rng.choice([-1e3, 1e3], size=8).astype(np.float32)
                o[65:73] = rng.choice([-1e3, 1e3], size=8).astype(np.float32)
                o[46] = 0.0
                o[64] = 0.0
            else:
                o = _make_synthetic_obs_batch(rng, 1, mode="1v0")[0]
                o[47:55] = 1e3
                o[56:64] = -1e3
                o[65:73] = 1e3
                o[74:76] = -1e3
                o[46] = 0.0
                o[55] = 0.0
                o[64] = 0.0
                o[73] = 0.0
            seq_v4.append(o)

        node_runner_v4 = r"""
import { readFileSync } from 'node:fs';
import { loadHeadCortex, makeCortexNet } from './src/cortex.js';

const input = JSON.parse(readFileSync(0, 'utf8'));
const { weights, seq, resetBefore } = input;
const resetSet = new Set(resetBefore);

const fac = loadHeadCortex(weights);
const net = fac();
const net2 = makeCortexNet(weights);

const meta = {
  fac: { version: fac.version, arch: fac.arch, obsDim: fac.obsDim, actDim: fac.actDim, hidden: fac.hidden },
  inst: { version: net.version, arch: net.arch, obsDim: net.obsDim, actDim: net.actDim, hidden: net.hidden },
  inst2: { version: net2.version, arch: net2.arch, obsDim: net2.obsDim, actDim: net2.actDim, hidden: net2.hidden },
};

const outs = [];
for (let t = 0; t < seq.length; t++) {
  if (resetSet.has(t)) net.reset();
  const y = net.step(Float32Array.from(seq[t]));
  outs.push(Array.from(y));
}

// Verify attn_v4 zero-leakage directly in JS when masked slots contain +/-1e3 vs 0
let junkDiff = 0;
if (weights.arch === 'attn_v4') {
  const oClean = Float32Array.from(seq[16]);
  for (let i = 46; i < 76; i++) oClean[i] = 0;
  const oJunk = Float32Array.from(seq[16]);
  const a = fac(); const b = fac();
  const ya = a.step(oClean);
  const yb = b.step(oJunk);
  for (let i = 0; i < ya.length; i++) {
    const d = Math.abs(ya[i] - yb[i]);
    if (d > junkDiff) junkDiff = d;
  }
}

console.log(JSON.stringify({ meta, outs, junkDiff }));
"""

        v4_payloads = {}
        with tempfile.TemporaryDirectory() as tmpdir:
            for arch in VALID_ARCHS_V4:
                torch.manual_seed(66 if arch == ARCH_ATTN_V4 else 67)
                raw_brain = make_brain_v4(arch)
                _perturb_brain_weights(raw_brain, seed=660 if arch == ARCH_ATTN_V4 else 670, scale=0.25)
                json_path = os.path.join(tmpdir, f"{arch}.json")
                export_brain_v4_json(raw_brain, json_path)
                with open(json_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                v4_payloads[arch] = payload

                # Load exact _r4 quantized JSON weights into PyTorch
                pt_brain, _ = load_brain_v4_json(payload, device="cpu")
                ha, _ = pt_brain.init_state(1, "cpu")
                pt_outs = []
                with torch.no_grad():
                    for t, o in enumerate(seq_v4):
                        if t in reset_before:
                            ha.zero_()
                        act, _, _, ha = pt_brain.step_actor(
                            torch.from_numpy(o).unsqueeze(0), ha, deterministic=True
                        )
                        pt_outs.append(act[0].numpy())
                pt_arr = np.stack(pt_outs, axis=0)

                # Run exact same sequence in Node cortex.js
                js_res = json.loads(
                    _run_node(
                        node_runner_v4,
                        {
                            "weights": payload,
                            "seq": [o.tolist() for o in seq_v4],
                            "resetBefore": sorted(reset_before),
                        },
                    )
                )
                js_arr = np.asarray(js_res["outs"], dtype=np.float32)

                # Metadata checks on factory and both instances
                expected_meta = {
                    "version": 4,
                    "arch": arch,
                    "obsDim": 76,
                    "actDim": 11,
                    "hidden": 96,
                }
                self.assertEqual(js_res["meta"]["fac"], expected_meta)
                self.assertEqual(js_res["meta"]["inst"], expected_meta)
                self.assertEqual(js_res["meta"]["inst2"], expected_meta)

                max_diff = float(np.max(np.abs(pt_arr - js_arr)))
                self.assertLess(max_diff, 1e-5, f"{arch}: PyTorch<->JS 25-step parity failed: {max_diff}")
                if arch == ARCH_ATTN_V4:
                    self.assertEqual(js_res["junkDiff"], 0.0, f"JS attn_v4 masked slot leak: {js_res['junkDiff']}")
                print(f"  [test_06] {arch}: 25-step PyTorch<->JS max_abs_diff={max_diff:.3e} (< 1e-5)")

        # Legacy v2 parity regression on real fluid/trained/baseline_v2_cortex.json
        with open(BASELINE_V2_JSON, "r", encoding="utf-8") as f:
            base_payload = json.load(f)
        pt_v2, _ = load_legacy_v2_json(base_payload, device="cpu")
        seq_v2 = [rng.uniform(-1.2, 1.2, size=(48,)).astype(np.float32) for _ in range(25)]
        ha_v2, _ = pt_v2.init_state(1, "cpu")
        pt_v2_outs = []
        with torch.no_grad():
            for t, o in enumerate(seq_v2):
                if t == 12:
                    ha_v2.zero_()
                act, _, _, ha_v2 = pt_v2.step_actor(
                    torch.from_numpy(o).unsqueeze(0), ha_v2, deterministic=True
                )
                pt_v2_outs.append(act[0].numpy())
        pt_v2_arr = np.stack(pt_v2_outs, axis=0)

        js_v2_res = json.loads(
            _run_node(
                node_runner_v4,
                {
                    "weights": base_payload,
                    "seq": [o.tolist() for o in seq_v2],
                    "resetBefore": [12],
                },
            )
        )
        js_v2_arr = np.asarray(js_v2_res["outs"], dtype=np.float32)
        self.assertEqual(js_v2_res["meta"]["inst"]["arch"], "flat")
        self.assertEqual(js_v2_res["meta"]["inst"]["version"], 2)
        v2_diff = float(np.max(np.abs(pt_v2_arr - js_v2_arr)))
        self.assertLess(v2_diff, 1e-5, f"Legacy v2 PyTorch<->JS parity failed: {v2_diff}")
        print(f"  [test_06] legacy_v2 (baseline_v2_cortex.json): 25-step max_abs_diff={v2_diff:.3e} (< 1e-5)")

        # Negative validation checks in cortex.js (BOTH loadHeadCortex AND makeCortexNet)
        neg_js = r"""
import { readFileSync } from 'node:fs';
import { loadHeadCortex, makeCortexNet } from './src/cortex.js';

const { attnV4, filmResV4 } = JSON.parse(readFileSync(0, 'utf8'));
const withHidden = (base, h) => {
  const copy = { ...base };
  if (h === undefined) delete copy.hidden;
  else copy.hidden = h;
  return copy;
};

const badInputs = [
  ['null', null],
  ['undefined', undefined],
  ['empty_obj', {}],
  ['array', []],
  ['partial_flat', { obs_dim: 48, act_dim: 8, hidden: 64 }],
  ['v4_short_key_flat', { v: 4, arch: 'flat', obs_dim: 76, act_dim: 11, hidden: 96 }],
  ['unknown_v4', { version: 4, arch: 'bad_v4', obs_dim: 76, act_dim: 11, hidden: 96, weights: {} }],
  ['unknown_explicit', { arch: 'bogus_arch', obs_dim: 48, act_dim: 8, hidden: 64 }],
  ['bad_obs_dim', { version: 4, arch: 'attn_v4', obs_dim: 48, act_dim: 11, hidden: 96, weights: {} }],
  ['bad_act_dim', { version: 4, arch: 'film_res_v4', obs_dim: 76, act_dim: 8, hidden: 96, weights: {} }],
  ['attn_hidden_undef', withHidden(attnV4, undefined)],
  ['attn_hidden_zero', withHidden(attnV4, 0)],
  ['attn_hidden_neg', withHidden(attnV4, -4)],
  ['attn_hidden_mismatch', withHidden(attnV4, 64)],
  ['film_hidden_undef', withHidden(filmResV4, undefined)],
  ['film_hidden_zero', withHidden(filmResV4, 0)],
  ['film_hidden_neg', withHidden(filmResV4, -4)],
  ['film_hidden_mismatch', withHidden(filmResV4, 64)],
];

const results = {};
for (const [name, inp] of badInputs) {
  let threwLoad = false;
  let threwMake = false;
  try { loadHeadCortex(inp); } catch (e) { threwLoad = true; }
  try { makeCortexNet(inp); } catch (e) { threwMake = true; }
  results[`load:${name}`] = threwLoad;
  results[`make:${name}`] = threwMake;
}
console.log(JSON.stringify(results));
"""
        neg_res = json.loads(
            _run_node(
                neg_js,
                {
                    "attnV4": v4_payloads[ARCH_ATTN_V4],
                    "filmResV4": v4_payloads[ARCH_FILM_RES_V4],
                },
            )
        )
        for k, threw in neg_res.items():
            self.assertTrue(threw, f"cortex.js did not throw on invalid case: {k}")

    def test_07_node_v8_60fps_2v2_frame_benchmark(self):
        bench_js = r"""
import { readFileSync } from 'node:fs';
import { performance } from 'node:perf_hooks';
import { ORGANISMS } from './src/organisms.js';
import { loadLocalPolicy } from './src/localnet.js';
import { loadHeadCortex } from './src/cortex.js';
import {
  MODE_MATCH_2V2, TDECIDE_EVERY,
  createTeamMatch, stepTeamDecision, stepTeamDish,
} from './src/team_sim.js';

const { brainJson } = JSON.parse(readFileSync(0, 'utf8'));
const cortexFac = loadHeadCortex(brainJson);

const morayW = JSON.parse(readFileSync('./trained/Moray_s1.json', 'utf8'));
const corsairW = JSON.parse(readFileSync('./trained/Corsair_s1.json', 'utf8'));
const localByName = {
  Moray: loadLocalPolicy(morayW),
  Corsair: loadLocalPolicy(corsairW),
};

const m = createTeamMatch(ORGANISMS, [16, 18, 16, 18], 2, 7, {
  mode: MODE_MATCH_2V2,
  teamProto: [4, 4],
});
const cNets = m.agents.map(() => cortexFac());
const lNets = m.agents.map(ag => localByName[ag.name](ag.topo));

// Warmup 60 frames
for (let f = 0; f < 60; f++) {
  if (f % TDECIDE_EVERY === 0) stepTeamDecision(m, cNets, lNets);
  stepTeamDish(m);
}

// Measure 300 full 60 Hz frames (100 decision ticks + 300 physics/localnet ticks)
const N_FRAMES = 300;
let decCpuMs = 0;
let decWallMs = 0;
let nDec = 0;
const t0 = performance.now();
const cpu0 = process.cpuUsage();
for (let f = 0; f < N_FRAMES; f++) {
  if (f % TDECIDE_EVERY === 0) {
    const td = performance.now();
    const cd = process.cpuUsage();
    stepTeamDecision(m, cNets, lNets);
    const cdDiff = process.cpuUsage(cd);
    decCpuMs += (cdDiff.user + cdDiff.system) / 1000;
    decWallMs += performance.now() - td;
    nDec++;
  }
  stepTeamDish(m);
}
const cpuDiff = process.cpuUsage(cpu0);
const totalCpuMs = (cpuDiff.user + cpuDiff.system) / 1000;
const totalWallMs = performance.now() - t0;
console.log(JSON.stringify({
  arch: brainJson.arch,
  cpuMsPerFrame: totalCpuMs / N_FRAMES,
  wallMsPerFrame: totalWallMs / N_FRAMES,
  cpuMsPerDecision: decCpuMs / Math.max(1, nDec),
  wallMsPerDecision: decWallMs / Math.max(1, nDec),
  totalCpuMs,
  totalWallMs,
  finalT: m.t,
}));
"""
        for arch in VALID_ARCHS_V4:
            brain = make_brain_v4(arch).eval()
            payload = brain.export_payload()
            res = json.loads(_run_node(bench_js, {"brainJson": payload}, timeout=60))
            cpu_ms_frame = float(res["cpuMsPerFrame"])
            wall_ms_frame = float(res["wallMsPerFrame"])
            cpu_ms_dec = float(res["cpuMsPerDecision"])
            wall_ms_dec = float(res["wallMsPerDecision"])
            self.assertLess(
                cpu_ms_frame,
                5.0,
                f"{arch}: V8 2v2 CPU frame time {cpu_ms_frame:.3f} ms/frame >= 5.0 ms/frame (wall={wall_ms_frame:.3f})",
            )
            print(
                f"  [test_07] {arch}: V8 2v2 60Hz cpu={cpu_ms_frame:.3f} ms/frame "
                f"(wall={wall_ms_frame:.3f} ms/frame, 4-agent cortex decision cpu={cpu_ms_dec:.3f} ms/tick, "
                f"wall={wall_ms_dec:.3f} ms/tick, < 5.0 ms/frame OK)"
            )

    def test_08_bundler_cli_and_live_playwright_chromium_smoke(self):
        before_snap = _snapshot_file(DIST_HTML)

        with tempfile.TemporaryDirectory() as tmpdir:
            # 1) Export both v4 brains (including HTML5 script-data double-escape payloads!)
            meta_notes = {
                ARCH_ATTN_V4: "<!--<script>window.__XSS2=1</script>",
                ARCH_FILM_RES_V4: "safe </script><script>window.__XSS=1</script> <!--\u2028\u2029-->",
            }
            brain_paths = {}
            for arch in VALID_ARCHS_V4:
                b = make_brain_v4(arch).eval()
                _perturb_brain_weights(b, seed=808 if arch == ARCH_ATTN_V4 else 809, scale=0.15)
                p = os.path.join(tmpdir, f"{arch}.json")
                export_brain_v4_json(b, p, meta={"note": meta_notes[arch]})
                brain_paths[arch] = p

            # 2) Negative CLI checks (all must fail fast BEFORE creating --out)
            bad_out = os.path.join(tmpdir, "should_not_exist.html")
            bad_json = os.path.join(tmpdir, "corrupt.json")
            with open(bad_json, "w", encoding="utf-8") as f:
                f.write("{not valid json")

            cli_error_cases = [
                ["--unknown-flag", "x", "--out", bad_out],
                ["--brain"],
                ["--brain", os.path.join(tmpdir, "missing.json"), "--out", bad_out],
                ["--brain", brain_paths[ARCH_ATTN_V4], "--baseline", os.path.join(tmpdir, "missing_base.json"), "--out", bad_out],
                ["--brain", bad_json, "--out", bad_out],
                ["--trained-dir", os.path.join(tmpdir, "no_such_dir"), "--out", bad_out],
                ["--trained-dir", bad_json, "--out", bad_out],
            ]
            for args in cli_error_cases:
                proc = subprocess.run(
                    ["node", BUILD_SCRIPT, *args],
                    cwd=FLUID_DIR,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(proc.returncode, 1, f"Expected exit code 1 for args={args}, got {proc.returncode}")
                self.assertIn("build_team.mjs error:", proc.stderr, f"Expected clean fail() error for args={args}")
                self.assertNotIn("ENOTDIR", proc.stderr, f"Uncaught ENOTDIR stack trace for args={args}: {proc.stderr}")
                self.assertFalse(os.path.exists(bad_out), f"--out was created despite CLI error: {args}")

            # --help exits 0 cleanly
            help_proc = subprocess.run(
                ["node", BUILD_SCRIPT, "--help"],
                cwd=FLUID_DIR,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(help_proc.returncode, 0)
            self.assertIn("--brain", help_proc.stdout)

            # 3) Bundle BOTH attn_v4 (--flag val) and film_res_v4 (--flag=val) into temp HTMLs
            html_paths = {}
            for arch in VALID_ARCHS_V4:
                out_html = os.path.join(tmpdir, f"bundle_{arch}.html")
                if arch == ARCH_ATTN_V4:
                    cmd = [
                        "node", BUILD_SCRIPT,
                        "--brain", brain_paths[arch],
                        "--baseline", BASELINE_V2_JSON,
                        "--out", out_html,
                    ]
                else:
                    cmd = [
                        "node", BUILD_SCRIPT,
                        f"--brain={brain_paths[arch]}",
                        f"--baseline={BASELINE_V2_JSON}",
                        f"--out={out_html}",
                    ]
                proc = subprocess.run(cmd, cwd=FLUID_DIR, capture_output=True, text=True, timeout=30)
                self.assertEqual(proc.returncode, 0, f"build_team.mjs failed for {arch}: {proc.stderr}")
                self.assertTrue(os.path.exists(out_html))
                html_paths[arch] = out_html

                # Verify vm.Script syntax validity of the inline <script> block
                with open(out_html, "r", encoding="utf-8") as f:
                    html_txt = f.read()
                m = re.search(r"<script>([\s\S]*)</script>", html_txt)
                self.assertIsNotNone(m, f"{arch}: missing inline <script> tag")
                script_src = m.group(1)
                self.assertNotIn("</script>", script_src, f"{arch}: unescaped </script> inside inline script!")
                self.assertNotIn("<!--<script>", script_src, f"{arch}: unescaped <!--<script> inside inline script!")
                _run_node(
                    "import vm from 'node:vm'; import { readFileSync } from 'node:fs'; "
                    "const { code } = JSON.parse(readFileSync(0, 'utf8')); "
                    "new vm.Script(code); console.log('VM_OK');",
                    {"code": script_src},
                )

            # 4) Synthetic --trained-dir test verifying BOTH *_s1.json and *_s1_v2.json bundled (and *_s2.json excluded!)
            synth_dir = os.path.join(tmpdir, "synth_trained")
            os.makedirs(synth_dir, exist_ok=True)
            for fn in ("Moray_s1.json", "Corsair_s1.json", "Flatworm_s1.json", "Paramecium_s1.json", "Trident_s1.json"):
                shutil.copyfile(os.path.join(TRAINED_DIR, fn), os.path.join(synth_dir, fn))
            # Create synthetic v2 swimmer (format_version=2, seg_hidden=20)
            H_V2, S_V2, D_V2 = 20, 20, 2
            IN_V2 = S_V2 + 2 * D_V2
            synth_v2 = {
                "format_version": 2,
                "seg_obs_dim": S_V2,
                "msg_dim": D_V2,
                "seg_hidden": H_V2,
                "w_fc": [[0.0] * IN_V2 for _ in range(H_V2)],
                "b_fc": [0.0] * H_V2,
                "w_ih": [[0.0] * H_V2 for _ in range(3 * H_V2)],
                "b_ih": [0.0] * (3 * H_V2),
                "w_hh": [[0.0] * H_V2 for _ in range(3 * H_V2)],
                "b_hh": [0.0] * (3 * H_V2),
                "w_act": [0.0] * H_V2,
                "b_act": 0.0,
                "w_msg": [[0.0] * H_V2 for _ in range(D_V2)],
                "b_msg": [0.0] * D_V2,
            }
            with open(os.path.join(synth_dir, "Moray_s1_v2.json"), "w", encoding="utf-8") as f:
                json.dump(synth_v2, f)
            with open(os.path.join(synth_dir, "Corsair_s1_v2.json"), "w", encoding="utf-8") as f:
                json.dump(synth_v2, f)
            # Decoy *_s2.json that MUST be excluded from __LOCAL_POLICIES
            with open(os.path.join(synth_dir, "Moray_s2.json"), "w", encoding="utf-8") as f:
                json.dump({"decoy": True}, f)

            synth_html = os.path.join(tmpdir, "bundle_dual_s1.html")
            proc = subprocess.run(
                [
                    "node", BUILD_SCRIPT,
                    "--brain", brain_paths[ARCH_ATTN_V4],
                    "--baseline", BASELINE_V2_JSON,
                    "--trained-dir", synth_dir,
                    "--out", synth_html,
                ],
                cwd=FLUID_DIR,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            with open(synth_html, "r", encoding="utf-8") as f:
                synth_txt = f.read()
            lp_match = re.search(r"globalThis\.__LOCAL_POLICIES = (\{.*?\});\n", synth_txt)
            self.assertIsNotNone(lp_match)
            lp_keys = set(json.loads(lp_match.group(1)).keys())
            self.assertIn("Moray_s1_v2", lp_keys)
            self.assertIn("Corsair_s1_v2", lp_keys)
            self.assertIn("Moray_s1", lp_keys)
            self.assertIn("Flatworm_s1", lp_keys)
            self.assertNotIn("Moray_s2", lp_keys)

            # 5) Live Headless Chromium Playwright Smoke on attn_v4, film_res_v4, AND dual-s1_v2 HTMLs
            pw_python = _find_playwright_python()
            pw_script = r"""
import json, sys
from playwright.sync_api import sync_playwright

html_path = sys.argv[1]
page_errors = []
console_errors = []

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    try:
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.goto(f"file://{html_path}", wait_until="load")
        security = page.evaluate('''() => ({
            xss_undef: typeof window.__XSS === 'undefined',
            xss2_undef: typeof window.__XSS2 === 'undefined',
            get_team_state_type: typeof globalThis.__getTeamState,
            meta_note: globalThis.__TEAM_CORTEX && globalThis.__TEAM_CORTEX.meta ? globalThis.__TEAM_CORTEX.meta.note : null,
        })''')
        page.evaluate("window.__restartTeam(2, 'champ_vs_spec', 7)")
        s0 = page.evaluate("window.__getTeamState()")
        for _ in range(180):
            page.evaluate("window.__stepTeamTick()")
        s1 = page.evaluate("window.__getTeamState()")
        squad_text = page.locator("#squadInfo").inner_text()
        print(json.dumps({
            "page_errors": page_errors,
            "console_errors": console_errors,
            "security": security,
            "squad_text": squad_text,
            "s0": s0,
            "s1": s1,
        }))
    finally:
        browser.close()
"""
            for label, target_html, expected_note in (
                (ARCH_ATTN_V4, html_paths[ARCH_ATTN_V4], meta_notes[ARCH_ATTN_V4]),
                (ARCH_FILM_RES_V4, html_paths[ARCH_FILM_RES_V4], meta_notes[ARCH_FILM_RES_V4]),
                ("dual_s1_v2", synth_html, meta_notes[ARCH_ATTN_V4]),
            ):
                pw_proc = subprocess.run(
                    [pw_python, "-c", pw_script, target_html],
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
                self.assertEqual(
                    pw_proc.returncode,
                    0,
                    f"Playwright failed on {label}:\nSTDOUT:\n{pw_proc.stdout}\nSTDERR:\n{pw_proc.stderr}",
                )
                res = json.loads(pw_proc.stdout.strip())
                self.assertEqual(res["page_errors"], [], f"{label}: page errors: {res['page_errors']}")
                self.assertEqual(res["console_errors"], [], f"{label}: console errors: {res['console_errors']}")
                sec = res["security"]
                self.assertTrue(sec["xss_undef"], f"{label}: XSS payload executed!")
                self.assertTrue(sec["xss2_undef"], f"{label}: XSS2 double-escape payload executed!")
                self.assertEqual(sec["get_team_state_type"], "function", f"{label}: __getTeamState missing")
                self.assertEqual(sec["meta_note"], expected_note, f"{label}: meta.note round-trip mismatch")
                self.assertIn("Champion v4", res["squad_text"])
                self.assertIn("Baseline v2", res["squad_text"])

                s0, s1 = res["s0"], res["s1"]
                self.assertEqual(s1["blueBrainKind"], "champion")
                self.assertEqual(s1["redBrainKind"], "baseline")
                self.assertGreater(s1["t"], 2.5)
                self.assertEqual(len(s1["agents"]), 4)

                max_disp = 0.0
                for a0, a1 in zip(s0["agents"], s1["agents"]):
                    for field in ("x", "y", "vx", "vy", "a", "w", "fuel"):
                        self.assertTrue(math.isfinite(a1[field]), f"{label}: non-finite {field}")
                    if a1["team"] == 0:
                        self.assertEqual(a1["protocol"], "v4")
                        self.assertFalse(a1["isBaseline"])
                    else:
                        self.assertEqual(a1["protocol"], "v2")
                        self.assertTrue(a1["isBaseline"])
                    disp = math.hypot(a1["x"] - a0["x"], a1["y"] - a0["y"])
                    if disp > max_disp:
                        max_disp = disp
                self.assertGreater(max_disp, 5.0, f"{label}: agents did not move during 180 ticks!")
                print(
                    f"  [test_08] Playwright {label}: 0 pageerror, 0 console.error, xss_safe=OK, "
                    f"t={s1['t']:.2f}s, max_disp={max_disp:.1f}px, squad='{res['squad_text']}'"
                )

        # 6) Verify tracked fluid/dist/fluid_team.html was 100% untouched!
        after_snap = _snapshot_file(DIST_HTML)
        self.assertEqual(before_snap, after_snap, "Tracked fluid/dist/fluid_team.html was mutated!")


if __name__ == "__main__":
    unittest.main()
