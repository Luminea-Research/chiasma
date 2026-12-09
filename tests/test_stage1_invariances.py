"""Stage-1 Mathematical Invariance & Causal Audit Unit Tests for Project Chiasma (V4).

Verifies:
1. Strict AST workspace isolation (zero imports from v1, v2, v3) & Holdout seed lock.
2. Exact multi-step recurrent + 3-factor Hebbian node-duplication invariance (`< 1e-6` over 32 ticks).
3. Natural Fiedler crossover determinism, exact pre-flip size neutrality, and Headless-Chicken matching.
4. Haigh ratchet immunity to structural pruning/duplication back-mutation (`mu_back == 0`) vs. sexual restoration.
5. Dynamic variable-N demography (`2x` demographic cost of males & mutational collapse) and Common-Garden focal isolation.
"""

from __future__ import annotations

import ast
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from evaluate_preregistered_truth_table import evaluate_holdout_results

from chiasma.config import (
    EXPERIMENTAL_ARMS_V4,
    HOLDOUT_WORLD_SEEDS,
    PILOT_WORLD_SEEDS,
    PREREGISTRATION_LOCKED,
    VALIDATION_SEEDS,
    ChiasmaConfig,
    assert_seed_allowed,
    detect_device,
)
from chiasma.evolution.operators import (
    _deterministic_fiedler_cut_p1,
    build_headless_chicken_partners,
    mutate_offspring_batch_,
    recombine_parent_pairs,
    reproduce_worlds_generation,
)
from chiasma.neural.topology_net import (
    BatchedMaskedRecurrentRunner,
    GenomeBatch,
    duplicate_active_node,
)
from chiasma.simulation import run_evolution_arm
from chiasma.world.arena import (
    BIOME_TASK_WEIGHTS,
    build_functional_probe_sequence,
    evaluate_common_garden,
)


class TestChiasmaStage1Invariances(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        info = detect_device(prefer_cuda=True)
        cls.device = info["device"]
        cls.cfg = ChiasmaConfig()

    def test_01_ast_workspace_isolation_and_seed_locks(self) -> None:
        v4_root = Path(__file__).resolve().parents[1]
        forbidden = {"v1", "v2", "v3", "aeonia", "pruefstein", "sensorium"}
        py_files = list(v4_root.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 6)

        for path in py_files:
            if ".venv" in path.parts:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, forbidden, f"Forbidden import {alias.name} in {path}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, forbidden, f"Forbidden from-import {node.module} in {path}")

        # Disjoint seed sets
        s_pilot = set(PILOT_WORLD_SEEDS)
        s_val = set(VALIDATION_SEEDS)
        s_hold = set(HOLDOUT_WORLD_SEEDS)
        self.assertEqual(len(s_pilot & s_val), 0)
        self.assertEqual(len(s_pilot & s_hold), 0)
        self.assertEqual(len(s_val & s_hold), 0)
        self.assertEqual(len(EXPERIMENTAL_ARMS_V4), 17)

        # Holdout lock enforcement when no DOI unlock certificate is provided
        self.assertFalse(PREREGISTRATION_LOCKED)
        with self.assertRaises(RuntimeError):
            assert_seed_allowed(HOLDOUT_WORLD_SEEDS[0], unlock_file=Path("__missing_unlock_cert__.json"))
        assert_seed_allowed(PILOT_WORLD_SEEDS[0])
        assert_seed_allowed(VALIDATION_SEEDS[0])

        # Verify E2 biome task weights average to (1.0, 1.0, 1.0) matching E1
        w_mat = np.asarray(BIOME_TASK_WEIGHTS, dtype=np.float64)
        np.testing.assert_allclose(w_mat.mean(axis=0), np.ones(3), atol=1e-9)

    def test_02_exact_recurrent_and_hebbian_node_duplication_invariance(self) -> None:
        """Proves `||y_dup(t) - y_orig(t)||_inf < 1e-6` over 32 live recurrent + 3-factor Hebbian steps,
        including self-recurrent loops (`w_uu != 0`), nonzero mutational damping (`d_hid, d_loci > 0`),
        and chained double-duplications!
        """
        n = 16
        orig = GenomeBatch.create_founders(
            cfg=self.cfg,
            batch_size=n,
            seed=50_001,
            device=self.device,
            anisogamous=False,
            hebb_enabled=True,
        )
        # Ensure dense self-recurrence and nonzero ratchet damping on both hidden nodes & I/O subunits
        rng = torch.Generator(device="cpu")
        rng.manual_seed(12345)
        for i in range(n):
            k_extra = 4 + (i % 6)
            orig.node_mask[i, :k_extra] = 1.0
            orig.m_hh[i, :k_extra, :k_extra] = 1.0
            orig.m_in[i, :, :k_extra] = 1.0
            orig.m_out[i, :k_extra, :] = 1.0
        orig.d_hid[:, :12] = torch.randint(0, 4, (n, 12), generator=rng).to(torch.int32).to(self.device)
        orig.d_loci[:, :] = torch.randint(0, 3, (n, orig.d_loci.shape[1]), generator=rng).to(torch.int32).to(self.device)
        orig.enforce_mask_consistency_()

        dup = orig.clone()
        for i in range(n):
            act = (dup.node_mask[i] > 0.5).nonzero(as_tuple=False).view(-1)
            dst1 = duplicate_active_node(dup, i, int(act[i % act.numel()].item()))
            self.assertGreaterEqual(dst1, 0)
            # Chained second duplication of the newly created twin!
            dst2 = duplicate_active_node(dup, i, dst1)
            self.assertGreaterEqual(dst2, 0)

        run_orig = BatchedMaskedRecurrentRunner(orig, plasticity_enabled=True, ratchet_enabled=True)
        run_dup = BatchedMaskedRecurrentRunner(dup, plasticity_enabled=True, ratchet_enabled=True)

        max_diff = 0.0
        for t in range(32):
            obs_t = torch.randn((n, self.cfg.obs_dim), generator=rng).to(self.device)
            mod_t = (torch.rand((n,), generator=rng) * 2.0 - 1.0).to(self.device)

            y1, o1, hp1 = run_orig.step(obs_t)
            y2, o2, hp2 = run_dup.step(obs_t)
            step_diff = float((y1 - y2).abs().max().item())
            max_diff = max(max_diff, step_diff)

            run_orig.hebbian_update_(mod_t, o1, hp1, y1)
            run_dup.hebbian_update_(mod_t, o2, hp2, y2)

        self.assertLess(max_diff, 1e-6, f"Duplication trajectory drifted by {max_diff:.3e} >= 1e-6")

    def test_03_crossover_determinism_size_neutrality_and_headless_chicken(self) -> None:
        m = 512
        p1 = GenomeBatch.create_founders(self.cfg, m, seed=50_010, device=self.device)
        p2 = GenomeBatch.create_founders(self.cfg, m, seed=50_011, device=self.device)

        rng = torch.Generator(device="cpu")
        rng.manual_seed(999)
        for bi in range(m):
            k1 = 3 + int(torch.randint(0, 22, (1,), generator=rng).item())
            k2 = 3 + int(torch.randint(0, 22, (1,), generator=rng).item())
            p1.node_mask[bi].zero_()
            p2.node_mask[bi].zero_()
            p1.node_mask[bi, :k1] = 1.0
            p2.node_mask[bi, :k2] = 1.0
            p1.m_hh[bi, :k1, :k1] = (torch.rand((k1, k1), generator=rng) < 0.35).to(torch.float32).to(self.device)
            p2.m_hh[bi, :k2, :k2] = (torch.rand((k2, k2), generator=rng) < 0.35).to(torch.float32).to(self.device)
        p1.enforce_mask_consistency_()
        p2.enforce_mask_consistency_()

        # 1. Deterministic Fiedler cut reproducibility & non-triviality
        cut_a = _deterministic_fiedler_cut_p1(p1)
        cut_b = _deterministic_fiedler_cut_p1(p1)
        self.assertTrue(torch.equal(cut_a, cut_b))
        c1_sizes = cut_a.sum(dim=-1)
        v1_sizes = p1.active_node_counts()
        self.assertTrue(bool(((c1_sizes >= 1) & (c1_sizes < v1_sizes)).all().item()))

        # 2a. Equal-size parent pairs: proves exact node AND edge conservation (E_b[|E_child|] == 0.5*(|E1|+|E2|))
        p1_eq = GenomeBatch.create_founders(self.cfg, m, seed=50_012, device=self.device)
        p2_eq = GenomeBatch.create_founders(self.cfg, m, seed=50_013, device=self.device)
        for bi in range(m):
            keq = 4 + (bi % 16)
            p1_eq.node_mask[bi].zero_()
            p2_eq.node_mask[bi].zero_()
            p1_eq.node_mask[bi, :keq] = 1.0
            p2_eq.node_mask[bi, :keq] = 1.0
            p1_eq.m_hh[bi, :keq, :keq] = (torch.rand((keq, keq), generator=rng) < 0.35).to(torch.float32).to(self.device)
            p2_eq.m_hh[bi, :keq, :keq] = (torch.rand((keq, keq), generator=rng) < 0.35).to(torch.float32).to(self.device)
        p1_eq.enforce_mask_consistency_()
        p2_eq.enforce_mask_consistency_()

        probe = build_functional_probe_sequence(self.cfg, self.device)
        _, dn_eq, de_eq = recombine_parent_pairs(p1_eq, p2_eq, probe, rng, mode="aligned_fiedler", crossover_prob=1.0)
        self.assertAlmostEqual(dn_eq, 0.0, places=5)
        self.assertLess(abs(de_eq), 1.0, f"Equal-size edge conservation violated: de_eq={de_eq:.4f}")

        # 2b. Unbiased coin-flip node size neutrality across M = 512 heterogeneous-size pairs (|V1| != |V2|)
        ch_het, dn, _ = recombine_parent_pairs(p1, p2, probe, rng, mode="aligned_fiedler", crossover_prob=1.0)
        self.assertLess(abs(dn), 0.25, f"Crossover node size bias dn={dn:.4f} exceeded tolerance")
        # Verify recurrent edge density rho = |E_hh| / |V|^2 is preserved on heterogeneous children!
        rho_p = 0.5 * (
            (p1.m_hh.sum(dim=(1, 2)) / p1.active_node_counts().pow(2)).mean()
            + (p2.m_hh.sum(dim=(1, 2)) / p2.active_node_counts().pow(2)).mean()
        )
        rho_ch = (ch_het.m_hh.sum(dim=(1, 2)) / ch_het.active_node_counts().pow(2)).mean()
        self.assertLess(abs(float((rho_ch - rho_p).item())), 0.035, f"Recurrent edge density drifted: {rho_ch:.3f} vs {rho_p:.3f}")

        # 3. Headless-Chicken exact per-organism topology & weight-scale matching
        hc = build_headless_chicken_partners(p2, rng)
        self.assertTrue(torch.equal(hc.active_node_counts(), p2.active_node_counts()))
        self.assertTrue(torch.equal(hc.active_edge_counts(), p2.active_edge_counts()))
        w_ref = p2.w_hh[p2.m_hh > 0.5]
        w_hc = hc.w_hh[hc.m_hh > 0.5]
        self.assertAlmostEqual(float(w_ref.std().item()), float(w_hc.std().item()), delta=0.04)

    def test_04_ratchet_back_mutation_immunity_vs_sexual_restoration(self) -> None:
        """Verifies zero hidden back-mutation in clonal structural mutations (`mu_back == 0`)
        and verifies sexual segregation reconstructs lower-loaded genotypes (`k_min` restoration).
        """
        heavy_mut_cfg = replace(
            self.cfg,
            add_edge_prob=0.60,
            prune_edge_prob=0.60,
            dup_node_prob=0.50,
            deactivate_node_prob=0.50,
            ratchet_u_per_offspring=0.0,  # Test pure structural/weight mutations for hidden back-mutation!
        )
        n = 64
        clonal = GenomeBatch.create_founders(heavy_mut_cfg, n, seed=50_020, device=self.device)
        # Seed every founder with load == 6 across the 64 Mendelian I/O subunits
        clonal.d_loci[:, :6] = 1
        self.assertTrue(bool((clonal.active_ratchet_load() == 6).all().item()))

        rng = torch.Generator(device="cpu")
        rng.manual_seed(777)
        for _ in range(15):
            mutate_offspring_batch_(clonal, rng, ratchet_enabled=True, hebb_enabled=False)
            loads = clonal.active_ratchet_load()
            self.assertTrue(
                bool((loads == 6).all().item()),
                f"Hidden back-mutation or spurious load shift detected under U=0: min={loads.min()}, max={loads.max()}",
            )

        # Now test sexual recombination of two parents each with load == 6 on DISJOINT loci!
        m_pairs = 200
        pa = GenomeBatch.create_founders(self.cfg, m_pairs, seed=50_021, device=self.device)
        pb = GenomeBatch.create_founders(self.cfg, m_pairs, seed=50_022, device=self.device)
        pa.d_loci.zero_()
        pb.d_loci.zero_()
        pa.d_loci[:, 0:6] = 1   # load = 6 on subunits 0..5
        pb.d_loci[:, 6:12] = 1  # load = 6 on subunits 6..11

        probe = build_functional_probe_sequence(self.cfg, self.device)
        children, _, _ = recombine_parent_pairs(pa, pb, probe, rng, mode="aligned_fiedler", crossover_prob=1.0)
        ch_loads = children.active_ratchet_load()
        self.assertLessEqual(int(ch_loads.min().item()), 3, "Sexual recombination failed to restore lower-loaded class")
        self.assertAlmostEqual(float(ch_loads.to(torch.float32).mean().item()), 6.0, delta=0.45)

    def test_05_variable_n_demography_and_common_garden_focal_isolation(self) -> None:
        # 1. Verify 2x demographic cost of males halves low-density recruitment vs 1x parity
        w = 20
        b = self.cfg.max_pop_per_world
        probe = build_functional_probe_sequence(self.cfg, self.device)
        g_base = GenomeBatch.create_founders(self.cfg, w * b, seed=50_030, device=self.device, anisogamous=True)
        # Keep only 4 survivors per region (16 per world << 128 capacity) so density is low!
        alive_wb = torch.zeros((w, b), dtype=torch.bool, device=self.device)
        for r in range(4):
            base_r = r * (b // 4)
            alive_wb[:, base_r : base_r + 4] = True  # 2 females, 2 males per region
        g_base.alive = alive_wb.view(-1)

        energies = torch.full((w, b), 0.85, dtype=torch.float32, device=self.device)
        behav = torch.zeros((w, b, 4), dtype=torch.float32, device=self.device)

        rng1 = torch.Generator(device="cpu").manual_seed(2026)
        rng2 = torch.Generator(device="cpu").manual_seed(2026)
        _, diag_1x = reproduce_worlds_generation(g_base.clone(), energies, behav, w, "A14_E2_mate_1x", probe, rng1)
        _, diag_2x = reproduce_worlds_generation(g_base.clone(), energies, behav, w, "A15_E2_mate_2x", probe, rng2)

        ratio = diag_2x.mean_alive_next / max(1e-6, diag_1x.mean_alive_next)
        self.assertGreater(diag_1x.mean_alive_next, diag_2x.mean_alive_next)
        self.assertLess(ratio, 0.72, f"Expected substantial 2x-male demographic handicap at low density, got ratio={ratio:.3f}")

        # 2. Verify sub-threshold energy triggers genuine demographic extinction & Common-Garden -1.00 score
        low_energies = torch.full((w, b), 0.10, dtype=torch.float32, device=self.device)
        g_ext, diag_ext = reproduce_worlds_generation(g_base.clone(), low_energies, behav, w, "A08_E1_rat_clonal", probe, rng1)
        self.assertEqual(diag_ext.extinct_worlds, w)
        ycg_ext = evaluate_common_garden(g_ext, w, "E1", eval_seed=50_031)
        self.assertTrue(torch.allclose(ycg_ext, torch.full_like(ycg_ext, -self.cfg.birth_energy)))

        # 3. Verify Common-Garden focal isolation (perturbing peers 1..127 leaves organism 0 bit-identical!)
        g_a = GenomeBatch.create_founders(self.cfg, b, seed=50_032, device=self.device)
        g_b = g_a.clone()
        g_b.w_in[1:] = torch.randn_like(g_b.w_in[1:]) * 2.5
        g_b.w_out[1:] = torch.randn_like(g_b.w_out[1:]) * 2.5

        _, ind_a = evaluate_common_garden(g_a, 1, "E2", eval_seed=50_033, return_individual=True)
        _, ind_b = evaluate_common_garden(g_b, 1, "E2", eval_seed=50_033, return_individual=True)
        self.assertAlmostEqual(float(ind_a[0].item()), float(ind_b[0].item()), places=6)

        # 4. Smoke-test end-to-end 4-generation run on VALIDATION_SEEDS
        summary = run_evolution_arm(
            arm_name="A04_E1_recomb",
            world_seeds=VALIDATION_SEEDS[:3],
            generations=4,
            cfg=self.cfg,
            device=self.device,
            eval_every=2,
            governor=None,
        )
        self.assertEqual(len(summary.y_cg_end_per_world), 3)
        self.assertEqual(len(summary.trajectory_checkpoints), 3)

    def test_06_governor_determinism_and_atomic_checkpoint_resume(self) -> None:
        """Verifies that (a) ResourceGovernor ('eco_background') alters zero simulation numbers,
        and (b) interrupting at G=2 and resuming from disk checkpoint to G=4 is bit-identical to G=0..4.
        """
        seeds = VALIDATION_SEEDS[3:6]
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "resume_test.pt"

            # Direct uninterrupted unthrottled run 0 -> 4
            ref = run_evolution_arm(
                arm_name="A07_E2_recomb",
                world_seeds=seeds,
                generations=4,
                cfg=self.cfg,
                device=self.device,
                eval_every=2,
                governor=None,
            )

            # Part 1: Run 0 -> 2 with 'eco_background' governor + save atomic checkpoint
            part1 = run_evolution_arm(
                arm_name="A07_E2_recomb",
                world_seeds=seeds,
                generations=2,
                cfg=self.cfg,
                device=self.device,
                eval_every=2,
                checkpoint_path=ckpt_path,
                governor="eco_background",
            )
            self.assertTrue(ckpt_path.exists())
            self.assertEqual(part1.governor_telemetry.get("profile"), "eco_background")

            # Part 2: Resume from checkpoint 2 -> 4 with 'eco_background' governor
            resumed = run_evolution_arm(
                arm_name="A07_E2_recomb",
                world_seeds=seeds,
                generations=4,
                cfg=self.cfg,
                device=self.device,
                eval_every=2,
                checkpoint_path=ckpt_path,
                resume_if_exists=True,
                governor="eco_background",
            )

            self.assertEqual(ref.y_cg_end_per_world, resumed.y_cg_end_per_world)
            self.assertEqual(ref.y_cg_auc_per_world, resumed.y_cg_auc_per_world)
            self.assertEqual(ref.alive_end_per_world, resumed.alive_end_per_world)

    def test_07_truth_table_evaluator_and_unlock_certificate(self) -> None:
        """Verifies Zenodo DOI certificate lock and all 6 ordered branches of the frozen Truth Table."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cert = Path(tmpdir) / "PREREGISTRATION_UNLOCK.json"
            with self.assertRaises(RuntimeError):
                assert_seed_allowed(HOLDOUT_WORLD_SEEDS[0], unlock_file=cert)

            cert.write_text(json.dumps({"preregistration_doi": "not_a_doi"}), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                assert_seed_allowed(HOLDOUT_WORLD_SEEDS[0], unlock_file=cert)

            cert.write_text(json.dumps({"preregistration_doi": "10.5281/zenodo.99999999"}), encoding="utf-8")
            assert_seed_allowed(HOLDOUT_WORLD_SEEDS[0], unlock_file=cert)

        # Construct synthetic 50-world summaries to verify all 6 ordered Truth-Table rows
        k = len(HOLDOUT_WORLD_SEEDS)
        rng = np.random.default_rng(20261209)

        def _make_base(noise_sd: float = 0.008) -> dict[str, dict]:
            out = {}
            for arm in EXPERIMENTAL_ARMS_V4:
                vec = rng.normal(0.0, noise_sd, size=k)
                out[arm] = {
                    "arm_name": arm,
                    "num_worlds": k,
                    "generations": 3000,
                    "world_seeds": list(HOLDOUT_WORLD_SEEDS),
                    "y_cg_end_per_world": vec.tolist(),
                    "y_cg_auc_per_world": vec.tolist(),
                    "alive_end_per_world": [100] * k,
                    "extinct_worlds_end": 0,
                    "mean_active_nodes_end": 10.0,
                    "mean_active_edges_end": 45.0,
                    "mean_modularity_z_end": 1.2,
                    "mean_effective_ne": 30.0,
                    "mean_delta_nodes_cx": 0.0,
                    "mean_delta_edges_cx": 0.0,
                    "cap_hit_fraction_mean": 0.0,
                    "least_loaded_kmin_end": 0.0,
                }
            return out

        # Row 6 (Null + E0 TOST equivalent when noise_sd is tiny)
        s6 = _make_base(noise_sd=0.004)
        r6 = evaluate_holdout_results(s6)
        self.assertEqual(r6["truth_table_verdict"]["row"], 6)
        self.assertTrue(r6["e0_smooth_control_diagnostics"]["descriptive_tost"]["tost_equivalent_alpha005"])

        # Row 1 (Both P1 and P2 positive)
        s1 = _make_base(noise_sd=0.02)
        s1["A04_E1_recomb"]["y_cg_end_per_world"] = (np.asarray(s1["A03_E1_clonal"]["y_cg_end_per_world"]) + 0.12).tolist()
        s1["A09_E1_rat_recomb"]["y_cg_end_per_world"] = (np.asarray(s1["A08_E1_rat_clonal"]["y_cg_end_per_world"]) + 0.28).tolist()
        self.assertEqual(evaluate_holdout_results(s1)["truth_table_verdict"]["row"], 1)

        # Row 2 (Only P1 positive)
        s2 = _make_base(noise_sd=0.02)
        s2["A04_E1_recomb"]["y_cg_end_per_world"] = (np.asarray(s2["A03_E1_clonal"]["y_cg_end_per_world"]) + 0.12).tolist()
        self.assertEqual(evaluate_holdout_results(s2)["truth_table_verdict"]["row"], 2)

        # Row 3 (Only P2 positive)
        s3 = _make_base(noise_sd=0.02)
        s3["A09_E1_rat_recomb"]["y_cg_end_per_world"] = (np.asarray(s3["A08_E1_rat_clonal"]["y_cg_end_per_world"]) + 0.20).tolist()
        self.assertEqual(evaluate_holdout_results(s3)["truth_table_verdict"]["row"], 3)

        # Row 4 (Neither P1 nor P2, but spatial E2 > E1 hybridization positive)
        s4 = _make_base(noise_sd=0.02)
        s4["A04_E1_recomb"]["y_cg_end_per_world"] = list(s4["A03_E1_clonal"]["y_cg_end_per_world"])
        s4["A09_E1_rat_recomb"]["y_cg_end_per_world"] = list(s4["A08_E1_rat_clonal"]["y_cg_end_per_world"])
        s4["A07_E2_recomb"]["y_cg_end_per_world"] = (np.asarray(s4["A06_E2_clonal"]["y_cg_end_per_world"]) + 0.14).tolist()
        self.assertEqual(evaluate_holdout_results(s4)["truth_table_verdict"]["row"], 4)

        # Row 5 (Significant negative recombination load)
        s5 = _make_base(noise_sd=0.02)
        s5["A09_E1_rat_recomb"]["y_cg_end_per_world"] = list(s5["A08_E1_rat_clonal"]["y_cg_end_per_world"])
        s5["A07_E2_recomb"]["y_cg_end_per_world"] = list(s5["A06_E2_clonal"]["y_cg_end_per_world"])
        s5["A04_E1_recomb"]["y_cg_end_per_world"] = (np.asarray(s5["A03_E1_clonal"]["y_cg_end_per_world"]) - 0.14).tolist()
        r5 = evaluate_holdout_results(s5)
        self.assertEqual(r5["truth_table_verdict"]["row"], 5)
        self.assertGreaterEqual(len(r5["truth_table_verdict"]["mandatory_negative_contrast_disclosures"]), 1)


if __name__ == "__main__":
    unittest.main()
