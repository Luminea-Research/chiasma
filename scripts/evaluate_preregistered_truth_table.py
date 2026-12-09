"""Pre-Frozen Deterministic Statistical & Truth-Table Evaluator for Project Chiasma (V4).

Part of the publicly timestamped `v0.1.0-preregistration` archive BEFORE any Holdout world
(`90_001..90_050`) is executed. Evaluates:
1. Cryptographic SHA-256 verification of all preregistered engine & analysis Python files.
2. Composite one-sided Intersection-Union Gatekeepers `P1` (Sympatric Fisher-Muller, 3 Wilcoxon
   contrasts) and `P2` (Haigh/Muller's Ratchet protection on `Y_CG`, 2 Wilcoxon contrasts) with
   Holm-Bonferroni step-down across `m_gate = 2` at `alpha = 0.05`.
3. Strictly ordered, mutually exclusive 6-Row Truth-Table Verdict (`Row 1` -> `Row 6`), descriptive
   paired TOST equivalence in `E0` (`+/- 0.02123`), and mandatory negative-contrast disclosure.
4. All four preregistered secondary Holm-Bonferroni families (`H3a`, `H3b`, `H3c`, `H4`) with
   paired Cohen's `dz`, deterministic 10,000-draw paired bootstrap 95% CIs, and world win-counts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from chiasma.config import (
    EXPERIMENTAL_ARMS_V4,
    HOLDOUT_WORLD_SEEDS,
    PREREGISTRATION_GENERATIONS,
    PREREGISTRATION_TOST_DELTA_EQ,
)


def verify_sha256_manifest(root_dir: Path, manifest_path: Path) -> dict[str, Any]:
    """Verifies every frozen `.py` file listed in `SHA256SUMS.txt` matches bit-for-bit."""
    if not manifest_path.exists():
        return {"verified": False, "reason": f"Missing {manifest_path}", "checked_files": 0, "mismatches": []}

    mismatches: list[str] = []
    checked = 0
    for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            continue
        expected_hex, rel_str = parts[0].strip(), parts[1].strip().lstrip("*").strip()
        # Only strictly lock `.py` source modules & scripts (markdown docs may add final DOIs post-run)
        if not rel_str.endswith(".py"):
            continue
        target = root_dir / rel_str
        checked += 1
        if not target.exists():
            mismatches.append(f"MISSING:{rel_str}")
            continue
        actual_hex = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual_hex.lower() != expected_hex.lower():
            mismatches.append(f"HASH_MISMATCH:{rel_str}")

    return {
        "verified": len(mismatches) == 0 and checked > 0,
        "checked_py_files": checked,
        "mismatches": mismatches,
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Exact step-down Holm-Bonferroni adjusted p-values with monotonicity enforcement."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adj_sorted = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank_idx, orig_idx in enumerate(order):
        mult = float(m - rank_idx)
        val = min(1.0, float(p_values[int(orig_idx)]) * mult)
        running_max = max(running_max, val)
        adj_sorted[rank_idx] = running_max
    out = np.zeros(m, dtype=np.float64)
    for rank_idx, orig_idx in enumerate(order):
        out[int(orig_idx)] = adj_sorted[rank_idx]
    return [float(x) for x in out]


def paired_contrast_stats(
    vec_a: np.ndarray,
    vec_b: np.ndarray,
    alternative: str = "two-sided",
    boot_draws: int = 10_000,
    boot_seed: int = 20260401,
) -> dict[str, Any]:
    """Computes paired difference `d = vec_a - vec_b`, Wilcoxon p-value, Cohen's `dz`,
    bootstrap 95% CI, and strict win/tie/loss counts across `k` paired worlds.
    """
    diff = np.asarray(vec_a, dtype=np.float64) - np.asarray(vec_b, dtype=np.float64)
    k = int(diff.size)
    mean_d = float(np.mean(diff))
    median_d = float(np.median(diff))
    sd_d = float(np.std(diff, ddof=1)) if k > 1 else 0.0
    dz = float(mean_d / sd_d) if sd_d > 1e-12 else 0.0

    if np.allclose(diff, 0.0):
        p_val = 1.0
    else:
        res = wilcoxon(diff, alternative=alternative, zero_method="wilcox")
        p_val = float(res.pvalue)

    rng = np.random.default_rng(boot_seed)
    idx = rng.integers(0, k, size=(boot_draws, k))
    boot_means = diff[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    wins = int(np.sum(diff > 1e-9))
    losses = int(np.sum(diff < -1e-9))
    ties = k - wins - losses

    return {
        "k_worlds": k,
        "mean_diff": round(mean_d, 6),
        "sd_diff": round(sd_d, 6),
        "median_diff": round(median_d, 6),
        "ci95_low": round(float(ci_low), 6),
        "ci95_high": round(float(ci_high), 6),
        "cohen_dz": round(dz, 4),
        "wilcoxon_alternative": alternative,
        "p_raw": float(p_val),
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def paired_wilcoxon_tost(
    vec_a: np.ndarray, vec_b: np.ndarray, delta_eq: float
) -> dict[str, Any]:
    """Non-parametric paired Wilcoxon Two One-Sided Tests (TOST) within `[-delta_eq, +delta_eq]`."""
    diff = np.asarray(vec_a, dtype=np.float64) - np.asarray(vec_b, dtype=np.float64)
    # H0_low: median(diff) <= -delta_eq -> test diff - (-delta_eq) > 0
    s_lower = diff + abs(delta_eq)
    p_lower = 1.0 if np.allclose(s_lower, 0.0) else float(wilcoxon(s_lower, alternative="greater").pvalue)
    # H0_high: median(diff) >= +delta_eq -> test diff - (+delta_eq) < 0
    s_upper = diff - abs(delta_eq)
    p_upper = 1.0 if np.allclose(s_upper, 0.0) else float(wilcoxon(s_upper, alternative="less").pvalue)
    p_tost = max(p_lower, p_upper)
    return {
        "delta_eq_bound": round(abs(delta_eq), 6),
        "p_lower_gt_neg_bound": float(p_lower),
        "p_upper_lt_pos_bound": float(p_upper),
        "p_tost": float(p_tost),
        "tost_equivalent_alpha005": bool(p_tost < 0.05),
    }


def evaluate_holdout_results(
    summaries_by_arm: dict[str, dict[str, Any]],
    expected_seeds: tuple[int, ...] = HOLDOUT_WORLD_SEEDS,
    expected_generations: int = PREREGISTRATION_GENERATIONS,
    tost_delta_eq: float = PREREGISTRATION_TOST_DELTA_EQ,
) -> dict[str, Any]:
    """Runs the complete preregistered statistical protocol on the 17 Holdout arm summaries."""
    missing = [a for a in EXPERIMENTAL_ARMS_V4 if a not in summaries_by_arm]
    if missing:
        raise ValueError(f"Missing required experimental arms: {missing}")

    y: dict[str, np.ndarray] = {}
    auc: dict[str, np.ndarray] = {}
    arm_table: dict[str, dict[str, Any]] = {}

    for arm in EXPERIMENTAL_ARMS_V4:
        s = summaries_by_arm[arm]
        if int(s["num_worlds"]) != len(expected_seeds):
            raise ValueError(f"Arm {arm} world count {s['num_worlds']} != {len(expected_seeds)}")
        if int(s["generations"]) != int(expected_generations):
            raise ValueError(f"Arm {arm} generations {s['generations']} != {expected_generations}")
        if "world_seeds" in s and [int(x) for x in s["world_seeds"]] != list(expected_seeds):
            raise ValueError(f"Arm {arm} world_seeds mismatch against preregistered partition")

        arr_y = np.asarray(s["y_cg_end_per_world"], dtype=np.float64)
        arr_auc = np.asarray(s["y_cg_auc_per_world"], dtype=np.float64)
        y[arm] = arr_y
        auc[arm] = arr_auc
        arm_table[arm] = {
            "mean_y_cg_end": round(float(np.mean(arr_y)), 6),
            "sd_y_cg_end": round(float(np.std(arr_y, ddof=1)), 6),
            "median_y_cg_end": round(float(np.median(arr_y)), 6),
            "mean_y_cg_auc": round(float(np.mean(arr_auc)), 6),
            "sd_y_cg_auc": round(float(np.std(arr_auc, ddof=1)), 6),
            "mean_alive_end": round(float(np.mean(s["alive_end_per_world"])), 3),
            "extinct_worlds_end": int(s["extinct_worlds_end"]),
            "mean_active_nodes_end": float(s["mean_active_nodes_end"]),
            "mean_active_edges_end": float(s["mean_active_edges_end"]),
            "mean_modularity_z_end": float(s["mean_modularity_z_end"]),
            "mean_effective_ne": float(s["mean_effective_ne"]),
            "mean_delta_nodes_cx": float(s["mean_delta_nodes_cx"]),
            "mean_delta_edges_cx": float(s["mean_delta_edges_cx"]),
            "cap_hit_fraction_mean": float(s["cap_hit_fraction_mean"]),
            "least_loaded_kmin_end": float(s["least_loaded_kmin_end"]),
        }

    # 1. Primary Composite IUT Gatekeepers P1 and P2 (one-sided `greater` per Berger 1982 IUT)
    d_e0 = y["A02_E0_recomb"] - y["A01_E0_clonal"]
    d_e1 = y["A04_E1_recomb"] - y["A03_E1_clonal"]
    d_e2 = y["A07_E2_recomb"] - y["A06_E2_clonal"]
    d_rat = y["A09_E1_rat_recomb"] - y["A08_E1_rat_clonal"]

    c1a = paired_contrast_stats(y["A04_E1_recomb"], y["A03_E1_clonal"], alternative="greater", boot_seed=401)
    c1b = paired_contrast_stats(d_e1, d_e0, alternative="greater", boot_seed=402)
    c1c = paired_contrast_stats(y["A04_E1_recomb"], y["A05_E1_headless"], alternative="greater", boot_seed=403)
    p_iut_p1 = max(c1a["p_raw"], c1b["p_raw"], c1c["p_raw"])

    c2a = paired_contrast_stats(y["A09_E1_rat_recomb"], y["A08_E1_rat_clonal"], alternative="greater", boot_seed=404)
    c2b = paired_contrast_stats(d_rat, d_e1, alternative="greater", boot_seed=405)
    p_iut_p2 = max(c2a["p_raw"], c2b["p_raw"])

    p_holm_gates = holm_bonferroni([p_iut_p1, p_iut_p2])
    p1_sig = p_holm_gates[0] < 0.05
    p2_sig = p_holm_gates[1] < 0.05

    # Row-4 spatial hybridization composite IUT check (evaluated only if neither P1 nor P2 passes)
    c_e2_main = paired_contrast_stats(y["A07_E2_recomb"], y["A06_E2_clonal"], alternative="greater", boot_seed=406)
    c_e2_did = paired_contrast_stats(d_e2, d_e1, alternative="greater", boot_seed=407)
    p_iut_row4 = max(c_e2_main["p_raw"], c_e2_did["p_raw"])
    row4_sig = p_iut_row4 < 0.025

    # Row-5 & mandatory negative-contrast disclosure across the 3 main recombination contrasts (two-sided Holm m=3)
    neg_e1_2s = paired_contrast_stats(y["A04_E1_recomb"], y["A03_E1_clonal"], alternative="two-sided", boot_seed=408)
    neg_rat_2s = paired_contrast_stats(y["A09_E1_rat_recomb"], y["A08_E1_rat_clonal"], alternative="two-sided", boot_seed=409)
    neg_e2_2s = paired_contrast_stats(y["A07_E2_recomb"], y["A06_E2_clonal"], alternative="two-sided", boot_seed=410)
    holm_3main = holm_bonferroni([neg_e1_2s["p_raw"], neg_rat_2s["p_raw"], neg_e2_2s["p_raw"]])

    negative_flags: list[str] = []
    for label, st, ph in zip(
        ("Delta_E1 (A04-A03)", "Delta_Ratchet (A09-A08)", "Delta_E2 (A07-A06)"),
        (neg_e1_2s, neg_rat_2s, neg_e2_2s),
        holm_3main,
    ):
        st["p_holm_m3"] = ph
        if st["mean_diff"] < 0.0 and ph < 0.05:
            negative_flags.append(f"{label}: mean_diff={st['mean_diff']:+.5f}, p_Holm={ph:.4g}")

    # Descriptive paired TOST in smooth single-task control E0
    e0_2s = paired_contrast_stats(y["A02_E0_recomb"], y["A01_E0_clonal"], alternative="two-sided", boot_seed=411)
    e0_tost = paired_wilcoxon_tost(y["A02_E0_recomb"], y["A01_E0_clonal"], delta_eq=tost_delta_eq)

    # Strictly ordered 6-row Truth Table (`Row 1` -> `Row 6`, first matching row wins)
    if p1_sig and p2_sig:
        verdict_row = 1
        verdict_code = "CONFIRMED_FULL"
        verdict_text = (
            "Row 1 — Fully Confirmed: Both sympatric Fisher-Muller recombination gain (P1) and "
            "Haigh/Muller's Ratchet protection on Net Energy Y_CG (P2) are statistically significant."
        )
    elif p1_sig and (not p2_sig):
        verdict_row = 2
        verdict_code = "CONFIRMED_PARTIAL_FISHER_MULLER_ONLY"
        verdict_text = (
            "Row 2 — Partially Confirmed (Fisher-Muller Only): Sympatric combinatorial innovation (P1) "
            "is significant, whereas Ratchet Net-Energy gain (P2) is not."
        )
    elif (not p1_sig) and p2_sig:
        verdict_row = 3
        verdict_code = "CONFIRMED_PARTIAL_RATCHET_ONLY"
        verdict_text = (
            "Row 3 — Partially Confirmed (Muller's Ratchet Only): Mutational-load protection on Net Energy "
            "Y_CG (P2) is significant, whereas sympatric Fisher-Muller gain (P1) is not."
        )
    elif row4_sig:
        verdict_row = 4
        verdict_code = "CONFIRMED_RESTRICTED_SPATIAL_HYBRIDIZATION_ONLY"
        verdict_text = (
            "Row 4 — Restricted Confirmation (Spatial Hybridization Only): Neither sympatric P1 nor P2 "
            "passed, but structured 4-biome recombination in E2 significantly outperformed E1."
        )
    elif len(negative_flags) > 0:
        verdict_row = 5
        verdict_code = "REFUTED_RECOMBINATION_LOAD_DOMINATES"
        verdict_text = (
            "Row 5 — Refuted (Opposite Direction): Recombination load significantly reduced adaptation "
            "in at least one primary regime without positive gatekeeper support."
        )
    else:
        verdict_row = 6
        verdict_code = "NULL_RESULT_NOT_CONFIRMED"
        verdict_text = (
            "Row 6 — Null Result: Preregistered V4 recombination thesis is not confirmed."
        )

    # 2. Secondary Preregistered Holm-Bonferroni Hypothesis Families (two-sided, alpha = 0.05)
    # Family H3a (Operator decomposition, m = 2)
    h3a_align = paired_contrast_stats(y["A07_E2_recomb"], y["A10_E2_unaligned"], alternative="two-sided", boot_seed=501)
    h3a_disc = paired_contrast_stats(y["A07_E2_recomb"], y["A11_E2_blend"], alternative="two-sided", boot_seed=502)
    for st, ph in zip((h3a_align, h3a_disc), holm_bonferroni([h3a_align["p_raw"], h3a_disc["p_raw"]])):
        st["p_holm"] = ph
        st["significant_alpha005"] = bool(ph < 0.05)

    # Family H3b (Anisogamy & observable mate choice, m = 2)
    h3b_choice = paired_contrast_stats(y["A14_E2_mate_1x"], y["A12_E2_aniso_rnd"], alternative="two-sided", boot_seed=503)
    h3b_recomb = paired_contrast_stats(y["A14_E2_mate_1x"], y["A13_E2_mate_nosex"], alternative="two-sided", boot_seed=504)
    for st, ph in zip((h3b_choice, h3b_recomb), holm_bonferroni([h3b_choice["p_raw"], h3b_recomb["p_raw"]])):
        st["p_holm"] = ph
        st["significant_alpha005"] = bool(ph < 0.05)

    # Single Test H3c (Twofold demographic cost of males, m = 1)
    h3c_2xcost = paired_contrast_stats(y["A15_E2_mate_2x"], y["A06_E2_clonal"], alternative="two-sided", boot_seed=505)
    h3c_2xcost["p_holm"] = h3c_2xcost["p_raw"]
    h3c_2xcost["significant_alpha005"] = bool(h3c_2xcost["p_raw"] < 0.05)

    # Family H4 (Local 3-factor Hebbian Baldwin assimilation on innate Y_CG, m = 3)
    h4_clonal = paired_contrast_stats(y["A16_E2_hebb_clonal"], y["A06_E2_clonal"], alternative="two-sided", boot_seed=506)
    h4_sexual = paired_contrast_stats(y["A17_E2_hebb_recomb"], y["A07_E2_recomb"], alternative="two-sided", boot_seed=507)
    h4_inter = paired_contrast_stats(
        y["A17_E2_hebb_recomb"] - y["A07_E2_recomb"],
        y["A16_E2_hebb_clonal"] - y["A06_E2_clonal"],
        alternative="two-sided",
        boot_seed=508,
    )
    for st, ph in zip(
        (h4_clonal, h4_sexual, h4_inter),
        holm_bonferroni([h4_clonal["p_raw"], h4_sexual["p_raw"], h4_inter["p_raw"]]),
    ):
        st["p_holm"] = ph
        st["significant_alpha005"] = bool(ph < 0.05)

    # Secondary AUC consistency check on the two main effects
    auc_e1 = paired_contrast_stats(auc["A04_E1_recomb"], auc["A03_E1_clonal"], alternative="two-sided", boot_seed=601)
    auc_rat = paired_contrast_stats(auc["A09_E1_rat_recomb"], auc["A08_E1_rat_clonal"], alternative="two-sided", boot_seed=602)

    return {
        "protocol_version": "Chiasma_V4.3_Preregistered",
        "k_holdout_worlds": len(expected_seeds),
        "g_end": expected_generations,
        "truth_table_verdict": {
            "row": verdict_row,
            "code": verdict_code,
            "summary": verdict_text,
            "mandatory_negative_contrast_disclosures": negative_flags,
        },
        "primary_gatekeepers": {
            "P1_sympatric_fisher_muller": {
                "p_iut_raw": p_iut_p1,
                "p_holm_gate": p_holm_gates[0],
                "passed_alpha005": bool(p1_sig),
                "subcontrasts": {
                    "A04_gt_A03": c1a,
                    "DiD_E1_minus_E0_gt_0": c1b,
                    "A04_gt_A05_HeadlessChicken": c1c,
                },
            },
            "P2_mullers_ratchet_net_energy": {
                "p_iut_raw": p_iut_p2,
                "p_holm_gate": p_holm_gates[1],
                "passed_alpha005": bool(p2_sig),
                "subcontrasts": {
                    "A09_gt_A08": c2a,
                    "DiD_Ratchet_minus_E1_gt_0": c2b,
                },
            },
            "Row4_spatial_hybridization_E2": {
                "p_iut_raw": p_iut_row4,
                "passed_alpha0025": bool(row4_sig),
                "subcontrasts": {
                    "A07_gt_A06": c_e2_main,
                    "DiD_E2_minus_E1_gt_0": c_e2_did,
                },
            },
            "two_sided_main_contrasts_holm_m3": {
                "Delta_E1_A04_vs_A03": neg_e1_2s,
                "Delta_Ratchet_A09_vs_A08": neg_rat_2s,
                "Delta_E2_A07_vs_A06": neg_e2_2s,
            },
        },
        "e0_smooth_control_diagnostics": {
            "two_sided_A02_vs_A01": e0_2s,
            "descriptive_tost": e0_tost,
        },
        "secondary_families": {
            "H3a_operator_decomposition_m2": {
                "functional_alignment_A07_vs_A10": h3a_align,
                "discrete_subgraph_vs_blend_A07_vs_A11": h3a_disc,
            },
            "H3b_anisogamy_and_mate_choice_m2": {
                "mate_choice_vs_random_A14_vs_A12": h3b_choice,
                "recombination_under_choice_A14_vs_A13": h3b_recomb,
            },
            "H3c_twofold_cost_of_males_m1": {
                "mate_2x_cost_vs_clonal_A15_vs_A06": h3c_2xcost,
            },
            "H4_hebbian_baldwin_assimilation_m3": {
                "clonal_hebb_vs_nohebb_A16_vs_A06": h4_clonal,
                "sexual_hebb_vs_nohebb_A17_vs_A07": h4_sexual,
                "baldwin_sex_interaction": h4_inter,
            },
            "secondary_auc_checks": {
                "AUC_E1_A04_vs_A03": auc_e1,
                "AUC_Ratchet_A09_vs_A08": auc_rat,
            },
        },
        "arm_summary_table": arm_table,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "holdout_v4",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "SHA256SUMS.txt",
    )
    args = parser.parse_args()

    v4_root = Path(__file__).resolve().parents[1]
    integrity = verify_sha256_manifest(v4_root, args.manifest)

    summaries: dict[str, dict[str, Any]] = {}
    for arm in EXPERIMENTAL_ARMS_V4:
        p = args.results_dir / f"{arm}.summary.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing Holdout summary file: {p}")
        summaries[arm] = json.loads(p.read_text(encoding="utf-8"))

    report = evaluate_holdout_results(summaries)
    report["code_sha256_integrity"] = integrity

    out_file = args.results_dir / "preregistered_truth_table_verdict.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== Project Chiasma (V4) Preregistered Truth-Table Evaluation ===")
    print(f"Code SHA-256 Integrity: {integrity}")
    print(f"VERDICT (Row {report['truth_table_verdict']['row']}): {report['truth_table_verdict']['summary']}")
    print(
        f"  P1 (Fisher-Muller) : p_IUT={report['primary_gatekeepers']['P1_sympatric_fisher_muller']['p_iut_raw']:.4g}, "
        f"p_Holm={report['primary_gatekeepers']['P1_sympatric_fisher_muller']['p_holm_gate']:.4g}"
    )
    print(
        f"  P2 (Ratchet Y_CG)  : p_IUT={report['primary_gatekeepers']['P2_mullers_ratchet_net_energy']['p_iut_raw']:.4g}, "
        f"p_Holm={report['primary_gatekeepers']['P2_mullers_ratchet_net_energy']['p_holm_gate']:.4g}"
    )
    if report["truth_table_verdict"]["mandatory_negative_contrast_disclosures"]:
        print(f"  Negative Disclosures: {report['truth_table_verdict']['mandatory_negative_contrast_disclosures']}")
    print(f"Saved definitive audit report to {out_file}")


if __name__ == "__main__":
    main()
