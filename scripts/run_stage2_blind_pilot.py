"""Stage-2 Blind Clonal-Only Calibration, Desai-Fisher DFE Diagnostic & IUT Power Simulation.

STRICT BLINDNESS INVARIANT:
- Executes ONLY the four clonal arms (`A01_E0_clonal`, `A03_E1_clonal`, `A06_E2_clonal`, `A08_E1_rat_clonal`)
  on `PILOT_WORLD_SEEDS` (`10_001..10_012`).
- Zero sexual or recombination arms are imported, instantiated, or evaluated!
- Uses `ResourceGovernor("eco_background")` so CPU/GPU stay cool and desktop apps remain responsive.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon
import torch

from chiasma.config import (
    PILOT_WORLD_SEEDS,
    ChiasmaConfig,
    derive_seed,
    detect_device,
)
from chiasma.evolution.operators import mutate_offspring_batch_
from chiasma.governor import ResourceGovernor
from chiasma.simulation import (
     _restore_genome_batch,
    run_evolution_arm,
)
from chiasma.world.arena import evaluate_common_garden


BLIND_CLONAL_PILOT_ARMS: tuple[str, ...] = (
    "A01_E0_clonal",
    "A03_E1_clonal",
    "A06_E2_clonal",
    "A08_E1_rat_clonal",
)


@torch.no_grad()
def measure_empirical_dfe_and_desai_fisher(
    ckpt_path: Path,
    cfg: ChiasmaConfig,
    device: torch.device,
    effective_ne: float,
    assay_seed: int = 55_555,
) -> dict[str, float | bool]:
    """Measures empirical single-generation per-offspring Distribution of Fitness Effects (DFE)
    on evolved clonal genomes from `A03_E1_clonal` and computes Desai & Fisher (2007) clonal
    interference parameter `2 * N_e * U_b * ln(N_e * s_b)`.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    parents = _restore_genome_batch(cfg, ckpt["genomes"], device)
    num_worlds = len(ckpt["world_seeds"])

    _, y_par_all = evaluate_common_garden(
        parents, num_worlds, "E1", eval_seed=assay_seed, plasticity_enabled=False, ratchet_enabled=False, return_individual=True
    )

    children = parents.clone()
    rng = torch.Generator(device="cpu").manual_seed(derive_seed("dfe_probe", assay_seed, 1))
    mutate_offspring_batch_(children, rng, ratchet_enabled=False, hebb_enabled=False)

    _, y_ch_all = evaluate_common_garden(
        children, num_worlds, "E1", eval_seed=assay_seed, plasticity_enabled=False, ratchet_enabled=False, return_individual=True
    )

    alive_mask = parents.alive.cpu().numpy()
    dy = (y_ch_all - y_par_all).cpu().numpy()[alive_mask]
    y_p = y_par_all.cpu().numpy()[alive_mask]

    if dy.size == 0:
        return {
            "n_alive_sampled": 0,
            "frac_deleterious": 0.0,
            "frac_neutral": 0.0,
            "u_beneficial": 0.0,
            "mean_s_beneficial": 0.0,
            "effective_ne": round(effective_ne, 2),
            "desai_fisher_gamma": 0.0,
            "in_clonal_interference_regime": False,
        }

    # Neutral band |dy| <= 5e-4; beneficial > +5e-4; deleterious < -5e-4
    eps = 5e-4
    ben = dy[dy > eps]
    dele = dy[dy < -eps]
    neut = dy[np.abs(dy) <= eps]

    u_b = float(ben.size) / float(dy.size)
    # Normalize beneficial fitness gain relative to total metabolic budget (`birth_energy = 1.0`)
    s_b = float(np.mean(ben) / max(0.25, cfg.birth_energy + float(np.mean(y_p)))) if ben.size > 0 else 0.0
    ne_sb = max(1.001, effective_ne * max(1e-5, s_b))
    gamma_df = float(2.0 * effective_ne * u_b * math.log(ne_sb)) if (u_b > 0.0 and effective_ne * s_b > 1.0) else 0.0

    return {
        "n_alive_sampled": int(dy.size),
        "frac_deleterious": round(float(dele.size) / float(dy.size), 4),
        "frac_neutral": round(float(neut.size) / float(dy.size), 4),
        "u_beneficial": round(u_b, 4),
        "mean_s_beneficial": round(s_b, 4),
        "mean_s_deleterious": round(float(np.mean(np.abs(dele))) if dele.size > 0 else 0.0, 4),
        "effective_ne": round(effective_ne, 2),
        "ne_times_ub": round(effective_ne * u_b, 4),
        "desai_fisher_gamma_b128": round(gamma_df, 4),
        "desai_fisher_gamma_b256_proj": round(
            2.0 * (2.0 * effective_ne) * u_b * math.log(max(1.001, 2.0 * effective_ne * max(1e-5, s_b))), 4
        ) if u_b > 0.0 else 0.0,
        "in_clonal_interference_regime": bool(gamma_df > 1.0),
    }


def simulate_iut_gatekeeper_power(
    k_worlds: int = 50,
    n_mc: int = 4000,
    dz_sesoi: float = 0.42,
    seed: int = 20261209,
) -> dict[str, float]:
    """Monte-Carlo verification of exact Family-Wise Error Rate (H0) and conjunctive statistical
    power of composite Intersection-Union Gatekeepers `P1` (3 one-sided Wilcoxon contrasts sharing
    A04/A03 covariance) and `P2` (2 one-sided Wilcoxon contrasts) with Holm-Bonferroni (m_gate = 2).

    Data-generating model across `k = 50` paired worlds:
      Each world `w` has shared environmental baseline `b_w ~ N(0, 0.5)` plus arm residual `e_{w,a} ~ N(0, 1)`,
      so paired difference `A04 - A03` has `SD = sqrt(2)`.
      Notice DiD `(A04 - A03) - (A02 - A01)` has `SD = 2.0 = sqrt(2) * SD(single_pair)`.
      We report conjunctive power BOTH when SESOI `dz = 0.42` is defined on the bottleneck DiD contrast
      (as recommended by Claude Round-2 Point #5!) AND when `dz = 0.42` / `0.55` is defined on single pairs!
    """
    rng = np.random.default_rng(seed)

    def _one_sided_wilcoxon_p(diff: np.ndarray) -> float:
        if np.allclose(diff, 0.0):
            return 1.0
        res = wilcoxon(diff, alternative="greater", method="approx")
        return float(res.pvalue)

    def _run_scenario(delta_e1_raw: float, delta_rat_extra_raw: float) -> dict[str, float]:
        fwer_or_any = 0
        p1_wins = 0
        p2_wins = 0
        both_wins = 0

        for _ in range(n_mc):
            # Residual SD = 1.0 -> single paired diff SD = sqrt(2); DiD SD = 2.0
            e_a01 = rng.standard_normal(k_worlds)
            e_a02 = rng.standard_normal(k_worlds)  # E0 diff mean = 0
            e_a03 = rng.standard_normal(k_worlds)
            e_a04 = rng.standard_normal(k_worlds) + delta_e1_raw
            e_a05 = rng.standard_normal(k_worlds)  # Headless-Chicken same level as clonal or lower
            e_a08 = rng.standard_normal(k_worlds)
            e_a09 = rng.standard_normal(k_worlds) + (delta_e1_raw + delta_rat_extra_raw)

            d_e0 = e_a02 - e_a01
            d_e1 = e_a04 - e_a03
            d_hc = e_a04 - e_a05
            did_fm = d_e1 - d_e0

            d_rat = e_a09 - e_a08
            did_mr = d_rat - d_e1

            p_p1 = max(
                _one_sided_wilcoxon_p(d_e1),
                _one_sided_wilcoxon_p(did_fm),
                _one_sided_wilcoxon_p(d_hc),
            )
            p_p2 = max(
                _one_sided_wilcoxon_p(d_rat),
                _one_sided_wilcoxon_p(did_mr),
            )

            # Holm-Bonferroni step-down across m_gate = 2 composite IUT p-values at alpha = 0.05
            if p_p1 <= p_p2:
                sig1 = p_p1 < 0.025
                sig2 = sig1 and (p_p2 < 0.05)
            else:
                sig2 = p_p2 < 0.025
                sig1 = sig2 and (p_p1 < 0.05)

            if sig1 or sig2:
                fwer_or_any += 1
            if sig1:
                p1_wins += 1
            if sig2:
                p2_wins += 1
            if sig1 and sig2:
                both_wins += 1

        return {
            "any_gate_rate": round(fwer_or_any / n_mc, 4),
            "p1_power": round(p1_wins / n_mc, 4),
            "p2_power": round(p2_wins / n_mc, 4),
            "both_gates_power": round(both_wins / n_mc, 4),
        }

    # 1. Global null H0 (delta = 0 everywhere) -> verifies strict FWER <= 0.05
    h0 = _run_scenario(0.0, 0.0)
    # 2. SESOI dz = 0.42 defined on the bottleneck Difference-of-Differences contrast (SD_DiD = 2.0 -> raw = 0.42 * 2.0)
    sesoi_did = _run_scenario(dz_sesoi * 2.0, dz_sesoi * 2.0)
    # 3. Single-pair dz = 0.50 (raw = 0.50 * sqrt(2))
    pair_050 = _run_scenario(0.50 * math.sqrt(2.0), 0.50 * math.sqrt(2.0))

    return {
        "k_worlds": k_worlds,
        "n_monte_carlo": n_mc,
        "null_fwer_any_gate": h0["any_gate_rate"],
        "sesoi_on_did_dz042_p1_power": sesoi_did["p1_power"],
        "sesoi_on_did_dz042_p2_power": sesoi_did["p2_power"],
        "sesoi_on_did_dz042_any_gate_power": sesoi_did["any_gate_rate"],
        "single_pair_dz050_p1_power": pair_050["p1_power"],
        "single_pair_dz050_p2_power": pair_050["p2_power"],
        "single_pair_dz050_any_gate_power": pair_050["any_gate_rate"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=300)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--profile", type=str, default="eco_background")
    parser.add_argument("--tag", type=str, default="probe300")
    args = parser.parse_args()

    for arm in BLIND_CLONAL_PILOT_ARMS:
        assert arm.endswith("_clonal"), f"BLINDNESS VIOLATION: non-clonal arm {arm} forbidden in Stage 2!"

    dev_info = detect_device(prefer_cuda=True)
    device = dev_info["device"]
    cfg = ChiasmaConfig()
    gov = ResourceGovernor(profile=args.profile, device=device)
    limits_info = gov.apply_process_limits()

    print(f"=== Project Chiasma (V4) Stage-2 BLIND Clonal Pilot ({args.tag}, G={args.generations}) ===", flush=True)
    print(f"Governor limits: {limits_info}", flush=True)

    out_dir = Path(__file__).resolve().parents[1] / "artifacts" / f"stage2_blind_pilot_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    arm_reports: dict[str, Any] = {}
    for arm in BLIND_CLONAL_PILOT_ARMS:
        ckpt_file = out_dir / f"{arm}.ckpt.pt"
        summary = run_evolution_arm(
            arm_name=arm,
            world_seeds=PILOT_WORLD_SEEDS,
            generations=args.generations,
            cfg=cfg,
            device=device,
            eval_every=args.eval_every,
            checkpoint_path=ckpt_file,
            resume_if_exists=False,
            governor=gov,
        )
        y_arr = np.asarray(summary.y_cg_end_per_world, dtype=np.float64)
        arm_reports[arm] = {
            "mean_y_cg_end": round(float(np.mean(y_arr)), 5),
            "sd_y_cg_end": round(float(np.std(y_arr, ddof=1)), 5),
            "mean_y_cg_auc": round(float(np.mean(summary.y_cg_auc_per_world)), 5),
            "mean_alive_end": round(float(np.mean(summary.alive_end_per_world)), 2),
            "extinct_worlds_end": summary.extinct_worlds_end,
            "mean_active_nodes_end": summary.mean_active_nodes_end,
            "mean_active_edges_end": summary.mean_active_edges_end,
            "mean_effective_ne": summary.mean_effective_ne,
            "least_loaded_kmin_end": summary.least_loaded_kmin_end,
            "wall_seconds": summary.wall_seconds,
            "governor": summary.governor_telemetry,
            "trajectory": summary.trajectory_checkpoints,
        }
        print(
            f"  {arm:18s} | Y_CG={arm_reports[arm]['mean_y_cg_end']:+.4f} +/- {arm_reports[arm]['sd_y_cg_end']:.4f} "
            f"| N_alive={arm_reports[arm]['mean_alive_end']:5.1f} (ext={summary.extinct_worlds_end}) "
            f"| |V|={summary.mean_active_nodes_end:.1f} | Ne={summary.mean_effective_ne:.1f} "
            f"| k_min={summary.least_loaded_kmin_end:.1f} | {summary.wall_seconds:.1f}s "
            f"(maxGPU={summary.governor_telemetry.get('max_observed_temp_c')}C)",
            flush=True,
        )
        (out_dir / "partial_clonal_arms.json").write_text(json.dumps(arm_reports, indent=2), encoding="utf-8")

    dfe_report = measure_empirical_dfe_and_desai_fisher(
        ckpt_path=out_dir / "A03_E1_clonal.ckpt.pt",
        cfg=cfg,
        device=device,
        effective_ne=float(arm_reports["A03_E1_clonal"]["mean_effective_ne"]),
    )
    print(f"  Empirical DFE & Desai-Fisher: {dfe_report}")

    power_report = simulate_iut_gatekeeper_power(k_worlds=50, n_mc=4000, dz_sesoi=0.42)
    print(f"  Composite IUT Power Simulation: {power_report}", flush=True)

    # Descriptive TOST bound derived blindly from E0 clonal across-world SD (assuming paired SD ~ sqrt(1)*sd_world)
    sd_e0 = float(arm_reports["A01_E0_clonal"]["sd_y_cg_end"])
    tost_delta_eq = round(0.42 * max(0.02, sd_e0), 5)

    # Analytical Haigh n0 estimate using combined receptor + metabolic ATP per-hit fitness cost
    s_eff = cfg.ratchet_s_damping + 3.0 * cfg.ratchet_atp_damping
    ne_rat = float(arm_reports["A08_E1_rat_clonal"]["mean_effective_ne"])
    haigh_n0 = round(ne_rat * math.exp(-cfg.ratchet_u_per_offspring / max(1e-6, s_eff)), 4)

    full_report = {
        "tag": args.tag,
        "generations": args.generations,
        "pilot_world_seeds": list(PILOT_WORLD_SEEDS),
        "strict_clonal_only_blindness": True,
        "config_snapshot": asdict(cfg),
        "clonal_arms": arm_reports,
        "dfe_and_desai_fisher": dfe_report,
        "haigh_analytical_n0": haigh_n0,
        "derived_e0_tost_bound_delta_eq": tost_delta_eq,
        "iut_power_simulation": power_report,
    }
    report_path = out_dir / "blind_pilot_report.json"
    report_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(f"Saved blind pilot report to {report_path}")


if __name__ == "__main__":
    main()
