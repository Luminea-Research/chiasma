"""RTX 3050 Ti CUDA Wall-Clock Throughput & Peak VRAM Benchmark for Project Chiasma (V4).

Measures:
1. Per-stage latency breakdown (`arena_rollout_ms`, `reproduction_ms`, `common_garden_ms`)
   at full holdout scale `W = 50` worlds x `B = 128` organisms (`N = 6,400` concurrent brains)
   using `VALIDATION_SEEDS` (`50_001..50_050` — zero Holdout seeds touched!).
2. Peak CUDA VRAM allocation (`torch.cuda.max_memory_allocated()`) vs. the 4,096 MB hardware ceiling.
3. Exact projected wall-clock runtime for the full 17-arm x 50-world x 3,000-generation study.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import torch

from chiasma.config import VALIDATION_SEEDS, ChiasmaConfig, derive_seed, detect_device
from chiasma.evolution.operators import reproduce_worlds_generation
from chiasma.simulation import create_world_aligned_founders
from chiasma.world.arena import (
    build_functional_probe_sequence,
    env_kind_from_arm,
    evaluate_common_garden,
    rollout_worlds_generation,
)


def benchmark_arm_stages(
    arm_name: str,
    world_seeds: tuple[int, ...],
    warmup_gens: int,
    timed_gens: int,
    cfg: ChiasmaConfig,
    device: torch.device,
) -> dict[str, float]:
    w_count = len(world_seeds)
    env_kind = env_kind_from_arm(arm_name)
    is_hebb = "_hebb_" in arm_name
    is_ratchet = "_rat_" in arm_name

    genomes = create_world_aligned_founders(cfg, world_seeds, arm_name, device)
    probe_seq = build_functional_probe_sequence(cfg, device)

    # Slightly grow active hidden nodes to mimic mid-evolution topology size (~12-16 active nodes)
    rng_init = torch.Generator(device="cpu").manual_seed(101)
    genomes.node_mask[:, :14] = 1.0
    genomes.m_in[:, :, :14] = (torch.rand((genomes.batch_size, cfg.obs_dim, 14), generator=rng_init) < 0.35).to(torch.float32).to(device)
    genomes.m_hh[:, :14, :14] = (torch.rand((genomes.batch_size, 14, 14), generator=rng_init) < 0.30).to(torch.float32).to(device)
    genomes.m_out[:, :14, :] = (torch.rand((genomes.batch_size, 14, cfg.act_dim), generator=rng_init) < 0.50).to(torch.float32).to(device)
    genomes.enforce_mask_consistency_()

    for g in range(1, warmup_gens + 1):
        ro = rollout_worlds_generation(genomes, world_seeds, g, env_kind, is_hebb, is_ratchet)
        rr = torch.Generator(device="cpu").manual_seed(derive_seed(f"bm_{arm_name}", world_seeds[0], g))
        genomes, _ = reproduce_worlds_generation(genomes, ro.end_energies, ro.behav_profiles, w_count, arm_name, probe_seq, rr)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    rollout_sec = 0.0
    repro_sec = 0.0

    for g in range(warmup_gens + 1, warmup_gens + timed_gens + 1):
        t0 = time.perf_counter()
        ro = rollout_worlds_generation(genomes, world_seeds, g, env_kind, is_hebb, is_ratchet)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t1 = time.perf_counter()

        rr = torch.Generator(device="cpu").manual_seed(derive_seed(f"bm_{arm_name}", world_seeds[0], g))
        genomes, _ = reproduce_worlds_generation(genomes, ro.end_energies, ro.behav_profiles, w_count, arm_name, probe_seq, rr)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t2 = time.perf_counter()

        rollout_sec += (t1 - t0)
        repro_sec += (t2 - t1)

    t_cg0 = time.perf_counter()
    _ = evaluate_common_garden(genomes, w_count, env_kind, eval_seed=50_999, plasticity_enabled=False, ratchet_enabled=is_ratchet)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    cg_sec = time.perf_counter() - t_cg0

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
    )

    rollout_ms = (rollout_sec * 1000.0) / timed_gens
    repro_ms = (repro_sec * 1000.0) / timed_gens
    cg_ms = cg_sec * 1000.0
    # Amortized total ms/gen with Common-Garden evaluation every 100 generations
    total_amortized_ms = rollout_ms + repro_ms + (cg_ms / 100.0)

    return {
        "rollout_ms_per_gen": round(rollout_ms, 2),
        "repro_ms_per_gen": round(repro_ms, 2),
        "common_garden_eval_ms": round(cg_ms, 2),
        "amortized_total_ms_per_gen": round(total_amortized_ms, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "est_minutes_for_3000_gens": round((total_amortized_ms * 3000.0) / 60_000.0, 2),
    }


def main() -> None:
    dev_info = detect_device(prefer_cuda=True)
    device = dev_info["device"]
    cfg = ChiasmaConfig()
    seeds_50 = VALIDATION_SEEDS[:50]  # Full W = 50 worlds x B = 128 = 6,400 organisms!

    print(f"=== Project Chiasma (V4) Stage-1 GPU Benchmark ===")
    print(f"Device: {dev_info['name']} ({dev_info['backend']}, VRAM={dev_info['total_vram_mb']} MB)")
    print(f"Scale : W={len(seeds_50)} worlds x B={cfg.max_pop_per_world} = {len(seeds_50)*cfg.max_pop_per_world} concurrent genomes (N_hid_max={cfg.max_hidden})")

    representative_arms = [
        ("A03_E1_clonal", 6),         # Represents 6 non-crossover arms (A01, A03, A06, A08, A13, A16-repro)
        ("A07_E2_recomb", 9),         # Represents 9 Fiedler/blend/unaligned crossover arms
        ("A17_E2_hebb_recomb", 2),    # Represents 2 Hebbian plastic arms (A16-rollout/A17)
    ]

    results: dict[str, dict[str, float]] = {}
    est_study_minutes_3000 = 0.0
    max_vram = 0.0

    for arm, weight_count in representative_arms:
        res = benchmark_arm_stages(
            arm_name=arm,
            world_seeds=seeds_50,
            warmup_gens=2,
            timed_gens=8,
            cfg=cfg,
            device=device,
        )
        results[arm] = res
        est_study_minutes_3000 += weight_count * res["est_minutes_for_3000_gens"]
        max_vram = max(max_vram, res["peak_vram_mb"])
        print(f"  {arm:20s} -> {res}")

    summary = {
        "hardware": dev_info["name"],
        "total_vram_mb": dev_info["total_vram_mb"],
        "peak_allocated_vram_mb": round(max_vram, 2),
        "worlds_per_arm": len(seeds_50),
        "max_pop_per_world": cfg.max_pop_per_world,
        "arms_benchmarked": results,
        "projected_17_arms_3000_gens_minutes": round(est_study_minutes_3000, 1),
        "projected_17_arms_3000_gens_hours": round(est_study_minutes_3000 / 60.0, 2),
        "projected_17_arms_4000_gens_hours": round((est_study_minutes_3000 * (4000.0 / 3000.0)) / 60.0, 2),
    }

    out_path = Path(__file__).resolve().parents[1] / "artifacts" / "stage1_cuda_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nProjected full 17-arm x 50-world x 3,000-gen wall-clock: {summary['projected_17_arms_3000_gens_hours']:.2f} hours (peak VRAM: {max_vram:.1f} MB)")
    print(f"Saved benchmark report to {out_path}")


if __name__ == "__main__":
    main()
