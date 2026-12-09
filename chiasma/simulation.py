"""End-to-end evolutionary trajectory runner, checkpointing, and summary metrics for Project Chiasma (V4)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from .config import (
    EXPERIMENTAL_ARMS_V4,
    ChiasmaConfig,
    assert_seed_allowed,
    derive_seed,
)
from .evolution.operators import (
    compute_graph_modularity_zscore,
    reproduce_worlds_generation,
)
from .governor import ResourceGovernor
from .neural.topology_net import GenomeBatch
from .world.arena import (
    build_functional_probe_sequence,
    env_kind_from_arm,
    evaluate_common_garden,
    rollout_worlds_generation,
)


@dataclass
class ArmRunSummary:
    arm_name: str
    env_kind: str
    num_worlds: int
    generations: int
    wall_seconds: float
    ms_per_generation: float
    y_cg_end_per_world: list[float]          # Primary endpoint Y_CG(G_end) per world
    y_cg_auc_per_world: list[float]          # Secondary endpoint: normalized trapezoidal AUC of Y_CG(g)
    alive_end_per_world: list[int]           # Final population size N_w(G_end) in [0, 128]
    extinct_worlds_end: int
    mean_active_nodes_end: float
    mean_active_edges_end: float
    mean_modularity_z_end: float             # Maslov-Sneppen null-normalized Newman Q z-score
    mean_effective_ne: float
    mean_delta_nodes_cx: float
    mean_delta_edges_cx: float
    cap_hit_fraction_mean: float
    least_loaded_kmin_end: float
    trajectory_checkpoints: list[dict[str, Any]]
    governor_telemetry: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _serialize_genome_batch_cpu(g: GenomeBatch) -> dict[str, torch.Tensor]:
    # Store binary structural masks as compact uint8/bool on disk (cuts checkpoint size & disk I/O by ~55%)
    return {
        "node_mask": (g.node_mask > 0.5).detach().cpu(),
        "m_in": (g.m_in > 0.5).detach().cpu(),
        "m_hh": (g.m_hh > 0.5).detach().cpu(),
        "m_out": (g.m_out > 0.5).detach().cpu(),
        "w_in": g.w_in.detach().cpu(),
        "w_hh": g.w_hh.detach().cpu(),
        "w_out": g.w_out.detach().cpu(),
        "b_hid": g.b_hid.detach().cpu(),
        "b_out": g.b_out.detach().cpu(),
        "eta_in": g.eta_in.detach().cpu(),
        "eta_hh": g.eta_hh.detach().cpu(),
        "eta_out": g.eta_out.detach().cpu(),
        "d_hid": g.d_hid.detach().cpu(),
        "d_loci": g.d_loci.detach().cpu(),
        "alive": g.alive.detach().cpu(),
        "sex": g.sex.detach().cpu(),
        "region": g.region.detach().cpu(),
        "ancestry_sig": g.ancestry_sig.detach().cpu(),
    }


def _restore_genome_batch(cfg: ChiasmaConfig, state: dict[str, torch.Tensor], device: torch.device) -> GenomeBatch:
    return GenomeBatch(
        cfg=cfg,
        node_mask=state["node_mask"].to(dtype=torch.float32, device=device),
        m_in=state["m_in"].to(dtype=torch.float32, device=device),
        m_hh=state["m_hh"].to(dtype=torch.float32, device=device),
        m_out=state["m_out"].to(dtype=torch.float32, device=device),
        w_in=state["w_in"].to(device),
        w_hh=state["w_hh"].to(device),
        w_out=state["w_out"].to(device),
        b_hid=state["b_hid"].to(device),
        b_out=state["b_out"].to(device),
        eta_in=state["eta_in"].to(device),
        eta_hh=state["eta_hh"].to(device),
        eta_out=state["eta_out"].to(device),
        d_hid=state["d_hid"].to(device),
        d_loci=state["d_loci"].to(device),
        alive=state["alive"].to(device),
        sex=state["sex"].to(device),
        region=state["region"].to(device),
        ancestry_sig=state["ancestry_sig"].to(device),
    )


def create_world_aligned_founders(
    cfg: ChiasmaConfig,
    world_seeds: tuple[int, ...] | list[int],
    arm_name: str,
    device: torch.device,
) -> GenomeBatch:
    """Creates `W * B` founders seeded strictly per `world_seed` so paired arms share bit-identical
    initial neural topologies/weights at `G = 0` regardless of batch chunking.
    """
    is_anisogamous = any(tag in arm_name for tag in ("_aniso_", "_mate_"))
    is_hebb = "_hebb_" in arm_name
    batches: list[GenomeBatch] = []
    for ws in world_seeds:
        assert_seed_allowed(int(ws))
        f_seed = derive_seed("founder_world", int(ws), 0)
        gb_w = GenomeBatch.create_founders(
            cfg=cfg,
            batch_size=cfg.max_pop_per_world,
            seed=f_seed,
            device=device,
            anisogamous=is_anisogamous,
            hebb_enabled=is_hebb,
        )
        batches.append(gb_w)

    return GenomeBatch(
        cfg=cfg,
        node_mask=torch.cat([b.node_mask for b in batches], dim=0),
        m_in=torch.cat([b.m_in for b in batches], dim=0),
        m_hh=torch.cat([b.m_hh for b in batches], dim=0),
        m_out=torch.cat([b.m_out for b in batches], dim=0),
        w_in=torch.cat([b.w_in for b in batches], dim=0),
        w_hh=torch.cat([b.w_hh for b in batches], dim=0),
        w_out=torch.cat([b.w_out for b in batches], dim=0),
        b_hid=torch.cat([b.b_hid for b in batches], dim=0),
        b_out=torch.cat([b.b_out for b in batches], dim=0),
        eta_in=torch.cat([b.eta_in for b in batches], dim=0),
        eta_hh=torch.cat([b.eta_hh for b in batches], dim=0),
        eta_out=torch.cat([b.eta_out for b in batches], dim=0),
        d_hid=torch.cat([b.d_hid for b in batches], dim=0),
        d_loci=torch.cat([b.d_loci for b in batches], dim=0),
        alive=torch.cat([b.alive for b in batches], dim=0),
        sex=torch.cat([b.sex for b in batches], dim=0),
        region=torch.cat([b.region for b in batches], dim=0),
        ancestry_sig=torch.cat([b.ancestry_sig for b in batches], dim=0),
    )


@torch.no_grad()
def run_evolution_arm(
    arm_name: str,
    world_seeds: tuple[int, ...] | list[int],
    generations: int,
    cfg: ChiasmaConfig | None = None,
    device: torch.device | None = None,
    eval_every: int = 100,
    checkpoint_path: Path | None = None,
    resume_if_exists: bool = True,
    governor: ResourceGovernor | str | None = "eco_background",
) -> ArmRunSummary:
    """Runs an experimental arm across `W = len(world_seeds)` independent worlds for `generations`
    with hardware thermal/responsiveness protection and atomic crash-proof resume checkpoints.
    """
    if arm_name not in EXPERIMENTAL_ARMS_V4:
        raise ValueError(f"Unknown V4 arm {arm_name!r}; expected one of {EXPERIMENTAL_ARMS_V4}")

    cfg = cfg or ChiasmaConfig()
    if device is None:
        device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")

    for ws in world_seeds:
        assert_seed_allowed(int(ws))

    if isinstance(governor, str):
        gov: ResourceGovernor | None = ResourceGovernor(profile=governor, device=device)
        gov.apply_process_limits()
    elif isinstance(governor, ResourceGovernor):
        gov = governor
        gov.apply_process_limits()
    else:
        gov = None

    w_count = len(world_seeds)
    b_max = cfg.max_pop_per_world
    env_kind = env_kind_from_arm(arm_name)
    is_hebb = "_hebb_" in arm_name
    is_ratchet = "_rat_" in arm_name

    probe_seq = build_functional_probe_sequence(cfg, device)

    start_gen = 1
    elapsed_prior = 0.0
    if checkpoint_path is not None and resume_if_exists and checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if ckpt.get("arm_name") != arm_name or list(ckpt.get("world_seeds", [])) != [int(x) for x in world_seeds]:
            raise ValueError(f"Checkpoint mismatch at {checkpoint_path} for arm {arm_name}")
        genomes = _restore_genome_batch(cfg, ckpt["genomes"], device)
        start_gen = int(ckpt["generation"]) + 1
        cg_gens = [int(x) for x in ckpt["cg_gens"]]
        cg_history = [np.asarray(arr, dtype=np.float32) for arr in ckpt["cg_history"]]
        traj_logs = list(ckpt["traj_logs"])
        ne_acc = [float(x) for x in ckpt["ne_acc"]]
        dn_acc = [float(x) for x in ckpt["dn_acc"]]
        de_acc = [float(x) for x in ckpt["de_acc"]]
        cap_acc = [float(x) for x in ckpt["cap_acc"]]
        kmin_last = float(ckpt["kmin_last"])
        elapsed_prior = float(ckpt.get("elapsed_sec", 0.0))
        t0 = time.perf_counter()
    else:
        genomes = create_world_aligned_founders(cfg, world_seeds, arm_name, device)
        cg_gens = []
        cg_history = []
        traj_logs = []
        ne_acc = []
        dn_acc = []
        de_acc = []
        cap_acc = []
        kmin_last = 0.0
        t0 = time.perf_counter()

        # Fixed time-consistent Common-Garden test seed (`777_000`) across all checkpoints `0..G_end`!
        y_cg_0 = evaluate_common_garden(
            genomes=genomes,
            num_worlds=w_count,
            env_kind=env_kind,
            eval_seed=derive_seed("cg_fixed_suite", 777_000, 0),
            plasticity_enabled=False,
            ratchet_enabled=is_ratchet,
        ).cpu().numpy()
        cg_gens.append(0)
        cg_history.append(y_cg_0)
        traj_logs.append(
            {
                "generation": 0,
                "mean_y_cg": float(np.mean(y_cg_0)),
                "sd_y_cg": float(np.std(y_cg_0)),
                "mean_alive": float(b_max),
                "extinct_worlds": 0,
            }
        )

    for gen in range(start_gen, generations + 1):
        rollout = rollout_worlds_generation(
            genomes=genomes,
            world_seeds=world_seeds,
            generation=gen,
            env_kind=env_kind,
            plasticity_enabled=is_hebb,
            ratchet_enabled=is_ratchet,
        )

        repro_rng = torch.Generator(device="cpu")
        repro_rng.manual_seed(derive_seed(f"repro_{arm_name}_{world_seeds[0]}", int(world_seeds[-1]), gen))

        genomes, diag = reproduce_worlds_generation(
            genomes=genomes,
            end_energies=rollout.end_energies,
            behav_profiles=rollout.behav_profiles,
            num_worlds=w_count,
            arm_name=arm_name,
            probe_seq=probe_seq,
            rng=repro_rng,
        )

        ne_acc.append(diag.effective_ne_mean)
        dn_acc.append(diag.mean_delta_nodes)
        de_acc.append(diag.mean_delta_edges)
        cap_acc.append(diag.cap_hit_fraction)
        kmin_last = diag.least_loaded_kmin_mean

        if gov is not None:
            gov.pace_after_generation(gen)

        if (eval_every > 0 and gen % eval_every == 0) or (gen == generations):
            y_cg_g = evaluate_common_garden(
                genomes=genomes,
                num_worlds=w_count,
                env_kind=env_kind,
                eval_seed=derive_seed("cg_fixed_suite", 777_000, 0),
                plasticity_enabled=False,
                ratchet_enabled=is_ratchet,
            ).cpu().numpy()
            cg_gens.append(gen)
            cg_history.append(y_cg_g)
            telem_entry: dict[str, Any] = {
                "generation": gen,
                "mean_y_cg": float(np.mean(y_cg_g)),
                "sd_y_cg": float(np.std(y_cg_g)),
                "mean_alive": diag.mean_alive_next,
                "extinct_worlds": diag.extinct_worlds,
                "effective_ne": diag.effective_ne_mean,
                "kmin": diag.least_loaded_kmin_mean,
            }
            if gov is not None:
                snap = gov.sample_telemetry()
                telem_entry["gpu_temp_c"] = snap["temp_c"]
                telem_entry["gpu_power_w"] = snap["power_w"]
            traj_logs.append(telem_entry)

            if checkpoint_path is not None:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = checkpoint_path.with_suffix(".tmp.pt")
                torch.save(
                    {
                        "arm_name": arm_name,
                        "generation": gen,
                        "world_seeds": [int(x) for x in world_seeds],
                        "genomes": _serialize_genome_batch_cpu(genomes),
                        "cg_gens": cg_gens,
                        "cg_history": [arr.tolist() for arr in cg_history],
                        "traj_logs": traj_logs,
                        "ne_acc": ne_acc,
                        "dn_acc": dn_acc,
                        "de_acc": de_acc,
                        "cap_acc": cap_acc,
                        "kmin_last": kmin_last,
                        "elapsed_sec": elapsed_prior + (time.perf_counter() - t0),
                    },
                    tmp_path,
                )
                os.replace(tmp_path, checkpoint_path)

    elapsed = elapsed_prior + (time.perf_counter() - t0)
    ms_per_gen = (elapsed * 1000.0) / float(max(1, generations))

    # Normalized trapezoidal AUC across evaluation checkpoints `(W,)`
    cg_mat = np.stack(cg_history, axis=0)  # (K_pts, W)
    if len(cg_gens) >= 2 and cg_gens[-1] > cg_gens[0]:
        xs = np.asarray(cg_gens, dtype=np.float64)
        trapz_val = np.trapezoid(cg_mat, x=xs, axis=0) / float(xs[-1] - xs[0])
    else:
        trapz_val = cg_mat[-1]

    alive_wb = genomes.alive.view(w_count, b_max)
    alive_end = alive_wb.sum(dim=-1).cpu().tolist()
    extinct_end = int(sum(1 for c in alive_end if c == 0))

    alive_flat = genomes.alive
    if bool(alive_flat.any().item()):
        mean_nodes_end = float(genomes.active_node_counts()[alive_flat].mean().item())
        mean_edges_end = float(genomes.active_edge_counts()[alive_flat].mean().item())
    else:
        mean_nodes_end, mean_edges_end = 0.0, 0.0

    # Sample up to 1 fittest surviving organism per world for Maslov-Sneppen modularity z-score
    m_hh_wb = genomes.m_hh.view(w_count, b_max, cfg.max_hidden, cfg.max_hidden).cpu().numpy()
    alive_np = alive_wb.cpu().numpy()
    q_zs: list[float] = []
    for w in range(w_count):
        live_idx = np.flatnonzero(alive_np[w])
        if live_idx.size > 0:
            q_zs.append(
                compute_graph_modularity_zscore(
                    m_hh_wb[w, int(live_idx[0])], n_null=10, seed=derive_seed("mod_q", int(world_seeds[w]), generations)
                )
            )
    mod_z_end = float(np.mean(q_zs)) if q_zs else 0.0

    if gov is not None:
        gov_summary = gov.summary_dict()
        gov.release_unused_vram()
    else:
        gov_summary = {}

    return ArmRunSummary(
        arm_name=arm_name,
        env_kind=env_kind,
        num_worlds=w_count,
        generations=generations,
        wall_seconds=round(elapsed, 3),
        ms_per_generation=round(ms_per_gen, 3),
        y_cg_end_per_world=[round(float(x), 6) for x in cg_mat[-1].tolist()],
        y_cg_auc_per_world=[round(float(x), 6) for x in trapz_val.tolist()],
        alive_end_per_world=[int(c) for c in alive_end],
        extinct_worlds_end=extinct_end,
        mean_active_nodes_end=round(mean_nodes_end, 3),
        mean_active_edges_end=round(mean_edges_end, 3),
        mean_modularity_z_end=round(mod_z_end, 4),
        mean_effective_ne=round(float(np.mean(ne_acc)) if ne_acc else 0.0, 3),
        mean_delta_nodes_cx=round(float(np.mean(dn_acc)) if dn_acc else 0.0, 4),
        mean_delta_edges_cx=round(float(np.mean(de_acc)) if de_acc else 0.0, 4),
        cap_hit_fraction_mean=round(float(np.mean(cap_acc)) if cap_acc else 0.0, 4),
        least_loaded_kmin_end=round(kmin_last, 4),
        trajectory_checkpoints=traj_logs,
        governor_telemetry=gov_summary,
    )
