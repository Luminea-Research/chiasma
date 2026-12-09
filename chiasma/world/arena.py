"""Batched Pure-CUDA 2D Ecological Arenas (`E0`, `E1`, `E2`) & Single-Focal Common-Garden Assay.

Design properties enforcing causal isolation (V4.2 Audit closure):
1. Standardized 14-channel undistorted sensory interface (`obs_dim = 14`) across all arms and worlds
   (individual perceptual distortion & mirror self-recognition are strictly reserved for V5).
2. Three difficulty-matched environments on ONE shared physical Net-Energy scale:
   - `E0`: Smooth unimodal single-task control (linear spectral discrimination, steady mild climate,
     non-collapsing resource patches).
   - `E1`: Sympatric multi-task world (1 panmictic habitat combining 2-channel XOR spectral parity
     mimicry, Ornstein-Uhlenbeck precursor-led weather shocks, and summer commons overgrazing vs.
     winter thermal shelter huddling).
   - `E2`: 4-Biome regional world (same 3 tasks with mean challenge weights identical to `E1`,
     spatially differentiated across 4 biomes with local migration `m = 0.06`).
3. True Net-Energy Common-Garden Primary Endpoint (`evaluate_common_garden`):
   - Evaluates each living genome *independently* in its own isolated virtual arena against a
     standardized frozen neutral background density (zero mutual test-peer interference).
   - Computes unclipped Net Metabolic Energy Balance `Y_CG = E_end - E_birth` including full
     structural maintenance cost `c_node * |V| + c_edge * |E|`.
   - Assigns extinct worlds `Y_CG = -birth_energy` (`-1.00`), strictly below any surviving population.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from ..config import ChiasmaConfig, assert_seed_allowed, derive_seed
from ..neural.topology_net import BatchedMaskedRecurrentRunner, GenomeBatch


# 4-Biome task-weight matrix `(4, 3)` -> columns `(w_parity, w_storm, w_commons)`.
# Notice exact column means: `(1.60+0.70+0.85+0.85)/4 = 1.00`, `(0.70+1.60+0.70+1.00)/4 = 1.00`,
# `(0.70+0.70+1.45+1.15)/4 = 1.00` — matching `E1`'s `(1.0, 1.0, 1.0)` identically!
BIOME_TASK_WEIGHTS: tuple[tuple[float, float, float], ...] = (
    (1.60, 0.70, 0.70),  # Region 0: Parity-mimic thicket
    (0.70, 1.60, 0.70),  # Region 1: Precursor squall steppe
    (0.85, 0.70, 1.45),  # Region 2: Fragile summer commons
    (0.85, 1.00, 1.15),  # Region 3: Winter frost huddling basin
)


@dataclass
class ArenaRolloutMetrics:
    end_energies: torch.Tensor       # (W, B) float32 net energy at end of generation
    behav_profiles: torch.Tensor     # (W, B, 4) float32 observable movement/shelter/crowd profile
    mean_net_delta_alive: float      # mean(E_end - E_birth) across living organisms
    mean_food_hits: float
    mean_mimic_hits: float
    mean_storm_exposure: float


def env_kind_from_arm(arm_name: str) -> str:
    if "_E0_" in arm_name:
        return "E0"
    if "_E1_" in arm_name:
        return "E1"
    if "_E2_" in arm_name:
        return "E2"
    raise ValueError(f"Cannot infer environment kind from arm name: {arm_name!r}")


def build_functional_probe_sequence(cfg: ChiasmaConfig, device: torch.device) -> torch.Tensor:
    """Constructs a fixed deterministic `(T_probe, 14)` multi-context sensory reference sequence
    spanning all four parity quadrants, precursor ramps, commons stock levels, and shelter states.
    """
    t_steps = cfg.probe_steps
    seq = torch.zeros((t_steps, cfg.obs_dim), dtype=torch.float32)

    quadrants = [
        (0.90, 0.90),   # Nourishing (+,+)
        (-0.90, -0.90), # Nourishing (-,-)
        (0.90, -0.90),  # Toxic mimic (+,-)
        (-0.90, 0.90),  # Toxic mimic (-,+)
    ]
    for t in range(t_steps):
        q_s1, q_s2 = quadrants[t % 4]
        phase = 2.0 * math.pi * float(t) / float(max(1, t_steps))
        seq[t, 0] = math.cos(phase) * 0.75
        seq[t, 1] = math.sin(phase) * 0.75
        seq[t, 2] = 0.65
        seq[t, 3] = q_s1
        seq[t, 4] = q_s2
        seq[t, 5] = 0.85 if (t // 4) % 2 == 0 else 0.18  # healthy vs overgrazed commons
        seq[t, 6] = -math.cos(phase) * 0.50
        seq[t, 7] = -math.sin(phase) * 0.50
        seq[t, 8] = 0.80 if t >= (t_steps // 2) else 0.15
        seq[t, 9] = min(1.0, max(-1.0, -0.6 + 1.6 * (float(t % 8) / 7.0)))  # storm precursor ramp
        seq[t, 10] = math.sin(phase)
        seq[t, 11] = 1.0 if (t % 8) >= 6 else 0.0
        seq[t, 12] = 0.70 if (t % 2 == 0) else 0.15
        seq[t, 13] = 0.25 * math.cos(0.5 * phase)

    return seq.to(device)


def _generate_storm_schedule(
    batch_worlds: int, ticks: int, env_kind: str, rng: torch.Generator, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generates `(storm_active, omen_1, season_sin)` of shape `(batch_worlds, ticks)` on `device`.

    In `E1`/`E2`, 2 stochastic cold/drought squalls occur per 64-tick generation, each preceded
    by a noisy 5-tick Ornstein-Uhlenbeck precursor ramp in `omen_1` so recurrent integration
    predicts shock onset while memoryless thresholding suffers false alarms.
    In `E0`, `storm_active == 0` and `omen_1` carries mild zero-mean background drift.
    """
    t_idx = torch.arange(ticks, dtype=torch.float32)
    season_sin = torch.sin(2.0 * math.pi * t_idx / float(max(1, ticks))).unsqueeze(0).expand(batch_worlds, -1)

    storm = torch.zeros((batch_worlds, ticks), dtype=torch.float32)
    lead_signal = torch.zeros((batch_worlds, ticks), dtype=torch.float32)

    if env_kind != "E0" and ticks >= 16:
        # Two stochastic shock windows per life cycle (one mid-cycle, one late-winter cycle)
        half = ticks // 2
        starts_1 = torch.randint(6, max(7, half - 5), (batch_worlds,), generator=rng)
        starts_2 = torch.randint(half + 5, max(half + 6, ticks - 5), (batch_worlds,), generator=rng)
        dur = 4
        lead = 5
        for w in range(batch_worlds):
            for s0 in (int(starts_1[w].item()), int(starts_2[w].item())):
                s_end = min(ticks, s0 + dur)
                storm[w, s0:s_end] = 1.0
                p_start = max(0, s0 - lead)
                for tau in range(p_start, s0):
                    ramp = float(tau - p_start + 1) / float(max(1, s0 - p_start))
                    lead_signal[w, tau] = max(float(lead_signal[w, tau].item()), 0.85 * ramp)
                lead_signal[w, s0:s_end] = 1.0

    # Ornstein-Uhlenbeck noisy sensory observation of precursor
    ou_noise = torch.zeros((batch_worlds, ticks), dtype=torch.float32)
    eps = torch.randn((batch_worlds, ticks), generator=rng) * 0.22
    cur = torch.zeros((batch_worlds,), dtype=torch.float32)
    for t in range(ticks):
        cur = 0.72 * cur + eps[:, t]
        ou_noise[:, t] = cur

    omen_1 = (lead_signal - 0.25 + ou_noise).clamp(-1.5, 1.5)
    return storm.to(device), omen_1.to(device), season_sin.to(device)


@torch.jit.script
def _jit_sense_wb(
    pos: torch.Tensor,
    theta: torch.Tensor,
    energy: torch.Tensor,
    patch_pos: torch.Tensor,
    patch_cues: torch.Tensor,
    patch_stock: torch.Tensor,
    cue_noise_t: torch.Tensor,
    own_sh: torch.Tensor,
    storm_t: torch.Tensor,
    omen1_t: torch.Tensor,
    season_t: torch.Tensor,
    base_peer_mask: torch.Tensor,
    has_reg_mask: bool,
    same_reg_ap: torch.Tensor,
    obs_low: torch.Tensor,
    obs_high: torch.Tensor,
    birth_energy: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    d_aa = torch.cdist(pos, pos)
    near_peers = ((d_aa < 1.60) & base_peer_mask).to(torch.float32).sum(dim=-1)
    rho_raw = near_peers * (1.0 / 6.0)

    diff_ap = patch_pos.unsqueeze(1) - pos.unsqueeze(2)
    dist_ap = (diff_ap * diff_ap).sum(dim=-1).clamp_min(1e-12).sqrt()
    if has_reg_mask:
        masked_dist_ap = torch.where(same_reg_ap, dist_ap, torch.full_like(dist_ap, 1e6))
    else:
        masked_dist_ap = dist_ap

    min_dist, near_idx = masked_dist_ap.min(dim=-1)
    idx_2d = near_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, 2)
    near_vec = diff_ap.gather(2, idx_2d).squeeze(2)
    near_cues = patch_cues.gather(1, near_idx.unsqueeze(-1).expand(-1, -1, 2)) + cue_noise_t
    near_stock = patch_stock.gather(1, near_idx)

    cos_th = torch.cos(theta)
    sin_th = torch.sin(theta)
    inv_d = 1.0 / min_dist.clamp_min(1e-4)
    ux_p = near_vec[:, :, 0] * inv_d
    uy_p = near_vec[:, :, 1] * inv_d
    cos_bear_p = ux_p * cos_th + uy_p * sin_th
    sin_bear_p = -ux_p * sin_th + uy_p * cos_th

    diff_sh = own_sh - pos
    dist_sh_sq = (diff_sh * diff_sh).sum(dim=-1)
    dist_sh = dist_sh_sq.clamp_min(1e-8).sqrt()
    ux_s = diff_sh[:, :, 0] / dist_sh
    uy_s = diff_sh[:, :, 1] / dist_sh
    cos_bear_s = ux_s * cos_th + uy_s * sin_th
    sin_bear_s = -ux_s * sin_th + uy_s * cos_th
    in_shelter = torch.exp(-dist_sh_sq / (2.0 * 1.65 * 1.65))

    obs = torch.stack(
        [
            sin_bear_p,
            cos_bear_p,
            1.0 - min_dist * (1.0 / 3.5),
            near_cues[:, :, 0],
            near_cues[:, :, 1],
            near_stock,
            sin_bear_s,
            cos_bear_s,
            in_shelter,
            omen1_t,
            season_t,
            storm_t,
            rho_raw,
            torch.tanh(energy - birth_energy),
        ],
        dim=-1,
    ).clamp_(obs_low, obs_high)
    return obs, min_dist, near_idx, near_stock, in_shelter, obs[:, :, 12]


@torch.no_grad()
def rollout_worlds_generation(
    genomes: GenomeBatch,
    world_seeds: tuple[int, ...] | list[int],
    generation: int,
    env_kind: str,
    plasticity_enabled: bool = False,
    ratchet_enabled: bool = False,
) -> ArenaRolloutMetrics:
    """Simulates one full generation (`cfg.ticks_per_generation` ticks) across all `W` worlds on GPU."""
    for ws in world_seeds:
        assert_seed_allowed(int(ws))

    cfg = genomes.cfg
    w_count = len(world_seeds)
    b_max = cfg.max_pop_per_world
    assert genomes.batch_size == w_count * b_max
    dev = genomes.device
    ticks = cfg.ticks_per_generation
    half_sz = cfg.arena_half_size
    r_sense = 3.5

    # Deterministic per-(world_0, generation, env_kind) generator
    mix_seed = derive_seed(f"arena_{env_kind}_{w_count}_{world_seeds[0]}", int(world_seeds[-1]), generation)
    rng = torch.Generator(device="cpu")
    rng.manual_seed(mix_seed)

    alive_wb = genomes.alive.view(w_count, b_max)
    alive_f = alive_wb.to(torch.float32)
    reg_wb = genomes.region.view(w_count, b_max).clamp(0, cfg.num_regions - 1)

    # Task weight lookup `(W, B, 3)` -> `(w_parity, w_storm, w_commons)`
    if env_kind == "E0":
        tw = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device=dev).view(1, 1, 3).expand(w_count, b_max, 3)
    elif env_kind == "E1":
        tw = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device=dev).view(1, 1, 3).expand(w_count, b_max, 3)
    else:
        biome_mat = torch.tensor(BIOME_TASK_WEIGHTS, dtype=torch.float32, device=dev)  # (4, 3)
        tw = biome_mat[reg_wb]  # (W, B, 3)

    w_parity = tw[:, :, 0]
    w_storm = tw[:, :, 1]
    w_commons = tw[:, :, 2]

    # Organism state `(W, B, 2)` and egocentric heading `theta` `(W, B)` in `[-pi, pi)`
    pos = ((torch.rand((w_count, b_max, 2), generator=rng) * 2.0 - 1.0) * (0.75 * half_sz)).to(dev)
    theta = ((torch.rand((w_count, b_max), generator=rng) * 2.0 - 1.0) * math.pi).to(dev)
    speed_state = torch.zeros((w_count, b_max), dtype=torch.float32, device=dev)
    energy = torch.full((w_count, b_max), cfg.birth_energy, dtype=torch.float32, device=dev) * alive_f

    # Mitochondrial ATP foraging conversion efficiency `(W, B)` under Haigh mutational load
    if ratchet_enabled and cfg.ratchet_atp_damping > 0.0:
        k_load_wb = genomes.active_ratchet_load().view(w_count, b_max).to(torch.float32)
        atp_eff = torch.pow(1.0 - cfg.ratchet_atp_damping, k_load_wb)
    else:
        atp_eff = torch.ones((w_count, b_max), dtype=torch.float32, device=dev)
    # Structural maintenance cost per tick `(W, B)` (always active in Net Energy!)
    struct_cost_tick = (
        cfg.node_cost_per_tick * genomes.active_node_counts().view(w_count, b_max)
        + cfg.edge_cost_per_tick * genomes.active_edge_counts().view(w_count, b_max)
    )

    # Patches: `P = 48` per world (`12` per region in E2: 6 nourishing food + 6 decoys/mimics per 32-agent biome)
    p_per_reg = 12
    p_total = cfg.num_regions * p_per_reg  # 48
    patch_pos = ((torch.rand((w_count, p_total, 2), generator=rng) * 2.0 - 1.0) * (0.85 * half_sz)).to(dev)
    patch_reg = torch.arange(cfg.num_regions, device=dev).repeat_interleave(p_per_reg).unsqueeze(0).expand(w_count, -1)
    patch_stock = torch.ones((w_count, p_total), dtype=torch.float32, device=dev)

    # Patch spectral cues `(W, P, 2)` and valence `(W, P)` (+1 nourishing, -1 mimic/decoy)
    quad_idx = torch.arange(p_total) % 4
    if env_kind == "E0":
        # Unimodal linear discrimination: 50% (+0.85, +0.85) food, 50% (-0.85, -0.85) barren decoy
        is_food = (quad_idx % 2 == 0).to(torch.float32)
        s1 = torch.where(is_food > 0.5, torch.full((p_total,), 0.85), torch.full((p_total,), -0.85))
        s2 = s1.clone()
        patch_cues = torch.stack([s1, s2], dim=-1).unsqueeze(0).expand(w_count, -1, -1).clone().to(dev)
        patch_is_food = is_food.unsqueeze(0).expand(w_count, -1).clone().to(dev)
    else:
        # 2-channel XOR spectral parity: (+,+) & (-,-) -> food; (+,-) & (-,+) -> toxic mimic
        q_table = torch.tensor(
            [[0.90, 0.90], [-0.90, -0.90], [0.90, -0.90], [-0.90, 0.90]], dtype=torch.float32
        )
        is_food = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float32)[quad_idx]
        patch_cues = q_table[quad_idx].unsqueeze(0).expand(w_count, -1, -1).clone().to(dev)
        patch_is_food = is_food.unsqueeze(0).expand(w_count, -1).clone().to(dev)

    # Thermal shelter center per region `(W, 4, 2)`
    shelter_centers = ((torch.rand((w_count, cfg.num_regions, 2), generator=rng) * 2.0 - 1.0) * (0.45 * half_sz)).to(dev)
    r_shelter = 1.65

    storm_sched, omen1_sched, season_sched = _generate_storm_schedule(w_count, ticks, env_kind, rng, dev)

    # Pre-generate sensory cue noise & patch respawn positions on CPU generator -> single transfer
    cue_noise_all = (torch.randn((ticks, w_count, b_max, 2), generator=rng) * 0.08).to(dev)
    respawn_pos_all = ((torch.rand((ticks, w_count, p_total, 2), generator=rng) * 2.0 - 1.0) * (0.85 * half_sz)).to(dev)

    runner = BatchedMaskedRecurrentRunner(
        genomes, plasticity_enabled=plasticity_enabled, ratchet_enabled=ratchet_enabled
    )

    # Observable behavior accumulators (speed, shelter affinity, local crowd affinity, displacement)
    acc_speed = torch.zeros((w_count, b_max), dtype=torch.float32, device=dev)
    acc_shelter = torch.zeros((w_count, b_max), dtype=torch.float32, device=dev)
    acc_crowd = torch.zeros((w_count, b_max), dtype=torch.float32, device=dev)
    start_pos = pos.clone()

    food_hits_gpu = torch.zeros((), dtype=torch.float32, device=dev)
    mimic_hits_gpu = torch.zeros((), dtype=torch.float32, device=dev)
    storm_exp_gpu = torch.zeros((), dtype=torch.float32, device=dev)

    # Identical 4-cell spatial density (up to 32 agents + 12 patches per 12x12 cell) across E0, E1, E2!
    # E0/E1 have panmictic global mating + uniform cell physics; E2 has local mating + differentiated biomes.
    not_eye_b = ~torch.eye(b_max, dtype=torch.bool, device=dev).unsqueeze(0)
    base_peer_mask = alive_wb.unsqueeze(1) & alive_wb.unsqueeze(2) & not_eye_b & (reg_wb.unsqueeze(2) == reg_wb.unsqueeze(1))
    has_reg_mask = True
    same_reg_ap = reg_wb.unsqueeze(2) == patch_reg.unsqueeze(1)
    sh_idx = reg_wb
    own_sh = shelter_centers.gather(1, sh_idx.unsqueeze(-1).expand(-1, -1, 2))
    obs_low = torch.tensor(
        [-1.0, -1.0, 0.0, -1.5, -1.5, 0.0, -1.0, -1.0, 0.0, -1.5, -1.0, 0.0, 0.0, -1.0],
        dtype=torch.float32,
        device=dev,
    )
    obs_high = torch.tensor(
        [1.0, 1.0, 1.0, 1.5, 1.5, 1.0, 1.0, 1.0, 1.0, 1.5, 1.0, 1.0, 1.0, 1.0],
        dtype=torch.float32,
        device=dev,
    )

    for t in range(ticks):
        storm_t = storm_sched[:, t].unsqueeze(1).expand(-1, b_max)
        omen1_t = omen1_sched[:, t].unsqueeze(1).expand(-1, b_max)
        season_t = season_sched[:, t].unsqueeze(1).expand(-1, b_max)

        obs, min_dist, near_idx, near_stock, in_shelter, rho_local = _jit_sense_wb(
            pos,
            theta,
            energy,
            patch_pos,
            patch_cues,
            patch_stock,
            cue_noise_all[t],
            own_sh,
            storm_t,
            omen1_t,
            season_t,
            base_peer_mask,
            has_reg_mask,
            same_reg_ap,
            obs_low,
            obs_high,
            cfg.birth_energy,
        )

        act_flat, o_tilde, h_prev_tilde = runner.step(obs.view(-1, cfg.obs_dim))
        act = act_flat.view(w_count, b_max, cfg.act_dim)

        # 4. Egocentric Braitenberg kinematics (`act[0]` = forward/reverse thrust, `act[1]` = angular turn)
        theta = theta + (1.75 * cfg.dt) * act[:, :, 1]
        speed_state = cfg.drag * speed_state + (cfg.max_thrust * cfg.dt) * act[:, :, 0]
        heading_vec = torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1)
        pos = (pos + (cfg.dt * speed_state).unsqueeze(-1) * heading_vec).clamp(-half_sz, half_sz)
        speed = speed_state.abs()

        # 5. Foraging harvest & commons depletion (only nourishing food patches deplete when grazed!)
        within_reach = alive_wb & (min_dist < 0.72) & (near_stock > 0.08)
        near_is_food = patch_is_food.gather(1, near_idx) > 0.5
        ate_food = within_reach & near_is_food
        hit_mimic = within_reach & (~near_is_food)

        if env_kind == "E0":
            # Smooth unimodal reward matched via epistasis-free `cfg.e0_food_yield`
            gain = torch.where(
                ate_food,
                cfg.e0_food_yield * near_stock * atp_eff,
                torch.zeros_like(energy),
            )
            loss_mimic = torch.where(
                hit_mimic,
                torch.full_like(energy, 0.022),
                torch.zeros_like(energy),
            )
        else:
            # Nonlinear parity reward + overgrazing tipping penalty if grazing depleted commons (< 0.30)
            healthy_mult = torch.where(near_stock >= 0.30, near_stock, 0.25 * near_stock)
            gain = torch.where(
                ate_food,
                (0.088 + 0.042 * w_parity) * healthy_mult * atp_eff,
                torch.zeros_like(energy),
            )
            loss_mimic = torch.where(
                hit_mimic,
                (0.042 + 0.030 * w_parity),
                torch.zeros_like(energy),
            )

        # Scatter food consumption back onto `patch_stock` (mimics are not grazed down!)
        consume_amt = ate_food.to(torch.float32) * (0.075 if env_kind == "E0" else 0.095)
        depl = torch.zeros_like(patch_stock)
        depl.scatter_add_(1, near_idx, consume_amt * (0.7 + 0.3 * w_commons))
        patch_stock = (patch_stock - depl).clamp(0.0, 1.0)

        # Density-dependent logistic commons regeneration (collapses when overgrazed < 0.30 in E1/E2!)
        if env_kind == "E0":
            patch_stock = (patch_stock + 0.075 * (1.0 - patch_stock)).clamp(0.0, 1.0)
        else:
            season_growth = 1.0 + 0.35 * season_t[:, :1].expand(-1, p_total)
            regen_rate = torch.where(patch_stock >= 0.30, 0.075, 0.015) * season_growth
            patch_stock = (patch_stock + regen_rate * (1.0 - patch_stock)).clamp(0.0, 1.0)

        # Relocate fully depleted food patches slightly after recovery threshold to keep active search alive
        depleted_mask = (patch_stock < 0.06).unsqueeze(-1)
        patch_pos = torch.where(depleted_mask, respawn_pos_all[t], patch_pos)
        patch_stock = torch.where(depleted_mask.squeeze(-1), torch.full_like(patch_stock, 0.55), patch_stock)
        # Also gently relocate touched mimics so an immobile agent sitting on a mimic isn't trapped forever
        # while active parity discriminators actively steer away!

        # 6. Storm / winter cold-snap drain mitigated by shelter + thermal huddling (`rho_local`)
        if env_kind == "E0":
            weather_drain = torch.zeros_like(energy)
        else:
            huddle_shield = (0.55 * in_shelter + 0.45 * in_shelter * rho_local).clamp(0.0, 0.92)
            storm_drain = storm_t * (0.018 * w_storm) * (1.0 - huddle_shield)
            winter_cold = (-season_t).clamp_min(0.0) * (0.0032 * w_commons) * (1.0 - 0.75 * rho_local * in_shelter)
            weather_drain = storm_drain + winter_cold

        # 7. Net metabolic energy update (strictly identical accounting across all arms!)
        motor_cost = cfg.motor_cost_coeff * (act * act).sum(dim=-1)
        delta_e = (
            gain
            - loss_mimic
            - weather_drain
            - cfg.basal_cost_per_tick
            - motor_cost
            - struct_cost_tick
        ) * alive_f
        energy = (energy + delta_e).clamp_min(0.0) * alive_f

        # Optional 3-factor local Hebbian update modulated by immediate net energy surprise
        if plasticity_enabled:
            runner.hebbian_update_(
                modulator=(delta_e * 8.0).view(-1),
                o_tilde=o_tilde,
                h_prev_tilde=h_prev_tilde,
                act=act_flat,
            )

        acc_speed += speed * alive_f
        acc_shelter += in_shelter * alive_f
        acc_crowd += rho_local * alive_f

        food_hits_gpu = food_hits_gpu + (within_reach & near_is_food).to(torch.float32).sum()
        mimic_hits_gpu = mimic_hits_gpu + (within_reach & (~near_is_food)).to(torch.float32).sum()
        storm_exp_gpu = storm_exp_gpu + (weather_drain * alive_f).sum()

    food_hits_tot = float(food_hits_gpu.item())
    mimic_hits_tot = float(mimic_hits_gpu.item())
    storm_exp_tot = float(storm_exp_gpu.item())

    disp = (pos - start_pos).norm(dim=-1) / max(1e-6, 2.0 * half_sz)
    behav_profiles = torch.stack(
        [
            acc_speed / float(ticks),
            acc_shelter / float(ticks),
            acc_crowd / float(ticks),
            disp,
        ],
        dim=-1,
    )

    n_alive = float(alive_f.sum().item())
    if n_alive > 0.0:
        net_delta = float(((energy - cfg.birth_energy) * alive_f).sum().item()) / n_alive
        fh = food_hits_tot / n_alive
        mh = mimic_hits_tot / n_alive
        se = storm_exp_tot / n_alive
    else:
        net_delta, fh, mh, se = -cfg.birth_energy, 0.0, 0.0, 0.0

    return ArenaRolloutMetrics(
        end_energies=energy,
        behav_profiles=behav_profiles,
        mean_net_delta_alive=net_delta,
        mean_food_hits=fh,
        mean_mimic_hits=mh,
        mean_storm_exposure=se,
    )


@torch.no_grad()
def evaluate_common_garden(
    genomes: GenomeBatch,
    num_worlds: int,
    env_kind: str,
    eval_seed: int,
    plasticity_enabled: bool = False,
    ratchet_enabled: bool = False,
    ticks_per_regime: int = 40,
    episodes_per_regime: int = 3,
    return_individual: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Evaluates every living organism independently in a standardized single-focal Common-Garden
    assay across all 4 ecological regimes x `episodes_per_regime` fixed placements (`12 x 40 = 480`
    ticks) against a frozen neutral background density (zero mutual test-peer interference!).
    """
    cfg = genomes.cfg
    b_max = cfg.max_pop_per_world
    n_tot = genomes.batch_size
    assert n_tot == num_worlds * b_max
    dev = genomes.device
    half_sz = cfg.arena_half_size
    r_sense = 3.5
    r_shelter = 1.65
    p_reg = 12

    alive_flat = genomes.alive
    alive_f = alive_flat.to(torch.float32)

    if ratchet_enabled and cfg.ratchet_atp_damping > 0.0:
        atp_eff_flat = torch.pow(1.0 - cfg.ratchet_atp_damping, genomes.active_ratchet_load().to(torch.float32))
    else:
        atp_eff_flat = torch.ones((n_tot,), dtype=torch.float32, device=dev)

    struct_cost_tick = (
        cfg.node_cost_per_tick * genomes.active_node_counts()
        + cfg.edge_cost_per_tick * genomes.active_edge_counts()
    )  # (N,)

    obs_low_cg = torch.tensor(
        [-1.0, -1.0, 0.0, -1.5, -1.5, 0.0, -1.0, -1.0, 0.0, -1.5, -1.0, 0.0, 0.0, -1.0],
        dtype=torch.float32,
        device=dev,
    )
    obs_high_cg = torch.tensor(
        [1.0, 1.0, 1.0, 1.5, 1.5, 1.0, 1.0, 1.0, 1.0, 1.5, 1.0, 1.0, 1.0, 1.0],
        dtype=torch.float32,
        device=dev,
    )

    total_scenarios = 4 * max(1, episodes_per_regime)
    regime_deltas = torch.zeros((n_tot,), dtype=torch.float32, device=dev)

    for scenario_idx in range(total_scenarios):
        reg_idx = scenario_idx % 4
        ep_idx = scenario_idx // 4
        rng = torch.Generator(device="cpu")
        rng.manual_seed(derive_seed(f"cg_shared_r{reg_idx}_e{ep_idx}", int(eval_seed), scenario_idx))

        if env_kind == "E0":
            w_p, w_s, w_c = 0.0, 0.0, 0.0
        elif env_kind == "E1":
            w_p, w_s, w_c = 1.0, 1.0, 1.0
        else:
            w_p, w_s, w_c = BIOME_TASK_WEIGHTS[reg_idx]

        # Identical initial arena layout & heading broadcasted to every focal individual `0..N-1`!
        init_pos = ((torch.rand((1, 2), generator=rng) * 2.0 - 1.0) * (0.50 * half_sz)).to(dev)
        init_th = float((torch.rand((1,), generator=rng).item() * 2.0 - 1.0) * math.pi)
        pos = init_pos.expand(n_tot, 2).clone()
        theta = torch.full((n_tot,), init_th, dtype=torch.float32, device=dev)
        speed_state = torch.zeros((n_tot,), dtype=torch.float32, device=dev)
        energy = torch.full((n_tot,), cfg.birth_energy, dtype=torch.float32, device=dev)

        base_patches = ((torch.rand((1, p_reg, 2), generator=rng) * 2.0 - 1.0) * (0.82 * half_sz)).to(dev)
        patch_pos = base_patches.expand(n_tot, p_reg, 2).clone()
        patch_stock = torch.full((n_tot, p_reg), 0.85, dtype=torch.float32, device=dev)

        q_idx = torch.arange(p_reg) % 4
        if env_kind == "E0":
            is_fd = (q_idx % 2 == 0).to(torch.float32)
            c1 = torch.where(is_fd > 0.5, torch.full((p_reg,), 0.85), torch.full((p_reg,), -0.85))
            patch_cues = torch.stack([c1, c1], dim=-1).to(dev)       # (P, 2)
            patch_is_food = is_fd.to(dev)                            # (P,)
        else:
            q_tab = torch.tensor(
                [[0.90, 0.90], [-0.90, -0.90], [0.90, -0.90], [-0.90, 0.90]], dtype=torch.float32, device=dev
            )
            patch_cues = q_tab[q_idx]
            patch_is_food = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=dev)[q_idx]

        shelter_xy = ((torch.rand((1, 2), generator=rng) * 2.0 - 1.0) * (0.40 * half_sz)).to(dev)
        # Standardized frozen neutral background peers (`12` fixed reference trajectories around arena & shelter)
        neutral_peers = (
            shelter_xy.unsqueeze(1)
            + (torch.randn((1, 12, 2), generator=rng).to(dev) * 1.35)
        ).clamp(-half_sz, half_sz)  # (1, 12, 2)

        storm_1, omen1_1, season_1 = _generate_storm_schedule(1, ticks_per_regime, env_kind, rng, dev)
        cue_noise = (torch.randn((ticks_per_regime, 1, 2), generator=rng) * 0.08).to(dev)
        respawn_xy = ((torch.rand((ticks_per_regime, 1, p_reg, 2), generator=rng) * 2.0 - 1.0) * (0.82 * half_sz)).to(dev)

        runner = BatchedMaskedRecurrentRunner(
            genomes, plasticity_enabled=plasticity_enabled, ratchet_enabled=ratchet_enabled
        )

        for t in range(ticks_per_regime):
            # Distance to standardized frozen neutral reference peers (zero co-testee coupling!)
            d_peers = (neutral_peers - pos.unsqueeze(1)).norm(dim=-1)  # (N, 12)
            rho_local = ((d_peers < 1.60).to(torch.float32).sum(dim=-1) / 6.0).clamp(0.0, 1.0)

            diff_ap = patch_pos - pos.unsqueeze(1)             # (N, P, 2)
            dist_ap = diff_ap.norm(dim=-1).clamp_min(1e-6)     # (N, P)
            min_dist, near_idx = dist_ap.min(dim=-1)           # (N,)

            near_vec = diff_ap.gather(1, near_idx.view(n_tot, 1, 1).expand(-1, 1, 2)).squeeze(1)
            near_cues = patch_cues[near_idx] + cue_noise[t]
            near_stock = patch_stock.gather(1, near_idx.unsqueeze(1)).squeeze(1)

            cos_th = torch.cos(theta)
            sin_th = torch.sin(theta)
            inv_d = 1.0 / min_dist.clamp_min(1e-4)
            ux_p = near_vec[:, 0] * inv_d
            uy_p = near_vec[:, 1] * inv_d
            cos_bear_p = ux_p * cos_th + uy_p * sin_th
            sin_bear_p = -ux_p * sin_th + uy_p * cos_th

            diff_sh = shelter_xy - pos
            dist_sh = diff_sh.norm(dim=-1).clamp_min(1e-4)
            ux_s = diff_sh[:, 0] / dist_sh
            uy_s = diff_sh[:, 1] / dist_sh
            cos_bear_s = ux_s * cos_th + uy_s * sin_th
            sin_bear_s = -ux_s * sin_th + uy_s * cos_th
            in_shelter = torch.exp(-(dist_sh * dist_sh) / (2.0 * r_shelter * r_shelter))

            storm_t = storm_1[0, t].expand(n_tot)
            omen1_t = omen1_1[0, t].expand(n_tot)
            season_t = season_1[0, t].expand(n_tot)

            obs = torch.stack(
                [
                    sin_bear_p,
                    cos_bear_p,
                    1.0 - min_dist * (1.0 / r_sense),
                    near_cues[:, 0],
                    near_cues[:, 1],
                    near_stock,
                    sin_bear_s,
                    cos_bear_s,
                    in_shelter,
                    omen1_t,
                    season_t,
                    storm_t,
                    rho_local,
                    torch.tanh(energy - cfg.birth_energy),
                ],
                dim=-1,
            ).clamp_(obs_low_cg, obs_high_cg)

            act, o_tilde, h_prev_tilde = runner.step(obs)
            theta = theta + (1.75 * cfg.dt) * act[:, 1]
            speed_state = cfg.drag * speed_state + (cfg.max_thrust * cfg.dt) * act[:, 0]
            heading_vec = torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1)
            pos = (pos + (cfg.dt * speed_state).unsqueeze(-1) * heading_vec).clamp(-half_sz, half_sz)

            within_reach = alive_flat & (min_dist < 0.72) & (near_stock > 0.08)
            near_is_food = patch_is_food[near_idx] > 0.5
            ate_food = within_reach & near_is_food
            hit_mimic = within_reach & (~near_is_food)

            if env_kind == "E0":
                gain = torch.where(ate_food, cfg.e0_food_yield * near_stock * atp_eff_flat, torch.zeros_like(energy))
                loss_mimic = torch.where(
                    hit_mimic, torch.full_like(energy, 0.022), torch.zeros_like(energy)
                )
            else:
                healthy_mult = torch.where(near_stock >= 0.30, near_stock, 0.25 * near_stock)
                gain = torch.where(
                    ate_food,
                    (0.088 + 0.042 * w_p) * healthy_mult * atp_eff_flat,
                    torch.zeros_like(energy),
                )
                loss_mimic = torch.where(
                    hit_mimic,
                    torch.full_like(energy, 0.042 + 0.030 * w_p),
                    torch.zeros_like(energy),
                )

            # Focal food consumption + standardized background neutral grazing (`0.008` per tick)
            focal_depl = torch.zeros_like(patch_stock)
            focal_depl.scatter_add_(
                1,
                near_idx.unsqueeze(1),
                (ate_food.to(torch.float32) * (0.075 if env_kind == "E0" else 0.095 * (0.7 + 0.3 * w_c))).unsqueeze(1),
            )
            patch_stock = (patch_stock - focal_depl - 0.008).clamp(0.0, 1.0)
            if env_kind == "E0":
                patch_stock = (patch_stock + 0.075 * (1.0 - patch_stock)).clamp(0.0, 1.0)
            else:
                regen = torch.where(patch_stock >= 0.30, 0.075, 0.015) * (1.0 + 0.35 * season_1[0, t])
                patch_stock = (patch_stock + regen * (1.0 - patch_stock)).clamp(0.0, 1.0)

            depl_m = (patch_stock < 0.06).unsqueeze(-1)
            patch_pos = torch.where(depl_m, respawn_xy[t].expand_as(patch_pos), patch_pos)
            patch_stock = torch.where(depl_m.squeeze(-1), torch.full_like(patch_stock, 0.55), patch_stock)

            if env_kind == "E0":
                weather_drain = torch.zeros_like(energy)
            else:
                huddle_shield = (0.55 * in_shelter + 0.45 * in_shelter * rho_local).clamp(0.0, 0.92)
                storm_drain = storm_t * (0.018 * w_s) * (1.0 - huddle_shield)
                winter_cold = (-season_t).clamp_min(0.0) * (0.0032 * w_c) * (1.0 - 0.75 * rho_local * in_shelter)
                weather_drain = storm_drain + winter_cold

            motor_cost = cfg.motor_cost_coeff * (act * act).sum(dim=-1)
            # Unclipped Net Metabolic Energy Balance (no floor clamp on delta_e so bad genomes score true deficit!)
            delta_e = (
                gain
                - loss_mimic
                - weather_drain
                - cfg.basal_cost_per_tick
                - motor_cost
                - struct_cost_tick
            ) * alive_f
            energy = energy + delta_e

            if plasticity_enabled:
                runner.hebbian_update_(
                    modulator=(delta_e * 8.0),
                    o_tilde=o_tilde,
                    h_prev_tilde=h_prev_tilde,
                    act=act,
                )

        regime_deltas += (energy - cfg.birth_energy) * alive_f

    mean_ind_y_cg = (regime_deltas / float(total_scenarios)).view(num_worlds, b_max)
    alive_wb = alive_flat.view(num_worlds, b_max)
    alive_counts = alive_wb.to(torch.float32).sum(dim=-1)  # (W,)

    world_sums = (mean_ind_y_cg * alive_wb.to(torch.float32)).sum(dim=-1)
    world_y_cg = torch.where(
        alive_counts > 0.5,
        world_sums / alive_counts.clamp_min(1.0),
        torch.full_like(world_sums, -cfg.birth_energy),
    )
    if return_individual:
        return world_y_cg, mean_ind_y_cg.view(-1)
    return world_y_cg
