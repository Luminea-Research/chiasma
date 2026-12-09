"""Immutable configuration, disjoint seed partitions, and 17-arm specification for Project Chiasma (V4).

Strict workspace isolation: zero imports from v1, v2, or v3.
Holdout seed guard: `HOLDOUT_WORLD_SEEDS` (`90_001..90_050`) cannot be executed while
`PREREGISTRATION_LOCKED` is False during Stage-1/Stage-2 development.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import torch

# Strictly disjoint seed partitions
PILOT_WORLD_SEEDS: tuple[int, ...] = tuple(range(10_001, 10_013))       # 12 blind clonal calibration worlds
VALIDATION_SEEDS: tuple[int, ...] = tuple(range(50_001, 50_051))        # 50 unit-test & power-sim seeds
HOLDOUT_WORLD_SEEDS: tuple[int, ...] = tuple(range(90_001, 90_051))     # 50 untouched holdout worlds

# Hard guard preventing accidental holdout execution prior to Stage-3 public timestamped preregistration.
# Unlocked WITHOUT modifying any .py file by placing `PREREGISTRATION_UNLOCK.json` with a minted Zenodo DOI!
PREREGISTRATION_LOCKED: bool = False
PREREGISTRATION_GENERATIONS: int = 3000
PREREGISTRATION_EVAL_EVERY: int = 100
PREREGISTRATION_TOST_DELTA_EQ: float = 0.02123  # Blindly derived in Stage 2: 0.42 * SD_pilot(E0)
_ZENODO_DOI_RE = re.compile(r"^10\.5281/zenodo\.\d+$")

EXPERIMENTAL_ARMS_V4: tuple[str, ...] = (
    "A01_E0_clonal",          # Smooth single-task control — Clonal
    "A02_E0_recomb",          # Smooth single-task control — Natural Fiedler Subgraph Crossover (isogamous)
    "A03_E1_clonal",          # Sympatric multi-task world — Clonal
    "A04_E1_recomb",          # Sympatric multi-task world — Natural Fiedler Subgraph Crossover (Gatekeeper P1)
    "A05_E1_headless",        # Sympatric multi-task world — Headless-Chicken macromutation control (Jones 1995)
    "A06_E2_clonal",          # 4-Biome regional world (local migration m) — Clonal
    "A07_E2_recomb",          # 4-Biome regional world (local migration m, local mating) — Subgraph Crossover
    "A08_E1_rat_clonal",      # Sympatric + Haigh irreversible mutational load — Clonal (extinction allowed)
    "A09_E1_rat_recomb",      # Sympatric + Haigh irreversible mutational load — Subgraph Crossover (Gatekeeper P2)
    "A10_E2_unaligned",       # 4-Biome — Unaligned index-cut Subgraph Crossover (no functional matching pi)
    "A11_E2_blend",           # 4-Biome — Functionally aligned 50:50 homologous weight blending
    "A12_E2_aniso_rnd",       # 4-Biome — Female x Male random local mating + Subgraph Crossover (1x cost)
    "A13_E2_mate_nosex",      # 4-Biome — Female x Male observable mate choice, 50/50 maternal/paternal clone (1x cost)
    "A14_E2_mate_1x",         # 4-Biome — Female x Male observable mate choice + Subgraph Crossover (1x cost)
    "A15_E2_mate_2x",         # 4-Biome — Female x Male observable mate choice + Subgraph Crossover (2x cost of males)
    "A16_E2_hebb_clonal",     # 4-Biome — Clonal with heritable 3-factor local Hebbian plasticity
    "A17_E2_hebb_recomb",     # 4-Biome — Subgraph Crossover with heritable 3-factor local Hebbian plasticity
)


def derive_seed(namespace: str, world_seed: int, step_or_gen: int = 0) -> int:
    """Deterministic SHA-256 31-bit integer seed derivation."""
    payload = f"chiasma_v4::{namespace}::{int(world_seed)}::{int(step_or_gen)}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], byteorder="little") & 0x7FFFFFFF


def is_holdout_unlocked(unlock_file: Path | None = None) -> tuple[bool, str]:
    """Checks whether `HOLDOUT_WORLD_SEEDS` are unlocked via a minted Zenodo Preregistration DOI certificate."""
    if PREREGISTRATION_LOCKED:
        return True, "flag_locked_true"
    cert_path = unlock_file or (Path(__file__).resolve().parent.parent / "PREREGISTRATION_UNLOCK.json")
    if not cert_path.exists():
        return False, "missing_PREREGISTRATION_UNLOCK.json"
    try:
        payload = json.loads(cert_path.read_text(encoding="utf-8"))
        doi = str(payload.get("preregistration_doi", "")).strip()
        if _ZENODO_DOI_RE.match(doi):
            return True, doi
        return False, f"invalid_zenodo_doi:{doi!r}"
    except Exception as exc:
        return False, f"invalid_certificate:{exc}"


def assert_seed_allowed(world_seed: int, unlock_file: Path | None = None) -> None:
    if world_seed in HOLDOUT_WORLD_SEEDS:
        ok, reason = is_holdout_unlocked(unlock_file=unlock_file)
        if not ok:
            raise RuntimeError(
                f"Holdout world seed {world_seed} is strictly locked until Stage-3 public preregistration "
                f"DOI certificate is recorded ({reason})."
            )


def detect_device(prefer_cuda: bool = True) -> dict[str, Any]:
    if prefer_cuda and torch.cuda.is_available():
        dev = torch.device("cuda", 0)
        props = torch.cuda.get_device_properties(0)
        return {
            "backend": "cuda",
            "device": dev,
            "device_str": str(dev),
            "name": torch.cuda.get_device_name(0),
            "total_vram_mb": round(props.total_memory / (1024 * 1024), 1),
        }
    dev = torch.device("cpu")
    return {
        "backend": "cpu",
        "device": dev,
        "device_str": "cpu",
        "name": "cpu",
        "total_vram_mb": 0.0,
    }


@dataclass(frozen=True)
class ChiasmaConfig:
    # Population & geography
    max_pop_per_world: int = 128          # B_max = 128 (4 regions x 32 carrying capacity)
    num_regions: int = 4
    migration_rate: float = 0.06          # Per-generation local ring migration in E2

    # Neural substrate (free topology evolution within fixed capacity ceiling)
    obs_dim: int = 14                     # Standardized undistorted sensors (zero V5 distortion confound)
    act_dim: int = 2                      # Continuous 2D thrust (u_x, u_y) in [-1, 1]^2
    max_hidden: int = 64                  # Capacity ceiling N_hid = 64
    init_active_hidden: int = 4           # Minimal sparse founder topology at G = 0
    init_edge_density: float = 0.35       # Sparse initial wiring on active nodes

    # Arena & life cycle
    arena_half_size: float = 6.0
    ticks_per_generation: int = 64        # Covers full summer/autumn/winter/spring seasonal cycle
    dt: float = 0.32
    drag: float = 0.70
    max_thrust: float = 1.45              # Max forward/reverse speed scale; act[1] controls angular turn rate

    # Metabolic energy balance (net energy includes structural maintenance cost)
    birth_energy: float = 1.00
    e0_food_yield: float = 0.038          # Epistasis-free E0 resource scaling knob matched blindly to E1/E2 clonal band
    basal_cost_per_tick: float = 0.0032
    motor_cost_coeff: float = 0.0018
    node_cost_per_tick: float = 0.00008   # Metabolic cost per active hidden neuron per tick
    edge_cost_per_tick: float = 0.000012  # Metabolic cost per active synapse per tick

    # Dynamic energy-regulated demography (variable N in [0, max_pop_per_world])
    repro_energy_threshold: float = 0.35
    base_fecundity_f0: float = 2.60       # Per-capita max expected offspring at low density (halved per capita in 2x male cost)
    max_offspring_per_parent: int = 6     # Identical cap for clonal parents and sexual individuals
    tournament_k: int = 3                 # Identical k_tour = 3 for clonal parent and both sexual parents

    # Per-offspring mutation rates (strictly identical across clonal and sexual arms)
    weight_mut_prob_per_offspring: float = 0.75
    weight_mut_sigma: float = 0.085
    add_edge_prob: float = 0.12
    prune_edge_prob: float = 0.12
    dup_node_prob: float = 0.045          # Exact function-preserving recurrent + Hebbian node duplication
    deactivate_node_prob: float = 0.030
    min_active_hidden: int = 2

    # Crossover parameters
    crossover_prob: float = 0.80          # p_cx = 0.80 (20% single-parent inheritance limits recombination load)
    probe_steps: int = 16                 # Single-pass multi-context functional signature probe length

    # Haigh irreversible mutational load (64 fixed Mendelian subunits: signal damping + ATP conversion loss, bounded weights)
    synaptic_weight_limit: float = 2.50   # Physiological conductance saturation (prevents infinite weight inflation)
    ratchet_u_per_offspring: float = 0.085
    ratchet_s_damping: float = 0.012      # Per-subunit I/O receptor damping
    ratchet_atp_damping: float = 0.0035   # Per-defect mitochondrial ATP foraging conversion loss (1 - s_atp)^K

    # Local 3-factor Hebbian plasticity (forward-only, zero autograd)
    hebb_decay: float = 0.92              # Bounded fast-weight decay (no per-edge hard clamp -> exact duplication invariance)
    hebb_eta_max: float = 0.035           # Maximum magnitude of heritable plasticity coefficients
