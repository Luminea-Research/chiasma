"""Project Chiasma (V4) — Isolated Multi-World GPU Structural Neuroevolution Testbed."""

from .config import (
    EXPERIMENTAL_ARMS_V4,
    HOLDOUT_WORLD_SEEDS,
    PILOT_WORLD_SEEDS,
    VALIDATION_SEEDS,
    ChiasmaConfig,
    derive_seed,
    detect_device,
)
from .governor import GOVERNOR_PROFILES, GovernorProfile, ResourceGovernor
from .neural.topology_net import (
    BatchedMaskedRecurrentRunner,
    GenomeBatch,
    duplicate_active_node,
)
from .simulation import (
    ArmRunSummary,
    create_world_aligned_founders,
    run_evolution_arm,
)
from .world.arena import evaluate_common_garden

__all__ = [
    "ArmRunSummary",
    "BatchedMaskedRecurrentRunner",
    "ChiasmaConfig",
    "EXPERIMENTAL_ARMS_V4",
    "GOVERNOR_PROFILES",
    "GenomeBatch",
    "GovernorProfile",
    "HOLDOUT_WORLD_SEEDS",
    "PILOT_WORLD_SEEDS",
    "ResourceGovernor",
    "VALIDATION_SEEDS",
    "create_world_aligned_founders",
    "derive_seed",
    "detect_device",
    "duplicate_active_node",
    "evaluate_common_garden",
    "run_evolution_arm",
]
