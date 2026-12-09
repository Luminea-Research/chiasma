"""Vectorized CUDA ecological arenas (`E0`, `E1`, `E2`) and Common-Garden evaluator for Project Chiasma (V4)."""

from .arena import (
    ArenaRolloutMetrics,
    build_functional_probe_sequence,
    env_kind_from_arm,
    evaluate_common_garden,
    rollout_worlds_generation,
)

__all__ = [
    "ArenaRolloutMetrics",
    "build_functional_probe_sequence",
    "env_kind_from_arm",
    "evaluate_common_garden",
    "rollout_worlds_generation",
]
