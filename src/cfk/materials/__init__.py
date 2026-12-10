"""Stress-triaxiality-dependent ductile fracture modeling (/FAIL/BIQUAD & GISSMO alignment)."""

from cfk.materials.triaxiality import (
    MATERIAL_PRESETS,
    BiQuadFractureCard,
    biquad_failure_strain,
    compute_incremental_damage,
)

__all__ = [
    "MATERIAL_PRESETS",
    "BiQuadFractureCard",
    "biquad_failure_strain",
    "compute_incremental_damage",
]
