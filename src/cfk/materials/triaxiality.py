"""Stress-triaxiality-dependent ductile fracture (OpenRadioss /FAIL/BIQUAD & generalized damage models).

Why this matters for crash foundation models:
Public CCSA/NHTSA full-vehicle decks (used in Crashtral V1) rely predominantly on isotropic
plasticity (*MAT_024) without stress-state-dependent fracture cards. In OEM crashworthiness,
AHSS/UHSS grades (DP600, DP980, Usibor 1500P, AA6061 — cf. https://materialmap.net/) fail at
drastically different plastic strains depending on stress triaxiality eta = sigma_m / sigma_vM,
with a sharp ductility minimum near plane-strain tension (eta ~ 0.577).

This module implements the exact two-parabola OpenRadioss /FAIL/BIQUAD locus:
  - c1: Uniaxial compression (eta = -1/3)
  - c2: Pure shear           (eta =  0.0)
  - c3: Uniaxial tension     (eta = +1/3)
  - c4: Plane-strain tension (eta = +1/sqrt(3) ~ 0.577)
  - c5: Equibiaxial tension  (eta = +2/3)
with linear damage accumulation D = sum(d_eps_p / eps_f(eta)) and mesh-size regularization.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

ETA_COMPRESSION = -1.0 / 3.0
ETA_SHEAR = 0.0
ETA_UNIAXIAL = 1.0 / 3.0
ETA_PLANE_STRAIN = 1.0 / np.sqrt(3.0)  # ~ 0.57735
ETA_BIAXIAL = 2.0 / 3.0


@dataclass(frozen=True)
class BiQuadFractureCard:
    """OpenRadioss /FAIL/BIQUAD fracture parameters (M-Flag=0, user-defined c1..c5)."""

    name: str
    c1_compression: float
    c2_shear: float
    c3_uniaxial: float
    c4_plane_strain: float
    c5_biaxial: float
    el_ref_mm: float = 10.0  # Reference characteristic shell length for mesh regularization

    @classmethod
    def from_key_strains(
        cls,
        c2_shear: float,
        c3_uniaxial: float,
        c4_plane_strain: float,
        el_ref_mm: float = 10.0,
        name: str = "Parametric_BIQUAD",
    ) -> BiQuadFractureCard:
        """Construct a physically consistent 5-point BiQuad card from (c2, c3, c4)."""
        # Compression ductility is substantially higher due to void closure; biaxial > plane strain
        c1 = max(c3_uniaxial * 2.1, c2_shear * 1.9, 0.55)
        c5 = max(c4_plane_strain * 1.28, min(c3_uniaxial * 0.92, c4_plane_strain + 0.08))
        return cls(
            name=name,
            c1_compression=round(float(c1), 4),
            c2_shear=round(float(c2_shear), 4),
            c3_uniaxial=round(float(c3_uniaxial), 4),
            c4_plane_strain=round(float(c4_plane_strain), 4),
            c5_biaxial=round(float(c5), 4),
            el_ref_mm=el_ref_mm,
        )


# Representative open-literature / materialmap.net-style automotive alloy benchmarks
MATERIAL_PRESETS: dict[str, BiQuadFractureCard] = {
    "DC04_mild_steel": BiQuadFractureCard("DC04_mild_steel", 1.10, 0.58, 0.52, 0.36, 0.46, 10.0),
    "DP600_AHSS": BiQuadFractureCard("DP600_AHSS", 0.85, 0.42, 0.36, 0.24, 0.32, 10.0),
    "DP980_AHSS": BiQuadFractureCard("DP980_AHSS", 0.65, 0.30, 0.24, 0.14, 0.20, 10.0),
    "Usibor1500_PHS": BiQuadFractureCard("Usibor1500_PHS", 0.48, 0.20, 0.16, 0.085, 0.12, 10.0),
    "AA6061_T6": BiQuadFractureCard("AA6061_T6", 0.70, 0.26, 0.22, 0.13, 0.18, 10.0),
}


def _fit_parabola(
    x0: float, y0: float, x1: float, y1: float, x2: float, y2: float
) -> tuple[float, float, float]:
    """Fit exact quadratic a*x^2 + b*x + c passing through three (eta, eps_f) points."""
    mat = np.array(
        [
            [x0 * x0, x0, 1.0],
            [x1 * x1, x1, 1.0],
            [x2 * x2, x2, 1.0],
        ],
        dtype=np.float64,
    )
    rhs = np.array([y0, y1, y2], dtype=np.float64)
    a, b, c = np.linalg.solve(mat, rhs)
    return float(a), float(b), float(c)


def biquad_failure_strain(
    triaxiality: NDArray[np.float64],
    card: BiQuadFractureCard,
    element_size_mm: float | None = None,
) -> NDArray[np.float64]:
    """Evaluate the OpenRadioss /FAIL/BIQUAD two-parabola fracture strain locus eps_f(eta).

    Includes optional characteristic element length regularization:
        scale = clip(sqrt(el_ref / el_size), 0.75, 1.35)
    """
    eta = np.asarray(triaxiality, dtype=np.float64)
    eta_clamped = np.clip(eta, ETA_COMPRESSION, 0.85)

    a1, b1, c1 = _fit_parabola(
        ETA_COMPRESSION,
        card.c1_compression,
        ETA_SHEAR,
        card.c2_shear,
        ETA_UNIAXIAL,
        card.c3_uniaxial,
    )
    a2, b2, c2 = _fit_parabola(
        ETA_UNIAXIAL,
        card.c3_uniaxial,
        ETA_PLANE_STRAIN,
        card.c4_plane_strain,
        ETA_BIAXIAL,
        card.c5_biaxial,
    )

    branch_low = a1 * (eta_clamped**2) + b1 * eta_clamped + c1
    branch_high = a2 * (eta_clamped**2) + b2 * eta_clamped + c2
    eps_f = np.where(eta_clamped <= ETA_UNIAXIAL, branch_low, branch_high)

    # Regularize fracture strain for mesh density relative to reference coupon length
    if element_size_mm is not None and element_size_mm > 0.0:
        reg_scale = float(np.clip(np.sqrt(card.el_ref_mm / element_size_mm), 0.75, 1.35))
        eps_f = eps_f * reg_scale

    # Enforce physical lower bound to prevent division by zero in damage accumulation
    min_floor = max(0.03, 0.65 * card.c4_plane_strain)
    return np.asarray(np.maximum(eps_f, min_floor), dtype=np.float64)


def compute_incremental_damage(
    plastic_strain: NDArray[np.float64],
    triaxiality: NDArray[np.float64],
    card: BiQuadFractureCard,
    element_size_mm: float | None = None,
) -> NDArray[np.float64]:
    """Integrate linear BiQuad damage D(t, n) = sum_k max(d_eps_p, 0) / eps_f(eta) in [0, 1]."""
    eps_p = np.asarray(plastic_strain, dtype=np.float64)
    eta = np.asarray(triaxiality, dtype=np.float64)
    if eps_p.shape != eta.shape or eps_p.ndim != 2:
        raise ValueError("plastic_strain and triaxiality must have identical 2D shape (T, N)")

    n_t, n_nodes = eps_p.shape
    damage = np.zeros((n_t, n_nodes), dtype=np.float64)
    eps_f = biquad_failure_strain(eta, card, element_size_mm=element_size_mm)

    for ti in range(1, n_t):
        d_eps = np.maximum(0.0, eps_p[ti] - eps_p[ti - 1])
        # Midpoint triaxiality fracture strain over the step
        eps_f_mid = 0.5 * (eps_f[ti - 1] + eps_f[ti])
        damage[ti] = np.clip(damage[ti - 1] + d_eps / np.maximum(eps_f_mid, 1e-4), 0.0, 1.0)
    return damage
