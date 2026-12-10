"""Unit tests for OpenRadioss /FAIL/BIQUAD stress-triaxiality fracture locus and damage integration."""

import numpy as np

from cfk.materials.triaxiality import (
    ETA_BIAXIAL,
    ETA_COMPRESSION,
    ETA_PLANE_STRAIN,
    ETA_SHEAR,
    ETA_UNIAXIAL,
    MATERIAL_PRESETS,
    biquad_failure_strain,
    compute_incremental_damage,
)


def test_biquad_locus_interpolates_all_five_triaxiality_anchor_points() -> None:
    card = MATERIAL_PRESETS["DP980_AHSS"]
    etas = np.array(
        [ETA_COMPRESSION, ETA_SHEAR, ETA_UNIAXIAL, ETA_PLANE_STRAIN, ETA_BIAXIAL],
        dtype=np.float64,
    )
    vals = biquad_failure_strain(etas, card)

    expected = np.array(
        [
            card.c1_compression,
            card.c2_shear,
            card.c3_uniaxial,
            card.c4_plane_strain,
            card.c5_biaxial,
        ]
    )
    np.testing.assert_allclose(vals, expected, atol=1e-6)
    # Plane-strain ductility must be the local minimum for AHSS sheet metal
    assert vals[3] < vals[2] and vals[3] < vals[4]


def test_biquad_damage_is_monotonic_and_triggers_faster_for_brittle_uhss() -> None:
    n_t = 12
    eps_p = np.linspace(0.0, 0.22, n_t)[:, None] * np.ones((1, 4))
    # Node 0: compression (-1/3), Node 1: shear (0), Node 2: uniaxial (+1/3), Node 3: plane strain (+0.577)
    eta = np.broadcast_to(
        np.array([ETA_COMPRESSION, ETA_SHEAR, ETA_UNIAXIAL, ETA_PLANE_STRAIN]),
        (n_t, 4),
    ).copy()

    d_mild = compute_incremental_damage(eps_p, eta, MATERIAL_PRESETS["DC04_mild_steel"])
    d_uhss = compute_incremental_damage(eps_p, eta, MATERIAL_PRESETS["Usibor1500_PHS"])

    # Irreversibility: damage never decreases in time
    assert float(np.min(np.diff(d_mild, axis=0))) >= -1e-12
    assert float(np.min(np.diff(d_uhss, axis=0))) >= -1e-12

    # Plane-strain tension (col 3) reaches fracture D=1.0 under Usibor 1500P while DC04 stays intact
    assert d_uhss[-1, 3] >= 0.99
    assert d_mild[-1, 3] < 0.70
    # Compression (col 0) accumulates much less damage than plane-strain tension (col 3)
    assert d_uhss[-1, 0] < d_uhss[-1, 3]
