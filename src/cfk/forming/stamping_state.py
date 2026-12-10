"""Forming-to-Crash initial state generator & OpenCourant/OpenRadioss /INISHE state-file exporter.

Models two critical industrial manufacturing-to-crash phenomena omitted by pristine CAD models:
  1. Cold-stamping history:
     - Local sheet thinning t0(x) in punch/die bend radii and crush triggers (-10% to -25%)
     - Mild flange thickening (+2% to +6%) under compressive draw-in
     - Through-thickness equivalent plastic pre-strain eps_p0(x) (5 integration points)
     - Pre-accumulated ductile damage D0(x) under plane-strain drawing (eta ~ 0.52)
  2. Tailor-tempered hot stamping (press-hardened 22MnB5 / Usibor-class steel):
     - Spatially varying martensite phase fraction f_m(x) in [0, 1] inside a single part
     - Smooth transition from a ductile front crush zone (ferrite/bainite) to a high-strength
       rear anti-intrusion zone (martensite) -> requires per-patch spatial material tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from cfk.materials.triaxiality import BiQuadFractureCard, biquad_failure_strain
from cfk.schemas import GeometryConfig, SimulationParameters

if TYPE_CHECKING:
    from cfk.mesh.crashbox_assembly import AssemblyMesh


@dataclass
class FormingState:
    """Spatial manufacturing history mapped onto the crash mesh at t = 0."""

    thickness_node_mm: NDArray[np.float64]  # (N,) initial local thickness (mm)
    thickness_elem_mm: NDArray[np.float64]  # (E,) element-averaged thickness (mm)
    thinning_ratio_node: NDArray[np.float64]  # (N,) (t0 - t_nom) / t_nom (negative = thinning)
    initial_epsp_node: NDArray[np.float64]  # (N,) mid-surface / mean pre-strain at t=0
    initial_epsp_elem_5pt: NDArray[np.float64]  # (E, 5) through-thickness pre-strain (5 IP)
    initial_damage_node: NDArray[np.float64]  # (N,) pre-accumulated BiQuad damage D0 in [0, 0.8]
    martensite_fraction_node: NDArray[np.float64]  # (N,) hot-stamping martensite fraction [0, 1]
    effective_yield_node_mpa: NDArray[np.float64]  # (N,) local work-hardened / phase-mixed yield
    has_forming_history: bool


def build_forming_state(
    mesh: AssemblyMesh,
    params: SimulationParameters,
    geom: GeometryConfig,
) -> FormingState:
    """Compute realistic spatial stamping + tailor-tempered hot-stamping fields on the crash mesh."""
    n_nodes = mesh.n_nodes
    n_elems = mesh.n_elements

    x = mesh.nodes[:, 0]
    y = mesh.nodes[:, 1]
    z = mesh.nodes[:, 2]
    part_ids = mesh.node_part_ids

    t_nom_node = np.where(
        np.isin(part_ids, [1, 2]),
        params.box_thickness_mm,
        np.where(part_ids == 3, params.beam_thickness_mm, 4.0),
    ).astype(np.float64)

    max_thin = float(np.clip(params.forming_thinning_max, 0.0, 0.35))
    tt_grad = float(np.clip(params.tailor_tempered_gradient, 0.0, 1.0))
    has_forming = (max_thin > 1e-3) or (tt_grad > 1e-3)

    thinning_ratio = np.zeros(n_nodes, dtype=np.float64)
    epsp0 = np.zeros(n_nodes, dtype=np.float64)
    d0 = np.zeros(n_nodes, dtype=np.float64)
    martensite = np.zeros(n_nodes, dtype=np.float64)

    is_box = np.isin(part_ids, [1, 2])
    half_w = geom.box_width_mm * 0.5
    half_h = geom.box_height_mm * 0.5
    xi = np.clip(x / max(geom.box_length_mm, 1.0), 0.0, 1.0)

    if max_thin > 1e-3 and np.any(is_box):
        # 1. Punch-nose radii (crown-to-web corners: |y| ~ half_w and |z| ~ half_h)
        d_punch = np.sqrt((np.abs(y) - half_w) ** 2 + (np.abs(z) - half_h) ** 2)
        punch_band = np.exp(-((d_punch / 11.0) ** 2))

        # 2. Die-entry radii (web-to-flange transition: |y| ~ half_w and |z| ~ 0)
        d_die = np.sqrt((np.abs(y) - half_w) ** 2 + (np.abs(z) - 1.0) ** 2)
        die_band = np.exp(-((d_die / 11.0) ** 2))

        # 3. Embossed crush-trigger beads along the crown
        trigger_band = np.zeros(n_nodes, dtype=np.float64)
        if geom.n_triggers > 0 and geom.trigger_depth_mm > 0.0:
            for k in range(geom.n_triggers):
                center = 0.25 + 0.5 * (k + 0.5) / geom.n_triggers
                trigger_band += np.exp(-(((xi - center) / 0.05) ** 2)) * np.exp(
                    -(((np.abs(z) - half_h) / 10.0) ** 2)
                )
        trigger_band = np.clip(trigger_band, 0.0, 1.0)

        # 4. Outer lateral flange edges experience mild compressive thickening (+3% to +6%)
        flange_edge = np.clip((np.abs(y) - (half_w + 5.0)) / 10.0, 0.0, 1.0) * np.exp(
            -(((np.abs(z) - 0.6) / 6.0) ** 2)
        )

        # Combine into local thickness strain ratio (negative = thinning, positive = thickening)
        thin_intensity = np.clip(
            0.95 * punch_band + 0.85 * die_band + 0.55 * trigger_band + 0.15,
            0.0,
            1.15,
        )
        raw_ratio = -max_thin * thin_intensity + (0.28 * max_thin) * flange_edge
        thinning_ratio[is_box] = np.clip(raw_ratio[is_box], -0.32, 0.09)

        # Equivalent plastic pre-strain via volume conservation + local bend fiber strain
        t_over_t0 = np.clip(1.0 + thinning_ratio, 0.68, 1.12)
        eps_membrane = (2.0 / np.sqrt(3.0)) * np.abs(np.log(t_over_t0))
        eps_bend = 0.25 * max_thin * np.maximum(punch_band, die_band)
        epsp0[is_box] = np.clip(eps_membrane[is_box] + eps_bend[is_box], 0.0, 0.30)

        # Pre-accumulated BiQuad damage during stamping (plane-strain drawing eta ~ 0.52)
        biquad = BiQuadFractureCard.from_key_strains(
            c2_shear=params.biquad_c2_shear,
            c3_uniaxial=params.biquad_c3_uniaxial,
            c4_plane_strain=params.biquad_c4_plane_strain,
            el_ref_mm=geom.element_size_mm,
        )
        eta_form = np.where(flange_edge > 0.4, -0.20, 0.52)
        eps_f_form = biquad_failure_strain(eta_form, biquad, element_size_mm=geom.element_size_mm)
        d0[is_box] = np.clip(epsp0[is_box] / np.maximum(eps_f_form[is_box], 0.05), 0.0, 0.72)

    # 5. Tailor-Tempered Hot Stamping (spatial martensite phase fraction along crash axis X)
    # Front crush zone (xi > 0.55): cooled slowly -> ductile ferrite/bainite (soft zone, f_m ~ 0.15)
    # Rear cabin-side zone (xi < 0.40): die-quenched -> hard martensite (f_m ~ 0.95)
    if tt_grad > 1e-3 and np.any(is_box):
        sigmoid = 1.0 / (1.0 + np.exp((xi - 0.48) / 0.075))
        martensite[is_box] = np.clip(0.15 + 0.82 * tt_grad * sigmoid[is_box], 0.0, 1.0)

    # Compute effective local initial yield stress (work-hardening + hot-stamping phase mixture)
    eff_yield = np.full(n_nodes, params.yield_stress_mpa, dtype=np.float64)
    if tt_grad > 1e-3 and np.any(is_box):
        # Soft zone (~520 MPa ferrite/bainite) -> Hard quenched zone (~1180 MPa martensite)
        phase_yield = 520.0 + 660.0 * martensite
        eff_yield[is_box] = (1.0 - tt_grad) * params.yield_stress_mpa + tt_grad * phase_yield[
            is_box
        ]
    # Add cold-stamping isotropic work-hardening boost: sigma_y_eff = sigma_y + B * eps_p0^0.45
    eff_yield[is_box] = eff_yield[is_box] + params.hardening_modulus_mpa * (epsp0[is_box] ** 0.45)

    t0_node = t_nom_node * (1.0 + thinning_ratio)

    # Map nodal forming state onto elements & 5 through-thickness integration points
    t0_elem = np.mean(t0_node[mesh.quads], axis=1)
    epsp_elem_mean = np.mean(epsp0[mesh.quads], axis=1)
    # Outer fibers (IP 1 & 5) carry slightly higher bending pre-strain than mid-surface (IP 3)
    ip_profile = np.array([1.18, 1.06, 0.88, 1.06, 1.18], dtype=np.float64)
    epsp_elem_5pt = np.clip(epsp_elem_mean[:, None] * ip_profile[None, :], 0.0, 0.35)
    assert epsp_elem_5pt.shape == (n_elems, 5)

    return FormingState(
        thickness_node_mm=t0_node,
        thickness_elem_mm=t0_elem,
        thinning_ratio_node=thinning_ratio,
        initial_epsp_node=epsp0,
        initial_epsp_elem_5pt=epsp_elem_5pt,
        initial_damage_node=d0,
        martensite_fraction_node=martensite,
        effective_yield_node_mpa=eff_yield,
        has_forming_history=has_forming,
    )


def write_radioss_forming_state(
    mesh: AssemblyMesh,
    forming: FormingState,
    sta_path: Path,
) -> Path:
    """Export native OpenCourant/OpenRadioss /INISHE/THICK/ & /INISHE/EPSP/ per hm_cfg_files specs."""
    lines: list[str] = [
        "#RADIOSS STATE INCLUDE (Forming-to-Crash Initial History)",
        "# Generated by crash-foundation-kit — exact radioss120/51 CFG column layout",
        "/INISHE/THICK/",
        "# shell_ID                                   Thick",
    ]
    # CARD("%10d%20s%20lg", shell_ID, _BLANK_, Thick)
    for elem_idx in range(mesh.n_elements):
        if int(mesh.element_part_ids[elem_idx]) not in (1, 2):
            continue
        lines.append(
            f"{elem_idx + 1:>10d}{' ' * 20}{float(forming.thickness_elem_mm[elem_idx]):>20.6E}"
        )

    lines.extend(
        [
            "/INISHE/EPSP/",
            "# shell_ID                            Ep",
        ]
    )
    # CARD("%10d%10s%20lg", shell_ID, _BLANK_, Ep)
    for elem_idx in range(mesh.n_elements):
        if int(mesh.element_part_ids[elem_idx]) not in (1, 2):
            continue
        ep_mean = float(np.mean(forming.initial_epsp_elem_5pt[elem_idx]))
        if ep_mean < 1e-5:
            continue
        lines.append(f"{elem_idx + 1:>10d}{' ' * 10}{ep_mean:>20.6E}")

    sta_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sta_path
