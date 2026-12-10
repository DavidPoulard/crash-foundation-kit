"""Industrial automotive crashworthiness KPIs extracted from 3D trajectories and TH curves."""

from __future__ import annotations

from typing import Literal

import numpy as np

from cfk.io.radioss_reader import CrashTrajectory
from cfk.mesh.crashbox_assembly import AssemblyMesh
from cfk.schemas import CrashKPIs


def classify_deformation_mode(
    mesh: AssemblyMesh,
    traj: CrashTrajectory,
) -> Literal["axial_folding", "global_buckling", "weld_unzipping", "ductile_tearing"]:
    """Classify the dominant 3D structural collapse mode from kinematics, welds & BiQuad damage."""
    final_disp = traj.disp_mm[-1]
    beam_mask = mesh.node_part_ids == 3
    box_mask = np.isin(mesh.node_part_ids, [1, 2])

    axial_intrusion = float(np.max(-final_disp[beam_mask, 0])) if np.any(beam_mask) else 1.0
    axial_intrusion = max(axial_intrusion, 1.0)

    # Lateral global sway of the crash-box centroidal axis (indicator of global Euler buckling)
    mean_abs_uy_beam = (
        float(np.abs(np.mean(final_disp[beam_mask, 1]))) if np.any(beam_mask) else 0.0
    )
    lateral_ratio = mean_abs_uy_beam / axial_intrusion

    # Vertical upper/lower flange separation (indicator of spotweld unzipping)
    upper_mask = mesh.node_part_ids == 1
    lower_mask = mesh.node_part_ids == 2
    z_sep = float(np.mean(final_disp[upper_mask, 2]) - np.mean(final_disp[lower_mask, 2]))
    flange_indices = [
        i for i, c in enumerate(mesh.connectors) if c.connector_type == "flange_spotweld"
    ]
    failed_weld_frac = (
        float(np.mean(traj.connector_failed[-1, flange_indices])) if flange_indices else 0.0
    )

    # Triaxiality-driven ductile tearing (fraction of crash-box nodes reaching BiQuad D >= 0.99)
    ductile_frac = (
        float(np.mean(traj.damage[-1, box_mask] >= 0.99))
        if (traj.damage is not None and np.any(box_mask))
        else 0.0
    )

    if lateral_ratio > 0.28:
        return "global_buckling"
    if failed_weld_frac >= 0.45 or (z_sep / axial_intrusion > 0.22 and np.any(box_mask)):
        return "weld_unzipping"
    if ductile_frac >= 0.08:
        return "ductile_tearing"
    return "axial_folding"


def compute_crash_kpis(
    mesh: AssemblyMesh,
    traj: CrashTrajectory,
) -> CrashKPIs:
    """Compute standard crashworthiness KPIs (intrusion, PCF, MCF, CFE, SEA, weld failure, mode)."""
    beam_mask = mesh.node_part_ids == 3
    back_mask = mesh.node_part_ids == 4

    # Maximum axial intrusion of bumper beam relative to rear backing plate
    if np.any(beam_mask) and np.any(back_mask):
        beam_x = np.mean(traj.disp_mm[:, beam_mask, 0], axis=1)
        back_x = np.mean(traj.disp_mm[:, back_mask, 0], axis=1)
        max_intrusion_mm = float(np.max(back_x - beam_x))
    else:
        max_intrusion_mm = float(np.max(-traj.disp_mm[:, :, 0]))
    max_intrusion_mm = max(max_intrusion_mm, 1e-3)

    pcf_kn = float(np.max(traj.rwall_force_kn))
    absorbed_kj = float(np.max(traj.internal_energy_j)) * 1e-3

    # Mean crushing force (kN) = Absorbed Energy (J) / Intrusion (mm)
    mcf_kn = float((absorbed_kj * 1000.0) / max_intrusion_mm)
    cfe = float(mcf_kn / max(pcf_kn, 1e-6))

    struct_mass_kg = mesh.estimate_structural_mass_kg(
        box_thickness_mm=traj.params.box_thickness_mm,
        beam_thickness_mm=traj.params.beam_thickness_mm,
    )
    sea_kj_kg = float(absorbed_kj / max(struct_mass_kg, 1e-6))

    flange_indices = [
        i for i, c in enumerate(mesh.connectors) if c.connector_type == "flange_spotweld"
    ]
    failed_weld_frac = (
        float(np.mean(traj.connector_failed[-1, flange_indices])) if flange_indices else 0.0
    )

    box_mask = np.isin(mesh.node_part_ids, [1, 2])
    ductile_fracture_frac = (
        float(np.mean(traj.damage[-1, box_mask] >= 0.99))
        if (traj.damage is not None and np.any(box_mask))
        else 0.0
    )

    mode = classify_deformation_mode(mesh, traj)
    return CrashKPIs(
        max_intrusion_mm=round(max_intrusion_mm, 3),
        peak_crushing_force_kn=round(pcf_kn, 3),
        mean_crushing_force_kn=round(mcf_kn, 3),
        crush_force_efficiency=round(cfe, 4),
        absorbed_energy_kj=round(absorbed_kj, 4),
        specific_energy_absorption_kj_kg=round(sea_kj_kg, 4),
        failed_weld_fraction=round(failed_weld_frac, 4),
        ductile_fracture_fraction=round(ductile_fracture_frac, 4),
        deformation_mode=mode,
    )
