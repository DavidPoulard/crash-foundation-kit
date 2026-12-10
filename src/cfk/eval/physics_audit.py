"""Physics-consistency audit for neural crash surrogate field predictions.

Catches non-physical ML artifacts that low nodal MSE fails to reveal:
  1. Negative equivalent plastic strain (violates irreversibility)
  2. von Mises stress exceeding constitutive flow-stress envelope
  3. Drift on clamped boundary nodes (violates Dirichlet SPC boundary conditions)
  4. Unphysical element edge stretch (mesh tearing / inversion artifacts)
"""

from __future__ import annotations

import numpy as np

from cfk.io.radioss_reader import CrashTrajectory
from cfk.mesh.crashbox_assembly import AssemblyMesh
from cfk.schemas import PhysicsAuditResult


def audit_predicted_physics(
    mesh: AssemblyMesh,
    pred: CrashTrajectory,
    max_backing_drift_mm: float = 0.5,
    max_stretch_limit: float = 1.65,
) -> PhysicsAuditResult:
    """Run physical-plausibility checks on predicted displacement, stress, and strain fields."""
    warnings: list[str] = []

    # 1. Plastic strain non-negativity
    neg_eps_frac = float(np.mean(pred.plastic_strain < -1e-4))
    if neg_eps_frac > 0.005:
        warnings.append(
            f"Negative plastic strain predicted on {neg_eps_frac * 100:.2f}% of entries"
        )

    # 2. Constitutive stress-strain envelope (allows tailor-tempered martensite up to ~1250 MPa)
    ep_pos = np.maximum(pred.plastic_strain, 0.0)
    eff_yield_cap = (
        max(pred.params.yield_stress_mpa * 1.15, 1250.0)
        if pred.params.tailor_tempered_gradient > 0.05
        else pred.params.yield_stress_mpa * 1.15
    )
    sigma_env = 1.15 * (eff_yield_cap + pred.params.hardening_modulus_mpa * (ep_pos**0.45) + 40.0)
    yield_viol_frac = float(np.mean(pred.von_mises_mpa > sigma_env))
    if yield_viol_frac > 0.01:
        warnings.append(
            f"von Mises stress exceeds constitutive envelope on {yield_viol_frac * 100:.2f}% of entries"
        )

    # 2b. Damage irreversibility & forming-state floor check (D >= D0 and non-decreasing in time)
    dmg_mono_viol_frac = 0.0
    if pred.damage is not None and pred.damage.shape[0] >= 2:
        dd = np.diff(pred.damage, axis=0)
        out_of_bounds = (pred.damage < -1e-3) | (pred.damage > 1.05)
        floor_viol = (
            float(np.mean(pred.damage < (pred.initial_damage[None, :] - 5e-3)))
            if pred.initial_damage is not None
            else 0.0
        )
        dmg_mono_viol_frac = float(max(np.mean(dd < -5e-3), np.mean(out_of_bounds), floor_viol))
        if dmg_mono_viol_frac > 0.01:
            warnings.append(
                f"Irreversible damage monotonicity/bounds violated on {dmg_mono_viol_frac * 100:.2f}% of entries"
            )

    # 3. Clamped rear backing plate boundary-condition drift
    clamped = mesh.clamped_node_ids
    if len(clamped) > 0:
        drift_norms = np.linalg.norm(pred.disp_mm[:, clamped, :], axis=-1)
        backing_drift_mm = float(np.max(drift_norms))
    else:
        backing_drift_mm = 0.0
    if backing_drift_mm > max_backing_drift_mm:
        warnings.append(
            f"Clamped backing plate drifted by {backing_drift_mm:.2f} mm (limit {max_backing_drift_mm:.2f} mm)"
        )

    # 4. Maximum shell edge stretch ratio in deformed final configuration
    final_pos = mesh.nodes + pred.disp_mm[-1]
    edges_a = mesh.quads[:, [0, 1, 2, 3]].ravel()
    edges_b = mesh.quads[:, [1, 2, 3, 0]].ravel()
    l0 = np.linalg.norm(mesh.nodes[edges_b] - mesh.nodes[edges_a], axis=1)
    l1 = np.linalg.norm(final_pos[edges_b] - final_pos[edges_a], axis=1)
    stretch_ratios = l1 / np.maximum(l0, 1e-6)
    max_stretch = float(np.percentile(stretch_ratios, 99.5))
    if max_stretch > max_stretch_limit:
        warnings.append(
            f"Unphysical shell stretch ratio (p99.5={max_stretch:.2f} > {max_stretch_limit:.2f})"
        )

    # 5. Global energy conservation check (100% inference-time valid: IE_pred <= 1.25 * KE_0)
    ke0_j = 0.5 * pred.params.impactor_mass_kg * (pred.params.impact_velocity_ms**2)
    max_ie_j = float(np.max(pred.internal_energy_j)) if len(pred.internal_energy_j) > 0 else 0.0
    if ke0_j > 0.0 and max_ie_j > 1.25 * ke0_j:
        warnings.append(
            f"Energy conservation violated: predicted IE={max_ie_j:.1f} J > 1.25 * KE_0 ({1.25 * ke0_j:.1f} J)"
        )

    return PhysicsAuditResult(
        passed=len(warnings) == 0,
        negative_plastic_strain_fraction=round(neg_eps_frac, 5),
        stress_yield_violation_fraction=round(yield_viol_frac, 5),
        damage_monotonicity_violation_fraction=round(dmg_mono_viol_frac, 5),
        backing_plate_drift_mm=round(backing_drift_mm, 4),
        max_element_stretch_ratio=round(max_stretch, 4),
        warnings=warnings,
    )
