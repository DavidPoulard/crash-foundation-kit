"""End-to-end FEA-vs-Surrogate evaluation & ID-vs-OOD regime benchmarking."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from cfk.eval.cora import compute_cora
from cfk.eval.iso18571 import compute_iso18571
from cfk.eval.kpis import compute_crash_kpis
from cfk.eval.physics_audit import audit_predicted_physics
from cfk.io.radioss_reader import CrashTrajectory
from cfk.mesh.crashbox_assembly import AssemblyMesh
from cfk.schemas import RunEvaluationResult


def intact_node_mask(
    mesh: AssemblyMesh,
    ref: CrashTrajectory,
    max_edge_stretch: float = 2.15,
) -> np.ndarray:
    """Return boolean mask (T, N) of intact structural nodes (excluding eroded & stretched debris).

    A node at frame `t` is intact if it belongs to at least one non-eroded, physically non-torn
    quad4 shell (all 4 edge stretch ratios l1/l0 <= max_edge_stretch) and has |u| <= 185 mm.
    This excludes both explicitly eroded elements and detached/snapped erosion-boundary debris.
    """
    n_t, n_nodes = ref.disp_mm.shape[:2]
    quads = mesh.quads
    n_e = len(quads)
    if n_e == 0:
        return np.ones((n_t, n_nodes), dtype=np.bool_)

    p0 = mesh.nodes[quads]  # (E, 4, 3)
    edge_pairs = ((0, 1), (1, 2), (2, 3), (3, 0))
    l0_edges = [
        np.maximum(np.linalg.norm(p0[:, b] - p0[:, a], axis=1), 1e-6) for a, b in edge_pairs
    ]

    mask = np.zeros((n_t, n_nodes), dtype=np.bool_)
    for ti in range(n_t):
        keep_q = np.ones(n_e, dtype=np.bool_)
        if ref.element_eroded is not None and len(ref.element_eroded[ti]) >= n_e:
            keep_q &= ~ref.element_eroded[ti, :n_e]

        deformed = mesh.nodes + ref.disp_mm[ti]
        p1 = deformed[quads]
        for (a, b), l0 in zip(edge_pairs, l0_edges, strict=True):
            l1 = np.linalg.norm(p1[:, b] - p1[:, a], axis=1)
            keep_q &= (l1 / l0) <= max_edge_stretch

        intact_q = quads[keep_q]
        if len(intact_q) > 0:
            mask[ti, intact_q.ravel()] = True
        else:
            mask[ti, :] = True

    disp_mag = np.linalg.norm(ref.disp_mm, axis=-1)
    mask &= disp_mag <= 185.0
    if not np.any(mask):
        mask[:, :] = True
    return mask


def evaluate_predictions(
    mesh: AssemblyMesh,
    ref_trajectories: list[CrashTrajectory],
    pred_trajectories: list[CrashTrajectory],
    epistemic_uncertainties_mm: dict[str, float] | None = None,
    uncertainty_escalation_mm: float = 3.5,
) -> list[RunEvaluationResult]:
    """Evaluate surrogate crash predictions against reference explicit FEA runs."""
    pred_by_id = {p.params.run_id: p for p in pred_trajectories}
    unc_map = epistemic_uncertainties_mm or {}
    results: list[RunEvaluationResult] = []

    for ref in ref_trajectories:
        rid = ref.params.run_id
        if rid not in pred_by_id:
            continue
        pred = pred_by_id[rid]

        # Field-level errors evaluated cleanly on intact structural nodes (excluding detached eroded debris)
        intact = intact_node_mask(mesh, ref)
        disp_err = np.linalg.norm(pred.disp_mm - ref.disp_mm, axis=-1)  # (T, N)
        nodal_rmse = float(np.sqrt(np.mean(disp_err[intact] ** 2)))
        nodal_max = float(np.max(disp_err[intact]))
        eps_mae = float(np.mean(np.abs(pred.plastic_strain - ref.plastic_strain)[intact]))
        vm_mae = float(np.mean(np.abs(pred.von_mises_mpa - ref.von_mises_mpa)[intact]))

        # Time-history correlation (ISO/TS 18571 & CORA)
        f_iso = compute_iso18571(ref.rwall_force_kn, pred.rwall_force_kn, time_ms=ref.time_th_ms)
        f_cora = compute_cora(ref.rwall_force_kn, pred.rwall_force_kn)
        e_iso = compute_iso18571(
            ref.internal_energy_j, pred.internal_energy_j, time_ms=ref.time_th_ms
        )

        # Structural crashworthiness KPIs
        ref_kpis = compute_crash_kpis(mesh, ref)
        pred_kpis = compute_crash_kpis(mesh, pred)
        intrusion_err = abs(pred_kpis.max_intrusion_mm - ref_kpis.max_intrusion_mm)
        pcf_rel = (
            abs(pred_kpis.peak_crushing_force_kn - ref_kpis.peak_crushing_force_kn)
            / max(ref_kpis.peak_crushing_force_kn, 1e-6)
            * 100.0
        )
        sea_rel = (
            abs(
                pred_kpis.specific_energy_absorption_kj_kg
                - ref_kpis.specific_energy_absorption_kj_kg
            )
            / max(ref_kpis.specific_energy_absorption_kj_kg, 1e-6)
            * 100.0
        )
        mode_match = ref_kpis.deformation_mode == pred_kpis.deformation_mode

        # Physics consistency audit
        audit = audit_predicted_physics(mesh, pred)
        unc_mm = float(unc_map.get(rid, 0.0))

        # Inference-time AI+FEA escalation gate (strictly zero ground-truth leakage):
        # triggers explicit FEA solely from ensemble epistemic uncertainty or surrogate physics audit failure.
        escalate = (unc_mm >= uncertainty_escalation_mm) or (not audit.passed)

        results.append(
            RunEvaluationResult(
                run_id=rid,
                split=ref.params.split,
                regime=ref.params.regime,
                nodal_rmse_mm=round(nodal_rmse, 3),
                nodal_max_error_mm=round(nodal_max, 3),
                plastic_strain_mae=round(eps_mae, 5),
                von_mises_mae_mpa=round(vm_mae, 2),
                intrusion_abs_error_mm=round(intrusion_err, 3),
                pcf_rel_error_pct=round(pcf_rel, 2),
                sea_rel_error_pct=round(sea_rel, 2),
                force_iso18571=f_iso,
                force_cora=f_cora,
                energy_iso18571=e_iso,
                ref_kpis=ref_kpis,
                pred_kpis=pred_kpis,
                mode_match=mode_match,
                physics_audit=audit,
                epistemic_uncertainty_mm=round(unc_mm, 3),
                escalate_to_fea=escalate,
            )
        )

    return results


def summarize_by_regime(results: list[RunEvaluationResult]) -> dict[str, dict[str, Any]]:
    """Aggregate evaluation metrics per physical regime (ID vs each OOD stress-test)."""
    grouped: dict[str, list[RunEvaluationResult]] = defaultdict(list)
    for r in results:
        grouped[r.regime].append(r)

    summary: dict[str, dict[str, Any]] = {}
    for regime, items in sorted(grouped.items()):
        summary[regime] = {
            "n_runs": len(items),
            "mean_nodal_rmse_mm": round(float(np.mean([i.nodal_rmse_mm for i in items])), 3),
            "mean_von_mises_mae_mpa": round(
                float(np.mean([i.von_mises_mae_mpa for i in items])), 2
            ),
            "mean_plastic_strain_mae": round(
                float(np.mean([i.plastic_strain_mae for i in items])), 5
            ),
            "mean_intrusion_err_mm": round(
                float(np.mean([i.intrusion_abs_error_mm for i in items])), 3
            ),
            "mean_force_iso18571": round(
                float(np.mean([i.force_iso18571.overall for i in items])), 4
            ),
            "mean_force_cora": round(float(np.mean([i.force_cora.overall for i in items])), 4),
            "mean_energy_iso18571": round(
                float(np.mean([i.energy_iso18571.overall for i in items])), 4
            ),
            "mode_accuracy_pct": round(
                float(np.mean([1.0 if i.mode_match else 0.0 for i in items])) * 100.0, 1
            ),
            "physics_pass_pct": round(
                float(np.mean([1.0 if i.physics_audit.passed else 0.0 for i in items])) * 100.0, 1
            ),
            "mean_epistemic_unc_mm": round(
                float(np.mean([i.epistemic_uncertainty_mm for i in items])), 3
            ),
            "fea_escalation_rate_pct": round(
                float(np.mean([1.0 if i.escalate_to_fea else 0.0 for i in items])) * 100.0, 1
            ),
        }
    return summary
