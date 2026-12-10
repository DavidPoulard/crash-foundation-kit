"""Unit tests for surrogate physics-consistency audit and crashworthiness KPIs."""

import copy

from cfk.doe.sampler import sample_doe_parameters
from cfk.eval.kpis import compute_crash_kpis
from cfk.eval.physics_audit import audit_predicted_physics
from cfk.io.radioss_reader import simulate_physics_trajectory
from cfk.mesh.crashbox_assembly import build_crashbox_assembly
from cfk.schemas import DoEConfig, OODRegimeConfig


def test_physics_audit_passes_clean_trajectory_and_catches_violations() -> None:
    cfg = DoEConfig(
        n_id_samples=2,
        n_ood_per_regime=1,
        ood_regimes=[
            OODRegimeConfig(
                name="ood_oblique",
                description="Oblique buckling",
                overrides={"impact_angle_deg": (15.0, 18.0)},
            )
        ],
    )
    mesh = build_crashbox_assembly(cfg.geometry)
    samples = sample_doe_parameters(cfg)

    clean_traj = simulate_physics_trajectory(mesh, samples[0], cfg)
    audit_ok = audit_predicted_physics(mesh, clean_traj)
    assert audit_ok.passed is True

    # Inject non-physical ML artifacts: negative plastic strain + clamped plate drift + stress spike
    broken = copy.deepcopy(clean_traj)
    broken.plastic_strain[:, :50] = -0.15
    broken.disp_mm[-1, mesh.clamped_node_ids, 0] = 6.5
    broken.von_mises_mpa[:, :50] = 2500.0
    audit_bad = audit_predicted_physics(mesh, broken)

    assert audit_bad.passed is False
    assert audit_bad.backing_plate_drift_mm > 5.0
    assert len(audit_bad.warnings) >= 3

    # Oblique impact classifies as global buckling vs ID axial folding
    id_kpis = compute_crash_kpis(mesh, clean_traj)
    ood_traj = simulate_physics_trajectory(mesh, samples[-1], cfg)
    ood_kpis = compute_crash_kpis(mesh, ood_traj)
    assert id_kpis.deformation_mode == "axial_folding"
    assert ood_kpis.deformation_mode == "global_buckling"
