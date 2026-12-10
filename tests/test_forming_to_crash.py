"""Unit tests for Forming-to-Crash initial state, /INISHE export, and tailor-tempered hot stamping."""

from pathlib import Path

import numpy as np

from cfk.forming.stamping_state import build_forming_state
from cfk.io.radioss_reader import simulate_physics_trajectory
from cfk.mesh.crashbox_assembly import build_crashbox_assembly
from cfk.mesh.radioss_writer import write_radioss_deck
from cfk.schemas import DoEConfig, SimulationParameters
from cfk.tokenize.connector_graph import build_tokenized_assembly


def test_stamping_and_tailor_tempered_fields_and_radioss_sta_export(tmp_path: Path) -> None:
    cfg = DoEConfig(n_id_samples=2, n_ood_per_regime=0)
    mesh = build_crashbox_assembly(cfg.geometry)
    params = SimulationParameters(
        run_id="run_stamped_tt",
        split="ood",
        regime="ood_stamped_tailor_tempered",
        box_thickness_mm=2.0,
        beam_thickness_mm=2.2,
        yield_stress_mpa=350.0,
        hardening_modulus_mpa=600.0,
        biquad_c2_shear=0.35,
        biquad_c3_uniaxial=0.30,
        biquad_c4_plane_strain=0.16,
        forming_thinning_max=0.20,
        tailor_tempered_gradient=0.95,
        weld_failure_force_kn=12.0,
        impact_velocity_ms=13.5,
        impact_angle_deg=1.0,
        impactor_mass_kg=220.0,
    )

    forming = build_forming_state(mesh, params, cfg.geometry)
    box_mask = np.isin(mesh.node_part_ids, [1, 2])
    assert forming.has_forming_history is True
    # Significant thinning in bend radii (< -12%) and positive pre-strain/pre-damage
    assert float(np.min(forming.thinning_ratio_node[box_mask])) < -0.14
    assert float(np.max(forming.initial_epsp_node[box_mask])) > 0.15
    assert float(np.max(forming.initial_damage_node[box_mask])) > 0.25

    # Tailor-tempered hot stamping: rear zone (x < 60 mm) has much higher martensite than front (x > 180 mm)
    rear_box = box_mask & (mesh.nodes[:, 0] < 60.0)
    front_box = box_mask & (mesh.nodes[:, 0] > 180.0)
    assert float(np.mean(forming.martensite_fraction_node[rear_box])) > 0.80
    assert float(np.mean(forming.martensite_fraction_node[front_box])) < 0.30
    assert float(np.mean(forming.effective_yield_node_mpa[rear_box])) > float(
        np.mean(forming.effective_yield_node_mpa[front_box]) + 350.0
    )

    # Verify OpenCourant Starter includes crashbox_forming.sta and emits /INISHE/THICK/ & /INISHE/EPSP/
    starter, _ = write_radioss_deck(mesh, params, cfg, tmp_path / params.run_id)
    sta_file = tmp_path / params.run_id / "crashbox_forming.sta"
    assert "#include crashbox_forming.sta" in starter.read_text(encoding="utf-8")
    assert sta_file.exists()
    sta_txt = sta_file.read_text(encoding="utf-8")
    assert "/INISHE/THICK/" in sta_txt
    assert "/INISHE/EPSP/" in sta_txt

    # Verify enriched 12-dim geodesic patch tokens preserve local thinning & pre-damage extremes
    traj = simulate_physics_trajectory(mesh, params, cfg)
    tok = build_tokenized_assembly(mesh, target_nodes_per_patch=24)
    feats = tok.encode_trajectory_tokens(traj)["static_patch_feat"]
    assert feats.shape[1] == 12
    # t0_min (col 5) must be strictly <= t0_mean (col 4) and D0_max (col 8) > 0 on box patches
    assert np.all(feats[:, 5] <= feats[:, 4] + 1e-6)
    assert float(np.max(feats[:, 8])) > 0.20
