"""Unit tests for procedural crash-box assembly mesh and OpenRadioss/OpenCourant deck writer."""

from pathlib import Path

import numpy as np

from cfk.doe.sampler import sample_doe_parameters
from cfk.mesh.crashbox_assembly import build_crashbox_assembly
from cfk.mesh.radioss_writer import write_radioss_deck
from cfk.schemas import DoEConfig, GeometryConfig


def test_crashbox_assembly_topology_and_connectors() -> None:
    cfg = GeometryConfig(element_size_mm=12.0)
    mesh = build_crashbox_assembly(cfg)

    assert mesh.n_nodes > 200
    assert mesh.n_elements > 150
    assert mesh.n_connectors >= 20
    assert int(mesh.quads.min()) >= 0
    assert int(mesh.quads.max()) < mesh.n_nodes
    assert set(np.unique(mesh.element_part_ids).tolist()) == {1, 2, 3, 4}

    # Verify connectors link nodes on distinct parts
    for conn in mesh.connectors:
        assert conn.part_i != conn.part_j
        assert 0 <= conn.node_i < mesh.n_nodes
        assert 0 <= conn.node_j < mesh.n_nodes

    mass_kg = mesh.estimate_structural_mass_kg(box_thickness_mm=1.8, beam_thickness_mm=2.2)
    assert 0.5 < mass_kg < 8.0


def test_radioss_deck_writer_emits_valid_keywords(tmp_path: Path) -> None:
    doe_cfg = DoEConfig(n_id_samples=2, n_ood_per_regime=0)
    mesh = build_crashbox_assembly(doe_cfg.geometry)
    params = sample_doe_parameters(doe_cfg)[0]

    starter, engine = write_radioss_deck(mesh, params, doe_cfg, tmp_path / params.run_id)
    assert starter.exists()
    assert engine.exists()
    assert (tmp_path / params.run_id / "params.json").exists()

    starter_txt = starter.read_text(encoding="utf-8")
    for kw in (
        "#RADIOSS STARTER",
        "/BEGIN",
        "/MAT/PLAS_JOHNS/1",
        "/FAIL/BIQUAD/1",
        "/PROP/SHELL/1",
        "/PROP/TYPE13/101",
        "/NODE",
        "/SHELL/1",
        "/SPRING/101",
        "/INTER/TYPE7/1",
        "/RWALL/PLANE/1",
        "/TH/RWALL/2",
        "/TH/SPRING/3",
        "/END",
    ):
        assert kw in starter_txt

    engine_txt = engine.read_text(encoding="utf-8")
    for kw in (
        "/RUN/",
        "/DT/NODA/CST/0",
        "/ANIM/DT",
        "/ANIM/SHELL/EPSP/ALL",
        "/ANIM/ELEM/VONM",
        "/ANIM/SHELL/DAMG/MEAN",
        "/RFILE/2",
    ):
        assert kw in engine_txt
    assert "/STOP" not in engine_txt
