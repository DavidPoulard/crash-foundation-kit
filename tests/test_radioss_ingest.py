"""Unit tests for real OpenCourant VTK + T01 CSV ingestion into CrashTrajectory / Zarr."""

import json
from pathlib import Path

import numpy as np

from cfk.doe.sampler import sample_doe_parameters
from cfk.io.radioss_ingest import ingest_opencourant_run
from cfk.mesh.crashbox_assembly import build_crashbox_assembly
from cfk.schemas import DoEConfig


def _write_minimal_vtk(path: Path, nodes: np.ndarray, disp_x: float, n_elems: int) -> None:
    pts = nodes.copy()
    pts[:, 0] += disp_x
    lines = [
        "# vtk DataFile Version 2.0",
        "Test OpenCourant frame",
        "ASCII",
        "DATASET UNSTRUCTURED_GRID",
        f"POINTS {len(pts)} float",
    ]
    for p in pts:
        lines.append(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}")
    lines.append(f"POINT_DATA {len(pts)}")
    lines.append("SCALARS NODE_ID float 1")
    lines.append("LOOKUP_TABLE default")
    lines.extend(str(i + 1) for i in range(len(pts)))
    lines.append(f"CELL_DATA {n_elems}")
    lines.append("SCALARS 2DELEM_Von_Mises float 1")
    lines.append("LOOKUP_TABLE default")
    lines.extend(["0.35"] * n_elems)
    lines.append("SCALARS 2DELEM_Plastic_Strain_Upper float 1")
    lines.append("LOOKUP_TABLE default")
    lines.extend(["0.12"] * n_elems)
    lines.append("SCALARS EROSION_STATUS float 1")
    lines.append("LOOKUP_TABLE default")
    lines.extend(["1.0"] * n_elems)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_ingest_opencourant_run_parses_vtk_and_t01_csv(tmp_path: Path) -> None:
    cfg = DoEConfig(n_id_samples=2, n_ood_per_regime=0)
    mesh = build_crashbox_assembly(cfg.geometry)
    params = sample_doe_parameters(cfg)[0]

    rd = tmp_path / params.run_id
    rd.mkdir()
    (rd / "params.json").write_text(json.dumps(params.model_dump()), encoding="utf-8")
    (rd / "engine.log").write_text("NORMAL TERMINATION\n", encoding="utf-8")

    _write_minimal_vtk(rd / "crashboxA001.vtk", mesh.nodes, 0.0, mesh.n_elements)
    _write_minimal_vtk(rd / "crashboxA002.vtk", mesh.nodes, -45.0, mesh.n_elements)

    # Synthetic T01 CSV matching exact OpenCourant th_to_csv header names
    csv_lines = [
        "time,INTERNAL ENERGY,KINETIC ENERGY,HOURGLASS ENERGY,CONTACT ENERGY,PERCENTAGE ADDED MASS,Rigid_Wall_Force_History 1 Rigid_Impactor_Wall var 69",
        "0.0,0.0,6000.0,0.0,0.0,0.0,0.0",
        "10.0,3000.0,2900.0,0.0,100.0,0.001,550.0",
        "20.0,5500.0,300.0,0.0,200.0,0.001,1050.0",
        "35.0,5700.0,100.0,0.0,200.0,0.001,1100.0",
    ]
    (rd / "crashboxT01.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    traj = ingest_opencourant_run(rd, mesh, cfg.geometry, dt_anim_ms=5.0)
    assert traj.normal_termination is True
    assert traj.disp_mm.shape == (2, mesh.n_nodes, 3)
    assert np.allclose(traj.disp_mm[1, :, 0], -45.0, atol=1e-3)
    assert float(traj.von_mises_mpa[1].max()) > 300.0  # 0.35 GPa -> 350 MPa
    assert float(traj.internal_energy_j.max()) == 5700.0
    assert float(traj.rwall_force_kn.max()) > 40.0  # d(Impulse)/dt ~ 50-55 kN
