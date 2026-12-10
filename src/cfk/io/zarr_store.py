"""Structured Zarr v2 dataset store for ML-ready crashworthiness trajectories."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import zarr

from cfk.io.radioss_reader import CrashTrajectory
from cfk.mesh.crashbox_assembly import AssemblyMesh, ConnectorDef
from cfk.schemas import SimulationParameters, SolverQAResult

_CONN_TYPES = ("flange_spotweld", "front_mount", "rear_mount")


def save_dataset_zarr(
    zarr_path: Path,
    mesh: AssemblyMesh,
    trajectories: list[CrashTrajectory],
    qa_results: dict[str, SolverQAResult] | None = None,
) -> Path:
    """Persist shared assembly mesh and all QA-passing trajectories into a Zarr v2 store."""
    zarr_path.parent.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(str(zarr_path), mode="w")

    # 1. Mesh & connector topology
    mesh_grp = root.create_group("mesh")
    mesh_grp.create_dataset("nodes", data=mesh.nodes.astype(np.float32))
    mesh_grp.create_dataset("quads", data=mesh.quads.astype(np.int32))
    mesh_grp.create_dataset("element_part_ids", data=mesh.element_part_ids.astype(np.int32))
    mesh_grp.create_dataset("node_part_ids", data=mesh.node_part_ids.astype(np.int32))
    mesh_grp.create_dataset("clamped_node_ids", data=mesh.clamped_node_ids.astype(np.int32))

    conn_arr = np.array(
        [
            [
                c.connector_id,
                c.node_i,
                c.node_j,
                c.part_i,
                c.part_j,
                _CONN_TYPES.index(c.connector_type),
            ]
            for c in mesh.connectors
        ],
        dtype=np.int32,
    )
    mesh_grp.create_dataset("connectors", data=conn_arr)
    mesh_grp.attrs["part_names"] = {str(k): v for k, v in mesh.part_names.items()}
    mesh_grp.attrs["connector_types"] = list(_CONN_TYPES)

    # 2. Per-run time-resolved fields (5 ms frames) & time-history curves
    runs_grp = root.create_group("runs")
    run_ids: list[str] = []
    for traj in trajectories:
        rid = traj.params.run_id
        run_ids.append(rid)
        rg = runs_grp.create_group(rid)
        rg.create_dataset("time_anim_ms", data=traj.time_anim_ms.astype(np.float32))
        rg.create_dataset("disp_mm", data=traj.disp_mm.astype(np.float32))
        rg.create_dataset("von_mises_mpa", data=traj.von_mises_mpa.astype(np.float32))
        rg.create_dataset("plastic_strain", data=traj.plastic_strain.astype(np.float32))
        if traj.triaxiality is not None:
            rg.create_dataset("triaxiality", data=traj.triaxiality.astype(np.float32))
        if traj.damage is not None:
            rg.create_dataset("damage", data=traj.damage.astype(np.float32))
        if traj.initial_thickness_mm is not None:
            rg.create_dataset(
                "initial_thickness_mm", data=traj.initial_thickness_mm.astype(np.float32)
            )
        if traj.initial_epsp is not None:
            rg.create_dataset("initial_epsp", data=traj.initial_epsp.astype(np.float32))
        if traj.initial_damage is not None:
            rg.create_dataset("initial_damage", data=traj.initial_damage.astype(np.float32))
        if traj.martensite_fraction is not None:
            rg.create_dataset(
                "martensite_fraction", data=traj.martensite_fraction.astype(np.float32)
            )
        if traj.element_eroded is not None:
            rg.create_dataset("element_eroded", data=traj.element_eroded.astype(np.bool_))
        rg.create_dataset("connector_failed", data=traj.connector_failed.astype(np.bool_))
        rg.create_dataset("time_th_ms", data=traj.time_th_ms.astype(np.float32))
        rg.create_dataset("rwall_force_kn", data=traj.rwall_force_kn.astype(np.float32))
        rg.create_dataset("internal_energy_j", data=traj.internal_energy_j.astype(np.float32))
        rg.create_dataset("kinetic_energy_j", data=traj.kinetic_energy_j.astype(np.float32))
        rg.create_dataset("hourglass_energy_j", data=traj.hourglass_energy_j.astype(np.float32))
        rg.create_dataset("contact_energy_j", data=traj.contact_energy_j.astype(np.float32))
        rg.attrs["params"] = traj.params.model_dump()
        if qa_results and rid in qa_results:
            rg.attrs["qa"] = qa_results[rid].model_dump()

    root.attrs["run_ids"] = run_ids
    root.attrs["format_version"] = "cfk-zarr-v1"
    return zarr_path


def load_dataset_zarr(zarr_path: Path) -> tuple[AssemblyMesh, list[CrashTrajectory]]:
    """Load an AssemblyMesh and all stored CrashTrajectory instances from a Zarr store."""
    root = zarr.open_group(str(zarr_path), mode="r")
    mg = root["mesh"]

    conn_types = list(mg.attrs["connector_types"])
    conn_arr = np.asarray(mg["connectors"][:], dtype=np.int64)
    connectors = [
        ConnectorDef(
            connector_id=int(row[0]),
            node_i=int(row[1]),
            node_j=int(row[2]),
            part_i=int(row[3]),
            part_j=int(row[4]),
            connector_type=conn_types[int(row[5])],
        )
        for row in conn_arr
    ]
    part_names = {int(k): str(v) for k, v in dict(mg.attrs["part_names"]).items()}

    mesh = AssemblyMesh(
        nodes=np.asarray(mg["nodes"][:], dtype=np.float64),
        quads=np.asarray(mg["quads"][:], dtype=np.int64),
        element_part_ids=np.asarray(mg["element_part_ids"][:], dtype=np.int64),
        node_part_ids=np.asarray(mg["node_part_ids"][:], dtype=np.int64),
        connectors=connectors,
        clamped_node_ids=np.asarray(mg["clamped_node_ids"][:], dtype=np.int64),
        part_names=part_names,
    )

    trajectories: list[CrashTrajectory] = []
    runs_grp = root["runs"]
    for rid in list(root.attrs["run_ids"]):
        rg = runs_grp[rid]
        params = SimulationParameters.model_validate(dict(rg.attrs["params"]))
        trajectories.append(
            CrashTrajectory(
                params=params,
                time_anim_ms=np.asarray(rg["time_anim_ms"][:], dtype=np.float64),
                disp_mm=np.asarray(rg["disp_mm"][:], dtype=np.float64),
                von_mises_mpa=np.asarray(rg["von_mises_mpa"][:], dtype=np.float64),
                plastic_strain=np.asarray(rg["plastic_strain"][:], dtype=np.float64),
                connector_failed=np.asarray(rg["connector_failed"][:], dtype=np.bool_),
                time_th_ms=np.asarray(rg["time_th_ms"][:], dtype=np.float64),
                rwall_force_kn=np.asarray(rg["rwall_force_kn"][:], dtype=np.float64),
                internal_energy_j=np.asarray(rg["internal_energy_j"][:], dtype=np.float64),
                kinetic_energy_j=np.asarray(rg["kinetic_energy_j"][:], dtype=np.float64),
                hourglass_energy_j=np.asarray(rg["hourglass_energy_j"][:], dtype=np.float64),
                contact_energy_j=np.asarray(rg["contact_energy_j"][:], dtype=np.float64),
                triaxiality=(
                    np.asarray(rg["triaxiality"][:], dtype=np.float64)
                    if "triaxiality" in rg
                    else None
                ),
                damage=(np.asarray(rg["damage"][:], dtype=np.float64) if "damage" in rg else None),
                initial_thickness_mm=(
                    np.asarray(rg["initial_thickness_mm"][:], dtype=np.float64)
                    if "initial_thickness_mm" in rg
                    else None
                ),
                initial_epsp=(
                    np.asarray(rg["initial_epsp"][:], dtype=np.float64)
                    if "initial_epsp" in rg
                    else None
                ),
                initial_damage=(
                    np.asarray(rg["initial_damage"][:], dtype=np.float64)
                    if "initial_damage" in rg
                    else None
                ),
                martensite_fraction=(
                    np.asarray(rg["martensite_fraction"][:], dtype=np.float64)
                    if "martensite_fraction" in rg
                    else None
                ),
                element_eroded=(
                    np.asarray(rg["element_eroded"][:], dtype=np.bool_)
                    if "element_eroded" in rg
                    else None
                ),
            )
        )
    return mesh, trajectories
