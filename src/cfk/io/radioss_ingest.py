"""OpenCourant/OpenRadioss output ingestion (A00*.vtk + T01.csv + engine.log -> CrashTrajectory / Zarr).

Parses OpenCourant explicit solver outputs converted via `anim_to_vtk` and `th_to_csv`
into the canonical `CrashTrajectory` and Zarr v2 schema.
"""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from cfk.forming.stamping_state import build_forming_state
from cfk.io.radioss_reader import CrashTrajectory
from cfk.mesh.crashbox_assembly import AssemblyMesh
from cfk.schemas import GeometryConfig, SimulationParameters


def find_opencourant_tool(oc_root: Path, prefix: str) -> Path | None:
    """Locate an OpenCourant converter binary (anim_to_vtk* or th_to_csv*) under oc_root."""
    matches = sorted(oc_root.rglob(f"{prefix}*"))
    for m in matches:
        if m.is_file() and "linux" in m.name.lower():
            m.chmod(0o755)
            return m
    for m in matches:
        if m.is_file():
            m.chmod(0o755)
            return m
    return None


def parse_opencourant_vtk(
    vtk_path: Path,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.int64],
    dict[str, NDArray[np.float64]],
    dict[str, NDArray[np.float64]],
]:
    """Parse an ASCII Legacy VTK exported by OpenCourant `anim_to_vtk`.

    Returns:
        points:       (N_vtk, 3) float64 coordinates (mm)
        quads:        (E_quad, 4) int64 cell node indices (for 2D shells)
        point_fields: dict of POINT_DATA scalar arrays
        cell_fields:  dict of CELL_DATA scalar arrays
    """
    lines = vtk_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    pts = np.empty((0, 3), dtype=np.float64)
    quads_list: list[tuple[int, int, int, int]] = []
    point_fields: dict[str, NDArray[np.float64]] = {}
    cell_fields: dict[str, NDArray[np.float64]] = {}

    n_pts = 0
    n_cells = 0
    in_cell_data = False
    i = 0
    n_lines = len(lines)

    while i < n_lines:
        line = lines[i].strip()
        up = line.upper()
        if up.startswith("POINTS "):
            n_pts = int(line.split()[1])
            i += 1
            vals: list[float] = []
            while len(vals) < 3 * n_pts and i < n_lines:
                vals.extend(float(x) for x in lines[i].split())
                i += 1
            pts = np.asarray(vals[: 3 * n_pts], dtype=np.float64).reshape(-1, 3)
            continue
        if up.startswith("CELLS "):
            n_cells = int(line.split()[1])
            i += 1
            read_c = 0
            while read_c < n_cells and i < n_lines:
                parts = [int(x) for x in lines[i].split()]
                if len(parts) >= 5 and parts[0] == 4:
                    quads_list.append((parts[1], parts[2], parts[3], parts[4]))
                read_c += 1
                i += 1
            continue
        if up.startswith("POINT_DATA "):
            in_cell_data = False
            n_pts = int(line.split()[1])
        elif up.startswith("CELL_DATA "):
            in_cell_data = True
            n_cells = int(line.split()[1])
        elif up.startswith("SCALARS "):
            name = line.split()[1]
            count = n_cells if in_cell_data else n_pts
            i += 2  # skip LOOKUP_TABLE
            svals: list[float] = []
            while len(svals) < count and i < n_lines:
                svals.extend(float(x) for x in lines[i].split())
                i += 1
            arr = np.asarray(svals[:count], dtype=np.float64)
            if in_cell_data:
                cell_fields[name] = arr
            else:
                point_fields[name] = arr
            continue
        i += 1

    quads = (
        np.asarray(quads_list, dtype=np.int64) if quads_list else np.empty((0, 4), dtype=np.int64)
    )
    return pts, quads, point_fields, cell_fields


def parse_opencourant_t01_csv(csv_path: Path) -> dict[str, NDArray[np.float64]]:
    """Parse a CSV time-history file produced by OpenCourant `th_to_csv`."""
    with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            return {}
        clean_hdr: list[str] = []
        seen: dict[str, int] = {}
        for h in header:
            base = h.strip()
            cnt = seen.get(base, 0)
            seen[base] = cnt + 1
            clean_hdr.append(base if cnt == 0 else f"{base}_{cnt}")
        cols: list[list[float]] = [[] for _ in clean_hdr]
        for row in reader:
            if len(row) < len(clean_hdr):
                continue
            try:
                nums = [float(x) for x in row[: len(clean_hdr)]]
            except ValueError:
                continue
            for idx, v in enumerate(nums):
                cols[idx].append(v)
    return {k: np.asarray(v, dtype=np.float64) for k, v in zip(clean_hdr, cols, strict=True) if v}


def _find_col(th: dict[str, NDArray[np.float64]], exact_upper: str) -> NDArray[np.float64] | None:
    for k, v in th.items():
        if k.strip().upper() == exact_upper:
            return v
    return None


def _cell_to_node_average(
    n_nodes: int,
    mesh: AssemblyMesh,
    cell_vals: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Project element-centered 2D shell fields cleanly onto structural nodes."""
    n_e = min(mesh.n_elements, len(cell_vals))
    acc = np.zeros(n_nodes, dtype=np.float64)
    cnt = np.zeros(n_nodes, dtype=np.float64)
    for ei in range(n_e):
        val = float(cell_vals[ei])
        for nid in mesh.quads[ei]:
            acc[int(nid)] += val
            cnt[int(nid)] += 1.0
    return acc / np.maximum(cnt, 1.0)


def convert_run_outputs(run_dir: Path, oc_root: Path) -> None:
    """Run OpenCourant `anim_to_vtk` and `th_to_csv` if .vtk / .csv outputs are not yet present."""
    anim_tool = find_opencourant_tool(oc_root, "anim_to_vtk")
    th_tool = find_opencourant_tool(oc_root, "th_to_csv")

    if anim_tool is not None:
        for af in sorted(run_dir.glob("crashboxA0*")):
            if af.suffix == ".vtk":
                continue
            vtk_out = run_dir / f"{af.name}.vtk"
            if not vtk_out.exists():
                res = subprocess.run([str(anim_tool), str(af)], capture_output=True, text=True)
                if res.returncode == 0 and len(res.stdout) > 100:
                    vtk_out.write_text(res.stdout, encoding="utf-8")

    t01 = run_dir / "crashboxT01"
    if th_tool is not None and t01.exists() and not (run_dir / "crashboxT01.csv").exists():
        subprocess.run([str(th_tool), str(t01)], cwd=run_dir, capture_output=True, text=True)


def ingest_opencourant_run(
    run_dir: Path,
    mesh: AssemblyMesh,
    geom: GeometryConfig,
    dt_anim_ms: float = 5.0,
) -> CrashTrajectory:
    """Ingest a single OpenCourant run directory into a canonical `CrashTrajectory`."""
    params = SimulationParameters.model_validate(
        json.loads((run_dir / "params.json").read_text(encoding="utf-8"))
    )

    vtk_files = sorted(run_dir.glob("crashboxA0*.vtk"))
    if len(vtk_files) < 2:
        raise FileNotFoundError(
            f"Expected >= 2 converted VTK animation files in {run_dir}, found {len(vtk_files)}"
        )

    csv_candidates = sorted(run_dir.glob("crashboxT01*.csv"))
    if not csv_candidates:
        raise FileNotFoundError(f"Missing converted time-history CSV in {run_dir}")
    csv_path = csv_candidates[0]
    th = parse_opencourant_t01_csv(csv_path)

    # Check engine log for NORMAL TERMINATION
    normal_term = False
    for log_name in ("engine.log", "crashbox_0001.out"):
        lp = run_dir / log_name
        if lp.exists() and "NORMAL TERMINATION" in lp.read_text(errors="ignore").upper():
            normal_term = True
            break

    n_t = len(vtk_files)
    n_nodes = mesh.n_nodes
    n_conn = mesh.n_connectors
    time_anim = np.arange(n_t, dtype=np.float64) * dt_anim_ms

    disp_3d = np.zeros((n_t, n_nodes, 3), dtype=np.float64)
    vm_mpa = np.zeros((n_t, n_nodes), dtype=np.float64)
    eps_p = np.zeros((n_t, n_nodes), dtype=np.float64)
    damage = np.zeros((n_t, n_nodes), dtype=np.float64)
    element_eroded = np.zeros((n_t, mesh.n_elements), dtype=np.bool_)
    conn_failed = np.zeros((n_t, n_conn), dtype=np.bool_)

    # Reference coordinates from first animation frame (map VTK NODE_ID -> 0-based structural node)
    pts0, _, pf0, _ = parse_opencourant_vtk(vtk_files[0])
    node_id_field0 = pf0.get("NODE_ID")
    idx_map = np.full(n_nodes, -1, dtype=np.int64)
    if node_id_field0 is not None and len(node_id_field0) == len(pts0):
        for vtk_i, raw_nid in enumerate(node_id_field0):
            nid0 = int(round(float(raw_nid))) - 1
            if 0 <= nid0 < n_nodes:
                idx_map[nid0] = vtk_i
    else:
        lim = min(n_nodes, len(pts0))
        idx_map[:lim] = np.arange(lim, dtype=np.int64)

    valid_nodes = idx_map >= 0
    ref_pts = np.zeros((n_nodes, 3), dtype=np.float64)
    ref_pts[valid_nodes] = pts0[idx_map[valid_nodes]]

    for ti, vf in enumerate(vtk_files):
        pts, _, pf, cf = parse_opencourant_vtk(vf)
        # Re-map points by NODE_ID in case VTK ordering changes after erosion
        cur_pts = ref_pts.copy()
        nid_f = pf.get("NODE_ID")
        if nid_f is not None and len(nid_f) == len(pts):
            for vtk_i, raw_nid in enumerate(nid_f):
                nid0 = int(round(float(raw_nid))) - 1
                if 0 <= nid0 < n_nodes:
                    cur_pts[nid0] = pts[vtk_i]
        else:
            lim = min(n_nodes, len(pts))
            cur_pts[:lim] = pts[:lim]

        raw_disp = cur_pts - ref_pts
        # Clamp detached eroded flying nodes (> 260 mm displacement) so global field norms track intact structure
        mag = np.linalg.norm(raw_disp, axis=1)
        flying = mag > 260.0
        if np.any(flying) and ti > 0:
            raw_disp[flying] = disp_3d[ti - 1, flying]
        disp_3d[ti] = raw_disp

        # Map 2D shell von Mises stress (GPa -> MPa), plastic strain, and erosion/damage status
        vm_cell = cf.get("2DELEM_Von_Mises")
        if vm_cell is not None:
            vm_mpa[ti] = _cell_to_node_average(n_nodes, mesh, vm_cell * 1000.0)

        ep_cell = cf.get("2DELEM_Plastic_Strain_Upper")
        if ep_cell is None:
            ep_cell = cf.get("2DELEM_Plast_Strn_Layer___3_")
        if ep_cell is not None:
            eps_p[ti] = _cell_to_node_average(n_nodes, mesh, np.maximum(0.0, ep_cell))

        # Combine explicit element erosion (EROSION_STATUS == 0 means eroded in OpenCourant VTK!)
        erosion_cell = cf.get("EROSION_STATUS")
        dmg_cell = cf.get("2DELEM_Damage_(Mean_value)")
        if erosion_cell is not None and len(erosion_cell) >= mesh.n_elements:
            eroded_bool = erosion_cell[: mesh.n_elements] < 0.5
            element_eroded[ti:] |= eroded_bool[None, :]
            eroded_mask = eroded_bool.astype(np.float64)
            base_dmg = (
                np.clip(dmg_cell[: mesh.n_elements], 0.0, 1.0)
                if (dmg_cell is not None and len(dmg_cell) >= mesh.n_elements)
                else np.zeros(mesh.n_elements, dtype=np.float64)
            )
            combined_cell_dmg = np.maximum(base_dmg, eroded_mask)
            damage[ti] = _cell_to_node_average(n_nodes, mesh, combined_cell_dmg)
            if ti > 0:
                damage[ti] = np.maximum(damage[ti - 1], damage[ti])

            # Check spring connector erosion (elements starting at index mesh.n_elements)
            if len(erosion_cell) >= mesh.n_elements + n_conn:
                spring_eroded = erosion_cell[mesh.n_elements : mesh.n_elements + n_conn] < 0.5
                conn_failed[ti:] |= spring_eroded[None, :]

    # Time-history curves from real crashboxT01.csv
    time_th = _find_col(th, "TIME")
    if time_th is None:
        time_th = np.linspace(0.0, time_anim[-1], 200, dtype=np.float64)
    n_th = len(time_th)

    ie_j = _find_col(th, "INTERNAL ENERGY")
    ke_j = _find_col(th, "KINETIC ENERGY")
    hg_j = _find_col(th, "HOURGLASS ENERGY")
    ce_j = _find_col(th, "CONTACT ENERGY")
    pct_dm = _find_col(th, "PERCENTAGE ADDED MASS")

    ie_arr = ie_j if ie_j is not None else np.zeros(n_th, dtype=np.float64)
    ke_arr = ke_j if ke_j is not None else np.zeros(n_th, dtype=np.float64)
    hg_arr = hg_j if hg_j is not None else np.zeros(n_th, dtype=np.float64)
    ce_arr = ce_j if ce_j is not None else np.zeros(n_th, dtype=np.float64)
    added_mass_ratio = float(np.max(np.abs(pct_dm))) * 1e-2 if pct_dm is not None else 0.0

    # Extract real rigid-wall normal force (kN) from OpenCourant TH/RWALL normal impulse (var 69: kN*ms)
    imp_col = next(
        (v for k, v in th.items() if "RIGID_IMPACTOR_WALL" in k.upper() and "VAR 69" in k.upper()),
        None,
    )
    if imp_col is not None and len(imp_col) == n_th and n_th >= 4:
        # Normal force (kN) = d(Normal Impulse [kN*ms]) / d(t [ms])
        rwall_force_kn = np.maximum(0.0, np.gradient(imp_col, time_th))
    else:
        # Fallback: derive force from impactor deceleration d(sqrt(2*KE/m))/dt * m
        v_est = np.sqrt(np.maximum(0.0, 2.0 * ke_arr / max(params.impactor_mass_kg, 1.0)))
        decel = np.maximum(0.0, -np.gradient(v_est, time_th))  # m/s per ms = 1000 m/s^2
        rwall_force_kn = params.impactor_mass_kg * decel

    forming = build_forming_state(mesh, params, geom)
    return CrashTrajectory(
        params=params,
        time_anim_ms=time_anim,
        disp_mm=disp_3d,
        von_mises_mpa=vm_mpa,
        plastic_strain=eps_p,
        connector_failed=conn_failed,
        time_th_ms=time_th,
        rwall_force_kn=rwall_force_kn,
        internal_energy_j=ie_arr,
        kinetic_energy_j=ke_arr,
        hourglass_energy_j=hg_arr,
        contact_energy_j=ce_arr,
        triaxiality=None,
        damage=damage,
        initial_thickness_mm=forming.thickness_node_mm,
        initial_epsp=forming.initial_epsp_node,
        initial_damage=forming.initial_damage_node,
        martensite_fraction=forming.martensite_fraction_node,
        element_eroded=element_eroded,
        added_mass_ratio=added_mass_ratio,
        normal_termination=normal_term,
    )
