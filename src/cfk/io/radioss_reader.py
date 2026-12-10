"""OpenCourant/OpenRadioss output readers and a physics-grounded demo trajectory generator.

Supports:
  1. Reading real OpenCourant/OpenRadioss outputs (`th_to_csv` CSV time histories & ASCII VTK).
  2. Generating physically consistent crash trajectories (Abramowicz-Jones axial folding,
     oblique Euler buckling bifurcation, and flange spotweld unzipping) for `cfk demo` and tests
     when a local Linux solver is unavailable.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from cfk.forming.stamping_state import build_forming_state
from cfk.materials.triaxiality import BiQuadFractureCard, compute_incremental_damage
from cfk.mesh.crashbox_assembly import AssemblyMesh
from cfk.schemas import DoEConfig, SimulationParameters


@dataclass
class CrashTrajectory:
    """Unified time-resolved crash simulation output (fields at 5 ms + high-rate TH curves)."""

    params: SimulationParameters
    time_anim_ms: NDArray[np.float64]  # (T,)
    disp_mm: NDArray[np.float64]  # (T, N, 3)
    von_mises_mpa: NDArray[np.float64]  # (T, N)
    plastic_strain: NDArray[np.float64]  # (T, N)
    connector_failed: NDArray[np.bool_]  # (T, C)
    time_th_ms: NDArray[np.float64]  # (K,)
    rwall_force_kn: NDArray[np.float64]  # (K,)
    internal_energy_j: NDArray[np.float64]  # (K,)
    kinetic_energy_j: NDArray[np.float64]  # (K,)
    hourglass_energy_j: NDArray[np.float64]  # (K,)
    contact_energy_j: NDArray[np.float64]  # (K,)
    triaxiality: NDArray[np.float64] | None = None  # (T, N) eta = sigma_m / sigma_vM
    damage: NDArray[np.float64] | None = None  # (T, N) BiQuad damage D in [0, 1]
    initial_thickness_mm: NDArray[np.float64] | None = None  # (N,) mapped /INISHE/THICK
    initial_epsp: NDArray[np.float64] | None = None  # (N,) mapped /INISHE/EPSP at t=0
    initial_damage: NDArray[np.float64] | None = None  # (N,) pre-accumulated stamping D0
    martensite_fraction: NDArray[np.float64] | None = None  # (N,) tailor-tempered f_m(x)
    element_eroded: NDArray[np.bool_] | None = None  # (T, E) explicit solver element deletion mask
    added_mass_ratio: float = 0.002
    normal_termination: bool = True


def load_radioss_csv_histories(csv_path: Path) -> dict[str, NDArray[np.float64]]:
    """Parse a CSV time-history file produced by OpenCourant/OpenRadioss `th_to_csv`."""
    with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty or malformed CSV file: {csv_path}")
        cols: dict[str, list[float]] = {name.strip(): [] for name in reader.fieldnames}
        for row in reader:
            for raw_k, raw_v in row.items():
                if raw_k is None or raw_v is None or raw_v.strip() == "":
                    continue
                cols[raw_k.strip()].append(float(raw_v))
    return {k: np.asarray(v, dtype=np.float64) for k, v in cols.items() if len(v) > 0}


def parse_vtk_ascii_points_and_scalars(
    vtk_path: Path,
) -> tuple[NDArray[np.float64], dict[str, NDArray[np.float64]]]:
    """Lightweight reader for ASCII Legacy VTK files exported by `anim_to_vtk`."""
    lines = vtk_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    points: list[list[float]] = []
    scalars: dict[str, NDArray[np.float64]] = {}
    i = 0
    n_lines = len(lines)
    n_points = 0

    while i < n_lines:
        line = lines[i].strip()
        if line.upper().startswith("POINTS "):
            parts = line.split()
            n_points = int(parts[1])
            i += 1
            coords: list[float] = []
            while len(coords) < 3 * n_points and i < n_lines:
                coords.extend(float(x) for x in lines[i].split())
                i += 1
            points = np.asarray(coords[: 3 * n_points], dtype=np.float64).reshape(-1, 3).tolist()
            continue
        if line.upper().startswith("SCALARS ") and n_points > 0:
            name = line.split()[1]
            i += 2  # skip LOOKUP_TABLE line
            vals: list[float] = []
            while len(vals) < n_points and i < n_lines:
                vals.extend(float(x) for x in lines[i].split())
                i += 1
            scalars[name] = np.asarray(vals[:n_points], dtype=np.float64)
            continue
        i += 1

    return np.asarray(points, dtype=np.float64), scalars


def _classify_physical_regime(params: SimulationParameters) -> str:
    """Determine underlying structural collapse regime from nonlinear crash mechanics."""
    if params.impact_angle_deg >= 10.0:
        return "global_buckling"
    if params.weld_failure_force_kn <= 5.2:
        return "weld_unzipping"
    if params.biquad_c4_plane_strain <= 0.125:
        return "ductile_tearing"
    return "axial_folding"


def simulate_physics_trajectory(
    mesh: AssemblyMesh,
    params: SimulationParameters,
    doe_cfg: DoEConfig,
    noise_seed: int | None = None,
) -> CrashTrajectory:
    """Generate a physically consistent crash trajectory for fast local demos & testing.

    Models:
      - Abramowicz-Jones progressive axial folding mean crushing force (thin-walled box)
      - Global Euler lateral buckling bifurcation under oblique impact (>= 10 deg)
      - Lateral flange spotweld unzipping under degraded weld failure threshold (<= 5.2 kN)
      - Consistent energy balance (KE_0 = KE + IE + HG + CE) and elastoplastic stress-strain
    """
    rng = np.random.default_rng(
        noise_seed if noise_seed is not None else abs(hash(params.run_id)) % (2**32)
    )
    t_end = doe_cfg.t_end_ms
    time_anim = np.arange(0.0, t_end + 1e-6, doe_cfg.dt_anim_ms, dtype=np.float64)
    time_th = np.arange(0.0, t_end + 1e-6, doe_cfg.dt_th_ms, dtype=np.float64)

    box_len = doe_cfg.geometry.box_length_mm
    perimeter = 2.0 * (doe_cfg.geometry.box_width_mm + doe_cfg.geometry.box_height_mm)
    forming = build_forming_state(mesh, params, doe_cfg.geometry)

    # Effective box thickness & flow stress reflect stamping thinning + work-hardening + hot-stamping phases
    box_mask_init = np.isin(mesh.node_part_ids, [1, 2])
    t_box_eff = float(np.mean(forming.thickness_node_mm[box_mask_init]))
    sigma_y_eff_mean = float(np.mean(forming.effective_yield_node_mpa[box_mask_init]))
    sigma_0_mpa = sigma_y_eff_mean + 0.35 * params.hardening_modulus_mpa
    sigma_0_gpa = sigma_0_mpa * 1e-3  # kN/mm^2

    regime = _classify_physical_regime(params)

    # Abramowicz-Jones progressive crushing mean force (kN): P_m ~ 13.06 * sigma_0 * t^1.67 * C^0.33
    p_mean_axial = 0.62 * 13.06 * sigma_0_gpa * (t_box_eff**1.67) * ((perimeter / 4.0) ** 0.33)
    # Work-hardening raises initial PCF peak bump while pre-damage softens late-stage folding
    pcf_boost = 1.0 + 1.4 * float(np.mean(forming.initial_epsp_node[box_mask_init]))
    if regime == "global_buckling":
        # Global Euler buckling drops sustained crushing efficiency significantly
        angle_factor = max(0.42, 1.0 - 0.028 * params.impact_angle_deg)
        p_mean = p_mean_axial * angle_factor
    elif regime == "weld_unzipping":
        # Unzipped flanges turn a closed box into two open channels (~38% lower energy absorption)
        p_mean = p_mean_axial * 0.62
    elif regime == "ductile_tearing":
        # Brittle UHSS tearing at plane-strain fold hinges causes sudden load-carrying collapse
        p_mean = p_mean_axial * 0.56
    else:
        p_mean = p_mean_axial * (
            1.0 - 0.30 * float(np.mean(forming.initial_damage_node[box_mask_init]))
        )

    # Initial kinetic energy (J): 0.5 * m (kg) * v^2 (m/s)^2
    ke0_j = 0.5 * params.impactor_mass_kg * (params.impact_velocity_ms**2)

    # Integrate 1D impactor deceleration kinematics under realistic folding/buckling force pulse
    n_th = len(time_th)
    dt_s = doe_cfg.dt_th_ms * 1e-3
    vel = np.zeros(n_th, dtype=np.float64)
    disp_wall = np.zeros(n_th, dtype=np.float64)
    force_kn = np.zeros(n_th, dtype=np.float64)

    vel[0] = params.impact_velocity_ms
    max_stroke = 0.78 * box_len  # stack-up limit (~78% of box length)
    fold_wavelength_mm = max(24.0, 1.8 * math.sqrt(t_box_eff * doe_cfg.geometry.box_width_mm))

    for k in range(n_th - 1):
        u_mm = disp_wall[k]
        if vel[k] <= 0.0:
            force_kn[k] = 0.0
            vel[k + 1] = 0.0
            disp_wall[k + 1] = u_mm
            continue

        # Initial elastic-plastic peak (boosted by stamping work-hardening) + progressive folding
        peak_bump = 0.55 * pcf_boost * p_mean * math.exp(-(((u_mm - 7.0) / 5.5) ** 2))
        if regime == "axial_folding":
            # Tailor-tempered hot stamping raises resistance progressively as crush reaches rear martensitic zone
            tt_stiff = 1.0 + 0.45 * params.tailor_tempered_gradient * max(
                0.0, (u_mm / max(box_len, 1.0)) - 0.25
            )
            osc = 0.24 * p_mean * math.sin(2.0 * math.pi * u_mm / fold_wavelength_mm)
            base_f = p_mean * tt_stiff + peak_bump + osc
        elif regime == "global_buckling":
            # Sharp drop after initial buckling hinge forms around 22 mm
            post_buckle_drop = 0.52 + 0.48 * math.exp(-max(0.0, u_mm - 18.0) / 30.0)
            base_f = (p_mean * 1.35) * post_buckle_drop + 0.8 * peak_bump
        elif regime == "ductile_tearing":
            # High initial AHSS/UHSS peak followed by sharp serrated tearing drop after hinge fracture
            tear_drop = 0.44 + 0.56 * math.exp(-max(0.0, u_mm - 12.0) / 20.0)
            serration = 0.22 * p_mean * math.sin(3.5 * math.pi * u_mm / fold_wavelength_mm)
            base_f = p_mean * 1.55 * tear_drop + 0.9 * peak_bump + serration
        else:
            # Weld unzipping: progressive drops as flange spotwelds snap sequentially
            unzip_decay = 0.58 + 0.42 * math.exp(-max(0.0, u_mm - 15.0) / 35.0)
            osc = 0.14 * p_mean * math.sin(2.0 * math.pi * u_mm / (1.3 * fold_wavelength_mm))
            base_f = p_mean * 1.25 * unzip_decay + 0.65 * peak_bump + osc

        # Bottoming-out stiffening near stack-up
        if u_mm > 0.68 * box_len:
            excess = (u_mm - 0.68 * box_len) / (0.12 * box_len)
            base_f += p_mean * 1.8 * (excess**2)

        # Smooth unloading taper as velocity approaches zero (avoids unphysical step discontinuity)
        vel_taper = min(1.0, vel[k] / 1.5)
        f_k = max(0.0, (base_f + float(rng.normal(0.0, 0.008 * p_mean))) * vel_taper)
        force_kn[k] = f_k
        accel_ms2 = (f_k * 1000.0) / params.impactor_mass_kg
        v_next = max(0.0, vel[k] - accel_ms2 * dt_s)
        u_next = min(max_stroke, u_mm + 0.5 * (vel[k] + v_next) * dt_s * 1000.0)
        vel[k + 1] = v_next
        disp_wall[k + 1] = u_next
    force_kn[-1] = force_kn[-2] if vel[-1] > 0.0 else 0.0

    # Consistent energy histories (J): KE + IE + HG + Contact == KE0 (within ~0.8%)
    ke_j = 0.5 * params.impactor_mass_kg * (vel**2)
    absorbed_total_j = np.maximum(0.0, ke0_j - ke_j)
    hg_frac = 0.018 + 0.004 * math.sin(params.box_thickness_mm)
    contact_frac = 0.032
    hg_j = absorbed_total_j * hg_frac
    contact_j = absorbed_total_j * contact_frac
    ie_j = np.maximum(0.0, absorbed_total_j - hg_j - contact_j)

    # Interpolate wall stroke at 5 ms animation frames and build 3D nodal fields
    stroke_anim = np.interp(time_anim, time_th, disp_wall)
    n_t = len(time_anim)
    n_nodes = mesh.n_nodes
    n_conn = mesh.n_connectors

    disp_3d = np.zeros((n_t, n_nodes, 3), dtype=np.float64)
    vm_mpa = np.zeros((n_t, n_nodes), dtype=np.float64)
    eps_p = np.zeros((n_t, n_nodes), dtype=np.float64)
    triax = np.zeros((n_t, n_nodes), dtype=np.float64)
    conn_failed = np.zeros((n_t, n_conn), dtype=np.bool_)

    x0 = mesh.nodes[:, 0]
    y0 = mesh.nodes[:, 1]
    z0 = mesh.nodes[:, 2]
    part_ids = mesh.node_part_ids
    is_box = np.isin(part_ids, [1, 2])
    is_beam = part_ids == 3
    is_upper = part_ids == 1
    xi = np.clip(x0 / max(box_len, 1.0), 0.0, 1.0)
    angle_rad = math.radians(params.impact_angle_deg)

    # Initialize t=0 plastic strain with mapped stamping history (/INISHE/EPSP)
    eps_p[0] = forming.initial_epsp_node.copy()

    for ti, s_mm in enumerate(stroke_anim):
        if s_mm <= 1e-6:
            eps_p[ti] = forming.initial_epsp_node.copy()
            continue
        crush_ratio = s_mm / box_len

        # Axial crushing displacement ux (0 at clamped backing plate, -s_mm at front bumper)
        ux = np.zeros(n_nodes, dtype=np.float64)
        uy = np.zeros(n_nodes, dtype=np.float64)
        uz = np.zeros(n_nodes, dtype=np.float64)

        # Crush front progresses from front (xi=1) toward rear (xi=0)
        crush_zone = np.clip(
            (xi - (1.0 - min(0.95, 1.45 * crush_ratio))) / max(0.25, 1.45 * crush_ratio), 0.0, 1.0
        )
        ux[is_box] = -s_mm * (0.35 * xi[is_box] + 0.65 * crush_zone[is_box])
        ux[is_beam] = -s_mm

        if regime == "axial_folding":
            # Symmetric progressive concertina lobes along crash-box walls (realistic ~8 mm lobe amplitude)
            wave = np.sin(2.0 * np.pi * (box_len - x0) / max(fold_wavelength_mm, 34.0))
            amp = min(8.5, 0.12 * s_mm) * crush_zone * np.sin(np.pi * xi)
            uy[is_box] = np.sign(y0[is_box]) * amp[is_box] * wave[is_box]
            uz[is_box] = np.sign(z0[is_box]) * amp[is_box] * (-wave[is_box])
            uy[is_beam] = s_mm * math.sin(angle_rad) * 0.4
        elif regime == "ductile_tearing":
            # Brittle UHSS splits asymmetrically along corner fold lines (plane-strain tearing)
            wave = np.sin(2.0 * np.pi * (box_len - x0) / max(fold_wavelength_mm, 34.0))
            tear_splay = min(13.0, 0.18 * s_mm) * crush_zone
            uy[is_box] = (
                np.sign(y0[is_box]) * tear_splay[is_box] * (0.55 + 0.45 * np.abs(wave[is_box]))
            )
            uz[is_box] = (
                np.sign(z0[is_box]) * 0.55 * tear_splay[is_box] * (0.4 + 0.6 * wave[is_box])
            )
            uy[is_beam] = s_mm * 0.08
        elif regime == "global_buckling":
            # Large lateral S-curve / C-curve global bending hinge at mid-span
            lateral_def = s_mm * (0.65 * math.sin(angle_rad) + 0.32)
            bend_shape = np.sin(np.pi * xi) * (0.4 + 0.6 * xi)
            uy[is_box] = lateral_def * bend_shape[is_box]
            uy[is_beam] = lateral_def * 0.85
            uz[is_box] = 0.08 * lateral_def * np.sign(z0[is_box]) * bend_shape[is_box]
        else:
            # Flange weld unzipping: upper & lower shells peel apart vertically (+z / -z)
            peel_zone = np.clip((xi - 0.25) / 0.75, 0.0, 1.0)
            peel_amp = 0.28 * s_mm * peel_zone
            uz[is_upper] = peel_amp[is_upper] * (0.5 + 0.5 * np.abs(y0[is_upper]) / 50.0)
            uz[part_ids == 2] = -peel_amp[part_ids == 2] * (
                0.5 + 0.5 * np.abs(y0[part_ids == 2]) / 50.0
            )
            uy[is_box] = np.sign(y0[is_box]) * 0.14 * s_mm * peel_zone[is_box]

        disp_3d[ti, :, 0] = ux
        disp_3d[ti, :, 1] = uy
        disp_3d[ti, :, 2] = uz

        # Plastic strain concentrated in crush/hinge zone (non-negative, monotonically realistic)
        if regime == "global_buckling":
            hinge = np.exp(-(((xi - 0.52) / 0.16) ** 2))
            ep_raw = 0.28 * crush_ratio * (0.25 + 1.4 * hinge)
        else:
            fold_crest = 0.5 + 0.5 * np.abs(
                np.cos(2.0 * np.pi * (box_len - x0) / fold_wavelength_mm)
            )
            ep_raw = 0.34 * crush_ratio * crush_zone * (0.4 + 0.8 * fold_crest)

        ep = forming.initial_epsp_node.copy()
        ep[is_box] = np.clip(forming.initial_epsp_node[is_box] + ep_raw[is_box], 0.0, 0.55)
        ep[is_beam] = np.clip(0.08 * crush_ratio * np.exp(-((y0[is_beam] / 60.0) ** 2)), 0.0, 0.12)
        eps_p[ti] = ep

        # Stress triaxiality field eta = sigma_m / sigma_vM:
        # Fold crests & box corners experience plane-strain tension (~0.55-0.60),
        # inner creases experience compression (~-0.25), flat webs experience shear/uniaxial (0.05-0.33).
        fold_phase = np.cos(2.0 * np.pi * (box_len - x0) / max(fold_wavelength_mm, 34.0))
        corner_weight = np.clip(
            (np.abs(y0) / max(doe_cfg.geometry.box_width_mm * 0.5, 1.0)) * 0.5
            + (np.abs(z0) / max(doe_cfg.geometry.box_height_mm * 0.5, 1.0)) * 0.5,
            0.0,
            1.0,
        )
        eta_box = (
            0.22
            + 0.34 * corner_weight * np.maximum(0.0, fold_phase)
            - 0.32 * np.maximum(0.0, -fold_phase)
        )
        triax[ti, is_box] = np.clip(eta_box[is_box], -0.33, 0.65)
        triax[ti, is_beam] = 0.33 * min(1.0, crush_ratio * 2.0)

        # Johnson-Cook elastoplastic flow stress using spatially varying forming/phase yield
        vm = np.zeros(n_nodes, dtype=np.float64)
        plastic_mask = ep > 1e-4
        base_yield_node = np.where(
            is_box, forming.effective_yield_node_mpa, params.yield_stress_mpa
        )
        crash_d_eps = np.maximum(0.0, ep - forming.initial_epsp_node)
        vm[plastic_mask] = base_yield_node[plastic_mask] + params.hardening_modulus_mpa * (
            crash_d_eps[plastic_mask] ** 0.45
        )
        elastic_box = is_box & (~plastic_mask)
        vm[elastic_box] = base_yield_node[elastic_box] * np.clip(
            0.35 + 0.6 * crush_ratio, 0.0, 0.98
        )
        vm[is_beam & (~plastic_mask)] = params.yield_stress_mpa * 0.45 * min(1.0, crush_ratio * 2.0)
        vm_cap = base_yield_node + 0.65 * params.hardening_modulus_mpa
        vm_mpa[ti] = np.clip(vm, 0.0, vm_cap)

        # Evaluate connector / spotweld failure from local peel/shear demand vs threshold
        for ci, conn in enumerate(mesh.connectors):
            if conn.connector_type == "flange_spotweld":
                rel_disp = float(
                    np.linalg.norm(disp_3d[ti, conn.node_i] - disp_3d[ti, conn.node_j])
                )
                # Effective demand scales with stroke, local x-position, and relative peel
                x_norm = float(x0[conn.node_i] / max(box_len, 1.0))
                demand_kn = (0.025 * s_mm * (0.4 + 0.8 * x_norm)) + 0.35 * rel_disp
                if demand_kn > params.weld_failure_force_kn:
                    conn_failed[ti:, ci] = True
            else:
                # Structural front/rear mounts fail only under extreme combined overload
                mount_cap = max(25.0, 2.5 * params.weld_failure_force_kn)
                if (
                    float(np.max(force_kn[: max(1, int(time_anim[ti] / doe_cfg.dt_th_ms))]))
                    > 4.2 * mount_cap
                ):
                    conn_failed[ti:, ci] = True

    # Integrate OpenRadioss /FAIL/BIQUAD stress-triaxiality damage D(t, n) starting from stamping D0
    biquad_card = BiQuadFractureCard.from_key_strains(
        c2_shear=params.biquad_c2_shear,
        c3_uniaxial=params.biquad_c3_uniaxial,
        c4_plane_strain=params.biquad_c4_plane_strain,
        el_ref_mm=doe_cfg.geometry.element_size_mm,
    )
    crash_damage = compute_incremental_damage(
        plastic_strain=eps_p,
        triaxiality=triax,
        card=biquad_card,
        element_size_mm=doe_cfg.geometry.element_size_mm,
    )
    damage = np.clip(forming.initial_damage_node[None, :] + crash_damage, 0.0, 1.0)
    # Soften von Mises stress on eroded/fractured elements (D >= 0.99)
    vm_mpa = np.where(damage >= 0.99, vm_mpa * 0.05, vm_mpa)

    return CrashTrajectory(
        params=params,
        time_anim_ms=time_anim,
        disp_mm=disp_3d,
        von_mises_mpa=vm_mpa,
        plastic_strain=eps_p,
        connector_failed=conn_failed,
        time_th_ms=time_th,
        rwall_force_kn=force_kn,
        internal_energy_j=ie_j,
        kinetic_energy_j=ke_j,
        hourglass_energy_j=hg_j,
        contact_energy_j=contact_j,
        triaxiality=triax,
        damage=damage,
        initial_thickness_mm=forming.thickness_node_mm,
        initial_epsp=forming.initial_epsp_node,
        initial_damage=forming.initial_damage_node,
        martensite_fraction=forming.martensite_fraction_node,
        added_mass_ratio=0.0025,
        normal_termination=True,
    )
