"""OpenRadioss / OpenCourant Starter (_0000.rad) and Engine (_0001.rad) deck writer.

Every keyword card is formatted strictly according to the official OpenCourant/OpenRadioss
`hm_cfg_files` specifications (radioss2022–2026) in the automotive consistent unit system:
    mm, kg, ms -> Force = kN, Stress = GPa, Energy = J, Velocity = mm/ms (= m/s).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from cfk.forming.stamping_state import build_forming_state, write_radioss_forming_state
from cfk.materials.triaxiality import BiQuadFractureCard
from cfk.mesh.crashbox_assembly import AssemblyMesh
from cfk.schemas import DoEConfig, SimulationParameters


def _i10(val: int) -> str:
    return f"{val:>10d}"


def _f20(val: float) -> str:
    return f"{val:>20.6E}"


def _blank(n: int) -> str:
    return " " * n


def _write_node_block(
    mesh: AssemblyMesh,
    extra_nodes: list[tuple[int, float, float, float]] | None = None,
) -> list[str]:
    lines = ["/NODE"]
    for idx, (x, y, z) in enumerate(mesh.nodes, start=1):
        lines.append(f"{_i10(idx)}{_f20(float(x))}{_f20(float(y))}{_f20(float(z))}")
    if extra_nodes:
        for nid, x, y, z in extra_nodes:
            lines.append(f"{_i10(nid)}{_f20(x)}{_f20(y)}{_f20(z)}")
    return lines


def _write_shell_blocks(
    mesh: AssemblyMesh,
    tailor_split_x_mm: float | None = None,
) -> list[str]:
    """Emit /SHELL blocks preserving canonical 1..E element IDs.

    When `tailor_split_x_mm` is set, crash-box shells in the rear martensitic zone
    (centroid x <= tailor_split_x_mm) are assigned to /SHELL/5 (upper) and /SHELL/6 (lower)
    while retaining their exact 1-based element IDs for /INISHE state-file mapping.
    """
    grouped: dict[int, list[tuple[int, tuple[int, int, int, int]]]] = {}
    for ei, (part_id, q) in enumerate(zip(mesh.element_part_ids, mesh.quads, strict=True), start=1):
        pid = int(part_id)
        if tailor_split_x_mm is not None and pid in (1, 2):
            x_mid = float(mesh.nodes[q, 0].mean())
            if x_mid <= tailor_split_x_mm:
                pid = 5 if pid == 1 else 6
        grouped.setdefault(pid, []).append(
            (ei, (int(q[0]) + 1, int(q[1]) + 1, int(q[2]) + 1, int(q[3]) + 1))
        )

    lines: list[str] = []
    for pid in sorted(grouped):
        lines.append(f"/SHELL/{pid}")
        for elem_id, (n1, n2, n3, n4) in grouped[pid]:
            lines.append(f"{_i10(elem_id)}{_i10(n1)}{_i10(n2)}{_i10(n3)}{_i10(n4)}")
    return lines


def _write_connector_blocks(mesh: AssemblyMesh) -> list[str]:
    """Emit /SPRING elements grouped by connector type (part IDs 101, 102, 103)."""
    type_to_pid = {
        "flange_spotweld": 101,
        "front_mount": 102,
        "rear_mount": 103,
    }
    lines: list[str] = []
    elem_id = mesh.n_elements + 1
    for ctype, pid in type_to_pid.items():
        group = [c for c in mesh.connectors if c.connector_type == ctype]
        if not group:
            continue
        lines.append(f"/SPRING/{pid}")
        for conn in group:
            lines.append(f"{_i10(elem_id)}{_i10(conn.node_i + 1)}{_i10(conn.node_j + 1)}")
            elem_id += 1
    return lines


def _write_grnod_block(grnod_id: int, title: str, node_ids_0based: list[int]) -> list[str]:
    lines = [f"/GRNOD/NODE/{grnod_id}", title]
    row: list[str] = []
    for nid in node_ids_0based:
        row.append(_i10(nid + 1))
        if len(row) == 10:
            lines.append("".join(row))
            row = []
    if row:
        lines.append("".join(row))
    return lines


def _write_prop_shell(prop_id: int, title: str, thickness_mm: float) -> list[str]:
    """Emit /PROP/SHELL formatted strictly per OpenCourant prop_p1_shell.cfg."""
    return [
        f"/PROP/SHELL/{prop_id}",
        title,
        # Ishell(24=QEPH) Ismstr(2) Ish3n(2) Idrill(0) Ipinch(0) blank(10) P_Thick_Fail(0)
        f"{_i10(24)}{_i10(2)}{_i10(2)}{_i10(0)}{_i10(0)}{_blank(10)}{_f20(0.0)}",
        # Hm Hf Hr Dm Dn
        f"{_f20(0.0)}{_f20(0.0)}{_f20(0.0)}{_f20(0.0)}{_f20(0.0)}",
        # N(5) blank(10) Thick(20) Ashear(20) blank(10) Ithick(1) Iplas(1) Ipos(0)
        f"{_i10(5)}{_blank(10)}{_f20(thickness_mm)}{_f20(0.0)}{_blank(10)}{_i10(1)}{_i10(1)}{_i10(0)}",
    ]


def _write_prop_type13(
    prop_id: int,
    title: str,
    mass_kg: float,
    inertia: float,
    k_trans: float,
    k_rot: float,
    d_max_trans: float,
    d_max_rot: float,
    enable_failure: bool = True,
) -> list[str]:
    """Emit /PROP/TYPE13 (SPR_BEAM) formatted strictly per OpenCourant prop_p13_spr_beam.cfg."""
    ifail = 1 if enable_failure else 0
    lines = [
        f"/PROP/TYPE13/{prop_id}",
        title,
        # Mass(20) Inertia(20) skew_ID(10) sens_ID(10) Isflag(10) Ifail(10) Ileng(10) Ifail2(10)
        f"{_f20(mass_kg)}{_f20(inertia)}{_i10(0)}{_i10(0)}{_i10(0)}{_i10(ifail)}{_i10(0)}{_i10(0)}",
    ]
    # 6 DOF blocks: Tx, Ty, Tz, Rx, Ry, Rz (3 lines each)
    dof_specs = [
        (k_trans, 0.05, d_max_trans),
        (k_trans * 0.8, 0.05, d_max_trans),
        (k_trans * 0.8, 0.05, d_max_trans),
        (k_rot, 0.01, d_max_rot),
        (k_rot, 0.01, d_max_rot),
        (k_rot, 0.01, d_max_rot),
    ]
    for k_val, c_val, d_max in dof_specs:
        # K C A B D
        lines.append(f"{_f20(k_val)}{_f20(c_val)}{_f20(0.0)}{_f20(0.0)}{_f20(0.0)}")
        # fct1 H fct2 fct3 fct4 blank(10) DeltaMin DeltaMax
        lines.append(
            f"{_i10(0)}{_i10(0)}{_i10(0)}{_i10(0)}{_i10(0)}{_blank(10)}{_f20(-d_max)}{_f20(d_max)}"
        )
        # F E Ascale Hscale
        lines.append(f"{_f20(0.0)}{_f20(0.0)}{_f20(1.0)}{_f20(1.0)}")

    # Velocity/failure interaction block (Vo Wo Fcut Fsmooth + 6 lines of c n alpha beta)
    lines.append(f"{_f20(1.0)}{_f20(1.0)}{_f20(0.0)}{_i10(0)}")
    for _ in range(6):
        lines.append(f"{_f20(0.0)}{_f20(1.0)}{_f20(1.0)}{_f20(2.0)}")
    return lines


def write_radioss_deck(
    mesh: AssemblyMesh,
    params: SimulationParameters,
    doe_cfg: DoEConfig,
    run_dir: Path,
    job_name: str = "crashbox",
) -> tuple[Path, Path]:
    """Write OpenCourant/OpenRadioss Starter (_0000.rad), Engine (_0001.rad), and params.json."""
    run_dir.mkdir(parents=True, exist_ok=True)
    starter_path = run_dir / f"{job_name}_0000.rad"
    engine_path = run_dir / f"{job_name}_0001.rad"

    # Convert MPa -> GPa for consistent (mm, kg, ms) unit system
    sigma_y_gpa = params.yield_stress_mpa * 1e-3
    b_hard_gpa = params.hardening_modulus_mpa * 1e-3
    sigma_max_gpa = sigma_y_gpa + 0.55 * b_hard_gpa

    # Calibrated spotweld stiffness & rupture elongation (mm) for 10 mm shell mesh:
    # Nominal ID welds (10-18 kN) -> d_max = 2.5-4.5 mm (hold closed box); OOD weak welds -> 0.5-0.9 mm (unzip)
    weld_k = 40.0  # kN/mm
    weld_dmax = max(0.45, 0.25 * params.weld_failure_force_kn)
    mount_k = 150.0  # Non-failing structural mounts anchoring box to backing plate & bumper beam
    mount_dmax = 20.0

    # Moving rigid wall node at X = box_length + 3.0 mm impacting along (-cos a, sin a, 0)
    angle_rad = math.radians(params.impact_angle_deg)
    nx_w = -math.cos(angle_rad)
    ny_w = math.sin(angle_rad)
    x_wall = doe_cfg.geometry.box_length_mm + 3.0
    vx_wall = params.impact_velocity_ms * nx_w  # mm/ms == m/s
    vy_wall = params.impact_velocity_ms * ny_w
    rwall_node_id = mesh.n_nodes + 1  # 1-based dedicated rigid wall node

    # Triaxiality-dependent /FAIL/BIQUAD fracture card (M-Flag=0, user-defined c1..c5)
    biquad = BiQuadFractureCard.from_key_strains(
        c2_shear=params.biquad_c2_shear,
        c3_uniaxial=params.biquad_c3_uniaxial,
        c4_plane_strain=params.biquad_c4_plane_strain,
        el_ref_mm=doe_cfg.geometry.element_size_mm,
    )

    starter_lines: list[str] = [
        "#RADIOSS STARTER",
        "#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|",
        "/BEGIN",
        f"{params.run_id[:80]}",
        "      2022         0",
        "                  kg                  mm                  ms",
        "                  kg                  mm                  ms",
        "#",
        "# ---- Materials (Johnson-Cook LAW2 + Triaxiality-Dependent /FAIL/BIQUAD Fracture) ----",
        "/MAT/PLAS_JOHNS/1",
        "Crashbox_AHSS",
        f"{_f20(7.85e-6)}",
        f"{_f20(210.0)}{_f20(0.30)}{_i10(0)}{_i10(0)}{_f20(0.0)}",
        f"{_f20(sigma_y_gpa)}{_f20(b_hard_gpa)}{_f20(0.45)}{_f20(0.0)}{_f20(sigma_max_gpa)}",
        f"{_f20(0.0)}{_f20(0.0)}{_i10(0)}{_i10(0)}{_f20(0.0)}{_f20(0.0)}",
        f"{_f20(0.0)}{_f20(0.0)}{_f20(0.0)}{_f20(0.0)}{_f20(0.0)}",
        # /FAIL/BIQUAD/{mat_id} — Radioss 2022 2-line format (NO title line)
        "/FAIL/BIQUAD/1",
        f"{_f20(biquad.c1_compression)}{_f20(biquad.c2_shear)}{_f20(biquad.c3_uniaxial)}{_f20(biquad.c4_plane_strain)}{_f20(biquad.c5_biaxial)}",
        f"{_f20(0.0)}{_i10(0)}{_i10(1)}{_f20(0.0)}{_blank(10)}{_i10(0)}{_f20(biquad.el_ref_mm)}",
        "/MAT/PLAS_JOHNS/2",
        "Bumper_Beam_Steel",
        f"{_f20(7.85e-6)}",
        f"{_f20(210.0)}{_f20(0.30)}{_i10(0)}{_i10(0)}{_f20(0.0)}",
        f"{_f20(max(0.35, sigma_y_gpa * 1.15))}{_f20(b_hard_gpa)}{_f20(0.45)}{_f20(0.32)}{_f20(sigma_max_gpa * 1.15)}",
        f"{_f20(0.0)}{_f20(0.0)}{_i10(0)}{_i10(0)}{_f20(0.0)}{_f20(0.0)}",
        f"{_f20(0.0)}{_f20(0.0)}{_f20(0.0)}{_f20(0.0)}{_f20(0.0)}",
        "/MAT/ELAST/3",
        "Backing_Plate_Steel",
        f"{_f20(7.85e-6)}",
        f"{_f20(210.0)}{_f20(0.30)}",
    ]
    # Bi-zone Tailor-Tempered Hot Stamping: rear martensitic zone uses exact UHSS /FAIL/BIQUAD
    is_tailor_tempered = params.tailor_tempered_gradient > 0.05
    tailor_split_x_mm = 0.45 * doe_cfg.geometry.box_length_mm if is_tailor_tempered else None
    if is_tailor_tempered:
        biquad_uhss = BiQuadFractureCard.from_key_strains(
            c2_shear=0.18,
            c3_uniaxial=0.15,
            c4_plane_strain=0.08,
            el_ref_mm=doe_cfg.geometry.element_size_mm,
        )
        starter_lines.extend(
            [
                "/MAT/PLAS_JOHNS/4",
                "Crashbox_UHSS_Martensite",
                f"{_f20(7.85e-6)}",
                f"{_f20(210.0)}{_f20(0.30)}{_i10(0)}{_i10(0)}{_f20(0.0)}",
                f"{_f20(1.050)}{_f20(0.650)}{_f20(0.45)}{_f20(0.0)}{_f20(1.420)}",
                f"{_f20(0.0)}{_f20(0.0)}{_i10(0)}{_i10(0)}{_f20(0.0)}{_f20(0.0)}",
                f"{_f20(0.0)}{_f20(0.0)}{_f20(0.0)}{_f20(0.0)}{_f20(0.0)}",
                "/FAIL/BIQUAD/4",
                f"{_f20(biquad_uhss.c1_compression)}{_f20(biquad_uhss.c2_shear)}{_f20(biquad_uhss.c3_uniaxial)}{_f20(biquad_uhss.c4_plane_strain)}{_f20(biquad_uhss.c5_biaxial)}",
                f"{_f20(0.0)}{_i10(0)}{_i10(1)}{_f20(0.0)}{_blank(10)}{_i10(0)}{_f20(biquad_uhss.el_ref_mm)}",
            ]
        )

    starter_lines.extend(
        [
            "#",
            "# ---- Shell Properties (QEPH Ishell=24, 5 integration points) ----",
        ]
    )
    starter_lines.extend(_write_prop_shell(1, "Crashbox_Shell_Prop", params.box_thickness_mm))
    starter_lines.extend(_write_prop_shell(2, "Bumper_Shell_Prop", params.beam_thickness_mm))
    starter_lines.extend(_write_prop_shell(3, "Backing_Shell_Prop", 4.0))

    starter_lines.extend(
        [
            "#",
            "# ---- Destructible Connector Properties (/PROP/TYPE13 SPR_BEAM) ----",
        ]
    )
    starter_lines.extend(
        _write_prop_type13(
            101,
            "Flange_Spotweld_Destructible",
            0.002,
            0.05,
            weld_k,
            8.0,
            weld_dmax,
            0.8,
            enable_failure=True,
        )
    )
    starter_lines.extend(
        _write_prop_type13(
            102,
            "Structural_Mount_Connector",
            0.005,
            0.10,
            mount_k,
            40.0,
            mount_dmax,
            2.0,
            enable_failure=False,
        )
    )

    starter_lines.extend(
        [
            "#",
            "# ---- Parts ----",
            "/PART/1",
            "crashbox_upper",
            f"{_i10(1)}{_i10(1)}{_i10(0)}{_f20(0.0)}",
            "/PART/2",
            "crashbox_lower",
            f"{_i10(1)}{_i10(1)}{_i10(0)}{_f20(0.0)}",
            "/PART/3",
            "bumper_beam",
            f"{_i10(2)}{_i10(2)}{_i10(0)}{_f20(0.0)}",
            "/PART/4",
            "backing_plate",
            f"{_i10(3)}{_i10(3)}{_i10(0)}{_f20(0.0)}",
        ]
    )
    if is_tailor_tempered:
        starter_lines.extend(
            [
                "/PART/5",
                "crashbox_upper_martensite",
                f"{_i10(1)}{_i10(4)}{_i10(0)}{_f20(0.0)}",
                "/PART/6",
                "crashbox_lower_martensite",
                f"{_i10(1)}{_i10(4)}{_i10(0)}{_f20(0.0)}",
            ]
        )
    starter_lines.extend(
        [
            "/PART/101",
            "flange_spotwelds",
            f"{_i10(101)}{_i10(0)}{_i10(0)}{_f20(0.0)}",
            "/PART/102",
            "front_mounts",
            f"{_i10(102)}{_i10(0)}{_i10(0)}{_f20(0.0)}",
            "/PART/103",
            "rear_mounts",
            f"{_i10(102)}{_i10(0)}{_i10(0)}{_f20(0.0)}",
            "#",
            "# ---- Nodes, Shells, Connectors & Sets ----",
        ]
    )

    starter_lines.extend(_write_node_block(mesh, extra_nodes=[(rwall_node_id, x_wall, 0.0, 0.0)]))
    starter_lines.extend(_write_shell_blocks(mesh, tailor_split_x_mm=tailor_split_x_mm))
    starter_lines.extend(_write_connector_blocks(mesh))
    # Exclude clamped rear backing-plate nodes from RWALL / contact node group (avoids kinematic conflict)
    clamped_set = {int(n) for n in mesh.clamped_node_ids}
    free_nodes = [n for n in range(mesh.n_nodes) if n not in clamped_set]
    starter_lines.extend(
        _write_grnod_block(1, "Rear_Clamped_Nodes", [int(n) for n in mesh.clamped_node_ids])
    )
    starter_lines.extend(_write_grnod_block(2, "Free_Structure_Nodes", free_nodes))

    starter_lines.extend(
        [
            "/BCS/1",
            "Clamp_Backing_Plate",
            f"   111 111{_i10(0)}{_i10(1)}",
            "#",
            "# ---- General Self-Contact (/INTER/TYPE7) ----",
            "/SURF/PART/1",
            "All_Shell_Parts",
            (
                f"{_i10(1)}{_i10(2)}{_i10(3)}{_i10(4)}{_i10(5)}{_i10(6)}"
                if is_tailor_tempered
                else f"{_i10(1)}{_i10(2)}{_i10(3)}{_i10(4)}"
            ),
            "/INTER/TYPE7/1",
            "Self_And_Part_Contact",
            # grnod_id surf_id Istf Ithe Igap blank(10) Ibag Idel Icurv Iadm
            f"{_i10(2)}{_i10(1)}{_i10(4)}{_i10(0)}{_i10(2)}{_blank(10)}{_i10(0)}{_i10(2)}{_i10(0)}{_i10(0)}",
            # Fscalegap(0.8) Gap_max(2.5 mm) Fpenmax blank(20) Itied
            f"{_f20(0.8)}{_f20(2.5)}{_f20(0.0)}{_blank(20)}{_i10(0)}",
            # Stmin(1.0) Stmax Percent_mesh_size dtmin Irem_gap(2=deactivate immediate neighbors) Irem_i2
            f"{_f20(1.0)}{_f20(0.0)}{_f20(0.0)}{_f20(0.0)}{_i10(2)}{_i10(0)}",
            # Stfac Fric GAPmin(1.0 mm) Tstart Tstop
            f"{_f20(1.0)}{_f20(0.20)}{_f20(1.0)}{_f20(0.0)}{_f20(0.0)}",
            # blank(7) IBC(3) blank(20) Inacti(6) VIS_S VIS_F Bumult
            f"{_blank(7)}000{_blank(20)}{_i10(6)}{_f20(0.05)}{_f20(1.0)}{_f20(0.0)}",
            # Ifric Ifiltr Xfreq Iform(2=stiffness friction) sens_ID fct_IDF AscaleF fric_ID
            f"{_i10(0)}{_i10(0)}{_f20(0.0)}{_i10(2)}{_i10(0)}{_i10(0)}{_f20(0.0)}{_i10(0)}",
            "#",
            "# ---- Moving Rigid Wall Impactor (/RWALL/PLANE) ----",
            "/RWALL/PLANE/1",
            "Rigid_Impactor_Wall",
            # node_ID Slide(2=friction) grnd_ID1(2=free nodes) grnd_ID2(1=exclude clamped) Iform(0)
            f"{_i10(rwall_node_id)}{_i10(2)}{_i10(2)}{_i10(1)}{_i10(0)}",
            # d fric Diameter blank(20) ifq(0)
            f"{_f20(5.0)}{_f20(0.20)}{_f20(0.0)}{_blank(20)}{_i10(0)}",
            # Mass VX0 VY0 VZ0 (since node_ID != 0)
            f"{_f20(params.impactor_mass_kg)}{_f20(vx_wall)}{_f20(vy_wall)}{_f20(0.0)}",
            # XM1 YM1 ZM1 (point defining wall normal direction from node_ID)
            f"{_f20(x_wall + 100.0 * nx_w)}{_f20(100.0 * ny_w)}{_f20(0.0)}",
        ]
    )

    # Forming-to-Crash initial state (.sta file with /INISHE/THICK/ & /INISHE/EPSP/)
    forming = build_forming_state(mesh, params, doe_cfg.geometry)
    if forming.has_forming_history:
        sta_name = f"{job_name}_forming.sta"
        write_radioss_forming_state(mesh, forming, run_dir / sta_name)
        starter_lines.extend(
            [
                "#",
                "# ---- Forming-to-Crash Mapped Initial State (/INISHE/THICK/ & /INISHE/EPSP/) ----",
                f"#include {sta_name}",
            ]
        )

    # Spring element IDs for flange spotwelds (1 element ID per line for clean /TH/SPRING syntax)
    n_flange_welds = sum(1 for c in mesh.connectors if c.connector_type == "flange_spotweld")
    spotweld_eids = list(range(mesh.n_elements + 1, mesh.n_elements + 1 + n_flange_welds))
    spotweld_rows = [_i10(eid) for eid in spotweld_eids]

    starter_lines.extend(
        [
            "#",
            "# ---- Time-History Output Requests (Globally Unique TH Group IDs: 1, 2, 3) ----",
            "/TH/PART/1",
            "Parts_Energy_History",
            "DEF       ",
            f"{_i10(1)}{_i10(2)}{_i10(3)}{_i10(4)}{_i10(101)}",
            "/TH/RWALL/2",
            "Rigid_Wall_Force_History",
            "DEF       ",
            f"{_i10(1)}",
            "/TH/SPRING/3",
            "Spotweld_Force_History",
            "DEF       ",
            *spotweld_rows,
            "/END",
        ]
    )

    engine_lines = [
        "/VERS/2022",
        f"/RUN/{job_name}/1/",
        f"{doe_cfg.t_end_ms:.6E}",
        "/DT/NODA/CST/0",
        "0.67 0.0005",
        "/PRINT/-500",
        "/TFILE/0",
        f"{doe_cfg.dt_th_ms:.6E}",
        "/ANIM/DT",
        f"0.0 {doe_cfg.dt_anim_ms:.6E}",
        "/ANIM/VECT/DISP",
        "/ANIM/VECT/VEL",
        "/ANIM/SHELL/EPSP/ALL",
        "/ANIM/ELEM/VONM",
        "/ANIM/SHELL/DAMG/MEAN",
        "/ANIM/ELEM/HOURG",
        "/RFILE/2",
    ]

    starter_path.write_text("\n".join(starter_lines) + "\n", encoding="utf-8")
    engine_path.write_text("\n".join(engine_lines) + "\n", encoding="utf-8")
    (run_dir / "params.json").write_text(
        json.dumps(params.model_dump(), indent=2) + "\n", encoding="utf-8"
    )
    return starter_path, engine_path
