"""Procedural multi-part automotive crash-box assembly mesh with destructible connectors.

Unit system: mm, kg, ms (Force = kN, Stress = GPa, Energy = J, Velocity = mm/ms = m/s).

Parts:
    1: crashbox_upper  - Upper hat-section channel with lateral flanges and crush triggers
    2: crashbox_lower  - Lower hat-section channel with lateral flanges and crush triggers
    3: bumper_beam     - Front transverse bumper beam distributing impact load
    4: backing_plate   - Rear clamped chassis mounting plate

Connectors (mirroring Crashtral's explicit connector tokens):
    - flange_spotweld: Destructible spotwelds joining upper & lower flanges along +-Y
    - front_mount:     Structural joints connecting crash-box front end to bumper_beam
    - rear_mount:      Structural joints connecting crash-box rear end to backing_plate
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cfk.schemas import GeometryConfig

PART_NAMES: dict[int, str] = {
    1: "crashbox_upper",
    2: "crashbox_lower",
    3: "bumper_beam",
    4: "backing_plate",
}


@dataclass(frozen=True)
class ConnectorDef:
    """Explicit structural connector joining two nodes on different parts."""

    connector_id: int
    node_i: int  # 0-based node index
    node_j: int  # 0-based node index
    part_i: int  # 1-based part ID
    part_j: int  # 1-based part ID
    connector_type: str  # flange_spotweld | front_mount | rear_mount


@dataclass
class AssemblyMesh:
    """Complete finite-element mesh representation of the 4-part crash-box assembly."""

    nodes: NDArray[np.float64]  # (N, 3) coordinates in mm
    quads: NDArray[np.int64]  # (E, 4) 0-based quad4 connectivity
    element_part_ids: NDArray[np.int64]  # (E,) 1-based part ID per element
    node_part_ids: NDArray[np.int64]  # (N,) primary 1-based part ID per node
    connectors: list[ConnectorDef]
    clamped_node_ids: NDArray[np.int64]  # 0-based nodes with SPC rear constraints
    part_names: dict[int, str]

    @property
    def n_nodes(self) -> int:
        return int(self.nodes.shape[0])

    @property
    def n_elements(self) -> int:
        return int(self.quads.shape[0])

    @property
    def n_connectors(self) -> int:
        return len(self.connectors)

    def part_element_mask(self, part_id: int) -> NDArray[np.bool_]:
        return np.asarray(self.element_part_ids == part_id, dtype=np.bool_)

    def estimate_structural_mass_kg(
        self,
        box_thickness_mm: float,
        beam_thickness_mm: float,
        backing_thickness_mm: float = 4.0,
        steel_density_kg_mm3: float = 7.85e-6,
        beam_density_kg_mm3: float = 7.85e-6,
    ) -> float:
        """Compute total structural mass (kg) from quad element areas and shell thicknesses."""
        p0 = self.nodes[self.quads[:, 0]]
        p1 = self.nodes[self.quads[:, 1]]
        p2 = self.nodes[self.quads[:, 2]]
        p3 = self.nodes[self.quads[:, 3]]
        tri1 = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
        tri2 = 0.5 * np.linalg.norm(np.cross(p2 - p0, p3 - p0), axis=1)
        areas = tri1 + tri2

        thickness = np.where(
            np.isin(self.element_part_ids, [1, 2]),
            box_thickness_mm,
            np.where(self.element_part_ids == 3, beam_thickness_mm, backing_thickness_mm),
        )
        density = np.where(
            self.element_part_ids == 3,
            beam_density_kg_mm3,
            steel_density_kg_mm3,
        )
        return float(np.sum(areas * thickness * density))


def _build_hat_profile_points(
    width: float,
    half_height: float,
    flange_width: float,
    elem_size: float,
    sign_z: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int, int]:
    """Generate 2D cross-section (y, z) coordinates for an upper (+1) or lower (-1) hat section.

    Returns:
        y_pts, z_pts, left_flange_mid_idx, right_flange_mid_idx
    """
    half_w = width / 2.0
    n_flange = max(1, round(flange_width / elem_size))
    n_wall = max(2, round(half_height / elem_size))
    n_top = max(3, round(width / elem_size))

    # Left flange: -(half_w + flange_width) -> -half_w at z = sign_z * 0.5 (small clearance gap)
    z_gap = sign_z * 0.6
    y_lf = np.linspace(-(half_w + flange_width), -half_w, n_flange + 1)
    z_lf = np.full_like(y_lf, z_gap)

    # Left web: z_gap -> sign_z * half_height
    y_lw = np.full(n_wall + 1, -half_w)[1:]
    z_lw = np.linspace(z_gap, sign_z * half_height, n_wall + 1)[1:]

    # Crown/bottom face: -half_w -> +half_w
    y_top = np.linspace(-half_w, half_w, n_top + 1)[1:]
    z_top = np.full_like(y_top, sign_z * half_height)

    # Right web: sign_z * half_height -> z_gap
    y_rw = np.full(n_wall + 1, half_w)[1:]
    z_rw = np.linspace(sign_z * half_height, z_gap, n_wall + 1)[1:]

    # Right flange: +half_w -> +(half_w + flange_width)
    y_rf = np.linspace(half_w, half_w + flange_width, n_flange + 1)[1:]
    z_rf = np.full_like(y_rf, z_gap)

    y_all = np.concatenate([y_lf, y_lw, y_top, y_rw, y_rf])
    z_all = np.concatenate([z_lf, z_lw, z_top, z_rw, z_rf])

    left_flange_idx = n_flange // 2
    right_flange_idx = len(y_all) - 1 - (n_flange // 2)
    return y_all, z_all, left_flange_idx, right_flange_idx


def _extrude_profile_to_grid(
    x_coords: NDArray[np.float64],
    y_prof: NDArray[np.float64],
    z_prof: NDArray[np.float64],
    n_triggers: int,
    trigger_depth: float,
    half_height: float,
    sign_z: float,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Extrude a 2D open profile along X with optional sinusoidal crush-initiating triggers."""
    nx = len(x_coords)
    np_sec = len(y_prof)
    box_len = float(x_coords[-1] - x_coords[0])

    nodes = np.zeros((nx, np_sec, 3), dtype=np.float64)
    for ix, x in enumerate(x_coords):
        # Smooth localized crush beads on crown & webs (away from end mounts and flanges)
        bead = 0.0
        if n_triggers > 0 and trigger_depth > 0.0:
            xi = (x - x_coords[0]) / box_len
            for k in range(n_triggers):
                center = 0.25 + 0.5 * (k + 0.5) / n_triggers
                bead += trigger_depth * float(np.exp(-(((xi - center) / 0.045) ** 2)))

        y_row = y_prof.copy()
        z_row = z_prof.copy()
        if bead > 0.0:
            # Indent crown slightly inward to trigger progressive axial folding
            crown_mask = np.abs(np.abs(z_row) - half_height) < 1e-3
            z_row[crown_mask] -= sign_z * bead

        nodes[ix, :, 0] = x
        nodes[ix, :, 1] = y_row
        nodes[ix, :, 2] = z_row

    quads_list: list[tuple[int, int, int, int]] = []
    for ix in range(nx - 1):
        for ip in range(np_sec - 1):
            n0 = ix * np_sec + ip
            n1 = (ix + 1) * np_sec + ip
            n2 = (ix + 1) * np_sec + (ip + 1)
            n3 = ix * np_sec + (ip + 1)
            quads_list.append((n0, n1, n2, n3))

    return nodes.reshape(-1, 3), np.asarray(quads_list, dtype=np.int64)


def _build_flat_plate(
    x_val: float,
    y_span: float,
    z_span: float,
    elem_size: float,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Build a structured quad4 plate lying in the Y-Z plane at coordinate X = x_val."""
    ny = max(4, round(y_span / elem_size))
    nz = max(4, round(z_span / elem_size))
    ys = np.linspace(-y_span / 2.0, y_span / 2.0, ny + 1)
    zs = np.linspace(-z_span / 2.0, z_span / 2.0, nz + 1)

    nodes = np.zeros((ny + 1, nz + 1, 3), dtype=np.float64)
    for iy, y in enumerate(ys):
        for iz, z in enumerate(zs):
            nodes[iy, iz] = (x_val, y, z)

    quads: list[tuple[int, int, int, int]] = []
    stride = nz + 1
    for iy in range(ny):
        for iz in range(nz):
            n0 = iy * stride + iz
            n1 = (iy + 1) * stride + iz
            n2 = (iy + 1) * stride + (iz + 1)
            n3 = iy * stride + (iz + 1)
            quads.append((n0, n1, n2, n3))

    return nodes.reshape(-1, 3), np.asarray(quads, dtype=np.int64)


def _nearest_node(
    target_pt: NDArray[np.float64],
    candidate_nodes: NDArray[np.float64],
    candidate_offset: int,
) -> int:
    dists = np.linalg.norm(candidate_nodes - target_pt[None, :], axis=1)
    return candidate_offset + int(np.argmin(dists))


def build_crashbox_assembly(cfg: GeometryConfig) -> AssemblyMesh:
    """Build the 4-part parametric crash-box assembly with explicit weld and mount connectors."""
    elem_size = cfg.element_size_mm
    nx = max(8, round(cfg.box_length_mm / elem_size))
    x_coords = np.linspace(2.0, cfg.box_length_mm - 2.0, nx + 1)
    half_h = cfg.box_height_mm / 2.0
    flange_w = max(14.0, 1.5 * elem_size)

    # Part 1: upper hat channel
    y_u, z_u, lf_idx, rf_idx = _build_hat_profile_points(
        cfg.box_width_mm, half_h, flange_w, elem_size, sign_z=+1.0
    )
    nodes_1, quads_1 = _extrude_profile_to_grid(
        x_coords, y_u, z_u, cfg.n_triggers, cfg.trigger_depth_mm, half_h, sign_z=+1.0
    )
    np_sec = len(y_u)

    # Part 2: lower hat channel
    y_l, z_l, _, _ = _build_hat_profile_points(
        cfg.box_width_mm, half_h, flange_w, elem_size, sign_z=-1.0
    )
    nodes_2, quads_2 = _extrude_profile_to_grid(
        x_coords, y_l, z_l, cfg.n_triggers, cfg.trigger_depth_mm, half_h, sign_z=-1.0
    )

    # Part 3: front bumper cross-beam at X = box_length_mm
    nodes_3, quads_3 = _build_flat_plate(
        x_val=cfg.box_length_mm,
        y_span=cfg.beam_length_mm,
        z_span=cfg.beam_height_mm,
        elem_size=elem_size,
    )

    # Part 4: rear clamped backing plate at X = 0.0
    nodes_4, quads_4 = _build_flat_plate(
        x_val=0.0,
        y_span=cfg.box_width_mm + 2.0 * flange_w + 20.0,
        z_span=cfg.box_height_mm + 20.0,
        elem_size=elem_size,
    )

    # Concatenate parts with contiguous node/element offsets
    off_1 = 0
    off_2 = off_1 + len(nodes_1)
    off_3 = off_2 + len(nodes_2)
    off_4 = off_3 + len(nodes_3)

    all_nodes = np.vstack([nodes_1, nodes_2, nodes_3, nodes_4])
    all_quads = np.vstack(
        [
            quads_1 + off_1,
            quads_2 + off_2,
            quads_3 + off_3,
            quads_4 + off_4,
        ]
    )
    elem_part_ids = np.concatenate(
        [
            np.full(len(quads_1), 1, dtype=np.int64),
            np.full(len(quads_2), 2, dtype=np.int64),
            np.full(len(quads_3), 3, dtype=np.int64),
            np.full(len(quads_4), 4, dtype=np.int64),
        ]
    )
    node_part_ids = np.concatenate(
        [
            np.full(len(nodes_1), 1, dtype=np.int64),
            np.full(len(nodes_2), 2, dtype=np.int64),
            np.full(len(nodes_3), 3, dtype=np.int64),
            np.full(len(nodes_4), 4, dtype=np.int64),
        ]
    )

    # Build explicit structural connectors
    connectors: list[ConnectorDef] = []
    cid = 1

    # 1. Lateral flange spotwelds between upper (1) and lower (2) hats every ~25-30 mm
    weld_step = max(2, round(28.0 / elem_size))
    for ix in range(1, nx, weld_step):
        for fl_idx in (lf_idx, rf_idx):
            ni = off_1 + ix * np_sec + fl_idx
            nj = off_2 + ix * np_sec + fl_idx
            connectors.append(
                ConnectorDef(
                    connector_id=cid,
                    node_i=ni,
                    node_j=nj,
                    part_i=1,
                    part_j=2,
                    connector_type="flange_spotweld",
                )
            )
            cid += 1

    # 2. Front mounting connectors (crash-box front ring -> bumper beam)
    mount_prof_indices = sorted({lf_idx, np_sec // 4, np_sec // 2, (3 * np_sec) // 4, rf_idx})
    for part_id, part_off in ((1, off_1), (2, off_2)):
        for ip in mount_prof_indices:
            ni = part_off + nx * np_sec + ip
            nj = _nearest_node(all_nodes[ni], nodes_3, off_3)
            connectors.append(
                ConnectorDef(
                    connector_id=cid,
                    node_i=ni,
                    node_j=nj,
                    part_i=part_id,
                    part_j=3,
                    connector_type="front_mount",
                )
            )
            cid += 1

    # 3. Rear mounting connectors (crash-box rear ring -> backing plate)
    for part_id, part_off in ((1, off_1), (2, off_2)):
        for ip in mount_prof_indices:
            ni = part_off + 0 * np_sec + ip
            nj = _nearest_node(all_nodes[ni], nodes_4, off_4)
            connectors.append(
                ConnectorDef(
                    connector_id=cid,
                    node_i=ni,
                    node_j=nj,
                    part_i=part_id,
                    part_j=4,
                    connector_type="rear_mount",
                )
            )
            cid += 1

    # Clamp all nodes on the rear backing plate (Part 4)
    clamped_node_ids = np.arange(off_4, off_4 + len(nodes_4), dtype=np.int64)

    return AssemblyMesh(
        nodes=all_nodes,
        quads=all_quads,
        element_part_ids=elem_part_ids,
        node_part_ids=node_part_ids,
        connectors=connectors,
        clamped_node_ids=clamped_node_ids,
        part_names=dict(PART_NAMES),
    )
