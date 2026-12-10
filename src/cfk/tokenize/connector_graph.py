"""Explicit connector token graph linking geodesic patches across joints and spotwelds.

Directly inspired by Crashtral's Armadillo tokenization, where welds, joints, and mounts are
represented as first-class connector tokens so the neural model can attend to local load transfer
and joint failure events.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cfk.io.radioss_reader import CrashTrajectory
from cfk.mesh.crashbox_assembly import AssemblyMesh
from cfk.tokenize.geodesic_patches import GeodesicPatchPartition, partition_mesh_geodesic

CONNECTOR_TYPE_TO_ID: dict[str, int] = {
    "flange_spotweld": 0,
    "front_mount": 1,
    "rear_mount": 2,
}


@dataclass(frozen=True)
class ConnectorToken:
    """First-class structural connector token linking two geodesic patches."""

    connector_id: int
    patch_i: int
    patch_j: int
    part_i: int
    part_j: int
    connector_type: str
    midpoint_mm: tuple[float, float, float]
    length_mm: float


@dataclass
class TokenizedAssembly:
    """Hierarchical token graph (Geodesic Patches + Explicit Connector Tokens)."""

    partition: GeodesicPatchPartition
    connector_tokens: list[ConnectorToken]
    connector_edges: NDArray[np.int64]  # (C, 2) [patch_i, patch_j]

    def encode_trajectory_tokens(
        self,
        traj: CrashTrajectory,
    ) -> dict[str, NDArray[np.float64]]:
        """Aggregate nodal time-series fields into patch-level and connector-level token tensors.

        Returns:
            patch_disp_mm:     (T, P, 3) mean displacement per geodesic patch
            patch_vm_mpa:      (T, P)    max von Mises stress per patch
            patch_epsp:        (T, P)    mean plastic strain per patch
            connector_failed:  (T, C)    binary failure indicator per connector token
            static_patch_feat: (P, 12)   [x, y, z, part_id, t0_mean, t0_min, yield_mpa,
                                          epsp0_max, D0_max, martensite_mean, n_nodes, is_clamped]
        """
        n_t = len(traj.time_anim_ms)
        n_p = self.partition.n_patches
        node_pids = self.partition.node_patch_ids

        patch_disp = np.zeros((n_t, n_p, 3), dtype=np.float64)
        patch_vm = np.zeros((n_t, n_p), dtype=np.float64)
        patch_epsp = np.zeros((n_t, n_p), dtype=np.float64)

        for p in range(n_p):
            mask = node_pids == p
            patch_disp[:, p, :] = np.mean(traj.disp_mm[:, mask, :], axis=1)
            patch_vm[:, p] = np.max(traj.von_mises_mpa[:, mask], axis=1)
            patch_epsp[:, p] = np.mean(traj.plastic_strain[:, mask], axis=1)

        # Spatial forming-to-crash features per geodesic patch (mean + extremes to preserve radius thinning/damage)
        static_feat = np.zeros((n_p, 12), dtype=np.float64)
        for p in range(n_p):
            mask = node_pids == p
            part_id = int(self.partition.patch_part_ids[p])
            t_nom = (
                traj.params.box_thickness_mm
                if part_id in (1, 2)
                else (traj.params.beam_thickness_mm if part_id == 3 else 4.0)
            )
            t0_mean = (
                float(np.mean(traj.initial_thickness_mm[mask]))
                if traj.initial_thickness_mm is not None
                else t_nom
            )
            t0_min = (
                float(np.min(traj.initial_thickness_mm[mask]))
                if traj.initial_thickness_mm is not None
                else t_nom
            )
            epsp0_max = (
                float(np.max(traj.initial_epsp[mask])) if traj.initial_epsp is not None else 0.0
            )
            d0_max = (
                float(np.max(traj.initial_damage[mask])) if traj.initial_damage is not None else 0.0
            )
            mart_mean = (
                float(np.mean(traj.martensite_fraction[mask]))
                if traj.martensite_fraction is not None
                else 0.0
            )
            static_feat[p, 0:3] = self.partition.patch_centroids[p]
            static_feat[p, 3] = float(part_id)
            static_feat[p, 4] = t0_mean
            static_feat[p, 5] = t0_min
            static_feat[p, 6] = traj.params.yield_stress_mpa
            static_feat[p, 7] = epsp0_max
            static_feat[p, 8] = d0_max
            static_feat[p, 9] = mart_mean
            static_feat[p, 10] = float(self.partition.patch_node_counts[p])
            static_feat[p, 11] = 1.0 if part_id == 4 else 0.0

        return {
            "patch_disp_mm": patch_disp,
            "patch_vm_mpa": patch_vm,
            "patch_epsp": patch_epsp,
            "connector_failed": traj.connector_failed.astype(np.float64),
            "static_patch_feat": static_feat,
        }


def build_tokenized_assembly(
    mesh: AssemblyMesh,
    target_nodes_per_patch: int = 24,
) -> TokenizedAssembly:
    """Build geodesic patches and map every structural connector to an explicit connector token."""
    partition = partition_mesh_geodesic(mesh, target_nodes_per_patch=target_nodes_per_patch)
    tokens: list[ConnectorToken] = []
    edges: list[tuple[int, int]] = []

    for c in mesh.connectors:
        pi = int(partition.node_patch_ids[c.node_i])
        pj = int(partition.node_patch_ids[c.node_j])
        mid = 0.5 * (mesh.nodes[c.node_i] + mesh.nodes[c.node_j])
        length = float(np.linalg.norm(mesh.nodes[c.node_i] - mesh.nodes[c.node_j]))
        tokens.append(
            ConnectorToken(
                connector_id=c.connector_id,
                patch_i=pi,
                patch_j=pj,
                part_i=c.part_i,
                part_j=c.part_j,
                connector_type=c.connector_type,
                midpoint_mm=(float(mid[0]), float(mid[1]), float(mid[2])),
                length_mm=length,
            )
        )
        edges.append((pi, pj))

    conn_edges = np.asarray(edges, dtype=np.int64) if edges else np.empty((0, 2), dtype=np.int64)
    return TokenizedAssembly(
        partition=partition,
        connector_tokens=tokens,
        connector_edges=conn_edges,
    )
