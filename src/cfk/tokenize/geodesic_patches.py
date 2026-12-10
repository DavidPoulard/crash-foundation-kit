"""Geodesic surface patch partitioning inspired by Crashtral's Armadillo architecture.

Why geodesic partitioning instead of Euclidean k-means?
In thin-walled automotive crash structures (e.g., upper/lower hat channels separated by a 1 mm gap
or folded webs), Euclidean clustering erroneously groups nodes across air gaps or distinct parts.
Geodesic Farthest-Point Sampling (FPS) + Dijkstra Voronoi partitioning strictly respects shell
surface connectivity and part boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from cfk.mesh.crashbox_assembly import AssemblyMesh


@dataclass
class GeodesicPatchPartition:
    """Hierarchical partition of a multi-part shell mesh into connected geodesic patches."""

    node_patch_ids: NDArray[np.int64]  # (N,) global patch ID per node
    patch_part_ids: NDArray[np.int64]  # (P,) 1-based part ID for each patch
    patch_centroids: NDArray[np.float64]  # (P, 3) undeformed centroid in mm
    patch_seed_nodes: NDArray[np.int64]  # (P,) global node index of geodesic seed
    patch_node_counts: NDArray[np.int64]  # (P,) number of nodes in each patch
    patch_adjacency: NDArray[np.int64]  # (A, 2) undirected edge list between neighboring patches

    @property
    def n_patches(self) -> int:
        return int(len(self.patch_part_ids))


def _build_part_surface_graph(
    nodes: NDArray[np.float64],
    part_quads: NDArray[np.int64],
    local_node_indices: NDArray[np.int64],
) -> csr_matrix:
    """Build weighted undirected surface edge graph (edge weight = Euclidean length) for one part."""
    global_to_local = {int(g): i for i, g in enumerate(local_node_indices)}
    n_local = len(local_node_indices)

    rows: list[int] = []
    cols: list[int] = []
    weights: list[float] = []

    edge_pairs = ((0, 1), (1, 2), (2, 3), (3, 0))
    for q in part_quads:
        for a, b in edge_pairs:
            ga = int(q[a])
            gb = int(q[b])
            la = global_to_local[ga]
            lb = global_to_local[gb]
            dist = float(np.linalg.norm(nodes[ga] - nodes[gb]))
            rows.extend([la, lb])
            cols.extend([lb, la])
            weights.extend([dist, dist])

    return csr_matrix((weights, (rows, cols)), shape=(n_local, n_local), dtype=np.float64)


def _partition_connected_component(
    graph: csr_matrix,
    comp_nodes_local: NDArray[np.int64],
    n_patches: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Geodesic Farthest-Point Sampling + Voronoi assignment on a single connected component."""
    sub_graph = graph[comp_nodes_local][:, comp_nodes_local]
    n_sub = len(comp_nodes_local)
    k = max(1, min(n_patches, n_sub))

    # Deterministic first seed: node closest to the component's middle index
    seeds_sub: list[int] = [0]
    min_dists = dijkstra(sub_graph, directed=False, indices=seeds_sub[0])

    for _ in range(1, k):
        next_seed = int(np.argmax(min_dists))
        seeds_sub.append(next_seed)
        d_new = dijkstra(sub_graph, directed=False, indices=next_seed)
        min_dists = np.minimum(min_dists, d_new)

    # Multi-source shortest path distances -> Voronoi patch assignment
    all_dists = dijkstra(sub_graph, directed=False, indices=seeds_sub)
    if all_dists.ndim == 1:
        all_dists = all_dists[None, :]
    labels = np.argmin(all_dists, axis=0).astype(np.int64)
    seed_local = comp_nodes_local[np.asarray(seeds_sub, dtype=np.int64)]
    return labels, seed_local


def partition_mesh_geodesic(
    mesh: AssemblyMesh,
    target_nodes_per_patch: int = 24,
) -> GeodesicPatchPartition:
    """Partition every part of the assembly into connected geodesic patches."""
    if target_nodes_per_patch < 2:
        raise ValueError("target_nodes_per_patch must be >= 2")

    node_patch_ids = np.full(mesh.n_nodes, -1, dtype=np.int64)
    patch_part_ids: list[int] = []
    patch_centroids: list[NDArray[np.float64]] = []
    patch_seed_nodes: list[int] = []
    patch_node_counts: list[int] = []

    next_patch_id = 0
    for part_id in sorted(mesh.part_names):
        part_quads = mesh.quads[mesh.element_part_ids == part_id]
        part_nodes = np.where(mesh.node_part_ids == part_id)[0]
        if len(part_nodes) == 0:
            continue

        graph = _build_part_surface_graph(mesh.nodes, part_quads, part_nodes)
        n_comp, comp_labels = connected_components(graph, directed=False)

        for comp_id in range(n_comp):
            comp_local = np.where(comp_labels == comp_id)[0]
            k_comp = max(1, round(len(comp_local) / target_nodes_per_patch))
            local_patch_labels, local_seeds = _partition_connected_component(
                graph, comp_local, k_comp
            )
            for p_local in range(len(local_seeds)):
                member_local = comp_local[local_patch_labels == p_local]
                member_global = part_nodes[member_local]
                node_patch_ids[member_global] = next_patch_id
                patch_part_ids.append(part_id)
                patch_centroids.append(np.mean(mesh.nodes[member_global], axis=0))
                patch_seed_nodes.append(int(part_nodes[int(local_seeds[p_local])]))
                patch_node_counts.append(int(len(member_global)))
                next_patch_id += 1

    # Compute intra-part patch adjacency from shell edges crossing two different patches
    adj_set: set[tuple[int, int]] = set()
    edge_pairs = ((0, 1), (1, 2), (2, 3), (3, 0))
    for q in mesh.quads:
        for a, b in edge_pairs:
            pa = int(node_patch_ids[int(q[a])])
            pb = int(node_patch_ids[int(q[b])])
            if pa != pb:
                adj_set.add((min(pa, pb), max(pa, pb)))

    patch_adjacency = (
        np.asarray(sorted(adj_set), dtype=np.int64) if adj_set else np.empty((0, 2), dtype=np.int64)
    )

    return GeodesicPatchPartition(
        node_patch_ids=node_patch_ids,
        patch_part_ids=np.asarray(patch_part_ids, dtype=np.int64),
        patch_centroids=np.vstack(patch_centroids),
        patch_seed_nodes=np.asarray(patch_seed_nodes, dtype=np.int64),
        patch_node_counts=np.asarray(patch_node_counts, dtype=np.int64),
        patch_adjacency=patch_adjacency,
    )
