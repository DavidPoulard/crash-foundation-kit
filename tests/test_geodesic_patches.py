"""Unit tests for Armadillo-inspired geodesic patch partitioning and connector token graph."""

import numpy as np

from cfk.mesh.crashbox_assembly import build_crashbox_assembly
from cfk.schemas import GeometryConfig
from cfk.tokenize.connector_graph import build_tokenized_assembly


def test_geodesic_patches_respect_part_boundaries_and_cover_all_nodes() -> None:
    mesh = build_crashbox_assembly(GeometryConfig(element_size_mm=12.0))
    tok = build_tokenized_assembly(mesh, target_nodes_per_patch=20)
    part = tok.partition

    # Every node assigned to a valid patch
    assert int(part.node_patch_ids.min()) == 0
    assert int(part.node_patch_ids.max()) == part.n_patches - 1
    assert int(np.sum(part.patch_node_counts)) == mesh.n_nodes

    # No geodesic patch mixes nodes from two different structural parts
    for pid in range(part.n_patches):
        member_parts = np.unique(mesh.node_part_ids[part.node_patch_ids == pid])
        assert len(member_parts) == 1
        assert int(member_parts[0]) == int(part.patch_part_ids[pid])

    # Every structural connector maps to two distinct patches on distinct parts
    assert len(tok.connector_tokens) == mesh.n_connectors
    for ctok in tok.connector_tokens:
        assert ctok.patch_i != ctok.patch_j
        assert ctok.part_i != ctok.part_j
