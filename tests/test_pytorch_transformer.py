"""Unit & smoke training test for the PyTorch PatchConnectorTransformer (Armadillo-inspired)."""

import numpy as np
import pytest

from cfk.doe.sampler import PARAM_FIELDS, sample_doe_parameters
from cfk.io.radioss_reader import simulate_physics_trajectory
from cfk.mesh.crashbox_assembly import build_crashbox_assembly
from cfk.schemas import DoEConfig, OODRegimeConfig
from cfk.surrogate.model import build_patch_connector_transformer
from cfk.tokenize.connector_graph import CONNECTOR_TYPE_TO_ID, build_tokenized_assembly

torch = pytest.importorskip("torch")


def test_patch_connector_transformer_forward_and_training_step() -> None:
    cfg = DoEConfig(
        n_id_samples=6,
        n_ood_per_regime=1,
        t_end_ms=25.0,
        dt_anim_ms=5.0,
        ood_regimes=[
            OODRegimeConfig(
                name="ood_oblique",
                description="Oblique impact",
                overrides={"impact_angle_deg": (14.0, 16.0)},
            )
        ],
    )
    mesh = build_crashbox_assembly(cfg.geometry)
    samples = sample_doe_parameters(cfg)
    trajs = [simulate_physics_trajectory(mesh, s, cfg) for s in samples]
    tok = build_tokenized_assembly(mesh, target_nodes_per_patch=24)

    conn_base = np.array(
        [
            [
                *c.midpoint_mm,
                c.length_mm,
                float(CONNECTOR_TYPE_TO_ID[c.connector_type]),
                float(c.part_i),
            ]
            for c in tok.connector_tokens
        ],
        dtype=np.float32,
    )
    p_static = np.stack(
        [tok.encode_trajectory_tokens(t)["static_patch_feat"].astype(np.float32) for t in trajs]
    )
    c_static = np.broadcast_to(conn_base[None, :, :], (len(trajs), *conn_base.shape)).copy()
    g_params = np.array(
        [[float(getattr(t.params, f)) for f in PARAM_FIELDS] for t in trajs], dtype=np.float32
    )
    y_disp = np.stack(
        [tok.encode_trajectory_tokens(t)["patch_disp_mm"].astype(np.float32) for t in trajs]
    )

    model = build_patch_connector_transformer(
        n_patches=tok.partition.n_patches,
        n_connectors=len(tok.connector_tokens),
        n_timesteps=y_disp.shape[1],
        param_dim=g_params.shape[-1],
        patch_feat_dim=p_static.shape[-1],
        d_model=64,
        n_heads=4,
        n_layers=2,
    )

    p_t = torch.tensor(p_static)
    c_t = torch.tensor(c_static)
    g_t = torch.tensor((g_params - g_params.mean(0)) / (g_params.std(0) + 1e-6))
    y_t = torch.tensor(y_disp)

    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    loss_fn = torch.nn.MSELoss()

    p_out0, c_logits0 = model(p_t, c_t, g_t)
    assert p_out0.shape == (len(trajs), y_disp.shape[1], tok.partition.n_patches, 5)
    assert c_logits0.shape == (len(trajs), y_disp.shape[1], len(tok.connector_tokens))
    loss_start = float(loss_fn(p_out0[..., :3], y_t).item())

    for _ in range(15):
        opt.zero_grad()
        p_out, _ = model(p_t, c_t, g_t)
        loss = loss_fn(p_out[..., :3], y_t)
        loss.backward()
        opt.step()

    loss_end = float(loss.item())
    assert loss_end < loss_start


def test_armadillo_fine_node_transformer_forward_and_hard_bc() -> None:
    from cfk.surrogate.model import build_armadillo_fine_node_transformer

    n_p, n_c, n_t, n_th, n_nodes = 12, 8, 5, 20, 60
    model = build_armadillo_fine_node_transformer(
        n_patches=n_p,
        n_connectors=n_c,
        n_timesteps=n_t,
        n_th_steps=n_th,
        node_pos_dim=16,
        param_dim=13,
        patch_feat_dim=12,
        d_model=32,
        d_local=8,
        n_heads=4,
        n_layers=2,
    )
    p_s = torch.randn(2, n_p, 12)
    c_s = torch.randn(2, n_c, 6)
    g_p = torch.randn(2, 13)
    node_pos = torch.randn(n_nodes, 16)
    nbr_idx = torch.randint(0, n_p, (n_nodes, 3))
    nbr_w = torch.full((n_nodes, 3), 1.0 / 3.0)
    clamped = torch.zeros(n_nodes, dtype=torch.bool)
    clamped[:6] = True

    fields, th = model(p_s, c_s, g_p, node_pos, nbr_idx, nbr_w, clamped)
    assert fields.shape == (2, n_t, n_nodes, 5)
    assert th.shape == (2, n_th, 2)
    assert float(fields[:, 0, :, :3].abs().max().item()) == 0.0
    assert float(fields[:, :, clamped, :3].abs().max().item()) == 0.0
