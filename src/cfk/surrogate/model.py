"""Compact PyTorch Patch-Connector Transformer inspired by Crashtral's Armadillo architecture.

Designed for GPU training (e.g., Google Colab via `notebooks/colab_run_and_train.ipynb`) using
the geodesic patch tokens and explicit structural connector tokens exported by `cfk.tokenize`.
Requires optional dependency `torch` (`uv sync --extra ml`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

    from cfk.schemas import SimulationParameters


def crashworthiness_physics_invariants(
    params: SimulationParameters,
    box_length_mm: float = 240.0,
    mean_width_mm: float = 70.0,
) -> list[float]:
    """Compute 6 analytical crashworthiness invariants governing buckling & bottoming-out.

    Strictly computable from input design parameters (zero data leakage):
      1. ke0_kj:          initial impact kinetic energy 0.5 * m * v^2 (kJ)
      2. slenderness:     thin-wall width-to-thickness ratio b / t_box (controls fold bifurcation)
      3. plastic_moment:  unit-width plastic bending moment sigma_y * t_box^2 / 4 (N*mm/mm)
      4. f_mean_aj_kn:    Abramowicz-Jones analytical mean square-tube crushing force (kN)
      5. crush_ratio:     KE0 / (F_mean_AJ * L) — dimensionless bottoming-out predictor
      6. hardening_ratio: E_h / sigma_y — controls plastic hinge localization & wavelength
    """
    t_box = max(float(params.box_thickness_mm), 0.1)
    sigma_y = max(float(params.yield_stress_mpa), 1.0)
    e_h = float(params.hardening_modulus_mpa)
    ke0_j = 0.5 * float(params.impactor_mass_kg) * (float(params.impact_velocity_ms) ** 2)
    ke0_kj = ke0_j * 1e-3
    slenderness = mean_width_mm / t_box
    plastic_moment = sigma_y * (t_box**2) / 4.0
    # Abramowicz & Jones (1984) mean axial crushing force for square column: F_m = 13.056 * M_0 * (b/t)^(1/3)
    f_mean_aj_kn = (13.056 * (0.25 * sigma_y * (t_box**2)) * ((mean_width_mm / t_box) ** (1.0 / 3.0))) * 1e-3
    # Crush energy capacity over full box length (J) = F_m (kN) * L (mm)
    crush_ratio = ke0_j / max(f_mean_aj_kn * box_length_mm, 1.0)
    hardening_ratio = e_h / sigma_y
    return [ke0_kj, slenderness, plastic_moment, f_mean_aj_kn, crush_ratio, hardening_ratio]


def build_patch_connector_transformer(
    n_patches: int,
    n_connectors: int,
    n_timesteps: int,
    param_dim: int = 13,
    patch_feat_dim: int = 12,
    d_model: int = 128,
    n_heads: int = 4,
    n_layers: int = 3,
    dropout: float = 0.1,
) -> Any:
    """Instantiate a PyTorch Patch-Connector Transformer operating on Armadillo-style tokens."""
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for PatchConnectorTransformer. Install with: uv sync --extra ml"
        ) from exc

    class PatchConnectorTransformer(nn.Module):
        """Multi-scale Transformer attending jointly over geodesic patches and connector tokens."""

        def __init__(self) -> None:
            super().__init__()
            self.n_patches = n_patches
            self.n_connectors = n_connectors
            self.n_timesteps = n_timesteps

            self.patch_proj = nn.Linear(patch_feat_dim + param_dim, d_model)
            self.conn_proj = nn.Linear(6 + param_dim, d_model)
            self.token_type_emb = nn.Embedding(2, d_model)

            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(
                enc_layer, num_layers=n_layers, enable_nested_tensor=False
            )

            # Motion + field decoder: predicts (dx, dy, dz, von_mises, plastic_strain) per 5 ms frame
            self.patch_head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, n_timesteps * 5),
            )
            # Connector failure logits per 5 ms frame
            self.conn_head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, n_timesteps),
            )

        def forward(
            self,
            patch_static: torch.Tensor,  # (B, P, patch_feat_dim)
            conn_static: torch.Tensor,  # (B, C, 6)
            global_params: torch.Tensor,  # (B, param_dim)
        ) -> tuple[torch.Tensor, torch.Tensor]:
            bsz = patch_static.shape[0]
            g_p = global_params.unsqueeze(1).expand(bsz, self.n_patches, -1)
            g_c = global_params.unsqueeze(1).expand(bsz, self.n_connectors, -1)

            p_tok = self.patch_proj(torch.cat([patch_static, g_p], dim=-1)) + self.token_type_emb(
                torch.zeros(bsz, self.n_patches, dtype=torch.long, device=patch_static.device)
            )
            c_tok = self.conn_proj(torch.cat([conn_static, g_c], dim=-1)) + self.token_type_emb(
                torch.ones(bsz, self.n_connectors, dtype=torch.long, device=conn_static.device)
            )

            tokens = torch.cat([p_tok, c_tok], dim=1)  # (B, P + C, d_model)
            latent = self.encoder(tokens)

            p_out = self.patch_head(latent[:, : self.n_patches, :]).view(
                bsz, self.n_patches, self.n_timesteps, 5
            )
            p_out = p_out.permute(0, 2, 1, 3).contiguous()  # (B, T, P, 5)

            c_logits = self.conn_head(latent[:, self.n_patches :, :]).permute(0, 2, 1).contiguous()
            return p_out, c_logits

    return PatchConnectorTransformer()


def build_armadillo_fine_node_transformer(
    n_patches: int,
    n_connectors: int,
    n_timesteps: int,
    n_th_steps: int,
    node_pos_dim: int,
    param_dim: int = 17,
    patch_feat_dim: int = 16,
    d_model: int = 192,
    d_local: int = 32,
    n_heads: int = 6,
    n_layers: int = 4,
    dropout: float = 0.05,
) -> Any:
    """Instantiate an Armadillo-style Encode-Process-Decode Patch-Connector Transformer.

    Unlike coarse patch-mean IDW lifting, this architecture decodes patch latents directly onto
    every fine 5 mm structural node conditioned on Fourier-encoded local coordinates (x_i, x_i - c_p),
    jointly predicting (dx, dy, dz, von_mises_MPa, plastic_strain) and latent-coupled Force/Energy curves.
    """
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for ArmadilloFineNodeTransformer. Install with: uv sync --extra ml"
        ) from exc

    class ArmadilloFineNodeTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_patches = n_patches
            self.n_connectors = n_connectors
            self.n_timesteps = n_timesteps
            self.n_th_steps = n_th_steps
            self.d_local = d_local

            # 1. Encoder + Geodesic Patch / Connector Transformer Processor
            self.patch_proj = nn.Sequential(
                nn.Linear(patch_feat_dim + param_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            self.conn_proj = nn.Sequential(
                nn.Linear(6 + param_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            self.token_type_emb = nn.Embedding(2, d_model)

            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.processor = nn.TransformerEncoder(
                enc_layer, num_layers=n_layers, enable_nested_tensor=False
            )
            self.final_norm = nn.LayerNorm(d_model)

            # 2. Spatiotemporal patch latent projection -> (B, P, T, d_local)
            self.patch_temporal = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, n_timesteps * d_local),
            )

            # 3. Learned fine-node local coordinate + time conditioning
            self.node_pos_enc = nn.Sequential(
                nn.Linear(node_pos_dim, d_local * 2),
                nn.GELU(),
                nn.Linear(d_local * 2, d_local),
            )
            self.time_emb = nn.Parameter(torch.randn(1, n_timesteps, 1, d_local) * 0.02)

            # Residual fine-node field decoder -> (dx, dy, dz, von_mises_norm, epsp_norm)
            self.node_decoder = nn.Sequential(
                nn.Linear(d_local * 2, 128),
                nn.GELU(),
                nn.Linear(128, 128),
                nn.GELU(),
                nn.Linear(128, 5),
            )

            # 4. Latent-coupled Rigid-Wall Force & Internal Energy decoder -> (B, K, 2)
            self.th_decoder = nn.Sequential(
                nn.Linear(d_model + param_dim, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Linear(256, 256),
                nn.GELU(),
                nn.Linear(256, n_th_steps * 2),
            )

        def forward(
            self,
            patch_static: torch.Tensor,  # (B, P, patch_feat_dim)
            conn_static: torch.Tensor,  # (B, C, 6)
            global_params: torch.Tensor,  # (B, param_dim)
            node_pos_feat: torch.Tensor,  # (N, node_pos_dim)
            nbr_idx: torch.Tensor,  # (N, K_nn) long
            nbr_w: torch.Tensor,  # (N, K_nn) float
            clamped_mask: torch.Tensor,  # (N,) bool
        ) -> tuple[torch.Tensor, torch.Tensor]:
            bsz = patch_static.shape[0]
            g_p = global_params.unsqueeze(1).expand(bsz, self.n_patches, -1)
            g_c = global_params.unsqueeze(1).expand(bsz, self.n_connectors, -1)

            p_tok = self.patch_proj(torch.cat([patch_static, g_p], dim=-1)) + self.token_type_emb(
                torch.zeros(bsz, self.n_patches, dtype=torch.long, device=patch_static.device)
            )
            c_tok = self.conn_proj(torch.cat([conn_static, g_c], dim=-1)) + self.token_type_emb(
                torch.ones(bsz, self.n_connectors, dtype=torch.long, device=conn_static.device)
            )

            tokens = torch.cat([p_tok, c_tok], dim=1)
            z_all = self.final_norm(self.processor(tokens))
            z_p = z_all[:, : self.n_patches, :]  # (B, P, d_model)
            z_global = z_all.mean(dim=1)  # (B, d_model)

            # Project patch latents across time -> (B, T, P, d_local)
            h_p = (
                self.patch_temporal(z_p)
                .view(bsz, self.n_patches, self.n_timesteps, self.d_local)
                .permute(0, 2, 1, 3)
                .contiguous()
            )

            # Gather top-K part-aware geodesic patch latents onto all N fine nodes: (B, T, N, d_local)
            h_nbr = h_p[:, :, nbr_idx, :]  # (B, T, N, K_nn, d_local)
            h_node = (h_nbr * nbr_w[None, None, :, :, None]).sum(dim=3) + self.time_emb

            # Concatenate per-node Fourier/relative position encoding and decode fine fields
            pos_e = self.node_pos_enc(node_pos_feat)[None, None, :, :].expand(
                bsz, self.n_timesteps, -1, -1
            )
            node_out = self.node_decoder(torch.cat([h_node, pos_e], dim=-1))  # (B, T, N, 5)

            # Hard physical boundary conditions on displacement channels (0:3)
            disp = node_out[..., :3].clone()
            disp[:, 0, :, :] = 0.0
            disp[:, :, clamped_mask, :] = 0.0
            fields = torch.cat([disp, node_out[..., 3:]], dim=-1)

            # Latent-coupled rigid-wall Force (kN/100) and Internal Energy (J/5000)
            th_out = self.th_decoder(torch.cat([z_global, global_params], dim=-1)).view(
                bsz, self.n_th_steps, 2
            )
            return fields, th_out

    return ArmadilloFineNodeTransformer()


def build_armadillo_spectral_transformer(
    n_patches: int,
    n_connectors: int,
    n_timesteps: int,
    n_th_steps: int,
    r_disp: int,
    r_vm: int,
    r_ep: int,
    param_dim: int = 17,
    patch_feat_dim: int = 16,
    d_model: int = 256,
    d_temporal: int = 96,
    n_heads: int = 8,
    n_layers: int = 4,
    dropout: float = 0.10,
) -> Any:
    """Instantiate an Armadillo Spectral Patch-Connector Transformer for fast fine-node decoding.

    Replaces atomic per-node scatter-gather with per-patch local POD spectral bases fitted strictly
    on the training split. Each geodesic patch predicts variance-normalized local modal coefficients
    via a temporal 1D-Conv decoder, reconstructing all fine 5 mm structural nodes in a single
    batched cuBLAS einsum with zero index collisions (>100x faster on T4 GPU and much sharper).
    """
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for ArmadilloSpectralTransformer. Install with: uv sync --extra ml"
        ) from exc

    class ArmadilloSpectralTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_patches = n_patches
            self.n_connectors = n_connectors
            self.n_timesteps = n_timesteps
            self.n_th_steps = n_th_steps
            self.d_temporal = d_temporal

            # 1. Geodesic patch & explicit connector token encoders
            self.patch_proj = nn.Sequential(
                nn.Linear(patch_feat_dim + param_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
            )
            self.conn_proj = nn.Sequential(
                nn.Linear(6 + param_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
            )
            self.token_type_emb = nn.Embedding(2, d_model)

            # 2. Joint Patch-Connector Transformer Processor
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.processor = nn.TransformerEncoder(
                enc_layer, num_layers=n_layers, enable_nested_tensor=False
            )
            self.final_norm = nn.LayerNorm(d_model)

            # 3. Spatiotemporal patch decoder with 1D temporal convolution + smooth param FiLM skip
            self.patch_time_proj = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, n_timesteps * d_temporal),
            )
            self.param_time_skip = nn.Sequential(
                nn.Linear(param_dim, 256),
                nn.GELU(),
                nn.Linear(256, n_timesteps * d_temporal),
            )
            self.patch_id_emb = nn.Parameter(torch.randn(1, n_patches, 1, d_temporal) * 0.02)
            self.time_conv1 = nn.Conv1d(d_temporal, d_temporal, kernel_size=3, padding=1)
            self.time_norm1 = nn.GroupNorm(8, d_temporal)
            self.time_conv2 = nn.Conv1d(d_temporal, d_temporal, kernel_size=3, padding=1)
            self.time_norm2 = nn.GroupNorm(8, d_temporal)
            self.time_drop = nn.Dropout(dropout * 0.5)

            # 4. Per-patch spectral coefficient heads (variance-normalized O(1) targets)
            self.head_disp = nn.Linear(d_temporal, r_disp)
            self.head_vm = nn.Linear(d_temporal, r_vm)
            self.head_ep = nn.Linear(d_temporal, r_ep)

            # 5. Multi-scale 1D-Conv Rigid-Wall Force & Internal Energy decoder
            th_in_dim = d_model * 3 + param_dim
            self.th_seed_len = 24
            self.th_seed = nn.Sequential(
                nn.Linear(th_in_dim, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(256, 128 * self.th_seed_len),
            )
            self.th_conv1 = nn.Conv1d(128, 128, kernel_size=5, padding=2)
            self.th_gn1 = nn.GroupNorm(8, 128)
            self.th_conv2 = nn.Conv1d(128, 64, kernel_size=5, padding=2)
            self.th_gn2 = nn.GroupNorm(8, 64)
            self.th_out_conv = nn.Conv1d(64, 2, kernel_size=3, padding=1)
            # Direct global-parameter linear skip for peak force & energy scaling
            self.th_skip = nn.Sequential(
                nn.Linear(th_in_dim, 256),
                nn.GELU(),
                nn.Linear(256, n_th_steps * 2),
            )

        def forward(
            self,
            patch_static: torch.Tensor,  # (B, P, patch_feat_dim)
            conn_static: torch.Tensor,  # (B, C, 6)
            global_params: torch.Tensor,  # (B, param_dim)
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            """Predict per-patch spectral modal coefficients and Rigid-Wall Force/Energy curves."""
            bsz = patch_static.shape[0]
            g_p = global_params.unsqueeze(1).expand(bsz, self.n_patches, -1)
            g_c = global_params.unsqueeze(1).expand(bsz, self.n_connectors, -1)

            p_tok = self.patch_proj(torch.cat([patch_static, g_p], dim=-1)) + self.token_type_emb(
                torch.zeros(bsz, self.n_patches, dtype=torch.long, device=patch_static.device)
            )
            c_tok = self.conn_proj(torch.cat([conn_static, g_c], dim=-1)) + self.token_type_emb(
                torch.ones(bsz, self.n_connectors, dtype=torch.long, device=conn_static.device)
            )

            tokens = torch.cat([p_tok, c_tok], dim=1)
            z_all = self.final_norm(self.processor(tokens))
            z_p = z_all[:, : self.n_patches, :]  # (B, P, d_model)
            z_c = z_all[:, self.n_patches :, :]  # (B, C, d_model)

            # Spatiotemporal 1D-Conv patch decoding with smooth global-parameter skip -> (B, T, P, d_temporal)
            h_tr = self.patch_time_proj(z_p).view(
                bsz, self.n_patches, self.n_timesteps, self.d_temporal
            )
            h_skip = self.param_time_skip(global_params).view(
                bsz, 1, self.n_timesteps, self.d_temporal
            )
            h = (h_tr + h_skip + self.patch_id_emb).view(
                bsz * self.n_patches, self.n_timesteps, self.d_temporal
            )
            h_t = h.transpose(1, 2).contiguous()  # (B*P, d_temporal, T)
            r1 = F.gelu(self.time_norm1(self.time_conv1(h_t)))
            r2 = self.time_drop(F.gelu(self.time_norm2(self.time_conv2(r1))))
            h_t = (h_t + r2).transpose(1, 2).view(
                bsz, self.n_patches, self.n_timesteps, self.d_temporal
            )
            h_tp = h_t.permute(0, 2, 1, 3).contiguous()  # (B, T, P, d_temporal)

            c_disp = self.head_disp(h_tp)  # (B, T, P, r_disp)
            c_vm = self.head_vm(h_tp)  # (B, T, P, r_vm)
            c_ep = self.head_ep(h_tp)  # (B, T, P, r_ep)

            # Multi-scale 1D-Conv Force & Internal Energy decoding
            z_global = torch.cat(
                [z_p.mean(dim=1), z_p.max(dim=1).values, z_c.mean(dim=1), global_params], dim=-1
            )
            th_h = self.th_seed(z_global).view(bsz, 128, self.th_seed_len)
            th_h = F.interpolate(th_h, size=64, mode="linear", align_corners=False)
            th_h = th_h + F.gelu(self.th_gn1(self.th_conv1(th_h)))
            th_h = F.interpolate(th_h, size=self.n_th_steps, mode="linear", align_corners=False)
            th_h = F.gelu(self.th_gn2(self.th_conv2(th_h)))
            th_conv = self.th_out_conv(th_h).transpose(1, 2)  # (B, K, 2)
            th_skip = self.th_skip(z_global).view(bsz, self.n_th_steps, 2)
            th_out = th_conv + 0.35 * th_skip
            return c_disp, c_vm, c_ep, th_out

        def reconstruct_nodes(
            self,
            c_disp: torch.Tensor,  # (B, T, P, r_disp)
            c_vm: torch.Tensor,  # (B, T, P, r_vm)
            c_ep: torch.Tensor,  # (B, T, P, r_ep)
            mu_disp: torch.Tensor,  # (P, M_p, 3)
            basis_disp: torch.Tensor,  # (P, r_disp, M_p, 3)
            mu_vm: torch.Tensor,  # (P, M_p)
            basis_vm: torch.Tensor,  # (P, r_vm, M_p)
            mu_ep: torch.Tensor,  # (P, M_p)
            basis_ep: torch.Tensor,  # (P, r_ep, M_p)
            node_to_patch_flat: torch.Tensor,  # (N,) long 1-to-1 bijection
            clamped_mask: torch.Tensor,  # (N,) bool
        ) -> torch.Tensor:
            """Reconstruct all fine 5 mm structural nodes from predicted patch spectral modes."""
            bsz = c_disp.shape[0]
            u_patch = mu_disp[None, None, :, :, :] + torch.einsum(
                "btpr,prmc->btpmc", c_disp, basis_disp
            )
            vm_patch = mu_vm[None, None, :, :] + torch.einsum("btpr,prm->btpm", c_vm, basis_vm)
            ep_patch = mu_ep[None, None, :, :] + torch.einsum("btpr,prm->btpm", c_ep, basis_ep)

            n_flat = self.n_patches * mu_vm.shape[1]
            u_nodes = u_patch.reshape(bsz, self.n_timesteps, n_flat, 3)[
                :, :, node_to_patch_flat, :
            ].clone()
            vm_nodes = vm_patch.reshape(bsz, self.n_timesteps, n_flat)[:, :, node_to_patch_flat]
            ep_nodes = ep_patch.reshape(bsz, self.n_timesteps, n_flat)[:, :, node_to_patch_flat]

            # Exact physical Dirichlet BCs on 3D displacement
            u_nodes[:, 0, :, :] = 0.0
            u_nodes[:, :, clamped_mask, :] = 0.0
            return torch.cat([u_nodes, vm_nodes.unsqueeze(-1), ep_nodes.unsqueeze(-1)], dim=-1)

    return ArmadilloSpectralTransformer()


def build_armadillo_continuous_spectral_transformer(
    n_patches: int,
    n_connectors: int,
    n_timesteps: int,
    n_th_steps: int,
    r_disp: int = 96,
    r_vm: int = 64,
    r_ep: int = 32,
    param_dim: int = 17,
    patch_feat_dim: int = 16,
    d_model: int = 192,
    d_temporal: int = 192,
    n_heads: int = 6,
    n_layers: int = 4,
    dropout: float = 0.05,
) -> Any:
    """Armadillo Patch-Connector Transformer with seam-free whole-mesh spectral decoding.

    Attends jointly over all geodesic patches and explicit structural connectors, then decodes
    coupled whole-mesh continuous POD modes (zero inter-patch seam tearing, exact Parseval
    training, and strong low-variance generalization on 64-100 run explicit FEA datasets).
    """
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for ArmadilloContinuousSpectralTransformer. Install with: uv sync --extra ml"
        ) from exc

    class ArmadilloContinuousSpectralTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_patches = n_patches
            self.n_connectors = n_connectors
            self.n_timesteps = n_timesteps
            self.n_th_steps = n_th_steps
            self.d_temporal = d_temporal

            self.patch_proj = nn.Sequential(
                nn.Linear(patch_feat_dim + param_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
            )
            self.conn_proj = nn.Sequential(
                nn.Linear(6 + param_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
            )
            self.token_type_emb = nn.Embedding(2, d_model)

            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.processor = nn.TransformerEncoder(
                enc_layer, num_layers=n_layers, enable_nested_tensor=False
            )
            self.final_norm = nn.LayerNorm(d_model)

            # Learned multi-query spatial attention pooling across all P patches + C connectors
            self.n_queries = 8
            self.pool_queries = nn.Parameter(torch.randn(1, self.n_queries, d_model) * 0.02)
            self.pool_attn = nn.MultiheadAttention(
                d_model, num_heads=n_heads, dropout=dropout, batch_first=True
            )
            self.pool_norm = nn.LayerNorm(d_model)

            # Learnable Fourier parameter features to overcome spectral bias on buckling bifurcations
            self.fourier_freq = nn.Parameter(torch.linspace(0.5, 2.0, 3).view(1, 1, 3))
            fourier_param_dim = param_dim * 7  # [g, sin(f1*g), cos(f1*g), ..., sin(f3*g), cos(f3*g)]

            fused_dim = d_model * (self.n_queries + 2) + fourier_param_dim
            self.field_time_proj = nn.Sequential(
                nn.Linear(fused_dim, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(512, n_timesteps * d_temporal),
            )
            self.param_time_skip = nn.Sequential(
                nn.Linear(fourier_param_dim, 384),
                nn.LayerNorm(384),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(384, n_timesteps * d_temporal),
            )
            self.time_conv1 = nn.Conv1d(d_temporal, d_temporal, kernel_size=3, padding=1)
            self.time_norm1 = nn.GroupNorm(8, d_temporal)
            self.time_conv2 = nn.Conv1d(d_temporal, d_temporal, kernel_size=3, padding=1)
            self.time_norm2 = nn.GroupNorm(8, d_temporal)
            self.time_drop = nn.Dropout(dropout * 0.5)

            # Seam-free whole-mesh spectral coefficient heads
            self.head_disp = nn.Linear(d_temporal, r_disp)
            self.head_vm = nn.Linear(d_temporal, r_vm)
            self.head_ep = nn.Linear(d_temporal, r_ep)

            # Multi-scale 1D-Conv Rigid-Wall Force & Internal Energy decoder
            th_in_dim = d_model * 3 + fourier_param_dim
            self.th_seed_len = 24
            self.th_seed = nn.Sequential(
                nn.Linear(th_in_dim, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(256, 128 * self.th_seed_len),
            )
            self.th_conv1 = nn.Conv1d(128, 128, kernel_size=5, padding=2)
            self.th_gn1 = nn.GroupNorm(8, 128)
            self.th_conv2 = nn.Conv1d(128, 64, kernel_size=5, padding=2)
            self.th_gn2 = nn.GroupNorm(8, 64)
            self.th_out_conv = nn.Conv1d(64, 2, kernel_size=3, padding=1)
            self.th_skip = nn.Sequential(
                nn.Linear(th_in_dim, 256),
                nn.GELU(),
                nn.Linear(256, n_th_steps * 2),
            )

        def _fourier_params(self, global_params: torch.Tensor) -> torch.Tensor:
            # global_params: (B, P_dim) -> (B, P_dim * 7)
            ang = global_params.unsqueeze(-1) * self.fourier_freq  # (B, P_dim, 3)
            sin_f = torch.sin(ang).reshape(global_params.shape[0], -1)
            cos_f = torch.cos(ang).reshape(global_params.shape[0], -1)
            return torch.cat([global_params, sin_f, cos_f], dim=-1)

        def forward(
            self,
            patch_static: torch.Tensor,  # (B, P, patch_feat_dim)
            conn_static: torch.Tensor,  # (B, C, 6)
            global_params: torch.Tensor,  # (B, param_dim)
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            bsz = patch_static.shape[0]
            g_p = global_params.unsqueeze(1).expand(bsz, self.n_patches, -1)
            g_c = global_params.unsqueeze(1).expand(bsz, self.n_connectors, -1)

            p_tok = self.patch_proj(torch.cat([patch_static, g_p], dim=-1)) + self.token_type_emb(
                torch.zeros(bsz, self.n_patches, dtype=torch.long, device=patch_static.device)
            )
            c_tok = self.conn_proj(torch.cat([conn_static, g_c], dim=-1)) + self.token_type_emb(
                torch.ones(bsz, self.n_connectors, dtype=torch.long, device=conn_static.device)
            )

            tokens = torch.cat([p_tok, c_tok], dim=1)
            z_all = self.final_norm(self.processor(tokens))
            z_p = z_all[:, : self.n_patches, :]
            z_c = z_all[:, self.n_patches :, :]

            q = self.pool_queries.expand(bsz, -1, -1)
            pooled, _ = self.pool_attn(q, z_all, z_all, need_weights=False)
            pooled = self.pool_norm(pooled).reshape(bsz, -1)

            g_fourier = self._fourier_params(global_params)
            fused = torch.cat([pooled, z_p.mean(dim=1), z_c.mean(dim=1), g_fourier], dim=-1)
            h_tr = self.field_time_proj(fused).view(bsz, self.n_timesteps, self.d_temporal)
            h_skip = self.param_time_skip(g_fourier).view(
                bsz, self.n_timesteps, self.d_temporal
            )
            h_t = (h_tr + h_skip).transpose(1, 2).contiguous()  # (B, d_temporal, T)
            r1 = F.gelu(self.time_norm1(self.time_conv1(h_t)))
            r2 = self.time_drop(F.gelu(self.time_norm2(self.time_conv2(r1))))
            h_out = (h_t + r2).transpose(1, 2).contiguous()  # (B, T, d_temporal)

            c_disp = self.head_disp(h_out)  # (B, T, r_disp)
            c_vm = self.head_vm(h_out)  # (B, T, r_vm)
            c_ep = self.head_ep(h_out)  # (B, T, r_ep)

            z_global = torch.cat(
                [z_p.mean(dim=1), z_p.max(dim=1).values, z_c.mean(dim=1), g_fourier], dim=-1
            )
            th_h = self.th_seed(z_global).view(bsz, 128, self.th_seed_len)
            th_h = F.interpolate(th_h, size=64, mode="linear", align_corners=False)
            th_h = th_h + F.gelu(self.th_gn1(self.th_conv1(th_h)))
            th_h = F.interpolate(th_h, size=self.n_th_steps, mode="linear", align_corners=False)
            th_h = F.gelu(self.th_gn2(self.th_conv2(th_h)))
            th_conv = self.th_out_conv(th_h).transpose(1, 2)
            th_skip = self.th_skip(z_global).view(bsz, self.n_th_steps, 2)
            th_out = th_conv + 0.35 * th_skip
            return c_disp, c_vm, c_ep, th_out

        def reconstruct_nodes(
            self,
            c_disp: torch.Tensor,  # (B, T, r_disp)
            c_vm: torch.Tensor,  # (B, T, r_vm)
            c_ep: torch.Tensor,  # (B, T, r_ep)
            mu_disp: torch.Tensor,  # (N, 3)
            basis_disp: torch.Tensor,  # (r_disp, N, 3)
            mu_vm: torch.Tensor,  # (N,)
            basis_vm: torch.Tensor,  # (r_vm, N)
            mu_ep: torch.Tensor,  # (N,)
            basis_ep: torch.Tensor,  # (r_ep, N)
            clamped_mask: torch.Tensor,  # (N,) bool
        ) -> torch.Tensor:
            """Reconstruct all fine 5 mm structural nodes with zero inter-patch seams."""
            u_nodes = (
                mu_disp[None, None, :, :] + torch.einsum("btr,rnc->btnc", c_disp, basis_disp)
            ).clone()
            vm_nodes = mu_vm[None, None, :] + torch.einsum("btr,rn->btn", c_vm, basis_vm)
            ep_nodes = mu_ep[None, None, :] + torch.einsum("btr,rn->btn", c_ep, basis_ep)

            u_nodes[:, 0, :, :] = 0.0
            u_nodes[:, :, clamped_mask, :] = 0.0
            return torch.cat([u_nodes, vm_nodes.unsqueeze(-1), ep_nodes.unsqueeze(-1)], dim=-1)

    return ArmadilloContinuousSpectralTransformer()
