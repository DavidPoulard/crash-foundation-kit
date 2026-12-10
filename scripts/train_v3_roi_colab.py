"""High-ROI 500-run V3 GPU training, scaling-law evaluation & plot/ONNX generation.

Trains a 5-seed Physics-Informed High-Rank Spectral Transformer (`V3`) on up to ~472 surgical
5 mm OpenCourant explicit FEA runs (baseline 100 + roiA 200 + roiB 200) while keeping the
exact same 16 held-out ID tests and 12 held-out multi-regime stress tests 100% untouched.

Key V3 upgrades over V2 (N=256):
  1. High-rank whole-mesh spectral basis (r_u=160, r_vm=96, r_ep=48) -> ~2x lower modal floor.
  2. Wider 5-layer Transformer (d_model=256, 8 heads) when N >= 256.
  3. Direct safety-critical physical-space auxiliary losses:
     - Front-bumper axial max-intrusion Huber loss (time history + peak intrusion).
     - Top-2% peak von Mises & peak plastic strain (eps_p) hinge-hotspot loss.
  4. Unified multi-regime coverage: dense 12D frontal ID + 88 oblique (2.5-22 deg) +
     80 high-energy bifurcation + 40 ductile-to-brittle AHSS + 40 tailor-tempered + 40 weak-weld.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from cfk.doe.sampler import PARAM_FIELDS, load_doe_config
from cfk.eval.ood import evaluate_predictions, intact_node_mask, summarize_by_regime
from cfk.io.radioss_ingest import ingest_opencourant_run
from cfk.io.radioss_reader import CrashTrajectory
from cfk.io.zarr_store import load_dataset_zarr
from cfk.mesh.crashbox_assembly import AssemblyMesh
from cfk.surrogate.model import (
    build_armadillo_continuous_spectral_transformer,
    crashworthiness_physics_invariants,
)
from cfk.tokenize.connector_graph import (
    CONNECTOR_TYPE_TO_ID,
    TokenizedAssembly,
    build_tokenized_assembly,
)
from cfk.viz.pyvista_d3plot import (
    render_fea_vs_surrogate_gif,
    render_oblique_v1_vs_v2_gif,
    render_von_mises_fea_vs_surrogate_vtk,
)
from cfk.viz.report import (
    plot_force_best_worst,
    plot_id_vs_ood_benchmark,
    plot_scaling_law,
)


def _resample_curve(t_src: np.ndarray, y_src: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    return np.interp(t_dst, t_src, y_src).astype(np.float64)


def _build_node_adjacency(mesh: AssemblyMesh) -> list[np.ndarray]:
    adj_sets: list[set[int]] = [set() for _ in range(mesh.n_nodes)]
    for q in mesh.quads:
        n0, n1, n2, n3 = int(q[0]), int(q[1]), int(q[2]), int(q[3])
        for a, b in ((n0, n1), (n1, n2), (n2, n3), (n3, n0)):
            adj_sets[a].add(b)
            adj_sets[b].add(a)
    return [np.fromiter(s, dtype=np.int64) for s in adj_sets]


def _gram_svd(xc: np.ndarray, r: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_snap, dim = xc.shape
    k = min(r, n_snap, dim)
    if n_snap <= dim:
        gram = (xc @ xc.T).astype(np.float64)
        evals, evecs = np.linalg.eigh(gram)
        order = np.argsort(evals)[::-1][:k]
        evals = np.maximum(evals[order], 0.0)
        s = np.sqrt(evals)
        u_k = evecs[:, order]
        safe_s = np.where(s > 1e-10, s, 1.0)
        vt = ((u_k.T @ xc.astype(np.float64)) / safe_s[:, None]).astype(np.float32)
        vt[s <= 1e-10] = 0.0
        q_mat, _ = np.linalg.qr(vt.T, mode="reduced")
        vt = q_mat.T.astype(np.float32)
        proj = xc @ vt.T
        s = np.linalg.norm(proj, axis=0).astype(np.float32)
    else:
        _, s_full, vt_full = np.linalg.svd(xc, full_matrices=False)
        s = s_full[:k].astype(np.float32)
        vt = vt_full[:k].astype(np.float32)
        proj = xc @ vt.T
    return s, vt, proj.astype(np.float32)


def _fit_basis(
    mesh: AssemblyMesh,
    tok: TokenizedAssembly,
    train_batch: list[CrashTrajectory],
    adj: list[np.ndarray],
    r_disp: int,
    r_vm: int,
    r_ep: int,
) -> dict[str, np.ndarray]:
    patch_ids = tok.partition.node_patch_ids
    patch_node_lists = [np.where(patch_ids == p)[0] for p in range(tok.partition.n_patches)]
    n_tr = len(train_batch)
    n_t = train_batch[0].disp_mm.shape[0]
    n_nodes = mesh.n_nodes
    n_snap = n_tr * n_t

    disp_clean = np.empty((n_tr, n_t, n_nodes, 3), dtype=np.float32)
    vm_clean = np.empty((n_tr, n_t, n_nodes), dtype=np.float32)
    ep_clean = np.empty((n_tr, n_t, n_nodes), dtype=np.float32)
    eroded_count = 0

    for b, traj in enumerate(train_batch):
        mask = intact_node_mask(mesh, traj)
        d = (traj.disp_mm / 50.0).astype(np.float32).copy()
        v = (traj.von_mises_mpa / 400.0).astype(np.float32).copy()
        e = (traj.plastic_strain * 5.0).astype(np.float32).copy()
        if not np.all(mask):
            eroded_count += int(np.sum(~mask))
            for ti in range(n_t):
                known = mask[ti].copy()
                if np.all(known):
                    continue
                for _ in range(12):
                    unknown_idx = np.where(~known)[0]
                    if len(unknown_idx) == 0:
                        break
                    progressed = False
                    for nid in unknown_idx:
                        nbrs = adj[int(nid)]
                        if len(nbrs) == 0:
                            continue
                        valid = nbrs[known[nbrs]]
                        if len(valid) > 0:
                            d[ti, nid] = d[ti, valid].mean(axis=0)
                            v[ti, nid] = v[ti, valid].mean()
                            e[ti, nid] = e[ti, valid].mean()
                            known[nid] = True
                            progressed = True
                    if not progressed:
                        break
                if not np.all(known):
                    for _pid, pnodes in enumerate(patch_node_lists):
                        bad = pnodes[~known[pnodes]]
                        if len(bad) == 0:
                            continue
                        good = pnodes[known[pnodes]]
                        if len(good) > 0:
                            d[ti, bad] = d[ti, good].mean(axis=0)
                            v[ti, bad] = v[ti, good].mean()
                            e[ti, bad] = e[ti, good].mean()
                        elif ti > 0:
                            d[ti, bad] = d[ti - 1, bad]
                            v[ti, bad] = v[ti - 1, bad]
                            e[ti, bad] = e[ti - 1, bad]
        disp_clean[b] = d
        vm_clean[b] = v
        ep_clean[b] = e

    flat_u = disp_clean.reshape(n_snap, n_nodes * 3)
    mu_u = flat_u.mean(axis=0, dtype=np.float64).astype(np.float32)
    xc_u = flat_u - mu_u[None, :]
    s_u, vt_u, proj_u = _gram_svd(xc_u, r_disp)
    k_u = vt_u.shape[0]
    basis_u = np.zeros((r_disp, n_nodes, 3), dtype=np.float32)
    sigma_u = np.zeros(r_disp, dtype=np.float32)
    c_tr_u = np.zeros((n_tr, n_t, r_disp), dtype=np.float32)
    sig_u = np.maximum(s_u / math.sqrt(float(n_snap)), 1e-4).astype(np.float32)
    basis_u[:k_u] = (vt_u * sig_u[:, None]).reshape(k_u, n_nodes, 3)
    sigma_u[:k_u] = sig_u
    c_tr_u[:, :, :k_u] = (proj_u / sig_u[None, :]).reshape(n_tr, n_t, k_u)
    floor_u = float(
        np.sqrt(np.mean(np.sum(((xc_u - proj_u @ vt_u) * 50.0).reshape(n_snap, n_nodes, 3) ** 2, axis=-1)))
    )

    flat_v = vm_clean.reshape(n_snap, n_nodes)
    mu_v = flat_v.mean(axis=0, dtype=np.float64).astype(np.float32)
    xc_v = flat_v - mu_v[None, :]
    s_v, vt_v, proj_v = _gram_svd(xc_v, r_vm)
    k_v = vt_v.shape[0]
    basis_v = np.zeros((r_vm, n_nodes), dtype=np.float32)
    sigma_v = np.zeros(r_vm, dtype=np.float32)
    c_tr_v = np.zeros((n_tr, n_t, r_vm), dtype=np.float32)
    sig_v = np.maximum(s_v / math.sqrt(float(n_snap)), 1e-4).astype(np.float32)
    basis_v[:k_v] = vt_v * sig_v[:, None]
    sigma_v[:k_v] = sig_v
    c_tr_v[:, :, :k_v] = (proj_v / sig_v[None, :]).reshape(n_tr, n_t, k_v)
    floor_vm = float(np.mean(np.abs((xc_v - proj_v @ vt_v) * 400.0)))

    flat_e = ep_clean.reshape(n_snap, n_nodes)
    mu_e = flat_e.mean(axis=0, dtype=np.float64).astype(np.float32)
    xc_e = flat_e - mu_e[None, :]
    s_e, vt_e, proj_e = _gram_svd(xc_e, r_ep)
    k_e = vt_e.shape[0]
    basis_e = np.zeros((r_ep, n_nodes), dtype=np.float32)
    sigma_e = np.zeros(r_ep, dtype=np.float32)
    c_tr_e = np.zeros((n_tr, n_t, r_ep), dtype=np.float32)
    sig_e = np.maximum(s_e / math.sqrt(float(n_snap)), 1e-4).astype(np.float32)
    basis_e[:k_e] = vt_e * sig_e[:, None]
    sigma_e[:k_e] = sig_e
    c_tr_e[:, :, :k_e] = (proj_e / sig_e[None, :]).reshape(n_tr, n_t, k_e)
    floor_ep = float(np.mean(np.abs((xc_e - proj_e @ vt_e) / 5.0)))

    print(
        f"  Basis (N={n_tr}, r_u={r_disp}, r_vm={r_vm}, r_ep={r_ep}) | "
        f"Train floor: 3D={floor_u:.3f} mm, vM={floor_vm:.1f} MPa, ep={floor_ep:.4f}",
        flush=True,
    )
    return {
        "mu_disp": mu_u.reshape(n_nodes, 3),
        "basis_disp": basis_u,
        "sigma_disp": sigma_u,
        "c_tr_disp": c_tr_u,
        "mu_vm": mu_v,
        "basis_vm": basis_v,
        "sigma_vm": sigma_v,
        "c_tr_vm": c_tr_v,
        "mu_ep": mu_e,
        "basis_ep": basis_e,
        "sigma_ep": sigma_e,
        "c_tr_ep": c_tr_e,
    }


def _static_features(
    tok: TokenizedAssembly,
    traj: CrashTrajectory,
    directional_conditioning: bool,
    box_len: float,
    box_w: float,
) -> tuple[np.ndarray, list[float]]:
    centroids = tok.partition.patch_centroids
    pf = tok.encode_trajectory_tokens(traj)["static_patch_feat"].astype(np.float32)
    p = traj.params
    gp = [float(getattr(p, f)) for f in PARAM_FIELDS]
    gp.extend(crashworthiness_physics_invariants(p, box_length_mm=box_len))
    # Fracture & forming invariants for multi-regime V3 conditioning
    biquad_ductility = p.biquad_c4_plane_strain / max(p.yield_stress_mpa / 400.0, 0.25)
    tailor_ratio = p.tailor_tempered_gradient * (1.0 + p.forming_thinning_max)
    gp.extend([biquad_ductility, tailor_ratio])

    if directional_conditioning:
        rad = math.radians(p.impact_angle_deg)
        sin_a, cos_a = math.sin(rad), math.cos(rad)
        vx = -p.impact_velocity_ms * cos_a
        vy = p.impact_velocity_ms * sin_a
        lever = ((box_len - centroids[:, 0]) / max(box_len, 1.0)) * sin_a
        y_asym = (centroids[:, 1] / max(box_w, 1.0)) * sin_a
        dir_feat = np.stack(
            [
                np.full(len(centroids), vx, dtype=np.float32),
                np.full(len(centroids), vy, dtype=np.float32),
                lever.astype(np.float32),
                y_asym.astype(np.float32),
            ],
            axis=-1,
        )
        pf = np.concatenate([pf, dir_feat], axis=-1)
        gp.extend([vx, vy, sin_a, cos_a])
    return pf, gp


def _train_v3_ensemble(
    mesh: AssemblyMesh,
    tok: TokenizedAssembly,
    train_batch: list[CrashTrajectory],
    eval_batch: list[CrashTrajectory],
    t_grid: np.ndarray,
    adj: list[np.ndarray],
    seeds: tuple[int, ...],
    directional_conditioning: bool,
    epochs: int,
    tag: str,
) -> tuple[list[CrashTrajectory], dict[str, float]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    n_tr = len(train_batch)
    r_disp = min(160, max(64, n_tr * 2))
    r_vm = min(96, max(48, n_tr))
    r_ep = min(48, max(24, n_tr // 2))
    d_model = 256 if n_tr >= 256 else 192
    n_heads = 8 if d_model == 256 else 6
    n_layers = 5 if n_tr >= 256 else 4

    basis = _fit_basis(mesh, tok, train_batch, adj, r_disp, r_vm, r_ep)
    mu_disp_t = torch.tensor(basis["mu_disp"], device=device)
    basis_disp_t = torch.tensor(basis["basis_disp"], device=device)
    sig_disp_t = torch.tensor(basis["sigma_disp"], device=device).view(1, 1, r_disp)
    c_tr_disp_t = torch.tensor(basis["c_tr_disp"], device=device)

    mu_vm_t = torch.tensor(basis["mu_vm"], device=device)
    basis_vm_t = torch.tensor(basis["basis_vm"], device=device)
    sig_vm_t = torch.tensor(basis["sigma_vm"], device=device).view(1, 1, r_vm)
    c_tr_vm_t = torch.tensor(basis["c_tr_vm"], device=device)

    mu_ep_t = torch.tensor(basis["mu_ep"], device=device)
    basis_ep_t = torch.tensor(basis["basis_ep"], device=device)
    sig_ep_t = torch.tensor(basis["sigma_ep"], device=device).view(1, 1, r_ep)
    c_tr_ep_t = torch.tensor(basis["c_tr_ep"], device=device)

    n_t = train_batch[0].disp_mm.shape[0]
    n_nodes = mesh.n_nodes
    box_len = float(np.max(mesh.nodes[:, 0]) - np.min(mesh.nodes[:, 0]))
    box_w = max(1.0, float(np.max(mesh.nodes[:, 1]) - np.min(mesh.nodes[:, 1])))

    conn_base = np.array(
        [
            [*c.midpoint_mm, c.length_mm, float(CONNECTOR_TYPE_TO_ID[c.connector_type]), float(c.part_i)]
            for c in tok.connector_tokens
        ],
        dtype=np.float32,
    )

    def build_tensors(batch: list[CrashTrajectory]):
        p_s, c_s, g_p, y_th, ke0_list = [], [], [], [], []
        for t in batch:
            pf, gp = _static_features(tok, t, directional_conditioning, box_len, box_w)
            p_s.append(pf)
            c_s.append(conn_base)
            g_p.append(gp)
            y_th.append(
                np.stack([t.rwall_force_kn / 100.0, t.internal_energy_j / 5000.0], axis=-1).astype(np.float32)
            )
            ke0_list.append(float(0.5 * t.params.impactor_mass_kg * (t.params.impact_velocity_ms**2)))
        return (
            torch.tensor(np.stack(p_s), device=device),
            torch.tensor(np.stack(c_s), device=device),
            torch.tensor(np.array(g_p, dtype=np.float32), device=device),
            torch.tensor(np.stack(y_th), device=device),
            torch.tensor(np.array(ke0_list, dtype=np.float32), device=device),
        )

    p_tr, c_tr, g_tr, yth_tr, ke0_tr = build_tensors(train_batch)
    p_ev, c_ev, g_ev, _, _ = build_tensors(eval_batch)

    def _safe_std(tensor: torch.Tensor, dim: int | tuple[int, ...]) -> torch.Tensor:
        s = tensor.std(dim=dim, keepdim=True)
        return torch.where(s < 1e-6, torch.ones_like(s), s)

    g_m, g_s = g_tr.mean(0, keepdim=True), _safe_std(g_tr, 0)
    p_m, p_s = p_tr.mean((0, 1), keepdim=True), _safe_std(p_tr, (0, 1))
    c_m, c_s = c_tr.mean((0, 1), keepdim=True), _safe_std(c_tr, (0, 1))

    g_tr_n, g_ev_n = (g_tr - g_m) / g_s, (g_ev - g_m) / g_s
    p_tr_n, p_ev_n = (p_tr - p_m) / p_s, (p_ev - p_m) / p_s
    c_tr_n, c_ev_n = (c_tr - c_m) / c_s, (c_ev - c_m) / c_s

    clamped_mask_t = torch.zeros(n_nodes, dtype=torch.bool, device=device)
    clamped_mask_t[mesh.clamped_node_ids] = True

    # Safety-critical physical-space auxiliary targets (intrusion + top-2% hinge peak vM & ep)
    front_idx = np.where(mesh.node_part_ids == 3)[0]
    mu_front_x = mu_disp_t[front_idx, 0]
    basis_front_x = basis_disp_t[:, front_idx, 0]
    true_intr_t = torch.stack(
        [
            torch.tensor((-t.disp_mm[:, front_idx, 0].mean(axis=1) / 50.0).astype(np.float32), device=device)
            for t in train_batch
        ]
    )
    true_vm_p98 = torch.tensor(
        np.array([np.percentile(t.von_mises_mpa / 400.0, 98, axis=1) for t in train_batch], dtype=np.float32),
        device=device,
    )
    true_ep_p98 = torch.tensor(
        np.array([np.percentile(t.plastic_strain * 5.0, 98, axis=1) for t in train_batch], dtype=np.float32),
        device=device,
    )
    k_top = max(16, n_nodes // 50)

    time_w = torch.linspace(0.8, 1.35, n_t, device=device).view(1, n_t, 1)
    inv_n_nodes = 1.0 / float(n_nodes)
    ke0_bound = 1.03 * ke0_tr.unsqueeze(-1)
    d_true_th = yth_tr[:, 1:, :] - yth_tr[:, :-1, :]
    true_imp = yth_tr[..., 0].mean(dim=1)

    eff_bs = min(n_tr, 64)
    warmup = max(1, min(60, epochs // 10))
    ens_node, ens_th = [], []

    for seed in seeds:
        t0 = time.time()
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        model = build_armadillo_continuous_spectral_transformer(
            n_patches=tok.partition.n_patches,
            n_connectors=len(tok.connector_tokens),
            n_timesteps=n_t,
            n_th_steps=len(t_grid),
            r_disp=r_disp,
            r_vm=r_vm,
            r_ep=r_ep,
            param_dim=g_tr.shape[-1],
            patch_feat_dim=p_tr.shape[-1],
            d_model=d_model,
            d_temporal=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=0.06,
        ).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=3e-3)

        def _lr_l(ep: int) -> float:
            if ep < warmup:
                return float(ep + 1) / float(warmup)
            prog = float(ep - warmup) / float(max(1, epochs - warmup))
            return 0.008 + 0.992 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_l)
        model.train()
        last_loss = 0.0
        for ep in range(epochs):
            noise_s = 0.012 * max(0.0, 1.0 - ep / max(1.0, 0.75 * epochs))
            if eff_bs == n_tr:
                batches = [slice(None)]
            else:
                perm = torch.randperm(n_tr, device=device)
                batches = [perm[s : s + eff_bs] for s in range(0, n_tr, eff_bs)]

            for idx in batches:
                g_in = g_tr_n[idx]
                if noise_s > 0.0:
                    g_in = g_in + noise_s * torch.randn_like(g_in)
                opt.zero_grad(set_to_none=True)
                pred_cu, pred_cvm, pred_cep, pred_th = model(p_tr_n[idx], c_tr_n[idx], g_in)

                eu = (pred_cu - c_tr_disp_t[idx]) * sig_disp_t
                evm = (pred_cvm - c_tr_vm_t[idx]) * sig_vm_t
                eep = (pred_cep - c_tr_ep_t[idx]) * sig_ep_t

                loss_disp = (eu.pow(2) * time_w).sum(dim=2).mean() * inv_n_nodes + 0.35 * (
                    F.smooth_l1_loss(eu, torch.zeros_like(eu), beta=0.05, reduction="none") * time_w
                ).sum(dim=2).mean() * inv_n_nodes
                loss_vm = (evm.pow(2) * time_w).sum(dim=2).mean() * inv_n_nodes + 0.35 * (
                    F.smooth_l1_loss(evm, torch.zeros_like(evm), beta=0.05, reduction="none") * time_w
                ).sum(dim=2).mean() * inv_n_nodes
                loss_ep = (eep.pow(2) * time_w).sum(dim=2).mean() * inv_n_nodes + 0.35 * (
                    F.smooth_l1_loss(eep, torch.zeros_like(eep), beta=0.04, reduction="none") * time_w
                ).sum(dim=2).mean() * inv_n_nodes

                # Direct front-bumper axial intrusion loss
                pred_front_x = mu_front_x[None, None, :] + torch.einsum("btr,rn->btn", pred_cu, basis_front_x)
                pred_intr = -pred_front_x.mean(dim=-1)
                loss_intr = F.smooth_l1_loss(pred_intr, true_intr_t[idx], beta=0.03) + 1.5 * F.smooth_l1_loss(
                    pred_intr.max(dim=1).values, true_intr_t[idx].max(dim=1).values, beta=0.02
                )

                # Direct top-2% peak von Mises & plastic strain hinge loss
                pred_vm_nodes = mu_vm_t[None, None, :] + torch.einsum("btr,rn->btn", pred_cvm, basis_vm_t)
                pred_ep_nodes = mu_ep_t[None, None, :] + torch.einsum("btr,rn->btn", pred_cep, basis_ep_t)
                pred_vm_top = torch.topk(pred_vm_nodes, k_top, dim=-1).values.mean(dim=-1)
                pred_ep_top = torch.topk(pred_ep_nodes, k_top, dim=-1).values.mean(dim=-1)
                loss_peak = F.smooth_l1_loss(pred_vm_top, true_vm_p98[idx], beta=0.05) + 1.5 * F.smooth_l1_loss(
                    pred_ep_top, true_ep_p98[idx], beta=0.04
                )

                loss_th = F.smooth_l1_loss(pred_th, yth_tr[idx], beta=0.04) + 0.75 * F.mse_loss(
                    pred_th, yth_tr[idx]
                )
                loss_sl = F.mse_loss(pred_th[:, 1:, :] - pred_th[:, :-1, :], d_true_th[idx])
                loss_imp = F.mse_loss(pred_th[..., 0].mean(dim=1), true_imp[idx])
                loss_ec = F.relu(pred_th[..., 1] * 5000.0 - ke0_bound[idx]).mean() / 5000.0
                mreg = (pred_cu.pow(2).mean() + pred_cvm.pow(2).mean() + pred_cep.pow(2).mean()) / 3.0

                loss = (
                    22.0 * loss_disp
                    + 9.0 * loss_vm
                    + 4.5 * loss_ep
                    + 12.0 * loss_intr
                    + 4.0 * loss_peak
                    + 4.0 * loss_th
                    + 8.0 * loss_sl
                    + 2.0 * loss_imp
                    + 2.0 * loss_ec
                    + 5e-4 * mreg
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                if ep == epochs - 1:
                    last_loss = float(loss.item())
            sched.step()

        model.eval()
        with torch.no_grad():
            ev_cu, ev_cvm, ev_cep, ev_th = model(p_ev_n, c_ev_n, g_ev_n)
            ev_node = model.reconstruct_nodes(
                ev_cu, ev_cvm, ev_cep, mu_disp_t, basis_disp_t, mu_vm_t, basis_vm_t, mu_ep_t, basis_ep_t, clamped_mask_t
            )
            ens_node.append(ev_node.cpu().numpy())
            ens_th.append(ev_th.cpu().numpy())
        print(f"  [{tag}] Seed {seed} | Loss={last_loss:.5f} | Time={time.time() - t0:.1f}s", flush=True)

    node_stack = np.stack(ens_node, axis=0)
    th_stack = np.stack(ens_th, axis=0)
    node_mean = node_stack.mean(axis=0)
    th_mean = th_stack.mean(axis=0)
    disp_std = np.sqrt(np.mean(np.sum((node_stack[..., :3] * 50.0).std(axis=0) ** 2, axis=-1), axis=(1, 2)))

    preds: list[CrashTrajectory] = []
    unc_map: dict[str, float] = {}
    for i, ref in enumerate(eval_batch):
        disp = node_mean[i, :, :, :3] * 50.0
        disp[0, :, :] = 0.0
        disp[:, mesh.clamped_node_ids, :] = 0.0
        vm = np.maximum(0.0, node_mean[i, :, :, 3] * 400.0)
        ep = np.maximum(0.0, node_mean[i, :, :, 4] / 5.0)
        force = np.maximum(0.0, th_mean[i, :, 0] * 100.0)
        ie = np.maximum(0.0, th_mean[i, :, 1] * 5000.0)
        ke = np.maximum(0.0, float(ref.kinetic_energy_j[0]) - ie)
        unc_map[ref.params.run_id] = float(disp_std[i])
        preds.append(
            CrashTrajectory(
                params=ref.params,
                time_anim_ms=ref.time_anim_ms.copy(),
                disp_mm=disp.astype(np.float64),
                von_mises_mpa=vm.astype(np.float64),
                plastic_strain=ep.astype(np.float64),
                connector_failed=np.zeros_like(ref.connector_failed),
                time_th_ms=t_grid.copy(),
                rwall_force_kn=force.astype(np.float64),
                internal_energy_j=ie.astype(np.float64),
                kinetic_energy_j=ke.astype(np.float64),
                hourglass_energy_j=np.zeros(len(t_grid)),
                contact_energy_j=np.zeros(len(t_grid)),
            )
        )
    return preds, unc_map


def main() -> int:
    parser = argparse.ArgumentParser(description="High-ROI 500-run V3 GPU training & scaling law.")
    parser.add_argument("--base-zarr", type=Path, required=True)
    parser.add_argument("--extra-runs-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/doe_benchmark_100.yaml"))
    parser.add_argument("--epochs", type=int, default=1200)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_doe_config(args.config)
    mesh, base_trajs = load_dataset_zarr(args.base_zarr)
    target_per_patch = 64 if mesh.n_nodes > 2500 else 24
    tok = build_tokenized_assembly(mesh, target_nodes_per_patch=target_per_patch)
    adj = _build_node_adjacency(mesh)

    # Ingest all extra roiA + roiB OpenCourant runs
    extra_dirs = sorted(
        p for p in args.extra_runs_dir.iterdir()
        if p.is_dir() and (p.name.startswith("roi") or p.name.startswith("run_"))
    )
    extra_trajs: list[CrashTrajectory] = []
    print(f"Ingesting {len(extra_dirs)} extra 5 mm OpenCourant runs from {args.extra_runs_dir}...", flush=True)
    for rd in extra_dirs:
        try:
            eng = rd / "engine.log"
            if eng.exists() and "NORMAL TERMINATION" in eng.read_text(errors="ignore").upper():
                extra_trajs.append(ingest_opencourant_run(rd, mesh, cfg.geometry, dt_anim_ms=cfg.dt_anim_ms))
        except Exception as exc:  # noqa: BLE001
            print(f"  Skipping {rd.name}: {exc}", flush=True)

    all_trajs = base_trajs + extra_trajs
    t_max = min(float(t.time_th_ms[-1]) for t in all_trajs)
    t_grid = np.linspace(0.0, t_max, 140, dtype=np.float64)
    n_t = min(t.disp_mm.shape[0] for t in all_trajs)
    for t in all_trajs:
        t.rwall_force_kn = _resample_curve(t.time_th_ms, t.rwall_force_kn, t_grid)
        t.internal_energy_j = _resample_curve(t.time_th_ms, t.internal_energy_j, t_grid)
        t.kinetic_energy_j = _resample_curve(t.time_th_ms, t.kinetic_energy_j, t_grid)
        t.hourglass_energy_j = _resample_curve(t.time_th_ms, t.hourglass_energy_j, t_grid)
        t.contact_energy_j = _resample_curve(t.time_th_ms, t.contact_energy_j, t_grid)
        t.time_th_ms = t_grid.copy()
        t.time_anim_ms = t.time_anim_ms[:n_t]
        t.disp_mm = t.disp_mm[:n_t]
        t.von_mises_mpa = t.von_mises_mpa[:n_t]
        t.plastic_strain = t.plastic_strain[:n_t]
        t.connector_failed = t.connector_failed[:n_t]
        if t.damage is not None:
            t.damage = t.damage[:n_t]
        if t.element_eroded is not None:
            t.element_eroded = t.element_eroded[:n_t]

    # Strict held-out evaluation sets (NEVER in training!)
    eval_ref = [
        t for t in base_trajs
        if t.params.split == "test_id" or (t.params.split == "ood" and t.params.regime != "active_oblique")
    ]
    base_train_id = [t for t in base_trajs if t.params.split == "train_id"]
    base_oblique = [t for t in base_trajs if t.params.regime == "active_oblique"]
    roi_a_id = [t for t in extra_trajs if t.params.run_id.startswith("roiA_") and t.params.regime == "id"]
    roi_a_ob = [t for t in extra_trajs if t.params.run_id.startswith("roiA_") and t.params.regime != "id"]
    roi_b_all = [t for t in extra_trajs if t.params.run_id.startswith("roiB_")]

    full_train_pool = base_train_id + base_oblique + roi_a_id + roi_a_ob + roi_b_all
    print(
        f"Dataset ready: Total={len(all_trajs)} | Train pool={len(full_train_pool)} "
        f"(base_id={len(base_train_id)}, base_ob={len(base_oblique)}, roiA_id={len(roi_a_id)}, "
        f"roiA_ob={len(roi_a_ob)}, roiB={len(roi_b_all)}) | Held-out eval={len(eval_ref)}",
        flush=True,
    )

    # Ordered training stages for true apples-to-apples scaling curve on the EXACT same 16 ID + 12 stress tests
    frontal_ordered = base_train_id + roi_a_id + [t for t in roi_b_all if t.params.regime == "active_bifurcation"]
    stages: list[tuple[str, str, list[CrashTrajectory], bool]] = [
        ("N16", "sobol", frontal_ordered[:16], False),
        ("N32", "sobol", frontal_ordered[:32], False),
        ("N64", "sobol", frontal_ordered[:64], False),
        ("N128", "sobol", frontal_ordered[:128], False),
        ("N256", "active_bifurcation", (base_train_id + roi_a_id + base_oblique + roi_a_ob)[:256], True),
        (f"N{len(full_train_pool)}_V3", "active_multi_regime", full_train_pool, True),
    ]

    seeds = (11, 22, 33, 44, 55)
    scaling_history: list[dict[str, Any]] = []
    v1_eval_res: list[Any] | None = None
    v1_preds: list[CrashTrajectory] | None = None
    v3_eval_res: list[Any] | None = None
    v3_preds: list[CrashTrajectory] | None = None

    for tag, method, tr_subset, dir_cond in stages:
        if len(tr_subset) < 16:
            continue
        print(f"\n=== Training {tag} ({method}, N={len(tr_subset)}, dir_cond={dir_cond}) ===", flush=True)
        preds, unc_map = _train_v3_ensemble(
            mesh, tok, tr_subset, eval_ref, t_grid, adj, seeds, dir_cond, args.epochs, tag
        )
        id_uncs = [unc_map[t.params.run_id] for t in eval_ref if t.params.split == "test_id"]
        esc_gate = max(0.5, float(np.percentile(id_uncs, 95)) * 1.2) if id_uncs else 2.2
        res = evaluate_predictions(mesh, eval_ref, preds, unc_map, esc_gate)
        summ = summarize_by_regime(res)
        id_s = summ["id"]
        ob_s = summ.get("ood_oblique_buckling", {})
        id_runs = [r for r in res if r.regime == "id"]
        row = {
            "n_train": len(tr_subset),
            "stage": method,
            "tag": tag,
            "id_mean_rmse_mm": float(id_s["mean_nodal_rmse_mm"]),
            "id_median_rmse_mm": float(np.median([r.nodal_rmse_mm for r in id_runs])),
            "id_best_rmse_mm": float(min(r.nodal_rmse_mm for r in id_runs)),
            "id_worst_rmse_mm": float(max(r.nodal_rmse_mm for r in id_runs)),
            "id_mean_vm_mae_mpa": float(id_s["mean_von_mises_mae_mpa"]),
            "id_best_vm_mae_mpa": float(min(r.von_mises_mae_mpa for r in id_runs)),
            "id_ep_mae": float(id_s["mean_plastic_strain_mae"]),
            "id_intrusion_err_mm": float(id_s["mean_intrusion_err_mm"]),
            "id_intrusion_median_mm": float(np.median([r.intrusion_abs_error_mm for r in id_runs])),
            "id_intrusion_max_mm": float(max(r.intrusion_abs_error_mm for r in id_runs)),
            "id_mean_force_cora": float(id_s["mean_force_cora"]),
            "id_worst_force_cora": float(min(r.force_cora.overall for r in id_runs)),
            "id_mean_force_iso": float(id_s["mean_force_iso18571"]),
            "id_mean_energy_iso": float(id_s["mean_energy_iso18571"]),
            "oblique_rmse_mm": float(ob_s.get("mean_nodal_rmse_mm", 0.0)),
            "oblique_cora": float(ob_s.get("mean_force_cora", 0.0)),
            "summary_by_regime": summ,
        }
        scaling_history.append(row)
        print(
            f"  >> [{tag}] ID RMSE={row['id_mean_rmse_mm']:.2f} mm | Intrusion med/mean/max="
            f"{row['id_intrusion_median_mm']:.2f}/{row['id_intrusion_err_mm']:.2f}/{row['id_intrusion_max_mm']:.2f} mm | "
            f"vM={row['id_mean_vm_mae_mpa']:.1f} MPa | ep={row['id_ep_mae']:.4f} | "
            f"CORA={row['id_mean_force_cora']:.3f} | E_ISO={row['id_mean_energy_iso']:.3f} | "
            f"Oblique RMSE={row['oblique_rmse_mm']:.2f} mm (CORA={row['oblique_cora']:.3f})",
            flush=True,
        )
        if tag == "N128":
            v1_eval_res, v1_preds = res, preds
        v3_eval_res, v3_preds = res, preds

    assert v3_eval_res is not None and v3_preds is not None
    if v1_eval_res is None or v1_preds is None:
        v1_eval_res, v1_preds = v3_eval_res, v3_preds

    # Save JSON metrics
    (args.out_dir / "scaling_law_metrics.json").write_text(
        json.dumps({"history": scaling_history}, indent=2) + "\n", encoding="utf-8"
    )
    v3_summary = summarize_by_regime(v3_eval_res)
    (args.out_dir / "eval_metrics_v2.json").write_text(
        json.dumps(
            {"summary_by_regime": v3_summary, "runs": [r.model_dump() for r in v3_eval_res]},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "eval_metrics.json").write_text(
        json.dumps(
            {"summary_by_regime": v3_summary, "runs": [r.model_dump() for r in v3_eval_res]},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Render updated plots & 3D animations
    ref_map = {t.params.run_id: t for t in eval_ref}
    pred_map = {t.params.run_id: t for t in v3_preds}
    id_res_v3 = [r for r in v3_eval_res if r.regime == "id"]
    plot_scaling_law(scaling_history, args.out_dir / "scaling_law_curve.png")
    plot_force_best_worst(ref_map, pred_map, id_res_v3, args.out_dir / "force_best_worst.png")
    plot_id_vs_ood_benchmark(v3_eval_res, v3_summary, args.out_dir / "id_vs_ood_benchmark.png")

    id_pairs = [
        (r, ref, pred)
        for r, ref, pred in zip(v3_eval_res, eval_ref, v3_preds, strict=True)
        if r.regime == "id"
    ]
    id_pairs.sort(key=lambda x: x[0].nodal_rmse_mm)
    _, best_ref, best_pred = id_pairs[0]
    render_von_mises_fea_vs_surrogate_vtk(
        mesh, best_ref, best_pred, args.out_dir / "von_mises_fea_vs_surrogate.png"
    )
    ob_pairs = [
        (ref, p1, p3)
        for ref, p1, p3 in zip(eval_ref, v1_preds, v3_preds, strict=True)
        if ref.params.regime == "ood_oblique_buckling"
    ]
    if ob_pairs:
        ob_ref, ob_p1, ob_p3 = ob_pairs[0]
        render_fea_vs_surrogate_gif(
            mesh, (best_ref, best_pred), (ob_ref, ob_p3), args.out_dir / "fea_vs_surrogate_3d.gif"
        )
        render_oblique_v1_vs_v2_gif(
            mesh, ob_ref, ob_p1, ob_p3, args.out_dir / "oblique_v1_vs_v2_active_learning.gif"
        )

    print("\nALL V3 TRAINING, SCALING CURVE, AND PLOTS COMPLETED!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
