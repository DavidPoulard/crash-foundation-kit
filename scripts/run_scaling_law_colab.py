"""Data Scaling Law (N=16 -> 32 -> 64 -> 128 -> 192 -> 256) & Bifurcation Active Learning on Colab L4.

Executes strictly on Google Colab Pro ($0 GitHub Actions cost):
  - Starts from the 100 solved 5 mm OpenCourant runs (64 train_id, 16 test_id, 8 active_oblique, 12 OOD).
  - Enriches ArmadilloContinuousSpectralTransformer with 6 analytical crashworthiness buckling /
    bottoming-out invariants (KE0, slenderness b/t, plastic moment M_p, Abramowicz-Jones mean force,
    dimensionless crush_ratio, hardening ratio) + learnable 3-band Fourier parameter encoding.
  - Solves 3 incremental batches of +64 new 5 mm OpenCourant runs directly on Colab's 12-vCPU VM:
      * Batch 1 (N=128): Space-filling Sobol continuation (+64 frontal ID runs)
      * Batch 2 (N=192): Bifurcation-guided active learning (+64 highest-epistemic-uncertainty diverse runs)
      * Batch 3 (N=256): Second bifurcation active-learning round (+48 active + 16 Sobol runs)
  - Evaluates EVERY batch on the EXACT same 16 held-out test_id runs + 12 OOD stress-test runs,
    updates scaling_law_curve.png & force_best_worst.png after each batch, and pushes incremental
    compact checkpoints to origin/colab-gpu-results so zero progress is ever lost.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import shutil
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import qmc

from cfk.doe.sampler import PARAM_FIELDS, _scale_samples, load_doe_config
from cfk.eval.ood import evaluate_predictions, intact_node_mask, summarize_by_regime
from cfk.io.radioss_ingest import ingest_opencourant_run
from cfk.io.radioss_reader import CrashTrajectory, simulate_physics_trajectory
from cfk.io.zarr_store import load_dataset_zarr
from cfk.mesh.crashbox_assembly import AssemblyMesh
from cfk.mesh.radioss_writer import write_radioss_deck
from cfk.qa.solver_qa import evaluate_run_qa
from cfk.schemas import DoEConfig, SimulationParameters
from cfk.surrogate.model import (
    build_armadillo_continuous_spectral_transformer,
    crashworthiness_physics_invariants,
)
from cfk.tokenize.connector_graph import (
    CONNECTOR_TYPE_TO_ID,
    TokenizedAssembly,
    build_tokenized_assembly,
)
from cfk.viz.report import generate_evaluation_report, plot_force_best_worst, plot_scaling_law


def _resample_curve(t_src: np.ndarray, y_src: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    return np.interp(t_dst, t_src, y_src).astype(np.float64)


def _normalize_trajectory_grids(
    trajs: list[CrashTrajectory], t_grid: np.ndarray, n_t: int
) -> None:
    for t in trajs:
        if len(t.time_th_ms) != len(t_grid) or abs(float(t.time_th_ms[-1] - t_grid[-1])) > 1e-6:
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


def _fit_whole_mesh_spectral_basis(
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
    cleaned_count = 0
    for b, traj in enumerate(train_batch):
        mask = intact_node_mask(mesh, traj)
        d = (traj.disp_mm / 50.0).astype(np.float32).copy()
        v = (traj.von_mises_mpa / 400.0).astype(np.float32).copy()
        e = (traj.plastic_strain * 5.0).astype(np.float32).copy()
        if not np.all(mask):
            cleaned_count += int(np.sum(~mask))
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
                        valid_nbrs = nbrs[known[nbrs]]
                        if len(valid_nbrs) > 0:
                            d[ti, nid] = d[ti, valid_nbrs].mean(axis=0)
                            v[ti, nid] = v[ti, valid_nbrs].mean()
                            e[ti, nid] = e[ti, valid_nbrs].mean()
                            known[nid] = True
                            progressed = True
                    if not progressed:
                        break
                if not np.all(known):
                    for nid in np.where(~known)[0]:
                        idx_p = patch_node_lists[int(patch_ids[int(nid)])]
                        good_p = idx_p[known[idx_p]]
                        if len(good_p) > 0:
                            d[ti, nid] = d[ti, good_p].mean(axis=0)
                            v[ti, nid] = v[ti, good_p].mean()
                            e[ti, nid] = e[ti, good_p].mean()
                        elif ti > 0:
                            d[ti, nid] = d[ti - 1, nid]
                            v[ti, nid] = v[ti - 1, nid]
                            e[ti, nid] = e[ti - 1, nid]
                        else:
                            d[ti, nid] = 0.0
                            v[ti, nid] = 0.0
                            e[ti, nid] = 0.0
        disp_clean[b] = d
        vm_clean[b] = v
        ep_clean[b] = e

    # Whole-mesh continuous 3D displacement basis
    x_u = disp_clean.reshape(n_snap, n_nodes * 3)
    mu_u = x_u.mean(axis=0)
    xc_u = x_u - mu_u
    s_u, vt_u, proj_u = _gram_svd(xc_u, r_disp)
    k_u = vt_u.shape[0]
    sig_u = np.maximum(s_u / math.sqrt(max(n_snap, 1)), 1e-6)
    basis_disp = np.zeros((r_disp, n_nodes, 3), dtype=np.float32)
    sigma_disp = np.zeros(r_disp, dtype=np.float32)
    c_tr_disp = np.zeros((n_tr, n_t, r_disp), dtype=np.float32)
    basis_disp[:k_u] = (vt_u * sig_u[:, None]).reshape(k_u, n_nodes, 3)
    sigma_disp[:k_u] = sig_u
    c_tr_disp[:, :, :k_u] = (proj_u / sig_u[None, :]).reshape(n_tr, n_t, k_u)
    rec_u = proj_u @ vt_u
    floor_disp_3d = float(
        np.sqrt(np.mean(np.sum(((xc_u - rec_u).reshape(n_snap, n_nodes, 3) * 50.0) ** 2, axis=-1)))
    )

    # von Mises stress basis
    x_v = vm_clean.reshape(n_snap, n_nodes)
    mu_v = x_v.mean(axis=0)
    xc_v = x_v - mu_v
    s_v, vt_v, proj_v = _gram_svd(xc_v, r_vm)
    k_v = vt_v.shape[0]
    sig_v = np.maximum(s_v / math.sqrt(max(n_snap, 1)), 1e-6)
    basis_vm = np.zeros((r_vm, n_nodes), dtype=np.float32)
    sigma_vm = np.zeros(r_vm, dtype=np.float32)
    c_tr_vm = np.zeros((n_tr, n_t, r_vm), dtype=np.float32)
    basis_vm[:k_v] = vt_v * sig_v[:, None]
    sigma_vm[:k_v] = sig_v
    c_tr_vm[:, :, :k_v] = (proj_v / sig_v[None, :]).reshape(n_tr, n_t, k_v)
    rec_v = proj_v @ vt_v
    floor_vm_mpa = float(np.mean(np.abs((xc_v - rec_v) * 400.0)))

    # Plastic strain basis
    x_e = ep_clean.reshape(n_snap, n_nodes)
    mu_e = x_e.mean(axis=0)
    xc_e = x_e - mu_e
    s_e, vt_e, proj_e = _gram_svd(xc_e, r_ep)
    k_e = vt_e.shape[0]
    sig_e = np.maximum(s_e / math.sqrt(max(n_snap, 1)), 1e-6)
    basis_ep = np.zeros((r_ep, n_nodes), dtype=np.float32)
    sigma_ep = np.zeros(r_ep, dtype=np.float32)
    c_tr_ep = np.zeros((n_tr, n_t, r_ep), dtype=np.float32)
    basis_ep[:k_e] = vt_e * sig_e[:, None]
    sigma_ep[:k_e] = sig_e
    c_tr_ep[:, :, :k_e] = (proj_e / sig_e[None, :]).reshape(n_tr, n_t, k_e)

    clean_pct = 100.0 * cleaned_count / max(n_snap * n_nodes, 1)
    print(
        f"  Basis (N={n_tr}, r_u={r_disp}, r_vm={r_vm}) | Shrapnel cleaned={clean_pct:.2f}% | "
        f"Train floor: 3D={floor_disp_3d:.3f} mm, vM={floor_vm_mpa:.1f} MPa",
        flush=True,
    )

    return {
        "mu_disp": mu_u.reshape(n_nodes, 3).astype(np.float32),
        "basis_disp": basis_disp,
        "sigma_disp": sigma_disp,
        "c_tr_disp": c_tr_disp,
        "mu_vm": mu_v.astype(np.float32),
        "basis_vm": basis_vm,
        "sigma_vm": sigma_vm,
        "c_tr_vm": c_tr_vm,
        "mu_ep": mu_e.astype(np.float32),
        "basis_ep": basis_ep,
        "sigma_ep": sigma_ep,
        "c_tr_ep": c_tr_ep,
    }


def _static_patch_features_for_params(
    tok: TokenizedAssembly,
    params: SimulationParameters,
    directional_conditioning: bool,
    box_len: float,
    box_w: float,
    traj: CrashTrajectory | None = None,
) -> tuple[np.ndarray, list[float]]:
    """Build patch static features + global parameter vector (with 6 buckling invariants)."""
    centroids = tok.partition.patch_centroids
    if traj is not None:
        pf = tok.encode_trajectory_tokens(traj)["static_patch_feat"].astype(np.float32)
    else:
        n_p = tok.partition.n_patches
        pf = np.zeros((n_p, 12), dtype=np.float32)
        for p in range(n_p):
            part_id = int(tok.partition.patch_part_ids[p])
            t_nom = (
                params.box_thickness_mm
                if part_id in (1, 2)
                else (params.beam_thickness_mm if part_id == 3 else 4.0)
            )
            pf[p, 0:3] = centroids[p]
            pf[p, 3] = float(part_id)
            pf[p, 4] = t_nom * (1.0 - 0.5 * params.forming_thinning_max)
            pf[p, 5] = t_nom * (1.0 - params.forming_thinning_max)
            pf[p, 6] = params.yield_stress_mpa
            pf[p, 7] = params.forming_thinning_max * 0.5
            pf[p, 8] = 0.0
            pf[p, 9] = params.tailor_tempered_gradient
            pf[p, 10] = float(tok.partition.patch_node_counts[p])
            pf[p, 11] = 1.0 if part_id == 4 else 0.0

    gp = [float(getattr(params, f)) for f in PARAM_FIELDS]
    gp.extend(crashworthiness_physics_invariants(params, box_length_mm=box_len))

    if directional_conditioning:
        rad = math.radians(params.impact_angle_deg)
        sin_a, cos_a = math.sin(rad), math.cos(rad)
        vx = -params.impact_velocity_ms * cos_a
        vy = params.impact_velocity_ms * sin_a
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


def _train_ensemble_with_scorer(
    mesh: AssemblyMesh,
    tok: TokenizedAssembly,
    train_batch: list[CrashTrajectory],
    eval_batch: list[CrashTrajectory],
    t_grid: np.ndarray,
    adj: list[np.ndarray],
    seeds: tuple[int, ...],
    directional_conditioning: bool = False,
    epochs: int = 1200,
    tag: str = "N64",
) -> tuple[list[CrashTrajectory], dict[str, float], dict[str, Any]]:
    """Train 5-seed physics-enriched ArmadilloContinuousSpectralTransformer & return scorer bundle."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    n_tr = len(train_batch)
    r_disp = min(128, max(64, n_tr * 2))
    r_vm = min(80, max(48, n_tr))
    r_ep = 32

    basis = _fit_whole_mesh_spectral_basis(mesh, tok, train_batch, adj, r_disp, r_vm, r_ep)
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

    def build_tensors(batch: list[CrashTrajectory]):
        p_s, c_s, g_p, y_th, ke0_list = [], [], [], [], []
        for t in batch:
            pf, gp = _static_patch_features_for_params(
                tok, t.params, directional_conditioning, box_len, box_w, traj=t
            )
            p_s.append(pf)
            c_s.append(conn_base)
            g_p.append(gp)
            y_th.append(
                np.stack([t.rwall_force_kn / 100.0, t.internal_energy_j / 5000.0], axis=-1).astype(
                    np.float32
                )
            )
            ke0_list.append(
                float(0.5 * t.params.impactor_mass_kg * (t.params.impact_velocity_ms**2))
            )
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

    time_w = torch.linspace(0.8, 1.35, n_t, device=device).view(1, n_t, 1)
    inv_n_nodes = 1.0 / float(n_nodes)
    ke0_bound = 1.03 * ke0_tr.unsqueeze(-1)
    d_true_th = yth_tr[:, 1:, :] - yth_tr[:, :-1, :]
    true_imp = yth_tr[..., 0].mean(dim=1)

    # Use mini-batches of 64 when N > 96 so GPU memory stays bounded and convergence sharp
    eff_bs = min(n_tr, 64)
    warmup_epochs = max(1, min(50, epochs // 10))

    models: list[Any] = []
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
            d_model=192,
            d_temporal=192,
            n_heads=6,
            n_layers=4,
            dropout=0.06,
        ).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=3e-3)

        def _lr_lambda(ep: int) -> float:
            if ep < warmup_epochs:
                return float(ep + 1) / float(warmup_epochs)
            prog = float(ep - warmup_epochs) / float(max(1, epochs - warmup_epochs))
            return 0.008 + 0.992 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

        model.train()
        last_loss = 0.0
        for ep in range(epochs):
            noise_scale = 0.012 * max(0.0, 1.0 - ep / max(1.0, 0.75 * epochs))
            if eff_bs == n_tr:
                batches = [slice(None)]
            else:
                perm = torch.randperm(n_tr, device=device)
                batches = [perm[s : s + eff_bs] for s in range(0, n_tr, eff_bs)]

            for idx in batches:
                g_in = g_tr_n[idx]
                if noise_scale > 0.0:
                    g_in = g_in + noise_scale * torch.randn_like(g_in)

                opt.zero_grad(set_to_none=True)
                pred_cu, pred_cvm, pred_cep, pred_th = model(p_tr_n[idx], c_tr_n[idx], g_in)

                eu = (pred_cu - c_tr_disp_t[idx]) * sig_disp_t
                evm = (pred_cvm - c_tr_vm_t[idx]) * sig_vm_t
                eep = (pred_cep - c_tr_ep_t[idx]) * sig_ep_t

                loss_disp = (
                    (eu.pow(2) * time_w).sum(dim=2).mean() * inv_n_nodes
                    + 0.35
                    * (F.smooth_l1_loss(eu, torch.zeros_like(eu), beta=0.05, reduction="none") * time_w)
                    .sum(dim=2)
                    .mean()
                    * inv_n_nodes
                )
                loss_vm = (
                    (evm.pow(2) * time_w).sum(dim=2).mean() * inv_n_nodes
                    + 0.35
                    * (F.smooth_l1_loss(evm, torch.zeros_like(evm), beta=0.05, reduction="none") * time_w)
                    .sum(dim=2)
                    .mean()
                    * inv_n_nodes
                )
                loss_ep = (eep.pow(2) * time_w).sum(dim=2).mean() * inv_n_nodes

                loss_th_val = F.smooth_l1_loss(pred_th, yth_tr[idx], beta=0.04) + 0.75 * F.mse_loss(
                    pred_th, yth_tr[idx]
                )
                d_pred_th = pred_th[:, 1:, :] - pred_th[:, :-1, :]
                loss_th_slope = F.mse_loss(d_pred_th, d_true_th[idx])
                loss_th_impulse = F.mse_loss(pred_th[..., 0].mean(dim=1), true_imp[idx])
                loss_e_cons = F.relu(pred_th[..., 1] * 5000.0 - ke0_bound[idx]).mean() / 5000.0

                modal_reg = (
                    pred_cu.pow(2).mean() + pred_cvm.pow(2).mean() + pred_cep.pow(2).mean()
                ) / 3.0

                loss = (
                    22.0 * loss_disp
                    + 8.0 * loss_vm
                    + 2.0 * loss_ep
                    + 4.0 * loss_th_val
                    + 8.0 * loss_th_slope
                    + 2.0 * loss_th_impulse
                    + 2.0 * loss_e_cons
                    + 6e-4 * modal_reg
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                if ep == epochs - 1:
                    last_loss = float(loss.item())
            sched.step()

        model.eval()
        with torch.no_grad():
            tr_cu_list = []
            for s in range(0, n_tr, 64):
                sl = slice(s, s + 64)
                t_cu, _, _, _ = model(p_tr_n[sl], c_tr_n[sl], g_tr_n[sl])
                tr_cu_list.append(t_cu)
            tr_cu_all = torch.cat(tr_cu_list, dim=0)
            tr_disp_rmse = float(
                torch.sqrt(
                    ((tr_cu_all - c_tr_disp_t) * sig_disp_t).pow(2).sum(dim=2).mean() * inv_n_nodes
                ).item()
                * 50.0
            )

            ev_cu, ev_cvm, ev_cep, ev_th = model(p_ev_n, c_ev_n, g_ev_n)
            ev_nodes = model.reconstruct_nodes(
                ev_cu,
                ev_cvm,
                ev_cep,
                mu_disp_t,
                basis_disp_t,
                mu_vm_t,
                basis_vm_t,
                mu_ep_t,
                basis_ep_t,
                clamped_mask_t,
            )
            ens_node.append(ev_nodes.cpu().numpy())
            ens_th.append(ev_th.cpu().numpy())
        models.append(model)
        print(
            f"  [{tag}] Seed {seed:4d} ({device.type}) | Loss={last_loss:.5f} | "
            f"Train3DRMSE={tr_disp_rmse:.2f} mm | Time={time.time() - t0:.1f}s",
            flush=True,
        )

    ens_node_arr = np.stack(ens_node, axis=0)
    ens_th_arr = np.stack(ens_th, axis=0)
    mean_node = ens_node_arr.mean(axis=0)
    std_disp_mm = (ens_node_arr[..., :3] * 50.0).std(axis=0)
    mean_th = ens_th_arr.mean(axis=0)

    pred_trajs: list[CrashTrajectory] = []
    unc_map: dict[str, float] = {}
    for i, ref in enumerate(eval_batch):
        nodal_disp = mean_node[i, :, :, :3] * 50.0
        nodal_vm = np.maximum(0.0, mean_node[i, :, :, 3] * 400.0)
        nodal_eps = np.maximum(0.0, mean_node[i, :, :, 4] / 5.0)
        nodal_disp[:, mesh.clamped_node_ids, :] = 0.0
        nodal_disp[0, :, :] = 0.0

        unc_map[ref.params.run_id] = float(np.sqrt(np.mean(std_disp_mm[i] ** 2)))
        f_pred = np.maximum(0.0, mean_th[i, :, 0] * 100.0)
        ie_pred = np.maximum(0.0, mean_th[i, :, 1] * 5000.0)
        ke0 = float(ref.kinetic_energy_j[0])

        pred_trajs.append(
            CrashTrajectory(
                params=ref.params,
                time_anim_ms=ref.time_anim_ms.copy(),
                disp_mm=nodal_disp.astype(np.float64),
                von_mises_mpa=nodal_vm.astype(np.float64),
                plastic_strain=nodal_eps.astype(np.float64),
                connector_failed=np.zeros_like(ref.connector_failed),
                time_th_ms=t_grid.copy(),
                rwall_force_kn=f_pred.astype(np.float64),
                internal_energy_j=ie_pred.astype(np.float64),
                kinetic_energy_j=np.maximum(0.0, ke0 - ie_pred).astype(np.float64),
                hourglass_energy_j=np.zeros_like(ie_pred, dtype=np.float64),
                contact_energy_j=np.zeros_like(ie_pred, dtype=np.float64),
            )
        )

    scorer_bundle = {
        "models": models,
        "device": device,
        "g_m": g_m,
        "g_s": g_s,
        "p_m": p_m,
        "p_s": p_s,
        "c_m": c_m,
        "c_s": c_s,
        "conn_base": conn_base,
        "sig_disp_t": sig_disp_t,
        "inv_n_nodes": inv_n_nodes,
        "box_len": box_len,
        "box_w": box_w,
        "directional_conditioning": directional_conditioning,
    }
    return pred_trajs, unc_map, scorer_bundle


def _select_bifurcation_candidates(
    cfg: DoEConfig,
    tok: TokenizedAssembly,
    scorer: dict[str, Any],
    existing_params: list[SimulationParameters],
    n_active: int,
    n_sobol_mix: int,
    start_run_idx: int,
    pool_seed: int,
    pool_size: int = 2048,
) -> list[SimulationParameters]:
    """Select high-epistemic-uncertainty bifurcation candidates with 12D diversity spacing."""
    lows = np.array([getattr(cfg.id_bounds, f)[0] for f in PARAM_FIELDS], dtype=np.float64)
    highs = np.array([getattr(cfg.id_bounds, f)[1] for f in PARAM_FIELDS], dtype=np.float64)
    span = np.where(highs - lows > 1e-9, highs - lows, 1.0)

    def _to_unit(p: SimulationParameters) -> np.ndarray:
        vals = np.array([float(getattr(p, f)) for f in PARAM_FIELDS], dtype=np.float64)
        return (vals - lows) / span

    existing_u = np.array([_to_unit(p) for p in existing_params], dtype=np.float64)

    # Generate dense Sobol candidate pool strictly inside id_bounds
    power = max(1, math.ceil(math.log2(max(2, pool_size))))
    unit_pool = qmc.Sobol(d=len(PARAM_FIELDS), scramble=True, seed=pool_seed).random_base2(m=power)[
        :pool_size
    ]
    scaled_pool = _scale_samples(unit_pool, cfg.id_bounds)
    cand_params = [
        SimulationParameters(
            run_id=f"cand_{i:04d}",
            split="train_id",
            regime="id",
            **{f: round(float(row[j]), 4) for j, f in enumerate(PARAM_FIELDS)},
        )
        for i, row in enumerate(scaled_pool)
    ]

    # Score all 2048 candidates using exact Parseval ensemble modal spread (mm) on GPU (<0.3s!)
    device = scorer["device"]
    conn_base = scorer["conn_base"]
    p_list, g_list = [], []
    for cp in cand_params:
        pf, gp = _static_patch_features_for_params(
            tok,
            cp,
            scorer["directional_conditioning"],
            scorer["box_len"],
            scorer["box_w"],
            traj=None,
        )
        p_list.append(pf)
        g_list.append(gp)

    p_all = (torch.tensor(np.stack(p_list), device=device) - scorer["p_m"]) / scorer["p_s"]
    g_all = (torch.tensor(np.array(g_list, dtype=np.float32), device=device) - scorer["g_m"]) / scorer["g_s"]
    c_one = (torch.tensor(conn_base[None, :, :], device=device) - scorer["c_m"]) / scorer["c_s"]

    # Compute exact Parseval 3D displacement disagreement across the 5 ensemble members
    member_preds: list[np.ndarray] = []
    with torch.no_grad():
        for model in scorer["models"]:
            chunks = []
            for s in range(0, len(cand_params), 128):
                sl = slice(s, s + 128)
                bsz = p_all[sl].shape[0]
                cu, _, _, _ = model(p_all[sl], c_one.expand(bsz, -1, -1), g_all[sl])
                # Weighted modal coordinates -> exact Parseval Euclidean norm in mm
                cu_mm = (cu * scorer["sig_disp_t"] * 50.0).cpu().numpy()
                chunks.append(cu_mm)
            member_preds.append(np.concatenate(chunks, axis=0))

    ens_cu = np.stack(member_preds, axis=0)  # (M, pool_size, T, r_disp)
    var_cu = np.var(ens_cu, axis=0)  # (pool_size, T, r_disp)
    # Per-candidate epistemic 3D RMS disagreement (mm)
    unc_scores = np.sqrt(np.mean(np.sum(var_cu, axis=-1), axis=-1) * scorer["inv_n_nodes"])

    # Greedy uncertainty x diversity selection (prevents clustering into 1 corner)
    selected_indices: list[int] = []
    selected_u = existing_u.copy()
    available = np.ones(len(cand_params), dtype=np.bool_)

    # Precompute min distance to existing training points
    min_dists = np.min(
        np.linalg.norm(unit_pool[:, None, :] - selected_u[None, :, :], axis=-1), axis=1
    )

    for _ in range(n_active):
        # Score = epistemic uncertainty * (min distance to existing+selected)^0.35
        acq = np.where(available, unc_scores * (np.maximum(min_dists, 1e-4) ** 0.35), -1.0)
        best_i = int(np.argmax(acq))
        selected_indices.append(best_i)
        available[best_i] = False
        new_d = np.linalg.norm(unit_pool - unit_pool[best_i : best_i + 1], axis=-1)
        min_dists = np.minimum(min_dists, new_d)

    # Optional space-filling Sobol mix to preserve global coverage
    for _ in range(n_sobol_mix):
        acq_sf = np.where(available, min_dists, -1.0)
        best_i = int(np.argmax(acq_sf))
        selected_indices.append(best_i)
        available[best_i] = False
        new_d = np.linalg.norm(unit_pool - unit_pool[best_i : best_i + 1], axis=-1)
        min_dists = np.minimum(min_dists, new_d)

    sel_unc = float(np.mean(unc_scores[selected_indices[:n_active]])) if n_active > 0 else 0.0
    med_unc = float(np.median(unc_scores))
    print(
        f"  Bifurcation Active Selector: picked {n_active} active + {n_sobol_mix} space-filling runs | "
        f"Selected mean Unc={sel_unc:.2f} mm vs pool median={med_unc:.2f} mm ({sel_unc / max(med_unc, 1e-6):.2f}x)",
        flush=True,
    )

    final_params: list[SimulationParameters] = []
    for offset, idx in enumerate(selected_indices):
        src = cand_params[idx]
        data = src.model_dump()
        data["run_id"] = f"run_{start_run_idx + offset:04d}_train_id"
        final_params.append(SimulationParameters.model_validate(data))
    return final_params


def _generate_sobol_batch(
    cfg: DoEConfig, n_runs: int, start_run_idx: int, seed: int
) -> list[SimulationParameters]:
    power = max(1, math.ceil(math.log2(max(2, n_runs))))
    unit_pts = qmc.Sobol(d=len(PARAM_FIELDS), scramble=True, seed=seed).random_base2(m=power)[:n_runs]
    scaled = _scale_samples(unit_pts, cfg.id_bounds)
    return [
        SimulationParameters(
            run_id=f"run_{start_run_idx + i:04d}_train_id",
            split="train_id",
            regime="id",
            **{f: round(float(row[j]), 4) for j, f in enumerate(PARAM_FIELDS)},
        )
        for i, row in enumerate(scaled)
    ]


def _ensure_opencourant_binaries(oc_root: Path) -> dict[str, Path]:
    """Download OpenCourant Linux64 release binaries if not already cached locally."""
    def _find_bins() -> dict[str, Path] | None:
        if not oc_root.exists():
            return None
        starters = sorted(oc_root.rglob("starter_linux64*"))
        engines = sorted(p for p in oc_root.rglob("engine_linux64*") if "mpi" not in p.name.lower())
        a2v = sorted(oc_root.rglob("anim_to_vtk*linux*"))
        t2c = sorted(oc_root.rglob("th_to_csv*linux*"))
        if starters and engines and a2v and t2c:
            bins = {"starter": starters[0], "engine": engines[0], "anim2vtk": a2v[0], "th2csv": t2c[0]}
            for p in bins.values():
                p.chmod(0o755)
            return bins
        return None

    existing = _find_bins()
    if existing is not None:
        return existing

    oc_root.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "cfk-colab"}
    tok_gh = os.environ.get("GITHUB_TOKEN", "").strip()
    if tok_gh:
        headers["Authorization"] = f"Bearer {tok_gh}"
    req = urllib.request.Request(
        "https://api.github.com/repos/OpenCourant/OpenCourant/releases?per_page=3", headers=headers
    )
    rels = json.loads(urllib.request.urlopen(req).read().decode())
    urls = [
        a["browser_download_url"]
        for r in rels
        for a in r.get("assets", [])
        if a["name"].lower() == "opencourant_linux64.zip"
    ]
    if not urls:
        raise RuntimeError("Could not locate OpenCourant_linux64.zip in OpenCourant releases")
    zp = oc_root / "OpenCourant_linux64.zip"
    print(f"Downloading OpenCourant Linux64 binaries from {urls[0]}...", flush=True)
    subprocess.run(["curl", "-sSL", "--retry", "3", urls[0], "-o", str(zp)], check=True)
    with zipfile.ZipFile(zp) as zf:
        zf.extractall(oc_root)
    zp.unlink()
    bins = _find_bins()
    if bins is None:
        raise RuntimeError(f"OpenCourant binaries not found after extracting into {oc_root}")
    return bins


def _solve_and_ingest_batch(
    mesh: AssemblyMesh,
    cfg: DoEConfig,
    params_list: list[SimulationParameters],
    work_dir: Path,
    oc_root: Path,
    workers: int,
    threads: int,
    dry_run: bool = False,
    batch_label: str = "Batch",
) -> list[CrashTrajectory]:
    """Generate decks, solve in parallel via OpenCourant (resumable), run QA, and ingest."""
    runs_root = work_dir / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)

    if dry_run:
        return [simulate_physics_trajectory(mesh, p, cfg) for p in params_list]

    bins = _ensure_opencourant_binaries(oc_root)
    oc_base = bins["starter"].parent.parent
    env = os.environ.copy()
    env["OPENRADIOSS_PATH"] = str(oc_base)
    env["RAD_CFG_PATH"] = str(oc_base / "hm_cfg_files")
    ext_lib = f"{oc_base}/extlib/hm_reader/linux64:{oc_base}/extlib/h3d/lib/linux64"
    env["LD_LIBRARY_PATH"] = f"{ext_lib}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = str(threads)

    t_start = time.time()
    completed = 0
    total = len(params_list)

    def _run_one(p: SimulationParameters) -> CrashTrajectory | None:
        nonlocal completed
        rd = runs_root / p.run_id
        eng_log = rd / "engine.log"
        already_done = (
            eng_log.exists()
            and "NORMAL TERMINATION" in eng_log.read_text(errors="ignore").upper()
            and len(list(rd.glob("crashboxA0*.vtk"))) >= 10
            and len(list(rd.glob("crashboxT01*.csv"))) >= 1
        )
        t0 = time.time()
        if not already_done:
            if rd.exists():
                shutil.rmtree(rd)
            write_radioss_deck(mesh=mesh, params=p, doe_cfg=cfg, run_dir=rd)
            s_res = subprocess.run(
                [str(bins["starter"]), "-i", "crashbox_0000.rad", "-np", "1"],
                cwd=rd,
                env=env,
                capture_output=True,
                text=True,
            )
            (rd / "starter.log").write_text(s_res.stdout + s_res.stderr, encoding="utf-8")
            if s_res.returncode != 0:
                print(f"  [{batch_label}] Starter failed on {p.run_id}", flush=True)
                return None

            e_res = subprocess.run(
                [str(bins["engine"]), "-i", "crashbox_0001.rad", "-nt", str(threads)],
                cwd=rd,
                env=env,
                capture_output=True,
                text=True,
            )
            eng_log.write_text(e_res.stdout + e_res.stderr, encoding="utf-8")
            if "NORMAL TERMINATION" not in (e_res.stdout + e_res.stderr).upper():
                print(f"  [{batch_label}] Engine abnormal termination on {p.run_id}", flush=True)
                return None

            subprocess.run(
                [str(bins["th2csv"]), "crashboxT01"], cwd=rd, env=env, capture_output=True, check=False
            )
            for af in sorted(rd.glob("crashboxA0*")):
                if af.suffix == ".vtk":
                    continue
                res_v = subprocess.run(
                    [str(bins["anim2vtk"]), af.name], cwd=rd, env=env, capture_output=True, text=True
                )
                if res_v.returncode == 0 and len(res_v.stdout) > 100:
                    (rd / f"{af.name}.vtk").write_text(res_v.stdout, encoding="utf-8")
                # Clean raw binary animation file after VTK conversion to save Colab disk space
                af.unlink(missing_ok=True)

        traj = ingest_opencourant_run(rd, mesh, cfg.geometry, dt_anim_ms=cfg.dt_anim_ms)
        qa = evaluate_run_qa(
            run_id=traj.params.run_id,
            t_end_target_ms=cfg.t_end_ms,
            time_ms=traj.time_th_ms,
            internal_energy_j=traj.internal_energy_j,
            kinetic_energy_j=traj.kinetic_energy_j,
            hourglass_energy_j=traj.hourglass_energy_j,
            contact_energy_j=traj.contact_energy_j,
            normal_termination=traj.normal_termination,
            added_mass_ratio=traj.added_mass_ratio,
        )
        completed += 1
        elapsed = time.time() - t_start
        eta_min = (elapsed / max(completed, 1)) * (total - completed) / 60.0
        status = "QA_OK" if qa.passed else "QA_WARN"
        tag_cache = "cached" if already_done else f"{time.time() - t0:.1f}s"
        if completed % 4 == 0 or completed == total or completed == 1:
            print(
                f"  [{batch_label}] {completed:2d}/{total} ({p.run_id}, {tag_cache}, {status}) | "
                f"elapsed={elapsed / 60.0:.1f}m | ETA={eta_min:.1f}m",
                flush=True,
            )
        return traj

    print(
        f"\n=== [{batch_label}] Solving {total} OpenCourant 5 mm runs ({workers} workers x {threads} threads) ===",
        flush=True,
    )
    trajs_out: list[CrashTrajectory] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for tr in ex.map(_run_one, params_list):
            if tr is not None:
                trajs_out.append(tr)
    print(
        f"  [{batch_label}] Completed {len(trajs_out)}/{total} runs in {(time.time() - t_start) / 60.0:.1f} min.",
        flush=True,
    )
    return trajs_out


def _publish_checkpoint(out_dir: Path, msg: str) -> None:
    """Push compact PNGs/GIFs/JSONs/logs to origin/colab-gpu-results if GITHUB_TOKEN is set."""
    tok_gh = os.environ.get("GITHUB_TOKEN", "").strip()
    if not tok_gh:
        return
    pub = Path("/content/publish_colab_ckpt")
    if pub.exists():
        shutil.rmtree(pub)
    pub.mkdir(parents=True, exist_ok=True)
    for pat in ("*.png", "*.gif", "*.json", "*.log", "report.md"):
        for f in out_dir.glob(pat):
            shutil.copy2(f, pub / f.name)
    try:
        subprocess.run(["git", "init", "-b", "colab-gpu-results"], cwd=pub, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "David Poulard"], cwd=pub, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "david.poulard@gmail.com"], cwd=pub, check=True, capture_output=True)
        subprocess.run(["git", "add", "."], cwd=pub, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", msg], cwd=pub, check=True, capture_output=True)
        subprocess.run(
            [
                "git",
                "push",
                "--force",
                f"https://DavidPoulard:{tok_gh}@github.com/DavidPoulard/crash-foundation-kit.git",
                "HEAD:refs/heads/colab-gpu-results",
            ],
            cwd=pub,
            check=True,
            capture_output=True,
        )
        print(f"  [Checkpoint] Published to origin/colab-gpu-results ({msg})", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"  [Checkpoint] Push skipped/failed ({exc})", flush=True)


def _record_scaling_point(
    n_train: int,
    stage: str,
    results: list[Any],
    summary: dict[str, Any],
    esc_gate_mm: float,
) -> dict[str, Any]:
    id_res = [r for r in results if r.regime == "id"]
    rmses = [float(r.nodal_rmse_mm) for r in id_res]
    vms = [float(r.von_mises_mae_mpa) for r in id_res]
    coras = [float(r.force_cora.overall) for r in id_res]
    f_isos = [float(r.force_iso18571.overall) for r in id_res]
    e_isos = [float(r.energy_iso18571.overall) for r in id_res]
    intrs = [float(r.intrusion_abs_error_mm) for r in id_res]
    uncs = [float(r.epistemic_uncertainty_mm) for r in id_res]
    worst_disp_run = max(id_res, key=lambda r: r.nodal_rmse_mm)
    worst_force_run = min(id_res, key=lambda r: r.force_cora.overall)
    best_force_run = max(id_res, key=lambda r: r.force_cora.overall)

    return {
        "n_train": n_train,
        "stage": stage,
        "escalation_gate_mm": round(esc_gate_mm, 3),
        "id_mean_rmse_mm": round(float(np.mean(rmses)), 3),
        "id_median_rmse_mm": round(float(np.median(rmses)), 3),
        "id_best_rmse_mm": round(float(np.min(rmses)), 3),
        "id_worst_rmse_mm": round(float(np.max(rmses)), 3),
        "id_worst_disp_run_id": worst_disp_run.run_id,
        "id_mean_vm_mae_mpa": round(float(np.mean(vms)), 2),
        "id_best_vm_mae_mpa": round(float(np.min(vms)), 2),
        "id_mean_intrusion_err_mm": round(float(np.mean(intrs)), 3),
        "id_mean_force_iso": round(float(np.mean(f_isos)), 4),
        "id_mean_force_cora": round(float(np.mean(coras)), 4),
        "id_best_force_cora": round(float(best_force_run.force_cora.overall), 4),
        "id_worst_force_cora": round(float(worst_force_run.force_cora.overall), 4),
        "id_worst_force_run_id": worst_force_run.run_id,
        "id_mean_energy_iso": round(float(np.mean(e_isos)), 4),
        "id_mean_unc_mm": round(float(np.mean(uncs)), 3),
        "summary_by_regime": summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Data Scaling Law & Bifurcation Active Learning on Colab")
    parser.add_argument("--base-zarr", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/doe_benchmark_100.yaml"))
    parser.add_argument("--work-dir", type=Path, default=Path("/content/scaling_256"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/colab_out"))
    parser.add_argument("--oc-root", type=Path, default=Path("/content/opencourant"))
    parser.add_argument("--epochs", type=int, default=1200)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-sizes", type=str, default="16,32,64,128,192,256")
    parser.add_argument("--dry-run", action="store_true", help="Use analytical trajectory simulator for fast local smoke test")
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_doe_config(args.config)

    mesh, trajs = load_dataset_zarr(args.base_zarr)
    target_per_patch = 64 if mesh.n_nodes > 2500 else 24
    tok = build_tokenized_assembly(mesh, target_nodes_per_patch=target_per_patch)
    adj = _build_node_adjacency(mesh)

    t_max = min(float(t.time_th_ms[-1]) for t in trajs)
    t_grid = np.linspace(0.0, t_max, 140, dtype=np.float64)
    n_t = min(t.disp_mm.shape[0] for t in trajs)
    _normalize_trajectory_grids(trajs, t_grid, n_t)

    train_pool = [t for t in trajs if t.params.split == "train_id"]
    active_oblique = [t for t in trajs if t.params.regime == "active_oblique"]
    eval_ref = [
        t
        for t in trajs
        if t.params.split == "test_id"
        or (t.params.split == "ood" and t.params.regime != "active_oblique")
    ]
    ref_map = {t.params.run_id: t for t in eval_ref}

    cpu_cnt = os.cpu_count() or 4
    eff_workers = max(1, min(args.workers, max(1, cpu_cnt // max(1, args.threads))))
    target_ns = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    seeds_v1 = (11, 29, 47, 71, 97)
    seeds_v2 = (101, 131, 157, 193, 223)

    print(
        f"Scaling Law Pipeline | Mesh={mesh.n_nodes} nodes -> {tok.partition.n_patches} patches | "
        f"Base train={len(train_pool)} | Held-out eval={len(eval_ref)} | Target N={target_ns} | "
        f"OpenCourant={eff_workers}w x {args.threads}t (CPU={cpu_cnt})",
        flush=True,
    )

    history: list[dict[str, Any]] = []
    last_scorer: dict[str, Any] | None = None
    last_pred_v1: list[CrashTrajectory] = []
    last_results_v1: list[Any] = []
    last_summary_v1: dict[str, Any] = {}
    last_esc_gate_v1 = 2.0
    next_run_idx = len(trajs)

    for target_n in target_ns:
        stage = "sobol"
        if target_n > len(train_pool):
            n_need = target_n - len(train_pool)
            if (target_n <= 128 and not args.dry_run) or last_scorer is None:
                stage = "sobol"
                new_params = _generate_sobol_batch(
                    cfg, n_need, start_run_idx=next_run_idx, seed=100 + target_n
                )
            else:
                stage = "active_bifurcation"
                # 75% highest-uncertainty bifurcation candidates + 25% space-filling Sobol
                n_act = max(1, round(n_need * 0.75))
                n_sf = n_need - n_act
                new_params = _select_bifurcation_candidates(
                    cfg=cfg,
                    tok=tok,
                    scorer=last_scorer,
                    existing_params=[t.params for t in train_pool],
                    n_active=n_act,
                    n_sobol_mix=n_sf,
                    start_run_idx=next_run_idx,
                    pool_seed=500 + target_n,
                )
            next_run_idx += len(new_params)
            new_trajs = _solve_and_ingest_batch(
                mesh=mesh,
                cfg=cfg,
                params_list=new_params,
                work_dir=args.work_dir,
                oc_root=args.oc_root,
                workers=eff_workers,
                threads=args.threads,
                dry_run=args.dry_run,
                batch_label=f"N={target_n} ({stage})",
            )
            _normalize_trajectory_grids(new_trajs, t_grid, n_t)
            train_pool.extend(new_trajs)

        cur_train = train_pool[: min(target_n, len(train_pool))]
        n_eff = len(cur_train)
        print(
            f"\n================ TRAINING BATCH N={n_eff} ({stage}, {len(seeds_v1)} seeds x {args.epochs} ep) ================",
            flush=True,
        )
        pred_v1, unc_v1, scorer = _train_ensemble_with_scorer(
            mesh=mesh,
            tok=tok,
            train_batch=cur_train,
            eval_batch=eval_ref,
            t_grid=t_grid,
            adj=adj,
            seeds=seeds_v1,
            directional_conditioning=False,
            epochs=args.epochs,
            tag=f"N{n_eff}",
        )
        id_uncs = [unc_v1[t.params.run_id] for t in eval_ref if t.params.split == "test_id"]
        esc_gate = max(0.5, float(np.percentile(id_uncs, 95)) * 1.2) if id_uncs else 2.0
        results_v1 = evaluate_predictions(mesh, eval_ref, pred_v1, unc_v1, esc_gate)
        summary_v1 = summarize_by_regime(results_v1)

        pt = _record_scaling_point(n_eff, stage, results_v1, summary_v1, esc_gate)
        history.append(pt)
        last_scorer = scorer
        last_pred_v1 = pred_v1
        last_results_v1 = results_v1
        last_summary_v1 = summary_v1
        last_esc_gate_v1 = esc_gate

        print(
            f"  >>> [N={n_eff:3d} | {stage:18s}] ID Mean RMSE={pt['id_mean_rmse_mm']:.2f} mm "
            f"(Med={pt['id_median_rmse_mm']:.2f}, Best={pt['id_best_rmse_mm']:.2f}, Worst={pt['id_worst_rmse_mm']:.2f}) | "
            f"vM={pt['id_mean_vm_mae_mpa']:.1f} MPa | CORA={pt['id_mean_force_cora']:.3f} (Worst={pt['id_worst_force_cora']:.3f}) | "
            f"EnergyISO={pt['id_mean_energy_iso']:.3f} | Unc={pt['id_mean_unc_mm']:.2f} mm",
            flush=True,
        )

        # Save incremental scaling artifacts & publish checkpoint after every batch >= 64
        (args.out_dir / "scaling_law_metrics.json").write_text(
            json.dumps({"history": history}, indent=2) + "\n", encoding="utf-8"
        )
        plot_scaling_law(history, args.out_dir / "scaling_law_curve.png")
        id_res = [r for r in results_v1 if r.regime == "id"]
        pred_map = {p.params.run_id: p for p in pred_v1}
        plot_force_best_worst(ref_map, pred_map, id_res, args.out_dir / "force_best_worst.png")

        if n_eff >= 64 and not args.dry_run:
            _publish_checkpoint(args.out_dir, f"colab: scaling checkpoint N={n_eff} ({stage})")

    # Final V2 Angle-Conditioned Active Learning (full train_pool + 8 active_oblique)
    summary_v2: dict[str, Any] = {}
    oblique_compare: dict[str, Any] = {}
    pred_v2_map: dict[str, CrashTrajectory] = {}
    if active_oblique:
        train_v2 = train_pool + active_oblique
        print(
            f"\n================ FINAL V2 ANGLE-CONDITIONED ENSEMBLE (N={len(train_v2)} runs) ================",
            flush=True,
        )
        pred_v2, unc_v2, _ = _train_ensemble_with_scorer(
            mesh=mesh,
            tok=tok,
            train_batch=train_v2,
            eval_batch=eval_ref,
            t_grid=t_grid,
            adj=adj,
            seeds=seeds_v2,
            directional_conditioning=True,
            epochs=args.epochs,
            tag=f"V2_N{len(train_v2)}",
        )
        id_uncs_v2 = [unc_v2[t.params.run_id] for t in eval_ref if t.params.split == "test_id"]
        esc_gate_v2 = max(0.5, float(np.percentile(id_uncs_v2, 95)) * 1.2) if id_uncs_v2 else 2.0
        results_v2 = evaluate_predictions(mesh, eval_ref, pred_v2, unc_v2, esc_gate_v2)
        summary_v2 = summarize_by_regime(results_v2)
        pred_v2_map = {p.params.run_id: p for p in pred_v2}

        r1_obs = [r for r in last_results_v1 if r.regime == "ood_oblique_buckling"]
        r2_obs = [r for r in results_v2 if r.regime == "ood_oblique_buckling"]
        if r1_obs and r2_obs:
            oblique_compare = {
                "n_held_out_oblique": len(r1_obs),
                "v1_frontal_only": {
                    "mean_nodal_rmse_mm": round(float(np.mean([r.nodal_rmse_mm for r in r1_obs])), 3),
                    "mean_von_mises_mae_mpa": round(float(np.mean([r.von_mises_mae_mpa for r in r1_obs])), 2),
                    "mean_force_iso18571": round(float(np.mean([r.force_iso18571.overall for r in r1_obs])), 4),
                    "mean_force_cora": round(float(np.mean([r.force_cora.overall for r in r1_obs])), 4),
                    "mean_energy_iso18571": round(float(np.mean([r.energy_iso18571.overall for r in r1_obs])), 4),
                },
                "v2_angle_conditioned": {
                    "mean_nodal_rmse_mm": round(float(np.mean([r.nodal_rmse_mm for r in r2_obs])), 3),
                    "mean_von_mises_mae_mpa": round(float(np.mean([r.von_mises_mae_mpa for r in r2_obs])), 2),
                    "mean_force_iso18571": round(float(np.mean([r.force_iso18571.overall for r in r2_obs])), 4),
                    "mean_force_cora": round(float(np.mean([r.force_cora.overall for r in r2_obs])), 4),
                    "mean_energy_iso18571": round(float(np.mean([r.energy_iso18571.overall for r in r2_obs])), 4),
                },
            }
        (args.out_dir / "eval_metrics_v2.json").write_text(
            json.dumps(
                {"summary_by_regime": summary_v2, "runs": [r.model_dump() for r in results_v2]},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    # Generate full final evaluation report & PyVista 3D renders at max N
    generate_evaluation_report(
        mesh=mesh,
        tokenized=tok,
        ref_trajectories=eval_ref,
        pred_trajectories=last_pred_v1,
        results=last_results_v1,
        summary=last_summary_v1,
        output_dir=args.out_dir,
        escalation_gate_mm=last_esc_gate_v1,
    )
    id_res_final = [r for r in last_results_v1 if r.regime == "id"]
    pred_v1_map = {p.params.run_id: p for p in last_pred_v1}
    plot_force_best_worst(ref_map, pred_v1_map, id_res_final, args.out_dir / "force_best_worst.png")

    try:
        from cfk.viz.pyvista_d3plot import (
            render_fea_vs_surrogate_gif,
            render_oblique_v1_vs_v2_gif,
            render_von_mises_fea_vs_surrogate_vtk,
        )

        id_sorted = sorted(id_res_final, key=lambda r: r.nodal_rmse_mm)
        rep_id = id_sorted[len(id_sorted) // 2]
        ood_obs = [r for r in last_results_v1 if r.regime == "ood_oblique_buckling"]
        render_von_mises_fea_vs_surrogate_vtk(
            mesh,
            ref_map[rep_id.run_id],
            pred_v1_map[rep_id.run_id],
            args.out_dir / "von_mises_fea_vs_surrogate.png",
        )
        ood_rep = ood_obs[0] if ood_obs else last_results_v1[-1]
        render_fea_vs_surrogate_gif(
            mesh,
            id_pair=(ref_map[rep_id.run_id], pred_v1_map[rep_id.run_id]),
            ood_pair=(ref_map[ood_rep.run_id], pred_v1_map[ood_rep.run_id]),
            out_gif_path=args.out_dir / "fea_vs_surrogate_3d.gif",
        )
        if ood_obs and ood_obs[0].run_id in pred_v2_map:
            render_oblique_v1_vs_v2_gif(
                mesh,
                ref_map[ood_obs[0].run_id],
                pred_v1_map[ood_obs[0].run_id],
                pred_v2_map[ood_obs[0].run_id],
                args.out_dir / "oblique_v1_vs_v2_active_learning.gif",
            )
    except Exception as exc:  # noqa: BLE001
        print(f"Skipping PyVista 3D renders ({exc})", flush=True)

    (args.out_dir / "benchmark_metadata.json").write_text(
        json.dumps(
            {
                "model": "ArmadilloContinuousSpectralTransformer + 6 buckling invariants + Fourier params (Scaling N=16..256)",
                "mesh_nodes": mesh.n_nodes,
                "mesh_quads": mesh.n_elements,
                "n_patches": tok.partition.n_patches,
                "n_train_final_v1": len(train_pool),
                "n_active_oblique": len(active_oblique),
                "n_eval": len(eval_ref),
                "epochs": args.epochs,
                "scaling_history": history,
                "v1_calibrated_escalation_gate_mm": round(last_esc_gate_v1, 3),
                "v1_summary_by_regime": last_summary_v1,
                "v2_angle_conditioned_summary": summary_v2,
                "oblique_active_learning_comparison": oblique_compare,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if not args.dry_run:
        _publish_checkpoint(args.out_dir, f"colab: final scaling law N={len(train_pool)} + V2 oblique")
    print(f"\nScaling Law campaign complete! All outputs saved to {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
