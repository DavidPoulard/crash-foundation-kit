"""Export trained V3 ArmadilloContinuousSpectralTransformer + FP16 basis + mesh for WebGL/ONNX UI.

Produces a compact self-contained browser inference bundle in `out_dir`:
  - `surrogate_v2.onnx`: 3-seed V3 multi-regime angle-conditioned ensemble (kept as `surrogate_v2.onnx`
    for studio path compatibility) wrapped with input normalization, analytical crashworthiness
    invariants, directional patch features, and live Parseval epistemic uncertainty output.
  - `basis_fp16.bin`: compact Float16 whole-mesh continuous POD basis (r_u=48, r_vm=32, r_ep=16)
    for instant (<10 ms) typed-array reconstruction of all 4,444 5 mm structural nodes in JS.
  - `mesh_and_presets.json`: undeformed 5 mm assembly mesh (4,444 nodes, 4,184 quads, 70 geodesic
    patches, 36 explicit connectors) + 5 held-out OpenCourant FEA reference trajectories for
    real FEA-vs-AI Split-View overlay in the Three.js studio.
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
import torch.nn as nn
import torch.nn.functional as F

from cfk.doe.sampler import PARAM_FIELDS, load_doe_config
from cfk.eval.ood import evaluate_predictions, intact_node_mask
from cfk.io.radioss_ingest import ingest_opencourant_run
from cfk.io.radioss_reader import CrashTrajectory
from cfk.io.zarr_store import load_dataset_zarr
from cfk.mesh.crashbox_assembly import AssemblyMesh
from cfk.surrogate.model import build_armadillo_continuous_spectral_transformer
from cfk.tokenize.connector_graph import (
    CONNECTOR_TYPE_TO_ID,
    TokenizedAssembly,
    build_tokenized_assembly,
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
    r_disp: int = 48,
    r_vm: int = 32,
    r_ep: int = 16,
) -> dict[str, np.ndarray]:
    patch_ids = tok.partition.node_patch_ids
    patch_node_lists = [np.where(patch_ids == p)[0] for p in range(tok.partition.n_patches)]
    adj = _build_node_adjacency(mesh)
    n_tr = len(train_batch)
    n_t = train_batch[0].disp_mm.shape[0]
    n_nodes = mesh.n_nodes
    n_snap = n_tr * n_t

    disp_clean = np.empty((n_tr, n_t, n_nodes, 3), dtype=np.float32)
    vm_clean = np.empty((n_tr, n_t, n_nodes), dtype=np.float32)
    ep_clean = np.empty((n_tr, n_t, n_nodes), dtype=np.float32)

    for b, traj in enumerate(train_batch):
        mask = intact_node_mask(mesh, traj)
        d = (traj.disp_mm / 50.0).astype(np.float32).copy()
        v = (traj.von_mises_mpa / 400.0).astype(np.float32).copy()
        e = (traj.plastic_strain * 5.0).astype(np.float32).copy()
        if not np.all(mask):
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

    # Displacement basis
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

    # von Mises basis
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


def _build_static_features_torch(
    params_raw: torch.Tensor,  # (B, 13) matching PARAM_FIELDS
    patch_centroids: torch.Tensor,  # (P, 3)
    patch_part_ids: torch.Tensor,  # (P,)
    patch_node_counts: torch.Tensor,  # (P,)
    box_len: float,
    box_w: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable/ONNX-traceable builder of V2 patch_static (B, P, 16) and global_params (B, 23)."""
    bsz = params_raw.shape[0]
    n_p = patch_centroids.shape[0]

    t_box = params_raw[:, 0:1].clamp(min=0.1)
    t_beam = params_raw[:, 1:2]
    sigma_y = params_raw[:, 2:3].clamp(min=1.0)
    e_h = params_raw[:, 3:4]
    thin = params_raw[:, 7:8]
    tt_grad = params_raw[:, 8:9]
    vel = params_raw[:, 10:11]
    angle_deg = params_raw[:, 11:12]
    mass = params_raw[:, 12:13]

    # 6 analytical crashworthiness invariants (exact match with crashworthiness_physics_invariants)
    ke0_j = 0.5 * mass * (vel * vel)
    ke0_kj = ke0_j * 1e-3
    slenderness = 70.0 / t_box
    m_p = sigma_y * (t_box * t_box) * 0.25
    f_mean_aj_kn = (13.056 * m_p * torch.pow(70.0 / t_box, 1.0 / 3.0)) * 1e-3
    crush_ratio = ke0_j / (f_mean_aj_kn * box_len).clamp(min=1.0)
    hardening_ratio = e_h / sigma_y

    # Directional conditioning for oblique impacts
    rad = angle_deg * (math.pi / 180.0)
    sin_a = torch.sin(rad)
    cos_a = torch.cos(rad)
    vx = -vel * cos_a
    vy = vel * sin_a

    global_params = torch.cat(
        [
            params_raw,
            ke0_kj,
            slenderness,
            m_p,
            f_mean_aj_kn,
            crush_ratio,
            hardening_ratio,
            vx,
            vy,
            sin_a,
            cos_a,
        ],
        dim=-1,
    )  # (B, 23)

    # Static per-patch features (B, P, 16)
    is_box = ((patch_part_ids == 1) | (patch_part_ids == 2)).float().view(1, n_p)
    is_beam = (patch_part_ids == 3).float().view(1, n_p)
    is_plate = (patch_part_ids == 4).float().view(1, n_p)
    t_nom = is_box * t_box + is_beam * t_beam + is_plate * 4.0  # (B, P)
    t0_mean = t_nom * (1.0 - 0.5 * thin)
    t0_min = t_nom * (1.0 - thin)
    sy_p = sigma_y.expand(bsz, n_p)
    epsp0 = (thin * 0.5).expand(bsz, n_p)
    d0 = torch.zeros(bsz, n_p, device=params_raw.device, dtype=params_raw.dtype)
    mart = tt_grad.expand(bsz, n_p)
    ncnt = patch_node_counts.view(1, n_p).expand(bsz, n_p)
    clamped_f = is_plate.expand(bsz, n_p)
    pid_f = patch_part_ids.float().view(1, n_p).expand(bsz, n_p)
    c_xyz = patch_centroids.view(1, n_p, 3).expand(bsz, n_p, 3)

    lever = ((box_len - patch_centroids[:, 0]) / max(box_len, 1.0)).view(1, n_p) * sin_a
    y_asym = (patch_centroids[:, 1] / max(box_w, 1.0)).view(1, n_p) * sin_a
    vx_p = vx.expand(bsz, n_p)
    vy_p = vy.expand(bsz, n_p)

    patch_static = torch.cat(
        [
            c_xyz,
            pid_f.unsqueeze(-1),
            t0_mean.unsqueeze(-1),
            t0_min.unsqueeze(-1),
            sy_p.unsqueeze(-1),
            epsp0.unsqueeze(-1),
            d0.unsqueeze(-1),
            mart.unsqueeze(-1),
            ncnt.unsqueeze(-1),
            clamped_f.unsqueeze(-1),
            vx_p.unsqueeze(-1),
            vy_p.unsqueeze(-1),
            lever.unsqueeze(-1),
            y_asym.unsqueeze(-1),
        ],
        dim=-1,
    )  # (B, P, 16)
    return patch_static, global_params


class WebCrashSurrogateEnsemble(nn.Module):
    """ONNX-exportable 3-seed V2 Ensemble taking raw (B, 13) slider values directly."""

    def __init__(
        self,
        models: list[nn.Module],
        patch_centroids: torch.Tensor,
        patch_part_ids: torch.Tensor,
        patch_node_counts: torch.Tensor,
        conn_norm: torch.Tensor,
        g_m: torch.Tensor,
        g_s: torch.Tensor,
        p_m: torch.Tensor,
        p_s: torch.Tensor,
        sig_disp: torch.Tensor,
        inv_n_nodes: float,
        box_len: float,
        box_w: float,
    ) -> None:
        super().__init__()
        self.models = nn.ModuleList(models)
        self.register_buffer("patch_centroids", patch_centroids)
        self.register_buffer("patch_part_ids", patch_part_ids)
        self.register_buffer("patch_node_counts", patch_node_counts)
        self.register_buffer("conn_norm", conn_norm)
        self.register_buffer("g_m", g_m)
        self.register_buffer("g_s", g_s)
        self.register_buffer("p_m", p_m)
        self.register_buffer("p_s", p_s)
        self.register_buffer("sig_disp", sig_disp)
        self.inv_n_nodes = inv_n_nodes
        self.box_len = box_len
        self.box_w = box_w

    def forward(
        self, params_raw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        p_st, g_raw = _build_static_features_torch(
            params_raw,
            self.patch_centroids,
            self.patch_part_ids,
            self.patch_node_counts,
            self.box_len,
            self.box_w,
        )
        p_n = (p_st - self.p_m) / self.p_s
        g_n = (g_raw - self.g_m) / self.g_s
        c_n = self.conn_norm.expand(params_raw.shape[0], -1, -1)

        cu_list, cvm_list, cep_list, th_list = [], [], [], []
        for m in self.models:
            cu, cvm, cep, th = m(p_n, c_n, g_n)
            cu_list.append(cu)
            cvm_list.append(cvm)
            cep_list.append(cep)
            th_list.append(th)

        cu_stack = torch.stack(cu_list, dim=0)  # (M, B, T, r_u)
        cvm_stack = torch.stack(cvm_list, dim=0)
        cep_stack = torch.stack(cep_list, dim=0)
        th_stack = torch.stack(th_list, dim=0)

        cu_mean = cu_stack.mean(dim=0)
        cvm_mean = cvm_stack.mean(dim=0)
        cep_mean = cep_stack.mean(dim=0)
        th_mean = th_stack.mean(dim=0)

        # Convert Force (kN) and Internal Energy (J) to physical units directly in ONNX
        force_kn = F.relu(th_mean[..., 0] * 100.0)
        energy_j = F.relu(th_mean[..., 1] * 5000.0)
        th_phys = torch.stack([force_kn, energy_j], dim=-1)

        # Exact Parseval 3D epistemic displacement spread (mm) across ensemble members
        diff_mm = (cu_stack - cu_mean.unsqueeze(0)) * self.sig_disp.unsqueeze(0) * 50.0
        var_mm2 = (diff_mm * diff_mm).mean(dim=0)  # (B, T, r_u)
        unc_mm = torch.sqrt((var_mm2.sum(dim=-1).mean(dim=-1) * self.inv_n_nodes).clamp(min=1e-8))
        return cu_mean, cvm_mean, cep_mean, th_phys, unc_mm


def main() -> int:
    parser = argparse.ArgumentParser(description="Export trained V3 ONNX + FP16 basis + mesh for WebGL UI")
    parser.add_argument("--base-zarr", type=Path, required=True)
    parser.add_argument("--extra-runs-dir", type=Path, default=None, help="Optional /content/scaling_256/runs dir")
    parser.add_argument("--config", type=Path, default=Path("configs/doe_benchmark_100.yaml"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1200)
    parser.add_argument("--r-disp", type=int, default=80)
    parser.add_argument("--r-vm", type=int, default=48)
    parser.add_argument("--r-ep", type=int, default=24)
    parser.add_argument("--d-model", type=int, default=160)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_doe_config(args.config)
    mesh, base_trajs = load_dataset_zarr(args.base_zarr)
    target_per_patch = 64 if mesh.n_nodes > 2500 else 24
    tok = build_tokenized_assembly(mesh, target_nodes_per_patch=target_per_patch)

    # Optionally load extra scaling/ROI runs if present on Colab disk
    extra_trajs: list[CrashTrajectory] = []
    if args.extra_runs_dir is not None and args.extra_runs_dir.exists():
        run_dirs = sorted(
            p for p in args.extra_runs_dir.iterdir()
            if p.is_dir() and (p.name.startswith("run_") or p.name.startswith("roi"))
        )
        print(f"Found {len(run_dirs)} extra OpenCourant runs in {args.extra_runs_dir} — ingesting...", flush=True)
        for rd in run_dirs:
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

    train_v2 = [t for t in all_trajs if t.params.split == "train_id" or t.params.regime == "active_oblique"]
    eval_ref = [
        t
        for t in base_trajs
        if t.params.split == "test_id"
        or (t.params.split == "ood" and t.params.regime != "active_oblique")
    ]
    print(f"Training Web V3 Ensemble on N={len(train_v2)} runs (eval={len(eval_ref)})...", flush=True)

    r_disp, r_vm, r_ep = args.r_disp, args.r_vm, args.r_ep
    basis = _fit_basis(mesh, tok, train_v2, r_disp=r_disp, r_vm=r_vm, r_ep=r_ep)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    box_len = float(np.max(mesh.nodes[:, 0]) - np.min(mesh.nodes[:, 0]))
    box_w = max(1.0, float(np.max(mesh.nodes[:, 1]) - np.min(mesh.nodes[:, 1])))
    patch_centroids_t = torch.tensor(tok.partition.patch_centroids, dtype=torch.float32, device=device)
    patch_part_ids_t = torch.tensor(tok.partition.patch_part_ids, dtype=torch.long, device=device)
    patch_node_counts_t = torch.tensor(tok.partition.patch_node_counts, dtype=torch.float32, device=device)
    conn_base = np.array(
        [
            [*c.midpoint_mm, c.length_mm, float(CONNECTOR_TYPE_TO_ID[c.connector_type]), float(c.part_i)]
            for c in tok.connector_tokens
        ],
        dtype=np.float32,
    )

    def _pack_raw(batch: list[CrashTrajectory]):
        raw_p = np.array([[float(getattr(t.params, f)) for f in PARAM_FIELDS] for t in batch], dtype=np.float32)
        yth = np.stack(
            [np.stack([t.rwall_force_kn / 100.0, t.internal_energy_j / 5000.0], axis=-1) for t in batch]
        ).astype(np.float32)
        ke0 = np.array(
            [0.5 * t.params.impactor_mass_kg * (t.params.impact_velocity_ms**2) for t in batch], dtype=np.float32
        )
        return (
            torch.tensor(raw_p, device=device),
            torch.tensor(yth, device=device),
            torch.tensor(ke0, device=device),
        )

    raw_tr, yth_tr, ke0_tr = _pack_raw(train_v2)
    raw_ev, _, _ = _pack_raw(eval_ref)
    p_tr, g_tr = _build_static_features_torch(
        raw_tr, patch_centroids_t, patch_part_ids_t, patch_node_counts_t, box_len, box_w
    )
    p_ev, g_ev = _build_static_features_torch(
        raw_ev, patch_centroids_t, patch_part_ids_t, patch_node_counts_t, box_len, box_w
    )
    c_one = torch.tensor(conn_base[None, :, :], device=device)

    def _safe_std(tensor: torch.Tensor, dim: int | tuple[int, ...]) -> torch.Tensor:
        s = tensor.std(dim=dim, keepdim=True)
        return torch.where(s < 1e-6, torch.ones_like(s), s)

    g_m, g_s = g_tr.mean(0, keepdim=True), _safe_std(g_tr, 0)
    p_m, p_s = p_tr.mean((0, 1), keepdim=True), _safe_std(p_tr, (0, 1))
    c_m, c_s = c_one.mean((0, 1), keepdim=True), _safe_std(c_one, (0, 1))
    c_norm = (c_one - c_m) / c_s

    g_tr_n = (g_tr - g_m) / g_s
    p_tr_n = (p_tr - p_m) / p_s

    sig_disp_t = torch.tensor(basis["sigma_disp"], device=device).view(1, 1, r_disp)
    c_tr_disp_t = torch.tensor(basis["c_tr_disp"], device=device)
    sig_vm_t = torch.tensor(basis["sigma_vm"], device=device).view(1, 1, r_vm)
    c_tr_vm_t = torch.tensor(basis["c_tr_vm"], device=device)
    sig_ep_t = torch.tensor(basis["sigma_ep"], device=device).view(1, 1, r_ep)
    c_tr_ep_t = torch.tensor(basis["c_tr_ep"], device=device)

    # Physical-space auxiliary tensors for direct safety-critical intrusion & peak strain/stress loss
    front_idx = np.where(mesh.node_part_ids == 3)[0]
    mu_front_x = torch.tensor(basis["mu_disp"][front_idx, 0], device=device)  # normalized (/50mm)
    basis_front_x = torch.tensor(basis["basis_disp"][:, front_idx, 0], device=device)  # (r_disp, N_front)
    true_intr_t = torch.stack(
        [
            torch.tensor((-t.disp_mm[:, front_idx, 0].mean(axis=1) / 50.0).astype(np.float32), device=device)
            for t in train_v2
        ]
    )  # (N_tr, T)
    mu_vm_t = torch.tensor(basis["mu_vm"], device=device)  # (N,)
    basis_vm_t = torch.tensor(basis["basis_vm"], device=device)  # (r_vm, N)
    mu_ep_t = torch.tensor(basis["mu_ep"], device=device)  # (N,)
    basis_ep_t = torch.tensor(basis["basis_ep"], device=device)  # (r_ep, N)
    true_vm_p98 = torch.tensor(
        np.array([np.percentile(t.von_mises_mpa / 400.0, 98, axis=1) for t in train_v2], dtype=np.float32),
        device=device,
    )  # (N_tr, T)
    true_ep_p98 = torch.tensor(
        np.array([np.percentile(t.plastic_strain * 5.0, 98, axis=1) for t in train_v2], dtype=np.float32),
        device=device,
    )  # (N_tr, T)

    time_w = torch.linspace(0.8, 1.35, n_t, device=device).view(1, n_t, 1)
    inv_n_nodes = 1.0 / float(mesh.n_nodes)
    ke0_bound = 1.03 * ke0_tr.unsqueeze(-1)
    d_true_th = yth_tr[:, 1:, :] - yth_tr[:, :-1, :]
    true_imp = yth_tr[..., 0].mean(dim=1)

    n_tr = len(train_v2)
    eff_bs = min(n_tr, 64)
    warmup = max(1, min(50, args.epochs // 10))
    seeds = (11, 47, 97)
    trained_models: list[nn.Module] = []

    for seed in seeds:
        t0 = time.time()
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        d_mod = args.d_model
        n_h = 8 if d_mod % 8 == 0 else 4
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
            d_model=d_mod,
            d_temporal=d_mod,
            n_heads=n_h,
            n_layers=4,
            dropout=0.05,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=3e-3)

        def _lr_l(ep: int) -> float:
            if ep < warmup:
                return float(ep + 1) / float(warmup)
            prog = float(ep - warmup) / float(max(1, args.epochs - warmup))
            return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_l)
        model.train()
        last_loss = 0.0
        for ep in range(args.epochs):
            noise_s = 0.012 * max(0.0, 1.0 - ep / max(1.0, 0.75 * args.epochs))
            if eff_bs == n_tr:
                batches = [slice(None)]
            else:
                perm = torch.randperm(n_tr, device=device)
                batches = [perm[s : s + eff_bs] for s in range(0, n_tr, eff_bs)]
            for idx in batches:
                g_in = g_tr_n[idx]
                if noise_s > 0.0:
                    g_in = g_in + noise_s * torch.randn_like(g_in)
                bsz_cur = g_in.shape[0]
                opt.zero_grad(set_to_none=True)
                pred_cu, pred_cvm, pred_cep, pred_th = model(
                    p_tr_n[idx], c_norm.expand(bsz_cur, -1, -1), g_in
                )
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

                # Direct front-bumper axial intrusion loss (time history + peak intrusion)
                pred_front_x = mu_front_x[None, None, :] + torch.einsum("btr,rn->btn", pred_cu, basis_front_x)
                pred_intr = -pred_front_x.mean(dim=-1)
                loss_intr = F.smooth_l1_loss(pred_intr, true_intr_t[idx], beta=0.03) + 1.5 * F.smooth_l1_loss(
                    pred_intr.max(dim=1).values, true_intr_t[idx].max(dim=1).values, beta=0.02
                )

                # Direct top-2% peak von Mises & plastic strain hinge loss (prevents modal peak smoothing)
                pred_vm_nodes = mu_vm_t[None, None, :] + torch.einsum("btr,rn->btn", pred_cvm, basis_vm_t)
                pred_ep_nodes = mu_ep_t[None, None, :] + torch.einsum("btr,rn->btn", pred_cep, basis_ep_t)
                k_top = max(16, mesh.n_nodes // 50)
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
                if ep == args.epochs - 1:
                    last_loss = float(loss.item())
            sched.step()
        model.eval()
        trained_models.append(model)
        print(f"  [WebV3] Seed {seed} | Loss={last_loss:.5f} | Time={time.time() - t0:.1f}s", flush=True)

    # Wrap in single ONNX-exportable module (CPU float32)
    wrapper = WebCrashSurrogateEnsemble(
        models=[m.cpu().eval() for m in trained_models],
        patch_centroids=patch_centroids_t.cpu(),
        patch_part_ids=patch_part_ids_t.cpu(),
        patch_node_counts=patch_node_counts_t.cpu(),
        conn_norm=c_norm.cpu(),
        g_m=g_m.cpu(),
        g_s=g_s.cpu(),
        p_m=p_m.cpu(),
        p_s=p_s.cpu(),
        sig_disp=sig_disp_t.cpu(),
        inv_n_nodes=inv_n_nodes,
        box_len=box_len,
        box_w=box_w,
    ).eval()

    # Quick sanity check on held-out eval split before ONNX export
    mu_disp_mm = basis["mu_disp"] * 50.0  # (N, 3)
    basis_disp_mm = basis["basis_disp"] * 50.0  # (r_u, N, 3)
    mu_vm_mpa = basis["mu_vm"] * 400.0  # (N,)
    basis_vm_mpa = basis["basis_vm"] * 400.0  # (r_vm, N)
    mu_ep_val = basis["mu_ep"] / 5.0  # (N,)
    basis_ep_val = basis["basis_ep"] / 5.0  # (r_ep, N)

    with torch.no_grad():
        cu_ev, cvm_ev, cep_ev, th_ev, unc_ev = wrapper(raw_ev.cpu())
    cu_np, cvm_np, cep_np, th_np, unc_np = (
        cu_ev.numpy(),
        cvm_ev.numpy(),
        cep_ev.numpy(),
        th_ev.numpy(),
        unc_ev.numpy(),
    )

    pred_trajs: list[CrashTrajectory] = []
    unc_map: dict[str, float] = {}
    for i, ref in enumerate(eval_ref):
        disp = mu_disp_mm[None, :, :] + np.einsum("tr,rnc->tnc", cu_np[i], basis_disp_mm)
        disp[0, :, :] = 0.0
        disp[:, mesh.clamped_node_ids, :] = 0.0
        vm = np.maximum(0.0, mu_vm_mpa[None, :] + np.einsum("tr,rn->tn", cvm_np[i], basis_vm_mpa))
        ep = np.maximum(0.0, mu_ep_val[None, :] + np.einsum("tr,rn->tn", cep_np[i], basis_ep_val))
        unc_map[ref.params.run_id] = float(unc_np[i])
        pred_trajs.append(
            CrashTrajectory(
                params=ref.params,
                time_anim_ms=ref.time_anim_ms.copy(),
                disp_mm=disp.astype(np.float64),
                von_mises_mpa=vm.astype(np.float64),
                plastic_strain=ep.astype(np.float64),
                connector_failed=np.zeros_like(ref.connector_failed),
                time_th_ms=t_grid.copy(),
                rwall_force_kn=th_np[i, :, 0].astype(np.float64),
                internal_energy_j=th_np[i, :, 1].astype(np.float64),
                kinetic_energy_j=np.maximum(0.0, float(ref.kinetic_energy_j[0]) - th_np[i, :, 1]),
                hourglass_energy_j=np.zeros(len(t_grid)),
                contact_energy_j=np.zeros(len(t_grid)),
            )
        )

    id_uncs = [unc_map[t.params.run_id] for t in eval_ref if t.params.split == "test_id"]
    esc_gate = max(0.5, float(np.percentile(id_uncs, 95)) * 1.2) if id_uncs else 2.2
    eval_res = evaluate_predictions(mesh, eval_ref, pred_trajs, unc_map, esc_gate)
    id_res = [r for r in eval_res if r.regime == "id"]
    ob_res = [r for r in eval_res if r.regime == "ood_oblique_buckling"]
    print(
        f"Web V3 Verification (N={len(train_v2)}) | ID RMSE={np.mean([r.nodal_rmse_mm for r in id_res]):.2f} mm | "
        f"vM={np.mean([r.von_mises_mae_mpa for r in id_res]):.1f} MPa | "
        f"CORA={np.mean([r.force_cora.overall for r in id_res]):.3f} | "
        f"E_ISO={np.mean([r.energy_iso18571.overall for r in id_res]):.3f} | "
        f"Oblique CORA={np.mean([r.force_cora.overall for r in ob_res]):.3f}",
        flush=True,
    )

    # 1. Export ONNX (opset 17 for universal onnxruntime-web WASM/WebGL compatibility)
    onnx_path = args.out_dir / "surrogate_v2.onnx"
    dummy_in = raw_ev[:1].cpu()
    try:
        torch.onnx.export(
            wrapper,
            (dummy_in,),
            str(onnx_path),
            input_names=["params_raw"],
            output_names=["c_disp", "c_vm", "c_ep", "th_phys", "unc_mm"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    except Exception:  # noqa: BLE001
        torch.onnx.export(
            wrapper,
            (dummy_in,),
            str(onnx_path),
            input_names=["params_raw"],
            output_names=["c_disp", "c_vm", "c_ep", "th_phys", "unc_mm"],
            opset_version=17,
            do_constant_folding=True,
        )
    # Quantize ONNX dynamically to INT8 if onnxruntime available -> shrinks ~12 MB -> ~3.5 MB!
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        q_path = args.out_dir / "surrogate_v2_int8.onnx"
        quantize_dynamic(str(onnx_path), str(q_path), weight_type=QuantType.QUInt8)
        if q_path.exists() and q_path.stat().st_size < onnx_path.stat().st_size:
            onnx_path.unlink()
            q_path.rename(onnx_path)
            print(f"Quantized ONNX to INT8: {onnx_path.stat().st_size / 1e6:.2f} MB", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"Keeping FP32 ONNX ({onnx_path.stat().st_size / 1e6:.2f} MB; quantization skipped: {exc})", flush=True)

    # Verify ONNX round-trip accuracy and latency with onnxruntime
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        t_ort = time.time()
        ort_outs = sess.run(None, {"params_raw": dummy_in.numpy()})
        ort_ms = (time.time() - t_ort) * 1000.0
        force_diff = float(np.max(np.abs(ort_outs[3][0, :, 0] - th_np[0, :, 0])))
        print(f"Verified ONNXRuntime CPU inference: {ort_ms:.1f} ms | max Force diff vs PyTorch = {force_diff:.2f} kN", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"ONNXRuntime verification skipped: {exc}", flush=True)

    # 2. Export Float16 continuous spectral basis binary (~1.7 MB)
    basis_bin = args.out_dir / "basis_fp16.bin"
    arrays_f16 = [
        mu_disp_mm.astype(np.float16).ravel(),
        basis_disp_mm.astype(np.float16).ravel(),
        mu_vm_mpa.astype(np.float16).ravel(),
        basis_vm_mpa.astype(np.float16).ravel(),
        mu_ep_val.astype(np.float16).ravel(),
        basis_ep_val.astype(np.float16).ravel(),
    ]
    with basis_bin.open("wb") as f:
        for arr in arrays_f16:
            f.write(arr.tobytes())
    print(f"Wrote FP16 spectral basis: {basis_bin.stat().st_size / 1e6:.2f} MB", flush=True)

    # 3. Export compact mesh + 5 real OpenCourant FEA reference presets (for Split FEA-vs-AI mode!)
    # Project each FEA preset onto exact int16 quantized displacement (0.1 mm resolution -> ~50 KB/preset!)
    ref_by_id = {t.params.run_id: t for t in eval_ref}
    best_id = max(id_res, key=lambda r: r.force_cora.overall)
    med_id = sorted(id_res, key=lambda r: r.nodal_rmse_mm)[len(id_res) // 2]
    worst_id = max(id_res, key=lambda r: r.nodal_rmse_mm)
    preset_specs = [
        ("Nominal Axial Crush (Best CORA)", best_id.run_id, "In-Distribution"),
        ("Unseen Frontal Crash (Median)", med_id.run_id, "In-Distribution"),
        ("Axial Fold Bifurcation (Hardest ID)", worst_id.run_id, "Bifurcation"),
    ]
    if "run_0078_test_id" in ref_by_id:
        preset_specs.append(("High-Energy Bottoming-Out", "run_0078_test_id", "Bottoming-Out"))
    if ob_res:
        preset_specs.append(("16.5° Oblique Lateral Buckling", ob_res[0].run_id, "Oblique V3"))

    presets_out: list[dict[str, Any]] = []
    fea_bin_chunks: list[bytes] = []
    fea_offset = 0
    for label, rid, tag_p in preset_specs:
        tr = ref_by_id[rid]
        # Clean flying eroded nodes in FEA reference for clean WebGL ghost rendering
        disp_fea = tr.disp_mm.copy()
        mask = intact_node_mask(mesh, tr)
        for ti in range(n_t):
            bad = ~mask[ti]
            if np.any(bad):
                disp_fea[ti, bad] = disp_fea[max(0, ti - 1), bad] if ti > 0 else 0.0
        # Store as Int16 scaled by 10 (0.1 mm precision -> 0.50 MB per preset)
        q_disp = np.clip(np.round(disp_fea * 10.0), -32000, 32000).astype(np.int16)
        raw_b = q_disp.tobytes()
        fea_bin_chunks.append(raw_b)
        presets_out.append(
            {
                "label": label,
                "run_id": rid,
                "tag": tag_p,
                "params": {f: round(float(getattr(tr.params, f)), 4) for f in PARAM_FIELDS},
                "fea_force_kn": [round(float(x), 2) for x in tr.rwall_force_kn],
                "fea_energy_j": [round(float(x), 1) for x in tr.internal_energy_j],
                "fea_disp_byte_offset": fea_offset,
                "fea_disp_byte_length": len(raw_b),
            }
        )
        fea_offset += len(raw_b)

    fea_bin_path = args.out_dir / "fea_presets_i16.bin"
    fea_bin_path.write_bytes(b"".join(fea_bin_chunks))
    print(f"Wrote {len(presets_out)} FEA reference presets: {fea_bin_path.stat().st_size / 1e6:.2f} MB", flush=True)

    meta = {
        "n_train_runs": len(train_v2),
        "n_nodes": mesh.n_nodes,
        "n_elements": mesh.n_elements,
        "n_timesteps": n_t,
        "n_th_steps": len(t_grid),
        "r_disp": r_disp,
        "r_vm": r_vm,
        "r_ep": r_ep,
        "time_anim_ms": [round(float(x), 2) for x in eval_ref[0].time_anim_ms],
        "time_th_ms": [round(float(x), 3) for x in t_grid],
        "param_fields": list(PARAM_FIELDS),
        "id_bounds": {f: [float(v) for v in getattr(cfg.id_bounds, f)] for f in PARAM_FIELDS},
        "epistemic_gate_mm": round(esc_gate, 3),
        "metrics_summary": {
            "id_mean_rmse_mm": round(float(np.mean([r.nodal_rmse_mm for r in id_res])), 2),
            "id_mean_vm_mae_mpa": round(float(np.mean([r.von_mises_mae_mpa for r in id_res])), 1),
            "id_mean_cora": round(float(np.mean([r.force_cora.overall for r in id_res])), 3),
            "id_mean_energy_iso": round(float(np.mean([r.energy_iso18571.overall for r in id_res])), 3),
            "oblique_mean_cora": round(float(np.mean([r.force_cora.overall for r in ob_res])), 3) if ob_res else 0.0,
        },
        "nodes": np.round(mesh.nodes, 2).tolist(),
        "quads": mesh.quads.astype(int).tolist(),
        "node_part_ids": mesh.node_part_ids.astype(int).tolist(),
        "node_patch_ids": tok.partition.node_patch_ids.astype(int).tolist(),
        "clamped_node_ids": mesh.clamped_node_ids.astype(int).tolist(),
        "connectors": [
            {
                "pos": [round(float(x), 2) for x in c.midpoint_mm],
                "type": c.connector_type,
            }
            for c in tok.connector_tokens
        ],
        "presets": presets_out,
    }
    meta_path = args.out_dir / "mesh_and_presets.json"
    meta_path.write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote mesh & presets JSON: {meta_path.stat().st_size / 1e6:.2f} MB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
