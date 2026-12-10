"""Train and evaluate V1 (Frontal-Only) vs V2 (Angle-Conditioned Active Learning) PyTorch Ensembles.

Evaluates on 5 mm OpenCourant FEA Zarr data, demonstrating:
  1. V1 Frontal-Only PatchConnectorTransformer (16 frontal runs): strong ID accuracy, flags unseen
     oblique buckling and brittle/stamped OOD via pure ensemble variance + physics audit.
  2. V2 Angle-Conditioned PatchConnectorTransformer (+6 escalated oblique FEA runs): enriches every
     geodesic patch token with explicit 3D impactor direction & bending lever-arm features, resolving
     oblique lateral buckling on the exact same held-out unseen oblique impact.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from cfk.doe.sampler import PARAM_FIELDS
from cfk.eval.kpis import compute_crash_kpis
from cfk.eval.ood import evaluate_predictions, summarize_by_regime
from cfk.io.radioss_reader import CrashTrajectory
from cfk.io.zarr_store import load_dataset_zarr
from cfk.mesh.crashbox_assembly import AssemblyMesh
from cfk.surrogate.model import build_patch_connector_transformer
from cfk.tokenize.connector_graph import (
    CONNECTOR_TYPE_TO_ID,
    TokenizedAssembly,
    build_tokenized_assembly,
)
from cfk.viz.pyvista_d3plot import (
    render_fea_vs_surrogate_gif,
    render_forming_state_vtk,
    render_geodesic_patches_vtk,
    render_oblique_v1_vs_v2_gif,
    render_regimes_d3plot_gif,
)
from cfk.viz.report import generate_evaluation_report


def _build_idw_lift_weights(mesh: AssemblyMesh, tok: TokenizedAssembly) -> np.ndarray:
    """Part-aware continuous inverse-distance weighting matrix (N, P) to lift patch tokens to nodes."""
    n_nodes = mesh.n_nodes
    n_p = tok.partition.n_patches
    w_mat = np.zeros((n_nodes, n_p), dtype=np.float64)
    for part_id in np.unique(mesh.node_part_ids):
        n_idx = np.where(mesh.node_part_ids == part_id)[0]
        p_idx = np.where(tok.partition.patch_part_ids == part_id)[0]
        if len(p_idx) == 0:
            continue
        dmat = np.linalg.norm(
            mesh.nodes[n_idx, None, :] - tok.partition.patch_centroids[None, p_idx, :], axis=-1
        )
        k_nn = min(3, len(p_idx))
        top_k = np.argpartition(dmat, kth=k_nn - 1, axis=1)[:, :k_nn]
        for row_i, g_node in enumerate(n_idx):
            nbrs = top_k[row_i]
            dists = dmat[row_i, nbrs]
            w = 1.0 / np.maximum(dists, 1e-3) ** 2
            w /= np.sum(w)
            w_mat[int(g_node), p_idx[nbrs]] = w
    return w_mat


def _resample_curve(t_src: np.ndarray, y_src: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    return np.interp(t_dst, t_src, y_src).astype(np.float64)


def _train_and_predict_ensemble(
    mesh: AssemblyMesh,
    tok: TokenizedAssembly,
    train_batch: list[CrashTrajectory],
    eval_batch: list[CrashTrajectory],
    t_grid: np.ndarray,
    w_lift: np.ndarray,
    seeds: tuple[int, ...],
    directional_conditioning: bool = False,
    epochs: int = 260,
    batch_size: int = 16,
    tag: str = "V1",
) -> tuple[list[CrashTrajectory], dict[str, float]]:
    """Train a PyTorch PatchConnectorTransformer Deep Ensemble & return predictions + pure unc."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    n_t = train_batch[0].disp_mm.shape[0]
    box_len = float(np.max(mesh.nodes[:, 0]) - np.min(mesh.nodes[:, 0]))
    box_w = max(1.0, float(np.max(mesh.nodes[:, 1]) - np.min(mesh.nodes[:, 1])))
    centroids = tok.partition.patch_centroids  # (P, 3)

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
        p_s, c_s, g_p, y_patch, y_th = [], [], [], [], []
        for t in batch:
            enc = tok.encode_trajectory_tokens(t)
            pf = enc["static_patch_feat"].astype(np.float32)  # (P, 12)
            gp = [float(getattr(t.params, f)) for f in PARAM_FIELDS]

            if directional_conditioning:
                rad = math.radians(t.params.impact_angle_deg)
                sin_a, cos_a = math.sin(rad), math.cos(rad)
                vx = -t.params.impact_velocity_ms * cos_a
                vy = t.params.impact_velocity_ms * sin_a
                # Per-patch directional load features: velocity vector + oblique bending moment arm + wall side
                lever = ((box_len - centroids[:, 0]) / max(box_len, 1.0)) * sin_a
                y_asym = (centroids[:, 1] / box_w) * sin_a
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

            p_s.append(pf)
            c_s.append(conn_base)
            g_p.append(gp)
            yp = np.concatenate(
                [
                    enc["patch_disp_mm"],
                    enc["patch_vm_mpa"][..., None] / 500.0,
                    enc["patch_epsp"][..., None] * 10.0,
                ],
                axis=-1,
            ).astype(np.float32)
            y_patch.append(yp)
            y_th.append(
                np.stack([t.rwall_force_kn / 100.0, t.internal_energy_j / 5000.0], axis=-1).astype(
                    np.float32
                )
            )
        return (
            torch.tensor(np.stack(p_s), device=device),
            torch.tensor(np.stack(c_s), device=device),
            torch.tensor(np.array(g_p, dtype=np.float32), device=device),
            torch.tensor(np.stack(y_patch), device=device),
            torch.tensor(np.stack(y_th), device=device),
        )

    p_tr, c_tr, g_tr, yp_tr, yth_tr = build_tensors(train_batch)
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

    ens_patch, ens_th = [], []
    for seed in seeds:
        torch.manual_seed(seed)
        model = build_patch_connector_transformer(
            n_patches=tok.partition.n_patches,
            n_connectors=len(tok.connector_tokens),
            n_timesteps=n_t,
            param_dim=g_tr.shape[-1],
            patch_feat_dim=p_tr.shape[-1],
            d_model=96,
            n_heads=4,
            n_layers=3,
        ).to(device)
        th_head = nn.Sequential(
            nn.Linear(g_tr.shape[-1], 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Linear(64, len(t_grid) * 2),
        ).to(device)

        opt = torch.optim.AdamW(
            list(model.parameters()) + list(th_head.parameters()), lr=3e-3, weight_decay=2e-4
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        mse = nn.MSELoss()

        n_train = g_tr_n.shape[0]
        eff_bs = min(batch_size, n_train)
        last_loss = 0.0
        for _ in range(epochs):
            model.train()
            th_head.train()
            perm = torch.randperm(n_train, device=device)
            for start in range(0, n_train, eff_bs):
                idx = perm[start : start + eff_bs]
                opt.zero_grad()
                pred_p, _ = model(p_tr_n[idx], c_tr_n[idx], g_tr_n[idx])
                pred_th = th_head(g_tr_n[idx]).view(-1, len(t_grid), 2)
                loss = mse(pred_p, yp_tr[idx]) + 2.0 * mse(pred_th, yth_tr[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(model.parameters()) + list(th_head.parameters()), 5.0
                )
                opt.step()
                last_loss = float(loss.item())
            sched.step()

        model.eval()
        th_head.eval()
        with torch.no_grad():
            ep, _ = model(p_ev_n, c_ev_n, g_ev_n)
            eth = th_head(g_ev_n).view(-1, len(t_grid), 2)
            ens_patch.append(ep.cpu().numpy())
            ens_th.append(eth.cpu().numpy())
        print(f"  [{tag}] Seed {seed:4d} | Final Train Loss = {last_loss:.4f}", flush=True)

    ens_patch_arr = np.stack(ens_patch, axis=0)
    ens_th_arr = np.stack(ens_th, axis=0)
    mean_patch = ens_patch_arr.mean(axis=0)
    std_patch_disp = ens_patch_arr[..., :3].std(axis=0)
    mean_th = ens_th_arr.mean(axis=0)

    pred_trajs: list[CrashTrajectory] = []
    unc_map: dict[str, float] = {}
    for i, ref in enumerate(eval_batch):
        p_disp = mean_patch[i, :, :, :3]
        p_vm = np.maximum(0.0, mean_patch[i, :, :, 3] * 500.0)
        p_eps = np.maximum(0.0, mean_patch[i, :, :, 4] / 10.0)

        nodal_disp = np.einsum("np,tpd->tnd", w_lift, p_disp)
        nodal_vm = np.einsum("np,tp->tn", w_lift, p_vm)
        nodal_eps = np.einsum("np,tp->tn", w_lift, p_eps)
        nodal_disp[:, mesh.clamped_node_ids, :] = 0.0
        nodal_disp[0, :, :] = 0.0

        unc_map[ref.params.run_id] = float(np.sqrt(np.mean(std_patch_disp[i] ** 2)))
        f_pred = np.maximum(0.0, mean_th[i, :, 0] * 100.0)
        ie_pred = np.maximum(0.0, mean_th[i, :, 1] * 5000.0)
        ke0 = float(ref.kinetic_energy_j[0])

        pred_trajs.append(
            CrashTrajectory(
                params=ref.params,
                time_anim_ms=ref.time_anim_ms.copy(),
                disp_mm=nodal_disp,
                von_mises_mpa=nodal_vm,
                plastic_strain=nodal_eps,
                connector_failed=np.zeros_like(ref.connector_failed),
                time_th_ms=t_grid.copy(),
                rwall_force_kn=f_pred,
                internal_energy_j=ie_pred,
                kinetic_energy_j=np.maximum(0.0, ke0 - ie_pred),
                hourglass_energy_j=np.zeros_like(ie_pred),
                contact_energy_j=np.zeros_like(ie_pred),
            )
        )
    return pred_trajs, unc_map


def main() -> int:
    if len(sys.argv) < 3:
        print("Usage: run_pytorch_benchmark.py <zarr_path> <output_dir>")
        return 2

    zarr_path = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    mesh, trajs = load_dataset_zarr(zarr_path)
    target_per_patch = 64 if mesh.n_nodes > 2500 else 24
    tok = build_tokenized_assembly(mesh, target_nodes_per_patch=target_per_patch)
    print(f"Loaded {len(trajs)} OpenCourant runs from {zarr_path}")
    print(
        f"Mesh: {mesh.n_nodes} nodes, {mesh.n_elements} quads -> "
        f"{tok.partition.n_patches} geodesic patches + {len(tok.connector_tokens)} connectors"
    )

    t_max = min(float(t.time_th_ms[-1]) for t in trajs)
    t_grid = np.linspace(0.0, t_max, 140, dtype=np.float64)
    for t in trajs:
        t.rwall_force_kn = _resample_curve(t.time_th_ms, t.rwall_force_kn, t_grid)
        t.internal_energy_j = _resample_curve(t.time_th_ms, t.internal_energy_j, t_grid)
        t.kinetic_energy_j = _resample_curve(t.time_th_ms, t.kinetic_energy_j, t_grid)
        t.hourglass_energy_j = _resample_curve(t.time_th_ms, t.hourglass_energy_j, t_grid)
        t.contact_energy_j = _resample_curve(t.time_th_ms, t.contact_energy_j, t_grid)
        t.time_th_ms = t_grid.copy()

    n_t = min(t.disp_mm.shape[0] for t in trajs)
    for t in trajs:
        t.time_anim_ms = t.time_anim_ms[:n_t]
        t.disp_mm = t.disp_mm[:n_t]
        t.von_mises_mpa = t.von_mises_mpa[:n_t]
        t.plastic_strain = t.plastic_strain[:n_t]
        t.connector_failed = t.connector_failed[:n_t]
        if t.damage is not None:
            t.damage = t.damage[:n_t]
        if t.element_eroded is not None:
            t.element_eroded = t.element_eroded[:n_t]

    train_v1 = [t for t in trajs if t.params.split == "train_id"]
    active_oblique = [t for t in trajs if t.params.regime == "active_oblique"]
    eval_ref = [
        t
        for t in trajs
        if t.params.split == "test_id"
        or (t.params.split == "ood" and t.params.regime != "active_oblique")
    ]
    print(
        f"Splits: {len(train_v1)} frontal train_id | {len(active_oblique)} escalated active_oblique | "
        f"{len(eval_ref)} held-out eval"
    )

    print("\n=== OpenCourant Explicit FEA KPIs (Held-Out Evaluation Split) ===")
    for t in eval_ref:
        k = compute_crash_kpis(mesh, t)
        ce_max = float(np.max(t.contact_energy_j))
        eroded_pct = (
            float(np.mean(t.element_eroded[-1])) * 100.0
            if t.element_eroded is not None
            else k.ductile_fracture_fraction * 100.0
        )
        print(
            f"  {t.params.run_id:38s} | IE={k.absorbed_energy_kj:5.2f} kJ | CE={ce_max:5.1f} J | "
            f"Crush={k.max_intrusion_mm:5.1f} mm | PCF={k.peak_crushing_force_kn:5.1f} kN | "
            f"Eroded={eroded_pct:4.1f}% | Mode={k.deformation_mode}"
        )

    seeds = (11, 42, 101)
    w_lift = _build_idw_lift_weights(mesh, tok)

    # 1. V1: Frontal-Only PatchConnectorTransformer
    print(
        f"\n--- Training V1 Ensemble (Frontal-Only, {len(train_v1)} runs, {len(seeds)} seeds) ---",
        flush=True,
    )
    pred_v1, unc_v1 = _train_and_predict_ensemble(
        mesh,
        tok,
        train_v1,
        eval_ref,
        t_grid,
        w_lift,
        seeds,
        directional_conditioning=False,
        tag="V1",
    )
    id_uncs_v1 = [unc_v1[t.params.run_id] for t in eval_ref if t.params.split == "test_id"]
    esc_gate_v1 = max(2.5, float(np.percentile(id_uncs_v1, 95)) * 1.2) if id_uncs_v1 else 3.5

    results_v1 = evaluate_predictions(
        mesh=mesh,
        ref_trajectories=eval_ref,
        pred_trajectories=pred_v1,
        epistemic_uncertainties_mm=unc_v1,
        uncertainty_escalation_mm=esc_gate_v1,
    )
    summary_v1 = summarize_by_regime(results_v1)

    print(f"\n=== V1 Frontal-Only vs OpenCourant FEA (Gate={esc_gate_v1:.2f} mm) ===")
    for reg, s in summary_v1.items():
        print(
            f"  {reg:30s} | n={s['n_runs']} | RMSE={s['mean_nodal_rmse_mm']:5.2f} mm | "
            f"IntrErr={s['mean_intrusion_err_mm']:5.2f} mm | ForceISO={s['mean_force_iso18571']:.3f} | "
            f"CORA={s['mean_force_cora']:.3f} | Unc={s['mean_epistemic_unc_mm']:5.2f} mm | "
            f"PhysPass={s['physics_pass_pct']:5.1f}% | Esc={s['fea_escalation_rate_pct']:5.1f}%"
        )

    # 2. V2: Angle-Conditioned PatchConnectorTransformer + Closed-Loop Active Learning (+6 oblique runs)
    summary_v2: dict = {}
    oblique_compare: dict = {}
    pred_v2_map: dict[str, CrashTrajectory] = {}
    if active_oblique:
        train_v2 = train_v1 + active_oblique
        print(
            f"\n--- Training V2 Angle-Conditioned Ensemble ({len(train_v1)} frontal + {len(active_oblique)} escalated oblique) ---"
        )
        pred_v2, unc_v2 = _train_and_predict_ensemble(
            mesh,
            tok,
            train_v2,
            eval_ref,
            t_grid,
            w_lift,
            seeds,
            directional_conditioning=True,
            tag="V2",
        )
        id_uncs_v2 = [unc_v2[t.params.run_id] for t in eval_ref if t.params.split == "test_id"]
        esc_gate_v2 = max(2.5, float(np.percentile(id_uncs_v2, 95)) * 1.2) if id_uncs_v2 else 3.5

        results_v2 = evaluate_predictions(
            mesh=mesh,
            ref_trajectories=eval_ref,
            pred_trajectories=pred_v2,
            epistemic_uncertainties_mm=unc_v2,
            uncertainty_escalation_mm=esc_gate_v2,
        )
        summary_v2 = summarize_by_regime(results_v2)
        pred_v2_map = {p.params.run_id: p for p in pred_v2}

        print(f"\n=== V2 Angle-Conditioned + Active Learning (Gate={esc_gate_v2:.2f} mm) ===")
        for reg, s in summary_v2.items():
            print(
                f"  {reg:30s} | n={s['n_runs']} | RMSE={s['mean_nodal_rmse_mm']:5.2f} mm | "
                f"IntrErr={s['mean_intrusion_err_mm']:5.2f} mm | ForceISO={s['mean_force_iso18571']:.3f} | "
                f"CORA={s['mean_force_cora']:.3f} | Unc={s['mean_epistemic_unc_mm']:5.2f} mm | "
                f"PhysPass={s['physics_pass_pct']:5.1f}% | Esc={s['fea_escalation_rate_pct']:5.1f}%"
            )

        r1_obs = [r for r in results_v1 if r.regime == "ood_oblique_buckling"]
        r2_obs = [r for r in results_v2 if r.regime == "ood_oblique_buckling"]
        if r1_obs and r2_obs:
            oblique_compare = {
                "n_held_out_oblique": len(r1_obs),
                "run_ids": [r.run_id for r in r1_obs],
                "v1_frontal_only": {
                    "mean_nodal_rmse_mm": round(
                        float(np.mean([r.nodal_rmse_mm for r in r1_obs])), 3
                    ),
                    "mean_intrusion_err_mm": round(
                        float(np.mean([r.intrusion_abs_error_mm for r in r1_obs])), 3
                    ),
                    "mean_force_iso18571": round(
                        float(np.mean([r.force_iso18571.overall for r in r1_obs])), 4
                    ),
                    "mean_force_cora": round(
                        float(np.mean([r.force_cora.overall for r in r1_obs])), 4
                    ),
                    "mode_accuracy_pct": round(
                        float(np.mean([r.mode_match for r in r1_obs])) * 100.0, 1
                    ),
                    "mean_epistemic_unc_mm": round(
                        float(np.mean([r.epistemic_uncertainty_mm for r in r1_obs])), 3
                    ),
                },
                "v2_angle_conditioned_active_learning": {
                    "mean_nodal_rmse_mm": round(
                        float(np.mean([r.nodal_rmse_mm for r in r2_obs])), 3
                    ),
                    "mean_intrusion_err_mm": round(
                        float(np.mean([r.intrusion_abs_error_mm for r in r2_obs])), 3
                    ),
                    "mean_force_iso18571": round(
                        float(np.mean([r.force_iso18571.overall for r in r2_obs])), 4
                    ),
                    "mean_force_cora": round(
                        float(np.mean([r.force_cora.overall for r in r2_obs])), 4
                    ),
                    "mode_accuracy_pct": round(
                        float(np.mean([r.mode_match for r in r2_obs])) * 100.0, 1
                    ),
                    "mean_epistemic_unc_mm": round(
                        float(np.mean([r.epistemic_uncertainty_mm for r in r2_obs])), 3
                    ),
                },
            }
            (out_dir / "eval_metrics_v2.json").write_text(
                json.dumps(
                    {
                        "summary_by_regime": summary_v2,
                        "runs": [r.model_dump() for r in results_v2],
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

    # 3. Generate standard reports & PyVista VTK d3plot GIFs / PNGs
    generate_evaluation_report(
        mesh=mesh,
        tokenized=tok,
        ref_trajectories=eval_ref,
        pred_trajectories=pred_v1,
        results=results_v1,
        summary=summary_v1,
        output_dir=out_dir,
        escalation_gate_mm=esc_gate_v1,
    )

    ref_map = {t.params.run_id: t for t in eval_ref}
    pred_v1_map = {p.params.run_id: p for p in pred_v1}
    id_res = [r for r in results_v1 if r.regime == "id"]
    ood_buckling = [r for r in results_v1 if r.regime == "ood_oblique_buckling"]
    rep_id = min(id_res, key=lambda r: r.nodal_rmse_mm) if id_res else results_v1[0]
    rep_ood = ood_buckling[0] if ood_buckling else results_v1[-1]

    print("\nRendering PyVista (VTK) d3plot shaded 5 mm quad4 shell GIFs & PNGs...")
    render_regimes_d3plot_gif(mesh, trajs, out_dir / "crash_regimes_d3plot.gif")
    render_fea_vs_surrogate_gif(
        mesh,
        (ref_map[rep_id.run_id], pred_v1_map[rep_id.run_id]),
        (ref_map[rep_ood.run_id], pred_v1_map[rep_ood.run_id]),
        out_dir / "fea_vs_surrogate_3d.gif",
    )
    if rep_ood.run_id in pred_v2_map:
        render_oblique_v1_vs_v2_gif(
            mesh,
            ref_map[rep_ood.run_id],
            pred_v1_map[rep_ood.run_id],
            pred_v2_map[rep_ood.run_id],
            out_dir / "oblique_v1_vs_v2_active_learning.gif",
        )
    render_geodesic_patches_vtk(mesh, tok, out_dir / "geodesic_patches_and_connectors.png")
    render_forming_state_vtk(mesh, eval_ref, out_dir / "forming_to_crash_state.png")

    (out_dir / "benchmark_metadata.json").write_text(
        json.dumps(
            {
                "solver": "OpenCourant explicit FEA (5 mm QEPH shells, /INTER/TYPE7 self-contact, /FAIL/BIQUAD, /INISHE bi-zone)",
                "mesh_nodes": mesh.n_nodes,
                "mesh_quads": mesh.n_elements,
                "n_patches": tok.partition.n_patches,
                "n_connectors": len(tok.connector_tokens),
                "n_total_runs": len(trajs),
                "n_train_v1_frontal": len(train_v1),
                "n_active_oblique": len(active_oblique),
                "n_eval": len(eval_ref),
                "n_anim_frames": n_t,
                "dt_anim_ms": float(trajs[0].time_anim_ms[1] - trajs[0].time_anim_ms[0]),
                "ensemble_seeds": list(seeds),
                "v1_calibrated_escalation_gate_mm": round(esc_gate_v1, 3),
                "v1_summary_by_regime": summary_v1,
                "v2_angle_conditioned_summary": summary_v2,
                "oblique_active_learning_comparison": oblique_compare,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved all 5 mm benchmark outputs and d3plot GIFs to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
