"""Publication-grade 3D crash visualizations and interactive HTML/Markdown evaluation reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from cfk.io.radioss_reader import CrashTrajectory
from cfk.materials.triaxiality import MATERIAL_PRESETS, BiQuadFractureCard, biquad_failure_strain
from cfk.mesh.crashbox_assembly import AssemblyMesh
from cfk.schemas import RunEvaluationResult
from cfk.tokenize.connector_graph import TokenizedAssembly


def plot_biquad_triaxiality_loci(
    ref_trajectories: list[CrashTrajectory],
    output_path: Path,
) -> Path:
    """Plot OpenRadioss /FAIL/BIQUAD stress-triaxiality fracture loci (automotive grades & DoE splits)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    eta_grid = np.linspace(-0.33, 0.72, 240)
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=160)

    # 1. Reference open-literature / materialmap.net-style automotive alloy benchmarks
    palette = {
        "DC04_mild_steel": ("#0284c7", "--"),
        "DP600_AHSS": ("#16a34a", "-"),
        "DP980_AHSS": ("#d97706", "-"),
        "Usibor1500_PHS": ("#dc2626", "-"),
        "AA6061_T6": ("#7c3aed", ":"),
    }
    for name, card in MATERIAL_PRESETS.items():
        eps_f = biquad_failure_strain(eta_grid, card)
        color, ls = palette.get(name, ("#475569", "-"))
        ax.plot(
            eta_grid, eps_f, label=name.replace("_", " "), color=color, linestyle=ls, linewidth=2.0
        )

    # 2. Shade DoE ID envelope vs OOD brittle UHSS fracture samples
    id_curves = [
        biquad_failure_strain(
            eta_grid,
            BiQuadFractureCard.from_key_strains(
                t.params.biquad_c2_shear,
                t.params.biquad_c3_uniaxial,
                t.params.biquad_c4_plane_strain,
            ),
        )
        for t in ref_trajectories
        if t.params.regime == "id"
    ]
    if id_curves:
        arr = np.vstack(id_curves)
        ax.fill_between(
            eta_grid,
            np.min(arr, axis=0),
            np.max(arr, axis=0),
            color="#22c55e",
            alpha=0.14,
            label="DoE ID Ductile Envelope",
        )

    ood_brittle = [
        biquad_failure_strain(
            eta_grid,
            BiQuadFractureCard.from_key_strains(
                t.params.biquad_c2_shear,
                t.params.biquad_c3_uniaxial,
                t.params.biquad_c4_plane_strain,
            ),
        )
        for t in ref_trajectories
        if "brittle" in t.params.regime
    ]
    if ood_brittle:
        arr_b = np.vstack(ood_brittle)
        ax.fill_between(
            eta_grid,
            np.min(arr_b, axis=0),
            np.max(arr_b, axis=0),
            color="#ef4444",
            alpha=0.18,
            label="OOD Brittle UHSS Tearing Regime",
        )

    # Annotate key triaxiality states
    for eta_val, label in [
        (-1.0 / 3.0, "Comp.\n(-1/3)"),
        (0.0, "Shear\n(0)"),
        (1.0 / 3.0, "Uniaxial\n(+1/3)"),
        (0.577, "Plane Strain\n(+0.577)"),
        (2.0 / 3.0, "Biaxial\n(+2/3)"),
    ]:
        ax.axvline(eta_val, color="#94a3b8", linestyle=":", linewidth=0.9)
        ax.text(eta_val, 1.08, label, ha="center", va="top", fontsize=7.5, color="#334155")

    ax.set_xlim(-0.36, 0.74)
    ax.set_ylim(0.0, 1.18)
    ax.set_xlabel(r"Stress Triaxiality $\eta = \sigma_m / \sigma_{\mathrm{vM}}$")
    ax.set_ylabel(r"Equivalent Plastic Failure Strain $\varepsilon_f^p(\eta)$")
    ax.set_title(
        "OpenRadioss /FAIL/BIQUAD Triaxiality Fracture Loci (Addressing CCSA/NHTSA Fracture Gap)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8.5, frameon=True)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_forming_to_crash_state(
    mesh: AssemblyMesh,
    ref_trajectories: list[CrashTrajectory],
    output_path: Path,
) -> Path:
    """Render a 2-panel 3D Forming-to-Crash map: stamping thinning & tailor-tempered martensite."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Pick the trajectory with the strongest forming/tailor-tempered history
    stamped = [
        t
        for t in ref_trajectories
        if t.initial_thickness_mm is not None and t.params.forming_thinning_max > 0.05
    ]
    sample = (
        max(
            stamped, key=lambda t: t.params.tailor_tempered_gradient + t.params.forming_thinning_max
        )
        if stamped
        else ref_trajectories[0]
    )

    box_mask = np.isin(mesh.node_part_ids, [1, 2])
    coords = mesh.nodes[box_mask]
    t_nom = sample.params.box_thickness_mm
    thin_pct = (
        ((sample.initial_thickness_mm[box_mask] - t_nom) / max(t_nom, 1e-6)) * 100.0
        if sample.initial_thickness_mm is not None
        else np.zeros(int(np.sum(box_mask)))
    )
    mart = (
        sample.martensite_fraction[box_mask]
        if sample.martensite_fraction is not None
        else np.zeros(int(np.sum(box_mask)))
    )
    d0 = (
        sample.initial_damage[box_mask]
        if sample.initial_damage is not None
        else np.zeros(int(np.sum(box_mask)))
    )

    fig = plt.figure(figsize=(13.2, 5.4), dpi=160)

    # Panel 1: Stamping thinning / thickening (%) in bend radii & triggers
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    sc1 = ax1.scatter(
        coords[:, 0],
        coords[:, 1],
        coords[:, 2],
        c=thin_pct,
        cmap="RdBu",
        vmin=-24.0,
        vmax=8.0,
        s=14,
        alpha=0.9,
    )
    cb1 = fig.colorbar(sc1, ax=ax1, shrink=0.62, pad=0.08)
    cb1.set_label("Thickness Change Δt / t_nom (%)", fontsize=8.5)
    ax1.set_title(
        f"Cold/Hot Stamping Thinning (/INISHE/THICK)\nMin = {float(np.min(thin_pct)):.1f}% in radii | Max D0 = {float(np.max(d0)):.2f}",
        fontsize=9.5,
        fontweight="bold",
    )
    ax1.set_xlabel("X — Crash Axis (mm)")
    ax1.set_ylabel("Y (mm)")
    ax1.set_zlabel("Z (mm)")
    ax1.view_init(elev=22, azim=-58)

    # Panel 2: Tailor-Tempered Hot Stamping spatial martensite fraction f_m(x)
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    sc2 = ax2.scatter(
        coords[:, 0],
        coords[:, 1],
        coords[:, 2],
        c=mart * 100.0,
        cmap="coolwarm",
        vmin=0.0,
        vmax=100.0,
        s=14,
        alpha=0.9,
    )
    cb2 = fig.colorbar(sc2, ax=ax2, shrink=0.62, pad=0.08)
    cb2.set_label("Martensite Phase Fraction (%)", fontsize=8.5)
    ax2.set_title(
        "Tailor-Tempered Hot Stamping Microstructure\nSoft Front Crush Zone → Hard Rear Martensitic Zone",
        fontsize=9.5,
        fontweight="bold",
    )
    ax2.set_xlabel("X — Crash Axis (mm)")
    ax2.set_ylabel("Y (mm)")
    ax2.set_zlabel("Z (mm)")
    ax2.view_init(elev=22, azim=-58)

    fig.suptitle(
        "Forming-to-Crash Initial State Mapped onto Geodesic Patch Tokens (t = 0 ms)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_geodesic_tokenization(
    mesh: AssemblyMesh,
    tokenized: TokenizedAssembly,
    output_path: Path,
) -> Path:
    """Render a 3D figure illustrating Armadillo-inspired geodesic patches and connector tokens."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(11, 5.5), dpi=160)
    ax = fig.add_subplot(111, projection="3d")

    coords = mesh.nodes
    patch_ids = tokenized.partition.node_patch_ids
    cmap = plt.get_cmap("tab20")
    colors = cmap(patch_ids % 20)

    ax.scatter(
        coords[:, 0],
        coords[:, 1],
        coords[:, 2],
        c=colors,
        s=10,
        alpha=0.72,
        linewidths=0.0,
        label=f"Geodesic Patches ({tokenized.partition.n_patches})",
    )

    # Highlight explicit structural connector tokens
    weld_pts = np.array(
        [c.midpoint_mm for c in tokenized.connector_tokens if c.connector_type == "flange_spotweld"]
    )
    mount_pts = np.array(
        [c.midpoint_mm for c in tokenized.connector_tokens if c.connector_type != "flange_spotweld"]
    )
    if len(weld_pts) > 0:
        ax.scatter(
            weld_pts[:, 0],
            weld_pts[:, 1],
            weld_pts[:, 2],
            c="#e11d48",
            s=55,
            marker="^",
            edgecolors="black",
            linewidths=0.5,
            label=f"Flange Spotweld Tokens ({len(weld_pts)})",
            zorder=10,
        )
    if len(mount_pts) > 0:
        ax.scatter(
            mount_pts[:, 0],
            mount_pts[:, 1],
            mount_pts[:, 2],
            c="#f59e0b",
            s=45,
            marker="s",
            edgecolors="black",
            linewidths=0.5,
            label=f"Mount Connector Tokens ({len(mount_pts)})",
            zorder=10,
        )

    ax.set_title(
        f"Armadillo-Inspired Tokenization: {mesh.n_nodes} Nodes → "
        f"{tokenized.partition.n_patches} Geodesic Patches + {len(tokenized.connector_tokens)} Connector Tokens",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("X — Crash Axis (mm)")
    ax.set_ylabel("Y — Lateral (mm)")
    ax.set_zlabel("Z — Vertical (mm)")
    ax.view_init(elev=22, azim=-58)
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_fea_vs_surrogate_3d(
    mesh: AssemblyMesh,
    id_pair: tuple[CrashTrajectory, CrashTrajectory],
    ood_pair: tuple[CrashTrajectory, CrashTrajectory],
    output_path: Path,
) -> Path:
    """Compare 3D final deformed shapes (Reference FEA vs ML Surrogate) for an ID and an OOD case."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(13, 5.6), dpi=160)

    cases = [
        ("In-Distribution (Axial Folding)", id_pair[0], id_pair[1], 1),
        (f"Out-of-Distribution ({ood_pair[0].params.regime})", ood_pair[0], ood_pair[1], 2),
    ]

    for title, ref, pred, idx in cases:
        ax = fig.add_subplot(1, 2, idx, projection="3d")
        pos_ref = mesh.nodes + ref.disp_mm[-1]
        pos_pred = mesh.nodes + pred.disp_mm[-1]
        err_mm = np.linalg.norm(pos_pred - pos_ref, axis=1)

        # Reference FEA silhouette in cool gray
        ax.scatter(
            pos_ref[:, 0],
            pos_ref[:, 1],
            pos_ref[:, 2],
            c="#64748b",
            s=7,
            alpha=0.35,
            label="Reference FEA",
        )
        # Surrogate prediction colored by nodal displacement error (mm)
        sc = ax.scatter(
            pos_pred[:, 0],
            pos_pred[:, 1],
            pos_pred[:, 2],
            c=err_mm,
            cmap="inferno",
            vmin=0.0,
            vmax=max(12.0, float(np.percentile(err_mm, 98))),
            s=11,
            alpha=0.88,
            label="Surrogate (colored by |Δu| mm)",
        )
        cbar = fig.colorbar(sc, ax=ax, shrink=0.62, pad=0.08)
        cbar.set_label("Nodal Error |Δu| (mm)", fontsize=8.5)

        rmse = float(np.sqrt(np.mean(err_mm**2)))
        ax.set_title(f"{title}\nFinal-frame RMSE = {rmse:.2f} mm", fontsize=10, fontweight="bold")
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        ax.set_zlabel("Z (mm)")
        ax.view_init(elev=24, azim=-62)
        ax.legend(loc="upper left", fontsize=8)

    fig.suptitle(
        "3D Structural Deformation Comparison: Reference Explicit FEA vs Patch-Ensemble Surrogate",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_id_vs_ood_benchmark(
    results: list[RunEvaluationResult],
    summary: dict[str, dict[str, Any]],
    output_path: Path,
    escalation_gate_mm: float = 3.5,
) -> Path:
    """Create a 3-panel engineering figure summarizing ID vs OOD accuracy and FEA escalation."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    regimes = list(summary.keys())
    iso_vals = [summary[r]["mean_force_iso18571"] for r in regimes]
    cora_vals = [summary[r]["mean_force_cora"] for r in regimes]
    mode_acc = [summary[r]["mode_accuracy_pct"] for r in regimes]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=160)

    label_map = {
        "id": "ID\n(Nominal)",
        "ood_brittle_ahss_fracture": "OOD:\nBrittle UHSS",
        "ood_oblique_buckling": "OOD:\nOblique",
        "ood_stamped_tailor_tempered": "OOD:\nStamped TT",
        "ood_thin_high_speed": "OOD:\nThin/Fast",
        "ood_weak_welds": "OOD:\nWeak Welds",
    }
    tick_labels = [label_map.get(r, r.replace("ood_", "OOD:\n")) for r in regimes]

    # Panel 1: ISO/TS 18571 & CORA by regime
    x = np.arange(len(regimes))
    w = 0.36
    axes[0].bar(x - w / 2, iso_vals, width=w, label="ISO/TS 18571", color="#2563eb")
    axes[0].bar(x + w / 2, cora_vals, width=w, label="CORA", color="#0d9488")
    axes[0].axhline(
        0.80, color="#dc2626", linestyle="--", linewidth=1.1, label="Good threshold (0.80)"
    )
    axes[0].set_ylim(0.0, 1.08)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(tick_labels, fontsize=8)
    axes[0].set_ylabel("Objective Correlation Score")
    axes[0].set_title("Force-Pulse Correlation (ID vs OOD)", fontweight="bold", fontsize=10)
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    # Panel 2: Collapse Mode Accuracy (%)
    colors_bar = ["#16a34a" if v >= 80 else "#ea580c" if v >= 40 else "#dc2626" for v in mode_acc]
    axes[1].bar(x, mode_acc, color=colors_bar, width=0.52)
    axes[1].set_ylim(0, 112)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(tick_labels, fontsize=8)
    axes[1].set_ylabel("Collapse Mode Match (%)")
    axes[1].set_title(
        "Structural Mode Fidelity (Folding / Tearing / Buckling)", fontweight="bold", fontsize=9.5
    )
    axes[1].grid(axis="y", alpha=0.3)

    # Panel 3: Epistemic Uncertainty vs Nodal RMSE (Hybrid AI+FEA Escalation)
    id_pts = [r for r in results if r.regime == "id"]
    ood_pts = [r for r in results if r.regime != "id"]
    if id_pts:
        axes[2].scatter(
            [r.epistemic_uncertainty_mm for r in id_pts],
            [r.nodal_rmse_mm for r in id_pts],
            c="#16a34a",
            marker="o",
            s=62,
            alpha=0.88,
            label="ID Test Runs",
        )
    if ood_pts:
        axes[2].scatter(
            [r.epistemic_uncertainty_mm for r in ood_pts],
            [r.nodal_rmse_mm for r in ood_pts],
            c="#dc2626",
            marker="X",
            s=72,
            alpha=0.88,
            label="OOD Stress-Test Runs",
        )
    axes[2].axvline(
        escalation_gate_mm,
        color="#f59e0b",
        linestyle="--",
        linewidth=1.3,
        label=f"Escalation Gate ({escalation_gate_mm:.2f} mm)",
    )
    axes[2].set_xlabel("Ensemble Epistemic Uncertainty (mm)")
    axes[2].set_ylabel("Nodal Trajectory RMSE (mm)")
    axes[2].set_title("Uncertainty-Gated FEA Escalation", fontweight="bold", fontsize=10)
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_evaluation_report(
    mesh: AssemblyMesh,
    tokenized: TokenizedAssembly,
    ref_trajectories: list[CrashTrajectory],
    pred_trajectories: list[CrashTrajectory],
    results: list[RunEvaluationResult],
    summary: dict[str, dict[str, Any]],
    output_dir: Path,
    escalation_gate_mm: float = 3.5,
) -> dict[str, Path]:
    """Generate static PNG figures, interactive Plotly HTML dashboard, JSON metrics, and Markdown summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ref_map = {t.params.run_id: t for t in ref_trajectories}
    pred_map = {t.params.run_id: t for t in pred_trajectories}

    tok_png = plot_geodesic_tokenization(
        mesh, tokenized, output_dir / "geodesic_patches_and_connectors.png"
    )
    forming_png = plot_forming_to_crash_state(
        mesh, ref_trajectories, output_dir / "forming_to_crash_state.png"
    )
    biquad_png = plot_biquad_triaxiality_loci(
        ref_trajectories, output_dir / "biquad_triaxiality_loci.png"
    )
    bench_png = plot_id_vs_ood_benchmark(
        results,
        summary,
        output_dir / "id_vs_ood_benchmark.png",
        escalation_gate_mm=escalation_gate_mm,
    )

    # Pick representative ID and OOD cases (prefer oblique buckling for clear 3D visual bifurcation)
    id_res = [r for r in results if r.regime == "id"]
    ood_buckling = [r for r in results if "oblique" in r.regime]
    ood_res = [r for r in results if r.regime != "id"]
    rep_id = min(id_res, key=lambda r: r.nodal_rmse_mm) if id_res else results[0]
    rep_ood = (
        max(ood_buckling, key=lambda r: r.nodal_rmse_mm)
        if ood_buckling
        else (max(ood_res, key=lambda r: r.nodal_rmse_mm) if ood_res else results[-1])
    )

    cmp_png = plot_fea_vs_surrogate_3d(
        mesh,
        (ref_map[rep_id.run_id], pred_map[rep_id.run_id]),
        (ref_map[rep_ood.run_id], pred_map[rep_ood.run_id]),
        output_dir / "fea_vs_surrogate_3d.png",
    )

    # Interactive Plotly HTML dashboard comparing Force-Time & Internal Energy curves
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            f"ID Rigid-Wall Force ({rep_id.run_id}) — ISO 18571: {rep_id.force_iso18571.overall:.3f}",
            f"OOD Rigid-Wall Force ({rep_ood.run_id}) — ISO 18571: {rep_ood.force_iso18571.overall:.3f}",
            "ID Internal Energy Absorption (kJ)",
            "OOD Internal Energy Absorption (kJ)",
        ),
    )

    r_id, p_id = ref_map[rep_id.run_id], pred_map[rep_id.run_id]
    r_ood, p_ood = ref_map[rep_ood.run_id], pred_map[rep_ood.run_id]

    fig.add_trace(
        go.Scatter(
            x=r_id.time_th_ms,
            y=r_id.rwall_force_kn,
            name="FEA (ID)",
            line={"color": "#1e293b", "width": 2.5},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=p_id.time_th_ms,
            y=p_id.rwall_force_kn,
            name="Surrogate (ID)",
            line={"color": "#2563eb", "dash": "dash"},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=r_ood.time_th_ms,
            y=r_ood.rwall_force_kn,
            name="FEA (OOD)",
            line={"color": "#1e293b", "width": 2.5},
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=p_ood.time_th_ms,
            y=p_ood.rwall_force_kn,
            name="Surrogate (OOD)",
            line={"color": "#dc2626", "dash": "dash"},
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=r_id.time_th_ms,
            y=r_id.internal_energy_j * 1e-3,
            name="FEA IE (ID)",
            line={"color": "#0f766e", "width": 2.5},
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=p_id.time_th_ms,
            y=p_id.internal_energy_j * 1e-3,
            name="Surrogate IE (ID)",
            line={"color": "#14b8a6", "dash": "dash"},
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=r_ood.time_th_ms,
            y=r_ood.internal_energy_j * 1e-3,
            name="FEA IE (OOD)",
            line={"color": "#0f766e", "width": 2.5},
        ),
        row=2,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=p_ood.time_th_ms,
            y=p_ood.internal_energy_j * 1e-3,
            name="Surrogate IE (OOD)",
            line={"color": "#ea580c", "dash": "dash"},
        ),
        row=2,
        col=2,
    )

    fig.update_layout(
        title="crash-foundation-kit — Interactive Physics Evaluation Dashboard",
        height=740,
        template="plotly_white",
    )
    html_path = output_dir / "report.html"
    fig.write_html(str(html_path), include_plotlyjs="cdn")

    # Machine-readable JSON metrics
    metrics_path = output_dir / "eval_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "summary_by_regime": summary,
                "runs": [r.model_dump() for r in results],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Human-readable Markdown summary table
    md_lines = [
        "# Crashworthiness Physics Evaluation Report",
        "",
        "| Regime | Runs | Nodal RMSE (mm) | Intrusion Err (mm) | Force ISO 18571 | Force CORA | Mode Match (%) | Physics Audit (%) | Mean Epistemic Unc. (mm) | FEA Escalation (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for regime, s in summary.items():
        md_lines.append(
            f"| `{regime}` | {s['n_runs']} | {s['mean_nodal_rmse_mm']:.2f} | "
            f"{s['mean_intrusion_err_mm']:.2f} | {s['mean_force_iso18571']:.3f} | "
            f"{s['mean_force_cora']:.3f} | {s['mode_accuracy_pct']:.1f}% | "
            f"{s['physics_pass_pct']:.1f}% | {s['mean_epistemic_unc_mm']:.2f} | "
            f"{s['fea_escalation_rate_pct']:.1f}% |"
        )
    md_path = output_dir / "report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "tokenization_png": tok_png,
        "forming_png": forming_png,
        "biquad_loci_png": biquad_png,
        "benchmark_png": bench_png,
        "comparison_3d_png": cmp_png,
        "html_report": html_path,
        "markdown_report": md_path,
        "metrics_json": metrics_path,
    }


def plot_force_best_worst(
    ref_map: dict[str, CrashTrajectory],
    pred_map: dict[str, CrashTrajectory],
    id_results: list[RunEvaluationResult],
    output_path: Path,
) -> Path:
    """Render 2x2 diagnostic figure: Best vs Worst unseen ID Force-Time curves, IE curves, and von Mises/RMSE distribution."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not id_results:
        raise ValueError("No held-out ID evaluation results available.")

    # Rank held-out ID runs by Force CORA (tie-break by Force ISO 18571)
    ordered = sorted(
        id_results,
        key=lambda r: (r.force_cora.overall, r.force_iso18571.overall),
    )
    worst = ordered[0]
    best = ordered[-1]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=160)

    # Panel 1 (Top-Left): Best-Case Unseen ID Rigid-Wall Force
    r_b, p_b = ref_map[best.run_id], pred_map[best.run_id]
    axes[0, 0].plot(
        r_b.time_th_ms, r_b.rwall_force_kn, color="#0f172a", lw=2.2, label="OpenCourant FEA"
    )
    axes[0, 0].plot(
        p_b.time_th_ms,
        p_b.rwall_force_kn,
        color="#16a34a",
        lw=2.0,
        ls="--",
        label="Armadillo Surrogate",
    )
    axes[0, 0].set_title(
        f"Best Unseen ID Force ({best.run_id})\n"
        f"CORA = {best.force_cora.overall:.3f} | ISO 18571 = {best.force_iso18571.overall:.3f} | "
        f"RMSE = {best.nodal_rmse_mm:.2f} mm | vM MAE = {best.von_mises_mae_mpa:.1f} MPa",
        fontsize=9.5,
        fontweight="bold",
    )
    axes[0, 0].set_xlabel("Time (ms)")
    axes[0, 0].set_ylabel("Rigid-Wall Force (kN)")
    axes[0, 0].legend(fontsize=8.5, frameon=True)
    axes[0, 0].grid(alpha=0.3)

    # Panel 2 (Top-Right): Worst-Case Unseen ID Rigid-Wall Force
    r_w, p_w = ref_map[worst.run_id], pred_map[worst.run_id]
    axes[0, 1].plot(
        r_w.time_th_ms, r_w.rwall_force_kn, color="#0f172a", lw=2.2, label="OpenCourant FEA"
    )
    axes[0, 1].plot(
        p_w.time_th_ms,
        p_w.rwall_force_kn,
        color="#dc2626",
        lw=2.0,
        ls="--",
        label="Armadillo Surrogate",
    )
    axes[0, 1].set_title(
        f"Worst Unseen ID Force ({worst.run_id})\n"
        f"CORA = {worst.force_cora.overall:.3f} | ISO 18571 = {worst.force_iso18571.overall:.3f} | "
        f"RMSE = {worst.nodal_rmse_mm:.2f} mm | vM MAE = {worst.von_mises_mae_mpa:.1f} MPa",
        fontsize=9.5,
        fontweight="bold",
    )
    axes[0, 1].set_xlabel("Time (ms)")
    axes[0, 1].set_ylabel("Rigid-Wall Force (kN)")
    axes[0, 1].legend(fontsize=8.5, frameon=True)
    axes[0, 1].grid(alpha=0.3)

    # Panel 3 (Bottom-Left): Internal Energy Absorption (Best & Worst)
    axes[1, 0].plot(
        r_b.time_th_ms, r_b.internal_energy_j * 1e-3, color="#0f766e", lw=2.2, label="FEA (Best)"
    )
    axes[1, 0].plot(
        p_b.time_th_ms,
        p_b.internal_energy_j * 1e-3,
        color="#14b8a6",
        lw=2.0,
        ls="--",
        label=f"Surrogate Best (ISO {best.energy_iso18571.overall:.3f})",
    )
    axes[1, 0].plot(
        r_w.time_th_ms, r_w.internal_energy_j * 1e-3, color="#7c2d12", lw=2.2, label="FEA (Worst)"
    )
    axes[1, 0].plot(
        p_w.time_th_ms,
        p_w.internal_energy_j * 1e-3,
        color="#f97316",
        lw=2.0,
        ls="--",
        label=f"Surrogate Worst (ISO {worst.energy_iso18571.overall:.3f})",
    )
    axes[1, 0].set_title(
        "Internal Energy Absorption — Best vs Worst Unseen ID", fontsize=9.5, fontweight="bold"
    )
    axes[1, 0].set_xlabel("Time (ms)")
    axes[1, 0].set_ylabel("Internal Energy (kJ)")
    axes[1, 0].legend(fontsize=8, frameon=True)
    axes[1, 0].grid(alpha=0.3)

    # Panel 4 (Bottom-Right): Per-Run Intact 3D RMSE (mm) & von Mises MAE (MPa) across all ID tests
    x = np.arange(len(id_results))
    rmses = [r.nodal_rmse_mm for r in id_results]
    vms = [r.von_mises_mae_mpa for r in id_results]
    ax_l = axes[1, 1]
    ax_r = ax_l.twinx()
    b1 = ax_l.bar(
        x - 0.19, rmses, width=0.36, color="#2563eb", alpha=0.88, label="Intact 3D RMSE (mm)"
    )
    b2 = ax_r.bar(
        x + 0.19, vms, width=0.36, color="#d97706", alpha=0.85, label="von Mises MAE (MPa)"
    )
    ax_l.axhline(float(np.mean(rmses)), color="#1d4ed8", ls=":", lw=1.3)
    ax_r.axhline(float(np.mean(vms)), color="#b45309", ls=":", lw=1.3)
    ax_l.set_xticks(x)
    ax_l.set_xticklabels(
        [r.run_id.replace("run_", "#").replace("_test_id", "") for r in id_results], fontsize=7.5
    )
    ax_l.set_ylabel("Intact 3D Nodal RMSE (mm)", color="#1d4ed8")
    ax_r.set_ylabel("von Mises Stress MAE (MPa)", color="#b45309")
    ax_l.set_title(
        f"All Held-Out ID Runs (n={len(id_results)}): Mean RMSE = {float(np.mean(rmses)):.2f} mm | "
        f"Mean vM MAE = {float(np.mean(vms)):.1f} MPa",
        fontsize=9.5,
        fontweight="bold",
    )
    ax_l.grid(axis="y", alpha=0.25)
    ax_l.legend(
        [b1, b2], ["Intact 3D RMSE (mm)", "von Mises MAE (MPa)"], fontsize=8, loc="upper right"
    )

    fig.suptitle(
        "Unseen In-Distribution Evaluation: Best/Worst Rigid-Wall Forces, Energy, 3D Displacement & von Mises Stress",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_scaling_law(
    history: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot 2x2 data scaling law & bifurcation-capture curves across training batch sizes N."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        return output_path

    ns = np.array([int(h["n_train"]) for h in history], dtype=np.float64)
    mean_rmse = np.array([float(h["id_mean_rmse_mm"]) for h in history], dtype=np.float64)
    med_rmse = np.array([float(h["id_median_rmse_mm"]) for h in history], dtype=np.float64)
    best_rmse = np.array([float(h["id_best_rmse_mm"]) for h in history], dtype=np.float64)
    worst_rmse = np.array([float(h["id_worst_rmse_mm"]) for h in history], dtype=np.float64)
    mean_vm = np.array([float(h["id_mean_vm_mae_mpa"]) for h in history], dtype=np.float64)
    best_vm = np.array([float(h["id_best_vm_mae_mpa"]) for h in history], dtype=np.float64)
    cora = np.array([float(h["id_mean_force_cora"]) for h in history], dtype=np.float64)
    worst_cora = np.array([float(h["id_worst_force_cora"]) for h in history], dtype=np.float64)
    f_iso = np.array([float(h["id_mean_force_iso"]) for h in history], dtype=np.float64)
    e_iso = np.array([float(h["id_mean_energy_iso"]) for h in history], dtype=np.float64)
    stages = [str(h.get("stage", "sobol")) for h in history]

    # Identify first active-learning batch index if present
    al_start_n: float | None = None
    for h in history:
        if "active" in str(h.get("stage", "")).lower():
            al_start_n = float(h["n_train"])
            break

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=175)

    def _style_x(ax: Any) -> None:
        ax.set_xscale("log", base=2)
        ax.set_xticks(ns)
        ax.set_xticklabels([str(int(n)) for n in ns], fontsize=9)
        ax.set_xlabel("Training Runs N (5 mm OpenCourant Explicit FEA)")
        ax.margins(y=0.15)
        ax.grid(True, which="both", alpha=0.28)
        if al_start_n is not None and len(ns) >= 2:
            prev_n = max([n for n in ns if n < al_start_n], default=al_start_n * 0.8)
            boundary = float(np.sqrt(prev_n * al_start_n))
            ax.axvspan(boundary, ns[-1] * 1.08, color="#fef3c7", alpha=0.35, zorder=0)
            ax.axvline(boundary, color="#d97706", ls="--", lw=1.2, alpha=0.8)

    # Panel 1: 3D Displacement RMSE Scaling Law (with power-law fit)
    ax = axes[0, 0]
    _style_x(ax)
    ax.plot(ns, mean_rmse, "o-", color="#1d4ed8", lw=2.3, ms=6.5, label="Mean ID 3D RMSE (n=16)")
    ax.plot(ns, med_rmse, "s--", color="#0ea5e9", lw=1.8, ms=5.5, label="Median ID 3D RMSE")
    ax.plot(ns, best_rmse, "^:", color="#059669", lw=1.6, ms=5.5, label="Best ID Run RMSE")
    if len(ns) >= 2 and np.all(mean_rmse > 0):
        slope, intercept = np.polyfit(np.log(ns), np.log(mean_rmse), 1)
        n_fit = np.geomspace(ns[0], ns[-1], 60)
        ax.plot(
            n_fit,
            np.exp(intercept) * (n_fit**slope),
            color="#1e3a8a",
            ls="-.",
            lw=1.3,
            alpha=0.75,
            label=f"Power-law fit: N^{slope:.2f}",
        )
    for n_val, y_val in zip(ns, mean_rmse, strict=True):
        ax.annotate(
            f"{y_val:.2f}",
            (n_val, y_val),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8,
            fontweight="bold",
            color="#1e3a8a",
        )
    ax.set_ylabel("Intact 3D Nodal RMSE (mm)")
    ax.set_title("3D Displacement Scaling Law (12D Parametric Crash Space)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right", frameon=True)

    # Panel 2: von Mises Stress MAE Scaling Law
    ax = axes[0, 1]
    _style_x(ax)
    ax.plot(ns, mean_vm, "o-", color="#b45309", lw=2.3, ms=6.5, label="Mean ID von Mises MAE (n=16)")
    ax.plot(ns, best_vm, "^--", color="#ea580c", lw=1.7, ms=5.5, label="Best ID Run vM MAE")
    if len(ns) >= 2 and np.all(mean_vm > 0):
        slope_v, intercept_v = np.polyfit(np.log(ns), np.log(mean_vm), 1)
        n_fit = np.geomspace(ns[0], ns[-1], 60)
        ax.plot(
            n_fit,
            np.exp(intercept_v) * (n_fit**slope_v),
            color="#7c2d12",
            ls="-.",
            lw=1.3,
            alpha=0.75,
            label=f"Power-law fit: N^{slope_v:.2f}",
        )
    for n_val, y_val in zip(ns, mean_vm, strict=True):
        ax.annotate(
            f"{y_val:.1f}",
            (n_val, y_val),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8,
            fontweight="bold",
            color="#7c2d12",
        )
    ax.set_ylabel("Intact von Mises Stress MAE (MPa)")
    ax.set_title("von Mises Stress Field Scaling Law (600 MPa Flow Envelope)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right", frameon=True)

    # Panel 3: Rigid-Wall Force CORA, ISO 18571 & Internal Energy ISO 18571
    ax = axes[1, 0]
    _style_x(ax)
    ax.plot(ns, e_iso, "o-", color="#0f766e", lw=2.2, ms=6, label="Internal Energy ISO 18571")
    ax.plot(ns, cora, "s-", color="#059669", lw=2.2, ms=6, label="Rigid-Wall Force CORA")
    ax.plot(ns, f_iso, "D--", color="#2563eb", lw=1.9, ms=5.5, label="Rigid-Wall Force ISO 18571")
    ax.axhline(0.80, color="#dc2626", ls=":", lw=1.2, alpha=0.75, label="ISO/CORA Good Threshold (0.80)")
    ax.set_ylim(max(0.45, float(np.min(f_iso)) - 0.08), 1.02)
    ax.set_ylabel("Objective Correlation Score (0–1)")
    ax.set_title("Force-Pulse & Energy Correlation vs Training Dataset Size", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8, loc="lower right", frameon=True)

    # Panel 4: Bifurcation & Bottoming-Out Tail Capture
    ax_l = axes[1, 1]
    _style_x(ax_l)
    ax_r = ax_l.twinx()
    l1 = ax_l.plot(
        ns, worst_rmse, "o-", color="#dc2626", lw=2.2, ms=6.5, label="Worst Bifurcation Run 3D RMSE (mm)"
    )
    l2 = ax_r.plot(
        ns, worst_cora, "s--", color="#7c3aed", lw=2.1, ms=6, label="Worst Bottoming-Out Force CORA"
    )
    for n_val, y_val in zip(ns, worst_rmse, strict=True):
        ax_l.annotate(
            f"{y_val:.1f}mm",
            (n_val, y_val),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=7.8,
            color="#991b1b",
            fontweight="bold",
        )
    ax_l.set_ylabel("Worst-Case ID 3D RMSE (mm)", color="#dc2626")
    ax_r.set_ylabel("Worst-Case ID Force CORA", color="#7c3aed")
    ax_r.set_ylim(max(0.40, float(np.min(worst_cora)) - 0.08), 1.02)
    ax_l.set_title(
        "Tail & Bifurcation Capture (Shaded = Active Bifurcation Sampling)",
        fontsize=10,
        fontweight="bold",
    )
    lines = l1 + l2
    ax_l.legend(lines, [ln.get_label() for ln in lines], fontsize=8, loc="center right", frameon=True)

    stage_note = " -> ".join(f"{int(n)} ({s})" for n, s in zip(ns, stages, strict=True))
    fig.suptitle(
        f"Data Scaling & Bifurcation Active Learning on 5 mm OpenCourant FEA\nBatches: {stage_note}",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path
