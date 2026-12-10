"""Typer CLI entry point for crash-foundation-kit (`cfk`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.table import Table

from cfk.doe.runner import run_doe_batch
from cfk.doe.sampler import generate_doe_campaign, load_doe_config
from cfk.eval.mode_shift import ModeShiftDetector
from cfk.eval.ood import evaluate_predictions, summarize_by_regime
from cfk.io.radioss_ingest import convert_run_outputs, ingest_opencourant_run
from cfk.io.radioss_reader import simulate_physics_trajectory
from cfk.io.zarr_store import load_dataset_zarr, save_dataset_zarr
from cfk.mesh.crashbox_assembly import build_crashbox_assembly
from cfk.qa.solver_qa import evaluate_run_qa
from cfk.schemas import DoEConfig, OODRegimeConfig
from cfk.surrogate.ensemble import FastPatchEnsembleSurrogate
from cfk.tokenize.connector_graph import build_tokenized_assembly
from cfk.viz.report import generate_evaluation_report

app = typer.Typer(
    name="cfk",
    help="crash-foundation-kit: Open-source crashworthiness dataset factory, geodesic tokenizer & physics eval suite.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def generate(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to YAML DoE config")],
    output_dir: Annotated[
        Path, typer.Option("--output-dir", "-o", help="Directory for OpenCourant decks")
    ],
) -> None:
    """Generate parametric OpenCourant/OpenRadioss decks for an ID + OOD DoE campaign."""
    cfg = load_doe_config(config)
    mesh, samples = generate_doe_campaign(cfg, output_dir)
    console.print(
        f"[bold green]Generated {len(samples)} OpenCourant decks[/bold green] in [cyan]{output_dir}[/cyan] "
        f"({mesh.n_nodes} nodes, {mesh.n_elements} quads, {mesh.n_connectors} connectors)."
    )


@app.command()
def run(
    doe_dir: Annotated[Path, typer.Option("--doe-dir", help="Directory created by `cfk generate`")],
    backend: Annotated[
        Literal["docker", "local", "dry_run"],
        typer.Option(
            "--backend",
            help="Execution backend: docker (OrbStack/Docker), local (Linux), or dry_run",
        ),
    ] = "docker",
    max_workers: Annotated[int, typer.Option("--max-workers", help="Parallel simulation jobs")] = 2,
    threads: Annotated[int, typer.Option("--threads", help="OpenMP threads per run")] = 2,
) -> None:
    """Run generated OpenCourant/OpenRadioss decks in parallel."""
    statuses = run_doe_batch(
        doe_dir=doe_dir,
        backend=backend,
        max_workers=max_workers,
        threads_per_run=threads,
    )
    n_ok = sum(1 for s in statuses if s.return_code == 0)
    console.print(
        f"[bold]Batch finished ({backend}):[/bold] {n_ok}/{len(statuses)} runs exited with code 0."
    )


@app.command()
def ingest(
    doe_dir: Annotated[
        Path,
        typer.Option("--doe-dir", help="Directory containing solved OpenCourant run_* folders"),
    ],
    config: Annotated[
        Path, typer.Option("--config", "-c", help="YAML DoE config used to generate the runs")
    ],
    output: Annotated[Path, typer.Option("--output", "-o", help="Output Zarr store path")] = Path(
        "data/real_opencourant.zarr"
    ),
    opencourant_root: Annotated[
        Path | None,
        typer.Option(
            "--opencourant-root",
            help="Optional OpenCourant root to auto-run anim_to_vtk & th_to_csv",
        ),
    ] = None,
) -> None:
    """Ingest OpenCourant solver outputs (A00*.vtk + T01.csv + logs) into a QA-verified Zarr dataset."""
    cfg = load_doe_config(config)
    mesh = build_crashbox_assembly(cfg.geometry)
    run_dirs = sorted(p for p in doe_dir.iterdir() if p.is_dir() and p.name.startswith("run_"))
    if not run_dirs:
        raise typer.BadParameter(f"No run_* directories found in {doe_dir}")

    trajs = []
    qa_map = {}
    for rd in run_dirs:
        if opencourant_root is not None:
            convert_run_outputs(rd, opencourant_root)
        traj = ingest_opencourant_run(rd, mesh, cfg.geometry, dt_anim_ms=cfg.dt_anim_ms)
        qa_res = evaluate_run_qa(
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
        qa_map[traj.params.run_id] = qa_res
        trajs.append(traj)

    passed_n = sum(1 for r in qa_map.values() if r.passed)
    save_dataset_zarr(output, mesh, trajs, qa_map)
    qa_path = output.parent / "qa_summary.json"
    qa_path.write_text(
        json.dumps({k: v.model_dump() for k, v in qa_map.items()}, indent=2) + "\n",
        encoding="utf-8",
    )
    console.print(
        f"[bold green]Ingested {len(trajs)} OpenCourant runs[/bold green] "
        f"(QA passed: {passed_n}/{len(trajs)}) → [cyan]{output}[/cyan]."
    )


@app.command()
def qa(
    dataset: Annotated[Path, typer.Option("--dataset", help="Path to Zarr dataset store")],
    t_end_ms: Annotated[
        float, typer.Option("--t-end-ms", help="Target simulation end time (ms)")
    ] = 45.0,
) -> None:
    """Run automated industrial explicit-dynamics QA checks on a Zarr dataset."""
    _, trajectories = load_dataset_zarr(dataset)
    passed = 0
    for traj in trajectories:
        res = evaluate_run_qa(
            run_id=traj.params.run_id,
            t_end_target_ms=t_end_ms,
            time_ms=traj.time_th_ms,
            internal_energy_j=traj.internal_energy_j,
            kinetic_energy_j=traj.kinetic_energy_j,
            hourglass_energy_j=traj.hourglass_energy_j,
            contact_energy_j=traj.contact_energy_j,
            normal_termination=traj.normal_termination,
            added_mass_ratio=traj.added_mass_ratio,
        )
        if res.passed:
            passed += 1
    console.print(
        f"[bold green]QA Summary:[/bold green] {passed}/{len(trajectories)} runs passed all explicit gates."
    )


@app.command()
def tokenize(
    dataset: Annotated[Path, typer.Option("--dataset", help="Path to Zarr dataset store")],
    target_nodes_per_patch: Annotated[
        int, typer.Option("--patch-size", help="Target nodes per geodesic patch")
    ] = 24,
) -> None:
    """Partition mesh into Armadillo-inspired geodesic patches and explicit connector tokens."""
    mesh, trajectories = load_dataset_zarr(dataset)
    tok = build_tokenized_assembly(mesh, target_nodes_per_patch=target_nodes_per_patch)
    sample_tokens = tok.encode_trajectory_tokens(trajectories[0])
    console.print(
        f"[bold green]Tokenized assembly:[/bold green] {mesh.n_nodes} nodes → "
        f"[cyan]{tok.partition.n_patches} geodesic patches[/cyan] + "
        f"[magenta]{len(tok.connector_tokens)} connector tokens[/magenta] "
        f"(compression ratio: {mesh.n_nodes / tok.partition.n_patches:.1f}x, "
        f"tensor shape: {tuple(sample_tokens['patch_disp_mm'].shape)})."
    )


@app.command()
def demo(
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Output directory for end-to-end demo artifacts"),
    ] = Path("outputs/demo"),
    n_id: Annotated[int, typer.Option("--n-id", help="Number of in-distribution runs")] = 32,
    n_ood: Annotated[int, typer.Option("--n-ood", help="Runs per OOD stress-test regime")] = 4,
) -> None:
    """Run a fast offline analytical smoke test (< 10 s, no solver required)."""
    cfg = DoEConfig(
        experiment_name="crashbox_demo_e2e",
        seed=42,
        n_id_samples=n_id,
        n_ood_per_regime=n_ood,
        t_end_ms=40.0,
        dt_anim_ms=5.0,
        dt_th_ms=0.25,
        ood_regimes=[
            OODRegimeConfig(
                name="ood_oblique_buckling",
                description="Oblique impact inducing global Euler buckling",
                overrides={"impact_angle_deg": (12.0, 19.0)},
            ),
            OODRegimeConfig(
                name="ood_weak_welds",
                description="Degraded spotwelds triggering flange unzipping",
                overrides={"weld_failure_force_kn": (2.2, 4.4)},
            ),
            OODRegimeConfig(
                name="ood_brittle_ahss_fracture",
                description="Press-hardened UHSS (low /FAIL/BIQUAD c4 plane-strain ductility) causing ductile tearing",
                overrides={
                    "yield_stress_mpa": (950.0, 1250.0),
                    "biquad_c2_shear": (0.16, 0.22),
                    "biquad_c3_uniaxial": (0.13, 0.18),
                    "biquad_c4_plane_strain": (0.065, 0.105),
                },
            ),
            OODRegimeConfig(
                name="ood_stamped_tailor_tempered",
                description="Heavy stamping thinning (16-24%) + pre-strain/pre-damage + tailor-tempered hot stamping",
                overrides={
                    "forming_thinning_max": (0.16, 0.24),
                    "tailor_tempered_gradient": (0.75, 1.0),
                    "biquad_c4_plane_strain": (0.13, 0.19),
                },
            ),
            OODRegimeConfig(
                name="ood_thin_high_speed",
                description="Ultra-thin gauge under high-velocity impact",
                overrides={"box_thickness_mm": (0.95, 1.15), "impact_velocity_ms": (17.5, 20.0)},
            ),
        ],
    )

    decks_dir = output_dir / "decks"
    mesh, samples = generate_doe_campaign(cfg, decks_dir)
    console.print(
        f"[bold]1/5 DoE & OpenCourant Decks:[/bold] {len(samples)} decks written "
        f"({mesh.n_nodes} nodes, {mesh.n_elements} quads, {mesh.n_connectors} connectors)."
    )

    # Generate physically consistent crash trajectories & run automated solver QA
    trajectories = [simulate_physics_trajectory(mesh, s, cfg) for s in samples]
    qa_map = {
        t.params.run_id: evaluate_run_qa(
            run_id=t.params.run_id,
            t_end_target_ms=cfg.t_end_ms,
            time_ms=t.time_th_ms,
            internal_energy_j=t.internal_energy_j,
            kinetic_energy_j=t.kinetic_energy_j,
            hourglass_energy_j=t.hourglass_energy_j,
            contact_energy_j=t.contact_energy_j,
            normal_termination=t.normal_termination,
            added_mass_ratio=t.added_mass_ratio,
        )
        for t in trajectories
    }
    valid_trajs = [t for t in trajectories if qa_map[t.params.run_id].passed]
    zarr_path = save_dataset_zarr(output_dir / "dataset.zarr", mesh, valid_trajs, qa_map)
    console.print(
        f"[bold]2/5 Automated QA & Zarr Store:[/bold] {len(valid_trajs)}/{len(trajectories)} runs passed QA → [cyan]{zarr_path}[/cyan]."
    )

    # Armadillo-inspired geodesic patch & connector tokenization
    tokenized = build_tokenized_assembly(mesh, target_nodes_per_patch=24)
    console.print(
        f"[bold]3/5 Armadillo Tokenization:[/bold] {mesh.n_nodes} nodes → "
        f"{tokenized.partition.n_patches} geodesic patches + {len(tokenized.connector_tokens)} connector tokens."
    )

    # Train 5-member patch-ensemble surrogate strictly on train_id runs, evaluate on test_id + OOD
    train_id = [t for t in valid_trajs if t.params.split == "train_id"]
    eval_ref = [t for t in valid_trajs if t.params.split in ("test_id", "ood")]
    surrogate = FastPatchEnsembleSurrogate(n_members=5, seed=cfg.seed).fit(tokenized, train_id)
    pred_batch = surrogate.predict(mesh, tokenized, [t.params for t in eval_ref])

    # Fit PCA mode-shift detector on ID reference trajectories
    mode_detector = ModeShiftDetector(n_components=4).fit(train_id)
    modal_outliers = sum(
        1
        for ref, pred in zip(eval_ref, pred_batch.trajectories, strict=True)
        if mode_detector.compare(ref, pred).is_modal_outlier
    )

    results = evaluate_predictions(
        mesh=mesh,
        ref_trajectories=eval_ref,
        pred_trajectories=pred_batch.trajectories,
        epistemic_uncertainties_mm=pred_batch.epistemic_uncertainties_mm,
    )
    summary = summarize_by_regime(results)
    console.print(
        f"[bold]4/5 Physics Evaluation & OOD Audit:[/bold] evaluated {len(results)} unseen runs "
        f"(PCA modal outliers flagged: {modal_outliers})."
    )

    artifacts = generate_evaluation_report(
        mesh=mesh,
        tokenized=tokenized,
        ref_trajectories=eval_ref,
        pred_trajectories=pred_batch.trajectories,
        results=results,
        summary=summary,
        output_dir=output_dir / "report",
    )
    (output_dir / "qa_summary.json").write_text(
        json.dumps({k: v.model_dump() for k, v in qa_map.items()}, indent=2) + "\n",
        encoding="utf-8",
    )

    # Pretty console benchmark table
    table = Table(title="ID vs OOD Crashworthiness Physics Benchmark")
    table.add_column("Regime", style="cyan")
    table.add_column("RMSE (mm)", justify="right")
    table.add_column("Intrusion Err (mm)", justify="right")
    table.add_column("Force ISO 18571", justify="right")
    table.add_column("CORA", justify="right")
    table.add_column("Mode Match", justify="right")
    table.add_column("Epistemic Unc (mm)", justify="right")
    table.add_column("FEA Escalation", justify="right", style="bold")

    for regime, s in summary.items():
        table.add_row(
            regime,
            f"{s['mean_nodal_rmse_mm']:.2f}",
            f"{s['mean_intrusion_err_mm']:.2f}",
            f"{s['mean_force_iso18571']:.3f}",
            f"{s['mean_force_cora']:.3f}",
            f"{s['mode_accuracy_pct']:.0f}%",
            f"{s['mean_epistemic_unc_mm']:.2f}",
            f"{s['fea_escalation_rate_pct']:.0f}%",
        )
    console.print(table)
    console.print(
        f"[bold green]5/5 Report Ready:[/bold green] open [cyan]{artifacts['html_report']}[/cyan]"
    )
