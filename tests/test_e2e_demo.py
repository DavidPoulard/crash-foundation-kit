"""End-to-end integration test covering DoE -> Zarr -> Geodesic Tokens -> Surrogate -> Eval -> Report."""

from pathlib import Path

from typer.testing import CliRunner

from cfk.cli import app
from cfk.io.zarr_store import load_dataset_zarr

runner = CliRunner()


def test_cli_demo_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "demo_out"
    res = runner.invoke(app, ["demo", "--output-dir", str(out_dir), "--n-id", "12", "--n-ood", "2"])
    assert res.exit_code == 0, res.output

    # Verify all key artifacts were created
    assert (out_dir / "dataset.zarr").exists()
    assert (out_dir / "qa_summary.json").exists()
    assert (out_dir / "report" / "report.html").exists()
    assert (out_dir / "report" / "report.md").exists()
    assert (out_dir / "report" / "eval_metrics.json").exists()
    assert (out_dir / "report" / "geodesic_patches_and_connectors.png").exists()
    assert (out_dir / "report" / "forming_to_crash_state.png").exists()
    assert (out_dir / "report" / "biquad_triaxiality_loci.png").exists()
    assert (out_dir / "report" / "fea_vs_surrogate_3d.png").exists()
    assert (out_dir / "report" / "id_vs_ood_benchmark.png").exists()

    # Verify Zarr round-trip integrity including triaxiality, BiQuad damage & forming state
    mesh, trajs = load_dataset_zarr(out_dir / "dataset.zarr")
    assert mesh.n_nodes > 200
    assert len(trajs) == 22  # 12 ID + 5 * 2 OOD
    assert trajs[0].triaxiality is not None
    assert trajs[0].damage is not None
    assert trajs[0].initial_thickness_mm is not None
