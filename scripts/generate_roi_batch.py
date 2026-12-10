"""Generate surgical high-ROI 200-run 5 mm OpenCourant training batches (zero overlap with held-out tests).

Produces deterministic, strictly train-split OpenCourant decks matching the exact 5 mm mesh
and solver cards of `configs/doe_benchmark_100.yaml`:
  - `batch_a` (200 runs, seed=101):
      * 120 dense 12D frontal ID Sobol runs
      *  80 dedicated oblique impact runs (2.5-22.0 deg)
  - `batch_b` (200 runs, seed=202):
      *  80 bifurcation/bottoming-out + mixed oblique runs (0-20 deg, thinner gauge / higher KE)
      *  40 ductile-to-brittle AHSS fracture runs (/FAIL/BIQUAD c2/c3/c4 + high yield)
      *  40 tailor-tempered hot-stamping runs (/INISHE thinning + gradient)
      *  40 flange spotweld strength variability runs
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from cfk.doe.sampler import PARAM_FIELDS, load_doe_config
from cfk.mesh.crashbox_assembly import build_crashbox_assembly
from cfk.mesh.radioss_writer import write_radioss_deck
from cfk.schemas import DoEConfig, ParameterBounds, SimulationParameters


def _sobol_unit(n_samples: int, dim: int, seed: int) -> np.ndarray:
    power = max(1, math.ceil(math.log2(max(2, n_samples))))
    engine = qmc.Sobol(d=dim, scramble=True, seed=seed)
    return np.asarray(engine.random_base2(m=power)[:n_samples], dtype=np.float64)


def _scale(unit_pts: np.ndarray, bounds: ParameterBounds) -> np.ndarray:
    lows = np.array([getattr(bounds, f)[0] for f in PARAM_FIELDS], dtype=np.float64)
    highs = np.array([getattr(bounds, f)[1] for f in PARAM_FIELDS], dtype=np.float64)
    return lows + unit_pts * (highs - lows)


def _merged_bounds(base: ParameterBounds, overrides: dict[str, tuple[float, float]]) -> ParameterBounds:
    d = base.model_dump()
    for k, v in overrides.items():
        if k not in d:
            raise ValueError(f"Unknown parameter override: {k}")
        d[k] = v
    return ParameterBounds.model_validate(d)


def build_batch_specs(batch: str) -> tuple[str, int, list[tuple[str, int, dict[str, tuple[float, float]]]]]:
    """Return (prefix, base_seed, list of (regime_name, count, bound_overrides))."""
    if batch == "batch_a":
        return (
            "roiA",
            101,
            [
                ("id", 120, {}),
                ("active_oblique", 80, {"impact_angle_deg": (2.5, 22.0)}),
            ],
        )
    if batch == "batch_b":
        return (
            "roiB",
            202,
            [
                (
                    "active_bifurcation",
                    80,
                    {
                        "box_thickness_mm": (1.45, 2.05),
                        "impact_velocity_ms": (11.2, 13.5),
                        "impactor_mass_kg": (82.0, 110.0),
                        "impact_angle_deg": (0.0, 20.0),
                    },
                ),
                (
                    "active_brittle_ahss",
                    40,
                    {
                        "yield_stress_mpa": (450.0, 1180.0),
                        "biquad_c2_shear": (0.15, 0.45),
                        "biquad_c3_uniaxial": (0.12, 0.40),
                        "biquad_c4_plane_strain": (0.065, 0.28),
                        "impact_angle_deg": (0.0, 10.0),
                    },
                ),
                (
                    "active_tailor_tempered",
                    40,
                    {
                        "forming_thinning_max": (0.06, 0.25),
                        "tailor_tempered_gradient": (0.25, 0.98),
                        "impact_angle_deg": (0.0, 10.0),
                    },
                ),
                (
                    "active_weak_welds",
                    40,
                    {
                        "weld_failure_force_kn": (1.5, 10.0),
                        "impact_angle_deg": (0.0, 10.0),
                    },
                ),
            ],
        )
    raise ValueError(f"Unsupported batch '{batch}'; expected 'batch_a' or 'batch_b'.")


def generate_batch(cfg: DoEConfig, batch: str, output_dir: Path) -> list[SimulationParameters]:
    """Generate all 200 OpenCourant decks for the requested surgical training batch."""
    prefix, base_seed, strata = build_batch_specs(batch)
    output_dir.mkdir(parents=True, exist_ok=True)
    mesh = build_crashbox_assembly(cfg.geometry)

    samples: list[SimulationParameters] = []
    idx = 0
    for s_idx, (regime_name, count, overrides) in enumerate(strata):
        bounds = _merged_bounds(cfg.id_bounds, overrides)
        unit_pts = _sobol_unit(count, len(PARAM_FIELDS), seed=base_seed + 1000 * (s_idx + 1))
        scaled = _scale(unit_pts, bounds)
        for row in scaled:
            params = SimulationParameters(
                run_id=f"{prefix}_{idx:04d}_{regime_name}",
                split="train_id",
                regime=regime_name,
                **{f: round(float(row[i]), 4) for i, f in enumerate(PARAM_FIELDS)},
            )
            write_radioss_deck(mesh=mesh, params=params, doe_cfg=cfg, run_dir=output_dir / params.run_id)
            samples.append(params)
            idx += 1

    manifest = {
        "batch": batch,
        "n_runs": len(samples),
        "n_nodes": mesh.n_nodes,
        "n_elements": mesh.n_elements,
        "n_connectors": mesh.n_connectors,
        "strata": [(r, n) for r, n, _ in strata],
        "runs": [s.model_dump() for s in samples],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return samples


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate surgical 200-run 5 mm OpenCourant training batch.")
    parser.add_argument("--config", type=Path, default=Path("configs/doe_benchmark_100.yaml"))
    parser.add_argument("--batch", choices=["batch_a", "batch_b"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    cfg = load_doe_config(args.config)
    samples = generate_batch(cfg, args.batch, args.output_dir)
    print(f"Generated {len(samples)} OpenCourant 5 mm decks for {args.batch} -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
