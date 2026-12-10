"""Quasi-random Sobol DoE sampler with explicit ID/OOD regime splits."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from scipy.stats import qmc

from cfk.mesh.crashbox_assembly import AssemblyMesh, build_crashbox_assembly
from cfk.mesh.radioss_writer import write_radioss_deck
from cfk.schemas import DoEConfig, ParameterBounds, SimulationParameters

PARAM_FIELDS: tuple[str, ...] = (
    "box_thickness_mm",
    "beam_thickness_mm",
    "yield_stress_mpa",
    "hardening_modulus_mpa",
    "biquad_c2_shear",
    "biquad_c3_uniaxial",
    "biquad_c4_plane_strain",
    "forming_thinning_max",
    "tailor_tempered_gradient",
    "weld_failure_force_kn",
    "impact_velocity_ms",
    "impact_angle_deg",
    "impactor_mass_kg",
)


def load_doe_config(config_path: Path) -> DoEConfig:
    """Load and validate a YAML DoE configuration file."""
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return DoEConfig.model_validate(raw)


def _sample_unit_cube(n_samples: int, dim: int, seed: int) -> np.ndarray:
    """Draw low-discrepancy Sobol points in [0, 1]^dim (handles arbitrary n_samples)."""
    if n_samples <= 0:
        return np.empty((0, dim), dtype=np.float64)
    power = max(1, math.ceil(math.log2(max(2, n_samples))))
    engine = qmc.Sobol(d=dim, scramble=True, seed=seed)
    pts = engine.random_base2(m=power)[:n_samples]
    return np.asarray(pts, dtype=np.float64)


def _scale_samples(unit_pts: np.ndarray, bounds: ParameterBounds) -> np.ndarray:
    lows = np.array([getattr(bounds, f)[0] for f in PARAM_FIELDS], dtype=np.float64)
    highs = np.array([getattr(bounds, f)[1] for f in PARAM_FIELDS], dtype=np.float64)
    return lows + unit_pts * (highs - lows)


def sample_doe_parameters(
    cfg: DoEConfig,
    test_id_fraction: float = 0.2,
) -> list[SimulationParameters]:
    """Generate physically balanced ID samples (train/test) plus OOD stress-test regimes."""
    samples: list[SimulationParameters] = []
    run_counter = 0

    # 1. In-distribution Sobol samples
    unit_id = _sample_unit_cube(cfg.n_id_samples, len(PARAM_FIELDS), seed=cfg.seed)
    scaled_id = _scale_samples(unit_id, cfg.id_bounds)
    n_test = max(1, round(cfg.n_id_samples * test_id_fraction)) if cfg.n_id_samples >= 4 else 0
    n_train = cfg.n_id_samples - n_test

    for idx, row in enumerate(scaled_id):
        split: Literal["train_id", "test_id", "ood"] = "train_id" if idx < n_train else "test_id"
        params = SimulationParameters(
            run_id=f"run_{run_counter:04d}_{split}",
            split=split,
            regime="id",
            **{f: round(float(row[i]), 4) for i, f in enumerate(PARAM_FIELDS)},
        )
        samples.append(params)
        run_counter += 1

    # 2. Out-of-distribution & active-learning regime samples
    for r_idx, regime in enumerate(cfg.ood_regimes):
        n_reg = regime.n_samples if regime.n_samples is not None else cfg.n_ood_per_regime
        if n_reg <= 0:
            continue
        merged_bounds_dict = cfg.id_bounds.model_dump()
        for key, val in regime.overrides.items():
            if key not in merged_bounds_dict:
                raise ValueError(f"Unknown parameter '{key}' in OOD regime '{regime.name}'")
            merged_bounds_dict[key] = tuple(val)
        ood_bounds = ParameterBounds.model_validate(merged_bounds_dict)

        unit_ood = _sample_unit_cube(n_reg, len(PARAM_FIELDS), seed=cfg.seed + 1000 * (r_idx + 1))
        scaled_ood = _scale_samples(unit_ood, ood_bounds)

        for row in scaled_ood:
            params = SimulationParameters(
                run_id=f"run_{run_counter:04d}_{regime.name}",
                split="ood",
                regime=regime.name,
                **{f: round(float(row[i]), 4) for i, f in enumerate(PARAM_FIELDS)},
            )
            samples.append(params)
            run_counter += 1

    return samples


def generate_doe_campaign(
    cfg: DoEConfig,
    output_dir: Path,
) -> tuple[AssemblyMesh, list[SimulationParameters]]:
    """Build the shared assembly mesh, sample DoE parameters, and emit all OpenCourant decks."""
    output_dir.mkdir(parents=True, exist_ok=True)
    mesh = build_crashbox_assembly(cfg.geometry)
    samples = sample_doe_parameters(cfg)

    for params in samples:
        run_dir = output_dir / params.run_id
        write_radioss_deck(mesh=mesh, params=params, doe_cfg=cfg, run_dir=run_dir)

    manifest = {
        "experiment_name": cfg.experiment_name,
        "n_runs": len(samples),
        "n_nodes": mesh.n_nodes,
        "n_elements": mesh.n_elements,
        "n_connectors": mesh.n_connectors,
        "config": cfg.model_dump(),
        "runs": [s.model_dump() for s in samples],
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return mesh, samples
