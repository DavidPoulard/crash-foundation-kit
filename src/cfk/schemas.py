"""Pydantic v2 data contracts for DoE generation, solver QA, tokenization, and physics evaluation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class GeometryConfig(BaseModel):
    """Parametric geometry dimensions for the multi-part crash-box assembly (mm)."""

    box_length_mm: float = Field(default=240.0, gt=50.0)
    box_width_mm: float = Field(default=80.0, gt=20.0)
    box_height_mm: float = Field(default=60.0, gt=20.0)
    beam_length_mm: float = Field(default=180.0, gt=60.0)
    beam_height_mm: float = Field(default=70.0, gt=20.0)
    element_size_mm: float = Field(default=10.0, gt=2.0)
    n_triggers: int = Field(default=2, ge=0, le=6)
    trigger_depth_mm: float = Field(default=3.0, ge=0.0, le=12.0)


class ParameterBounds(BaseModel):
    """Physical parameter bounds for DoE sampling (geometry, plasticity, fracture, forming, impact)."""

    box_thickness_mm: tuple[float, float] = (1.4, 2.4)
    beam_thickness_mm: tuple[float, float] = (1.6, 2.8)
    yield_stress_mpa: tuple[float, float] = (220.0, 460.0)
    hardening_modulus_mpa: tuple[float, float] = (400.0, 950.0)
    biquad_c2_shear: tuple[float, float] = (0.34, 0.55)
    biquad_c3_uniaxial: tuple[float, float] = (0.30, 0.50)
    biquad_c4_plane_strain: tuple[float, float] = (0.22, 0.36)
    forming_thinning_max: tuple[float, float] = (0.0, 0.05)
    tailor_tempered_gradient: tuple[float, float] = (0.0, 0.0)
    weld_failure_force_kn: tuple[float, float] = (10.0, 18.0)
    impact_velocity_ms: tuple[float, float] = (10.0, 13.5)
    impact_angle_deg: tuple[float, float] = (0.0, 3.0)
    impactor_mass_kg: tuple[float, float] = (70.0, 110.0)

    @field_validator("*")
    @classmethod
    def check_bounds(cls, v: tuple[float, float]) -> tuple[float, float]:
        low, high = v
        if low > high:
            raise ValueError(f"Lower bound {low} exceeds upper bound {high}")
        return v


class OODRegimeConfig(BaseModel):
    """Definition of an out-of-distribution stress-test or active-learning regime."""

    name: str
    description: str
    overrides: dict[str, tuple[float, float]]
    n_samples: int | None = None


class DoEConfig(BaseModel):
    """Top-level configuration for a crashworthiness DoE campaign."""

    experiment_name: str = "crashbox_v1"
    seed: int = 42
    n_id_samples: int = Field(default=60, ge=1)
    n_ood_per_regime: int = Field(default=5, ge=0)
    t_end_ms: float = Field(default=45.0, gt=1.0)
    dt_anim_ms: float = Field(default=5.0, gt=0.1)
    dt_th_ms: float = Field(default=0.2, gt=0.01)
    geometry: GeometryConfig = Field(default_factory=GeometryConfig)
    id_bounds: ParameterBounds = Field(default_factory=ParameterBounds)
    ood_regimes: list[OODRegimeConfig] = Field(default_factory=list)


class SimulationParameters(BaseModel):
    """Concrete physical parameters for a single crash simulation run."""

    run_id: str
    split: Literal["train_id", "test_id", "ood"]
    regime: str = "id"
    box_thickness_mm: float
    beam_thickness_mm: float
    yield_stress_mpa: float
    hardening_modulus_mpa: float
    biquad_c2_shear: float = 0.42
    biquad_c3_uniaxial: float = 0.36
    biquad_c4_plane_strain: float = 0.26
    forming_thinning_max: float = 0.0
    tailor_tempered_gradient: float = 0.0
    weld_failure_force_kn: float
    impact_velocity_ms: float
    impact_angle_deg: float
    impactor_mass_kg: float


class QAThresholds(BaseModel):
    """Industrial explicit-dynamics solver QA acceptance criteria."""

    max_hourglass_energy_ratio: float = Field(default=0.05, gt=0.0, lt=1.0)
    max_energy_error_pct: float = Field(default=5.0, gt=0.0, lt=50.0)
    max_added_mass_ratio: float = Field(default=0.02, gt=0.0, lt=0.5)
    min_completion_ratio: float = Field(default=0.98, gt=0.0, le=1.0)


class SolverQAResult(BaseModel):
    """Automated quality-assurance verdict for a single explicit FEA run."""

    run_id: str
    passed: bool
    normal_termination: bool
    completion_ratio: float
    max_hourglass_ratio: float
    max_abs_energy_error_pct: float
    added_mass_ratio: float
    has_nan: bool
    reasons: list[str] = Field(default_factory=list)


class ISO18571Score(BaseModel):
    """ISO/TS 18571 objective time-history correlation rating."""

    overall: float
    corridor: float
    phase: float
    magnitude: float
    slope: float
    grade: Literal["Excellent", "Good", "Fair", "Poor"]


class CORAScore(BaseModel):
    """CORA-style corridor and cross-correlation rating."""

    overall: float
    corridor: float
    cross_correlation: float


class CrashKPIs(BaseModel):
    """Standard automotive crashworthiness structural KPIs."""

    max_intrusion_mm: float
    peak_crushing_force_kn: float
    mean_crushing_force_kn: float
    crush_force_efficiency: float
    absorbed_energy_kj: float
    specific_energy_absorption_kj_kg: float
    failed_weld_fraction: float
    ductile_fracture_fraction: float = 0.0
    deformation_mode: Literal[
        "axial_folding", "global_buckling", "weld_unzipping", "ductile_tearing"
    ]


class PhysicsAuditResult(BaseModel):
    """Physics-consistency checks on ML surrogate field predictions."""

    passed: bool
    negative_plastic_strain_fraction: float
    stress_yield_violation_fraction: float
    damage_monotonicity_violation_fraction: float = 0.0
    backing_plate_drift_mm: float
    max_element_stretch_ratio: float
    warnings: list[str] = Field(default_factory=list)


class RunEvaluationResult(BaseModel):
    """Complete evaluation of a predicted trajectory against reference FEA."""

    run_id: str
    split: str
    regime: str
    nodal_rmse_mm: float
    nodal_max_error_mm: float
    plastic_strain_mae: float
    von_mises_mae_mpa: float
    intrusion_abs_error_mm: float
    pcf_rel_error_pct: float
    sea_rel_error_pct: float
    force_iso18571: ISO18571Score
    force_cora: CORAScore
    energy_iso18571: ISO18571Score
    ref_kpis: CrashKPIs
    pred_kpis: CrashKPIs
    mode_match: bool
    physics_audit: PhysicsAuditResult
    epistemic_uncertainty_mm: float = 0.0
    escalate_to_fea: bool = False
