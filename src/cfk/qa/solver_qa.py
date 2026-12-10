"""Automated solver Quality Assurance (QA) for filtering explicit crash datasets.

Large foundation-model pretraining datasets (40k+ runs) fail silently if numerically unstable
runs leak into training. This module enforces standard automotive crash QA gates:
  - Normal solver termination & full time completion
  - Hourglass energy ratio < 5% of internal energy
  - Global energy balance error < 5%
  - Mass scaling added mass ratio < 2%
  - Zero NaN / Inf values in time histories or nodal fields
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from cfk.schemas import QAThresholds, SolverQAResult

_CYCLE_LINE_RE = re.compile(
    r"^\s*CYCLE\s+\d+\s+TIME\s+([+-]?\d+\.\d+E[+-]\d+)\s+.*?"
    r"E-ERR\s+([+-]?\d+\.\d+)%\s+.*?DM/M\s+([+-]?\d+\.\d+E[+-]\d+)",
    re.IGNORECASE,
)


@dataclass
class EngineLogMetrics:
    """Summary metrics extracted from an OpenRadioss/OpenCourant *_0001.out file."""

    normal_termination: bool
    t_final_ms: float
    max_abs_energy_error_pct: float
    max_added_mass_ratio: float
    has_nan: bool


def parse_radioss_engine_log(out_path: Path) -> EngineLogMetrics:
    """Parse an OpenRadioss/OpenCourant engine listing (*_0001.out) for QA diagnostics."""
    text = out_path.read_text(encoding="utf-8", errors="ignore")
    normal_term = "NORMAL TERMINATION" in text.upper()
    has_nan = bool(re.search(r"\b(NAN|INF|INFINITY)\b", text, re.IGNORECASE))

    t_final = 0.0
    max_e_err = 0.0
    max_dm_m = 0.0

    for line in text.splitlines():
        m = _CYCLE_LINE_RE.match(line)
        if m:
            t_val = float(m.group(1))
            e_err = abs(float(m.group(2)))
            dm_m = abs(float(m.group(3)))
            t_final = max(t_final, t_val)
            max_e_err = max(max_e_err, e_err)
            max_dm_m = max(max_dm_m, dm_m)

    return EngineLogMetrics(
        normal_termination=normal_term,
        t_final_ms=t_final,
        max_abs_energy_error_pct=max_e_err,
        max_added_mass_ratio=max_dm_m,
        has_nan=has_nan,
    )


def evaluate_run_qa(
    run_id: str,
    t_end_target_ms: float,
    time_ms: NDArray[np.float64],
    internal_energy_j: NDArray[np.float64],
    kinetic_energy_j: NDArray[np.float64],
    hourglass_energy_j: NDArray[np.float64],
    contact_energy_j: NDArray[np.float64] | None = None,
    normal_termination: bool = True,
    added_mass_ratio: float = 0.0,
    thresholds: QAThresholds | None = None,
) -> SolverQAResult:
    """Evaluate industrial explicit-dynamics QA acceptance gates on a simulation run."""
    cfg = thresholds or QAThresholds()
    reasons: list[str] = []

    arrays = [time_ms, internal_energy_j, kinetic_energy_j, hourglass_energy_j]
    if contact_energy_j is not None:
        arrays.append(contact_energy_j)
    has_nan = any(not np.all(np.isfinite(arr)) for arr in arrays)
    if has_nan:
        reasons.append("Non-finite (NaN/Inf) values detected in solver histories")

    if not normal_termination:
        reasons.append("Solver did not report NORMAL TERMINATION")

    t_final = float(np.nanmax(time_ms)) if len(time_ms) > 0 else 0.0
    completion_ratio = float(t_final / max(t_end_target_ms, 1e-9))
    if completion_ratio < cfg.min_completion_ratio:
        reasons.append(
            f"Incomplete run: completion_ratio={completion_ratio:.3f} < {cfg.min_completion_ratio:.2f}"
        )

    # Hourglass ratio evaluated once meaningful plastic deformation has occurred (IE > 5% of peak IE)
    ie_peak = float(np.nanmax(internal_energy_j)) if len(internal_energy_j) > 0 else 0.0
    active_mask = internal_energy_j > max(1.0, 0.05 * ie_peak)
    if np.any(active_mask):
        hg_ratio = float(
            np.nanmax(
                np.abs(hourglass_energy_j[active_mask])
                / np.maximum(internal_energy_j[active_mask], 1e-6)
            )
        )
    else:
        hg_ratio = 0.0

    if hg_ratio > cfg.max_hourglass_energy_ratio:
        reasons.append(
            f"Excessive hourglass energy: {hg_ratio * 100:.2f}% > {cfg.max_hourglass_energy_ratio * 100:.1f}%"
        )

    # Global energy balance drift relative to initial kinetic energy
    total_e = internal_energy_j + kinetic_energy_j + hourglass_energy_j
    if contact_energy_j is not None:
        total_e = total_e + contact_energy_j
    e0 = (
        float(total_e[0])
        if len(total_e) > 0 and abs(float(total_e[0])) > 1e-6
        else max(ie_peak, 1.0)
    )
    max_energy_err_pct = (
        float(np.nanmax(np.abs(total_e - e0) / abs(e0)) * 100.0) if len(total_e) > 0 else 100.0
    )
    if max_energy_err_pct > cfg.max_energy_error_pct:
        reasons.append(
            f"Energy balance violation: {max_energy_err_pct:.2f}% > {cfg.max_energy_error_pct:.1f}%"
        )

    if added_mass_ratio > cfg.max_added_mass_ratio:
        reasons.append(
            f"Excessive mass scaling: {added_mass_ratio * 100:.2f}% > {cfg.max_added_mass_ratio * 100:.1f}%"
        )

    return SolverQAResult(
        run_id=run_id,
        passed=len(reasons) == 0,
        normal_termination=normal_termination,
        completion_ratio=round(completion_ratio, 4),
        max_hourglass_ratio=round(hg_ratio, 5),
        max_abs_energy_error_pct=round(max_energy_err_pct, 3),
        added_mass_ratio=round(added_mass_ratio, 5),
        has_nan=has_nan,
        reasons=reasons,
    )
