"""Crashworthiness physics evaluation suite (ISO/TS 18571, CORA, KPIs, physics audit, mode shift, OOD)."""

from cfk.eval.cora import compute_cora
from cfk.eval.iso18571 import compute_iso18571
from cfk.eval.kpis import compute_crash_kpis
from cfk.eval.mode_shift import ModeShiftDetector
from cfk.eval.ood import evaluate_predictions, summarize_by_regime
from cfk.eval.physics_audit import audit_predicted_physics

__all__ = [
    "ModeShiftDetector",
    "audit_predicted_physics",
    "compute_cora",
    "compute_crash_kpis",
    "compute_iso18571",
    "evaluate_predictions",
    "summarize_by_regime",
]
