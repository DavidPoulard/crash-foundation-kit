"""CORA (Correlation and Analysis) objective curve rating for CAE-to-test / FEA-to-AI validation."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from cfk.eval.iso18571 import _corridor_score, _phase_shift_and_score
from cfk.schemas import CORAScore


def compute_cora(
    ref: NDArray[np.float64],
    pred: NDArray[np.float64],
    corridor_weight: float = 0.5,
) -> CORAScore:
    """Compute CORA-style composite rating combining corridor and cross-correlation sub-metrics."""
    ref_arr = np.asarray(ref, dtype=np.float64)
    pred_arr = np.asarray(pred, dtype=np.float64)
    if ref_arr.shape != pred_arr.shape or ref_arr.ndim != 1 or len(ref_arr) < 4:
        raise ValueError("ref and pred must be 1D arrays of equal length >= 4")

    c_score = _corridor_score(ref_arr, pred_arr, a0=0.05, b0=0.50)

    # Cross-correlation sub-ratings: progression (shape), phase (lag), size (area/energy)
    best_lag, phase_r = _phase_shift_and_score(ref_arr, pred_arr, eps_p_star=0.20)
    n = len(ref_arr)
    if best_lag > 0:
        r_al, p_al = ref_arr[best_lag:], pred_arr[: n - best_lag]
    elif best_lag < 0:
        r_al, p_al = ref_arr[: n + best_lag], pred_arr[-best_lag:]
    else:
        r_al, p_al = ref_arr, pred_arr

    denom = float(np.linalg.norm(r_al) * np.linalg.norm(p_al))
    prog_r = (
        float(np.clip((np.dot(r_al, p_al) / denom + 1.0) / 2.0, 0.0, 1.0)) if denom > 1e-12 else 1.0
    )

    r_sq = float(np.dot(r_al, r_al))
    p_sq = float(np.dot(p_al, p_al))
    size_r = 1.0 if max(r_sq, p_sq) < 1e-12 else float(min(r_sq, p_sq) / max(r_sq, p_sq))

    cc_score = 0.5 * prog_r + 0.25 * phase_r + 0.25 * size_r
    overall = float(
        np.clip(corridor_weight * c_score + (1.0 - corridor_weight) * cc_score, 0.0, 1.0)
    )

    return CORAScore(
        overall=round(overall, 4),
        corridor=round(c_score, 4),
        cross_correlation=round(cc_score, 4),
    )
