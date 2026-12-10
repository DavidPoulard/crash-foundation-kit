"""ISO/TS 18571 objective time-history correlation metric for automotive crashworthiness.

Implements the four ISO/TS 18571 sub-ratings:
  - Corridor rating (E_C, weight 0.4)
  - Phase rating    (E_P, weight 0.2)
  - Magnitude rating(E_M, weight 0.2)
  - Slope rating    (E_S, weight 0.2)

Overall score: R = 0.4 * E_C + 0.2 * E_P + 0.2 * E_M + 0.2 * E_S in [0, 1].
Grades: Excellent (>0.94), Good (>0.80), Fair (>0.58), Poor (<=0.58).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, filtfilt

from cfk.schemas import ISO18571Score


def _apply_sae_cfc_filter(
    signal: NDArray[np.float64],
    time_ms: NDArray[np.float64],
    cfc_hz: float = 100.0,
) -> NDArray[np.float64]:
    """Apply a zero-phase 4th-order Butterworth low-pass filter (SAE J211 CFC-60 ~ 100 Hz)."""
    if len(signal) < 15:
        return signal
    dt_s = float(np.median(np.diff(time_ms))) * 1e-3
    if dt_s <= 0.0:
        return signal
    fs = 1.0 / dt_s
    wn = cfc_hz / (0.5 * fs)
    if not (0.01 < wn < 0.95):
        return signal
    b, a = butter(2, wn, btype="low")
    return np.asarray(filtfilt(b, a, signal), dtype=np.float64)


def _grade_iso18571(score: float) -> Literal["Excellent", "Good", "Fair", "Poor"]:
    if score > 0.94:
        return "Excellent"
    if score > 0.80:
        return "Good"
    if score > 0.58:
        return "Fair"
    return "Poor"


def _corridor_score(
    ref: NDArray[np.float64],
    pred: NDArray[np.float64],
    a0: float = 0.05,
    b0: float = 0.50,
) -> float:
    ref_peak = float(np.max(np.abs(ref)))
    if ref_peak < 1e-12:
        return 1.0 if float(np.max(np.abs(pred))) < 1e-12 else 0.0

    delta_i = a0 * ref_peak
    delta_o = b0 * ref_peak
    err = np.abs(ref - pred)

    point_scores = np.zeros_like(err)
    inside_inner = err <= delta_i
    between = (err > delta_i) & (err < delta_o)
    point_scores[inside_inner] = 1.0
    point_scores[between] = ((delta_o - err[between]) / (delta_o - delta_i)) ** 2
    return float(np.mean(point_scores))


def _phase_shift_and_score(
    ref: NDArray[np.float64],
    pred: NDArray[np.float64],
    eps_p_star: float = 0.20,
) -> tuple[int, float]:
    """Find optimal time-shift lag maximizing normalized cross-correlation (within +/- 20% length)."""
    n = len(ref)
    max_lag = max(1, int(eps_p_star * n))
    best_lag = 0
    best_corr = -np.inf

    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            r_seg = ref[lag:]
            p_seg = pred[: n - lag]
        else:
            r_seg = ref[: n + lag]
            p_seg = pred[-lag:]
        denom = float(np.linalg.norm(r_seg) * np.linalg.norm(p_seg))
        corr = float(np.dot(r_seg, p_seg) / denom) if denom > 1e-12 else 0.0
        if corr > best_corr:
            best_corr = corr
            best_lag = lag

    e_p = 0.0 if abs(best_lag) >= max_lag else max(0.0, 1.0 - abs(best_lag) / float(max_lag))
    return best_lag, float(e_p)


def _align_signals(
    ref: NDArray[np.float64],
    pred: NDArray[np.float64],
    lag: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    n = len(ref)
    if lag > 0:
        return ref[lag:], pred[: n - lag]
    if lag < 0:
        return ref[: n + lag], pred[-lag:]
    return ref, pred


def compute_iso18571(
    ref: NDArray[np.float64],
    pred: NDArray[np.float64],
    time_ms: NDArray[np.float64] | None = None,
) -> ISO18571Score:
    """Compute ISO/TS 18571 objective correlation score between reference and predicted curves."""
    ref_arr = np.asarray(ref, dtype=np.float64)
    pred_arr = np.asarray(pred, dtype=np.float64)
    if ref_arr.shape != pred_arr.shape or ref_arr.ndim != 1 or len(ref_arr) < 4:
        raise ValueError("ref and pred must be 1D arrays of equal length >= 4")

    # 1. Corridor rating (unshifted)
    e_c = _corridor_score(ref_arr, pred_arr, a0=0.05, b0=0.50)

    # 2. Phase rating + phase-aligned signals for magnitude & slope
    best_lag, e_p = _phase_shift_and_score(ref_arr, pred_arr, eps_p_star=0.20)
    r_al, p_al = _align_signals(ref_arr, pred_arr, best_lag)

    # 3. Magnitude rating (relative L2 error on phase-aligned signals)
    r_norm = float(np.linalg.norm(r_al))
    if r_norm < 1e-12:
        e_m = 1.0 if float(np.linalg.norm(p_al)) < 1e-12 else 0.0
    else:
        eps_m = float(np.linalg.norm(p_al - r_al) / r_norm)
        eps_m_star = 0.50
        e_m = max(0.0, 1.0 - eps_m / eps_m_star)

    # 4. Slope rating (first derivative relative error; SAE J211 CFC-60 filtered when time_ms given)
    if time_ms is not None and len(time_ms) == len(ref_arr):
        t_al = (
            time_ms[best_lag:]
            if best_lag > 0
            else (time_ms[: len(ref_arr) + best_lag] if best_lag < 0 else time_ms)
        )
        r_s = _apply_sae_cfc_filter(r_al, t_al, cfc_hz=100.0)
        p_s = _apply_sae_cfc_filter(p_al, t_al, cfc_hz=100.0)
        dr = np.gradient(r_s, t_al)
        dp = np.gradient(p_s, t_al)
    else:
        dr = np.gradient(r_al)
        dp = np.gradient(p_al)

    dr_norm = float(np.linalg.norm(dr))
    if dr_norm < 1e-12:
        e_s = 1.0 if float(np.linalg.norm(dp)) < 1e-12 else 0.0
    else:
        eps_s = float(np.linalg.norm(dp - dr) / dr_norm)
        eps_s_star = 2.0
        e_s = max(0.0, 1.0 - eps_s / eps_s_star)

    overall = float(np.clip(0.4 * e_c + 0.2 * e_p + 0.2 * e_m + 0.2 * e_s, 0.0, 1.0))
    return ISO18571Score(
        overall=round(overall, 4),
        corridor=round(e_c, 4),
        phase=round(e_p, 4),
        magnitude=round(e_m, 4),
        slope=round(e_s, 4),
        grade=_grade_iso18571(overall),
    )
