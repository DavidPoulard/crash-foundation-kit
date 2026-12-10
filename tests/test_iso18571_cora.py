"""Analytical unit tests for ISO/TS 18571 and CORA crash time-history correlation metrics."""

import numpy as np

from cfk.eval.cora import compute_cora
from cfk.eval.iso18571 import compute_iso18571


def test_iso18571_and_cora_identity_gives_perfect_score() -> None:
    t = np.linspace(0.0, 40.0, 200)
    sig = 60.0 * np.sin(np.pi * t / 40.0) + 12.0 * np.sin(4.0 * np.pi * t / 40.0)

    iso = compute_iso18571(sig, sig, time_ms=t)
    cora = compute_cora(sig, sig)

    assert iso.overall == 1.0
    assert iso.grade == "Excellent"
    assert cora.overall == 1.0


def test_iso18571_and_cora_degrade_monotonically_with_amplitude_and_phase_error() -> None:
    t = np.linspace(0.0, 40.0, 200)
    ref = 80.0 * np.exp(-(((t - 15.0) / 8.0) ** 2)) + 25.0 * np.sin(np.pi * t / 40.0)

    mild_scale = ref * 1.04
    severe_scale = ref * 1.45
    shifted = np.roll(ref, 18)

    iso_mild = compute_iso18571(ref, mild_scale, time_ms=t)
    iso_severe = compute_iso18571(ref, severe_scale, time_ms=t)
    iso_shift = compute_iso18571(ref, shifted, time_ms=t)

    assert iso_mild.overall > iso_severe.overall
    assert iso_mild.overall > 0.90
    assert iso_severe.overall < 0.75
    assert iso_shift.phase < 0.75

    cora_mild = compute_cora(ref, mild_scale)
    cora_severe = compute_cora(ref, severe_scale)
    assert cora_mild.overall > cora_severe.overall
