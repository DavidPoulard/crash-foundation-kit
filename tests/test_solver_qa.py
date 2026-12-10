"""Unit tests for explicit-dynamics automated solver QA gates."""

from pathlib import Path

import numpy as np

from cfk.qa.solver_qa import evaluate_run_qa, parse_radioss_engine_log


def test_solver_qa_passes_clean_energy_balance() -> None:
    t = np.linspace(0.0, 40.0, 200)
    ke = 15000.0 * np.exp(-t / 12.0)
    absorbed = 15000.0 - ke
    hg = 0.02 * absorbed
    ce = 0.03 * absorbed
    ie = absorbed - hg - ce

    res = evaluate_run_qa(
        run_id="clean_run",
        t_end_target_ms=40.0,
        time_ms=t,
        internal_energy_j=ie,
        kinetic_energy_j=ke,
        hourglass_energy_j=hg,
        contact_energy_j=ce,
        normal_termination=True,
        added_mass_ratio=0.004,
    )
    assert res.passed is True
    assert res.max_hourglass_ratio < 0.05
    assert res.max_abs_energy_error_pct < 1.0
    assert res.reasons == []


def test_solver_qa_rejects_hourglass_energy_and_mass_violations() -> None:
    t = np.linspace(0.0, 30.0, 100)  # incomplete wrt 40 ms target
    ie = np.linspace(100.0, 8000.0, 100)
    ke = np.linspace(15000.0, 5000.0, 100)
    hg = 0.14 * ie  # 14% hourglass > 5% gate

    res = evaluate_run_qa(
        run_id="bad_run",
        t_end_target_ms=40.0,
        time_ms=t,
        internal_energy_j=ie,
        kinetic_energy_j=ke,
        hourglass_energy_j=hg,
        normal_termination=False,
        added_mass_ratio=0.06,  # 6% > 2% gate
    )
    assert res.passed is False
    assert len(res.reasons) >= 4


def test_parse_radioss_engine_log(tmp_path: Path) -> None:
    sample_log = """
     CYCLE      500 TIME  1.0000E+01 TIMESTEP  2.0000E-03 E-ERR  -0.4%  DM/M  1.2000E-03
     CYCLE     2000 TIME  4.0000E+01 TIMESTEP  1.9500E-03 E-ERR  -1.8%  DM/M  3.5000E-03
     NORMAL TERMINATION
    """
    p = tmp_path / "crashbox_0001.out"
    p.write_text(sample_log, encoding="utf-8")
    metrics = parse_radioss_engine_log(p)

    assert metrics.normal_termination is True
    assert metrics.t_final_ms == 40.0
    assert metrics.max_abs_energy_error_pct == 1.8
    assert np.isclose(metrics.max_added_mass_ratio, 0.0035)
    assert metrics.has_nan is False
