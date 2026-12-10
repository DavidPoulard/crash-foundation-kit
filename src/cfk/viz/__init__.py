"""3D crash visualization, tokenization figures, and interactive HTML/Markdown evaluation reports."""

from __future__ import annotations

from cfk.viz.report import (
    generate_evaluation_report,
    plot_biquad_triaxiality_loci,
    plot_fea_vs_surrogate_3d,
    plot_forming_to_crash_state,
    plot_geodesic_tokenization,
    plot_id_vs_ood_benchmark,
)

__all__ = [
    "generate_evaluation_report",
    "plot_biquad_triaxiality_loci",
    "plot_fea_vs_surrogate_3d",
    "plot_forming_to_crash_state",
    "plot_geodesic_tokenization",
    "plot_id_vs_ood_benchmark",
]
