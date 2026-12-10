"""PCA-based deformation-mode trajectory space & bifurcation detector."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.decomposition import PCA

from cfk.io.radioss_reader import CrashTrajectory


@dataclass
class ModeShiftSummary:
    """Modal space distance between reference FEA and surrogate final deformed shapes."""

    modal_distance: float
    explained_variance_ratio: list[float]
    is_modal_outlier: bool


class ModeShiftDetector:
    """Fits a low-dimensional PCA basis on reference crash trajectories to flag mode bifurcations."""

    def __init__(self, n_components: int = 4, outlier_sigma: float = 2.5) -> None:
        self.n_components = n_components
        self.outlier_sigma = outlier_sigma
        self._pca: PCA | None = None
        self._id_centroid: NDArray[np.float64] | None = None
        self._id_radius: float = 1.0

    @staticmethod
    def _flatten_final_disp(traj: CrashTrajectory) -> NDArray[np.float64]:
        return np.asarray(traj.disp_mm[-1].reshape(-1), dtype=np.float64)

    def fit(self, id_trajectories: list[CrashTrajectory]) -> ModeShiftDetector:
        """Fit modal PCA subspace on in-distribution reference trajectories."""
        mat = np.vstack([self._flatten_final_disp(t) for t in id_trajectories])
        n_comp = max(1, min(self.n_components, mat.shape[0] - 1, mat.shape[1]))
        self._pca = PCA(n_components=n_comp, random_state=42)
        proj = self._pca.fit_transform(mat)
        self._id_centroid = np.mean(proj, axis=0)
        dists = np.linalg.norm(proj - self._id_centroid[None, :], axis=1)
        self._id_radius = float(
            np.mean(dists) + self.outlier_sigma * max(float(np.std(dists)), 1e-6)
        )
        return self

    def project(self, traj: CrashTrajectory) -> NDArray[np.float64]:
        if self._pca is None:
            raise RuntimeError("ModeShiftDetector must be fit() before calling project().")
        vec = self._flatten_final_disp(traj)[None, :]
        return np.asarray(self._pca.transform(vec)[0], dtype=np.float64)

    def compare(self, ref: CrashTrajectory, pred: CrashTrajectory) -> ModeShiftSummary:
        """Compute modal-space distance between FEA and surrogate and flag OOD mode shifts."""
        if self._pca is None or self._id_centroid is None:
            raise RuntimeError("ModeShiftDetector must be fit() before calling compare().")
        z_ref = self.project(ref)
        z_pred = self.project(pred)
        modal_dist = float(np.linalg.norm(z_ref - z_pred))
        ref_dist_from_id = float(np.linalg.norm(z_ref - self._id_centroid))
        return ModeShiftSummary(
            modal_distance=round(modal_dist, 3),
            explained_variance_ratio=[
                round(float(v), 4) for v in self._pca.explained_variance_ratio_
            ],
            is_modal_outlier=ref_dist_from_id > self._id_radius,
        )
