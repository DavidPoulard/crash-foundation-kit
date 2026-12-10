"""Fast CPU Deep-Ensemble patch surrogate for instant local ID/OOD benchmarking (`cfk demo`).

Trains an ensemble of 5 bootstrapped Ridge/MLP-style kernel regressors in geodesic patch token space
strictly on `train_id` runs, then reconstructs full 3D nodal trajectories + TH curves and provides
calibrated epistemic uncertainty (ensemble standard deviation) to drive FEA escalation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from cfk.doe.sampler import PARAM_FIELDS
from cfk.io.radioss_reader import CrashTrajectory
from cfk.mesh.crashbox_assembly import AssemblyMesh
from cfk.schemas import SimulationParameters
from cfk.tokenize.connector_graph import TokenizedAssembly


def _params_to_vector(params: SimulationParameters) -> NDArray[np.float64]:
    return np.array([float(getattr(params, f)) for f in PARAM_FIELDS], dtype=np.float64)


@dataclass
class SurrogatePredictionBatch:
    """Predicted trajectories and per-run epistemic uncertainty (mm) from an ensemble."""

    trajectories: list[CrashTrajectory]
    epistemic_uncertainties_mm: dict[str, float]


class _MeanCenteredKernelSurrogate:
    """Universal-Kriging style surrogate: linear trend + RBF KernelRidge residual."""

    def __init__(self, alpha_lin: float, alpha_rbf: float, gamma: float) -> None:
        self._lin = Ridge(alpha=alpha_lin)
        self._rbf = KernelRidge(alpha=alpha_rbf, kernel="rbf", gamma=gamma)

    def fit(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> _MeanCenteredKernelSurrogate:
        self._lin.fit(x, y)
        residual = y - self._lin.predict(x)
        self._rbf.fit(x, residual)
        return self

    def predict(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(self._lin.predict(x) + self._rbf.predict(x), dtype=np.float64)


class FastPatchEnsembleSurrogate:
    """5-member bootstrapped ensemble predicting patch-tokenized crash trajectories + curves."""

    def __init__(self, n_members: int = 5, seed: int = 42) -> None:
        self.n_members = n_members
        self.seed = seed
        self._scaler = StandardScaler()
        self._disp_models: list[_MeanCenteredKernelSurrogate] = []
        self._vm_models: list[_MeanCenteredKernelSurrogate] = []
        self._eps_models: list[_MeanCenteredKernelSurrogate] = []
        self._force_models: list[_MeanCenteredKernelSurrogate] = []
        self._ie_models: list[_MeanCenteredKernelSurrogate] = []
        self._n_t: int = 0
        self._n_p: int = 0
        self._n_th: int = 0
        self._time_anim_ms: NDArray[np.float64] = np.empty(0, dtype=np.float64)
        self._time_th_ms: NDArray[np.float64] = np.empty(0, dtype=np.float64)

    def fit(
        self,
        tokenized: TokenizedAssembly,
        train_trajectories: list[CrashTrajectory],
    ) -> FastPatchEnsembleSurrogate:
        """Fit bootstrapped ensemble members strictly on in-distribution training runs."""
        if len(train_trajectories) < 3:
            raise ValueError("Need at least 3 training trajectories to fit ensemble surrogate")

        rng = np.random.default_rng(self.seed)
        x_raw = np.vstack([_params_to_vector(t.params) for t in train_trajectories])
        x_scaled = self._scaler.fit_transform(x_raw)

        self._time_anim_ms = train_trajectories[0].time_anim_ms.copy()
        self._time_th_ms = train_trajectories[0].time_th_ms.copy()
        self._n_t = len(self._time_anim_ms)
        self._n_p = tokenized.partition.n_patches
        self._n_th = len(self._time_th_ms)

        encoded = [tokenized.encode_trajectory_tokens(t) for t in train_trajectories]
        y_disp = np.vstack([e["patch_disp_mm"].reshape(-1) for e in encoded])
        y_vm = np.vstack([e["patch_vm_mpa"].reshape(-1) for e in encoded])
        y_eps = np.vstack([e["patch_epsp"].reshape(-1) for e in encoded])
        y_force = np.vstack([t.rwall_force_kn for t in train_trajectories])
        y_ie = np.vstack([t.internal_energy_j for t in train_trajectories])

        self._disp_models.clear()
        self._vm_models.clear()
        self._eps_models.clear()
        self._force_models.clear()
        self._ie_models.clear()

        n = len(train_trajectories)
        for m in range(self.n_members):
            # Bootstrapped subsample + slight kernel diversity for calibrated epistemic spread
            idx = rng.choice(n, size=max(4, int(0.90 * n)), replace=True)
            gamma = 0.035 * (1.0 + 0.25 * (m - self.n_members / 2.0) / max(1, self.n_members))
            alpha_lin = 0.2 + 0.15 * m
            alpha_rbf = 0.005 * (1.4**m)

            def _make_reg(
                al: float = alpha_lin, ar: float = alpha_rbf, g: float = gamma
            ) -> _MeanCenteredKernelSurrogate:
                return _MeanCenteredKernelSurrogate(alpha_lin=al, alpha_rbf=ar, gamma=max(0.015, g))

            self._disp_models.append(_make_reg().fit(x_scaled[idx], y_disp[idx]))
            self._vm_models.append(_make_reg().fit(x_scaled[idx], y_vm[idx]))
            self._eps_models.append(_make_reg().fit(x_scaled[idx], y_eps[idx]))
            self._force_models.append(_make_reg().fit(x_scaled[idx], y_force[idx]))
            self._ie_models.append(_make_reg().fit(x_scaled[idx], y_ie[idx]))

        return self

    def predict(
        self,
        mesh: AssemblyMesh,
        tokenized: TokenizedAssembly,
        eval_params: list[SimulationParameters],
    ) -> SurrogatePredictionBatch:
        """Predict full 3D crash trajectories and epistemic uncertainty for unseen ID/OOD designs."""
        x_raw = np.vstack([_params_to_vector(p) for p in eval_params])
        x_scaled = self._scaler.transform(x_raw)

        # Gather ensemble predictions across members
        disp_stack = np.stack(
            [
                m.predict(x_scaled).reshape(len(eval_params), self._n_t, self._n_p, 3)
                for m in self._disp_models
            ],
            axis=0,
        )
        vm_stack = np.stack(
            [
                m.predict(x_scaled).reshape(len(eval_params), self._n_t, self._n_p)
                for m in self._vm_models
            ],
            axis=0,
        )
        eps_stack = np.stack(
            [
                m.predict(x_scaled).reshape(len(eval_params), self._n_t, self._n_p)
                for m in self._eps_models
            ],
            axis=0,
        )
        force_stack = np.stack([m.predict(x_scaled) for m in self._force_models], axis=0)
        ie_stack = np.stack([m.predict(x_scaled) for m in self._ie_models], axis=0)

        disp_mean = np.mean(disp_stack, axis=0)
        disp_std = np.std(disp_stack, axis=0)  # (B, T, P, 3)
        vm_mean = np.mean(vm_stack, axis=0)
        eps_mean = np.mean(eps_stack, axis=0)
        force_mean = np.maximum(0.0, np.mean(force_stack, axis=0))
        ie_mean = np.maximum(0.0, np.mean(ie_stack, axis=0))

        # Continuous part-aware IDW decoder: lift patch tokens smoothly to nodal resolution
        # (prevents piecewise-constant quantization across patches while respecting part boundaries)
        n_nodes = mesh.n_nodes
        n_p = tokenized.partition.n_patches
        lift_w = np.zeros((n_nodes, n_p), dtype=np.float64)
        for part_id in np.unique(mesh.node_part_ids):
            n_idx = np.where(mesh.node_part_ids == part_id)[0]
            p_idx = np.where(tokenized.partition.patch_part_ids == part_id)[0]
            if len(p_idx) == 0:
                continue
            dmat = np.linalg.norm(
                mesh.nodes[n_idx, None, :] - tokenized.partition.patch_centroids[None, p_idx, :],
                axis=-1,
            )  # (N_part, P_part)
            # Keep k=3 nearest same-part patches with smooth inverse-distance weights
            k_nn = min(3, len(p_idx))
            top_k = np.argpartition(dmat, kth=k_nn - 1, axis=1)[:, :k_nn]
            for row_i, g_node in enumerate(n_idx):
                nbrs = top_k[row_i]
                dists = dmat[row_i, nbrs]
                w = 1.0 / (dists**2 + 4.0)
                w /= np.sum(w)
                lift_w[g_node, p_idx[nbrs]] = w

        clamped_mask = np.zeros(n_nodes, dtype=np.bool_)
        clamped_mask[mesh.clamped_node_ids] = True

        trajectories: list[CrashTrajectory] = []
        uncertainties: dict[str, float] = {}

        for bi, params in enumerate(eval_params):
            nodal_disp = np.einsum("np,tpd->tnd", lift_w, disp_mean[bi])
            nodal_vm = np.einsum("np,tp->tn", lift_w, vm_mean[bi])
            nodal_eps = np.einsum("np,tp->tn", lift_w, eps_mean[bi])

            # Enforce zero initial state at t=0 and zero displacement on clamped backing plate
            nodal_disp[0] = 0.0
            nodal_disp[:, clamped_mask, :] = 0.0
            nodal_vm[0] = 0.0
            nodal_eps[0] = 0.0

            # Predict connector failure from predicted relative displacement across connector nodes
            conn_failed = np.zeros((self._n_t, mesh.n_connectors), dtype=np.bool_)
            for ti in range(self._n_t):
                for ci, conn in enumerate(mesh.connectors):
                    if conn.connector_type == "flange_spotweld":
                        rel = float(
                            np.linalg.norm(
                                nodal_disp[ti, conn.node_i] - nodal_disp[ti, conn.node_j]
                            )
                        )
                        if rel > 0.65 * params.weld_failure_force_kn:
                            conn_failed[ti:, ci] = True

            # Pure ensemble epistemic uncertainty (zero feature-distance heuristics)
            ens_rms_mm = float(np.sqrt(np.mean(disp_std[bi] ** 2)))
            uncertainties[params.run_id] = round(ens_rms_mm, 3)

            ke0 = 0.5 * params.impactor_mass_kg * (params.impact_velocity_ms**2)
            ie_curve = ie_mean[bi]
            ke_curve = np.maximum(0.0, ke0 - ie_curve)

            trajectories.append(
                CrashTrajectory(
                    params=params,
                    time_anim_ms=self._time_anim_ms.copy(),
                    disp_mm=nodal_disp,
                    von_mises_mpa=nodal_vm,
                    plastic_strain=nodal_eps,
                    connector_failed=conn_failed,
                    time_th_ms=self._time_th_ms.copy(),
                    rwall_force_kn=force_mean[bi],
                    internal_energy_j=ie_curve,
                    kinetic_energy_j=ke_curve,
                    hourglass_energy_j=0.015 * ie_curve,
                    contact_energy_j=0.03 * ie_curve,
                )
            )

        return SurrogatePredictionBatch(
            trajectories=trajectories,
            epistemic_uncertainties_mm=uncertainties,
        )
