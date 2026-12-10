# `crash-foundation-kit` (`cfk`)

[![CI](https://github.com/DavidPoulard/crash-foundation-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/DavidPoulard/crash-foundation-kit/actions/workflows/ci.yml)
[![Interactive 3D Studio](https://img.shields.io/badge/3D%20Interactive%20Studio-Live%20ONNX%20WebGL-0ea5e9.svg)](https://davidpoulard.github.io/crash-foundation-kit/demo/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DavidPoulard/crash-foundation-kit/blob/main/notebooks/colab_v3_roi_500.ipynb)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-orange.svg)](LICENSE)

An independent, fully synthetic open-source research benchmark inspired by recent neural crashworthiness foundation-model workflows (including **Crashtral**, `arXiv:2612.04257`) — built on **500 explicit FEA crash simulations** at `5 mm` shell resolution — with a **real-time in-browser 3D WebGL + ONNX interactive studio**, automated explicit QA, triaxiality fracture, forming-to-crash physics, and automotive evaluation metrics.

| Scope | Specification |
| :--- | :--- |
| **Explicit FEA Dataset** | **500 solved runs** (`OpenCourant` / OpenRadioss), `5 mm` QEPH shells (`4,444` nodes, `4,184` quads, `36` spotwelds/mounts, `/INTER/TYPE7` self-contact) |
| **Surrogate Architecture (`V3`)** | 5-seed PyTorch `PatchConnectorTransformer` (`70` geodesic patches + `36` connectors, `d=256`, `5` layers) with high-rank spectral decoder (`r_u=160, r_vm=96, r_ep=48`), analytical crash invariants, and direct intrusion + peak-strain hinge losses |
| **Held-Out ID Accuracy (`N = 472`, 12D)** | **Force CORA `0.951`** (`16/16 > 0.854`, Best `0.988`) · **Energy ISO `0.986`** · **von Mises MAE `31.9 MPa`** (Best `19.8 MPa`) · **Intact 3D RMSE `7.09 mm`** · **Intrusion Err `2.88 mm`** (Worst tail cut `-55%`: `18.0 → 8.1 mm`) |
| **Multi-Regime Held-Out Stress Tests** | **All 5 regimes `> 0.875` Force CORA** & **`> 0.88` Energy ISO**: Oblique `14°–18°` RMSE `10.65 mm` (`-58%` vs V1) · Brittle AHSS CORA **`0.939`** · Tailor-Tempered $\varepsilon_p$ MAE **`-79%`** (`0.088 → 0.018`) · Weak Welds Intrusion **`0.36 mm`** |
| **Interactive 3D Web Studio** | Live **PyTorch → INT8 ONNX (`onnxruntime-web`)** `V3` neural inference in **`~50 ms`** directly in the browser (`Three.js` 60 FPS, Split FEA overlay, 0 backend server) |
| **Domain Extensions** | `/FAIL/BIQUAD` triaxiality fracture · bi-zone tailor-tempered `/INISHE` stamping · automated solver QA · ISO/TS 18571 (SAE J211 CFC-60) & CORA · surgical multi-regime active sampling |

### Interactive 3D Crash Surrogate Studio (Live ONNX Inference in Browser)

Drag thickness, yield stress, impact velocity, impactor mass, and **impact angle (`0°–20°`)** to run the trained `V3` (`N = 472`) PyTorch→INT8 ONNX neural surrogate live in `~50 ms`, toggle individual assembly parts or geodesic patches, scrub `0 → 36 ms` at 60 FPS, and enable **Split FEA** to overlay held-out OpenCourant ground-truth meshes and force pulses.

[![CFK Crash Surrogate Interactive 3D WebGL Studio](docs/assets/interactive_studio_preview.png)](https://davidpoulard.github.io/crash-foundation-kit/demo/)
*Run locally with `make studio` (`http://localhost:8080`) or open via GitHub Pages at [`docs/demo/index.html`](docs/demo/index.html) — powered by `onnxruntime-web` + `Three.js` with zero backend server.*

![OpenCourant 5 mm Explicit FEA across 4 Crashworthiness Regimes](docs/assets/crash_regimes_d3plot.gif)
*The benchmark problem: a 4-part automotive crash-box and bumper-beam assembly (`5 mm` shell mesh) impacting a rigid wall across four physical regimes — nominal axial folding, oblique lateral buckling, brittle UHSS fracture, and tailor-tempered hot stamping.*

---

## Part 1 — Miniature Crash Foundation Workflow (`CAE → Tokenization → Scaling → Validation`)

### 1.1 The Physical Benchmark & 12-Parameter Design Space

Rather than training on a toy 1D/2D curve, `cfk` builds a parametric 3D automotive front-rail sub-assembly (`240 × 80 × 60 mm` top-hat crash-box, closing plate, curved bumper beam, clamped rear backing plate, `16` destructible flange spotwelds, `20` structural mounts) and solves **`500` explicit dynamics simulations** (`0–35 ms`, `19` animation frames) with **OpenCourant**:

- **13 simultaneously varied physical parameters**: box/beam shell thicknesses, yield stress, strain hardening, `/FAIL/BIQUAD` fracture thresholds (`c2, c3, c4`), stamping thinning & tailor-tempered gradient, spotweld failure force, impact velocity (`10–13.5 m/s`), impactor mass (`75–110 kg`), and impact angle (`0°–22°`).
- **Strict zero-leakage train / held-out split**: **`472` surgical training runs** (`184` frontal ID Sobol + `88` oblique `2.5°–22°` + `80` high-energy bifurcation/mixed-oblique + `40` ductile-to-brittle AHSS + `40` tailor-tempered hot stamping + `40` spotweld variability) evaluated against the **exact same `28` untouched held-out runs** (`16` unseen frontal ID tests + `12` held-out multi-regime stress tests: `3` each oblique `14°–18°`, brittle UHSS, stamped tailor-tempered, weak spotwelds). All runs are ingested into **Zarr v2** (`cfk ingest`).

### 1.2 Armadillo-Inspired Tokenization & Physics-Informed `V3` Surrogate

![Armadillo-Inspired Geodesic Patches and Explicit Connector Tokens](docs/assets/geodesic_patches_and_connectors.png)
*Each structural part is partitioned independently along its surface mesh (`70` geodesic patches, never bridging air gaps), while spotwelds and mounts are encoded as `36` explicit connector tokens.*

- **Inputs**: static per-patch geometry/material/forming/directional descriptors + connector graph tokens + 13 design parameters + **8 analytical crashworthiness invariants** computed strictly from inputs (kinetic energy `KE0`, wall slenderness `b/t`, plastic bending moment `M_p`, **Abramowicz-Jones** mean crush force, dimensionless bottoming-out `crush_ratio`, hardening ratio `E_h/σ_y`, BIQUAD ductility index, and tailor-tempered strength ratio).
- **Model (`V3`)**: a 5-seed PyTorch **`PatchConnectorTransformer`** (`5` layers, `d=256`, `8` heads) with learnable Fourier parameter features, a temporal 1D-Conv decoder, a **high-rank seam-free whole-mesh spectral decoder** (`r_u=160, r_vm=96, r_ep=48`) for all `4,444` fine nodes, a multi-scale 1D-Conv Force/Energy head, plus **direct physical-space auxiliary losses** on front-bumper axial max intrusion and top-2% peak von Mises / plastic-strain fold hinges.
- **Outputs**: full 3D deformed mesh trajectory `(u_x, u_y, u_z)`, nodal von Mises stress `σ_vM` (MPa), equivalent plastic strain `ε_p`, Rigid-Wall Force `F(t)` (kN), and Internal Energy `IE(t)` (J).

### 1.3 Data Scaling Law & Surgical Multi-Regime Sampling (`N = 16 → 472`)

In thin-walled crashworthiness, integral quantities (force, energy) converge quickly, whereas pointwise 3D deformation and tail intrusion errors are governed by **buckling bifurcations** and multi-physics regime transitions. Scaling from `N = 16 → 472` evaluated on the **exact same `16` unseen frontal ID tests** (plus `3` unseen `14°–18°` oblique tests):

| Training Runs `N` | Sampling Strategy | Mean 3D RMSE (mm) | Intrusion Err *Mean / Max* (mm) | von Mises MAE (MPa) | Plastic $\varepsilon_p$ MAE | Force CORA *(Min)* | Energy ISO 18571 | Oblique `14°–18°` RMSE (mm) |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **16** | Sobol Frontal | 12.22 | 11.05 / 46.16 | 37.2 | 0.0224 | 0.929 *(0.881)* | 0.880 | 24.87 |
| **32** | Sobol Frontal | 10.56 | 8.35 / 34.65 | 35.4 | 0.0217 | 0.939 *(0.863)* | 0.943 | 22.25 |
| **64** | Sobol Frontal | 10.07 | 6.42 / 20.00 | 35.2 | 0.0213 | 0.938 *(0.852)* | 0.965 | 22.54 |
| **128** | Sobol Frontal | 9.24 | 4.92 / 16.93 | 34.3 | 0.0200 | 0.939 *(0.848)* | 0.973 | 22.91 |
| **256** | ID + Oblique | 8.03 | 3.03 / 11.15 | 32.9 | 0.0194 | 0.942 *(0.786)* | 0.981 | 13.70 |
| **472 (`V3`)** | **Surgical Multi-Regime** | **7.09** | **2.88 / 8.12** | **31.9** | **0.0184** | **0.951 *(0.854)*** | **0.986** | **10.65** |

![Data Scaling Law and Multi-Regime Training from 16 to 472 Runs](docs/assets/scaling_law_curve.png)

**Key findings from the 500-run ROI study:**
- **Clean monotonic scaling (`12.22 → 7.09 mm`)**: mean 3D RMSE drops monotonically across all six batches, while **worst-case intrusion tail error drops `-82%` overall (`46.16 → 8.12 mm`, and `-55%` vs `V2`'s `18.0 mm` tail!)** thanks to direct front-bumper intrusion supervision + bifurcation sampling.
- **High-ROI multi-regime generalization**: rather than spending 5,000 blind Sobol runs, `400` targeted runs across oblique, bifurcation, brittle AHSS, tailor-tempered, and weak-weld regimes bring **every single one of the 5 held-out regimes above `0.875` Force CORA** (4/5 `> 0.91`) and **`> 0.88` Energy ISO 18571**.

### 1.4 Held-Out Accuracy at `N = 472` (`V3` Forces & 3D von Mises Stress)

**Rigid-Wall Force & Energy (`16` unseen frontal tests):** Mean Force CORA reaches **`0.951`** (Best **`0.988`** / ISO `0.938`; Worst **`0.854`**, all 16/16 cleanly above the `0.80` OEM threshold) and mean Internal Energy ISO reaches **`0.986`**.

![Best and Worst Unseen ID Rigid-Wall Forces, Energy, 3D RMSE and von Mises MAE](docs/assets/force_best_worst.png)

**3D von Mises Stress Field (`5 mm` quad4 shells):** Mean intact stress MAE reaches **`31.9 MPa`** (~5% of the `600 MPa` flow-stress envelope; **`19.8 MPa`** intact MAE on `run_0067_test_id` below), capturing crease stress localization cleanly without mesh artifacts.

![3D 5 mm Quad4 Shell von Mises Stress Comparison — OpenCourant FEA vs Surrogate](docs/assets/von_mises_fea_vs_surrogate.png)

### 1.5 Closing the Loop on Unseen Oblique & Multi-Physics Regimes (`V1 → V2 → V3`)

A frontal-only model (`V1`, `256` runs) naturally degrades under unseen `14°–18°` oblique impacts (`25.61 mm` 3D RMSE, `0.723` Force CORA). Adding directional patch features + `8` oblique runs (`V2`) cut oblique RMSE to `13.38 mm`; scaling to `V3` (`N = 472` surgical multi-regime runs + direct intrusion & peak-strain losses) pushes held-out oblique **3D RMSE down to `10.65 mm` (`-58%` vs V1)**, **von Mises MAE to `38.6 MPa` (`-37%`)**, **$\varepsilon_p$ MAE to `0.0268` (`-61%`)**, **Force CORA to `0.875`**, and **Energy ISO to `0.982`**!

![Closed-Loop Active Learning on Unseen 16.5 deg Oblique Impact — V1 vs V3](docs/assets/oblique_v1_vs_v2_active_learning.gif)

---

## Part 2 — Crashworthiness Domain Value-Add (Physics, QA, Evaluation & Code)

Beyond replicating the ML workflow, `cfk` implements four industrial crashworthiness components required to make neural surrogates trustworthy for OEM sign-off:

1. **Physics Beyond `*MAT_024` (Triaxiality Fracture & Forming-to-Crash)**:
   - Parameterized OpenRadioss **`/FAIL/BIQUAD`** stress-triaxiality fracture (`L_ref = 5.0 mm`) for brittle UHSS tearing.
   - **Bi-zone tailor-tempered hot stamping** (ductile front crush zone + UHSS martensitic rear zone sharing the exact UHSS `/FAIL/BIQUAD` card) initialized via native **`/INISHE/THICK` & `/INISHE/EPSP`** (`-21%` bend-radius thinning, 5-IP pre-strain), aggregated into patch-level extremes (`t0_min`, `epsp0_max`, `D0_max`).
2. **Automated Explicit Solver QA & Eroded-Debris Cleaning**:
   - Rejects non-physical solver runs (`HG > 5% IE`, `Energy Error > 5%`, `Added Mass > 2%`, abnormal termination, `NaN`) prior to training (**`500/500`** normal termination across the baseline 100-run and 400-run multi-regime campaigns).
   - Continuum-mechanics **intact-shell mask** (`l1/l0 <= 2.15`) + 1-ring harmonic inpainting removes flying eroded shrapnel from training targets so debris never pollutes structural deformation modes.
3. **Automotive Evaluation Suite (ID vs 4 Multi-Physics Stress Tests — `V2` vs `V3`)**:
   - Implements **ISO/TS 18571** (with zero-phase **SAE J211 CFC-60** Butterworth filtering before slope scoring), **CORA**, structural KPIs (`PCF`, `SEA`, max intrusion), collapse-mode classification, and inference-time physics auditing.

| Held-Out Regime (`5 mm` OpenCourant FEA) | Model | `n` | Intact 3D RMSE (mm) | von Mises MAE (MPa) | Plastic $\varepsilon_p$ MAE | Intrusion Err (mm) | Force CORA | Energy ISO 18571 |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **ID Frontal** | **V3 (`N=472`)** *(vs V2 `N=264`)* | **16** | **7.09** *(7.45)* | **31.9** *(32.2)* | **0.0184** *(0.0179)* | **2.88** *(3.46)* | **0.951** *(0.955)* | **0.986** *(0.985)* |
| **Oblique `14°–18°`** | **V3 (`N=472`)** *(vs V2)* | **3** | **10.65** *(13.38)* | **38.6** *(44.3)* | **0.0268** *(0.0343)* | **14.33** *(16.27)* | **0.875** *(0.860)* | **0.982** *(0.955)* |
| **Brittle UHSS (`/FAIL/BIQUAD`)** | **V3 (`N=472`)** *(vs V2)* | **3** | **17.43** *(21.88)* | 62.2 *(60.5)* | **0.0163** *(0.0268)* | **19.76** *(29.99)* | **0.939** *(0.723)* | **0.883** *(0.574)* |
| **Tailor-Tempered (`/INISHE`)** | **V3 (`N=472`)** *(vs V2)* | **3** | **9.35** *(15.40)* | **41.0** *(83.3)* | **0.0183** *(0.0878)* | **8.84** *(10.79)* | **0.913** *(0.763)* | **0.922** *(0.772)* |
| **Weak Flange Spotwelds** | **V3 (`N=472`)** *(vs V2)* | **3** | 7.20 *(6.68)* | 31.8 *(31.4)* | 0.0180 *(0.0162)* | **0.36** *(3.15)* | **0.953** *(0.948)* | **0.984** *(0.982)* |

*(Engineering note: periodic Fourier parameter features significantly improved ID bifurcation accuracy, while making pure ensemble variance tighter on out-of-range OOD inputs; combining Fourier features with input-space Mahalanobis OOD gating is detailed in [`docs/benchmark_report.md`](docs/benchmark_report.md).)*

4. **Clean, Modular Python Engineering**:

```text
src/cfk/
├── doe/        # Sobol sampler & parallel OpenCourant runner (Docker / local / Slurm)
├── mesh/       # Procedural 5 mm QEPH crash-box assembly & OpenRadioss deck writer
├── forming/    # Stamping thinning/pre-strain & bi-zone tailor-tempered state mapping
├── io/         # OpenCourant VTK/T01 CSV ingestion & Zarr v2 dataset store
├── qa/         # Automated explicit-dynamics QA gates (HG, energy balance, added mass)
├── tokenize/   # Per-part geodesic patch FPS/Voronoi + explicit connector graph
├── surrogate/  # PyTorch PatchConnectorTransformer & continuous spectral GPU decoder
├── eval/       # ISO/TS 18571 (SAE J211 CFC-60), CORA, KPIs, intact-shell & physics audit
└── viz/        # PyVista/VTK d3plot renderer & scaling/force/OOD diagnostic plots
```

---

## Quickstart & Further Documentation

```bash
uv sync --extra dev
make studio  # launch the interactive 3D WebGL + ONNX crash surrogate UI (http://localhost:8080)
make check   # ruff lint/format + strict mypy + 16 pytest tests
make demo    # 10-second offline end-to-end smoke test (no solver required)
```

- **Full Technical Report & Raw JSON Metrics**: [`docs/benchmark_report.md`](docs/benchmark_report.md) · [`docs/benchmark_data/`](docs/benchmark_data/)
- **System Architecture & Scaling to 20M-Node Vehicles**: [`docs/architecture.md`](docs/architecture.md)
- **One-Click Colab GPU `N = 500` V3 Training Notebook**: [`notebooks/colab_v3_roi_500.ipynb`](notebooks/colab_v3_roi_500.ipynb)

**Author**: David Poulard, Ph.D. — Crashworthiness Domain Expert (Explicit Dynamics, Nonlinear FEM & AI for Simulation).

---

## Disclaimer, License & Attribution

- **Independent Research**: `crash-foundation-kit` is an independent, non-commercial personal research and educational benchmark developed solely on personal time and personal resources using procedurally generated synthetic geometry and publicly available open-source tools. It is not affiliated with, endorsed by, or derived from any proprietary software, commercial datasets, or confidential work of any employer, commercial CAE vendor, or AI organization.
- **License**: Released under the [Apache License 2.0](LICENSE).
- **External Tools & References**:
  - Explicit FEA decks are solved externally using **OpenCourant / OpenRadioss** (AGPL-3.0; not bundled or redistributed in this repository).
  - Browser 3D visualization and client-side inference use **Three.js** (MIT) and **ONNX Runtime Web** (MIT).
  - Geodesic patch + connector tokenization and scaling-law methodology are inspired by published scientific literature, including **Crashtral** (`arXiv:2612.04257`).
