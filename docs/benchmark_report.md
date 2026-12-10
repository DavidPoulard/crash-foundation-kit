# Technical Benchmark Report — 500-Run 5 mm OpenCourant V3 Scaling Law, Multi-Regime Generalization & Bifurcation Compute-ROI Analysis

This report documents the **500-run `5 mm` explicit crashworthiness campaign (`V3`)** combining the 100-run baseline OpenCourant dataset (`configs/doe_benchmark_100.yaml`) with **400 surgical high-ROI `5 mm` OpenCourant simulations** (`scripts/generate_roi_batch.py`, solved across 20 parallel shards per batch via `.github/workflows/solve_roi_batch.yml`) and trained on GPU (`notebooks/colab_v3_roi_500.ipynb`, `scripts/train_v3_roi_colab.py`). All raw JSON metrics, scaling histories, QA records, training logs, and SHA-256 checksums are archived in [`docs/benchmark_data/`](benchmark_data/).

---

## 1. Finite-Element Setup, Dataset Composition & Automated Solver QA

- **Mesh & Explicit Formulation**: `4,444` nodes, `4,184` QEPH quad4 shells (`5.0 mm` OEM BIW resolution, `Ishell=24`), `36` explicit structural connectors (`16` destructible flange spotwelds `/PROP/TYPE13`, `20` structural mounts), `dt_anim = 2.0 ms` (`19` animation frames over `0–36 ms`, `140` resampled time-history points over `0–34.75 ms`).
- **Calibrated Self-Contact (`/INTER/TYPE7/1`)**: `Istf=4`, `Igap=2`, `Fscalegap=0.8`, `GAPmin=1.0 mm`, `Gap_max=2.5 mm`, `Irem_gap=2`, `Idel=2`, `Inacti=6`, `Fric=0.20`, `Iform=2` (contact energy `150–1,500 J` across folding/fracture regimes).
- **Consistent Fracture & Forming-to-Crash Physics**:
  - **Brittle UHSS (`ood_brittle_ahss_fracture`)**: `/MAT/PLAS_JOHNS/1` (`950–1150 MPa`) + `/FAIL/BIQUAD/1` (`c2=0.18, c3=0.15, c4=0.08`, `El_ref=5.0 mm`).
  - **Bi-Zone Tailor-Tempered (`ood_stamped_tailor_tempered`)**: front ductile crush zone (`/PART/1,2`) + rear martensitic anti-intrusion zone (`/PART/5,6`, `/MAT/4` `1050 MPa` + exact UHSS `/FAIL/BIQUAD/4`) + native `/INISHE/THICK` & `/INISHE/EPSP` stamping history (`-21%` bend-radius thinning).
- **Zero-Leakage 500-Run Split (`472` Train / `28` Untouched Held-Out Eval)**:
  - **Baseline 100-run dataset** (`configs/doe_benchmark_100.yaml`): `64` frontal ID train + `8` oblique train (`2.5°–20°`) + **`16` untouched held-out frontal ID tests** (`run_0064`–`run_0079`) + **`12` untouched multi-regime stress tests** (`3` each: oblique `14°–18°`, brittle UHSS `/FAIL/BIQUAD`, tailor-tempered `/INISHE`, weak flange spotwelds).
  - **Surgical `batch_a` (`200` runs, seed `101`)**: `120` dense 12D frontal ID Sobol + `80` dedicated oblique impacts (`2.5°–22.0°`).
  - **Surgical `batch_b` (`200` runs, seed `202`)**: `80` high-energy bifurcation/bottoming-out & mixed-angle runs (`t_box ∈ [1.45, 2.05] mm`, `v ∈ [11.2, 13.5] m/s`, `m ∈ [82, 110] kg`, `θ ∈ [0°, 20°]`) + `40` ductile-to-brittle AHSS fracture + `40` tailor-tempered hot stamping + `40` weak-to-nominal flange spotwelds (`1.5–10.0 kN`).
- **Solver QA ([`qa_summary.json`](benchmark_data/qa_summary.json), [`train.log`](benchmark_data/train.log))**:
  - **500 / 500** `NORMAL TERMINATION` (`100/100` baseline + `400/400` surgical ROI runs cleanly ingested into `Total=500 | Train pool=472 | Held-out eval=28`).
  - In the archived baseline QA table (`qa_summary.json`), `97 / 100` runs pass all strict gates (`0.0%` hourglass ratio, `0.0%` added mass), with `3` oblique frictional runs transparently flagged above the `5.0%` global energy-balance threshold due to rigid-wall sliding friction.

![Armadillo-Inspired Geodesic Patches and Connector Tokens](assets/geodesic_patches_and_connectors.png)

![Forming-to-Crash Stamping Thinning and Tailor-Tempered Hot Stamping State](assets/forming_to_crash_state.png)

![OpenRadioss /FAIL/BIQUAD Triaxiality Fracture Loci](assets/biquad_triaxiality_loci.png)

---

## 2. Physics-Informed `V3` Architecture & Training Formulation

- **Intact-Shell Masking & Harmonic Shrapnel Cleanup**: explicit `/FAIL/BIQUAD` erosion generates detached flying fragments and stretched boundary quads (`l1/l0 > 2.15`). `intact_node_mask` restricts evaluation to intact structural shells, while `_fit_basis` applies 1-ring harmonic inpainting strictly on excluded training node-frames before computing the whole-mesh continuous POD basis.
- **High-Rank Whole-Mesh Spectral Basis (`V3`)**: expanded from `(128, 80, 32)` in V1/V2 to **`(r_u=160, r_vm=96, r_ep=48)`** for `N >= 128`. Training-set spectral reconstruction floor evolves with manifold diversity: `0.257 mm` (`N=16`, frontal) → `0.463 mm` (`N=128`, frontal) → `0.755 mm` (`N=256`, ID + oblique) → `1.438 mm` (`N=472`, unified 5-regime manifold).
- **8 Analytical Crashworthiness Invariants** (computed strictly from inputs, zero leakage):
  1. `ke0_kj = 0.5 * m * v^2 / 1000` (initial kinetic energy),
  2. `slenderness = b / t_box` (thin-wall buckling parameter),
  3. `M_p = sigma_y * t_box^2 / 4` (unit-width plastic bending moment),
  4. `F_mean_AJ = 13.056 * M_p * (b / t_box)^(1/3)` (**Abramowicz-Jones** analytical mean axial crush force),
  5. `crush_ratio = KE0 / (F_mean_AJ * L)` (dimensionless bottoming-out predictor),
  6. `E_h / sigma_y` (strain-hardening ratio controlling folding wavelength),
  7. `biquad_ductility = c4 / max(sigma_y / 400, 0.25)` (`V3` fracture brittleness index),
  8. `tailor_ratio = tailor_tempered_gradient * (1 + forming_thinning_max)` (`V3` bi-zone hot-stamping index),
  augmented by per-patch & global directional impact features (`v_x, v_y`, cantilever lever arm, lateral asymmetry, `sin θ, cos θ`) when angle conditioning is active (`N >= 256`).
- **Model (`ArmadilloContinuousSpectralTransformer` V3)**: 5-seed Deep Ensemble (`seeds = 11, 22, 33, 44, 55`), `d_model = 256`, `8` heads, `5` pre-norm Transformer layers (`d=192, 6 heads, 4 layers` for `N <= 128`) attending jointly over `70` geodesic patches + `36` explicit connectors, 8-query multi-head spatial pooling, learnable 3-band Fourier parameter encoding, 1D temporal conv decoder, and multi-scale 1D-Conv Rigid-Wall Force/Energy head (`1,200` epochs, AdamW + cosine schedule).
- **Direct Safety-Critical Physical-Space Auxiliary Losses (`V3`)**: in addition to Parseval modal losses (`22 * loss_disp + 9 * loss_vm + 4.5 * loss_ep`) and time-history force/energy/slope/impulse/energy-conservation terms, `V3` directly supervises:
  - **Front-bumper axial intrusion** (`12.0 * loss_intr`: Huber loss on both the intrusion trajectory and max peak intrusion),
  - **Top-2% fold-hinge peaks** (`4.0 * loss_peak`: Huber loss on top-2% nodal von Mises stress and equivalent plastic strain `ε_p` to counter modal low-pass peak smoothing).

---

## 3. Data Scaling Law (`N = 16 → 472` on Fixed `n = 16` Held-Out Frontal ID Split)

Full batch history: [`scaling_law_metrics.json`](benchmark_data/scaling_law_metrics.json) and [`train.log`](benchmark_data/train.log).

![Data Scaling Law and Multi-Regime Training from 16 to 472 5mm OpenCourant Runs](assets/scaling_law_curve.png)

| Training Runs `N` | Sampling Stage | Mean 3D RMSE (mm) | Median 3D (mm) | Best / Worst 3D (mm) | Intrusion Err *Med / Mean / Max* (mm) | von Mises MAE (MPa) | Plastic $\varepsilon_p$ MAE | Force ISO 18571 | Force CORA *(Min)* | Energy ISO 18571 | Oblique `14°–18°` RMSE (mm) |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **16** | Sobol Frontal | 12.22 | 10.15 | 5.93 / 26.54 | 7.58 / 11.05 / 46.16 | 37.2 | 0.0224 | 0.805 | 0.929 *(0.881)* | 0.880 | 24.87 |
| **32** | Sobol Frontal | 10.56 | 9.32 | 5.37 / 26.40 | 6.01 / 8.35 / 34.65 | 35.4 | 0.0217 | 0.818 | 0.939 *(0.863)* | 0.943 | 22.25 |
| **64** | Sobol Frontal | 10.07 | 9.19 | 5.47 / 26.37 | 4.42 / 6.42 / 20.00 | 35.2 | 0.0213 | 0.817 | 0.938 *(0.852)* | 0.965 | 22.54 |
| **128** | Sobol Frontal | 9.24 | 8.07 | 4.29 / 23.64 | 2.79 / 4.92 / 16.93 | 34.3 | 0.0200 | 0.822 | 0.939 *(0.848)* | 0.973 | 22.91 |
| **256** | ID + Oblique | 8.03 | 7.80 | 3.69 / 18.52 | 2.19 / 3.03 / 11.15 | 32.9 | 0.0194 | 0.831 | 0.942 *(0.786)* | 0.981 | 13.70 |
| **472 (`V3`)** | **Surgical Multi-Regime** | **7.09** | **6.25** | **3.90 / 19.75** | **2.50 / 2.88 / 8.12** | **31.9** | **0.0184** | **0.846** | **0.951 *(0.854)*** | **0.986** | **10.65** |

### Empirical Power Laws (`N = 16 → 472`, Fixed 16-Run ID Split)

| Target Metric | Empirical Scaling Fit | $R^2$ | `N=16 → 472` Gain | Extrapolated Physical Behavior |
| :--- | :---: | :-: | :-: | :--- |
| **Max Intrusion Tail Err** | $\propto N^{-0.514}$ | `0.989` | `46.16 → 8.12 mm` (**`-82.4%`**) | Steepest decay; driven by direct intrusion supervision + `crush_ratio` invariant |
| **Mean Intrusion Err** | $\propto N^{-0.421}$ | `0.981` | `11.05 → 2.88 mm` (**`-73.9%`**) | Sub-3 mm accuracy achieved at `N < 400` runs |
| **Mean 3D Nodal RMSE** | $\propto N^{-0.152}$ | `0.979` | `12.22 → 7.09 mm` (**`-42.0%`**) | Governed by 12D geometry/material volume; sub-5 mm requires `~5.6k` blind runs |
| **Median 3D Nodal RMSE** | $\propto N^{-0.129}$ | `0.903` | `10.15 → 6.25 mm` (**`-38.4%`**) | Smooth progressive folding converges cleanly (`10/16` ID runs `< 7.0 mm`) |
| **Worst 3D RMSE (`run_0066`)** | $\propto N^{-0.111}$ | `0.787` | `26.54 → 19.75 mm` (**`-25.6%`**) | Bottlenecked by discrete fold-phase bifurcation (analyzed in Section 5) |
| **von Mises Stress MAE** | $\propto N^{-0.042}$ | `0.966` | `37.2 → 31.9 MPa` (**`-14.2%`**) | Slow tail decay due to sharp crease localization (`24.4 MPa` best trajectory MAE; `19.8 MPa` peak-frame MAE on `run_0067`) |

---

## 4. Multi-Regime Held-Out Evaluation (`V1` vs `V2` vs `V3`)

Full per-run V3 JSONs: [`eval_metrics.json`](benchmark_data/eval_metrics.json) (mirrored in [`eval_metrics_v2.json`](benchmark_data/eval_metrics_v2.json) for schema compatibility) and [`benchmark_metadata.json`](benchmark_data/benchmark_metadata.json) (which preserves the V1/V2 baselines for exact auditing).

![Best and Worst Unseen ID Rigid-Wall Forces, Energy, 3D RMSE and von Mises MAE at N=472](assets/force_best_worst.png)

![3D 5mm Quad4 Shell von Mises Stress Comparison — FEA vs Surrogate at N=472](assets/von_mises_fea_vs_surrogate.png)

![Explicit FEA vs Patch-Connector Transformer Surrogate 3D Animation](assets/fea_vs_surrogate_3d.gif)

![Closed-Loop Active Learning on Unseen 16.5 deg Oblique Impact — V1 vs V3](assets/oblique_v1_vs_v2_active_learning.gif)

![ID vs OOD Crashworthiness Benchmark](assets/id_vs_ood_benchmark.png)

| Held-Out Regime (`5 mm` OpenCourant FEA) | Model | `n` | Intact 3D RMSE (mm) | von Mises MAE (MPa) | Plastic $\varepsilon_p$ MAE | Intrusion Err (mm) | Force ISO 18571 | Force CORA | Energy ISO 18571 | Mode Acc |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`id` *(Frontal)*** | V1 (`N=256`, active frontal) | 16 | 7.15 | **31.3** | 0.0179 | 3.19 | 0.838 | 0.947 | 0.983 | 100% |
| **`id` *(Frontal)*** | V2 (`N=264`, angle-cond.) | 16 | 7.45 | 32.2 | **0.0179** | 3.46 | **0.850** | **0.955** | 0.985 | 100% |
| **`id` *(Frontal)*** | **V3 (`N=472`, multi-regime)** | **16** | **7.09** | 31.9 | 0.0184 | **2.88** | 0.846 | 0.951 | **0.986** | **100%** |
| **`ood_oblique_buckling`** | V1 (`N=256`, frontal-only) | 3 | 25.61 | 60.8 | 0.0680 | 28.01 | 0.562 | 0.723 | 0.902 | 0% |
| **`ood_oblique_buckling`** | V2 (`N=264`, +8 oblique) | 3 | 13.38 | 44.3 | 0.0343 | 16.27 | 0.728 | 0.860 | 0.955 | 100% |
| **`ood_oblique_buckling`** | **V3 (`N=472`, +88 oblique)** | **3** | **10.65** | **38.6** | **0.0268** | **14.33** | **0.774** | **0.875** | **0.982** | **100%** |
| **`ood_brittle_ahss_fracture`** | V1 (`N=256`) | 3 | 22.15 | 62.9 | 0.0295 | 31.08 | 0.642 | 0.795 | 0.636 | 100% |
| **`ood_brittle_ahss_fracture`** | V2 (`N=264`) | 3 | 21.88 | **60.5** | 0.0268 | 29.99 | 0.560 | 0.723 | 0.574 | 100% |
| **`ood_brittle_ahss_fracture`** | **V3 (`N=472`, +40 brittle)** | **3** | **17.43** | 62.2 | **0.0163** | **19.76** | **0.753** | **0.939** | **0.883** | **100%** |
| **`ood_stamped_tailor_tempered`** | V1 (`N=256`) | 3 | 15.35 | 84.3 | 0.0884 | **8.10** | 0.708 | 0.870 | 0.798 | 100% |
| **`ood_stamped_tailor_tempered`** | V2 (`N=264`) | 3 | 15.40 | 83.3 | 0.0878 | 10.79 | 0.504 | 0.763 | 0.772 | 100% |
| **`ood_stamped_tailor_tempered`** | **V3 (`N=472`, +40 tailor)** | **3** | **9.35** | **41.0** | **0.0183** | 8.84 | **0.783** | **0.913** | **0.922** | **100%** |
| **`ood_weak_welds`** | V1 (`N=256`) | 3 | 7.46 | **31.4** | 0.0163 | 4.86 | 0.826 | 0.934 | 0.980 | 100% |
| **`ood_weak_welds`** | V2 (`N=264`) | 3 | **6.68** | 31.4 | **0.0162** | 3.15 | 0.852 | 0.948 | 0.982 | 100% |
| **`ood_weak_welds`** | **V3 (`N=472`, +40 welds)** | **3** | 7.20 | 31.8 | 0.0180 | **0.36** | **0.861** | **0.953** | **0.984** | **100%** |

---

## 5. Deep Dive: Compute-ROI & Gains of Additional Simulations for Capturing Buckling Bifurcations

A central engineering question for industrial crash foundation models is: **where do additional explicit FEA simulations genuinely resolve nonlinear buckling bifurcations, and where does brute-force sampling hit diminishing returns?** Cross-comparing the **500-run surgical V3 campaign** against the **292-run frontal active-learning campaign** (`benchmark_metadata.json`) on the exact same 28 held-out runs reveals **four distinct bifurcation regimes**:

### 5.1 Marginal Compute ROI per +100 Extra FEA Runs (`N = 16 → 472`)

| Scaling Interval | Extra Runs | Strategy | $\Delta$ ID Mean RMSE *(per +100)* | $\Delta$ Worst 3D RMSE | $\Delta$ Max Intrusion Tail *(per +100)* | $\Delta$ Oblique RMSE | Dominant Physical Payoff |
| :--- | :-: | :--- | :-: | :-: | :-: | :-: | :--- |
| `16 → 32` | `+16` | Sobol Frontal | `-1.65 mm` *(`-10.3`)* | `-0.14 mm` | `-11.51 mm` *(`-71.9`)* | `-2.62 mm` | Captures coarse axial crush stiffness & energy scaling |
| `32 → 64` | `+32` | Sobol Frontal | `-0.50 mm` *(`-1.55`)* | `-0.03 mm` | `-14.66 mm` *(`-45.8`)* | `+0.29 mm` | Resolves nominal progressive folding envelope |
| `64 → 128` | `+64` | Sobol Frontal | `-0.83 mm` *(`-1.30`)* | `-2.73 mm` | `-3.06 mm` *(`-4.79`)* | `+0.37 mm` | Begins resolving ID fold count; **zero** cross-regime transfer |
| `128 → 256` | `+128` | ID + Oblique (`dir_cond`) | `-1.21 mm` *(`-0.95`)* | **`-5.12 mm`** | `-5.78 mm` *(`-4.52`)* | **`-9.21 mm`** | Breaks oblique buckling mode switch (`0% → 100%` mode match) |
| `256 → 472` | `+216` | Surgical Multi-Regime | `-0.94 mm` *(`-0.44`)* | `+1.23 mm` | `-3.02 mm` *(`-1.40`)* | `-3.05 mm` | Cuts worst ID intrusion tail (`11.2 → 8.1 mm`) & unlocks all 5 regimes (`> 0.875` CORA) |

### 5.2 Dissecting the 4 Crashworthiness Bifurcation Classes

1. **High-Energy Bottoming-Out & Thin-Wall Collapse (`run_0071`, `run_0076`, `run_0078`) — High ROI from Targeted `batch_b` + Direct Intrusion Loss**:
   - `run_0076_test_id` (`t_box = 1.52 mm`, `b/t = 45.9` thinnest wall, `CR_AJ = 2.70`, `102.2 mm` crush): V3 achieves **`0.31 mm` intrusion error**, `7.68 mm` RMSE, **`0.970` Force CORA** (up from `0.772` at `N=128`), and `0.991` Energy ISO.
   - `run_0078_test_id` (`KE0 = 7.84 kJ`, `CR_AJ = 2.53`, deepest crush `148.0 mm`): V3 reaches `6.95 mm` intrusion error (`< 4.7%`), `11.21 mm` RMSE, `0.895` Force CORA, `0.971` Energy ISO.
   - `run_0071_test_id` (`t_box = 1.68 mm`, `σ_y = 263 MPa`, extreme `CR_AJ = 3.99`, `125.5 mm` crush): despite having **`0` training neighbors** within unit-hypercube radius `r < 0.85` (`d_1 = 0.897`), V3 achieves **`6.92 mm` 3D RMSE**, `0.989` Energy ISO, and bounds the worst-case ID intrusion tail at **`8.12 mm`** (down `-55%` from `V2`'s `18.0 mm` tail and `-82%` from `N=16`'s `46.2 mm`).

2. **Thick-Wall Fold-Phase / Lobe-Flip Bifurcation (`run_0066_test_id`) — Critical Diagnostic Lesson**:
   - `run_0066_test_id` (`t_box = 2.20 mm` thickest wall, `b/t = 31.9`, `σ_y = 286 MPa`, `CR_AJ = 1.79`, `50.1 mm` crush) remains the single largest 3D RMSE outlier in V3 (**`19.75 mm`**), **even though its global pulse and energy are nearly exact (`Force CORA = 0.952`, `Energy ISO = 0.980`, `Intrusion Err = 6.96 mm`)**.
   - Three compounding mechanisms explain why `N = 256 → 472` did *not* reduce `run_0066` RMSE further (and why the 292-run **frontal-only epistemic active-learning** campaign reached `15.80 mm` on `run_0066` at `N = 256`):
     1. **Heuristic Box Blind Spot**: `batch_b`'s hand-crafted bifurcation stratum constrained `t_box ∈ [1.45, 2.05] mm`, completely excluding `t_box = 2.20 mm` — leaving `run_0066`'s 12D nearest-neighbor distance frozen at `d_1 = 0.631` from `N = 64` to `N = 472` (`1 → 2` neighbors within `r < 0.85`). By contrast, **epistemic-uncertainty active learning** (`U(x) * d_min^0.35`, with no parameter box cutoff) automatically discovered the thick-wall instability and cut `run_0066` from `25.12 → 15.80 mm` (`-37%`).
     2. **Multi-Regime Modal Dilution**: sharing one global linear POD basis (`r_u = 160`) across 5 distinct topological manifolds raised the training reconstruction floor from `0.755 mm` (`N=256`) to `1.438 mm` (`N=472`).
     3. **Energy-Equivalent Bifurcation Mode Averaging**: because inward vs. outward lobe initiation at `t = 2.20 mm` produces nearly identical axial force/energy (`CORA = 0.952`, `Energy ISO = 0.980`) while diverging by `20–55 mm` locally in 3D, a deterministic $L_2$-trained regressor blurs between competing buckling branches.

3. **Mode-Switch Bifurcation (`Axial Folding → Oblique Global Lateral Buckling`, `14.3°–16.5°`) — Step-Function Phase Transition**:
   - Multiplying frontal training data by **8×** (`N = 16 → 128`, `dir_cond = False`) yielded **zero** improvement on oblique buckling (`24.87 → 22.91 mm`, **`0%` collapse-mode accuracy**).
   - Introducing directional patch features + `8` oblique runs (`V2`) triggered an immediate phase transition (`25.61 → 13.38 mm`, `100%` mode match), and expanding to `88` oblique + `80` mixed-angle runs (`V3`) pushed RMSE down to **`10.65 mm` (`-58%` vs V1)**, `ε_p` MAE down **`-61%`**, and Energy ISO to **`0.982`** (`run_0089`: `CORA = 0.978`, `E_ISO = 0.993`).

4. **Material & Joint Discontinuity Bifurcations (`/FAIL/BIQUAD`, Tailor-Tempered `/INISHE`, Spotweld Peeling) — Highest Marginal ROI per Simulation**:
   - Investing just **`40` targeted runs per regime** (`roiB`) delivered the steepest error reductions of the entire 400-run expansion:
     - **Brittle UHSS Fracture (`+40` runs)**: Force CORA `0.723 → 0.939` (`+0.216`), Energy ISO `0.574 → 0.883` (`+0.309`), Intrusion Err `-34%`, `ε_p` MAE `-39%`. Remaining `17.43 mm` RMSE (`run_0094`: `24.4 mm`, `run_0095`: `19.7 mm`) reflects discrete element-deletion crack bifurcations that smooth POD modes cannot represent sharply without a dedicated binary erosion/damage mask head.
     - **Tailor-Tempered Hot Stamping (`+40` runs)**: 3D RMSE `15.40 → 9.35 mm` (`-39%`), vM MAE `83.3 → 41.0 MPa` (`-51%`), `ε_p` MAE `0.0878 → 0.0183` (**`-79%`**), Force CORA `0.763 → 0.913`.
     - **Weak Flange Spotwelds (`+40` runs)**: Intrusion Err `3.15 → 0.36 mm` (**`-89%`**), Force CORA `0.953`, Energy ISO `0.984`.

### 5.3 Engineering Takeaways for Next-Generation Crash Surrogates (`V4` & Industrial Scale)

1. **Replace hard-boxed heuristic sampling with closed-loop epistemic active learning (`U(x) * d_min^γ`)**: in `V3`, the highest-error runs already exhibit the highest ensemble epistemic spread (`run_0090` `8.16 mm`, `run_0094` `5.88 mm`, `run_0065` `5.03 mm`, `run_0072` `4.77 mm`, `run_0095` `4.74 mm`, `run_0078` `3.85 mm`), paired with input-space Mahalanobis distance gating to prevent Fourier-feature OOD overconfidence.
2. **Eliminate multi-regime modal dilution**: replace a single global linear POD basis with **hierarchical per-patch nonlinear decoders** (*Armadillo*-style) or **regime-gated Mixture-of-Experts (MoE) bases**, plus an explicit binary element-erosion head for `/FAIL/BIQUAD` tearing.
3. **Predict stochastic buckling branches rather than MSE branch averages**: for energy-equivalent fold-phase instabilities (`run_0066`), pair the Transformer backbone with a **conditional flow-matching / diffusion or multi-hypothesis (Winner-Takes-All) decoder** so each sample yields a physically sharp buckling mode.

---

## 6. Interactive 3D WebGL + INT8 ONNX Studio Bundle (`docs/demo/`)

The browser studio (`docs/demo/index.html`) runs the exported `V3` (`N = 472`) PyTorch→INT8 ONNX ensemble directly client-side via `onnxruntime-web` (WASM) + `Three.js` with zero backend server:

| Bundle Artifact | Specification |
| :--- | :--- |
| `docs/demo/model/surrogate_v2.onnx` (`20.7 MB`) | 3-seed `V3` (`N = 472`, `d_model = 160`) dynamically quantized INT8 ONNX ensemble with embedded normalization, invariants, directional patch encoding, and epistemic spread output (`~50 ms` live WASM inference) |
| `docs/demo/model/basis_fp16.bin` (`2.82 MB`) | Float16 whole-mesh continuous spectral basis (`r_u = 80, r_vm = 48, r_ep = 24`) for `< 10 ms` typed-array reconstruction of all `4,444` fine 5 mm nodes |
| `docs/demo/model/fea_presets_i16.bin` (`2.53 MB`) + `mesh_and_presets.json` (`211 KB`) | Undeformed 5 mm mesh (`4,444` nodes, `4,184` quads, `70` patches, `36` connectors) + 5 real held-out OpenCourant FEA reference trajectories (`0.1 mm` Int16 quantization) for live **Split FEA** wireframe & pulse overlays |
| **Compact Web V3 Held-Out Accuracy** | ID 3D RMSE **`7.24 mm`** · von Mises MAE **`32.7 MPa`** · Force CORA **`0.944`** · Energy ISO **`0.982`** · Oblique CORA **`0.850`** |

---

## 7. Reproducing the 500-Run `V3` Pipeline

```bash
# 1. Generate the 400 extra surgical 5 mm OpenCourant decks (solved via .github/workflows/solve_roi_batch.yml)
uv run python scripts/generate_roi_batch.py --config configs/doe_benchmark_100.yaml --batch batch_a --output-dir runs/roi_batch_a
uv run python scripts/generate_roi_batch.py --config configs/doe_benchmark_100.yaml --batch batch_b --output-dir runs/roi_batch_b

# 2. Train the 5-seed V3 scaling law (N = 16 -> 472) & generate all diagnostic figures on GPU
uv sync --extra dev --extra ml --extra viz3d
xvfb-run -a python scripts/train_v3_roi_colab.py \
  --base-zarr data/opencourant_100_5mm.zarr \
  --extra-runs-dir data/raw_roi_400 \
  --out-dir outputs/v3_500 \
  --epochs 1200

# 3. Export the V3 INT8 ONNX + FP16 basis browser bundle
python scripts/export_web_surrogate.py \
  --base-zarr data/opencourant_100_5mm.zarr \
  --extra-runs-dir data/raw_roi_400 \
  --out-dir docs/demo/model \
  --epochs 1200 --r-disp 80 --r-vm 48 --r-ep 24 --d-model 160
```
