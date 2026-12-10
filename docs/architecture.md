# Architecture Technique — `crash-foundation-kit`

## 1. Vue d'ensemble des modules (`src/cfk/`)

| Module | Responsabilité | Fichiers clés |
| :--- | :--- | :--- |
| `cfk.schemas` | Contrats de données Pydantic v2 typés (DoE, paramètres physiques, verdicts QA, scores ISO/CORA, KPIs, rapports) | `src/cfk/schemas.py` |
| `cfk.mesh` | Génération procédurale de l'assemblage 4 pièces + 36 connecteurs et écriture des decks OpenCourant/OpenRadioss (`_0000.rad` / `_0001.rad`) | `crashbox_assembly.py`, `radioss_writer.py` |
| `cfk.doe` | Échantillonnage quasi-aléatoire de Sobol (ID train/test + stress-tests OOD) et exécution batch parallèle (Docker / Linux / Slurm) | `sampler.py`, `runner.py` |
| `cfk.qa` | Contrôle qualité explicite automatique (hourglass, ajout de masse, bilan énergétique, terminaison normale, NaN) | `solver_qa.py` |
| `cfk.io` | Lecture des sorties OpenCourant (`th_to_csv`, VTK ASCII), simulateur semi-analytique de démo, et persistance **Zarr v2** | `radioss_reader.py`, `zarr_store.py` |
| `cfk.tokenize` | Tokenisation hiérarchique inspirée d'**Armadillo** : partitionnement par **patches géodésiques** (Dijkstra FPS) et **graphe de connecteurs** | `geodesic_patches.py`, `connector_graph.py` |
| `cfk.eval` | Suite complète d'évaluation physique : **ISO/TS 18571** (avec filtrage SAE J211 CFC-60), **CORA**, KPIs crash (intrusion, PCF, MCF, CFE, SEA), audit physique, détecteur PCA de bifurcation de mode et synthèse OOD | `iso18571.py`, `cora.py`, `kpis.py`, `physics_audit.py`, `mode_shift.py`, `ood.py` |
| `cfk.surrogate` | Modèles ML opérant sur les tokens géodésiques + connecteurs : ensemble rapide CPU (`FastPatchEnsembleSurrogate`) + **PyTorch `PatchConnectorTransformer`** GPU | `ensemble.py`, `model.py` |
| `cfk.viz` | Génération de figures 3D statiques (Matplotlib) et tableaux de bord interactifs HTML (Plotly) + export Markdown/JSON | `report.py` |
| `cfk.cli` | Interface ligne de commande Typer + Rich (`cfk generate / run / qa / tokenize / demo`) | `cli.py` |

---

## 2. Format du Dataset Zarr (`dataset.zarr/`)

```text
dataset.zarr/
├── attrs: { format_version: "cfk-zarr-v1", run_ids: [...] }
├── mesh/
│   ├── nodes               (N, 3) float32   # Coordonnées initiales (mm)
│   ├── quads               (E, 4) int32     # Connectivité coques 4 nœuds
│   ├── element_part_ids    (E,)   int32     # Part ID (1..4)
│   ├── node_part_ids       (N,)   int32     # Part ID par nœud
│   ├── clamped_node_ids    (K,)   int32     # Nœuds encastrés (platine arrière)
│   └── connectors          (C, 6) int32     # [id, node_i, node_j, part_i, part_j, type_id]
└── runs/
    └── run_0000_train_id/
        ├── attrs: { params: {...}, qa: {...} }
        ├── time_anim_ms        (T,)       float32  # Frames toutes les 2 ms (19 frames, 0–36 ms)
        ├── disp_mm             (T, N, 3)  float32  # Déplacements nodaux (mm)
        ├── von_mises_mpa       (T, N)     float32  # Contrainte de von Mises (MPa)
        ├── plastic_strain      (T, N)     float32  # Déformation plastique équivalente
        ├── connector_failed    (T, C)     bool     # État de rupture par connecteur
        ├── time_th_ms          (K,)       float32  # Historique haute fréquence (0.2 ms)
        ├── rwall_force_kn      (K,)       float32  # Effort mur rigide (kN)
        ├── internal_energy_j   (K,)       float32  # Énergie interne (J)
        ├── kinetic_energy_j    (K,)       float32  # Énergie cinétique (J)
        ├── hourglass_energy_j  (K,)       float32  # Énergie d'hourglass (J)
        └── contact_energy_j    (K,)       float32  # Énergie de contact (J)
```

---

## 3. Scaling From This Synthetic Benchmark to Full-Vehicle Meshes (>20M Nodes)

To bridge this lightweight benchmark (`4,444` nodes, `70` geodesic patches, `36` connectors) to full-vehicle crash foundation models (such as **Crashtral**, `arXiv:2612.04257`):
1. **Distributed hierarchical partitioning**: replace dense Dijkstra FPS with parallel multi-level graph partitioning (METIS / ParMETIS per part) paired with local hierarchical patch decoding (*Armadillo*-style).
2. **Solver-agnostic ingestion**: the `cfk.io` layer decouples solver formats (OpenCourant `.rad`/VTK and other explicit FEA solvers) from the chunked **Zarr v2** schema and `cfk.eval` validation suite.
3. **Open-weight model evaluation**: any external neural crash surrogate whose tensor predictions are mapped into `CrashTrajectory` can immediately be audited with the same ISO/TS 18571, CORA, physical-conservation, and bifurcation metrics.
