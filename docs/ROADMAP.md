# Raven Vision roadmap — Advanced Intelligent Systems

- M0 — Project foundation, KITTI source verification and PointPillars feasibility (KITTI policy and pinned split documented; Kaggle runner GPU-validated)
- M1 — KITTI annotations, calibration transforms and dataset validation
- M2 — Range filter, intensity-preserving voxel downsampling, outlier removal, noise injection
- M3 — PointPillars pretrained inference via verified CUDA GPU environment; model adapter
- M4 — Open3D point cloud / rotated 3D bounding box visualization
- M5 — KITTI-compatible evaluation and reproducible experiment runner
- M6 — Baseline, voxel, outlier and noise robustness experiments (**postponed**)
- M7 — 20–30 page seminar, reproducibility guide, v0.1.0 release

## Scope boundaries

Cooperative fusion, V2V communications and a database remain future scope. Optional
Modal-hosted PointPillars inference is implemented; Studio adds explicit execution
controls over it. Cloud account/budget management is outside application scope.
Future: OPV2V and ML late fusion (Applied ML); MQTT-based simulated exchange (IoT).

## M0 exit criteria

1. KITTI sample loads and visualization verified on a real M1 Pro.
2. A compatible pretrained 3D detector runs on a suitable GPU. The standalone runner has a successful Kaggle T4/OpenPCDet execution report; notebook archival and per-box equivalence remain open. See [feasibility evidence](pointpillars-feasibility.md).
3. [Dataset source, terms and pinned validation split](kitti-dataset.md) documented. Model source/version/hash are recorded; checkpoint usage terms remain unresolved.
4. CI green.

The application implements KITTI integration, four CPU preprocessing stages, the
PointPillars adapter, Modal transport, evaluation/export/reproducibility, Open3D
views and Studio. A verified single-frame validation pilot is infrastructure
evidence, not completion of M6. The current priority is application quality and
academic delivery; no further research run is authorized by this roadmap.
See [evidence](validated-inference-evidence.md) and [readiness](academic-readiness.md).
