# Raven Vision academic-readiness assessment

## Assessment

**Suitable for a university seminar application/demo without completing M6**, if
claims are limited to implemented engineering, genuine scoped inference evidence
and explicitly qualified validation. M6 is postponed, not complete. The seminar
must not claim cooperative fusion/V2V exchange, representative KITTI accuracy,
robustness improvements, FPS or comparative latency studies that were not measured.
This is an assessment/report plan, not the completed seminar or presentation.

New Studio Experiments orchestration has automated synthetic/Qt evidence; its live
cloud acceptance is still a separate future authorization item. A safe seminar demo
can use local data/preprocessing/viewers and read-only saved genuine results, without
new cloud execution or completing M6.

## Demonstrable capabilities and evidence

| Capability | Demonstration / source | Honest boundary |
| --- | --- | --- |
| Data and coordinates | KITTI scan summary, labels, calibration, Velodyne boxes; Dataset screen and KITTI guides | Dataset/model rights and exact source frames matter; no invented image dimensions. |
| CPU processing | Ordered range/voxel/outlier/noise stages, parameter validation/counts; Processing screen | Lossy transformations do not demonstrate improved detection quality or latency. |
| Real AI inference | Preserved `train/000000` and `val/000053` native Modal manifests; [evidence summary](validated-inference-evidence.md) | Genuine pretrained inference, not training a new network or completing a validation benchmark. |
| Results integrity | Native request/response/model/input digests, offline verification, JSON/CSV exports | Consistency is not independent hardware attestation; replay is CPU preprocessing only. |
| Visualization | Calibrated GT/prediction overlays, class controls, raw/processed comparison, navigation/export | Optional external Open3D windows; verify display/platform behavior on the presentation machine. |
| Desktop orchestration | Four pages; review/check/deploy/run/owned-stop controls and protected subprocess lifecycle | New cloud UI tested with mocks; genuine existing run was produced by CLI, not this new page. |
| Evaluation | Existing CPU reference AP_R40 pipeline, class/difficulty eligibility, missing-data states | One-frame sparse sampling is not representative accuracy or official server certification. |

## Existing measured observations

`val/000053`: 123,279 points, empty Raven preprocessing, 19 predictions
(Car 10, Pedestrian 8, Cyclist 1). Tesla T4 initialization 11.132872811 s;
synchronized adapter detection 0.693839327 s; client scope 24.647571292 s excludes
initial loading/persistence. Intervals overlap and must not be added or turned into FPS.

Car 3D AP_R40 is 5% / 10% / 10% (Easy/Moderate/Hard) at IoU 0.7, with only
4/5/6 eligible GT objects. Pedestrian/Cyclist AP is unavailable at IoU 0.5 because
that frame has no eligible GT for them. Fixed recall bins are underfilled. Present
these as successful pipeline observations with limitations, not a model scorecard.

## Suitable genuine figures and screenshot plan

Use operator-owned local artifacts, crop/redact paths/account details before public
submission and verify rights for dataset-derived figures. No licensed images or
weights are bundled in this repo. Do not manufacture screenshots or invent 3D renders.

- Existing native Studio Results screenshot from the initial/polish session shows
  the genuine 29-detection **training** run. Label it `train/000000`, not `val/000053`.
- A genuine Qt capture of saved `val/000053` Results may show the actual 19 counts
  and timings; record whether it is a desktop capture or an offscreen widget render.
- New Experiments UI configuration screenshot can illustrate controls/gates off;
  it does not prove successful GUI deployment/inference.
- Use actual Open3D screenshot exports for LiDAR + GT + predictions and comparison
  only if the operator verifies real rendered content/camera/alignment and export.
  Otherwise retain this as a figure to capture, not completed evidence.
- Use small independently generated synthetic geometry diagrams/fixtures when
  explaining axes or preprocessing, explicitly labeled synthetic rather than KITTI.

Recommended architecture figures (count their space inside the page budget):

1. Component diagram: Qt views → services / explicit child CLI → config/runner →
   RemoteDetector → Modal transport → reviewed T4 worker → validated artifacts.
   Show the Open3D process and optional dependency boundaries separately.
2. Inference sequence: review → read-only preflight → operation confirmation →
   one submission → strict response/persistence → owned stop → offline verification.
   Include timeout/uncertain branch; do not depict cancellation as guaranteed.
3. Coordinate diagram: camera GT bottom center/full calibration versus LiDAR
   prediction geometric center/+Z yaw, identifying evaluator upright convention.

## Proposed 25-page allocation (including front matter and figures)

| Part | Pages |
| --- | ---: |
| Cover | 1 |
| Table of contents | 1 |
| Problem, goals and scoped contribution | 2 |
| LiDAR / pretrained 3D detection background | 3 |
| Architecture and process/coordinate figures | 3 |
| Dataset/model provenance and rights | 2 |
| Implementation and genuine application screenshots | 5 |
| Testing, preserved AI execution and evaluation observations | 3 |
| Threats to validity, security/platform limitations | 2 |
| Conclusion and postponed future work | 1 |
| References | 2 |
| **Total** | **25** |

Figures/tables are included within these allocations, not added as extra pages.
Use source/provider/reference citations rather than uncited screenshots of APIs.
Relevant guides: KITTI annotations/calibration/dataset; preprocessing pipeline;
PointPillars adapter/checkpoint provenance; Modal inference/audit; experiment runner,
KITTI evaluation, latency, results export/reproducibility; Studio/Experiments.

## Presentation blockers and next steps

For local/saved-result presentation, no additional M6 experiment is required.
Review the [audit findings](qa/studio-modal-audit.md): legacy pinned torch has a
known loader vulnerability and must not process arbitrary untrusted weights;
checkpoint license scope is unresolved; archive profile changes need migration.
These are mandatory limitations, not claims of safety/commercial clearance.

Before presenting: review/merge the new application PR when satisfied, install
compatible optional dependencies from that source, verify the demonstration Mac's
actual Open3D interactions/screenshots, load the intended genuine result and prepare
a local/offline fallback. If a **live GUI** run is part of the planned presentation,
its new orchestration requires a separately reviewed/authorized acceptance test
with current rights/account/cost gates. No such action is authorized by this report.

M6 baseline/robustness research, larger-frame aggregation, timing distributions,
model/runtime modernization, signed packaging and future cooperative perception
remain explicit future work. Do not close research issues to make the seminar
appear complete. No PR #83 merge or existing issue closure is part of this delivery.
