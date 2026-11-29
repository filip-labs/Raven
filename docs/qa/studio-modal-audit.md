# Raven application and documentation audit

Audit scope: application finalization from `origin/main` at
`0969993641fbf2b63c05c80aacdacc23db4f1e6c`, dedicated Studio feature branch.
PR #83/M6 code was not merged or modified. Research is postponed; no subset
execution, benchmark or cloud operation is part of this audit.

## Method and evidence limits

Reviewed source boundaries, test inventory, strict contracts, configuration/CI and
README/guide claims across the areas below; ran the entire CPU suite and focused
new orchestration/UI tests. Read-only GitHub metadata confirmed homepage/topics,
eight real milestones and 23 labels. Findings distinguish source/test evidence,
previously genuine CLI execution and new mocked GUI behavior. This is an engineering
review, not a proof of every execution path, a penetration test, a license clearance
or independent GPU attestation. Not every platform/GUI interaction can be established
by synthetic CI. No new deployment or inference was used to fill evidence gaps.

## Capability / documentation / regression matrix

| Area | Source reviewed | Contract and supporting tests | Documentation disposition |
| --- | --- | --- | --- |
| Core models | `core/point_cloud.py`, `perception/detection/base.py` | finite float32 copied XYZI; explicit box dimensions/axis/position reference; `test_point_cloud`, `test_detection_models`, `test_detector_contract` | Annotation/calibration/object-detector guides match scientific conventions; weak direct metadata typing noted below. |
| KITTI | `kitti_loader.py`, `kitti_annotations.py`, `kitti_calibration.py`, `frame_manifest.py`, `scripts/validate_kitti_dataset.py`; `experiments/splits.py` | little-endian N×4, DontCare/visibility, rigid transforms including full box orientation, pinned disjoint membership; `test_kitti_*` | Canonical split is separate from filename syntax and checkpoint-training independence. No images/dimensions are invented. |
| Preprocessing | `range_filter.py`, `voxel_downsample.py`, `statistical_outlier_removal.py`, `noise.py`, `pipeline.py` | inclusive range; floor/zero-origin ordered float64 means; exact chunked CPU KDTree/self exclusion/population std; PCG64 seed/XYZ-only noise; prevalidated ordered/repeated stages; `test_range_filter`, `test_voxel_downsample`, `test_statistical_outlier_removal`, `test_noise`, `test_pipeline`, `test_preprocessing_regression` | Existing numerical and empty/small-cloud policies remain; no claimed accuracy/latency improvement. No algorithms rewritten. |
| Detection | `pointpillars.py`, `_openpcdet.py`, `predictions.py`, `reference_validation.py` | lazy GPU imports/lifecycle, pinned assets, strict shape/class/score/finite validation, native serialization and coordinate semantics; adapter/reference/conversion/script tests | Genuine earlier numerical comparison is scoped to its tested frame. Current one-frame validation evidence summarized separately. |
| Remote inference | `inference/contracts.py`, `json_native.py`, `detector.py`, `modal_transport.py`, `worker.py`, `modal_image.py`, `image_validation.py`; `providers/modal/app.py` | two opt-ins, max points/frames, model/source/recipe/request/response binding, exact built-in JSON types, native failures, one spawn/no app-level retry; `test_remote_inference`, `test_modal_serialization`, `test_modal_m5_integration`, `test_modal_image_audit` | Runtime/security/source-history caveats retained; new GUI reuses these modules unchanged. |
| Config/runner | `experiments/config.py`, `runner.py`, `artifacts.py` | schema/source compatibility, ordered seeded selection, protected paths, preflight, exclusive run reservation, final manifest; config/runner tests | Studio does not add another schema or detector; new one-frame preparation uses validated APIs. |
| Timing/evaluation | `benchmark/spec.py`, `timing.py`, `experiment.py`, `gpu.py`; `evaluation/inputs.py`, `geometry.py`, `backend.py`, `evaluate.py` | exact timing scopes/statistics, no CUDA fallback, strict completed-run/source checks, genuine PNG metadata, pinned AP_R40/IoU/difficulty; benchmark/evaluation tests and independent analytic fixtures | Single-frame AP/FPS generalization rejected. `val/000053` evidence and M6 postponement clarified. |
| Export/reproducibility | `exporting/evidence.py`, `export.py`, `csv_tables.py`; `reproducibility/verify.py`, `policy.py`, `bundle.py` | source hashes/native remote binding, exclusive publication, unknown science preserved, explicit tolerances/environment partition; export/reproducibility/integration tests | Integrity/CPU replay is not fresh GPU reproduction or attestation. No new multi-run AP aggregation. |
| Open3D | `visualization/boxes.py`, `overlays.py`, `comparison.py`, `scenes.py`, `viewer.py`, `coloring.py` | Velodyne predictions/calibrated GT, toggles/classes, matched camera state, lazy navigation, exclusive real framebuffer exports; box/overlay/comparison/scenes/viewer tests | Rendering remains optional/external-process; GUI tests do not certify actual pixels or platform support. |
| Studio | `studio/services.py`, `state.py`, `tasks.py`, `main_window.py`, `theme.py`, `widgets.py`; new experiment modules | no implicit cloud, source routing, background work, literal CLI args, controls/Results/close handling; existing Studio tests + new service/Qt cases | Four sections documented. CLI genuine evidence is distinct from new GUI orchestration validation. |
| CI/package | `pyproject.toml`, `.github/workflows/ci.yml`, `.gitignore` | normal dev job Qt-free, optional headless Qt job; all execution gates explicitly off in CI; no credential requirement | Optional dependencies/source-checkout requirement and legacy asset exclusions clarified. |

Matrix references use filenames under `src/raven` / `tests`; see each linked guide
for exact public API/CLI syntax. No dead detection implementation was substituted
for the existing engine; intentional synthetic test doubles remain labeled synthetic.

## Findings and dispositions

Severity describes impact and context, not a claim that every advisory is an
exploitable defect in the demonstrated trusted-input workflow.

| ID | Severity | Evidence / location | Disposition / recommendation |
| --- | --- | --- | --- |
| A01 | High, inherited dependency risk | `inference/image-spec.json` pins torch 2.2.2. [Upstream advisory GHSA-53q9-r3pm-6pq6](https://github.com/pytorch/pytorch/security/advisories/GHSA-53q9-r3pm-6pq6) reports `weights_only=True` RCE affecting <=2.5.1, patched in 2.6.0. | Open: do not call this an untrusted-model sandbox. Use only the exact independently trusted checkpoint/private scope; no unsafe fallback. Modernizing torch/Python/native extensions requires a separately reviewed profile and authorized validation, not silent changes here. |
| A02 | Medium, archive evolution | `inference/contracts.py:validate_response_metadata` compares worker source and recipe to current local fingerprints; `worker.py:runtime_source_sha256` includes core/model files. `image-spec.json` still has historical candidate status. | Preserve fingerprints and strict validators. Document the stale descriptor as historical. Propose a versioned trusted-profile archive/migration before changing pinned runtime/core files; no permissive historical-profile acceptance added. |
| A03 | Medium, misleading documentation | README/Studio claimed no experiment execution; ROADMAP claimed no detector/cloud services; development plan called existing metadata pending. | Corrected against implementation and read-only GitHub metadata. Added current evidence, operating guide and explicit M6 postponement. Historical audit observations are labeled historical, not erased. |
| A04 | Medium, accidental licensed-data inclusion | Original checkout contains an untracked legacy `src/raven/perception/data/kitti/` copy; root-only `/data/` rules do not ignore nested labels/images. | Added only the precise legacy-directory ignore rule in this feature branch; verified with `git check-ignore --no-index`. Original files/status/index untouched. No data moved/deleted/staged. |
| A05 | Medium, distributed lifecycle limitation | CLI runner's result-wait timeout excludes lookup; stop acknowledgment/call graph alone are not global completion guarantees. GUI or OS termination can leave uncertainty. | New durable attempt claims, host-local workspace/app lock, action-specific confirmation, current ID/version/name checks, owned-only cleanup, explicit uncertain state and close/cancel warnings. Cross-machine/provider races remain; never promise a hard billing cap. |
| A06 | Low, public model metadata typing | Reproduction: `PointCloud(np.zeros((1,4)), 123)` accepts an integer frame ID; `__post_init__` checks truthiness rather than string type, while detection boxes validate text. | Open recommendation: normalize strict core metadata policy in a separate reviewed compatibility change. Canonical KITTI/remote/prediction boundaries already reject invalid IDs. Altering this fingerprinted core file here would invalidate historical response profiles (A02). |
| A07 | Low, PNG trust boundary | `evaluation/geometry.py:image_metadata` validates header/chunk framing/CRC and dimensions, not full pixel decompression/acquisition authenticity. | Clarified structural metadata trust boundary; matching official assets remain operator responsibility. Consider optional full decode verification for hostile/untrusted image inputs separately; no fabricated dimensions or replacement images. |
| A08 | Medium, evidence/acceptance gap | Existing genuine CLI T4 pilots do not exercise this new GUI controller; headless Open3D tests do not prove graphical output. | Open acceptance item: future separately authorized GUI cloud smoke, plus operator desktop checks for renderer controls/export. No cloud run authorized/performed in this audit. CPU/saved-evidence presentation can proceed with honest scope. |
| A10 | Medium, failed-response diagnostics | `inference/detector.py:RemoteDetector.detect` validates a response before publishing `_provenance`. If validation raises after transport returns, the invocation ID may not reach the runner failure record. | Open proposal: retain a minimal safe invocation identity on validation failures in a separately reviewed fingerprinted-backend change. GUI persistent claims/owned cleanup prevent retry and guessed stopping, but cannot reconstruct missing call IDs. |
| A09 | Low, source deployment distribution | Reviewed deployment entry lives in `providers/modal/app.py`, outside installed wheel packages. | New deployment action reports an actionable source-checkout requirement. Document wheel/local browsing versus source deployment rather than silently finding another checkout. |

No new reproducible scientific geometry/AP/preprocessing regression was found in
the reviewed tests/boundaries. That is not a claim that the entire system is free
of bugs. Correct code was left intact; no broad architecture rewrite or M6 change.

## Corrected discrepancies / new regression protection

- README, roadmap, development plan, Studio and Modal audit status now distinguish
  implemented application, historical findings, genuine one-frame evidence and
  postponed research.
- Experiments lives in a dedicated page; configuration/session rules, Qt process
  controller and explicit child orchestration are separate from backend algorithms.
- Loading/startup never checks credentials or starts a cloud operation. Read-only
  readiness does not imply financial approval or full AP readiness.
- No automatic environment opt-in, checkpoint upload, trusted-loading Secret,
  arbitrary shell command, retry, unrelated stop or budget modification is exposed.
- Session claims persist before actions, survive crashes and are shared by the same
  experiment ID. Host locks cover multiple local windows. Changed config/account/
  deployment-name resolution/ID/version are rejected before inference/stop.
- Timeout/local cancellation preserves uncertainty; cleanup is only for owned
  deployments and explicitly reported if unconfirmed. Existing Results/verification
  paths are reused, with synthetic fixtures labeled rather than promoted to AI evidence.
- CPU and optional GUI CI explicitly disable all execution gates; new tests mock
  remote operations and use small local child programs for lifecycle/timeout checks.

## Remaining architectural proposals (not silently implemented)

Versioned source/runtime acceptance for archived evidence; an upgraded supported
GPU profile; provider-side execution leases/finance controls if multi-machine
operation becomes necessary; full image-decoding validation for untrusted sources;
strict core text policy; signed desktop packaging and an embedded renderer. These
need separate scope/review and, where applicable, fresh live authorization.

## Validation record

Exact full/focused counts and final CI links are recorded in the delivery PR.
Local final suite: **1,628 passed, 5 skipped**, 48.98 s, one existing Dash plugin
deprecation warning. The full suite includes **42 new service/GUI cases**, all passing. Ruff, dependency
and diff checks pass. The real saved validation export passes offline original
source/input verification with the new application code. Genuine Qt offscreen
renders show the Experiments gate-off screen and saved 19-detection Results.
A native preview launched without errors, but the desktop automation helper was
unavailable; native interactions/new cloud UI execution are not claimed verified.
Only the task-owned preview was terminated. All automated cases use CPU/synthetic data. Practical GUI checks are described in
that PR with genuine widget screenshots retained locally. No new paid operation,
benchmark or frozen-subset processing is part of validation. Original checkout,
RV-036 worktree, existing datasets/checkpoints and genuine run/evaluation/export
files are checked for preservation before delivery.
