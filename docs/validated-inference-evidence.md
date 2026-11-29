# Validated inference evidence and research boundary

This is a factual summary of preserved genuine runs. It is not a benchmark paper,
a new execution authorization, or an assertion of measured full KITTI accuracy.

| Evidence | Role and result |
| --- | --- |
| Historical KITTI `train/000000` | RV-049 native Modal runner succeeded, 29 predictions: Car 4 / Pedestrian 19 / Cyclist 6. Training smoke only. |
| KITTI `val/000053` | First controlled validation pipeline smoke succeeded: 123,279 original/processed points, seed 42, Raven preprocessing `[]`; **19 predictions: Car 10 / Pedestrian 8 / Cyclist 1**. |

The validation run is `m6-baseline-val-000053-images-ready-01`, source revision
`584a8f1daabdcc451a50438744a4f638b33d9197`. App
`ap-R9C9uzDtOAawER4jRZYyEc` (version 1) ended **stopped, zero tasks**;
FunctionCall `fc-01M8J8X1GSFZ86TPYD18H4XY9D` ended **SUCCESS**. Exactly one
deployment and one submission occurred. There was no inference retry.
See the [confirmed evidence comment](https://github.com/filip-labs/Raven/pull/83#issuecomment-7247727159).

The genuine run's input SHA256 is
`5f03582872b51f4b9b1384d694fc2e1b018c61e9b402ed92bed2caf23c932374`;
request `74887107e2dee8ba518eda7a173977dc1224777ac6551ed6ca577be78bbc4083`;
response `29dc4c4a0f3428ed37f283025d472a5be5dd63a3e3e707da69dc62ab9c161c11`.
Model/checkpoint/source/recipe identities match the pinned native contracts.
Production input/replay verification and JSON/CSV export verification passed.
Original training evidence and earlier failure diagnostics remain unchanged.
No dataset, checkpoint, per-box capture or private local plan is included here.

## Actual scoped observations

- Model initialization: **11.132872811 s**.
- Synchronized GPU-backed adapter detection: **0.693839327 s**.
- Client preprocessing through validated detections: **24.647571292 s**;
  excludes initial input loading and final persistence.
- GPU: Tesla T4, capability 7.5. Pinned Python 3.10.13, torch 2.2.2+cu118,
  spconv-cu118 2.3.6, cumm-cu118 0.4.11, OpenPCDet revision
  `233f849829b6ac19afb8af8837a0246890908755`, checkpoint SHA256
  `4c83fc0fa02575b9b3e9dec676f698e7a70bb5a795e89f91df8a96b916fa19e2`.

Timing intervals overlap and must not be summed. One remote request cannot
establish steady-state latency, a distribution, FPS or a comparison to MacBook CPU
execution. GPU timing includes adapter work rather than only neural-network kernels.

The existing evaluator succeeded with genuine matching labels/calibration/image:

| Metric / class | IoU | Easy | Moderate | Hard |
| --- | ---: | ---: | ---: | ---: |
| 3D AP_R40 / Car | 0.7 | 5% | 10% | 10% |
| BEV AP_R40 / Car | 0.7 | 5% | 10% | 12.142857% |
| 3D/BEV / Pedestrian | 0.5 | unavailable | unavailable | unavailable |
| 3D/BEV / Cyclist | 0.5 | unavailable | unavailable | unavailable |

Car eligible ground truth is only **4/5/6** by Easy/Moderate/Hard. Other classes
have no eligible GT on this frame. Unavailable is not zero. Fixed recall bins are
underfilled; these numbers demonstrate pipeline execution, **not representative
model accuracy**. Counts are model predictions, not verified true-positive totals.
Raven's CPU reference adapter is not certified equivalent to the official server.
Canonical membership does not establish independence from checkpoint training data.

M6 research/benchmarking is **postponed by project decision**. The frozen subset,
PR #83, outstanding rights caveats and historical artifacts remain intact. This
application work did not run/extend research, process that subset or launch any
cloud computation. New Studio orchestration is tested with mocked cloud boundaries;
the genuine CLI pilot must not be presented as a live validation of the new GUI.
