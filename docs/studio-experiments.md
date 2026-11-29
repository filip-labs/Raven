# Studio Experiments: explicit Modal execution

Experiments is the fourth Studio page. It reuses the existing schema-v2 config,
runner, transport, native response validators, persistence and Results verifier.
It is not another detector, dataset browser or research batch executor.
Starting Studio, opening data, loading JSON and switching pages make **no cloud
calls**. Check Readiness is explicit and may perform read-only authenticated API calls.

## Installation and authentication

```bash
python -m pip install -e ".[dev,studio,modal,visualization,preprocessing]"
raven studio
```

Normal local usage works without Modal, CUDA, PyTorch, OpenPCDet or weights on the
desktop. Optional SDK must be **1.6.4**; authenticate separately with the SDK's
supported profile workflow. Enter the exact authenticated workspace in the page.
The current pane supports profile-based credentials, not environment-token
credential overrides. It never displays tokens, asks for secrets or changes
profiles, account limits, payments, Volumes or checkpoint contents.

Cloud actions currently require macOS/Linux host-local POSIX locking. General
Studio/Open3D platform support remains separately qualified in the Studio guide.
Deploy also requires a source checkout containing `providers/modal/app.py`; an
installed wheel alone may inspect/run saved results but cannot supply that entry.
The existing private `raven-pointpillars-weights` Volume and `pointpillar.pth`
metadata must be present; the pane never creates/uploads/replaces them. Metadata
checks do not rehash remote weights; native worker/response checks verify the
pinned bytes and model at execution.

## Configuration and scope

Load an existing schema-v2 Modal experiment JSON. Unsupported sources, unlabeled
test split, another app target, unsafe paths or selections over the existing cap
are rejected. Default templates select one frame; loaded configurations may contain
1..8 explicit/validated frames within `remote.max_frames`.

Alternatively select a Dataset train/val frame, edit the Processing page's ordered
stages, and choose **Prepare Selected Frame**. Studio validates any pending stage
edits, asks for a new experiment ID, output root and new JSON file. It uses the
existing `ExperimentConfig` and exclusive writer. Only the selected frame is
included; no entire dataset or research subset is silently selected, and preparing
JSON runs no preprocessing or inference. Original input arrays/files are unchanged.

Choose an output root outside Git or an ignored `outputs/` directory. Review
dataset/split, ordered frame IDs/count, preprocessing, T4/environment, ID,
output path and config digest. Loading data never sets cloud consent. Empty stages
mean a raw Raven baseline; nonempty stages invoke the existing pipeline at run time.
Do not infer evaluation readiness from inference inputs: nonempty predictions
require authentic matching images for the separate evaluator.

## Readiness, opt-ins and confirmations

**Check Readiness** runs selected-input validation and read-only SDK/profile/app/
Volume checks in a background process. It reports input validity, SDK version,
workspace, environment, deployment and authorization separately. Missing dependencies,
credentials, Volume/file metadata or permissions produce a blocked/error state.
No deployment or function invocation occurs. App listing is not a global proof of
terminal status for all prior calls: the operator must reconcile earlier uncertain
requests before confirming another scope.

For a later explicitly approved real operation, an operator may launch Studio with:

```bash
# Only after reviewing applicable rights, current finances and exact execution scope:
export RAVEN_ALLOW_MODAL_GPU=1
export RAVEN_MODAL_ASSET_RIGHTS_CONFIRMED=1
export RAVEN_MODAL_TRUSTED_LOADING_SECRET=0
raven studio
```

Studio **never changes the two opt-ins from 0 to 1**. Its checkboxes do not bypass
them or independently grant third-party rights. Rights, current billing/credit/
budget review and prior-call terminal-state acknowledgments start unchecked and
reset on a config/workspace change. Child processes recheck the gates, config
identity, account and inputs immediately before deployment/inference. Trusted legacy
loading stays disabled regardless of the parent's setting.

SDK metadata does not independently confirm current credit/usage/spend limits;
the operator reviews these outside Studio. Timeout/credits/container caps do not
guarantee maximum financial exposure. The pinned legacy runtime and unresolved
checkpoint-license scope remain described in the Modal/provenance guides.

## Deployment, inference and cleanup

1. **Deploy Modal Worker** asks a separate default-No confirmation showing exact
   workspace, frames, config identity/output and build/startup cost risk. It invokes
   the reviewed deployment CLI once, using literal argument arrays. An already-active
   target is blocked; Studio never overwrites a known unrelated deployment.
2. The actual App ID/version/T4 metadata is recorded. Deployment failure or uncertain
   identity is not retried or silently adopted; inspect Modal manually.
3. **Run Inference on Modal** asks a new default-No confirmation for the exact scope,
   including its automatic **owned-deployment stop after the attempt**. It invokes
   existing `run-experiment` once, never once per UI refresh or button double-click.
4. **Completed / Failed / Uncertain** describes the persisted outcome. Successful
   manifests are loaded with existing evidence validation. **Open Results** displays
   actual counts/timings/evidence kind; **Verify Results** invokes existing offline
   original-input/replay verification. AP/evaluation and exports remain existing CLI
   workflows, not simulated GUI metrics.
5. **Stop Owned Deployment** has its own confirmation and is available for recorded
   ownership even if GPU opt-ins were subsequently disabled. ID, version and workspace
   must still match. Cleanup failure is visible and never claimed as remote termination.

Each ID has durable private records under
`OUTPUT_ROOT/.studio-control/EXPERIMENT_ID/`: normalized configuration, exclusive
single-attempt deploy/run claims, owned App ID/version/workspace, outcome and sanitized
event logs. Run artifacts remain in the existing run directory/schema. The same
ID cannot be retried automatically after failure, timeout, crash or restart. Do not
delete claim files to make a retry button work; reconcile remote state, obtain a
new explicit scope authorization and choose a new unique experiment identity.

A host-local workspace/environment/app lock prevents concurrent Studio mutations
across windows/output roots. It is not a provider lease and cannot prevent a
terminal command or another machine from changing deployments. Name-resolution
and owned-ID/version checks reject changed targets; record/live checks have the
usual distributed check/use race. Account coordination remains an operator obligation.

## Cancellation and failure recovery

Progress is indeterminate phase text, not invented percentages. Commands run outside
Qt's UI thread; bounded logs are conservatively redacted for credential-related
lines/token patterns. Credentials are never deliberately logged, but redaction
cannot identify every arbitrary secret; do not paste secrets into names/paths.

**Cancel Local Wait** warns that killing a client does not prove a remote request
stopped. It terminates the local process group and attempts owned cleanup when
possible; forced termination may interrupt that cleanup. Persistent claims remain,
UI reports uncertainty, and no new submission is allowed. Closing while a cloud
operation is active is refused with a warning; keep Studio open through cleanup or
explicitly cancel/reconcile first. An OS crash/force quit cannot be made a reliable
remote cancellation guarantee.

After failure inspect the saved native failed-run/session evidence, read-only
account/call state and the recorded owned deployment. Never guess App IDs, stop
unrelated applications, fetch results with unsafe deserialization, upload weights,
change limits or rerun because an artifact is incomplete. Failed deployment with
unconfirmed ownership requires manual provider inspection; no blind auto-stop.

## Validation boundary

This integration has synthetic CPU/Qt tests for confirmations, gates, persistent
single-attempt behavior, ownership/changed targets, concurrent windows, safe process
arguments, local cancellation, missing SDK/credentials, uncertainty and cleanup.
No real GUI deployment or inference was run for this task. The genuine CLI
[`val/000053` evidence](validated-inference-evidence.md) validates the reused backend,
not this new UI orchestration. Perform a future separately authorized GUI acceptance
run before claiming its cloud path was live validated. M6 remains postponed.
