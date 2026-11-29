"""Bounded Studio configuration and durable single-attempt sessions; no Qt or cloud calls."""

import importlib.metadata
import os
import re
from pathlib import Path

from raven.experiments.artifacts import write_json_exclusive
from raven.experiments.config import ExperimentConfig, load_experiment_config
from raven.experiments.runner import preflight_experiment
from raven.inference.contracts import MAX_POINTS, model_identity
from raven.inference.modal_transport import SDK_VERSION


def validate_config(config):
    if config.schema_version != 2 or config.model.source != "modal":
        raise ValueError("Experiments requires a schema-v2 Modal configuration")
    if config.model.remote.app != "raven-pointpillars":
        raise ValueError("Only the reviewed raven-pointpillars deployment is supported")
    if config.dataset.split not in ("train", "val"):
        raise ValueError("Experiments supports labeled canonical train or val only")
    if not 1 <= len(config.frame_ids) <= config.model.remote.max_frames <= 8:
        raise ValueError("Experiments is bounded to 1..8 frames; default to one")
    return config


def load_config(path):
    return validate_config(load_experiment_config(path))


def selected_frame_config(dataset, frame_id, stages, experiment_id, output_directory):
    """Use existing schema and active ordered stages; never enumerate a research subset."""
    from raven.experiments.splits import split_membership

    if frame_id not in split_membership(dataset.split)[0]:
        raise ValueError("Selected frame is outside the declared canonical split")
    return validate_config(
        ExperimentConfig.from_dict(
            {
                "schema_version": 2,
                "name": "Studio single-frame PointPillars",
                "experiment_id": experiment_id,
                "dataset": {"root": str(dataset.root), "split": dataset.split},
                "frames": {"ids": [frame_id]},
                "model": {
                    "name": "pointpillars",
                    "source": "modal",
                    "remote": {
                        "app": "raven-pointpillars",
                        "environment": "main",
                        "worker_class": "PointPillarsWorker",
                        "timeout_seconds": 600,
                        "max_frames": 1,
                    },
                },
                "preprocessing": stages,
                "seed": 42,
                "output": {
                    "directory": str(Path(output_directory).resolve()),
                    "artifact_prefix": "studio",
                },
            },
            base_dir=Path.cwd(),
        )
    )


def gates():
    return {
        key: os.environ.get(key) == "1"
        for key in ("RAVEN_ALLOW_MODAL_GPU", "RAVEN_MODAL_ASSET_RIGHTS_CONFIRMED")
    }


def local_readiness(config):
    validate_config(config)
    try:
        sdk = importlib.metadata.version("modal")
    except importlib.metadata.PackageNotFoundError:
        sdk = None
    report = preflight_experiment(config)  # Input checks only, never a transport/submission.
    inputs_valid = len(report.frames) == len(config.frame_ids) and (
        report.status == "ready"
        or all(f.phase == "unsupported_environment" for f in report.failures)
    )
    authorization_only = (
        report.status == "blocked"
        and bool(report.failures)
        and all("Modal blocked: explicit RAVEN_" in f.message for f in report.failures)
    )
    capacity_ok = all(
        identity.bytes <= MAX_POINTS * 16
        for frame in report.frames
        for key, identity in frame.files
        if key == "scan"
    )
    return {
        "inputs_valid": inputs_valid and capacity_ok,
        "execution_dependencies_valid": (report.status == "ready" or authorization_only)
        and capacity_ok,
        "runner_status": report.status,
        "failures": [{"phase": f.phase, "message": str(f.message)} for f in report.failures],
        "sdk": sdk,
        "sdk_supported": sdk == SDK_VERSION,
        "deployment_entry_available": (
            Path(__file__).resolve().parents[3] / "providers/modal/app.py"
        ).is_file(),
        "gates": gates(),
        "config_sha256": config.config_sha256,
        "frames": list(config.frame_ids),
        "model": model_identity(),
        "evaluation": "Not evaluated; saved predictions/images required",
    }


def sanitize(text):
    """Conservative line filtering, including command errors; never persist raw SDK output."""
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", str(text))
    lines = []
    for line in text.splitlines():
        if re.search(
            r"token|secret|password|authorization|bearer|api[_-]?key|oauth|\bak-|\bas-|\beyJ",
            line,
            re.IGNORECASE,
        ):
            lines.append("[credential-related output omitted]")
        else:
            lines.append(line[:2000])
    return "\n".join(lines)[-24000:]


class Session:
    """One experiment ID owns one durable control directory across windows/restarts."""

    def __init__(self, config):
        self.config = validate_config(config)
        self.path = config.output.directory / ".studio-control" / config.experiment_id
        if self.path.resolve() != self.path:
            raise ValueError("Session path cannot redirect through a symlink")

    def create(self):
        self.path.mkdir(parents=True, exist_ok=False)
        write_json_exclusive(self.path / "experiment.json", self.config.to_dict())
        return self

    def claim(self, action):
        if action not in ("deploy", "run"):
            raise ValueError("Unknown single-attempt action")
        write_json_exclusive(
            self.path / f"{action}.claim.json",
            {
                "action": action,
                "config_sha256": self.config.config_sha256,
                "policy": "Single attempt; never automatically retry, including after uncertainty",
            },
        )

    def owned(self):
        from raven.evaluation.inputs import strict_json

        path = self.path / "deployment.json"
        if not path.is_file():
            return None
        value = strict_json(path.read_bytes())
        if (
            not isinstance(value, dict)
            or set(value) != {"app_id", "version", "workspace"}
            or not isinstance(value["app_id"], str)
            or not re.fullmatch(r"ap-[A-Za-z0-9]+", value["app_id"])
            or type(value["version"]) is not int
            or value["version"] < 1
            or not isinstance(value["workspace"], str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value["workspace"])
        ):
            raise ValueError("Malformed owned-deployment record; inspect session evidence")
        return value

    def history(self):
        from raven.evaluation.inputs import strict_json

        if not self.path.exists():
            return None
        if load_config(self.path / "experiment.json").config_sha256 != self.config.config_sha256:
            raise ValueError("Session configuration identity differs from loaded experiment")
        result = self.path / "run-outcome.json"
        if result.is_file():
            value = strict_json(result.read_bytes())
            if not isinstance(value, dict) or value.get("state") not in (
                "Completed",
                "Failed",
                "Uncertain",
            ):
                raise ValueError("Invalid persisted run outcome")
            return value
        if (self.path / "run.claim.json").exists():
            return {
                "state": "Uncertain",
                "message": "Earlier run was claimed without a confirmed outcome; no retry",
            }
        if self.owned():
            return {
                "state": "Deployed",
                "message": "Recorded ownership; refresh read-only live status before any action",
            }
        return {
            "state": "Uncertain",
            "message": "Deployment outcome/ownership unconfirmed; inspect Modal manually",
        }

    def record(self, name, value):
        write_json_exclusive(self.path / name, value)


class ActionLock:
    """Host-local POSIX lock shared by Studio windows/output roots; not a cloud lease."""

    def __init__(self, workspace, environment, app):
        import hashlib
        import tempfile

        if os.name != "posix":
            raise RuntimeError("Studio cloud actions currently require macOS/Linux POSIX locking")
        self.root = Path(tempfile.gettempdir()).resolve() / f"raven-studio-cloud-{os.getuid()}"
        self.name = hashlib.sha256(json_bytes([workspace, environment, app])).hexdigest()
        self.fd = None

    def __enter__(self):
        import fcntl
        import stat

        self.root.mkdir(mode=0o700, exist_ok=True)
        info = self.root.lstat()
        if (
            self.root.resolve() != self.root
            or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) & 0o077
        ):
            raise ValueError("Unsafe Studio cloud lock directory")
        self.fd = os.open(self.root / self.name, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(self.fd)
            self.fd = None
            raise RuntimeError(
                "Another Studio cloud action owns this workspace/app; no concurrent action"
            ) from exc
        return self

    def __exit__(self, *args):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def json_bytes(value):
    import json

    return json.dumps(value, separators=(",", ":")).encode()
