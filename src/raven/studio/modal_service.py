"""Explicit cloud orchestration over the existing CLI. Imported without SDK/network effects."""

import json
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path

from raven.inference.modal_transport import SDK_VERSION, check_opt_in
from raven.studio.experiments import ActionLock, Session, local_readiness, sanitize


class CommandFailure(RuntimeError):
    pass


class CommandTimeout(CommandFailure):
    pass


class ModalCLI:
    """Fixed argument arrays only. Bounded, sanitized logs; no weights/secret operations."""

    def __init__(self, config, log=lambda text: None):
        self.config, self.log = config, log
        self.env = {
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
            "PYTHONDONTWRITEBYTECODE": "1",
            "RAVEN_MODAL_TRUSTED_LOADING_SECRET": "0",
        }
        self.env.pop("RAVEN_MODAL_SMOKE_CONFIG", None)
        self.process = None

    def execute(self, arguments, *, timeout=60):
        # Never shell=True; only reviewed callers construct these arrays.
        self.process = subprocess.Popen(
            [sys.executable, *arguments],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=self.env,
            start_new_session=True,
        )
        process = self.process
        chunks = bytearray()
        overflow = False

        def drain():
            nonlocal overflow
            while block := process.stdout.read(4096):
                if len(chunks) + len(block) <= 2_000_000:
                    chunks.extend(block)
                else:
                    overflow = True

        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        try:
            code = self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            self.cancel()
            reader.join(timeout=5)
            self.log(sanitize(chunks.decode(errors="replace")))
            raise CommandTimeout(
                "Local wait ended; remote outcome may be uncertain. No resubmission."
            ) from exc
        reader.join(timeout=5)
        text = chunks.decode(errors="replace")
        self.log(sanitize(text))
        if overflow:
            raise CommandFailure(
                "Command output exceeded safe capture limit; inspect account manually"
            )
        if code != 0:
            raise CommandFailure(f"Reviewed command failed (exit {code}); see sanitized details")
        return text

    def cancel(self):
        if self.process is not None and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()

    def metadata(self, *args):
        return json.loads(self.execute(["-m", "modal", *args]))

    def account(self, workspace):
        if any(
            os.environ.get(k)
            for k in (
                "MODAL_TOKEN_ID",
                "MODAL_TOKEN_SECRET",
                "MODAL_OAUTH_REFRESH_TOKEN",
                "MODAL_OAUTH_CLIENT_ID",
                "MODAL_OAUTH_CLIENT_SECRET",
                "MODAL_OAUTH_JWT_KEY",
            )
        ):
            raise CommandFailure(
                "Environment-based credentials are not supported in this pane; use a named Modal profile"
            )
        profiles = self.metadata("profile", "list", "--json")
        active = [r for r in profiles if r.get("active")]
        if len(active) != 1 or active[0].get("workspace") != workspace:
            raise CommandFailure("Authenticated workspace does not match the reviewed workspace")
        return active[0]["workspace"]

    def status(self, workspace):
        self.account(workspace)
        env = self.config.model.remote.environment
        volumes = self.metadata("volume", "list", "--env", env, "--json")
        if not any(v.get("name") == "raven-pointpillars-weights" for v in volumes):
            raise CommandFailure(
                "Required private checkpoint Volume is unavailable; no creation/upload attempted"
            )
        files = self.metadata(
            "volume", "ls", "raven-pointpillars-weights", "/", "--env", env, "--json"
        )
        if not any(
            v.get("filename") == "pointpillar.pth"
            and v.get("type") == "file"
            and v.get("size") == 19383576
            for v in files
        ):
            raise CommandFailure(
                "Expected checkpoint file metadata unavailable; never upload or replace it here"
            )
        apps = self.metadata("app", "list", "--env", env, "--json")
        matches = [a for a in apps if a.get("description") == self.config.model.remote.app]
        active = [a for a in matches if a.get("state") != "stopped" or int(a.get("tasks", 0))]
        return {
            "workspace": workspace,
            "environment": env,
            "active_apps": active,
            "deployment": "active" if active else "stopped_or_absent",
            "volume": "existing; expected checkpoint filename/size present, bytes not independently rehashed",
            "account_limits": "Operator must review current billing/credits/limits",
            "call_state": "App listing is not a global proof that all earlier calls are terminal",
        }

    def app(self, identifier):
        return self.metadata(
            "app", "info", identifier, "--env", self.config.model.remote.environment, "--json"
        )

    def deploy(self):
        root = Path(__file__).resolve().parents[3]
        entry = root / "providers/modal/app.py"
        if not entry.is_file():
            raise CommandFailure(
                "Deploy requires a Raven source checkout with providers/modal/app.py"
            )
        self.execute(
            ["-m", "modal", "deploy", str(entry), "--env", self.config.model.remote.environment],
            timeout=1800,
        )

    def infer(self, config_path):
        self.execute(["-m", "raven.cli", "run-experiment", str(config_path)], timeout=900)

    def stop(self, app_id):
        self.execute(
            [
                "-m",
                "modal",
                "app",
                "stop",
                app_id,
                "--env",
                self.config.model.remote.environment,
                "--yes",
            ]
        )


def readiness(config, workspace, driver):
    local = local_readiness(config)
    result = {"local": local, "remote": None}
    if not local["sdk_supported"]:
        return result | {"error": f"Install .[modal]; expected Modal {SDK_VERSION}"}
    try:
        result["remote"] = driver.status(workspace)
    except Exception as exc:  # noqa: BLE001 -- Never expose SDK exceptions or credentials.
        result["error"] = (
            f"Read-only Modal metadata unavailable ({type(exc).__name__}); see sanitized log"
        )
    return result


def authorize(config, workspace, confirmation, driver, action):
    check_opt_in()  # Environment authorization is mandatory, separate from GUI confirmation.
    if (
        not isinstance(confirmation, dict)
        or confirmation.get("action") != action
        or confirmation.get("confirmed") is not True
        or confirmation.get("rights_reviewed") is not True
        or confirmation.get("billing_reviewed") is not True
        or confirmation.get("prior_calls_terminal") is not True
        or confirmation.get("workspace") != workspace
        or confirmation.get("config_sha256") != config.config_sha256
    ):
        raise ValueError("Explicit scope, rights, billing and prior-call confirmation required")
    result = readiness(config, workspace, driver)
    if (
        result.get("error")
        or not result["local"]["inputs_valid"]
        or not result["local"]["execution_dependencies_valid"]
    ):
        raise ValueError("Preflight is not ready; no cloud operation attempted")
    return result


def owned_app(session, driver):
    owned = session.owned()
    if not owned:
        raise ValueError("No deployment owned by this session; refusing stop or inference")
    driver.account(owned["workspace"])
    current = driver.app(owned["app_id"])
    if (
        current["app_id"] != owned["app_id"]
        or current["lifecycle"]["version"] != owned["version"]
        or current["description"] != session.config.model.remote.app
    ):
        raise ValueError(
            "Deployment identity/version changed; refusing to act on unrelated deployment"
        )
    return current


def stop_owned(session, driver):
    current = owned_app(session, driver)
    if current["lifecycle"]["state"] != "stopped":
        driver.stop(current["app_id"])
    final = owned_app(session, driver)
    if final["lifecycle"]["state"] != "stopped":
        raise RuntimeError("Stop not confirmed; inspect Modal manually")
    return {"app_id": final["app_id"], "state": "stopped"}


def execute(action, config, workspace, confirmation, driver, progress=lambda text: None):
    with ActionLock(workspace, config.model.remote.environment, config.model.remote.app):
        return _execute(action, config, workspace, confirmation, driver, progress)


def _execute(action, config, workspace, confirmation, driver, progress):
    session = Session(config)
    if action == "stop":
        if (
            confirmation.get("action") != "stop"
            or not session.owned()
            or session.owned()["workspace"] != workspace
        ):
            raise ValueError("Stop confirmation must name the owned workspace/action")
        if (
            confirmation.get("confirmed") is not True
            or confirmation.get("config_sha256") != config.config_sha256
        ):
            raise ValueError("Explicit owned-deployment stop confirmation required")
        return {"state": "Stopped", "cleanup": stop_owned(session, driver)}
    before = authorize(config, workspace, confirmation, driver, action)
    if action == "deploy":
        if not before["local"].get("deployment_entry_available", False):
            raise ValueError("Deploy requires a Raven source checkout with providers/modal/app.py")
        if before["remote"]["active_apps"]:
            raise ValueError(
                "Target app is already active; never overwrite an unrelated deployment"
            )
        session.create()  # Same experiment identity cannot start another workflow, even after restart.
        session.claim("deploy")
        progress("Deploying reviewed worker; no inference is submitted by deployment")
        try:
            driver.deploy()
            app = driver.app(config.model.remote.app)
            if (
                app["description"] != config.model.remote.app
                or app["lifecycle"]["state"] != "deployed"
                or app["functions"]["PointPillarsWorker.*"]["summary"]["gpu_config"]
                != [{"count": 1, "gpu_type": "T4"}]
            ):
                raise ValueError("Deployment identity/resource verification failed")
            session.record(
                "deployment.json",
                {
                    "app_id": app["app_id"],
                    "version": app["lifecycle"]["version"],
                    "workspace": workspace,
                },
            )
            return {
                "state": "Deployed",
                "deployment": session.owned(),
                "session": str(session.path),
            }
        except Exception as exc:  # noqa: BLE001 -- No guessed ownership after a failed deployment.
            result = {
                "state": "Uncertain",
                "error": type(exc).__name__,
                "message": "Deployment may exist; no ownership assumed, no retry or guessed stop",
            }
            session.record("deployment-outcome.json", result)
            return result
    if action != "run":
        raise ValueError("Unsupported cloud action")
    current = owned_app(session, driver)
    if session.owned()["workspace"] != workspace or current["lifecycle"]["state"] != "deployed":
        raise ValueError("Owned deployment is not ready in the reviewed workspace")
    target = driver.app(config.model.remote.app)
    if (
        target["app_id"] != current["app_id"]
        or target["lifecycle"]["version"] != current["lifecycle"]["version"]
    ):
        raise ValueError("Deployment name now resolves to another workflow; refusing submission")
    if config.run_directory.exists():
        raise FileExistsError("Run directory exists; choose a new experiment identity, never retry")
    from raven.studio.experiments import load_config

    if load_config(session.path / "experiment.json").config_sha256 != config.config_sha256:
        raise ValueError("Persisted session configuration differs from approved snapshot")
    session.claim("run")  # Persistent even on process death/uncertain outcome.
    result = {
        "state": "Uncertain",
        "message": "No completed run confirmed; no automatic resubmission",
    }
    progress("Running exactly the reviewed frame selection; no automatic retries")
    try:
        driver.infer(session.path / "experiment.json")
        from raven.studio.services import load_saved_run

        manifest = config.run_directory / f"{config.output.artifact_prefix}.manifest.json"
        saved = load_saved_run(manifest)
        if saved.run.config.config_sha256 != config.config_sha256:
            raise ValueError("Completed run identity differs from approved configuration")
        result = {
            "state": "Completed",
            "manifest": str(manifest),
            "frame_ids": list(config.frame_ids),
            "evidence_kind": saved.evidence_kind,
        }
    except CommandTimeout:
        result["message"] = "Local timeout: remote execution may have continued; do not retry"
    except Exception as exc:  # noqa: BLE001 -- Persist uncertainty; inspect genuine failure artifacts.
        manifest = config.run_directory / f"{config.output.artifact_prefix}.manifest.json"
        if manifest.is_file():
            from raven.evaluation.inputs import strict_json

            try:
                status = strict_json(manifest.read_bytes()).get("status")
                if status == "failed":
                    result["state"] = "Failed"
            except (OSError, ValueError):
                pass
        result["error"] = type(exc).__name__
    finally:
        progress("Checking and stopping only the deployment owned by this workflow")
        try:
            result["cleanup"] = stop_owned(session, driver)
        except Exception as exc:  # noqa: BLE001 -- Never guess an app ID or claim cleanup succeeded.
            result["cleanup"] = {"state": "unconfirmed", "error": type(exc).__name__}
        session.record("run-outcome.json", result)
    return result
