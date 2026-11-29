"""Synthetic offline Studio orchestration tests. All cloud operations are fake."""

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from test_modal_m5_integration import remote as remote  # noqa: PLC0414
from test_remote_inference import config as config  # noqa: PLC0414

from raven.experiments.config import save_experiment_config
from raven.experiments.runner import run_experiment
from raven.studio.experiments import (
    ActionLock,
    Session,
    load_config,
    sanitize,
    selected_frame_config,
)
from raven.studio.modal_service import CommandFailure, CommandTimeout, ModalCLI, execute, readiness


class FakeDriver:
    def __init__(self, config):
        self.config = config
        self.calls = []
        self.active = False
        self.version = 1
        self.target = "ap-owned"
        self.fail = None

    def account(self, workspace):
        assert workspace == "test-workspace"

    def status(self, workspace):
        self.account(workspace)
        return {
            "active_apps": [{"app_id": "ap-owned"}] if self.active else [],
            "workspace": workspace,
            "environment": "main",
            "deployment": "deployed" if self.active else "stopped_or_absent",
        }

    def app(self, identifier):
        return {
            "app_id": self.target if identifier == "raven-pointpillars" else identifier,
            "description": "raven-pointpillars",
            "lifecycle": {
                "state": "deployed" if self.active else "stopped",
                "version": self.version,
            },
            "functions": {
                "PointPillarsWorker.*": {
                    "summary": {"gpu_config": [{"count": 1, "gpu_type": "T4"}]}
                }
            },
        }

    def deploy(self):
        self.calls.append("deploy")
        if self.fail:
            raise self.fail
        self.active = True

    def infer(self, path):
        self.calls.append("run")
        if self.fail:
            raise self.fail
        assert run_experiment(path).status == "success"

    def stop(self, app_id):
        self.calls.append(("stop", app_id))
        self.active = False


def approval(config, action="deploy"):
    return {
        "action": action,
        "confirmed": True,
        "rights_reviewed": True,
        "billing_reviewed": True,
        "prior_calls_terminal": True,
        "workspace": "test-workspace",
        "config_sha256": config.config_sha256,
    }


@pytest.fixture
def controlled(remote, monkeypatch, tmp_path):
    import raven.studio.modal_service as service

    config, transport = remote
    monkeypatch.setenv("RAVEN_ALLOW_MODAL_GPU", "1")
    monkeypatch.setenv("RAVEN_MODAL_ASSET_RIGHTS_CONFIRMED", "1")
    monkeypatch.setattr(
        service,
        "local_readiness",
        lambda c: {
            "inputs_valid": True,
            "execution_dependencies_valid": True,
            "deployment_entry_available": True,
            "sdk_supported": True,
        },
    )
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path))
    return config, FakeDriver(config), transport


def test_config_reuses_schema_and_one_selected_frame(config, tmp_path):
    generated = selected_frame_config(
        config.dataset, "000001", [], "one-selected", tmp_path / "out"
    )
    assert generated.frame_ids == ("000001",) and generated.model.remote.max_frames == 1
    assert generated.preprocessing == () and generated.schema_version == 2
    p = tmp_path / "experiment.json"
    save_experiment_config(p, generated)
    assert load_config(p) == generated
    with pytest.raises(ValueError, match="canonical"):
        selected_frame_config(config.dataset, "000000", [], "bad", tmp_path / "out")
    with pytest.raises(ValueError):
        selected_frame_config(config.dataset, "000001", [], "../../bad", tmp_path / "out")
    with pytest.raises(ValueError):
        selected_frame_config(config.dataset, "000001", [], "unsafe", config.dataset.root)


def test_config_rejects_wrong_source_and_unreviewed_target(config, tmp_path):
    path = tmp_path / "bad.json"
    d = config.to_dict()
    d["model"]["remote"]["app"] = "other-app"
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="reviewed"):
        load_config(path)


@pytest.mark.parametrize("gate", ["RAVEN_ALLOW_MODAL_GPU", "RAVEN_MODAL_ASSET_RIGHTS_CONFIRMED"])
def test_gui_confirmation_cannot_bypass_environment_gates(controlled, monkeypatch, gate):
    config, driver, _ = controlled
    monkeypatch.setenv(gate, "0")
    with pytest.raises(RuntimeError, match="blocked"):
        execute("deploy", config, "test-workspace", approval(config), driver)
    assert driver.calls == [] and not Session(config).path.exists()


@pytest.mark.parametrize(
    "key",
    [
        "confirmed",
        "rights_reviewed",
        "billing_reviewed",
        "prior_calls_terminal",
        "config_sha256",
        "workspace",
        "action",
    ],
)
def test_each_scope_confirmation_required(controlled, key):
    config, driver, _ = controlled
    a = approval(config)
    a[key] = False
    with pytest.raises(ValueError, match="confirmation"):
        execute("deploy", config, "test-workspace", a, driver)
    assert not driver.calls


def test_deploy_run_persist_verify_and_cleanup_synthetic_evidence_once(controlled):
    config, driver, transport = controlled
    deployed = execute("deploy", config, "test-workspace", approval(config), driver)
    assert deployed["state"] == "Deployed" and driver.calls == ["deploy"]
    with pytest.raises(ValueError, match="active"):
        execute("deploy", config, "test-workspace", approval(config), driver)
    result = execute("run", config, "test-workspace", approval(config, "run"), driver)
    assert result["state"] == "Completed" and result["evidence_kind"] == "synthetic_test"
    assert result["cleanup"] == {"app_id": "ap-owned", "state": "stopped"}
    assert len(transport.requests) == 1
    from raven.reproducibility.verify import verify_results

    assert (
        verify_results(result["manifest"], check_inputs=True, replay_preprocessing=True).status
        == "checks_passed"
    )
    with pytest.raises((FileExistsError, ValueError)):
        execute("run", config, "test-workspace", approval(config, "run"), driver)
    assert driver.calls == ["deploy", "run", ("stop", "ap-owned")]
    assert Session(config).path.joinpath("run.claim.json").is_file()


@pytest.mark.parametrize(
    "failure", [CommandTimeout("timeout"), CommandFailure("failure"), InterruptedError("cancelled")]
)
def test_uncertain_outcomes_never_resubmit_and_stop_owned(controlled, failure):
    config, driver, _ = controlled
    execute("deploy", config, "test-workspace", approval(config), driver)
    driver.fail = failure
    result = execute("run", config, "test-workspace", approval(config, "run"), driver)
    assert result["state"] == "Uncertain" and result["cleanup"]["state"] == "stopped"
    driver.fail = None
    with pytest.raises((FileExistsError, ValueError)):
        execute("run", config, "test-workspace", approval(config, "run"), driver)
    assert driver.calls.count("run") == 1


def test_failed_manifest_is_failed_not_fake_completed(controlled):
    config, driver, _ = controlled
    execute("deploy", config, "test-workspace", approval(config), driver)

    def fail(path):
        config.run_directory.mkdir(parents=True)
        (config.run_directory / "modal.manifest.json").write_text('{"status":"failed"}')
        raise CommandFailure("failed")

    driver.infer = fail
    assert (
        execute("run", config, "test-workspace", approval(config, "run"), driver)["state"]
        == "Failed"
    )


def test_deployment_failure_preserves_no_retry_claim_and_never_guesses_stop(controlled):
    config, driver, _ = controlled
    driver.fail = CommandFailure("deployment failed")
    result = execute("deploy", config, "test-workspace", approval(config), driver)
    assert result["state"] == "Uncertain" and Session(config).owned() is None
    with pytest.raises(FileExistsError):
        execute("deploy", config, "test-workspace", approval(config), driver)
    assert driver.calls == ["deploy"]


def test_changed_owned_version_or_name_target_cannot_run_or_stop(controlled):
    config, driver, _ = controlled
    execute("deploy", config, "test-workspace", approval(config), driver)
    driver.version = 2
    with pytest.raises(ValueError, match="identity/version"):
        execute("run", config, "test-workspace", approval(config, "run"), driver)
    with pytest.raises(ValueError, match="identity/version"):
        execute("stop", config, "test-workspace", approval(config, "stop"), driver)
    driver.version = 1
    driver.target = "ap-other"
    with pytest.raises(ValueError, match="another workflow"):
        execute("run", config, "test-workspace", approval(config, "run"), driver)
    assert driver.calls == ["deploy"]


def test_config_snapshot_tampering_prevents_submission(controlled):
    config, driver, _ = controlled
    execute("deploy", config, "test-workspace", approval(config), driver)
    p = Session(config).path / "experiment.json"
    d = json.loads(p.read_text())
    d["frames"] = {"ids": ["000002"]}
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="snapshot"):
        execute("run", config, "test-workspace", approval(config, "run"), driver)
    assert "run" not in driver.calls


def test_readiness_missing_sdk_or_credentials_is_clear_and_no_mutation(config, monkeypatch):
    import raven.studio.modal_service as service

    driver = Mock()
    monkeypatch.setattr(
        service, "local_readiness", lambda c: {"sdk_supported": False, "inputs_valid": True}
    )
    assert "Install" in readiness(config, "test-workspace", driver)["error"]
    driver.status.assert_not_called()
    monkeypatch.setattr(
        service, "local_readiness", lambda c: {"sdk_supported": True, "inputs_valid": True}
    )
    driver.status.side_effect = PermissionError("secret=do-not-leak")
    result = readiness(config, "test-workspace", driver)
    assert "PermissionError" in result["error"] and "do-not-leak" not in str(result)


def test_metadata_profile_volume_and_unsafe_environment_auth(config, monkeypatch):
    driver = ModalCLI(config)
    driver.metadata = Mock(side_effect=[[{"active": True, "workspace": "wrong"}]])
    with pytest.raises(CommandFailure, match="workspace"):
        driver.status("test-workspace")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "do-not-leak")
    with pytest.raises(CommandFailure, match="Environment-based"):
        driver.status("test-workspace")


def test_global_host_lock_prevents_second_window_and_recovers_after_release(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path))
    with ActionLock("w", "main", "app"):
        with pytest.raises(RuntimeError, match="concurrent"), ActionLock("w", "main", "app"):
            pass
        with ActionLock("other", "main", "app"):
            pass
    with ActionLock("w", "main", "app"):
        pass


def test_sanitized_logs_drop_credentials_and_keep_useful_bounded_lines():
    raw = '\x1b[31mStarting\x1b[0m\nMODAL_TOKEN_SECRET=abc123\nAuthorization: Bearer abc\n{"token":"hidden"}\nas-abcDEF\nDone'
    result = sanitize(raw)
    assert "Starting" in result and "Done" in result
    assert all(s not in result for s in ("abc123", "Bearer", "hidden", "as-abcDEF", "\x1b"))
    assert len(sanitize("x" * 100000)) <= 24000


def test_fixed_command_arrays_cannot_inject_shell_and_force_trust_off(config, monkeypatch):
    driver = ModalCLI(config)
    driver.execute = Mock(return_value="")
    driver.deploy()
    driver.infer(Path("/tmp/config with spaces;$(nope).json"))
    driver.stop("ap-owned")
    commands = [call.args[0] for call in driver.execute.call_args_list]
    assert commands[1][-1] == "/tmp/config with spaces;$(nope).json"
    assert commands[2][-1] == "--yes"
    assert driver.env["RAVEN_MODAL_TRUSTED_LOADING_SECRET"] == "0"
    assert all(isinstance(c, list) for c in commands)


def test_importing_studio_experiment_services_has_no_sdk_qt_or_network(tmp_path):
    script = """
import sys
class Block:
 def find_spec(self, fullname, path=None, target=None):
  if fullname.split('.')[0] in {'modal','PySide6','torch','open3d','pcdet'}:
   raise AssertionError(fullname)
sys.meta_path.insert(0,Block())
import raven.studio.experiments, raven.studio.modal_service, raven.studio.cloud_worker
"""
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_missing_execution_dependency_cannot_pass_as_cloud_opt_in_only(config, monkeypatch):
    from types import SimpleNamespace

    import raven.studio.experiments as module
    from raven.experiments.runner import RunFailure

    identity = SimpleNamespace(bytes=32)
    frames = (SimpleNamespace(files=(("scan", identity),)),)
    monkeypatch.setattr(
        module,
        "preflight_experiment",
        lambda c: SimpleNamespace(
            status="blocked",
            frames=frames,
            failures=(
                RunFailure(
                    "unsupported_environment", "statistical preprocessing requires optional SciPy"
                ),
            ),
        ),
    )
    result = module.local_readiness(config)
    assert result["inputs_valid"] and not result["execution_dependencies_valid"]


def test_reopened_session_retains_uncertainty_and_rejects_malformed_ownership(config):
    session = Session(config).create()
    session.claim("deploy")
    assert session.history()["state"] == "Uncertain"
    session.record(
        "deployment.json", {"app_id": "ap-owned", "version": 1, "workspace": "test-workspace"}
    )
    session.claim("run")
    assert Session(config).history()["state"] == "Uncertain"
    (session.path / "deployment.json").write_text(
        '{"app_id":"--wrong","version":1,"workspace":"w"}'
    )
    with pytest.raises(ValueError, match="Malformed"):
        Session(config).owned()


def test_cleanup_failure_is_explicit_and_never_overwrites_other_app(controlled):
    config, driver, _ = controlled
    execute("deploy", config, "test-workspace", approval(config), driver)
    driver.fail = CommandTimeout("timeout")
    driver.stop = Mock(side_effect=PermissionError("no permission"))
    result = execute("run", config, "test-workspace", approval(config, "run"), driver)
    assert result["state"] == "Uncertain" and result["cleanup"]["state"] == "unconfirmed"
    driver.stop.assert_called_once_with("ap-owned")


def test_stop_owned_remains_available_with_gpu_gates_off(controlled, monkeypatch):
    config, driver, _ = controlled
    execute("deploy", config, "test-workspace", approval(config), driver)
    monkeypatch.setenv("RAVEN_ALLOW_MODAL_GPU", "0")
    monkeypatch.setenv("RAVEN_MODAL_ASSET_RIGHTS_CONFIRMED", "0")
    result = execute("stop", config, "test-workspace", approval(config, "stop"), driver)
    assert result["state"] == "Stopped" and driver.calls[-1] == ("stop", "ap-owned")


def test_real_local_command_timeout_and_log_redaction_without_modal(config):
    logs = []
    driver = ModalCLI(config, logs.append)
    driver.execute(["-c", "print('MODAL_TOKEN_SECRET=do-not-persist');print('useful')"], timeout=5)
    assert "do-not-persist" not in "".join(logs) and "useful" in "".join(logs)
    with pytest.raises(CommandTimeout, match="uncertain"):
        driver.execute(["-c", "import time;time.sleep(30)"], timeout=0.05)
    assert driver.process.poll() is not None


def test_wheel_without_deployment_entry_is_blocked_before_claim_or_cloud(controlled, monkeypatch):
    import raven.studio.modal_service as service

    config, driver, _ = controlled
    monkeypatch.setattr(
        service,
        "local_readiness",
        lambda c: {
            "sdk_supported": True,
            "inputs_valid": True,
            "execution_dependencies_valid": True,
            "deployment_entry_available": False,
        },
    )
    with pytest.raises(ValueError, match="source checkout"):
        execute("deploy", config, "test-workspace", approval(config), driver)
    assert not driver.calls and not Session(config).path.exists()


def test_child_check_marks_missing_runtime_dependency_blocked(
    config, tmp_path, monkeypatch, capsys
):
    from raven.studio import cloud_worker

    path = tmp_path / "check.json"
    save_experiment_config(path, config)
    monkeypatch.setattr(cloud_worker.signal, "signal", Mock())
    monkeypatch.setattr(
        cloud_worker,
        "readiness",
        lambda *args: {
            "local": {"inputs_valid": True, "execution_dependencies_valid": False},
            "remote": None,
        },
    )
    result = cloud_worker.main(
        ["check", str(path), "--sha256", config.config_sha256, "--workspace", "test-workspace"]
    )
    assert result == 1
    final = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert final["result"]["state"] == "Blocked"
