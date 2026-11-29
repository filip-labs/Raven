"""Offscreen synthetic UI/process tests: never start the Modal SDK or remote operations."""

import json
import sys

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QMessageBox
from test_modal_m5_integration import execute as synthetic_run
from test_modal_m5_integration import remote as remote  # noqa: PLC0414
from test_remote_inference import config as config  # noqa: PLC0414
from test_studio_qt import app as app  # noqa: PLC0414
from test_studio_qt import wait
from test_studio_qt import window as window  # noqa: PLC0414

from raven.experiments.config import save_experiment_config
from raven.studio.cloud_process import CloudProcess
from raven.studio.experiments import Session
from raven.studio.main_window import MainWindow


class FakeWorker(QObject):
    progress = Signal(str)
    finished = Signal(object)
    active_changed = Signal(bool)

    def __init__(self, parent):
        super().__init__(parent)
        self.active = False
        self.calls = []

    def start(self, *args):
        assert not self.active
        self.calls.append(args)
        self.active = True
        self.active_changed.emit(True)

    def complete(self, value):
        self.active = False
        self.active_changed.emit(False)
        self.finished.emit(value)


def configured(window, config, tmp_path):
    page = window.experiments
    fake = FakeWorker(page)
    page.worker = fake
    fake.progress.connect(page._progress)
    fake.finished.connect(page._finished)
    fake.active_changed.connect(lambda active: page.refresh())
    path = tmp_path / "experiment.json"
    save_experiment_config(path, config)
    page.load(path)
    page.workspace.setText("test-workspace")
    return page, fake


def approve(page, monkeypatch):
    monkeypatch.setenv("RAVEN_ALLOW_MODAL_GPU", "1")
    monkeypatch.setenv("RAVEN_MODAL_ASSET_RIGHTS_CONFIRMED", "1")
    for box in (page.scope_rights, page.scope_billing, page.scope_calls):
        box.setChecked(True)
    page.checked = {
        "local": {
            "inputs_valid": True,
            "execution_dependencies_valid": True,
            "deployment_entry_available": True,
            "sdk_supported": True,
        },
        "remote": {"active_apps": []},
    }
    page.refresh()


def test_startup_four_pages_no_implicit_cloud_or_environment_mutation(app, monkeypatch):
    from unittest.mock import Mock

    from raven.studio.modal_service import ModalCLI

    forbidden = Mock(side_effect=AssertionError("implicit cloud operation"))
    for name in ("status", "deploy", "infer", "stop"):
        monkeypatch.setattr(ModalCLI, name, forbidden)
    monkeypatch.setenv("RAVEN_ALLOW_MODAL_GPU", "0")
    monkeypatch.setenv("RAVEN_MODAL_ASSET_RIGHTS_CONFIRMED", "0")
    w = MainWindow()
    assert w.pages.count() == 4
    assert not w.experiments.worker.active
    assert not w.experiments.deploy_button.isEnabled()
    assert not w.experiments.scope_rights.isChecked()
    forbidden.assert_not_called()
    w.close()


def test_load_and_check_are_separate_and_gate_off_cannot_deploy(
    window, config, tmp_path, monkeypatch
):
    page, worker = configured(window, config, tmp_path)
    monkeypatch.setenv("RAVEN_ALLOW_MODAL_GPU", "0")
    monkeypatch.setenv("RAVEN_MODAL_ASSET_RIGHTS_CONFIRMED", "0")
    assert not worker.calls and page.check_button.isEnabled()
    assert "000001" in page.summary.text() and "T4" in page.summary.text()
    page.check()
    page.check()  # Duplicate click cannot launch another process.
    assert len(worker.calls) == 1 and worker.calls[0][0] == "check"
    worker.complete(
        {
            "state": "Blocked",
            "readiness": {"error": "Missing credentials", "local": {"inputs_valid": True}},
            "log": "token=hidden",
        }
    )
    assert page.state == "Blocked" and "hidden" not in page.log.toPlainText()
    assert not page.deploy_button.isEnabled()


def test_billable_confirmation_defaults_no_and_matches_exact_scope(
    window, config, tmp_path, monkeypatch
):
    page, worker = configured(window, config, tmp_path)
    approve(page, monkeypatch)
    captured = []

    def no(*args):
        captured.append(args)
        return QMessageBox.StandardButton.No

    monkeypatch.setattr(QMessageBox, "question", no)
    page.action("deploy")
    assert not worker.calls
    assert captured[0][-1] == QMessageBox.StandardButton.No
    assert config.config_sha256 in captured[0][2] and "Frames (1): 000001" in captured[0][2]
    assert "test-workspace" in captured[0][2] and "charges" in captured[0][2]


def test_deploy_running_uncertain_state_duplicate_guards_and_close_warning(
    window, config, tmp_path, monkeypatch
):
    page, worker = configured(window, config, tmp_path)
    approve(page, monkeypatch)
    monkeypatch.setattr(page, "confirm", lambda action: True)
    page.action("deploy")
    page.action("deploy")
    assert page.state == "Deploying" and len(worker.calls) == 1
    approval = json.loads(worker.calls[0][-1].read_text())
    assert approval["action"] == "deploy" and approval["rights_reviewed"]
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: QMessageBox.StandardButton.Ok)
    assert not page.may_close()
    s = Session(config).create()
    s.claim("deploy")
    s.record("deployment.json", {"app_id": "ap-owned", "version": 1, "workspace": "test-workspace"})
    worker.complete({"state": "Deployed"})
    assert page.run_button.isEnabled()
    page.action("run")
    page.action("run")
    assert page.state == "Running" and len(worker.calls) == 2
    s.claim("run")
    worker.complete({"state": "Uncertain", "cleanup": {"state": "unconfirmed"}})
    assert not page.run_button.isEnabled() and "Cleanup unconfirmed" in page.status.text()
    assert page.stop_button.isEnabled() and page.may_close()


def test_success_opens_real_synthetic_saved_results_and_verifies_offline(
    window, remote, tmp_path, monkeypatch, app
):
    config, _ = remote
    manifest = synthetic_run(config)
    page, worker = configured(window, config, tmp_path)
    worker.complete(
        {"state": "Completed", "manifest": str(manifest), "cleanup": {"state": "stopped"}}
    )
    assert page.open_button.isEnabled() and page.verify_button.isEnabled()
    page.open_button.click()
    wait(app, lambda: window.task is None)
    assert window.saved is not None and window.result_status.text() == "Synthetic evidence"
    page.verify_button.click()
    wait(app, lambda: window.task is None)
    assert "checks_passed" in page.log.toPlainText()


def test_workspace_change_resets_all_acknowledgments(window, config, tmp_path, monkeypatch):
    page, _ = configured(window, config, tmp_path)
    approve(page, monkeypatch)
    page.workspace.setText("another-workspace")
    assert page.checked is None
    assert not any(b.isChecked() for b in (page.scope_rights, page.scope_billing, page.scope_calls))
    assert not page.deploy_button.isEnabled()


def test_malformed_session_is_an_error_state_not_a_crash(window, config, tmp_path):
    page, _ = configured(window, config, tmp_path)
    s = Session(config).create()
    (s.path / "deployment.json").write_text('{"app_id":"--unsafe"}')
    page.refresh()
    assert page.state == "Failed" and not page.stop_button.isEnabled()


def test_real_local_process_events_failure_cancel_and_duplicate_prevention(app, config, tmp_path):
    p = CloudProcess()
    observed = []
    progress = []
    p.finished.connect(observed.append)
    p.progress.connect(progress.append)
    p.process.setProgram(sys.executable)
    p.process.setArguments(
        [
            "-c",
            'import json,time; print(json.dumps({"event":"progress","message":"local test"}),flush=True); time.sleep(.1); print(json.dumps({"event":"result","result":{"state":"Completed"}}))',
        ]
    )
    p.process.start()
    with pytest.raises(RuntimeError, match="concurrent"):
        p.start("run", tmp_path / "none.json", config, "test-workspace")
    wait(app, lambda: bool(observed))
    assert observed[-1]["state"] == "Completed" and progress == ["local test"]
    p.result = None
    p.process.setArguments(["-c", "import time;time.sleep(30)"])
    p.process.start()
    wait(app, lambda: p.active)
    p.cancel_wait()
    wait(app, lambda: len(observed) == 2)
    assert observed[-1]["state"] == "Uncertain" and "not proved" in observed[-1]["message"]
    p.process.setProgram("/no/such/program")
    p.process.start()
    wait(app, lambda: len(observed) == 3)
    assert observed[-1]["state"] == "Failed"


def test_experiments_configuration_fits_supported_small_window(window, config, tmp_path, app):
    page, _ = configured(window, config, tmp_path)
    window.resize(880, 640)
    window.navigate(3)
    app.processEvents()
    assert window.pages.currentWidget().horizontalScrollBar().maximum() == 0
    assert page.summary.text() and not page.worker.active


def test_dependency_error_reason_is_visible_separately_from_valid_inputs(window, config, tmp_path):
    page, worker = configured(window, config, tmp_path)
    worker.complete(
        {
            "state": "Blocked",
            "readiness": {
                "local": {
                    "inputs_valid": True,
                    "execution_dependencies_valid": False,
                    "failures": [{"message": "Statistical preprocessing requires optional SciPy"}],
                },
                "remote": None,
            },
        }
    )
    assert page.state == "Blocked"
    assert "optional SciPy" in page.readiness.text()
    assert not page.deploy_button.isEnabled()
