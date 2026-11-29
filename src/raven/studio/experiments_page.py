"""Explicit review/confirmation surface; all remote work stays in a child process."""

import json
import tempfile
import uuid
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from raven.experiments.artifacts import write_json_exclusive
from raven.studio.cloud_process import CloudProcess
from raven.studio.experiments import Session, gates, load_config, sanitize


def text_label(text, name="muted"):
    from PySide6.QtCore import Qt

    value = QLabel(text)
    value.setObjectName(name)
    value.setWordWrap(True)
    value.setTextFormat(Qt.TextFormat.PlainText)
    return value


class ExperimentsPage(QWidget):
    open_results = Signal(str)
    verify_results = Signal(str)

    def __init__(self, prepare_selected, parent=None):
        super().__init__(parent)
        self.prepare_selected = prepare_selected
        self.config = None
        self.path = None
        self.manifest = None
        self.checked = None
        self.state = "Not configured"
        self.temporary = tempfile.TemporaryDirectory(prefix="raven-studio-approvals-")
        self.worker = CloudProcess(self)
        self.worker.progress.connect(self._progress)
        self.worker.finished.connect(self._finished)
        self.worker.active_changed.connect(lambda active: self.refresh())
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 12)
        layout.setSpacing(14)
        layout.addWidget(text_label("Review an experiment", "title"))
        layout.addWidget(
            text_label(
                "Explicit, bounded cloud actions. No cloud call occurs on startup or config load."
            )
        )
        line = QHBoxLayout()
        self.load_button = self._button("Load Experiment JSON", self.choose)
        self.prepare_button = self._button("Prepare Selected Frame", prepare_selected)
        line.addWidget(self.load_button)
        line.addWidget(self.prepare_button)
        line.addStretch()
        layout.addLayout(line)
        self.summary = text_label(
            "Load a schema-v2 Modal experiment, or prepare one selected Dataset frame."
        )
        layout.addWidget(self.summary)
        self.workspace = QLineEdit()
        self.workspace.setPlaceholderText("Exact authenticated Modal workspace (required)")
        self.workspace.setAccessibleName("Modal workspace")
        self.workspace.textChanged.connect(self._invalidate)
        layout.addWidget(self.workspace)
        self.scope_rights = QCheckBox("I reviewed dataset/checkpoint rights for this cloud scope")
        self.scope_billing = QCheckBox("I reviewed current credits, budget and spend limits")
        self.scope_calls = QCheckBox("I checked earlier calls are terminal; no duplicate request")
        for check in (self.scope_rights, self.scope_billing, self.scope_calls):
            check.toggled.connect(lambda value: self.refresh())
            layout.addWidget(check)
        layout.addWidget(
            text_label(
                "Environment gates must already be enabled by the operator. This screen never sets them to 1. No checkpoint upload or limit changes."
            )
        )
        self.readiness = text_label("Read-only preflight has not run.")
        layout.addWidget(self.readiness)
        self.status = text_label(self.state, "section_title")
        layout.addWidget(self.status)
        actions = QGridLayout()
        actions.setColumnStretch(2, 1)
        self.check_button = self._button("Check Readiness", self.check)
        self.deploy_button = self._button("Deploy Modal Worker", lambda: self.action("deploy"))
        self.run_button = self._button("Run Inference on Modal", lambda: self.action("run"))
        self.stop_button = self._button("Stop Owned Deployment", lambda: self.action("stop"))
        for i, b in enumerate(
            (self.check_button, self.deploy_button, self.run_button, self.stop_button)
        ):
            actions.addWidget(b, i // 2, i % 2)
        layout.addLayout(actions)
        results = QHBoxLayout()
        self.cancel_button = self._button("Cancel Local Wait", self.cancel)
        self.open_button = self._button(
            "Open Results", lambda: self.open_results.emit(str(self.manifest))
        )
        self.verify_button = self._button(
            "Verify Results", lambda: self.verify_results.emit(str(self.manifest))
        )
        for b in (self.cancel_button, self.open_button, self.verify_button):
            results.addWidget(b)
        results.addStretch()
        layout.addLayout(results)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(180)
        self.log.setPlaceholderText(
            "Sanitized operation details. No fabricated progress percentages."
        )
        layout.addWidget(self.log)
        layout.addStretch()
        self.refresh()

    def _button(self, text, callback):
        b = QPushButton(text)
        b.setObjectName("experiment_" + text.lower().replace(" ", "_"))
        b.setProperty("tone", "secondary")
        b.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        b.clicked.connect(callback)
        return b

    def choose(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load schema-v2 Modal experiment", filter="JSON (*.json)"
        )
        if path:
            self.load(path)

    def load(self, path):
        if self.worker.active:
            return
        try:
            config = load_config(path)
            self.config, self.path = config, Path(path).resolve()
            self.manifest = None
            self.checked = None
            for check in (self.scope_rights, self.scope_billing, self.scope_calls):
                check.setChecked(False)
            self.summary.setText(
                f"{config.name} / {config.experiment_id}\n"
                f"Dataset: {config.dataset.root} · {config.dataset.split}\n"
                f"Frames ({len(config.frame_ids)}): {', '.join(config.frame_ids)}\n"
                f"PointPillars / Modal · T4 · environment {config.model.remote.environment}\n"
                f"Preprocessing: {json.dumps(config.to_dict()['preprocessing'])}\n"
                f"Output: {config.run_directory}\n"
                f"Config SHA256: {config.config_sha256}\n"
                f"Scope: one run, at most {config.model.remote.max_frames} frames, result wait {config.model.remote.timeout_seconds}s; no automatic retry."
            )
            previous = Session(config).history()
            if previous:
                self.set_state(previous["state"], previous.get("message", ""))
                if previous.get("manifest"):
                    self.manifest = Path(previous["manifest"])
            else:
                self.set_state("Not checked")
        except Exception as exc:  # noqa: BLE001 -- Local validation boundary only.
            self.config = self.path = self.manifest = None
            self.summary.setText(sanitize(str(exc)))
            self.set_state("Failed")
        self.refresh()

    def _invalidate(self):
        self.checked = None
        for check in (self.scope_rights, self.scope_billing, self.scope_calls):
            check.setChecked(False)
        self.refresh()

    def refresh(self):
        busy = self.worker.active
        configured = self.config is not None
        self.workspace.setEnabled(not busy)
        self.load_button.setEnabled(not busy)
        self.prepare_button.setEnabled(not busy)
        for box in (self.scope_rights, self.scope_billing, self.scope_calls):
            box.setEnabled(not busy)
        acknowledged = all(
            b.isChecked() for b in (self.scope_rights, self.scope_billing, self.scope_calls)
        )
        allowed = configured and not busy and acknowledged and all(gates().values())
        ready = (
            self.checked is not None
            and not self.checked.get("error")
            and self.checked["local"]["inputs_valid"]
            and self.checked["local"].get("execution_dependencies_valid", False)
        )
        try:
            session = Session(self.config) if configured else None
            owned = session.owned() if session else None
        except (OSError, ValueError, TypeError, KeyError):
            session, owned, configured, allowed = None, None, False, False
            self.set_state("Failed", "Invalid session evidence; inspect it manually, do not retry")
        self.check_button.setEnabled(
            configured and not busy and bool(self.workspace.text().strip())
        )
        self.deploy_button.setEnabled(
            allowed
            and ready
            and self.checked["local"].get("deployment_entry_available", False)
            and not session.path.exists()
            and not self.checked["remote"]["active_apps"]
        )
        self.run_button.setEnabled(
            allowed
            and ready
            and owned is not None
            and not (session.path / "run.claim.json").exists()
            and not self.config.run_directory.exists()
        )
        self.stop_button.setEnabled(
            configured
            and not busy
            and owned is not None
            and self.workspace.text().strip() == owned["workspace"]
        )
        self.cancel_button.setEnabled(busy)
        self.open_button.setEnabled(not busy and self.manifest is not None)
        self.verify_button.setEnabled(not busy and self.manifest is not None)

    def set_state(self, state, message=""):
        self.state = state
        self.status.setText(state + (f" · {message}" if message else ""))

    def check(self):
        if not self.check_button.isEnabled() or self.worker.active:
            return
        self.checked = None
        self.set_state("Checking")
        self.worker.start("check", self.path, self.config, self.workspace.text().strip())

    def confirm(self, action):
        c = self.config
        message = (
            f"Workspace: {self.workspace.text().strip()} / {c.model.remote.environment}\n"
            f"Experiment: {c.experiment_id}\nFrames ({len(c.frame_ids)}): {', '.join(c.frame_ids)}\n"
            f"Config: {c.config_sha256}\nOutput: {c.run_directory}\n"
        )
        if action == "deploy":
            message += "Deploy the reviewed T4 worker once. Builds/startup may incur charges. No inference or checkpoint upload is part of deployment."
        elif action == "run":
            message += "Submit this exact run once. No automatic retry. Afterwards attempt to stop only this workflow's owned deployment, including on failure. Timeouts/credits are not strict billing guarantees."
        else:
            message += "Stop only the recorded owned App ID/version. Any running inputs in it will terminate."
        return (
            QMessageBox.question(
                self,
                f"Confirm {action}",
                message,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            == QMessageBox.StandardButton.Yes
        )

    def action(self, action):
        button = {"deploy": self.deploy_button, "run": self.run_button, "stop": self.stop_button}[
            action
        ]
        if not button.isEnabled() or self.worker.active or not self.confirm(action):
            return
        # Freeze the approved identity; child independently revalidates inputs, account and gates.
        approval = {
            "action": action,
            "confirmed": True,
            "rights_reviewed": self.scope_rights.isChecked(),
            "billing_reviewed": self.scope_billing.isChecked(),
            "prior_calls_terminal": self.scope_calls.isChecked(),
            "workspace": self.workspace.text().strip(),
            "config_sha256": self.config.config_sha256,
        }
        path = Path(self.temporary.name) / f"{uuid.uuid4().hex}.json"
        write_json_exclusive(path, approval)
        self.set_state({"deploy": "Deploying", "run": "Running", "stop": "Stopping"}[action])
        self.worker.start(action, self.path, self.config, self.workspace.text().strip(), path)

    def _progress(self, message):
        self.status.setText(f"{self.state} · {sanitize(message)}")

    def _finished(self, result):
        self.set_state(result["state"], result.get("message", ""))
        if "readiness" in result:
            self.checked = result["readiness"]
            local = self.checked["local"]
            remote = self.checked.get("remote") or {}
            self.readiness.setText(
                f"SDK: {local.get('sdk', 'Unavailable')} / supported: {local.get('sdk_supported', False)}\n"
                f"Selected inputs valid: {local['inputs_valid']} · execution dependencies: {local.get('execution_dependencies_valid', False)} · runner preflight: {local.get('runner_status', 'Unavailable')}\n"
                f"Workspace: {remote.get('workspace', 'Unconfirmed')} · environment: {remote.get('environment', self.config.model.remote.environment)}\n"
                f"Deployment: {remote.get('deployment', 'Unconfirmed')} · source entry: {local.get('deployment_entry_available', False)} · environment opt-ins: {all(gates().values())}\n"
                f"{self.checked.get('error', remote.get('account_limits', 'Review financial conditions before execution'))}"
            )
            if local.get("failures"):
                self.readiness.setText(
                    self.readiness.text()
                    + "\n"
                    + "\n".join(
                        sanitize(f.get("message", "Preflight failure")) for f in local["failures"]
                    )
                )
            try:
                previous = Session(self.config).history()
                if previous:
                    self.set_state(previous["state"], previous.get("message", ""))
            except (OSError, ValueError, TypeError):
                self.set_state("Failed", "Session evidence invalid; inspect manually")
        self.log.setPlainText(sanitize(result.get("log", "")))
        if result.get("cleanup", {}).get("state") == "unconfirmed":
            self.set_state(
                result["state"], "Cleanup unconfirmed; inspect owned deployment, never resubmit"
            )
        if result.get("cleanup"):
            self.log.appendPlainText("Owned-deployment cleanup: " + json.dumps(result["cleanup"]))
        if result.get("manifest"):
            self.manifest = Path(result["manifest"])
        self.refresh()

    def cancel(self):
        if (
            self.worker.active
            and QMessageBox.question(
                self,
                "Cancel local wait?",
                "Local termination does not prove remote execution has stopped. No resubmission will be allowed. Inspect durable session evidence and the owned deployment.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            == QMessageBox.StandardButton.Yes
        ):
            self.worker.cancel_wait()

    def may_close(self):
        if self.worker.active:
            QMessageBox.warning(
                self,
                "Cloud operation still active",
                "Keep Studio open until the operation/cleanup finishes. Cancel Local Wait is explicit and may leave an uncertain remote outcome; killing this app does not prove the remote request stopped.",
            )
            return False
        return True
