"""One background CLI controller; no cloud action until explicitly started."""

import json
import os
import sys
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QTimer, Signal

from raven.studio.experiments import sanitize


class CloudProcess(QObject):
    progress = Signal(str)
    finished = Signal(object)
    active_changed = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.finished.connect(self._end)
        self.process.errorOccurred.connect(self._error)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.process.kill)
        self.pending = ""
        self.result = None
        self.cancelled = False

    @property
    def active(self):
        return self.process.state() != QProcess.ProcessState.NotRunning

    def start(self, action, config_path, config, workspace, approval=None):
        if self.active:
            raise RuntimeError(
                "Another cloud workflow is already running; no concurrent submission"
            )
        self.pending, self.result, self.cancelled = "", None, False
        env = QProcessEnvironment.systemEnvironment()
        source = str(Path(__file__).resolve().parents[2])
        env.insert(
            "PYTHONPATH", os.pathsep.join(filter(None, [source, os.environ.get("PYTHONPATH", "")]))
        )
        env.insert("RAVEN_MODAL_TRUSTED_LOADING_SECRET", "0")
        env.insert("PYTHONDONTWRITEBYTECODE", "1")
        env.remove("RAVEN_MODAL_SMOKE_CONFIG")
        args = [
            "-m",
            "raven.studio.cloud_worker",
            action,
            str(config_path),
            "--sha256",
            config.config_sha256,
            "--workspace",
            workspace,
        ]
        if approval:
            args += ["--approval", str(approval)]
        self.process.setProgram(sys.executable)
        self.process.setArguments(args)
        self.process.setProcessEnvironment(env)  # Inherit existing gates; never manufacture opt-in.
        self.process.setWorkingDirectory(str(Path.home()))
        self.process.start()
        self.active_changed.emit(True)

    def _read(self):
        self.pending += bytes(self.process.readAllStandardOutput()).decode(errors="replace")
        lines = self.pending.split("\n")
        self.pending = lines.pop()
        for line in lines:
            if len(line) > 100000:
                continue
            try:
                item = json.loads(line)
                if item.get("event") == "progress":
                    self.progress.emit(sanitize(item["message"]))
                elif item.get("event") == "result":
                    self.result = item["result"]
            except (ValueError, KeyError, TypeError):
                pass  # External output never becomes trusted state or unfiltered UI text.
        self.pending = self.pending[-100000:]

    def _error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.active_changed.emit(False)
            self.finished.emit({"state": "Failed", "message": "Background process could not start"})

    def _end(self, code, status):
        self.timer.stop()
        self._read()
        result = self.result or {
            "state": "Uncertain",
            "message": "Local process ended without a confirmed outcome; do not retry. Inspect session evidence and remote account.",
        }
        if self.cancelled:
            result = dict(
                result,
                state="Uncertain",
                message="Local wait cancelled. Remote termination is not proved; inspect owned deployment and evidence.",
            )
        self.active_changed.emit(False)
        self.finished.emit(result)

    def cancel_wait(self):
        if self.active:
            self.cancelled = True
            self.process.terminate()
            self.timer.start(10000)
