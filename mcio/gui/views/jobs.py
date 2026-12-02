"""Runs the worker process (``python -m mcio.gui.worker``) and reports its progress."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal

from .lifetime import end_with_gui

_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
# folder holding the mcio package, so the worker imports the same mcio as the GUI
PACKAGE_ROOT = Path(__file__).resolve().parents[3]


class WorkerJob(QObject):
    """One run of the worker.

    Signals
    -------
    stage(str), progress(int, int), log(str)
        Progress reported by the worker.
    finished(bool, str)
        Whether it succeeded, and the value of its ``@@DONE`` line (or the error).
    """

    stage = Signal(str)
    progress = Signal(int, int)
    log = Signal(str)
    finished = Signal(bool, str)

    def __init__(
        self, args: list[str], cwd: os.PathLike, parent: QObject | None = None
    ) -> None:
        super().__init__(parent)
        self.args = args
        self.process = QProcess(self)
        self.process.setWorkingDirectory(os.fspath(cwd))
        env = QProcessEnvironment.systemEnvironment()
        paths = [str(PACKAGE_ROOT)]
        if env.contains("PYTHONPATH"):
            paths.append(env.value("PYTHONPATH"))
        env.insert("PYTHONPATH", os.pathsep.join(paths))
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("NO_COLOR", "1")
        env.insert("TERM", "dumb")
        # the worker stops if the GUI goes away (see lifetime.py)
        env.insert("MCIO_GUI_PID", str(os.getpid()))
        self.process.setProcessEnvironment(env)
        self.process.started.connect(self._on_started)
        self.process.readyReadStandardOutput.connect(self._read_stdout)
        self.process.readyReadStandardError.connect(self._read_stderr)
        self.process.finished.connect(self._on_finished)
        self._done_value: str | None = None
        self._error: str | None = None
        self._stopped = False
        self._buffer = {"out": "", "err": ""}

    def start(self) -> None:
        self.log.emit("$ python -m mcio.gui.worker " + " ".join(self.args))
        self.process.start(sys.executable, ["-u", "-m", "mcio.gui.worker", *self.args])

    def _on_started(self) -> None:
        problem = end_with_gui(self.process.processId())
        if problem:
            self.log.emit(f"(the worker may outlive the GUI: {problem})")

    def is_running(self) -> bool:
        return self.process.state() != QProcess.NotRunning

    def stop(self) -> None:
        """Stop the worker and the decomposition processes it started."""
        if not self.is_running():
            return
        self._stopped = True
        pid = self.process.processId()
        if sys.platform == "win32" and pid:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                check=False,
                capture_output=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        else:
            self.process.kill()

    def _lines(self, key: str, data: bytes) -> list[str]:
        text = self._buffer[key] + data.decode("utf-8", errors="replace")
        lines = re.split(r"\r\n|\n|\r", text)
        self._buffer[key] = lines.pop()
        return [_ANSI.sub("", line) for line in lines]

    def _read_stdout(self) -> None:
        for line in self._lines("out", bytes(self.process.readAllStandardOutput())):
            self._handle(line)

    def _read_stderr(self) -> None:
        for line in self._lines("err", bytes(self.process.readAllStandardError())):
            if line.strip():
                self.log.emit(line)

    def _handle(self, line: str) -> None:
        if not line.startswith("@@"):
            if line.strip():
                self.log.emit(line)
            return
        kind, _, rest = line[2:].partition(" ")
        if kind == "STAGE":
            self.stage.emit(rest)
            self.log.emit(f"[{rest}]")
        elif kind == "PROGRESS":
            try:
                done, total = (int(v) for v in rest.split())
                self.progress.emit(done, total)
            except ValueError:
                pass
        elif kind == "LOG":
            self.log.emit(rest)
        elif kind == "DONE":
            self._done_value = rest
        elif kind == "ERROR":
            self._error = rest
            self.log.emit(f"ERROR: {rest}")

    def _on_finished(self, exit_code: int, _status) -> None:
        for key, reader in (("out", self._handle), ("err", self.log.emit)):
            if self._buffer[key].strip():
                reader(_ANSI.sub("", self._buffer[key]))
            self._buffer[key] = ""
        if self._stopped:
            self.finished.emit(False, "stopped")
        elif self._done_value is not None and exit_code == 0:
            self.finished.emit(True, self._done_value)
        else:
            self.finished.emit(
                False, self._error or f"worker exited with code {exit_code}"
            )
