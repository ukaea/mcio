"""A window showing the progress of a decomposition (and the void generated
after it), then the time it took."""

from __future__ import annotations

import time

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


def format_seconds(seconds: float) -> str:
    """Give a duration as e.g. ``"8.2 s"``, ``"3 min 05 s"`` or ``"1 h 02 min"``."""
    if seconds < 60:
        return f"{seconds:.1f} s"
    seconds = round(seconds)
    if seconds < 3600:
        return f"{seconds // 60} min {seconds % 60:02d} s"
    return f"{seconds // 3600} h {seconds % 3600 // 60:02d} min"


class ProgressDialog(QDialog):
    """Progress of one or more worker jobs run one after another (decompose,
    then the void), and once they are done the time each took.

    The window does not block the rest of the GUI. Hide leaves the job running,
    with its progress still in the status bar.

    Signals
    -------
    stop_requested()
        The Stop button was pressed.
    """

    stop_requested = Signal()

    def __init__(self, heading: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("MCIO - " + heading.split(" ")[0])
        self.setWindowModality(Qt.NonModal)
        self.setMinimumWidth(420)

        self.heading = QLabel(heading)
        self.heading.setStyleSheet("font-weight: 600;")
        self.stage = QLabel("starting the worker…")
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        self.bar.setTextVisible(True)
        self.elapsed = QLabel("")
        self.results = QLabel("")
        self.results.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.results.hide()

        self.buttons = QDialogButtonBox()
        self.hide_button = QPushButton("Hide")
        self.hide_button.setToolTip("Close this window; the job carries on")
        self.stop_button = QPushButton("Stop")
        self.close_button = QPushButton("Close")
        for button in (self.hide_button, self.stop_button, self.close_button):
            self.buttons.addButton(button, QDialogButtonBox.ActionRole)
        # (after addButton, which shows it)
        self.close_button.hide()
        self.hide_button.clicked.connect(self.hide)
        self.stop_button.clicked.connect(self._stop)
        self.close_button.clicked.connect(self.accept)

        layout = QVBoxLayout(self)
        for widget in (self.heading, self.stage, self.bar, self.elapsed, self.results):
            layout.addWidget(widget)
        layout.addWidget(self.buttons)

        self.started = time.time()
        self.phase: str | None = None
        self.phase_started = self.started
        self.phase_times: list[tuple[str, float]] = []
        self.finished = False
        self._timer = QTimer(self)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    # ------------------------------------------------------------ progress

    def start_phase(self, title: str) -> None:
        """A new job has started, e.g. ``"Generating void"``."""
        self.phase = title
        self.phase_started = time.time()
        self.stage.setText(title + "…")
        self.bar.setRange(0, 0)
        self._tick()

    def set_stage(self, text: str) -> None:
        self.stage.setText(f"{self.phase}: {text}" if self.phase else text)

    def set_progress(self, done: int, total: int) -> None:
        self.bar.setRange(0, max(total, 1))
        self.bar.setValue(done)
        self.bar.setFormat(f"{done} / {total} solids  (%p%)")

    def end_phase(self) -> float:
        """The current job has finished; give the time it took."""
        seconds = time.time() - self.phase_started
        if self.phase:
            self.phase_times.append((self.phase, seconds))
        self.phase = None
        return seconds

    def _tick(self) -> None:
        if self.finished:
            return
        text = f"Elapsed {format_seconds(time.time() - self.started)}"
        if self.phase and self.phase_times:
            text += f"  ({self.phase.lower()}: "
            text += f"{format_seconds(time.time() - self.phase_started)})"
        self.elapsed.setText(text)

    def _stop(self) -> None:
        self.stop_button.setEnabled(False)
        self.stage.setText("stopping…")
        self.stop_requested.emit()

    # ------------------------------------------------------------ the end

    def complete(self, ok: bool, lines: list[str]) -> None:
        """Every job has finished (or one failed or was stopped): show the time
        taken and the outcome, and show the window again if it was hidden."""
        if self.phase is not None:
            self.end_phase()
        self.finished = True
        self._timer.stop()
        total = time.time() - self.started
        self.heading.setText(self.heading.text() + (" - done" if ok else ""))
        self.stage.setText(
            f"Finished in {format_seconds(total)}" if ok else "Did not finish"
        )
        if ok and self.bar.maximum() == 0:
            self.bar.setRange(0, 1)
            self.bar.setValue(1)
            self.bar.setFormat("done")
        times = []
        if len(self.phase_times) > 1 or not ok:
            times = [f"{t}: {format_seconds(s)}" for t, s in self.phase_times]
        if not ok:
            times.append(f"total: {format_seconds(total)}")
        self.elapsed.setText("\n".join(times))
        self.elapsed.setVisible(bool(times))
        self.results.setText("\n".join(lines))
        self.results.setVisible(bool(lines))
        self.hide_button.hide()
        self.stop_button.hide()
        self.close_button.show()
        self.close_button.setDefault(True)
        self.show()
        self.raise_()

    def closeEvent(self, event) -> None:
        # the window's own close button hides it while the job runs
        if not self.finished:
            self.hide()
            event.ignore()
            return
        super().closeEvent(event)
