from typing import Optional

import numpy as np
from PyQt6.QtCore import QObject, QThread, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from app.frontend.widgets.simulation_view import SimulationView


class DeepAnalysisView(QWidget):
    def __init__(
        self,
        orchestrator: object | None = None,
        sim_service: object | None = None,
        main_window: object | None = None,
        parent: QWidget = None,
    ) -> None:
        super().__init__(parent)
        self.orchestrator = orchestrator
        self.sim_service = sim_service
        self.main_window = main_window
        self._last_ready_state: Optional[bool] = None
        self._mi_thread: Optional[QThread] = None
        self._mi_worker: Optional[QObject] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        header = QHBoxLayout()
        self.run_mi_btn = QPushButton("Провести MI-анализ последнего запуска")
        self.run_mi_btn.setStyleSheet(
            "QPushButton {"
            "  background: rgba(255, 165, 0, 0.22);"
            "  border: 1px solid rgba(255, 165, 0, 0.55);"
            "  border-radius: 8px;"
            "  padding: 10px 12px;"
            "  color: #f2f2f2;"
            "  font-weight: 700;"
            "}"
            "QPushButton:disabled {"
            "  background: rgba(120, 120, 120, 0.18);"
            "  border: 1px solid rgba(120, 120, 120, 0.35);"
            "  color: #9a9a9a;"
            "}"
        )
        self.run_mi_btn.setMinimumHeight(34)
        self.run_mi_btn.setEnabled(False)
        self.run_mi_btn.clicked.connect(self._on_run_mi_clicked)
        header.addWidget(self.run_mi_btn)

        self.status_label = QLabel("")
        self.status_label.setStyleSheet("color: #777;")
        header.addWidget(self.status_label, stretch=1)
        layout.addLayout(header)

        self.analysis_view = SimulationView(orchestrator=self.orchestrator, allow_edit=False)
        layout.addWidget(self.analysis_view, stretch=1)

        self._mi_ready_timer = QTimer(self)
        self._mi_ready_timer.timeout.connect(self._sync_mi_ready_state)
        self._mi_ready_timer.start(500)
        self._sync_mi_ready_state()

    def _set_run_button_state(self, running: bool) -> None:
        if running:
            self.run_mi_btn.setEnabled(False)
            self.run_mi_btn.setText("MI-анализ выполняется…")
        else:
            self.run_mi_btn.setEnabled(True)
            self.run_mi_btn.setText("Провести MI-анализ последнего запуска")

    def _start_mi_worker(self, stability_map: np.ndarray, page_num: int) -> None:
        self._mi_thread = QThread(self)
        self._mi_worker = MIAnalysisWorker(self.orchestrator.analysis_service, stability_map, page_num)
        self._mi_worker.moveToThread(self._mi_thread)

        self._mi_thread.started.connect(self._mi_worker.run)
        self._mi_worker.finished.connect(self._on_mi_finished)
        self._mi_worker.error.connect(self._on_mi_error)

        self._mi_worker.finished.connect(self._mi_thread.quit)
        self._mi_worker.finished.connect(self._mi_worker.deleteLater)
        self._mi_thread.finished.connect(self._on_mi_thread_finished)

        self._mi_thread.start()

    def _sync_mi_ready_state(self) -> None:
        if self._mi_thread is not None and self._mi_thread.isRunning():
            return
        orchestrator = self.orchestrator
        if orchestrator is None or getattr(orchestrator, "config", None) is None:
            self.run_mi_btn.setEnabled(False)
            self.status_label.setText("Нет данных симуляции. Сначала запустите симуляцию.")
            if self._last_ready_state is not False:
                self._log_to_terminal("MI Analyzer: no simulation data yet.")
            self._last_ready_state = False
            return

        analysis_service = getattr(orchestrator, "analysis_service", None)
        is_ready = bool(getattr(analysis_service, "is_mi_ready", False))

        self.run_mi_btn.setEnabled(is_ready)
        if is_ready:
            self.status_label.setText("[MI Analyzer] History buffer is now full. Ready for analysis.")
            if self._last_ready_state is not True:
                self._log_to_terminal("[MI Analyzer] History buffer is now full. Ready for analysis.")
        else:
            self.status_label.setText("Сбор истории для MI-анализа...")
            if self._last_ready_state is not False:
                self._log_to_terminal("MI Analyzer: collecting history for analysis...")
        self._last_ready_state = is_ready

    def _on_run_mi_clicked(self) -> None:
        if self.orchestrator is None:
            self.status_label.setText("Orchestrator is unavailable.")
            return
        if getattr(self.orchestrator, "config", None) is None:
            self.status_label.setText("No simulation data. Run a simulation first.")
            return
        analysis_service = getattr(self.orchestrator, "analysis_service", None)
        if not getattr(analysis_service, "is_mi_ready", False):
            self.status_label.setText("MI history is not ready yet.")
            return

        if self._mi_thread is not None and self._mi_thread.isRunning():
            return

        if hasattr(self.orchestrator, "toggle_pause"):
            self.orchestrator.toggle_pause(True)

        stability_map = getattr(self.orchestrator, "stability_map", None)
        if stability_map is None:
            self.status_label.setText("Stability map is missing.")
            return

        page_num = int(getattr(self.orchestrator, "mi_probe_page", 1))
        stability_copy = np.array(stability_map, copy=True)

        self._set_run_button_state(True)
        self.status_label.setText("MI analysis running...")
        self._log_to_terminal("MI Analyzer: analysis started...")
        self._start_mi_worker(stability_copy, page_num)

    @pyqtSlot(dict, int)
    def _on_mi_finished(self, links_data: dict, page_num: int) -> None:
        self._set_run_button_state(False)

        if not links_data:
            self.status_label.setText("MI analysis produced no links.")
            self._log_to_terminal("MI Analyzer: analysis complete (no links).")
            return

        if self.orchestrator is not None:
            self.orchestrator.current_mi_page_links = links_data
            max_pages = self.orchestrator.config.analysis.mi.max_pages
            next_page = page_num + 1
            self.orchestrator.mi_probe_page = next_page if next_page <= max_pages else 1

        state = None
        if self.sim_service is not None:
            try:
                state = self.sim_service.get_current_state_view()
            except Exception:
                state = None

        if state is None:
            grid_size = getattr(self.orchestrator.config, "grid_size", 1) if self.orchestrator else 1
            state = np.zeros((grid_size, grid_size), dtype=np.uint8)

        payload = {
            "state": state,
            "view_mode": "mi",
            "mi_links": links_data,
            "show_web_overlay": False,
        }
        self.analysis_view.set_payload(payload)
        self.analysis_view.render_frame()

        self.status_label.setText(f"MI analysis: page {page_num}")
        self._log_to_terminal(f"MI Analyzer: analysis complete (page {page_num}).")

    @pyqtSlot(str)
    def _on_mi_error(self, message: str) -> None:
        self._set_run_button_state(False)
        self.status_label.setText(f"MI analysis error: {message}")
        self._log_to_terminal(f"MI Analyzer: error: {message}")

    def _on_mi_thread_finished(self) -> None:
        if self._mi_thread is not None:
            self._mi_thread.deleteLater()
        self._mi_thread = None
        self._mi_worker = None

    def _log_to_terminal(self, message: str) -> None:
        if self.main_window is not None and hasattr(self.main_window, "_log_to_console"):
            self.main_window._log_to_console(message)

    def shutdown_mi_thread(self) -> None:
        thread = self._mi_thread
        if thread is None:
            return
        if thread.isRunning():
            self._log_to_terminal("MI Analyzer: waiting for analysis thread to finish...")
            thread.quit()
            # Wait up to 5 seconds; if still running, force terminate to avoid crash on exit.
            thread.wait(5000)
            if thread.isRunning():
                self._log_to_terminal("MI Analyzer: forcing analysis thread termination.")
                thread.terminate()
                thread.wait(2000)
        self._mi_thread = None
        self._mi_worker = None


class MIAnalysisWorker(QObject):
    finished = pyqtSignal(dict, int)
    error = pyqtSignal(str)

    def __init__(self, analysis_service: object, stability_map: np.ndarray, page_num: int) -> None:
        super().__init__()
        self.analysis_service = analysis_service
        self.stability_map = stability_map
        self.page_num = page_num

    @pyqtSlot()
    def run(self) -> None:
        try:
            links = self.analysis_service.run_mi_analysis_for_page(self.stability_map, self.page_num)
            self.finished.emit(links, self.page_num)
        except Exception as exc:
            self.error.emit(str(exc))
