import contextlib
import sys
import traceback
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from loguru import logger
from PyQt6.QtCore import QModelIndex, QObject, QSignalBlocker, Qt, QThread, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QCloseEvent, QFileSystemModel, QKeyEvent, QMouseEvent, QPen
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QTreeView,
    QVBoxLayout,
    QWidget,
)

from app.backend.orchestrator import SimulationOrchestrator
from app.backend.worker import SimulationWorker
from app.config import settings
from app.frontend import layout as frontend_layout
from app.frontend.panels import MonitoringPanel, SettingsPanel
from app.services.analysis_service import LocalPythonAnalysisService
from app.services.batch_manager import BatchManager
from app.services.project_service import LocalProjectService
from app.services.simulation_service import LocalPythonSimulationService
from batch_simulator import load_configs_with_groups
from contracts.data_models import SimulationConfig


class BatchRunWorker(QObject):
    progress = pyqtSignal(int, int, dict)  # completed, total, result
    finished = pyqtSignal()
    error = pyqtSignal(str)

    def __init__(
        self,
        batch_manager: BatchManager,
        configs: list[SimulationConfig],
        max_workers: int,
        runtime_overrides: dict[str, int] | None = None,
        track_metrics: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.batch_manager = batch_manager
        self.configs = configs
        self.max_workers = max_workers
        self.runtime_overrides = runtime_overrides
        self.track_metrics = track_metrics

    @pyqtSlot()
    def run(self) -> None:
        try:
            for completed, total, result in self.batch_manager.run_batch(
                self.configs,
                max_workers=self.max_workers,
                runtime_overrides=self.runtime_overrides,
                track_metrics=self.track_metrics,
            ):
                self.progress.emit(completed, total, result)
            self.finished.emit()
        except Exception as exc:
            self.error.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.theme_path = settings.paths.BASE_DIR / "app/frontend/src/styles" / settings.gui.BASE_THEME
        self.setWindowTitle(settings.info.APP_NAME)
        self.resize(*settings.gui.DEFAULT_WINDOW_SIZE)
        self.lps = LocalProjectService()

        # --- SERVICES & ORCHESTRATOR ---
        self.project_service = LocalProjectService()
        self.sim_service = LocalPythonSimulationService()
        self.analysis_service = LocalPythonAnalysisService()
        self.orchestrator = SimulationOrchestrator(self.sim_service, self.analysis_service)
        self.batch_manager = BatchManager(self.project_service, cache_dir=settings.paths.CACHE_DIR)

        # --- WORKER THREAD SETUP ---
        self.worker_thread = QThread()
        self.worker = SimulationWorker(self.orchestrator)
        self.worker.moveToThread(self.worker_thread)

        self.worker_thread.started.connect(self.worker.run)
        self.worker_thread.start()

        # --- GLOBAL STYLES (QSS) ---
        self.setStyleSheet(self.load_style("global_styles.qss"))

        # Central Widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # 1. Menu Bar (Top menu)
        frontend_layout.create_menu_bar(self)

        # 3. Main area (Splitters)
        self.h_splitter = QSplitter(Qt.Orientation.Horizontal)

        # List with tabs buttons
        self.tabs_btns = []

        # List with YAML-control buttons
        self.yaml_control = []

        # --- LEFT PART ---
        left_container = QWidget()
        left_container.setStyleSheet(self.load_style("left_container.qss"))
        left_layout = QHBoxLayout(left_container)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)

        # Activity Bar
        sidebar_strip = frontend_layout.create_activity_bar(self)
        left_layout.addWidget(sidebar_strip)

        # Explorer
        file_tree = frontend_layout.create_file_tree(self)
        left_layout.addWidget(file_tree)

        self.h_splitter.addWidget(left_container)

        # --- CENTRAL PART ---
        center_container = QWidget()
        center_layout = QVBoxLayout(center_container)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(0)

        # Toolbar (Tabs)
        frontend_layout.create_top_toolbar(self, center_layout)

        center_splitter = QSplitter(Qt.Orientation.Vertical)

        # Main window visual (QStackedWidget)
        self.central_stack = QStackedWidget()

        # Page 1: Visual Simulator
        layout = pg.GraphicsLayoutWidget()
        view = layout.addViewBox()
        self.view_box = view
        view.setAspectLocked(True)  # Клетки всегда квадратные
        self.img_item = pg.ImageItem()
        view.addItem(self.img_item)

        # Overlay layers (links/probes)
        self.links_item = pg.PlotDataItem()
        self.links_item.setZValue(10)
        view.addItem(self.links_item)

        self.probes_item = pg.ScatterPlotItem(size=6, brush=pg.mkBrush(255, 0, 255, 180), pen=None)
        self.probes_item.setZValue(11)
        view.addItem(self.probes_item)

        self.web_overlay_item = pg.PlotDataItem()
        self.web_overlay_item.setZValue(9)
        view.addItem(self.web_overlay_item)
        self.view_box.scene().sigMouseClicked.connect(self._on_view_mouse_clicked)

        self.view_area = layout  # Добавляем в central_stack этот виджет
        self.central_stack.addWidget(self.view_area)

        # Page 2: Batch Simulator
        self.batch_page = self._create_batch_simulator_page()
        self.central_stack.addWidget(self.batch_page)

        # Page 3: Deep Analysis
        analysis_label = QLabel("Deep Analysis Area")
        analysis_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.central_stack.addWidget(analysis_label)

        # Page 4: Yaml Editor
        self.yaml_editor = QPlainTextEdit()
        self.yaml_editor.setPlaceholderText("Open a YAML file to edit...")
        self.yaml_editor.setReadOnly(True)
        self.yaml_editor.setStyleSheet(self.load_style("console.qss"))
        self.current_yaml_opened = None
        self.central_stack.addWidget(self.yaml_editor)

        # Border for visual split
        view_container = QWidget()
        view_layout = QVBoxLayout(view_container)
        view_layout.setContentsMargins(10, 10, 10, 10)
        view_layout.addWidget(self.central_stack)
        center_splitter.addWidget(view_container)

        # Terminal emulator
        self.terminal = frontend_layout.create_terminal(self)
        center_splitter.addWidget(self.terminal)
        center_splitter.setSizes([600, 200])

        center_layout.addWidget(center_splitter)
        self.h_splitter.addWidget(center_container)

        # --- RIGHT PANEL (Settings / Monitoring) ---
        self.right_splitter = QSplitter(Qt.Orientation.Vertical)

        # Page 1: Settings Panel ('S')
        self.settings_panel = SettingsPanel(main_window=self)  # Init class with address to main window
        self.right_splitter.addWidget(self.settings_panel)

        # Page 2: Monitoring Panel ('M')
        self.monitoring_panel = MonitoringPanel()
        self.right_splitter.addWidget(self.monitoring_panel)

        # Connect Worker to Monitoring Panel and View Update
        self.worker.payload_ready.connect(self.monitoring_panel.update_metrics)
        self.worker.payload_ready.connect(self.update_view)  # Connect visualization update
        self.right_splitter.setSizes([460, 140])
        self.h_splitter.addWidget(self.right_splitter)

        self.h_splitter.setSizes([300, 1200, 0])
        self.settings_toggled = False

        main_layout.addWidget(self.h_splitter)

        # --- Status Bar (Bottom) ---
        self.statusBar().showMessage("Ready")
        self.statusBar().setStyleSheet(self.load_style("status_bar.qss"))

        # --- VISUALIZATION SETUP ---
        self.last_payload = None
        self.render_timer = QTimer()
        self.render_timer.timeout.connect(self.render_frame)
        self.render_timer.start(33)  # ~30 FPS for smooth rendering

        pass

    def _log_to_console(self, message: str) -> None:
        console = getattr(self, "console", None)
        if console is not None:
            console.log_to_terminal(message)

    def _create_batch_simulator_page(self) -> QWidget:
        container = QWidget()
        container.setStyleSheet(
            """
            QLabel { color: #cccccc; }
            QLineEdit {
                background: rgba(255,255,255,0.06);
                border: 1px solid rgba(255,255,255,0.10);
                border-radius: 6px;
                padding: 6px 8px;
                min-height: 26px;
                color: #e6e6e6;
            }
            QPushButton {
                background: rgba(92, 185, 255, 0.18);
                border: 1px solid rgba(92, 185, 255, 0.35);
                border-radius: 8px;
                padding: 8px 12px;
                color: #e6e6e6;
                font-weight: 600;
                min-height: 28px;
            }
            QPushButton:hover { background: rgba(92, 185, 255, 0.26); }
            QPushButton:pressed { background: rgba(92, 185, 255, 0.34); }
            QCheckBox { padding: 2px 0; }
            QGroupBox {
                color: #cccccc;
                font-weight: 600;
                border: 1px solid rgba(255,255,255,0.10);
                border-radius: 8px;
                margin-top: 10px;
                padding: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 6px;
            }
            QProgressBar {
                border: 1px solid rgba(255,255,255,0.12);
                border-radius: 6px;
                background: rgba(255,255,255,0.04);
                color: #e6e6e6;
                text-align: center;
            }
            QProgressBar::chunk {
                background: rgba(92, 185, 255, 0.45);
                border-radius: 6px;
            }
            """
        )
        layout = QVBoxLayout(container)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        # --- YAML selection row ---
        path_row = QHBoxLayout()
        path_label = QLabel("Experiments YAML")
        path_label.setFixedWidth(120)
        self.batch_yaml_path = QLineEdit()
        default_yaml = settings.paths.EXPERIMENTS_DIR / "experiments2.yaml"
        if default_yaml.exists():
            self.batch_yaml_path.setText(str(default_yaml))
        self.batch_yaml_path.setPlaceholderText("Path to experiments YAML...")
        self.batch_yaml_path.setMinimumWidth(380)

        self.batch_browse_btn = QPushButton("Browse")
        self.batch_browse_btn.clicked.connect(self._on_batch_browse_clicked)

        self.batch_load_btn = QPushButton("Load")
        self.batch_load_btn.clicked.connect(self._on_batch_load_clicked)

        path_row.addWidget(path_label)
        path_row.addWidget(self.batch_yaml_path, stretch=1)
        path_row.addWidget(self.batch_browse_btn)
        path_row.addWidget(self.batch_load_btn)
        layout.addLayout(path_row)

        # --- Selection controls ---
        selection_row = QHBoxLayout()
        self.batch_select_all_btn = QPushButton("Select all")
        self.batch_select_all_btn.clicked.connect(lambda: self._set_all_batch_checkboxes(True))
        self.batch_select_none_btn = QPushButton("Select none")
        self.batch_select_none_btn.clicked.connect(lambda: self._set_all_batch_checkboxes(False))
        selection_row.addWidget(self.batch_select_all_btn)
        selection_row.addWidget(self.batch_select_none_btn)
        selection_row.addStretch()
        layout.addLayout(selection_row)

        # --- Configs list ---
        self.batch_configs_scroll = QScrollArea()
        self.batch_configs_scroll.setWidgetResizable(True)
        self.batch_configs_scroll.setFrameShape(QScrollArea.Shape.NoFrame)

        self.batch_configs_container = QWidget()
        self.batch_configs_layout = QVBoxLayout(self.batch_configs_container)
        self.batch_configs_layout.setContentsMargins(0, 0, 0, 0)
        self.batch_configs_layout.setSpacing(8)
        self.batch_configs_layout.addStretch()

        self.batch_configs_scroll.setWidget(self.batch_configs_container)
        layout.addWidget(self.batch_configs_scroll, stretch=1)

        # --- Run controls ---
        run_row = QHBoxLayout()
        self.batch_run_btn = QPushButton("Run selected")
        self.batch_run_btn.clicked.connect(self._on_batch_run_clicked)

        self.batch_progress = QProgressBar()
        self.batch_progress.setRange(0, 1)
        self.batch_progress.setValue(0)
        self.batch_progress.setTextVisible(True)
        self.batch_progress.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.batch_progress.setFixedHeight(22)
        self.batch_progress.setFormat("%v / %m")

        self.batch_status = QLabel("Idle")
        self.batch_status.setStyleSheet("color: #777;")

        run_row.addWidget(self.batch_run_btn)
        run_row.addWidget(self.batch_progress, stretch=1)
        run_row.addWidget(self.batch_status)
        layout.addLayout(run_row)

        self._batch_running = False
        self.batch_config_checkboxes: list[tuple[QCheckBox, SimulationConfig]] = []

        return container

    def closeEvent(self, event: QCloseEvent) -> None:
        self.render_timer.stop()
        self.worker.stop()
        self.worker_thread.quit()
        self.worker_thread.wait()
        event.accept()

    def _on_batch_browse_clicked(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Experiments YAML",
            str(settings.paths.EXPERIMENTS_DIR),
            "YAML files (*.yaml *.yml)",
        )
        if file_path:
            self.batch_yaml_path.setText(file_path)

    def _on_batch_load_clicked(self) -> None:
        yaml_path = self.batch_yaml_path.text().strip()
        if not yaml_path:
            self._append_batch_log("[ERROR] YAML path is empty")
            return
        path_obj = Path(yaml_path)
        if not path_obj.exists():
            self._append_batch_log(f"[ERROR] YAML not found: {yaml_path}")
            return

        try:
            configs = load_configs_with_groups(path_obj)
        except Exception as exc:
            self._append_batch_log(f"[ERROR] Failed to load YAML: {exc}")
            return

        if not configs:
            self._append_batch_log("[WARN] No valid configs found")
            return

        self._render_batch_configs(configs)
        self._append_batch_log(f"[INFO] Loaded {len(configs)} configs from {path_obj.name}")

    def _clear_batch_configs_ui(self) -> None:
        self.batch_config_checkboxes.clear()
        while self.batch_configs_layout.count() > 1:
            item = self.batch_configs_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _render_batch_configs(self, configs: list[tuple[str, dict, SimulationConfig]]) -> None:
        self._clear_batch_configs_ui()

        grouped: dict[str, list[tuple[dict, SimulationConfig]]] = {}
        for group_name, exp, config in configs:
            grouped.setdefault(group_name, []).append((exp, config))

        for group_name, group_items in grouped.items():
            group_box = QGroupBox()
            group_layout = QVBoxLayout(group_box)
            group_layout.setContentsMargins(10, 8, 10, 8)
            group_layout.setSpacing(6)

            header_row = QHBoxLayout()
            group_checkbox = QCheckBox(f"{group_name} ({len(group_items)})")
            group_checkbox.setChecked(True)
            group_checkbox.setStyleSheet("font-weight: 600;")
            header_row.addWidget(group_checkbox)
            header_row.addStretch()
            group_layout.addLayout(header_row)

            group_item_checkboxes: list[QCheckBox] = []
            for exp, config in group_items:
                exp_id = exp.get("id", config.key)
                label = (
                    f"{exp_id} | key={config.key} | grid={config.grid_size} | "
                    f"local_k={config.local_k} | nonlocal_k={config.nonlocal_k} | "
                    f"p={config.nonlocal_prob:.2f} | r={config.reciprocity_f:.2f}"
                )
                checkbox = QCheckBox(label)
                checkbox.setChecked(True)
                checkbox.setMinimumHeight(22)
                group_layout.addWidget(checkbox)
                group_item_checkboxes.append(checkbox)
                self.batch_config_checkboxes.append((checkbox, config))

            def _toggle_group(checked: bool, items: list[QCheckBox], group_cb: QCheckBox) -> None:
                for item in items:
                    with QSignalBlocker(item):
                        item.setChecked(checked)
                _update_group_state(checked, group_cb, items)

            group_checkbox.toggled.connect(
                lambda checked, items=group_item_checkboxes, group_cb=group_checkbox: _toggle_group(
                    checked, items, group_cb
                )
            )

            def _update_group_state(_: bool, group_cb: QCheckBox, items: list[QCheckBox]) -> None:
                if not items:
                    return
                all_checked = all(item.isChecked() for item in items)
                any_checked = any(item.isChecked() for item in items)
                with QSignalBlocker(group_cb):
                    if all_checked:
                        group_cb.setCheckState(Qt.CheckState.Checked)
                    elif any_checked:
                        group_cb.setCheckState(Qt.CheckState.PartiallyChecked)
                    else:
                        group_cb.setCheckState(Qt.CheckState.Unchecked)

            group_checkbox.setTristate(True)
            for item in group_item_checkboxes:
                item.toggled.connect(
                    lambda checked, group_cb=group_checkbox, items=group_item_checkboxes: _update_group_state(
                        checked, group_cb, items
                    )
                )
            _update_group_state(True, group_checkbox, group_item_checkboxes)

            self.batch_configs_layout.insertWidget(self.batch_configs_layout.count() - 1, group_box)

    def _set_all_batch_checkboxes(self, checked: bool) -> None:
        for checkbox, _ in self.batch_config_checkboxes:
            checkbox.setChecked(checked)

    def _on_batch_run_clicked(self) -> None:
        if self._batch_running:
            return

        selected_configs = [cfg for checkbox, cfg in self.batch_config_checkboxes if checkbox.isChecked()]
        if not selected_configs:
            self._append_batch_log("[WARN] No configs selected")
            return

        max_workers = self.get_batch_max_workers()
        runtime_overrides = self.get_batch_runtime_overrides()
        track_metrics = self.get_batch_track_metrics()

        self.batch_run_btn.setEnabled(False)
        self.batch_load_btn.setEnabled(False)
        self.batch_browse_btn.setEnabled(False)
        self.batch_select_all_btn.setEnabled(False)
        self.batch_select_none_btn.setEnabled(False)
        self._batch_running = True

        total = len(selected_configs)
        self.batch_progress.setRange(0, total)
        self.batch_progress.setValue(0)
        self.batch_status.setText("Running...")

        self.batch_thread = QThread()
        self.batch_worker = BatchRunWorker(
            self.batch_manager,
            selected_configs,
            max_workers,
            runtime_overrides=runtime_overrides,
            track_metrics=track_metrics,
        )
        self.batch_worker.moveToThread(self.batch_thread)

        self.batch_thread.started.connect(self.batch_worker.run)
        self.batch_worker.progress.connect(self._on_batch_progress)
        self.batch_worker.finished.connect(self._on_batch_finished)
        self.batch_worker.error.connect(self._on_batch_error)

        self.batch_worker.finished.connect(self.batch_thread.quit)
        self.batch_worker.finished.connect(self.batch_worker.deleteLater)
        self.batch_thread.finished.connect(self.batch_thread.deleteLater)

        self.batch_thread.start()
        self._append_batch_log(f"[INFO] Batch started: {total} configs, max_workers={max_workers}")

    @pyqtSlot(int, int, dict)
    def _on_batch_progress(self, completed: int, total: int, result: dict) -> None:
        self.batch_progress.setRange(0, total)
        self.batch_progress.setValue(completed)
        key = result.get("key", "unknown")
        status = result.get("final_status", "Unknown")
        self.batch_status.setText(f"{completed}/{total}")
        self._append_batch_log(f"[OK] {completed}/{total} {key} -> {status}")

    @pyqtSlot()
    def _on_batch_finished(self) -> None:
        self._batch_running = False
        self.batch_run_btn.setEnabled(True)
        self.batch_load_btn.setEnabled(True)
        self.batch_browse_btn.setEnabled(True)
        self.batch_select_all_btn.setEnabled(True)
        self.batch_select_none_btn.setEnabled(True)
        self.batch_status.setText("Done")
        self._append_batch_log("[INFO] Batch finished. Results saved to CSV by BatchManager.")

    @pyqtSlot(str)
    def _on_batch_error(self, message: str) -> None:
        self._batch_running = False
        self.batch_run_btn.setEnabled(True)
        self.batch_load_btn.setEnabled(True)
        self.batch_browse_btn.setEnabled(True)
        self.batch_select_all_btn.setEnabled(True)
        self.batch_select_none_btn.setEnabled(True)
        self.batch_status.setText("Error")
        self._append_batch_log(f"[ERROR] Batch failed: {message}")

    def _append_batch_log(self, message: str) -> None:
        self._log_to_console(message)

    def get_batch_max_workers(self) -> int:
        panel = getattr(self, "settings_panel", None)
        if panel and hasattr(panel, "batch_max_workers"):
            if getattr(panel, "batch_use_all_cores", None) and panel.batch_use_all_cores.isChecked():
                return int(getattr(panel, "_batch_cpu_count", panel.batch_max_workers.value()))
            return int(panel.batch_max_workers.value())
        return 1

    def get_batch_runtime_overrides(self) -> dict[str, int] | None:
        panel = getattr(self, "settings_panel", None)
        if not panel:
            return None
        overrides: dict[str, int] = {}
        if hasattr(panel, "batch_max_iterations") and panel.batch_max_iterations is not None:
            overrides["max_iterations"] = int(panel.batch_max_iterations.value())
        if hasattr(panel, "batch_max_history_size") and panel.batch_max_history_size is not None:
            overrides["max_history_size"] = int(panel.batch_max_history_size.value())
        if hasattr(panel, "batch_metrics_interval") and panel.batch_metrics_interval is not None:
            overrides["metrics_interval"] = int(panel.batch_metrics_interval.value())
        return overrides or None

    def get_batch_track_metrics(self) -> list[str] | None:
        panel = getattr(self, "settings_panel", None)
        if not panel or not hasattr(panel, "batch_metrics_checkboxes"):
            return None
        metrics = [name for name, checkbox in panel.batch_metrics_checkboxes if checkbox.isChecked()]
        return metrics

    @pyqtSlot(dict)
    def update_view(self, payload: dict) -> None:
        """Store payload for rendering. Called from worker thread via signal."""
        self.last_payload = payload

    def render_frame(self) -> None:
        """Render frame asynchronously using QTimer."""
        if self.last_payload is None:
            return

        try:
            payload = self.last_payload
            state = payload.get("state")
            if state is None:
                return

            view_mode = payload.get("view_mode", "state")

            # --- Base image depending on view mode ---
            if view_mode == "stability":
                # Color stability view similar to old main.py
                stability_map = payload.get("stability_map")
                if stability_map is not None and getattr(self.orchestrator, "config", None) is not None:
                    threshold = getattr(self.orchestrator.config.analysis.stability, "threshold", 3)

                    alive_mask = state == 1
                    color_map = np.zeros((state.shape[0], state.shape[1], 3), dtype=np.float32)

                    static_alive = alive_mask & (stability_map <= threshold)
                    active_alive = alive_mask & (stability_map > threshold)
                    color_map[static_alive] = [0.0, 0.0, 1.0]  # blue

                    if np.any(active_alive):
                        active_vals = stability_map[active_alive].astype(np.float32)
                        max_v = float(np.max(active_vals)) if active_vals.size else 1.0
                        if max_v <= 0:
                            max_v = 1.0
                        t = np.clip(active_vals / max_v, 0.0, 1.0)
                        # "hot" colormap approximation: black->red->yellow->white
                        r = np.clip(3.0 * t, 0.0, 1.0)
                        g = np.clip(3.0 * t - 1.0, 0.0, 1.0)
                        b = np.clip(3.0 * t - 2.0, 0.0, 1.0)
                        color_map[active_alive] = np.stack([r, g, b], axis=1)

                    self.img_item.setImage(color_map, autoLevels=False, levels=(0, 1))
                else:
                    # Fallback
                    self.img_item.setImage(state, autoLevels=False, levels=(0, 1))
            else:
                # Default state view (0/1)
                self.img_item.setImage(state, autoLevels=False, levels=(0, 1))

            # --- Overlays (links) ---
            self._clear_overlays()
            grid_size = state.shape[0]

            # Choose links source similar to main.py
            links_data = None
            pen = None

            if view_mode == "mi":
                links_data = payload.get("mi_links")
                pen = pg.mkPen((0, 255, 255, 180), width=1)  # cyan
            elif view_mode == "structural":
                links_data = payload.get("structural_links")
                pen = pg.mkPen((0, 255, 0, 180), width=1)  # lime
            elif view_mode in ("web", "web_topology"):
                # For explicit web view (if ever used)
                links_data = payload.get("non_local_web_links")
                pen = pg.mkPen((255, 165, 0, 120), width=0.6)  # orange

            if links_data:
                self._set_links_overlay(self.links_item, self.probes_item, links_data, grid_size, pen)

            # Non-local web overlay is drawn on top in any mode if enabled
            if payload.get("show_web_overlay") and payload.get("non_local_web_links"):
                self._set_lines_only_overlay(
                    self.web_overlay_item,
                    payload["non_local_web_links"],
                    grid_size,
                    pg.mkPen((255, 165, 0, 90), width=0.5),
                )

        except Exception as e:
            logger.error(f"Error in render_frame: {e}")
            logger.error(traceback.format_exc())

    def _on_view_mouse_clicked(self, event: QMouseEvent) -> None:
        """Handle mouse clicks on the simulation view."""
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if getattr(self.orchestrator, "current_view_mode", "state") != "edit":
            return

        scene_pos = event.scenePos()
        item_pos = self.img_item.mapFromScene(scene_pos)
        self._flip_cell_at_item_pos(item_pos.x(), item_pos.y())

    def _flip_cell_at_item_pos(self, x: float, y: float) -> None:
        """Flip a cell based on ImageItem coordinates."""
        image = self.img_item.image
        if image is None:
            return

        axis_order = getattr(self.img_item, "axisOrder", None)
        if axis_order is None:
            axis_order = getattr(self.img_item, "opts", {}).get("axisOrder")

        if axis_order == "col-major":
            width = int(image.shape[0])
            height = int(image.shape[1])
        else:
            height = int(image.shape[0])
            width = int(image.shape[1])

        if width <= 0 or height <= 0:
            return

        t = self.img_item.transform()
        if t.m11() < 0:
            x = (width - 1) - x
        if t.m22() < 0:
            y = (height - 1) - y

        cell_x = int(np.floor(x))
        cell_y = int(np.floor(y))

        if axis_order == "col-major":
            row = cell_x
            col = cell_y
        else:
            row = cell_y
            col = cell_x

        if row < 0 or row >= height or col < 0 or col >= width:
            return

        self.orchestrator.flip_cell(col, row)

    def _clear_overlays(self) -> None:
        # PlotDataItem
        with contextlib.suppress(Exception):
            self.links_item.setData([], [])
            self.web_overlay_item.setData([], [])
        # ScatterPlotItem
        with contextlib.suppress(Exception):
            self.probes_item.setData([])

    def _set_links_overlay(
        self,
        lines_item: pg.PlotDataItem,
        probes_item: pg.ScatterPlotItem,
        links_data: dict,
        grid_size: int,
        pen: QPen,
    ) -> None:
        """Draw probes + links like draw_links() from old main.py."""
        xs: list[float] = []
        ys: list[float] = []
        points = []

        for probe_idx, targets in links_data.items():
            try:
                py, px = divmod(int(probe_idx), int(grid_size))
            except Exception:
                continue
            plot_py = grid_size - 1 - py
            points.append({"pos": (px, plot_py)})

            for target_info in targets or []:
                try:
                    tidx = int(target_info.get("target_idx"))
                except Exception:
                    continue
                ty, tx = divmod(tidx, grid_size)
                plot_ty = grid_size - 1 - ty
                xs.extend([px, tx, np.nan])
                ys.extend([plot_py, plot_ty, np.nan])

        lines_item.setPen(pen)
        lines_item.setData(xs, ys)
        probes_item.setData(points)

    def _set_lines_only_overlay(
        self,
        lines_item: pg.PlotDataItem,
        links_data: dict,
        grid_size: int,
        pen: QPen,
    ) -> None:
        """Draw only line segments (used for web overlay)."""
        xs: list[float] = []
        ys: list[float] = []

        for probe_idx, targets in links_data.items():
            try:
                py, px = divmod(int(probe_idx), int(grid_size))
            except Exception:
                continue
            plot_py = grid_size - 1 - py

            for target_info in targets or []:
                try:
                    tidx = int(target_info.get("target_idx"))
                except Exception:
                    continue
                ty, tx = divmod(tidx, grid_size)
                plot_ty = grid_size - 1 - ty
                xs.extend([px, tx, np.nan])
                ys.extend([plot_py, plot_ty, np.nan])

        lines_item.setPen(pen)
        lines_item.setData(xs, ys)

    def start_simulation_from_config(self, config: SimulationConfig) -> None:
        """Запуск симуляции из UI-формы (без YAML)."""
        # Сбрасываем графики и метрики перед новым запуском
        if hasattr(self, "monitoring_panel") and hasattr(self.monitoring_panel, "reset"):
            self.monitoring_panel.reset()

        self.orchestrator.setup_simulation(config)

        # Показать стартовое состояние сразу, даже до первого шага воркера
        try:
            state = self.sim_service.get_current_state_view()
            if state is not None:
                self.img_item.setImage(state, autoLevels=False, levels=(0, 1))
        except Exception:
            pass

        self.orchestrator.toggle_pause(False)
        self.statusBar().showMessage(f"Started: {config.key} | grid={config.grid_size}")
        self._log_to_console(f"[INFO] Started: {config.key} | grid={config.grid_size}")

    def stop_simulation(self) -> None:
        """Остановить (поставить на паузу) текущую симуляцию."""
        self.orchestrator.toggle_pause(True)
        self.statusBar().showMessage("Paused")
        self._log_to_console("[INFO] Simulation paused")

    def resume_simulation(self) -> None:
        """Продолжить текущую симуляцию без пересоздания мира."""
        # Важно: НЕ вызываем setup_simulation повторно
        self.orchestrator.toggle_pause(False)
        try:
            state = self.sim_service.get_current_state_view()
            if state is not None:
                self.img_item.setImage(state, autoLevels=False, levels=(0, 1))
        except Exception:
            pass
        current_key = getattr(getattr(self.orchestrator, "config", None), "key", "Simulation")
        self.statusBar().showMessage(f"Resumed: {current_key}")
        self._log_to_console(f"[INFO] Resumed: {current_key}")

    def clear_simulation(self) -> None:
        """Полностью очистить текущую симуляцию (только в паузе)."""
        # Safety: не даём очистить на ходу
        if not self.orchestrator.is_paused:
            self.orchestrator.toggle_pause(True)

        # Сброс orchestrator
        self.orchestrator.config = None
        self.orchestrator.web_topology = None
        self.orchestrator.non_local_web = None
        self.orchestrator.stability_map = None
        self.orchestrator.iteration = 0
        self.orchestrator.current_mi_page_links = None
        self.orchestrator.current_structural_links = None
        if hasattr(self.orchestrator, "analysis_service"):
            self.orchestrator.analysis_service.clear_caches()
        self.orchestrator.mi_probe_page = 1
        self.orchestrator.show_web_overlay = False

        # Сброс sim_service (чтобы Start создал новый мир)
        self.sim_service.web_typed = None
        self.sim_service.buffer_a = None
        self.sim_service.buffer_b = None
        self.sim_service.current_buffer = None
        self.sim_service.prev_buffer = None
        self.sim_service.grid_size = None
        self.sim_service.iteration = 0

        # Сброс UI/рендера
        self.last_payload = None
        with contextlib.suppress(Exception):
            self.img_item.setImage(np.zeros((1, 1), dtype=np.uint8), autoLevels=False, levels=(0, 1))
        # Сброс панели метрик / графиков
        if hasattr(self, "monitoring_panel") and hasattr(self.monitoring_panel, "reset"):
            self.monitoring_panel.reset()
        self.statusBar().showMessage("Cleared")
        self._log_to_console("[INFO] Simulation cleared")

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Handle keyboard shortcuts for simulation control."""
        if event.isAutoRepeat():
            return

        key = event.text().lower() if event.text() else ""
        key_code = event.key()

        try:
            if key == " ":  # Space: Toggle pause
                # Нельзя снять с паузы если симуляция ещё не настроена
                if getattr(self.orchestrator, "config", None) is None:
                    self.statusBar().showMessage("No simulation. Use Start first.")
                    return
                self.orchestrator.toggle_pause()
                pause_state = "PAUSED" if self.orchestrator.is_paused else "RUNNING"
                self.statusBar().showMessage(f"Simulation {pause_state}")

            elif key == "m":  # M: Mutual Information analysis
                self.orchestrator.request_mi_analysis()
                self.orchestrator.set_view_mode("mi")
                self.statusBar().showMessage("MI Analysis requested")

            elif key == "u":  # U: Stability view
                self.orchestrator.set_view_mode("stability")
                self.statusBar().showMessage("Stability view mode")

            elif key == "g":  # G: Structural links
                self.orchestrator.request_structural_links()
                self.orchestrator.set_view_mode("structural")
                self.statusBar().showMessage("Structural links requested")

            elif key == "w":  # W: Toggle web overlay
                self.orchestrator.toggle_web_overlay()
                overlay_state = "ON" if self.orchestrator.show_web_overlay else "OFF"
                self.statusBar().showMessage(f"Web overlay {overlay_state}")

            elif key_code == Qt.Key.Key_Right:  # Right arrow: Next page
                if getattr(self.orchestrator, "config", None) is None:
                    self.statusBar().showMessage("No simulation. Use Start first.")
                    return
                max_pages = self.orchestrator.config.analysis.mi.max_pages
                if self.orchestrator.mi_probe_page < max_pages:
                    self.orchestrator.mi_probe_page += 1
                else:
                    self.orchestrator.mi_probe_page = 1
                self.statusBar().showMessage(f"Page {self.orchestrator.mi_probe_page}")

            elif key_code == Qt.Key.Key_Left:  # Left arrow: Previous page
                if getattr(self.orchestrator, "config", None) is None:
                    self.statusBar().showMessage("No simulation. Use Start first.")
                    return
                max_pages = self.orchestrator.config.analysis.mi.max_pages
                if self.orchestrator.mi_probe_page > 1:
                    self.orchestrator.mi_probe_page -= 1
                else:
                    self.orchestrator.mi_probe_page = max_pages
                self.statusBar().showMessage(f"Page {self.orchestrator.mi_probe_page}")

            else:
                super().keyPressEvent(event)

        except Exception as e:
            logger.error(f"Error handling key press: {e}")
            traceback.print_exc()
            super().keyPressEvent(event)

    def load_style(self, file_name: str, **kwargs: str) -> str:
        try:
            path = self.theme_path / file_name
            if not path.exists():
                print(f"Warning: Style file not found: {path}")
                return ""
            content = path.read_text(encoding="utf-8")
            if kwargs:
                from string import Template

                return Template(content).safe_substitute(**kwargs)
            return content
        except Exception as e:
            print(f"Error loading style {file_name}: {e}")
            return ""

    def create_menu_bar(self) -> None:
        # Backwards-compatible wrapper delegating to layout helpers
        frontend_layout.create_menu_bar(self)

    def create_top_toolbar(self, parent_layout: QVBoxLayout) -> None:
        # Backwards-compatible wrapper delegating to layout helpers
        frontend_layout.create_top_toolbar(self, parent_layout)

    def _on_show_mode_changed(self, mode: str = "Default") -> None:
        """
        При смене режима отображения в SettingsPanel(QComboBox)
        вызывает orchestrator.set_view_mode(...)
        """
        # Маппинг режимов из UI в режимы orchestrator (как в старом main.py)
        mode_mapping = {
            "Default": "state",  # просто состояние (как ax_state)
            "Activity map": "stability",  # stability map
            "Web-Topology": "structural",  # structural links overlay
            "Edit": "edit",  # пока как state, но отдельный флаг на будущее
        }

        orchestrator_mode = mode_mapping.get(mode, "state")
        self.orchestrator.set_view_mode(orchestrator_mode)

    def close_current_yaml(self, args: list[str]) -> str:
        if self.current_yaml_opened is not None:
            self.current_yaml_opened = None
            self.yaml_editor.clear()
            self.yaml_editor.setReadOnly(True)
            return "[INFO] YAML configuration has been closed"

        else:
            return "[ERROR] YAML configuration not selected"

    def save_yaml_config(self) -> None:
        if self.current_yaml_opened is not None:
            file_path = self.current_yaml_opened
            content = self.yaml_editor.toPlainText()

            with open(file_path, "w", encoding="utf-8") as f:
                f.write(content)
                f.close()

            self.console.log_to_terminal("[INFO] YAML config saved!")

        else:
            self.console.log_to_terminal("[ERROR] No YAML file selected")

    def load_yaml_config(self) -> None:
        file_path = self.current_yaml_opened
        if file_path is None:
            self.console.log_to_terminal("[ERROR] No YAML config selected!")
            return

        if file_path.endswith(".yaml") or file_path.endswith(".yml"):
            print(f"Opening YAML file in editor: {file_path}")
            try:
                config = self.lps.load_config(file_path)  # Преобразуем в нужный формат
                self.orchestrator.setup_simulation(config)  # Загружаем в setup simulation
                self.console.log_to_terminal("[INFO] YAML config loaded!")

            except Exception as ex:
                print(f"[ERROR] Error loading YAML config: {ex}")
                traceback.print_exc()

        else:
            print("Selected file is not a YAML file")

    def toggle_settings_panel(self) -> None:
        if self.settings_toggled:
            self.h_splitter.setSizes([300, 1200, 0])
            self.settings_toggled = False

        else:
            self.h_splitter.setSizes([300, 900, 300])
            self.settings_toggled = True

    def switch_tab(self, index: int) -> None:
        self.central_stack.setCurrentIndex(index)

        toolbar = self.sender().parent()
        if toolbar:
            for child in toolbar.children():
                if isinstance(child, QPushButton) and child != self.sender() and child.isCheckable():
                    child.setChecked(False)

        if isinstance(self.sender(), QPushButton):
            self.sender().setChecked(True)

        for el in self.yaml_control:
            el.setVisible(False)

        index_map = {
            0: "Visual Simulator",
            1: "Batch-simulator",
            2: "Deep-analysis",
            3: "Yaml-editor",
        }

        current_tab_name = index_map.get(index, "Visual Simulator")

        if index == 3:
            for el in self.yaml_control:
                el.setVisible(True)

        self.settings_panel.update_context(current_tab_name)

    def create_activity_bar(self) -> QFrame:
        # Backwards-compatible wrapper delegating to layout helpers
        return frontend_layout.create_activity_bar(self)

    def create_file_tree(self) -> QWidget:
        # Backwards-compatible wrapper delegating to layout helpers
        return frontend_layout.create_file_tree(self)

    def open_project_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Project Directory")
        if folder:
            print(f"Opening project: {folder}")
            self.file_model.setRootPath(folder)
            self.real_tree.setRootIndex(self.file_model.index(folder))
            self.project_stack.setCurrentIndex(1)

    @pyqtSlot("QModelIndex")
    def on_file_single_clicked(self, index: QModelIndex) -> None:
        file_path = self.file_model.filePath(index)
        if file_path.endswith(".yaml") or file_path.endswith(".yml"):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()

                self.yaml_editor.setPlainText(content)
                self.central_stack.setCurrentIndex(3)
                self.current_yaml_opened = file_path
                self.yaml_editor.setReadOnly(False)
                for i in range(2):
                    self.tabs_btns[i].setChecked(False)
                self.tabs_btns[3].setChecked(True)
                self.switch_tab(3)

            except Exception as e:
                print(f"Error opening file: {e}")
        else:
            print(f"Selected file: {file_path}")

    def terminal_cfg_open(self, file_path: list[str]) -> str:
        if file_path is None:
            return "[ERROR] Not enough arguments"

        if len(file_path) > 1 or file_path[0] == "":
            return "[ERROR] Not enough arguments"

        file_path = "".join(file_path)
        if file_path.endswith(".yaml") or file_path.endswith(".yml"):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()

                self.yaml_editor.setPlainText(content)
                self.central_stack.setCurrentIndex(3)  # Switch to YAML Editor tab

                # Also update the tab button state
                for i in range(2):
                    self.tabs_btns[i].setChecked(False)
                self.tabs_btns[3].setChecked(True)
                self.current_yaml_opened = file_path
                self.yaml_editor.setReadOnly(False)

                self.switch_tab(3)
                return f"[INFO] Opened: {file_path}"

            except Exception as e:
                return f"[ERROR] Error opening file: {e}"
        else:
            return f"[ERROR] No such file or directory: {file_path}"

    @pyqtSlot("QModelIndex")
    def on_file_double_clicked(self, index: QModelIndex) -> None:
        file_path = self.file_model.filePath(index)
        if file_path.endswith(".yaml") or file_path.endswith(".yml"):
            print(f"Opening YAML file in editor: {file_path}")
            try:
                config = self.lps.load_config(file_path)  # Преобразуем в нужный формат
                # --- Example Visual area ---
                # Grid size
                grid_size = (config.grid_size, config.grid_size)  # x, y

                # Random fill (Chaos)
                data = np.random.choice([0, 1], size=grid_size, p=[0.8, 0.2]).astype(np.int8)

                # For update area
                self.img_item.setImage(data)
                # -----------------------
                self.orchestrator.setup_simulation(config)  # Загружаем в setup simulation
                self.orchestrator.toggle_pause(False)
                self.console.log_to_terminal("[INFO] YAML config loaded!")

            except Exception as ex:
                print(f"[ERROR] Ошибка при загрузке конфига YAML: {ex}")
                traceback.print_exc()

        else:
            print(f"Selected file: {file_path}")

    def create_terminal(self) -> QWidget:
        # Backwards-compatible wrapper delegating to layout helpers
        return frontend_layout.create_terminal(self)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    window = MainWindow()
    window.showMaximized()
    sys.exit(app.exec())
