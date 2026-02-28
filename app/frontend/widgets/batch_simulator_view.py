from __future__ import annotations

from typing import Callable

from PyQt6.QtCore import QObject, QSignalBlocker, Qt, QThread, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from app.config import settings
from app.services.batch_manager import BatchManager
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

    def stop(self) -> None:
        self.batch_manager.request_stop()


class GroupCheckBox(QCheckBox):
    """Tri-state visual indicator with two-state user interaction."""

    def nextCheckState(self) -> None:
        # User click should never cycle into PartiallyChecked.
        if self.checkState() == Qt.CheckState.Checked:
            self.setCheckState(Qt.CheckState.Unchecked)
        else:
            self.setCheckState(Qt.CheckState.Checked)


class BatchSimulatorView(QWidget):
    def __init__(
        self,
        batch_manager: BatchManager,
        log_fn: Callable[[str], None],
        get_max_workers: Callable[[], int],
        get_runtime_overrides: Callable[[], dict[str, int] | None],
        get_track_metrics: Callable[[], list[str] | None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.batch_manager = batch_manager
        self._log = log_fn
        self._get_max_workers = get_max_workers
        self._get_runtime_overrides = get_runtime_overrides
        self._get_track_metrics = get_track_metrics

        self._batch_running = False
        self.batch_config_checkboxes: list[tuple[QCheckBox, SimulationConfig]] = []

        self._build_ui()

    def _build_ui(self) -> None:
        self.setStyleSheet(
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
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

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

        selection_row = QHBoxLayout()
        self.batch_select_all_btn = QPushButton("Select all")
        self.batch_select_all_btn.clicked.connect(lambda: self._set_all_batch_checkboxes(True))
        self.batch_select_none_btn = QPushButton("Select none")
        self.batch_select_none_btn.clicked.connect(lambda: self._set_all_batch_checkboxes(False))
        selection_row.addWidget(self.batch_select_all_btn)
        selection_row.addWidget(self.batch_select_none_btn)
        selection_row.addStretch()
        layout.addLayout(selection_row)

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

        run_row = QHBoxLayout()
        self.batch_run_btn = QPushButton("Run selected")
        self.batch_run_btn.clicked.connect(self._on_batch_run_clicked)
        self.batch_stop_btn = QPushButton("Stop")
        self.batch_stop_btn.clicked.connect(self._on_batch_stop_clicked)
        self.batch_stop_btn.setEnabled(False)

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
        run_row.addWidget(self.batch_stop_btn)
        run_row.addWidget(self.batch_progress, stretch=1)
        run_row.addWidget(self.batch_status)
        layout.addLayout(run_row)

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
        from pathlib import Path as _Path

        path_obj = _Path(yaml_path)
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
            group_checkbox = GroupCheckBox(f"{group_name} ({len(group_items)})")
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

            def _update_group_state(group_cb: QCheckBox, items: list[QCheckBox]) -> None:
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

            def _toggle_group(state: int, items: list[QCheckBox], group_cb: QCheckBox) -> None:
                # Ignore programmatic "PartiallyChecked" updates; react only to explicit Checked/Unchecked.
                state_enum = Qt.CheckState(state)
                if state_enum == Qt.CheckState.PartiallyChecked:
                    return
                checked = state_enum == Qt.CheckState.Checked
                for item in items:
                    with QSignalBlocker(item):
                        item.setChecked(checked)
                _update_group_state(group_cb, items)

            group_checkbox.setTristate(True)
            group_checkbox.stateChanged.connect(
                lambda state, items=group_item_checkboxes, group_cb=group_checkbox: _toggle_group(
                    state, items, group_cb
                )
            )
            for item in group_item_checkboxes:
                item.toggled.connect(
                    lambda _checked, group_cb=group_checkbox, items=group_item_checkboxes: _update_group_state(
                        group_cb, items
                    )
                )
            _update_group_state(group_checkbox, group_item_checkboxes)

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

        max_workers = self._get_max_workers()
        runtime_overrides = self._get_runtime_overrides()
        track_metrics = self._get_track_metrics()

        self.batch_run_btn.setEnabled(False)
        self.batch_stop_btn.setEnabled(True)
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

    def _on_batch_stop_clicked(self) -> None:
        if not self._batch_running:
            return
        self.batch_stop_btn.setEnabled(False)
        self.batch_status.setText("Stopping...")
        if hasattr(self, "batch_worker") and self.batch_worker is not None:
            self.batch_worker.stop()
        self._append_batch_log(
            "[INFO] Stop requested. Waiting active simulations to finish and saving partial results..."
        )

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
        self.batch_stop_btn.setEnabled(False)
        self.batch_load_btn.setEnabled(True)
        self.batch_browse_btn.setEnabled(True)
        self.batch_select_all_btn.setEnabled(True)
        self.batch_select_none_btn.setEnabled(True)
        if self.batch_manager.was_stopped():
            self.batch_status.setText("Stopped")
            self._append_batch_log("[INFO] Batch stopped. Partial results saved to CSV by BatchManager.")
        else:
            self.batch_status.setText("Done")
            self._append_batch_log("[INFO] Batch finished. Results saved to CSV by BatchManager.")

    @pyqtSlot(str)
    def _on_batch_error(self, message: str) -> None:
        self._batch_running = False
        self.batch_run_btn.setEnabled(True)
        self.batch_stop_btn.setEnabled(False)
        self.batch_load_btn.setEnabled(True)
        self.batch_browse_btn.setEnabled(True)
        self.batch_select_all_btn.setEnabled(True)
        self.batch_select_none_btn.setEnabled(True)
        self.batch_status.setText("Error")
        self._append_batch_log(f"[ERROR] Batch failed: {message}")

    def _append_batch_log(self, message: str) -> None:
        self._log(message)
