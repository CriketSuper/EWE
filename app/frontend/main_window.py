import contextlib
import sys
import traceback
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QModelIndex, Qt, QThread, QTimer, pyqtSlot
from PyQt6.QtGui import QCloseEvent, QFileSystemModel, QKeyEvent, QMouseEvent, QPen
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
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
from app.services.project_service import LocalProjectService
from app.services.simulation_service import LocalPythonSimulationService
from contracts.data_models import SimulationConfig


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
        batch_label = QLabel("Batch Simulator Area")
        batch_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.central_stack.addWidget(batch_label)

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

    def closeEvent(self, event: QCloseEvent) -> None:
        self.render_timer.stop()
        self.worker.stop()
        self.worker_thread.quit()
        self.worker_thread.wait()
        event.accept()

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
            print(f"Error in render_frame: {e}")
            traceback.print_exc()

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

    def stop_simulation(self) -> None:
        """Остановить (поставить на паузу) текущую симуляцию."""
        self.orchestrator.toggle_pause(True)
        self.statusBar().showMessage("Paused")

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
            print(f"Error handling key press: {e}")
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
