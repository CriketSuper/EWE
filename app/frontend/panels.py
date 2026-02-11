import contextlib
import locale
import multiprocessing
import os
import shlex
from pathlib import Path
from pyclbr import Class
from typing import Optional

import numpy as np
import pyqtgraph as pg
from PyQt6 import sip
from PyQt6.QtCore import QProcess, Qt, QTimer, pyqtSlot
from PyQt6.QtGui import QKeyEvent, QTextCursor
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.frontend.controls import handle_terminal_command
from contracts.data_models import MetricsConfig, SimulationConfig


class MainWindowTerminal(QWidget):
    def __init__(self, main_window: QMainWindow = None) -> None:
        super().__init__()
        self.main_window = main_window
        self.resize(800, 500)
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)
        self.layout.setSpacing(0)

        # Терминал
        self.terminal = TerminalWidget(main_window=self.main_window)
        self.layout.addWidget(self.terminal)

    def log_to_terminal(self, message: str) -> None:
        """Append `message` into the embedded terminal widget.

        Kept as a thin wrapper so callers don't need to access the
        terminal widget directly.
        """
        self.terminal.append_output(message)


class TerminalWidget(QTextEdit):
    def __init__(self, parent: QWidget = None, main_window: QMainWindow = None) -> None:
        super().__init__(parent)
        self.main_window = main_window
        self.cwd = str(Path(os.getcwd()))
        self.prompt = self._make_prompt()
        self._input_locked = False
        self._queue: list[str] = []
        self._process = QProcess(self)
        self._process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self._process.readyReadStandardOutput.connect(self._on_process_output)
        self._process.finished.connect(self._on_process_finished)
        preferred = locale.getpreferredencoding(False)
        self._encoding = preferred if preferred and "utf" in preferred.lower() else "cp866"
        self.setStyleSheet(
            "background-color: #1e1e1e; color: #cccccc; font-family: 'Consolas', monospace; font-size: 11pt;"
        )
        self.insertPlainText(self.prompt)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)

    def _make_prompt(self) -> str:
        return f"{self.cwd}> "

    def get_current_command(self) -> str:
        """Return the text entered after the last prompt."""
        curr_text = self.toPlainText()
        last_prompt_idx = curr_text.rfind(self.prompt)
        if last_prompt_idx != -1:
            return curr_text[last_prompt_idx + len(self.prompt) :].strip()
        return ""

    def append_output(self, text: str) -> None:
        """Append `text` into the terminal output area and re-print prompt."""
        self.moveCursor(QTextCursor.MoveOperation.End)
        if not self.toPlainText().endswith("\n"):
            self.insertPlainText("\n")
        self.insertPlainText(text)
        if not text.endswith("\n"):
            self.insertPlainText("\n")
        self.insertPlainText("\n")
        self._append_prompt()
        self.ensureCursorVisible()

    def _append_prompt(self) -> None:
        self.prompt = self._make_prompt()
        self.insertPlainText(self.prompt)
        self.ensureCursorVisible()

    def _on_process_output(self) -> None:
        data = bytes(self._process.readAllStandardOutput())
        if not data:
            return
        text = data.decode(self._encoding, errors="replace")
        self.moveCursor(QTextCursor.MoveOperation.End)
        self.insertPlainText(text)
        self.ensureCursorVisible()

    def _on_process_finished(self, exit_code: int, _status: QProcess.ExitStatus) -> None:
        if exit_code not in (0, None):
            self.moveCursor(QTextCursor.MoveOperation.End)
            self.insertPlainText(f"\n[exit {exit_code}]\n")
        self._input_locked = False
        if self._queue:
            next_cmd = self._queue.pop(0)
            self._start_system_command(next_cmd)
        else:
            if not self.toPlainText().endswith("\n"):
                self.insertPlainText("\n")
            self._append_prompt()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if self._handle_copy_paste(event):
            return
        if self._input_locked:
            return
        cursor = self.textCursor()

        if event.key() == Qt.Key.Key_Backspace:
            curr_text = self.toPlainText()
            last_prompt_pos = curr_text.rfind(self.prompt) + len(self.prompt)
            if cursor.position() <= last_prompt_pos:
                return

        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            command = self.get_current_command()
            self.execute_command(command)
            return

        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Up):
            curr_text = self.toPlainText()
            last_prompt_pos = curr_text.rfind(self.prompt) + len(self.prompt)
            if cursor.position() <= last_prompt_pos:
                return

        last_prompt_pos = self.toPlainText().rfind(self.prompt) + len(self.prompt)
        if cursor.position() < last_prompt_pos:
            cursor.movePosition(QTextCursor.MoveOperation.End)
            self.setTextCursor(cursor)

        super().keyPressEvent(event)

    def _handle_copy_paste(self, event: QKeyEvent) -> bool:
        if event.modifiers() == (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier):
            if event.key() == Qt.Key.Key_C:
                self.copy()
                return True
            if event.key() == Qt.Key.Key_V:
                self.moveCursor(QTextCursor.MoveOperation.End)
                self.paste()
                return True
        return False

    def execute_command(self, cmd: str) -> None:
        """Execute `cmd` entered by the user.

        Command parsing and dispatch is delegated to `handle_terminal_command`.
        """
        if not cmd:
            self.append_output("")
            return

        if cmd.lower() in ("clear", "cls"):
            self.clear()
            self._append_prompt()
            return

        # Delegate parsing/dispatch to controls handler
        response = handle_terminal_command(self.main_window, cmd)
        if response is not None:
            self.append_output(response)
            return

        if self._try_handle_cd(cmd):
            self.append_output("")
            return

        self._start_system_command(cmd)

    def _try_handle_cd(self, cmd: str) -> bool:
        parts = shlex.split(cmd, posix=False)
        if not parts:
            return False
        if parts[0].lower() != "cd":
            return False
        target = parts[1] if len(parts) > 1 else str(Path.home())
        try:
            next_path = Path(target)
            if not next_path.is_absolute():
                next_path = Path(self.cwd) / next_path
            next_path = next_path.resolve()
            if next_path.exists() and next_path.is_dir():
                self.cwd = str(next_path)
            else:
                self.append_output(f"[ERROR] Directory not found: {next_path}")
            return True
        except Exception as exc:
            self.append_output(f"[ERROR] {exc}")
            return True

    def _start_system_command(self, cmd: str) -> None:
        if self._process.state() != QProcess.ProcessState.NotRunning:
            self._queue.append(cmd)
            self.append_output(f"[INFO] Queued: {cmd}")
            return

        self._input_locked = True
        if not self.toPlainText().endswith("\n"):
            self.insertPlainText("\n")
        self._process.setWorkingDirectory(self.cwd)
        self._process.start("cmd.exe", ["/c", cmd])
class MonitoringPanel(QWidget):
    """
    Panel 'M': Shows real-time metrics from the simulation.
    """

    def __init__(self) -> None:
        super().__init__()
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(10, 10, 10, 10)
        self.layout.setSpacing(10)

        title = QLabel("LIVE METRICS")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-weight: bold; font-size: 14px; color: #cccccc;")
        self.layout.addWidget(title)

        # --- NUMERIC LABELS -------------------------------------------------
        self.metrics_form = QFormLayout()
        self.metrics_form.setSpacing(10)

        self.lbl_iteration = QLabel("0")
        self.lbl_density = QLabel("0.00%")
        self.lbl_entropy = QLabel("0.0000")
        self.lbl_active_cells = QLabel("0")

        self.metrics_form.addRow("Iteration:", self.lbl_iteration)
        # self.metrics_form.addRow("Density:", self.lbl_density)
        # self.metrics_form.addRow("Entropy:", self.lbl_entropy)
        # self.metrics_form.addRow("Active Cells:", self.lbl_active_cells)

        self.layout.addLayout(self.metrics_form)

        # --- HISTORY BUFFERS FOR PLOTS -------------------------------------
        self._history_limit = 500  # max points on each graph
        self._iters: list[int] = []
        self._density_hist: list[float] = []
        self._entropy_hist: list[float] = []
        self._active_hist: list[int] = []

        # --- PYQTGRAPH PLOTS ------------------------------------------------
        # Density plot
        self.density_plot = pg.PlotWidget()
        self.density_plot.setBackground("#101010")
        self.density_plot.setTitle("Density", color="#cccccc", size="11pt")
        self.density_plot.showGrid(x=True, y=True, alpha=0.2)
        self.density_plot.setLabel("left", "Density", units="%", color="#aaaaaa")
        self.density_plot.setLabel("bottom", "Iteration", color="#aaaaaa")
        self.density_curve = self.density_plot.plot(pen=pg.mkPen("#4CAF50", width=2))

        # Entropy plot
        self.entropy_plot = pg.PlotWidget()
        self.entropy_plot.setBackground("#101010")
        self.entropy_plot.setTitle("Entropy", color="#cccccc", size="11pt")
        self.entropy_plot.showGrid(x=True, y=True, alpha=0.2)
        self.entropy_plot.setLabel("left", "Shannon entropy", color="#aaaaaa")
        self.entropy_plot.setLabel("bottom", "Iteration", color="#aaaaaa")
        self.entropy_curve = self.entropy_plot.plot(pen=pg.mkPen("#FFC107", width=2))

        # Active cells plot
        self.active_plot = pg.PlotWidget()
        self.active_plot.setBackground("#101010")
        self.active_plot.setTitle("Active Cells", color="#cccccc", size="11pt")
        self.active_plot.showGrid(x=True, y=True, alpha=0.2)
        self.active_plot.setLabel("left", "Active cells", color="#aaaaaa")
        self.active_plot.setLabel("bottom", "Iteration", color="#aaaaaa")
        self.active_curve = self.active_plot.plot(pen=pg.mkPen("#03A9F4", width=2))

        # --- GRID LAYOUT FOR PLOTS (2x2) -----------------------------------
        plots_container = QWidget()
        grid = QGridLayout(plots_container)
        grid.setContentsMargins(0, 10, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)

        # Левый верх: Density, правый верх: Entropy
        grid.addWidget(self.density_plot, 0, 0)
        grid.addWidget(self.entropy_plot, 0, 1)

        # Нижний ряд: Active Cells на всю ширину
        grid.addWidget(self.active_plot, 1, 0, 1, 2)

        self.layout.addWidget(plots_container)

        self.layout.addStretch()

    @pyqtSlot(dict)
    def update_metrics(self, payload: dict) -> None:
        """Update labels with data from worker payload."""
        if not payload:
            return

        # Обновляем итерацию напрямую из payload
        iteration = int(payload.get("iteration", 0))
        self.lbl_iteration.setText(str(iteration))

        # Извлекаем метрики из payload
        metrics = payload.get("metrics", {}) or {}
        if metrics:
            # Density — процент активных клеток (0..1 -> 0..100%)
            density = float(metrics.get("density", 0.0))
            self.lbl_density.setText(f"{density:.2%}")

            # Entropy — Shannon entropy
            entropy = float(metrics.get("shannon_entropy", 0.0))
            self.lbl_entropy.setText(f"{entropy:.4f}")

            # Active cells — считаем по state, если он есть
            state = payload.get("state")
            if state is not None:
                active_count = int(np.sum(state))
            else:
                active_count = metrics.get("active_count")
                if active_count is None:
                    active_count = 0

            self.lbl_active_cells.setText(str(active_count))

            # --- UPDATE PLOTS ----------------------------------------------
            self._append_point(iteration, density * 100.0, entropy, active_count)

    def reset(self) -> None:
        """Clear numeric labels and plot history (used on simulation reset)."""
        # Labels
        self.lbl_iteration.setText("0")
        self.lbl_density.setText("0.00%")
        self.lbl_entropy.setText("0.0000")
        self.lbl_active_cells.setText("0")

        # History buffers
        self._iters.clear()
        self._density_hist.clear()
        self._entropy_hist.clear()
        self._active_hist.clear()

        # Clear curves
        self.density_curve.setData([], [])
        self.entropy_curve.setData([], [])
        self.active_curve.setData([], [])

    def _append_point(self, iteration: int, density_pct: float, entropy: float, active_count: int) -> None:
        """Append new point to history buffers and refresh PyQtGraph curves."""
        self._iters.append(iteration)
        self._density_hist.append(density_pct)
        self._entropy_hist.append(entropy)
        self._active_hist.append(active_count)

        # Ограничиваем длину истории, чтобы графики не разрастались бесконечно
        if len(self._iters) > self._history_limit:
            self._iters = self._iters[-self._history_limit :]
            self._density_hist = self._density_hist[-self._history_limit :]
            self._entropy_hist = self._entropy_hist[-self._history_limit :]
            self._active_hist = self._active_hist[-self._history_limit :]

        x = self._iters
        self.density_curve.setData(x, self._density_hist)
        self.entropy_curve.setData(x, self._entropy_hist)
        self.active_curve.setData(x, self._active_hist)


class SettingsPanel(QWidget):
    """
    Panel 'S': Context-sensitive settings.
    """

    def __init__(self, main_window: QMainWindow = None) -> None:
        super().__init__()
        self.main_window = main_window  # Передаём ссылку на класс главного окна
        # Разрешаем редактирование конфигурации только до первого запуска
        # или после Clear (когда симуляция сброшена)
        self._allow_config_edit = True

        # Главный вертикальный компоновщик для всего виджета
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(10, 10, 10, 10)  # Добавляем отступы как в MonitoringPanel
        self.layout.setSpacing(10)

        # Title Label (как в MonitoringPanel)
        self.title_label = QLabel("SETTINGS")  # Placeholder title
        self.title_label.setAlignment(
            Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignCenter
        )  # Выравнивание по левому краю и верху
        self.title_label.setStyleSheet("font-weight: bold; font-size: 14px; color: #cccccc;")
        self.layout.addWidget(self.title_label)

        # Контейнер для прокручиваемого контента
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.Shape.NoFrame)

        self.content_widget = QWidget()
        self.content_layout = QVBoxLayout(self.content_widget)
        self.content_layout.setContentsMargins(0, 0, 0, 0)  # Отступы уже есть в главном Layout
        self.content_layout.setSpacing(15)
        # Добавляем растяжение в конце контент-лейаута, чтобы все прижималось вверх
        self.content_layout.addStretch()
        if hasattr(self, "_ui_sync_timer"):
            self._ui_sync_timer.start(250)

        self.scroll.setWidget(self.content_widget)
        self.layout.addWidget(self.scroll)
        # Убираем addStretch() из главного лейаута, т.к. оно внутри content_layout

        # Initial placeholder
        self.update_context("Visual Simulator")

        self._config_field_names = [
            "input_key",
            "input_grid_size",
            "input_local_k",
            "input_chaos_k",
            "input_chaos_prob",
            "input_reciprocity",
            "input_birth_nums",
            "input_survive_min",
            "input_survive_max",
        ]

        # Periodically sync buttons with orchestrator state (pause/run)
        self._ui_sync_timer = QTimer(self)
        self._ui_sync_timer.timeout.connect(self._sync_sim_controls_state)
        self._ui_sync_timer.start(250)

    def show_placeholder(self, text: str) -> None:
        if hasattr(self, "_ui_sync_timer"):
            self._ui_sync_timer.stop()
        self.clear_content()
        lbl = QLabel(text)
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setStyleSheet("color: #777;")
        # Вставляем заглушку перед растяжителем addStretch()
        self.content_layout.insertWidget(self.content_layout.count() - 1, lbl)

    def clear_content(self) -> None:
        """Clear all widgets from the content layout."""
        # Удаляем все виджеты, кроме последнего элемента (который является addStretch())
        while self.content_layout.count() > 1:
            child = self.content_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()
        for name in getattr(self, "_config_field_names", []):
            if hasattr(self, name):
                setattr(self, name, None)
        for name in ("btn_start_stop", "btn_clear", "sim_status"):
            if hasattr(self, name):
                setattr(self, name, None)

    def update_context(self, context_name: str) -> None:
        """Обновление контекста боковой панели"""
        self.clear_content()

        # Обновляем заголовок в шапке, а не в контенте
        self.title_label.setText(f"{context_name.upper()} SETTINGS")

        context_map = {
            "Visual Simulator": self._add_visual_settings,
            "Batch-simulator": self._add_batch_settings,
            "Deep-analysis": self._add_analysis_settings,
            "Yaml-editor": self._add_yaml_settings,
        }

        context_map[context_name]()
        self.content_layout.addStretch()

    def _parse_int_list(self, text: str) -> list[int]:
        """Parse comma/space-separated ints (e.g. '3' or '2,3,4')."""
        raw = text.replace(",", " ").strip()
        if not raw:
            return []
        parts = [p for p in raw.split(" ") if p.strip()]
        return [int(p) for p in parts]

    def _build_simulation_config_from_form(self) -> SimulationConfig:
        """
        Собирает SimulationConfig из полей формы Visual Simulator.

        Поля UI маппятся на dataclass:
        - chaos_k -> nonlocal_k
        - chaos_probability -> nonlocal_prob
        - birth_nums/survive_min/survive_max -> rules
        """
        key = self.input_key.text().strip() or "ScanCL"
        grid_size = int(self.input_grid_size.value())
        local_k = int(self.input_local_k.value())
        chaos_k = int(self.input_chaos_k.value())
        chaos_probability = float(self.input_chaos_prob.value())
        reciprocity_f = float(self.input_reciprocity.value())

        birth_nums = self._parse_int_list(self.input_birth_nums.text())
        if not birth_nums:
            birth_nums = [3]

        survive_min = int(self.input_survive_min.value())
        survive_max = int(self.input_survive_max.value())
        if survive_max < survive_min:
            survive_min, survive_max = survive_max, survive_min

        rules = {
            "birth": tuple(birth_nums),
            "survive": tuple(range(survive_min, survive_max + 1)),
        }

        return SimulationConfig(
            key=key,
            grid_size=grid_size,
            local_k=local_k,
            nonlocal_k=chaos_k,
            nonlocal_prob=chaos_probability,
            reciprocity_f=reciprocity_f,
            rules=rules,
        )

    def _on_start_simulation_clicked(self) -> None:
        if not self.main_window:
            return
        try:
            # Toggle Start/Stop
            if not getattr(self, "_sim_running", False):
                # Если симуляция уже настроена (есть config), то это Resume, а не новый запуск.
                orchestrator = getattr(self.main_window, "orchestrator", None)
                has_existing_sim = bool(getattr(orchestrator, "config", None))

                if has_existing_sim:
                    # Resume without resetting
                    if hasattr(self.main_window, "resume_simulation"):
                        self.main_window.resume_simulation()
                    else:
                        # Fallback: напрямую снимаем паузу
                        orchestrator.toggle_pause(False)
                    current_key = getattr(orchestrator.config, "key", "Simulation")
                    current_grid = getattr(orchestrator.config, "grid_size", "?")
                    self.sim_status.setText(f"Resumed: {current_key} | grid={current_grid}")
                    # Симуляция уже создана — конфиг больше не редактируем
                    self._allow_config_edit = False
                else:
                    # Новый запуск: собираем конфиг из формы и делаем setup_simulation
                    config = self._build_simulation_config_from_form()
                    self.main_window.start_simulation_from_config(config)
                    self.sim_status.setText(f"Started: {config.key} | grid={config.grid_size}")
                    # После первого запуска блокируем поля конфига
                    self._allow_config_edit = False

                self._sim_running = True
                if hasattr(self, "btn_start_stop"):
                    self.btn_start_stop.setText("Stop")
                    self.btn_start_stop.setStyleSheet(
                        "background: rgba(255, 92, 92, 0.18);"
                        "border: 1px solid rgba(255, 92, 92, 0.35);"
                        "border-radius: 8px;"
                        "padding: 8px 10px;"
                        "color: #e6e6e6;"
                        "font-weight: 600;"
                    )
            else:
                # Stop = pause the orchestrator
                if hasattr(self.main_window, "stop_simulation"):
                    self.main_window.stop_simulation()
                self._sim_running = False
                if hasattr(self, "btn_start_stop"):
                    self.btn_start_stop.setText("Start")
                    self.btn_start_stop.setStyleSheet("")  # fallback to group stylesheet
                self.sim_status.setText("Stopped (paused)")
                # На паузе конфиг всё равно не редактируем (только через Clear)
                self._allow_config_edit = False
            self._sync_sim_controls_state()
        except Exception as e:
            # Не падаем: показываем ошибку прямо в панели
            self.sim_status.setText(f"Error: {e}")

    def _on_clear_simulation_clicked(self) -> None:
        """Полностью очищает текущую симуляцию (доступно только на паузе)."""
        if not self.main_window:
            return
        try:
            orchestrator = getattr(self.main_window, "orchestrator", None)
            if orchestrator is None:
                return
            # Разрешаем clear только на паузе
            if not getattr(orchestrator, "is_paused", True):
                self.sim_status.setText("Pause before Clear")
                return
            if hasattr(self.main_window, "clear_simulation"):
                self.main_window.clear_simulation()
            else:
                # Fallback: хотя бы снимем config
                orchestrator.config = None

            # UI state
            self._sim_running = False
            self._allow_config_edit = True
            if hasattr(self, "btn_start_stop"):
                self.btn_start_stop.setText("Start")
                self.btn_start_stop.setStyleSheet("")
            self.sim_status.setText("Cleared")
            self._sync_sim_controls_state()
        except Exception as e:
            self.sim_status.setText(f"Error: {e}")

    def _apply_start_button_style(self, is_running: bool) -> None:
        """Единое место, где задаём текст/цвет кнопки Start/Stop."""
        if not hasattr(self, "btn_start_stop"):
            return
        if self.btn_start_stop is None or sip.isdeleted(self.btn_start_stop):
            return

        if is_running:
            self.btn_start_stop.setText("Stop")
            # Красный стиль для Stop
            self.btn_start_stop.setStyleSheet(
                "background: rgba(255, 92, 92, 0.18);"
                "border: 1px solid rgba(255, 92, 92, 0.35);"
                "border-radius: 8px;"
                "padding: 8px 10px;"
                "color: #e6e6e6;"
                "font-weight: 600;"
            )
        else:
            self.btn_start_stop.setText("Start")
            # Пустая строка = используем стиль группы (синий по умолчанию)
            self.btn_start_stop.setStyleSheet("")

    def _sync_sim_controls_state(self) -> None:
        """Держит Start/Stop/Clear в соответствии с состоянием orchestrator."""
        if not self.main_window:
            return
        orchestrator = getattr(self.main_window, "orchestrator", None)
        if orchestrator is None:
            return

        sim_exists = bool(getattr(orchestrator, "config", None))
        is_paused = bool(getattr(orchestrator, "is_paused", True))

        # Если симуляции нет — это режим "первого запуска": конфиг редактируем
        if not sim_exists:
            self._allow_config_edit = True

        # Блокировка/разблокировка полей конфига:
        # - редактирование разрешено только ДО первого запуска или ПОСЛЕ Clear
        for name in getattr(self, "_config_field_names", []):
            w = getattr(self, name, None)
            if w is None or sip.isdeleted(w):
                continue
            try:
                w.setEnabled(self._allow_config_edit)
            except RuntimeError:
                # Widget already deleted by Qt; ignore stale reference.
                continue

        # Clear доступен только если симуляция есть и она на паузе
        if hasattr(self, "btn_clear") and self.btn_clear is not None and not sip.isdeleted(self.btn_clear):
            with contextlib.suppress(RuntimeError):
                self.btn_clear.setEnabled(sim_exists and is_paused)

        # Если симуляции нет — всегда Start
        if not sim_exists:
            self._sim_running = False
            self._apply_start_button_style(is_running=False)
            return

        # Если симуляция есть:
        # - paused => Start (resume)
        # - running => Stop
        if is_paused:
            self._sim_running = False
            self._apply_start_button_style(is_running=False)
        else:
            self._sim_running = True
            self._apply_start_button_style(is_running=True)

    def _add_visual_settings(self) -> None:
        group = QGroupBox("Run configuration")
        group.setStyleSheet(
            """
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
			QLabel { color: #cccccc; }
			QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
				background: rgba(255,255,255,0.06);
				border: 1px solid rgba(255,255,255,0.10);
				border-radius: 6px;
				padding: 6px 8px;
				min-height: 26px;
				color: #e6e6e6;
			}
			QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
				border: 1px solid rgba(92, 185, 255, 0.55);
			}
			QPushButton {
				background: rgba(92, 185, 255, 0.18);
				border: 1px solid rgba(92, 185, 255, 0.35);
				border-radius: 8px;
				padding: 8px 10px;
				color: #e6e6e6;
				font-weight: 600;
			}
			QPushButton:hover { background: rgba(92, 185, 255, 0.26); }
			QPushButton:pressed { background: rgba(92, 185, 255, 0.34); }
			"""
        )

        form = QFormLayout()
        # Применяем выравнивание по левому краю для меток формы
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(10)
        group.setLayout(form)

        # Создаем выпадающий список
        self.mode_selector = QComboBox()
        self.mode_selector.addItems(["Default", "Activity map", "Web-Topology", "Edit"])

        # Подключаем обработчик
        self.mode_selector.currentIndexChanged.connect(
            lambda index: self.main_window._on_show_mode_changed(self.mode_selector.itemText(index))
        )

        self.mode_selector.setToolTip("How to render the simulation view")
        form.addRow("View mode", self.mode_selector)

        # --- Simulation start form (без YAML) ---
        self._sim_running = False
        self.input_key = QLineEdit("ScanCL")
        self.input_key.setPlaceholderText("Experiment key (e.g. ScanCL)")
        self.input_key.setToolTip("Used as SimulationConfig.key")

        self.input_grid_size = QSpinBox()
        self.input_grid_size.setRange(8, 4096)
        self.input_grid_size.setValue(128)
        self.input_grid_size.setToolTip("Grid side length (NxN)")

        self.input_local_k = QSpinBox()
        self.input_local_k.setRange(0, 256)
        self.input_local_k.setValue(8)
        self.input_local_k.setToolTip("Local neighborhood degree (local_k)")

        self.input_chaos_k = QSpinBox()
        self.input_chaos_k.setRange(0, 256)
        self.input_chaos_k.setValue(0)
        self.input_chaos_k.setToolTip("Non-local links count (mapped to nonlocal_k)")

        self.input_chaos_prob = QDoubleSpinBox()
        self.input_chaos_prob.setRange(0.0, 1.0)
        self.input_chaos_prob.setSingleStep(0.05)
        self.input_chaos_prob.setDecimals(3)
        self.input_chaos_prob.setValue(0.0)
        self.input_chaos_prob.setToolTip("Probability for non-local links (mapped to nonlocal_prob)")

        self.input_reciprocity = QDoubleSpinBox()
        self.input_reciprocity.setRange(0.0, 1.0)
        self.input_reciprocity.setSingleStep(0.05)
        self.input_reciprocity.setDecimals(3)
        self.input_reciprocity.setValue(0.8)
        self.input_reciprocity.setToolTip("Reciprocity factor (0..1)")

        self.input_birth_nums = QLineEdit("3")
        self.input_birth_nums.setPlaceholderText("e.g. 3  |  3,6")
        self.input_birth_nums.setToolTip("Birth numbers list (comma/space-separated)")

        self.input_survive_min = QSpinBox()
        self.input_survive_min.setRange(0, 32)
        self.input_survive_min.setValue(2)
        self.input_survive_min.setToolTip("Survive range start (inclusive)")

        self.input_survive_max = QSpinBox()
        self.input_survive_max.setRange(0, 32)
        self.input_survive_max.setValue(3)
        self.input_survive_max.setToolTip("Survive range end (inclusive)")

        # Make inputs align nicely
        for w in (
            self.mode_selector,
            self.input_key,
            self.input_grid_size,
            self.input_local_k,
            self.input_chaos_k,
            self.input_chaos_prob,
            self.input_reciprocity,
            self.input_birth_nums,
            self.input_survive_min,
            self.input_survive_max,
        ):
            w.setMinimumWidth(180)

        # Section headers inside the form
        lbl_topology = QLabel("Topology")
        lbl_topology.setStyleSheet("color: #9ad1ff; font-weight: 600; padding-top: 4px;")
        form.addRow(lbl_topology, QLabel(""))

        form.addRow("Key", self.input_key)
        form.addRow("Grid size", self.input_grid_size)
        form.addRow("Local k", self.input_local_k)
        form.addRow("Chaos k", self.input_chaos_k)
        form.addRow("Chaos probability", self.input_chaos_prob)
        form.addRow("Reciprocity f", self.input_reciprocity)

        lbl_rules = QLabel("Rules")
        lbl_rules.setStyleSheet("color: #9ad1ff; font-weight: 600; padding-top: 10px;")
        form.addRow(lbl_rules, QLabel(""))

        form.addRow("Birth nums", self.input_birth_nums)
        form.addRow("Survive min", self.input_survive_min)
        form.addRow("Survive max", self.input_survive_max)

        self.btn_start_stop = QPushButton("Start")
        self.btn_start_stop.clicked.connect(self._on_start_simulation_clicked)
        self.btn_start_stop.setToolTip("Setup + start simulation with current parameters")
        form.addRow(self.btn_start_stop)

        self.btn_clear = QPushButton("Clear")
        self.btn_clear.setToolTip("Clear simulation state (available only when paused)")
        self.btn_clear.setEnabled(False)
        self.btn_clear.clicked.connect(self._on_clear_simulation_clicked)
        form.addRow(self.btn_clear)

        self.sim_status = QLabel("")
        self.sim_status.setStyleSheet("color: #777;")
        form.addRow(self.sim_status)

        # Initial sync once widgets exist
        self._sync_sim_controls_state()

        # Вставляем группу перед растяжителем
        self.content_layout.insertWidget(self.content_layout.count() - 1, group)

    def _add_batch_settings(self) -> None:
        group = QGroupBox("Batch Performance")
        group.setStyleSheet(
            """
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
			QLabel { color: #cccccc; }
			QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
				background: rgba(255,255,255,0.06);
				border: 1px solid rgba(255,255,255,0.10);
				border-radius: 6px;
				padding: 6px 8px;
				min-height: 26px;
				color: #e6e6e6;
			}
			QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
				border: 1px solid rgba(92, 185, 255, 0.55);
			}
			QPushButton {
				background: rgba(92, 185, 255, 0.18);
				border: 1px solid rgba(92, 185, 255, 0.35);
				border-radius: 8px;
				padding: 8px 10px;
				color: #e6e6e6;
				font-weight: 600;
			}
			QPushButton:hover { background: rgba(92, 185, 255, 0.26); }
			QPushButton:pressed { background: rgba(92, 185, 255, 0.34); }
			"""
        )

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(10)
        group.setLayout(form)

        cpu_count = multiprocessing.cpu_count()
        self._batch_cpu_count = cpu_count

        self.batch_max_workers = QSpinBox()
        self.batch_max_workers.setRange(1, cpu_count)
        self.batch_max_workers.setValue(min(cpu_count, 8))
        self.batch_max_workers.setToolTip("Max worker processes for batch run")

        self.batch_use_all_cores = QCheckBox("Use all cores")
        self.batch_use_all_cores.setChecked(False)

        def _toggle_all_cores(checked: bool) -> None:
            self.batch_max_workers.setEnabled(not checked)
            if checked:
                self.batch_max_workers.setValue(cpu_count)

        self.batch_use_all_cores.toggled.connect(_toggle_all_cores)

        form.addRow("CPU cores", QLabel(str(cpu_count)))
        form.addRow("Max workers", self.batch_max_workers)
        form.addRow("", self.batch_use_all_cores)

        self.content_layout.insertWidget(self.content_layout.count() - 1, group)

        runtime_group = QGroupBox("Batch Runtime")
        runtime_group.setStyleSheet(group.styleSheet())
        runtime_form = QFormLayout()
        runtime_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        runtime_form.setHorizontalSpacing(12)
        runtime_form.setVerticalSpacing(10)
        runtime_group.setLayout(runtime_form)

        runtime_defaults = SimulationConfig().runtime

        self.batch_max_iterations = QSpinBox()
        self.batch_max_iterations.setRange(1, 10_000_000)
        self.batch_max_iterations.setValue(int(runtime_defaults.max_iterations))
        self.batch_max_iterations.setToolTip("Max iterations for batch run")

        self.batch_max_history_size = QSpinBox()
        self.batch_max_history_size.setRange(1, 10_000_000)
        self.batch_max_history_size.setValue(int(runtime_defaults.max_history_size))
        self.batch_max_history_size.setToolTip("MAX_HISTORY_SIZE for batch run")

        self.batch_metrics_interval = QSpinBox()
        self.batch_metrics_interval.setRange(1, 1_000_000)
        self.batch_metrics_interval.setValue(int(runtime_defaults.metrics_interval))
        self.batch_metrics_interval.setToolTip("METRICS_INTERVAL for batch run")

        runtime_form.addRow("Max iterations", self.batch_max_iterations)
        runtime_form.addRow("MAX_HISTORY_SIZE", self.batch_max_history_size)
        runtime_form.addRow("METRICS_INTERVAL", self.batch_metrics_interval)

        self.content_layout.insertWidget(self.content_layout.count() - 1, runtime_group)

        metrics_group = QGroupBox("TRACK_METRICS")
        metrics_group.setStyleSheet(group.styleSheet())
        metrics_layout = QVBoxLayout(metrics_group)
        metrics_layout.setContentsMargins(10, 6, 10, 6)
        metrics_layout.setSpacing(6)

        self.batch_metrics_checkboxes: list[tuple[str, QCheckBox]] = []
        for metric_name in MetricsConfig().active_metrics:
            checkbox = QCheckBox(metric_name)
            checkbox.setChecked(True)
            metrics_layout.addWidget(checkbox)
            self.batch_metrics_checkboxes.append((metric_name, checkbox))

        self.content_layout.insertWidget(self.content_layout.count() - 1, metrics_group)

    def _add_analysis_settings(self) -> None:
        group = QGroupBox("Analysis Tools")
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.addRow("Method:", QLabel("Mutual Information"))
        form.addRow("Depth:", QLabel("128 steps"))
        group.setLayout(form)
        self.content_layout.insertWidget(self.content_layout.count() - 1, group)

    def _add_yaml_settings(self) -> None:
        group = QGroupBox("Yaml Tools")
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.addRow("Method:", QLabel("Mutual Information"))
        form.addRow("Depth:", QLabel("128 steps"))
        group.setLayout(form)
        self.content_layout.insertWidget(self.content_layout.count() - 1, group)

        """
		Это то, что накодила гемини, вдруг потом пригодяться функции, чтобы с 0 не писать

		if context_name == "Visual Simulator":
			self._add_visual_settings()
		elif context_name == "Batch-simulator":
			self._add_batch_settings()
		elif context_name == "Deep-analysis":
			self._add_analysis_settings()
		else:
			self.show_placeholder(f"No settings for {context_name}")

		self.content_layout.addStretch()
		"""
