import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSlot
from PyQt6.QtWidgets import QFormLayout, QGridLayout, QLabel, QVBoxLayout, QWidget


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
