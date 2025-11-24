from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QLabel,
    QFormLayout,
    QGroupBox,
    QScrollArea,
)
from PyQt6.QtCore import Qt, pyqtSlot


class MonitoringPanel(QWidget):
    """
    Panel 'M': Shows real-time metrics from the simulation.
    """

    def __init__(self):
        super().__init__()
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(10, 10, 10, 10)
        self.layout.setSpacing(10)

        title = QLabel("LIVE METRICS")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-weight: bold; font-size: 14px; color: #cccccc;")
        self.layout.addWidget(title)

        # Metrics container
        self.metrics_form = QFormLayout()
        self.metrics_form.setSpacing(10)

        # Define metrics labels
        self.lbl_iteration = QLabel("0")
        self.lbl_density = QLabel("0.00%")
        self.lbl_entropy = QLabel("0.00")
        self.lbl_active_cells = QLabel("0")

        self.metrics_form.addRow("Iteration:", self.lbl_iteration)
        self.metrics_form.addRow("Density:", self.lbl_density)
        self.metrics_form.addRow("Entropy:", self.lbl_entropy)
        self.metrics_form.addRow("Active Cells:", self.lbl_active_cells)

        self.layout.addLayout(self.metrics_form)
        self.layout.addStretch()

    @pyqtSlot(dict)
    def update_metrics(self, payload: dict) -> None:
        """Update labels with data from worker payload."""
        if not payload:
            return

        self.lbl_iteration.setText(str(payload.get("iteration", 0)))

        metrics = payload.get("metrics", {})
        if metrics:
            self.lbl_density.setText(f"{metrics.get('density', 0):.2%}")
            self.lbl_entropy.setText(f"{metrics.get('entropy', 0):.4f}")
            self.lbl_active_cells.setText(str(metrics.get("active_count", 0)))


class SettingsPanel(QWidget):
    """
    Panel 'S': Context-sensitive settings.
    """

    def __init__(self):
        super().__init__()
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.Shape.NoFrame)

        self.content_widget = QWidget()
        self.content_layout = QVBoxLayout(self.content_widget)
        self.content_layout.setContentsMargins(10, 10, 10, 10)
        self.content_layout.setSpacing(15)

        self.scroll.setWidget(self.content_widget)
        self.layout.addWidget(self.scroll)

        # Initial placeholder
        self.show_placeholder("Select a tool to view settings.")

    def show_placeholder(self, text: str) -> None:
        self.clear_content()
        lbl = QLabel(text)
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setStyleSheet("color: #777;")
        self.content_layout.addWidget(lbl)

    def clear_content(self) -> None:
        """Clear all widgets from the content layout."""
        while self.content_layout.count():
            child = self.content_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

    def update_context(self, context_name: str) -> None:
        """Update settings based on the active tab."""
        self.clear_content()

        title = QLabel(f"{context_name} SETTINGS")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # Removed margin-bottom to avoid potential layout issues, relying on layout spacing
        title.setStyleSheet("font-weight: bold; font-size: 14px; color: #cccccc;")
        self.content_layout.addWidget(title)

        if context_name == "Visual Simulator":
            self._add_visual_settings()
        elif context_name == "Batch-simulator":
            self._add_batch_settings()
        elif context_name == "Deep-analysis":
            self._add_analysis_settings()
        else:
            self.show_placeholder(f"No settings for {context_name}")

        self.content_layout.addStretch()

    def _add_visual_settings(self) -> None:
        group = QGroupBox("Simulation Parameters")
        form = QFormLayout()
        form.addRow("Grid Size:", QLabel("64x64"))
        form.addRow("Speed:", QLabel("30 FPS"))
        group.setLayout(form)
        self.content_layout.addWidget(group)

    def _add_batch_settings(self) -> None:
        group = QGroupBox("Batch Configuration")
        form = QFormLayout()
        form.addRow("Batch Size:", QLabel("100"))
        form.addRow("Output:", QLabel("CSV"))
        group.setLayout(form)
        self.content_layout.addWidget(group)

    def _add_analysis_settings(self) -> None:
        group = QGroupBox("Analysis Tools")
        form = QFormLayout()
        form.addRow("Method:", QLabel("Mutual Information"))
        form.addRow("Depth:", QLabel("128 steps"))
        group.setLayout(form)
        self.content_layout.addWidget(group)
