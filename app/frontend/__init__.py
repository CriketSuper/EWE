"""Frontend package for EWE application.

This module makes `app.frontend` a proper package and exposes
the main public symbols used by the application.
"""

from .main_window import MainWindow  # re-export for convenience
from .panels import DeepAnalysisView, MainWindowTerminal, MonitoringPanel, SettingsPanel
from .widgets import BatchSimulatorView, SimulationView

__all__ = [
    "MainWindow",
    "DeepAnalysisView",
    "MainWindowTerminal",
    "MonitoringPanel",
    "SettingsPanel",
    "SimulationView",
    "BatchSimulatorView",
]
