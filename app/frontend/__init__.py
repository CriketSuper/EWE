"""Frontend package for EWE application.

This module makes `app.frontend` a proper package and exposes
the main public symbols used by the application.
"""

from .main_window import MainWindow  # re-export for convenience

__all__ = ["MainWindow"]
