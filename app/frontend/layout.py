"""Layout helper functions for app.frontend.MainWindow.

These functions extract UI-building responsibilities from
`main_window.py` to keep the main window focused on orchestration.
Each function accepts the `main_window` instance and sets/returns
widgets as needed.
"""

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFileSystemModel
from PyQt6.QtWidgets import (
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

from app.frontend.panels import MainWindowTerminal


def create_menu_bar(main_window: QMainWindow) -> None:
    menu = main_window.menuBar()

    file_menu = menu.addMenu("File")
    open_project_action = file_menu.addAction("Open Folder...")
    open_project_action.triggered.connect(main_window.open_project_dialog)

    menu.addMenu("Edit")
    menu.addMenu("View")
    menu.addMenu("Community")


def create_top_toolbar(main_window: QMainWindow, parent_layout: QVBoxLayout) -> None:
    toolbar_frame = QFrame()
    toolbar_frame.setFixedHeight(45)
    toolbar_frame.setStyleSheet(main_window.load_style("toolbar_frame.qss"))

    toolbar_layout = QHBoxLayout(toolbar_frame)
    toolbar_layout.setContentsMargins(10, 0, 10, 0)
    toolbar_layout.setSpacing(10)

    tabs_config = [
        ("Visual Simulator", "#4287f5"),
        ("Batch-simulator", "#4287f5"),
        ("Deep-analysis", "#4287f5"),
        ("Yaml-editor", "#4287f5"),
    ]

    for text, color in tabs_config:
        btn = QPushButton(text)
        btn.setCheckable(True)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setStyleSheet(main_window.load_style("tab_btn.qss", color=color))
        if text == "Visual Simulator":
            btn.setChecked(True)

        index = tabs_config.index((text, color))
        btn.clicked.connect(lambda checked, idx=index: main_window.switch_tab(idx))
        toolbar_layout.addWidget(btn)
        main_window.tabs_btns.append(btn)

    toolbar_layout.addStretch()

    for txt in ["Close", "Load", "Save"]:
        btn = QPushButton(txt)
        btn.setFixedSize(40, 30)
        btn.setStyleSheet(main_window.load_style("little_btns.qss"))
        btn.setVisible(False)
        toolbar_layout.addWidget(btn)
        main_window.yaml_control.append(btn)

        if txt == "Load":
            btn.clicked.connect(main_window.load_yaml_config)
        elif txt == "Close":
            btn.clicked.connect(main_window.close_current_yaml)
        else:
            btn.clicked.connect(main_window.save_yaml_config)

    parent_layout.addWidget(toolbar_frame)

    mode_combo = QComboBox()
    mode_combo.addItems(["Mode: Debug", "Mode: Release"])
    mode_combo.setStyleSheet(main_window.load_style("mode_combo.qss"))
    toolbar_layout.addWidget(mode_combo)

    for txt in ["S/M"]:
        btn = QPushButton(txt)
        btn.setFixedSize(30, 30)
        btn.setStyleSheet(main_window.load_style("little_btns.qss"))
        toolbar_layout.addWidget(btn)

        if txt == "S/M":
            btn.clicked.connect(main_window.toggle_settings_panel)

    parent_layout.addWidget(toolbar_frame)


def create_activity_bar(main_window: QMainWindow) -> QFrame:
    strip = QFrame()
    strip.setFixedWidth(50)
    strip.setStyleSheet(main_window.load_style("strip.qss"))

    layout = QVBoxLayout(strip)
    layout.setContentsMargins(5, 10, 5, 10)
    layout.setSpacing(10)

    top_buttons = ["L", "S", "G", "E", "N", "ML"]
    for txt in top_buttons:
        btn = QPushButton(txt)
        btn.setFixedSize(40, 40)
        btn.setStyleSheet(main_window.load_style("top_btns.qss"))
        btn.setCheckable(True)
        if txt == "L":
            btn.setChecked(True)
        layout.addWidget(btn)

    layout.addStretch()

    bottom_label = QLabel("PRJ")
    bottom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    bottom_label.setStyleSheet(main_window.load_style("bottom_label.qss"))
    layout.addWidget(bottom_label)

    return strip


def create_file_tree(main_window: QMainWindow) -> QWidget:
    container = QWidget()
    layout = QVBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)

    main_window.project_stack = QStackedWidget()

    main_window.empty_view = QWidget()
    empty_layout = QVBoxLayout(main_window.empty_view)

    main_window.open_project_btn = QPushButton("Open Folder")
    main_window.open_project_btn.setStyleSheet(main_window.load_style("open_folder.qss"))
    main_window.open_project_btn.setCursor(Qt.CursorShape.PointingHandCursor)
    main_window.open_project_btn.clicked.connect(main_window.open_project_dialog)

    empty_layout.addWidget(main_window.open_project_btn, alignment=Qt.AlignmentFlag.AlignTop)
    empty_layout.addStretch()

    main_window.project_stack.addWidget(main_window.empty_view)

    main_window.real_tree = QTreeView()
    main_window.file_model = QFileSystemModel()

    main_window.real_tree.setModel(main_window.file_model)
    main_window.real_tree.hideColumn(1)
    main_window.real_tree.hideColumn(2)
    main_window.real_tree.hideColumn(3)
    main_window.real_tree.setHeaderHidden(True)

    if hasattr(main_window, "load_style"):
        main_window.real_tree.setStyleSheet(main_window.load_style("tree.qss"))

    main_window.real_tree.doubleClicked.connect(main_window.on_file_double_clicked)
    main_window.real_tree.clicked.connect(main_window.on_file_single_clicked)

    main_window.project_stack.addWidget(main_window.real_tree)
    main_window.project_stack.setCurrentIndex(0)

    layout.addWidget(main_window.project_stack)

    return container


def create_terminal(main_window: QMainWindow) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)

    header = QLabel("TERMINAL")
    header.setFixedHeight(25)
    header.setStyleSheet(main_window.load_style("header.qss"))

    main_window.console = MainWindowTerminal(main_window=main_window)

    layout.addWidget(header)
    layout.addWidget(main_window.console)
    return widget
