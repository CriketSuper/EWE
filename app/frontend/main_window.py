import sys
from pathlib import Path
from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QLabel,
    QTreeWidget,
    QTreeWidgetItem,
    QTextEdit,
    QSplitter,
    QFrame,
    QComboBox,
    QHeaderView,
    QStackedWidget,
    QTreeView,
    QFileDialog,
    QTreeWidget,
    QTreeWidgetItem,
    QPlainTextEdit,
)
from PyQt6.QtCore import Qt, QThread, pyqtSlot
from PyQt6.QtGui import QFont, QColor, QPalette, QFileSystemModel


# Ensure we can import from app root
root_dir = Path(__file__).resolve().parent.parent.parent
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))

from app.config import settings
from app.backend.worker import SimulationWorker
from app.backend.orchestrator import SimulationOrchestrator
from app.services.simulation_service import LocalPythonSimulationService
from app.services.analysis_service import LocalPythonAnalysisService
from app.services.project_service import LocalProjectService
from app.frontend.panels import SettingsPanel, MonitoringPanel


class ModernDarkWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.theme_path = settings.paths.BASE_DIR / "app/frontend/src/styles" / settings.gui.BASE_THEME
        self.setWindowTitle(settings.info.APP_NAME)
        self.resize(*settings.gui.DEFAULT_WINDOW_SIZE)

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

        # --- ГЛОБАЛЬНЫЕ СТИЛИ (QSS) ---
        self.setStyleSheet(self.load_style("global_styles.qss"))

        # Центральный виджет
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # 1. ВЕРХНЕЕ МЕНЮ
        self.create_menu_bar()

        # 3. ОСНОВНАЯ ОБЛАСТЬ (Сплиттеры)
        h_splitter = QSplitter(Qt.Orientation.Horizontal)

        # --- ЛЕВАЯ ЧАСТЬ ---
        # Контейнер для левой части (Стрип с кнопками + Дерево)
        left_container = QWidget()
        # Красим фон левой панели чуть светлее основного фона
        left_container.setStyleSheet(self.load_style("left_container.qss"))
        left_layout = QHBoxLayout(left_container)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)

        # Узкая полоса инструментов (Activity Bar)
        sidebar_strip = self.create_activity_bar()
        left_layout.addWidget(sidebar_strip)

        # Дерево файлов (Explorer)
        file_tree = self.create_file_tree()
        left_layout.addWidget(file_tree)

        h_splitter.addWidget(left_container)

        # --- ЦЕНТРАЛЬНАЯ ЧАСТЬ ---
        # Контейнер для центральной части (Тулбар + Сплиттер)
        center_container = QWidget()
        center_layout = QVBoxLayout(center_container)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(0)

        # ТУЛБАР (Вкладки)
        self.create_top_toolbar(center_layout)

        center_splitter = QSplitter(Qt.Orientation.Vertical)

        # Главное окно визуализации (QStackedWidget)
        self.central_stack = QStackedWidget()

        # Page 1: Visual Simulator
        self.view_area = QLabel("Main View / Visual Editor")
        self.view_area.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.view_area.setStyleSheet(self.load_style("view_area.qss"))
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
        self.yaml_editor.setStyleSheet(self.load_style("console.qss"))  # Reuse console style for now
        self.central_stack.addWidget(self.yaml_editor)

        # Добавим рамку для визуального отделения
        view_container = QWidget()
        view_layout = QVBoxLayout(view_container)
        view_layout.setContentsMargins(10, 10, 10, 10)
        view_layout.addWidget(self.central_stack)
        center_splitter.addWidget(view_container)

        # Терминал
        terminal = self.create_terminal()
        center_splitter.addWidget(terminal)
        center_splitter.setSizes([600, 200])  # Пропорции

        center_layout.addWidget(center_splitter)
        h_splitter.addWidget(center_container)

        # --- ПРАВАЯ ПАНЕЛЬ (Свойства / Мониторинг) ---
        self.right_stack = QStackedWidget()
        
        # Page 1: Settings Panel ('S')
        self.settings_panel = SettingsPanel()
        self.right_stack.addWidget(self.settings_panel)

        # Page 2: Monitoring Panel ('M')
        self.monitoring_panel = MonitoringPanel()
        self.right_stack.addWidget(self.monitoring_panel)

        # Connect Worker to Monitoring Panel
        self.worker.payload_ready.connect(self.monitoring_panel.update_metrics)

        h_splitter.addWidget(self.right_stack)

        # Пропорции всего окна
        h_splitter.setSizes([300, 900, 300])

        main_layout.addWidget(h_splitter)

        # --- СТАТУС БАР (Внизу) ---
        # Реализуем через стандартный StatusBar PyQt
        self.statusBar().showMessage("Ready")
        self.statusBar().setStyleSheet(self.load_style("status_bar.qss"))

        pass

    def closeEvent(self, event):
        self.worker.stop()
        self.worker_thread.quit()
        self.worker_thread.wait()
        event.accept()

    @pyqtSlot(dict)
    def update_view(self, payload: dict) -> None:
        """Slot to update UI from worker payload."""
        # Update logic here
        pass

    def load_style(self, file_name: str, **kwargs: str) -> str:
        """Load QSS file from theme directory safely."""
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

    def create_menu_bar(self):
        menu = self.menuBar()
        ewe_menu = menu.addMenu("EWE")
        
        file_menu = menu.addMenu("File")
        open_project_action = file_menu.addAction("Open Project...")
        open_project_action.triggered.connect(self.open_project_dialog)
        
        menu.addMenu("Edit")
        menu.addMenu("View")
        menu.addMenu("Community")

    def create_top_toolbar(self, parent_layout):
        toolbar_frame = QFrame()
        toolbar_frame.setFixedHeight(45)
        toolbar_frame.setStyleSheet(self.load_style("toolbar_frame.qss"))

        toolbar_layout = QHBoxLayout(toolbar_frame)
        toolbar_layout.setContentsMargins(10, 0, 10, 0)
        toolbar_layout.setSpacing(10)

        # Кнопки-вкладки. В темной теме мы не делаем их целиком цветными.
        # Мы делаем цветной акцент (border-bottom) или текст.

        tabs_config = [
            ("Visual Simulator", "#F4D03F"),  # Yellow accent
            ("Batch-simulator", "#E74C3C"),  # Red accent
            ("Deep-analysis", "#AF7AC5"),  # Purple accent
            ("Yaml-editor", "#58D68D"),  # Green accent
        ]

        for text, color in tabs_config:
            btn = QPushButton(text)
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            # Хитрый CSS: при нажатии цветная полоска снизу, иначе прозрачная
            btn.setStyleSheet(self.load_style("tab_btn.qss", color=color))
            if text == "Visual Simulator":
                btn.setChecked(True)  # Выберем первую по умолчанию

            # Connect button to switch page
            # We use a closure to capture the index
            index = tabs_config.index((text, color))
            btn.clicked.connect(lambda checked, idx=index: self.switch_tab(idx))

            toolbar_layout.addWidget(btn)

        toolbar_layout.addStretch()

        # Правая часть тулбара
        mode_combo = QComboBox()
        mode_combo.addItems(["Mode: Debug", "Mode: Release"])
        mode_combo.setStyleSheet(self.load_style("mode_combo.qss"))
        toolbar_layout.addWidget(mode_combo)

        # Мелкие кнопки S / M
        for txt in ["S", "M"]:
            btn = QPushButton(txt)
            btn.setFixedSize(30, 30)
            btn.setStyleSheet(self.load_style("little_btns.qss"))
            toolbar_layout.addWidget(btn)

        parent_layout.addWidget(toolbar_frame)

    def switch_tab(self, index: int) -> None:
        """Switch the central stack to the given index."""
        self.central_stack.setCurrentIndex(index)

        # Update button states (make them behave like radio buttons)
        # This is a bit hacky, ideally we'd use QButtonGroup but we have custom styles
        toolbar = self.sender().parent()
        if toolbar:
            for child in toolbar.children():
                if isinstance(child, QPushButton) and child != self.sender() and child.isCheckable():
                    # We need to distinguish tab buttons from other buttons like S/M
                    # For now, simplistic approach: if it's checkable, uncheck it.
                    # Better approach would be to keep list of tab buttons.
                    child.setChecked(False)

        # Ensure the clicked button remains checked
        if isinstance(self.sender(), QPushButton):
            self.sender().setChecked(True)
            
        # Update Settings Panel Context
        current_tab_name = ""
        if index == 0:
            current_tab_name = "Visual Simulator"
        elif index == 1:
            current_tab_name = "Batch-simulator"
        elif index == 2:
            current_tab_name = "Deep-analysis"
        elif index == 3:
            current_tab_name = "Yaml-editor"
            
        self.settings_panel.update_context(current_tab_name)

    def create_activity_bar(self) -> QFrame:
        """Узкая левая панель (L, S, G...)"""
        strip = QFrame()
        strip.setFixedWidth(50)
        strip.setStyleSheet(self.load_style("strip.qss"))

        layout = QVBoxLayout(strip)
        layout.setContentsMargins(5, 10, 5, 10)
        layout.setSpacing(10)

        # Верхние кнопки
        top_buttons = ["L", "S", "G", "E", "N", "ML"]
        for txt in top_buttons:
            btn = QPushButton(txt)
            btn.setFixedSize(40, 40)
            btn.setStyleSheet(self.load_style("top_btns.qss"))
            btn.setCheckable(True)
            if txt == "L":
                btn.setChecked(True)
            layout.addWidget(btn)

        layout.addStretch()

        # Нижние кнопки (Project / H / S из макета)
        # Сделаем их просто текстом или кнопками внизу
        bottom_label = QLabel("PRJ")
        bottom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        bottom_label.setStyleSheet(self.load_style("bottom_label.qss"))
        layout.addWidget(bottom_label)

        return strip

    def create_file_tree(self):
        """
        Create the Project Panel with 'Open Project' button and dual views (Mockup/Real).
        """
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Stack for views
        self.project_stack = QStackedWidget()
        
        # View 0: Mockup (Default)
        self.mockup_tree = self.create_mockup_tree()
        self.project_stack.addWidget(self.mockup_tree)
        
        # View 1: Real File System
        self.real_tree = QTreeView()
        self.file_model = QFileSystemModel()
        # Don't set root path yet, wait for user selection
        
        self.real_tree.setModel(self.file_model)
        self.real_tree.hideColumn(1)
        self.real_tree.hideColumn(2)
        self.real_tree.hideColumn(3)
        self.real_tree.setHeaderHidden(True)
        self.real_tree.setStyleSheet(self.load_style("tree.qss"))
        self.real_tree.doubleClicked.connect(self.on_file_double_clicked)
        
        self.project_stack.addWidget(self.real_tree)
        
        layout.addWidget(self.project_stack)
        
        return container

    def create_mockup_tree(self):
        """Restored dummy tree for visual layout."""
        tree = QTreeWidget()
        tree.setHeaderHidden(True)
        tree.setStyleSheet(self.load_style("tree.qss"))

        root = QTreeWidgetItem(tree, ["CURRENT PROJECT"])
        root.setExpanded(True)
        root.setForeground(0, QColor("#BBBBBB"))
        font = root.font(0)
        font.setBold(True)
        root.setFont(0, font)

        experiments = QTreeWidgetItem(root, ["experiments"])
        experiments.setIcon(0, QApplication.style().standardIcon(sys.modules["PyQt6.QtWidgets"].QStyle.StandardPixmap.SP_DirIcon))
        
        file_icon = QApplication.style().standardIcon(sys.modules["PyQt6.QtWidgets"].QStyle.StandardPixmap.SP_FileIcon)
        
        QTreeWidgetItem(experiments, ["experiment1.yaml"]).setIcon(0, file_icon)
        QTreeWidgetItem(experiments, ["experiment2.yaml"]).setIcon(0, file_icon)
        experiments.setExpanded(True)

        presets = QTreeWidgetItem(root, ["presets"])
        presets.setIcon(0, QApplication.style().standardIcon(sys.modules["PyQt6.QtWidgets"].QStyle.StandardPixmap.SP_DirIcon))
        
        rules = QTreeWidgetItem(presets, ["rules"])
        rules.setIcon(0, QApplication.style().standardIcon(sys.modules["PyQt6.QtWidgets"].QStyle.StandardPixmap.SP_DirIcon))
        QTreeWidgetItem(rules, ["life.yaml"]).setIcon(0, file_icon)

        results = QTreeWidgetItem(root, ["results"])
        results.setIcon(0, QApplication.style().standardIcon(sys.modules["PyQt6.QtWidgets"].QStyle.StandardPixmap.SP_DirIcon))

        return tree

    def open_project_dialog(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Project Directory")
        if folder:
            print(f"Opening project: {folder}")
            self.file_model.setRootPath(folder)
            self.real_tree.setRootIndex(self.file_model.index(folder))
            self.project_stack.setCurrentIndex(1) # Switch to Real View

    @pyqtSlot("QModelIndex")
    def on_file_double_clicked(self, index):
        file_path = self.file_model.filePath(index)
        if file_path.endswith(".yaml") or file_path.endswith(".yml"):
            print(f"Opening YAML file in editor: {file_path}")
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                self.yaml_editor.setPlainText(content)
                self.central_stack.setCurrentIndex(3)  # Switch to YAML Editor tab
                # Also update the tab button state
                self.switch_tab(3)
                print(f"Opened: {file_path}")
            except Exception as e:
                print(f"Error opening file: {e}")
        else:
            print(f"Selected file: {file_path}")

    def create_terminal(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Заголовок терминала
        header = QLabel("  TERMINAL / DEBUG CONSOLE")
        header.setFixedHeight(25)
        header.setStyleSheet(self.load_style("header.qss"))

        # Само поле терминала
        console = QTextEdit()
        console.setPlaceholderText("Waiting for commands...")
        console.setStyleSheet(self.load_style("console.qss"))
        console.setText(">>> Ready.")

        layout.addWidget(header)
        layout.addWidget(console)
        return widget


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")  # Fusion - хорошая база для кастомизации в Qt

    window = ModernDarkWindow()
    window.show()
    sys.exit(app.exec())
