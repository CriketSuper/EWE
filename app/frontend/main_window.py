import sys
from pathlib import Path
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QTreeWidget, 
                             QTreeWidgetItem, QTextEdit, QSplitter, QFrame, 
                             QComboBox, QHeaderView)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont, QColor, QPalette
from src.local_config import Config # <-- Тут заменить на общий конфиг (если таков имеется)

cfg = Config()

class ModernDarkWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.theme_path = f'app/frontend/src/styles/{cfg.BASE_THEME}'
        self.setWindowTitle("EW Engine")
        self.resize(1400, 850)

        # --- ГЛОБАЛЬНЫЕ СТИЛИ (QSS) ---
        self.setStyleSheet(open(Path(f'{self.theme_path}/global_styles.qss')).read())

        # Центральный виджет
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # 1. ВЕРХНЕЕ МЕНЮ
        self.create_menu_bar()
        
        # 2. ТУЛБАР (Вкладки)
        self.create_top_toolbar(main_layout)

        # 3. ОСНОВНАЯ ОБЛАСТЬ (Сплиттеры)
        h_splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # --- ЛЕВАЯ ЧАСТЬ ---
        # Контейнер для левой части (Стрип с кнопками + Дерево)
        left_container = QWidget()
        # Красим фон левой панели чуть светлее основного фона
        left_container.setStyleSheet(open(Path(f'{self.theme_path}/left_container.qss')).read()) 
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
        center_splitter = QSplitter(Qt.Orientation.Vertical)

        # Главное окно визуализации
        view_area = QLabel("Main View / Visual Editor")
        view_area.setAlignment(Qt.AlignmentFlag.AlignCenter)
        view_area.setStyleSheet(open(Path(f'{self.theme_path}/view_area.qss')).read())
        # Добавим рамку для визуального отделения
        view_container = QWidget()
        view_layout = QVBoxLayout(view_container)
        view_layout.setContentsMargins(10,10,10,10)
        view_layout.addWidget(view_area)
        center_splitter.addWidget(view_container)

        # Терминал
        terminal = self.create_terminal()
        center_splitter.addWidget(terminal)
        center_splitter.setSizes([600, 200]) # Пропорции

        h_splitter.addWidget(center_splitter)

        # --- ПРАВАЯ ПАНЕЛЬ (Свойства) ---
        right_panel = QLabel("Inspector / Properties")
        right_panel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        right_panel.setStyleSheet(open(Path(f'{self.theme_path}/right_panel.qss')).read())
        h_splitter.addWidget(right_panel)

        # Пропорции всего окна
        h_splitter.setSizes([300, 900, 300])

        main_layout.addWidget(h_splitter)

        # --- СТАТУС БАР (Внизу) ---
        # Реализуем через стандартный StatusBar PyQt
        self.statusBar().showMessage("Ready")
        self.statusBar().setStyleSheet(open(Path(f'{self.theme_path}/status_bar.qss')).read())


    def create_menu_bar(self):
        menu = self.menuBar()
        file_menu = menu.addMenu("EWE")
        menu.addMenu("File")
        menu.addMenu("Edit")
        menu.addMenu("View")
        menu.addMenu("Community")

    def create_top_toolbar(self, parent_layout):
        toolbar_frame = QFrame()
        toolbar_frame.setFixedHeight(45)
        toolbar_frame.setStyleSheet(open(Path(f'{self.theme_path}/toolbar_frame.qss')).read())
        
        toolbar_layout = QHBoxLayout(toolbar_frame)
        toolbar_layout.setContentsMargins(10, 0, 10, 0)
        toolbar_layout.setSpacing(10)

        # Кнопки-вкладки. В темной теме мы не делаем их целиком цветными.
        # Мы делаем цветной акцент (border-bottom) или текст.
        
        tabs_config = [
            ("Visual Simulator", "#F4D03F"), # Yellow accent
            ("Batch-simulator", "#E74C3C"),  # Red accent
            ("Deep-analysis", "#AF7AC5"),    # Purple accent
            ("Yaml-editor", "#58D68D"),      # Green accent
        ]

        for text, color in tabs_config:
            btn = QPushButton(text)
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            # Хитрый CSS: при нажатии цветная полоска снизу, иначе прозрачная
            btn.setStyleSheet(f"""
                QPushButton {{
                    background-color: transparent;
                    color: #cccccc;
                    border: none;
                    padding: 8px 15px;
                    font-weight: bold;
                    border-bottom: 3px solid transparent;
                }}
                QPushButton:hover {{
                    background-color: #3e3e42;
                    color: white;
                }}
                QPushButton:checked {{
                    color: {color};
                    border-bottom: 3px solid {color};
                    background-color: #252526;
                }}
            """)
            if text == "Visual Simulator":
                btn.setChecked(True) # Выберем первую по умолчанию
            toolbar_layout.addWidget(btn)

        toolbar_layout.addStretch()

        # Правая часть тулбара
        mode_combo = QComboBox()
        mode_combo.addItems(["Mode: Debug", "Mode: Release"])
        mode_combo.setStyleSheet(open(Path(f'{self.theme_path}/mode_combo.qss')).read())
        toolbar_layout.addWidget(mode_combo)

        # Мелкие кнопки S / M
        for txt in ["S", "M"]:
            btn = QPushButton(txt)
            btn.setFixedSize(30, 30)
            btn.setStyleSheet(open(Path(f'{self.theme_path}/little_btns.qss')).read())
            toolbar_layout.addWidget(btn)

        parent_layout.addWidget(toolbar_frame)

    def create_activity_bar(self):
        """Узкая левая панель (L, S, G...)"""
        strip = QFrame()
        strip.setFixedWidth(50)
        strip.setStyleSheet(open(Path(f'{self.theme_path}/strip.qss')).read())
        
        layout = QVBoxLayout(strip)
        layout.setContentsMargins(5, 10, 5, 10)
        layout.setSpacing(10)

        # Верхние кнопки
        top_buttons = ["L", "S", "G", "E", "N", "ML"]
        for txt in top_buttons:
            btn = QPushButton(txt)
            btn.setFixedSize(40, 40)
            btn.setStyleSheet(open(Path(f'{self.theme_path}/top_btns.qss')).read())
            btn.setCheckable(True)
            if txt == "L": btn.setChecked(True)
            layout.addWidget(btn)
        
        layout.addStretch()

        # Нижние кнопки (Project / H / S из макета)
        # Сделаем их просто текстом или кнопками внизу
        bottom_label = QLabel("PRJ")
        bottom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        bottom_label.setStyleSheet(open(Path(f'{self.theme_path}/bottom_label.qss')).read())
        layout.addWidget(bottom_label)

        return strip

    def create_file_tree(self):
        tree = QTreeWidget()
        tree.setHeaderHidden(True) # Скрываем заголовок колонок
        
        # Стиль дерева
        tree.setStyleSheet(open(Path(f'{self.theme_path}/tree.qss')).read())

        # Данные
        root = QTreeWidgetItem(tree, ["CURRENT PROJECT"])
        root.setExpanded(True)
        # Делаем заголовок секции жирным и чуть темнее
        root.setForeground(0, QColor("#BBBBBB"))
        font = root.font(0)
        font.setBold(True)
        root.setFont(0, font)

        experiments = QTreeWidgetItem(root, ["experiments"])
        experiments.setIcon(0, QApplication.style().standardIcon(sys.modules['PyQt6.QtWidgets'].QStyle.StandardPixmap.SP_DirIcon))
        
        # Добавляем файлы с иконками (стандартные системные, чтобы не грузить картинки)
        file_icon = QApplication.style().standardIcon(sys.modules['PyQt6.QtWidgets'].QStyle.StandardPixmap.SP_FileIcon)
        
        exp1 = QTreeWidgetItem(experiments, ["experiment1.yaml"])
        exp1.setIcon(0, file_icon)
        exp2 = QTreeWidgetItem(experiments, ["experiment2.yaml"])
        exp2.setIcon(0, file_icon)
        experiments.setExpanded(True)

        presets = QTreeWidgetItem(root, ["presets"])
        presets.setIcon(0, QApplication.style().standardIcon(sys.modules['PyQt6.QtWidgets'].QStyle.StandardPixmap.SP_DirIcon))
        presets.setExpanded(True)
        
        rules = QTreeWidgetItem(presets, ["rules"])
        rules.setIcon(0, QApplication.style().standardIcon(sys.modules['PyQt6.QtWidgets'].QStyle.StandardPixmap.SP_DirIcon))
        QTreeWidgetItem(rules, ["life.yaml"]).setIcon(0, file_icon)

        results = QTreeWidgetItem(root, ["results"])
        results.setIcon(0, QApplication.style().standardIcon(sys.modules['PyQt6.QtWidgets'].QStyle.StandardPixmap.SP_DirIcon))
        
        # Эмуляция секции заголовка внутри дерева
        return tree

    def create_terminal(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Заголовок терминала
        header = QLabel("  TERMINAL / DEBUG CONSOLE")
        header.setFixedHeight(25)
        header.setStyleSheet(open(Path(f'{self.theme_path}/header.qss')).read())
        
        # Само поле терминала
        console = QTextEdit()
        console.setPlaceholderText("Waiting for commands...")
        console.setStyleSheet(open(Path(f'{self.theme_path}/console.qss')).read())
        console.setText(">>> Ready.")
        
        layout.addWidget(header)
        layout.addWidget(console)
        return widget

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion") # Fusion - хорошая база для кастомизации в Qt
    
    window = ModernDarkWindow()
    window.show()
    sys.exit(app.exec())