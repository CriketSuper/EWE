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
	QPlainTextEdit
)

from PyQt6.QtCore import Qt, QThread, pyqtSlot, QDateTime
from PyQt6.QtGui import QFont, QColor, QPalette, QFileSystemModel
from PyQt6.QtCore import Qt, pyqtSlot
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QLabel, QTextEdit
from PyQt6.QtGui import QTextCursor, QKeyEvent
from PyQt6.QtCore import Qt
import pyqtgraph as pg
import traceback
import numpy as np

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
from app.frontend.panels import SettingsPanel, MonitoringPanel, MainWindowTerminal


class ModernDarkWindow(QMainWindow):
	def __init__(self) -> None:
		super().__init__()
		self.theme_path = settings.paths.BASE_DIR / "app/frontend/src/styles" / settings.gui.BASE_THEME
		self.setWindowTitle(settings.info.APP_NAME)
		self.resize(*settings.gui.DEFAULT_WINDOW_SIZE)
		sim_service = LocalPythonSimulationService()
		analysis_service = LocalPythonAnalysisService()
		self.sim = SimulationOrchestrator(sim_service, analysis_service) # Инит класса сим оркестра
		self.lps = LocalProjectService() # Класс LocalProjectService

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
		self.h_splitter = QSplitter(Qt.Orientation.Horizontal)

		# Список вкладок
		self.tabs_btns = list()

		# Список кнопок управления YAML-конфигом
		self.yaml_control = list()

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

		self.h_splitter.addWidget(left_container)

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
		layout = pg.GraphicsLayoutWidget()
		view = layout.addViewBox()
		view.setAspectLocked(True) # Клетки всегда квадратные
		self.img_item = pg.ImageItem()
		view.addItem(self.img_item)
		self.view_area = layout # Добавляем в central_stack этот виджет
		self.central_stack.addWidget(self.view_area)

		# --- ТЕСТОВОЕ ПОЛЕ --- 
		# Размер поля
		grid_size = (100, 100) # x, y

		# Вариант Б: Заполнение случайным образом (начальный хаос)
		data = np.random.choice([0, 1], size=grid_size, p=[0.8, 0.2]).astype(np.int8)

		# Для обновления данных используйте:
		self.img_item.setImage(data)
		# ---  ---   ----- ----- ----- --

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
		self.yaml_editor.setStyleSheet(self.load_style("console.qss"))  # Reuse console style for now
		self.current_yaml_opened = None
		self.central_stack.addWidget(self.yaml_editor)

		# Добавим рамку для визуального отделения
		view_container = QWidget()
		view_layout = QVBoxLayout(view_container)
		view_layout.setContentsMargins(10, 10, 10, 10)
		view_layout.addWidget(self.central_stack)
		center_splitter.addWidget(view_container)

		# Терминал
		self.terminal = self.create_terminal()
		center_splitter.addWidget(self.terminal)
		center_splitter.setSizes([600, 200])  # Пропорции

		center_layout.addWidget(center_splitter)
		self.h_splitter.addWidget(center_container)

		# --- ПРАВАЯ ПАНЕЛЬ (Свойства / Мониторинг) ---
		self.right_splitter = QSplitter(Qt.Orientation.Vertical)
		
		# Page 1: Settings Panel ('S')
		self.settings_panel = SettingsPanel()
		self.right_splitter.addWidget(self.settings_panel)

		# Page 2: Monitoring Panel ('M')
		self.monitoring_panel = MonitoringPanel()
		self.right_splitter.addWidget(self.monitoring_panel)

		# Connect Worker to Monitoring Panel
		self.worker.payload_ready.connect(self.monitoring_panel.update_metrics)
		self.right_splitter.setSizes([460, 140]) 
		self.h_splitter.addWidget(self.right_splitter)

		# Пропорции всего окна
		self.h_splitter.setSizes([300, 1200, 0])
		self.settings_toggled = False

		main_layout.addWidget(self.h_splitter)

		# --- СТАТУС БАР (Внизу) ---
		# Реализуем через стандартный StatusBar PyQt
		self.statusBar().showMessage("Ready | Coded by Null | @oqnull")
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
		pass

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

	def create_menu_bar(self):
		menu = self.menuBar()
		ewe_menu = menu.addMenu("EWE")
		
		file_menu = menu.addMenu("File")
		open_project_action = file_menu.addAction("Open Folder...")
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

		tabs_config = [
			("Visual Simulator", "#4287f5"), #F4D03F
			("Batch-simulator", "#4287f5"), #E74C3C
			("Deep-analysis", "#4287f5"), #AF7AC5
			("Yaml-editor", "#4287f5"), #58D68D
		]

		for text, color in tabs_config:
			btn_1 = QPushButton(text)
			btn_1.setCheckable(True)
			btn_1.setCursor(Qt.CursorShape.PointingHandCursor)
			btn_1.setStyleSheet(self.load_style("tab_btn.qss", color=color))
			if text == "Visual Simulator":
				btn_1.setChecked(True)

			index = tabs_config.index((text, color))
			btn_1.clicked.connect(lambda checked, idx=index: self.switch_tab(idx))
			toolbar_layout.addWidget(btn_1)
			self.tabs_btns.append(btn_1)


		toolbar_layout.addStretch()
		# Правая часть тулбара
		for txt in ["Close", "Load", "Save"]:
			btn = QPushButton(txt)
			btn.setFixedSize(40, 30)
			btn.setStyleSheet(self.load_style("little_btns.qss"))
			btn.setVisible(False)
			toolbar_layout.addWidget(btn)
			self.yaml_control.append(btn)

			if txt == 'Load':
				btn.clicked.connect(self.load_yaml_config)

			elif txt == 'Close':
				btn.clicked.connect(self.close_current_yaml)

			else:
				btn.clicked.connect(self.save_yaml_config)

		
		parent_layout.addWidget(toolbar_frame)

		mode_combo = QComboBox()
		mode_combo.addItems(["Mode: Debug", "Mode: Release"])
		mode_combo.setStyleSheet(self.load_style("mode_combo.qss"))
		toolbar_layout.addWidget(mode_combo)

		# Мелкие кнопки S / M
		for txt in ["S/M"]:
			btn = QPushButton(txt)
			btn.setFixedSize(30, 30)
			btn.setStyleSheet(self.load_style("little_btns.qss"))
			toolbar_layout.addWidget(btn)

			if txt == 'S/M':
				btn.clicked.connect(self.toggle_settings_panel)


		parent_layout.addWidget(toolbar_frame)

	def close_current_yaml(self, args):
		if self.current_yaml_opened is not None:
			self.current_yaml_opened = None
			self.yaml_editor.clear()
			self.yaml_editor.setReadOnly(True)
			return '[INFO] YAML configuration has been closed'

		else:
			return '[ERROR] YAML configuration not selected'

	def save_yaml_config(self):
		if self.current_yaml_opened is not None:
			file_path = self.current_yaml_opened
			content = self.yaml_editor.toPlainText()
			
			with open(file_path, 'w', encoding='utf-8') as f:
				f.write(content)
				f.close()

			console.log_to_terminal('[INFO] Конфиг YAML сохранён!')

		else:
			console.log_to_terminal('[ERROR] Файл конфиг не выбран')

	def load_yaml_config(self):
		file_path = self.current_yaml_opened
		if file_path is None:
			console.log_to_terminal('[ERROR] Конфиг не выбран!')
			return
		
		if file_path.endswith(".yaml") or file_path.endswith(".yml"):
			print(f"Opening YAML file in editor: {file_path}")
			try:
				config = self.lps.load_config(file_path) # Преобразуем в нужный формат
				self.sim.setup_simulation(config) # Загружаем в setup simulation
				console.log_to_terminal('[INFO] Конфиг YAML загружен!')

			except Exception as ex:
				print(f'[ERROR] Ошибка при загрузке конфига YAML: {ex}')
				traceback.print_exc()

		else:
			print(f"Не то говно")

	def toggle_settings_panel(self):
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
			3: "Yaml-editor"
		}

		current_tab_name = index_map[index]

		if index == 3: 
			for el in self.yaml_control:
				el.setVisible(True)
			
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
		Древо проекта, без открытого древа весит кнопка "Открыть папку"
		"""
		container = QWidget()
		layout = QVBoxLayout(container)
		layout.setContentsMargins(0, 0, 0, 0)
		layout.setSpacing(0)

		# Stack for views
		self.project_stack = QStackedWidget()
		
		self.empty_view = QWidget()
		empty_layout = QVBoxLayout(self.empty_view)
		
		self.open_project_btn = QPushButton("Open Folder")
		# Можно добавить стиль или фиксированный размер, если нужно
		self.open_project_btn.setStyleSheet(self.load_style('open_folder.qss'))

		self.open_project_btn.setCursor(Qt.CursorShape.PointingHandCursor) 
		self.open_project_btn.clicked.connect(self.open_project_dialog)
		
		#empty_layout.addStretch()  # Прижимаем кнопку к центру
		empty_layout.addWidget(self.open_project_btn, alignment=Qt.AlignmentFlag.AlignTop)
		empty_layout.addStretch()
		
		self.project_stack.addWidget(self.empty_view)
		
		# --- View 1: Real File System ---
		self.real_tree = QTreeView()
		self.file_model = QFileSystemModel()
		
		self.real_tree.setModel(self.file_model)
		self.real_tree.hideColumn(1)
		self.real_tree.hideColumn(2)
		self.real_tree.hideColumn(3)
		self.real_tree.setHeaderHidden(True)
		
		# Загрузка стиля (убедитесь, что метод load_style определен в классе)
		if hasattr(self, 'load_style'):
			self.real_tree.setStyleSheet(self.load_style("tree.qss"))
			
		self.real_tree.doubleClicked.connect(self.on_file_double_clicked)
		self.real_tree.clicked.connect(self.on_file_single_clicked)
		
		self.project_stack.addWidget(self.real_tree)
		
		# Устанавливаем начальный индекс на заглушку с кнопкой
		self.project_stack.setCurrentIndex(0)
		
		layout.addWidget(self.project_stack)
		
		return container

	def open_project_dialog(self):
		folder = QFileDialog.getExistingDirectory(self, "Select Project Directory")
		if folder:
			print(f"Opening project: {folder}")
			self.file_model.setRootPath(folder)
			self.real_tree.setRootIndex(self.file_model.index(folder))
			self.project_stack.setCurrentIndex(1)

	@pyqtSlot("QModelIndex")
	def on_file_single_clicked(self, index):
		file_path = self.file_model.filePath(index)
		if file_path.endswith(".yaml") or file_path.endswith(".yml"):
			try:
				with open(file_path, 'r', encoding='utf-8') as f:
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

	def terminal_cfg_open(self, file_path) -> str:
		if file_path is None:
			return f'[ERROR] Not enough arguments'
		
		if len(file_path) > 1 or file_path[0] == '':
			return f'[ERROR] Not enough arguments'
			

		file_path = ''.join(file_path)
		if file_path.endswith(".yaml") or file_path.endswith(".yml"):
			try:
				with open(file_path, 'r', encoding='utf-8') as f:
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
	def on_file_double_clicked(self, index):
		file_path = self.file_model.filePath(index)
		if file_path.endswith(".yaml") or file_path.endswith(".yml"):
			print(f"Opening YAML file in editor: {file_path}")
			try:
				config = self.lps.load_config(file_path) # Преобразуем в нужный формат
				self.sim.setup_simulation(config) # Загружаем в setup simulation
				console.log_to_terminal('[INFO] Конфиг YAML загружен!')

			except Exception as ex:
				print(f'[ERROR] Ошибка при загрузке конфига YAML: {ex}')
				traceback.print_exc()

		else:
			print(f"Selected file: {file_path}")

	def create_terminal(self):
		widget = QWidget()
		layout = QVBoxLayout(widget)
		layout.setContentsMargins(0, 0, 0, 0)
		layout.setSpacing(0)

		# Заголовок терминала
		header = QLabel("TERMINAL")
		header.setFixedHeight(25)
		header.setStyleSheet(self.load_style("header.qss"))

		# Передаем ссылку на главное окно
		global console
		console = MainWindowTerminal(main_window=self) 

		layout.addWidget(header)
		layout.addWidget(console)
		return widget


if __name__ == "__main__":
	app = QApplication(sys.argv)
	app.setStyle("Fusion")

	window = ModernDarkWindow()
	window.show()
	sys.exit(app.exec())
