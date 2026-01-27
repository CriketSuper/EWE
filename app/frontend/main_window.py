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
	QSplitter,
	QFrame,
	QComboBox,
	QStackedWidget,
	QTreeView,
	QFileDialog,
	QPlainTextEdit,
)

from PyQt6.QtCore import Qt, QThread, pyqtSlot, QTimer
from PyQt6.QtGui import QFileSystemModel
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
from app.frontend.panels import SettingsPanel, MonitoringPanel
from app.frontend import layout as frontend_layout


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
		self.tabs_btns = list()

		# List with YAML-control buttons
		self.yaml_control = list()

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
		view.setAspectLocked(True) # Клетки всегда квадратные
		self.img_item = pg.ImageItem()
		view.addItem(self.img_item)
		self.view_area = layout # Добавляем в central_stack этот виджет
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
		self.settings_panel = SettingsPanel(main_window=self) # Init class with address to main window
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

	def closeEvent(self, event):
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
			# Update grid visualization
			if "state" in payload:
				self.img_item.setImage(payload["state"], autoLevels=False)

		except Exception as e:
			print(f"Error in render_frame: {e}")
			traceback.print_exc()

	def keyPressEvent(self, event) -> None:
		"""Handle keyboard shortcuts for simulation control."""
		if event.isAutoRepeat():
			return

		key = event.text().lower() if event.text() else ""
		key_code = event.key()

		try:
			if key == " ":  # Space: Toggle pause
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
				if self.orchestrator.mi_probe_page < self.orchestrator.config.mi_max_pages:
					self.orchestrator.mi_probe_page += 1
				else:
					self.orchestrator.mi_probe_page = 1
				self.statusBar().showMessage(f"Page {self.orchestrator.mi_probe_page}")

			elif key_code == Qt.Key.Key_Left:  # Left arrow: Previous page
				if self.orchestrator.mi_probe_page > 1:
					self.orchestrator.mi_probe_page -= 1
				else:
					self.orchestrator.mi_probe_page = self.orchestrator.config.mi_max_pages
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

	def create_menu_bar(self):
		# Backwards-compatible wrapper delegating to layout helpers
		frontend_layout.create_menu_bar(self)

	def create_top_toolbar(self, parent_layout):
		# Backwards-compatible wrapper delegating to layout helpers
		frontend_layout.create_top_toolbar(self, parent_layout)

	def _on_show_mode_changed(self, mode:str = 'Default'):
		'''
		При смене режима отображения в SettingsPanel(QComboBox)
		вызывает orchestrator.set_view_mode(...)
		'''
		# Маппинг режимов из UI в режимы orchestrator
		mode_mapping = {
			"Default": "stability",  # По умолчанию показываем stability map
			"Activity map": "stability",  # Activity map = stability map
			"Web-Topology": "structural",  # Web-Topology = structural links
			"Edit": "Default"  # Edit режим - показываем обычное состояние
		}
		
		orchestrator_mode = mode_mapping.get(mode, "stability")
		self.orchestrator.set_view_mode(orchestrator_mode)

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

			self.console.log_to_terminal('[INFO] YAML config saved!')

		else:
			self.console.log_to_terminal('[ERROR] No YAML file selected')

	def load_yaml_config(self):
		file_path = self.current_yaml_opened
		if file_path is None:
			self.console.log_to_terminal('[ERROR] No YAML config selected!')
			return
		
		if file_path.endswith(".yaml") or file_path.endswith(".yml"):
			print(f"Opening YAML file in editor: {file_path}")
			try:
				config = self.lps.load_config(file_path) # Преобразуем в нужный формат
				self.orchestrator.setup_simulation(config) # Загружаем в setup simulation
				self.console.log_to_terminal('[INFO] YAML config loaded!')

			except Exception as ex:
				print(f'[ERROR] Error loading YAML config: {ex}')
				traceback.print_exc()

		else:
			print("Selected file is not a YAML file")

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

	def create_file_tree(self):
		# Backwards-compatible wrapper delegating to layout helpers
		return frontend_layout.create_file_tree(self)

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
				# --- Example Visual area --- 
				# Grid size
				grid_size = (config.grid_size, config.grid_size) # x, y

				# Random fill (Chaos)
				data = np.random.choice([0, 1], size=grid_size, p=[0.8, 0.2]).astype(np.int8)

				# For update area
				self.img_item.setImage(data)
				# -----------------------
				self.orchestrator.setup_simulation(config) # Загружаем в setup simulation
				self.orchestrator.toggle_pause(False)
				self.console.log_to_terminal('[INFO] YAML config loaded!')

			except Exception as ex:
				print(f'[ERROR] Ошибка при загрузке конфига YAML: {ex}')
				traceback.print_exc()

		else:
			print(f"Selected file: {file_path}")

	def create_terminal(self):
		# Backwards-compatible wrapper delegating to layout helpers
		return frontend_layout.create_terminal(self)


if __name__ == "__main__":
	app = QApplication(sys.argv)
	app.setStyle("Fusion")

	window = MainWindow()
	window.showMaximized()
	sys.exit(app.exec())
