from typing import Optional

import numpy as np
from PyQt6.QtWidgets import (
	QWidget,
	QVBoxLayout,
	QLabel,
	QFormLayout,
	QGroupBox,
	QScrollArea,
	QTextEdit,
	QComboBox,
)
from PyQt6.QtCore import Qt, pyqtSlot
from PyQt6.QtGui import QTextCursor, QKeyEvent

from app.frontend.controls import handle_terminal_command


class MainWindowTerminal(QWidget):
	def __init__(self, main_window=None):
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
	def __init__(self, parent=None, main_window=None):
		super().__init__(parent)
		self.main_window = main_window
		self.prompt = 'C:\\> '
		self.setStyleSheet("background-color: #1e1e1e; color: #cccccc; font-family: 'Consolas', monospace; font-size: 11pt;")
		self.insertPlainText(self.prompt)
		self.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)

	def get_current_command(self) -> str:
		"""Return the text entered after the last prompt."""
		curr_text = self.toPlainText()
		last_prompt_idx = curr_text.rfind(self.prompt)
		if last_prompt_idx != -1:
			return curr_text[last_prompt_idx + len(self.prompt):].strip()
		return ""

	def append_output(self, text: str) -> None:
		"""Append `text` into the terminal output area and re-print prompt."""
		self.moveCursor(QTextCursor.MoveOperation.End)
		if not self.toPlainText().endswith('\n'):
			self.insertPlainText('\n')
		self.insertPlainText(text + '\n\n')
		self.insertPlainText(self.prompt)
		self.ensureCursorVisible()

	def keyPressEvent(self, event: QKeyEvent):
		cursor = self.textCursor()

		# Запрещаем Backspace, если он пытается удалить prompt
		if event.key() == Qt.Key.Key_Backspace:
			# Проверяем, не находится ли курсор сразу после prompt
			curr_text = self.toPlainText()
			last_prompt_pos = curr_text.rfind(self.prompt) + len(self.prompt)
			if cursor.position() <= last_prompt_pos:
				return

		# Обработка Enter
		if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
			command = self.get_current_command()
			self.execute_command(command)
			return

		# Запрещаем перемещение курсора в область истории (выше последнего prompt)
		if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Up):
			curr_text = self.toPlainText()
			last_prompt_pos = curr_text.rfind(self.prompt) + len(self.prompt)
			if cursor.position() <= last_prompt_pos:
				return

		# Если пользователь кликнул в лог и начал печатать, перекидываем его в конец
		last_prompt_pos = self.toPlainText().rfind(self.prompt) + len(self.prompt)
		if cursor.position() < last_prompt_pos:
			cursor.movePosition(QTextCursor.MoveOperation.End)
			self.setTextCursor(cursor)

		super().keyPressEvent(event)

	def execute_command(self, cmd: str) -> None:
		"""Execute `cmd` entered by the user.

		Command parsing and dispatch is delegated to `handle_terminal_command`.
		"""
		if cmd.lower() == "clear":
			self.clear()
			self.insertPlainText(self.prompt)
			return

		# Delegate parsing/dispatch to controls handler
		response = handle_terminal_command(self.main_window, cmd)
		# Show the response (could be empty)
		self.append_output(response)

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

		# Обновляем итерацию напрямую из payload
		iteration = payload.get("iteration", 0)
		self.lbl_iteration.setText(str(iteration))

		# Извлекаем метрики из payload
		metrics = payload.get("metrics", {})
		if metrics:
			# Density - процент активных клеток
			density = metrics.get("density", 0.0)
			self.lbl_density.setText(f"{density:.2%}")
			
			# Entropy - используем shannon_entropy из метрик
			entropy = metrics.get("shannon_entropy", 0.0)
			self.lbl_entropy.setText(f"{entropy:.4f}")
			
			# Active cells - вычисляем из density и state
			state = payload.get("state")
			if state is not None:
				# Если есть state, считаем активные клетки напрямую
				active_count = int(np.sum(state))
			else:
				# Если state нет, вычисляем из density (если есть grid_size)
				# Но лучше использовать значение из метрик, если оно есть
				active_count = metrics.get("active_count")
				if active_count is None:
					# Fallback: вычисляем из density (предполагаем, что знаем размер сетки)
					# Но это не идеально, лучше получать из state
					active_count = 0
			
			self.lbl_active_cells.setText(str(active_count))


class SettingsPanel(QWidget):
	"""
	Panel 'S': Context-sensitive settings.
	"""

	def __init__(self, main_window=None):
		super().__init__()
		self.main_window = main_window # Передаём ссылку на класс главного окна

		# Главный вертикальный компоновщик для всего виджета
		self.layout = QVBoxLayout(self)
		self.layout.setContentsMargins(10, 10, 10, 10) # Добавляем отступы как в MonitoringPanel
		self.layout.setSpacing(10)

		# Title Label (как в MonitoringPanel)
		self.title_label = QLabel("SETTINGS") # Placeholder title
		self.title_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignCenter) # Выравнивание по левому краю и верху
		self.title_label.setStyleSheet("font-weight: bold; font-size: 14px; color: #cccccc;")
		self.layout.addWidget(self.title_label)

		# Контейнер для прокручиваемого контента
		self.scroll = QScrollArea()
		self.scroll.setWidgetResizable(True)
		self.scroll.setFrameShape(QScrollArea.Shape.NoFrame)
		
		self.content_widget = QWidget()
		self.content_layout = QVBoxLayout(self.content_widget)
		self.content_layout.setContentsMargins(0, 0, 0, 0) # Отступы уже есть в главном Layout
		self.content_layout.setSpacing(15)
		# Добавляем растяжение в конце контент-лейаута, чтобы все прижималось вверх
		self.content_layout.addStretch() 

		self.scroll.setWidget(self.content_widget)
		self.layout.addWidget(self.scroll)
		# Убираем addStretch() из главного лейаута, т.к. оно внутри content_layout

		# Initial placeholder
		self.update_context('Visual Simulator')

	def show_placeholder(self, text: str) -> None:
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

	def update_context(self, context_name: str) -> None:
		"""Обновление контекста боковой панели"""
		self.clear_content()
		
		# Обновляем заголовок в шапке, а не в контенте
		self.title_label.setText(f"{context_name.upper()} SETTINGS")

		context_map = {
			'Visual Simulator': self._add_visual_settings,
			'Batch-simulator': self._add_batch_settings,
			'Deep-analysis': self._add_analysis_settings,
			'Yaml-editor': self._add_yaml_settings
		}
		
		context_map[context_name]()
		self.content_layout.addStretch()

	def _add_visual_settings(self) -> None:
		group = QGroupBox()
		form = QFormLayout()
		# Применяем выравнивание по левому краю для меток формы
		form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft) 
		group.setLayout(form)
		
		# Создаем выпадающий список
		self.mode_selector = QComboBox()
		self.mode_selector.addItems(["Default", "Activity map", "Web-Topology", "Edit"])

		# Подключаем обработчик
		self.mode_selector.currentIndexChanged.connect(
			lambda index: self.main_window._on_show_mode_changed(self.mode_selector.itemText(index))
		)
		
		form.addRow("View mode:", self.mode_selector)
		
		# Вставляем группу перед растяжителем
		self.content_layout.insertWidget(self.content_layout.count() - 1, group)

	def _add_batch_settings(self) -> None:
		group = QGroupBox("Batch Configuration")
		form = QFormLayout()
		form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
		form.addRow("Batch Size:", QLabel("100"))
		form.addRow("Output:", QLabel("CSV"))
		group.setLayout(form)
		self.content_layout.insertWidget(self.content_layout.count() - 1, group)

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

		'''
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
		'''
