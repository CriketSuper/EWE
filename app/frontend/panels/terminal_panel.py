import locale
import os
import platform
import shlex
from pathlib import Path

from PyQt6.QtCore import QProcess, Qt
from PyQt6.QtGui import QKeyEvent, QTextCursor
from PyQt6.QtWidgets import QMainWindow, QTextEdit, QVBoxLayout, QWidget

from app.frontend.controls import handle_terminal_command


class MainWindowTerminal(QWidget):
    def __init__(self, main_window: QMainWindow = None) -> None:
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
    def __init__(self, parent: QWidget = None, main_window: QMainWindow = None) -> None:
        super().__init__(parent)
        self.main_window = main_window
        self.cwd = str(Path(os.getcwd()))
        self.prompt = self._make_prompt()
        self._input_locked = False
        self._queue: list[str] = []
        self._process = QProcess(self)
        self._process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self._process.readyReadStandardOutput.connect(self._on_process_output)
        self._process.finished.connect(self._on_process_finished)
        self._shell_program, self._shell_args_prefix = self._resolve_shell()
        preferred = locale.getpreferredencoding(False)
        self._encoding = preferred if preferred and "utf" in preferred.lower() else "cp866"
        self.setStyleSheet(
            "background-color: #1e1e1e; color: #cccccc; font-family: 'Consolas', monospace; font-size: 11pt;"
        )
        self.insertPlainText(self.prompt)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)

    def _make_prompt(self) -> str:
        return f"{self.cwd}> "

    def get_current_command(self) -> str:
        """Return the text entered after the last prompt."""
        curr_text = self.toPlainText()
        last_prompt_idx = curr_text.rfind(self.prompt)
        if last_prompt_idx != -1:
            return curr_text[last_prompt_idx + len(self.prompt) :].strip()
        return ""

    def append_output(self, text: str) -> None:
        """Append `text` into the terminal output area and re-print prompt."""
        self.moveCursor(QTextCursor.MoveOperation.End)
        if not self.toPlainText().endswith("\n"):
            self.insertPlainText("\n")
        self.insertPlainText(text)
        if not text.endswith("\n"):
            self.insertPlainText("\n")
        self.insertPlainText("\n")
        self._append_prompt()
        self.ensureCursorVisible()

    def _append_prompt(self) -> None:
        self.prompt = self._make_prompt()
        self.insertPlainText(self.prompt)
        self.ensureCursorVisible()

    def _on_process_output(self) -> None:
        data = bytes(self._process.readAllStandardOutput())
        if not data:
            return
        text = data.decode(self._encoding, errors="replace")
        self.moveCursor(QTextCursor.MoveOperation.End)
        self.insertPlainText(text)
        self.ensureCursorVisible()

    def _on_process_finished(self, exit_code: int, _status: QProcess.ExitStatus) -> None:
        if exit_code not in (0, None):
            self.moveCursor(QTextCursor.MoveOperation.End)
            self.insertPlainText(f"\n[exit {exit_code}]\n")
        self._input_locked = False
        if self._queue:
            next_cmd = self._queue.pop(0)
            self._start_system_command(next_cmd)
        else:
            if not self.toPlainText().endswith("\n"):
                self.insertPlainText("\n")
            self._append_prompt()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if self._handle_copy_paste(event):
            return
        if self._input_locked:
            return
        cursor = self.textCursor()

        if event.key() == Qt.Key.Key_Backspace:
            curr_text = self.toPlainText()
            last_prompt_pos = curr_text.rfind(self.prompt) + len(self.prompt)
            if cursor.position() <= last_prompt_pos:
                return

        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            command = self.get_current_command()
            self.execute_command(command)
            return

        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Up):
            curr_text = self.toPlainText()
            last_prompt_pos = curr_text.rfind(self.prompt) + len(self.prompt)
            if cursor.position() <= last_prompt_pos:
                return

        last_prompt_pos = self.toPlainText().rfind(self.prompt) + len(self.prompt)
        if cursor.position() < last_prompt_pos:
            cursor.movePosition(QTextCursor.MoveOperation.End)
            self.setTextCursor(cursor)

        super().keyPressEvent(event)

    def _handle_copy_paste(self, event: QKeyEvent) -> bool:
        if event.modifiers() == (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier):
            if event.key() == Qt.Key.Key_C:
                self.copy()
                return True
            if event.key() == Qt.Key.Key_V:
                self.moveCursor(QTextCursor.MoveOperation.End)
                self.paste()
                return True
        return False

    def execute_command(self, cmd: str) -> None:
        """Execute `cmd` entered by the user.

        Command parsing and dispatch is delegated to `handle_terminal_command`.
        """
        if not cmd:
            self.append_output("")
            return

        if cmd.lower() in ("clear", "cls"):
            self.clear()
            self._append_prompt()
            return

        # Delegate parsing/dispatch to controls handler
        response = handle_terminal_command(self.main_window, cmd)
        if response is not None:
            self.append_output(response)
            return

        if self._try_handle_cd(cmd):
            self.append_output("")
            return

        self._start_system_command(cmd)

    def _try_handle_cd(self, cmd: str) -> bool:
        parts = shlex.split(cmd, posix=(os.name != "nt"))
        if not parts:
            return False
        if parts[0].lower() != "cd":
            return False
        target = parts[1] if len(parts) > 1 else str(Path.home())
        try:
            next_path = Path(target)
            if not next_path.is_absolute():
                next_path = Path(self.cwd) / next_path
            next_path = next_path.resolve()
            if next_path.exists() and next_path.is_dir():
                self.cwd = str(next_path)
            else:
                self.append_output(f"[ERROR] Directory not found: {next_path}")
            return True
        except Exception as exc:
            self.append_output(f"[ERROR] {exc}")
            return True

    def _start_system_command(self, cmd: str) -> None:
        if self._process.state() != QProcess.ProcessState.NotRunning:
            self._queue.append(cmd)
            self.append_output(f"[INFO] Queued: {cmd}")
            return

        self._input_locked = True
        if not self.toPlainText().endswith("\n"):
            self.insertPlainText("\n")
        self._process.setWorkingDirectory(self.cwd)
        self._process.start(self._shell_program, [*self._shell_args_prefix, cmd])

    def _resolve_shell(self) -> tuple[str, list[str]]:
        system_name = platform.system().lower()

        if system_name == "windows":
            if Path(
                os.environ.get("WINDIR", "C:\\Windows"), "System32", "WindowsPowerShell", "v1.0", "powershell.exe"
            ).exists():
                return "powershell.exe", ["-NoProfile", "-Command"]
            return "pwsh", ["-NoProfile", "-Command"]

        if system_name == "linux":
            if Path("/bin/bash").exists():
                return "/bin/bash", ["-lc"]
            return "/bin/sh", ["-lc"]

        return "/bin/sh", ["-lc"]
