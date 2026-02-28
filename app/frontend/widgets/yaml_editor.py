from __future__ import annotations

from PyQt6.QtCore import QRegularExpression
from PyQt6.QtGui import QColor, QFont, QSyntaxHighlighter, QTextCharFormat, QTextDocument


class YamlSyntaxHighlighter(QSyntaxHighlighter):
    def __init__(self, parent: QTextDocument) -> None:
        super().__init__(parent)
        self._rules: list[tuple[QRegularExpression, QTextCharFormat]] = []

        self._key_format = QTextCharFormat()
        self._key_format.setForeground(QColor("#7ec8ff"))
        self._key_format.setFontWeight(QFont.Weight.DemiBold)

        comment_format = QTextCharFormat()
        comment_format.setForeground(QColor("#6f7f8f"))
        self._rules.append((QRegularExpression(r"#.*$"), comment_format))

        string_format = QTextCharFormat()
        string_format.setForeground(QColor("#b7e389"))
        self._rules.append((QRegularExpression(r"'[^']*'"), string_format))
        self._rules.append((QRegularExpression(r'"[^"\\]*(\\.[^"\\]*)*"'), string_format))

        bool_null_format = QTextCharFormat()
        bool_null_format.setForeground(QColor("#f7b267"))
        bool_null_format.setFontWeight(QFont.Weight.Bold)
        self._rules.append((QRegularExpression(r"\b(true|false|yes|no|on|off|null|~)\b"), bool_null_format))

        number_format = QTextCharFormat()
        number_format.setForeground(QColor("#ffd166"))
        self._rules.append((QRegularExpression(r"\b[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?\b"), number_format))

        marker_format = QTextCharFormat()
        marker_format.setForeground(QColor("#ff9f6b"))
        marker_format.setFontWeight(QFont.Weight.Bold)
        self._rules.append((QRegularExpression(r"^\s*-\s+"), marker_format))

    def highlightBlock(self, text: str) -> None:
        # Highlight keys before ":" separately so only the key token is styled.
        key_match = QRegularExpression(r"^\s*(?:-\s+)?([A-Za-z0-9_.-]+|\"[^\"]+\"|\'[^\']+\')(?=\s*:)").match(text)
        if key_match.hasMatch():
            start = key_match.capturedStart(1)
            length = key_match.capturedLength(1)
            self.setFormat(start, length, self._key_format)

        for regex, fmt in self._rules:
            it = regex.globalMatch(text)
            while it.hasNext():
                match = it.next()
                self.setFormat(match.capturedStart(), match.capturedLength(), fmt)
