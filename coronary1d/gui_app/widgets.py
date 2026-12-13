"""Reusable widgets: card frame, collapsible side panel with a thin vertical restore tab,
log panel, status bar (task, progress, %, elapsed, Cancel), segmented two-button selector."""
import html
import time

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QFont, QPainter, QTextCursor
from PySide6.QtWidgets import (QAbstractButton, QFrame, QHBoxLayout, QLabel, QPlainTextEdit,
                               QProgressBar, QPushButton, QScrollArea, QSizePolicy,
                               QStackedWidget, QVBoxLayout, QWidget)


class Card(QFrame):
    """White rounded panel (#card in the stylesheet)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setAttribute(Qt.WA_StyledBackground, True)


class VerticalTab(QAbstractButton):
    """Thin vertical button with rotated text ("Settings ›" / "‹ Info")."""

    def __init__(self, text, parent=None):
        super().__init__(parent)
        self.setObjectName("rail")
        self.setText(text)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedWidth(28)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        self._fg, self._bg, self._border = "#1b2430", "#ffffff", "#d8dee5"

    def set_colors(self, fg, bg, border):
        self._fg, self._bg, self._border = fg, bg, border
        self.update()

    def sizeHint(self):
        return QSize(28, 120)

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self.rect().adjusted(0, 0, -1, -1)
        p.setPen(self._border_pen())
        p.setBrush(self._qcolor(self._bg))
        p.drawRoundedRect(r, 8, 8)
        p.setPen(self._qcolor(self._fg))
        p.translate(self.width() / 2 + 5, 14)
        p.rotate(90)
        p.drawText(0, 0, self.text())

    def _qcolor(self, s):
        from PySide6.QtGui import QColor
        return QColor(s)

    def _border_pen(self):
        from PySide6.QtGui import QPen
        return QPen(self._qcolor(self._border))


class CollapsiblePanel(QWidget):
    """Side panel: card with a title row ("SETTINGS" ... "‹ Hide") and scrollable body.
    Hidden, it collapses to a thin VerticalTab that restores it when clicked."""
    toggled = Signal(bool)          # True = shown

    def __init__(self, title, side, parent=None):
        super().__init__(parent)
        self.side = side            # 'left' or 'right'
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.card = Card()
        cl = QVBoxLayout(self.card)
        cl.setContentsMargins(14, 12, 14, 12)
        cl.setSpacing(8)
        head = QHBoxLayout()
        self.title = QLabel(title.upper())
        self.title.setObjectName("panelTitle")
        self.hide_btn = QPushButton("‹ Hide" if side == "left" else "Hide ›")
        self.hide_btn.setObjectName("small")
        self.hide_btn.setCursor(Qt.PointingHandCursor)
        self.hide_btn.clicked.connect(lambda: self.set_shown(False))
        head.addWidget(self.title)
        head.addStretch(1)
        head.addWidget(self.hide_btn)
        cl.addLayout(head)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.pages = QStackedWidget()
        self.scroll.setWidget(self.pages)
        cl.addWidget(self.scroll, 1)
        self.rail = VerticalTab(f"{title} ›" if side == "left" else f"‹ {title}")
        self.rail.clicked.connect(lambda: self.set_shown(True))
        self.rail.hide()
        lay.addWidget(self.card)
        lay.addWidget(self.rail)
        self._shown = True

    def add_page(self, w):
        """One page per tab; pages are kept, only the current one is shown."""
        self.pages.addWidget(w)

    def show_page(self, w):
        self.pages.setCurrentWidget(w)
        for i in range(self.pages.count()):     # height follows the visible page only
            pg = self.pages.widget(i)
            pg.setSizePolicy(QSizePolicy.Preferred,
                             QSizePolicy.Preferred if pg is w else QSizePolicy.Ignored)
        self.pages.adjustSize()

    def is_shown(self):
        return self._shown

    def set_shown(self, on):
        if on == self._shown:
            return
        self._shown = on
        self.card.setVisible(on)
        self.rail.setVisible(not on)
        if on:
            self.setMinimumWidth(180)
            self.setMaximumWidth(16777215)
        else:
            self.setMinimumWidth(28)
            self.setMaximumWidth(28)
        self.toggled.emit(on)


class LogPanel(Card):
    """LOG: timestamped lines, warnings amber, errors red (theme colours)."""
    hide_requested = Signal()

    def __init__(self, theme, parent=None):
        super().__init__(parent)
        self.theme = theme
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(4)
        head = QHBoxLayout()
        t = QLabel("LOG")
        t.setObjectName("panelTitle")
        self.hide_btn = QPushButton("Hide")
        self.hide_btn.setObjectName("small")
        self.hide_btn.clicked.connect(self.hide_requested.emit)
        head.addWidget(t)
        head.addStretch(1)
        head.addWidget(self.hide_btn)
        lay.addLayout(head)
        self.text = QPlainTextEdit()
        self.text.setObjectName("log")
        self.text.setReadOnly(True)
        self.text.setMaximumBlockCount(20000)
        lay.addWidget(self.text, 1)
        self.entries = []           # (hh:mm:ss, level, message) -- for log.txt and the PDF

    def add(self, msg, level=None):
        """level: None (auto: 'warning'/'error' from the text), 'info', 'warn', 'error'."""
        for line in str(msg).splitlines() or [""]:
            lv = level or _classify(line)
            ts = time.strftime("%H:%M:%S")
            self.entries.append((ts, lv, line))
            self._append_html(ts, lv, line)

    def _append_html(self, ts, lv, line):
        c = self.theme.c
        col = {"warn": c["log_warn"], "error": c["log_error"]}.get(lv, c["text"])
        self.text.appendHtml(f'<span style="color:{col}; white-space:pre">'
                             f'[{ts}] {html.escape(line)}</span>')
        self.text.moveCursor(QTextCursor.End)

    def recolor(self):
        """Re-render every line with the current theme (after a mode switch)."""
        self.text.clear()
        for ts, lv, line in self.entries:
            self._append_html(ts, lv, line)

    def plain_text(self):
        return "\n".join(f"[{ts}] {line}" for ts, _lv, line in self.entries)


def _classify(line):
    s = line.strip().lower()
    # 'rejected' alone is not an error: the converter logs "(5 rejected: no tube
    # behind them)" for candidate vessel ends it correctly turned down
    if s.startswith(("traceback", "error", "⚠ refused", "result invalid")) or \
            " error:" in s or "refused" in s or "failed" in s:
        return "error"
    if "warning" in s or s.startswith(("!", "⚠")) or "<--" in s:
        return "warn"
    return "info"


class StatusBar(Card):
    """Task text · progress bar · % · Elapsed mm:ss · Cancel."""
    cancel_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 8, 14, 8)
        lay.setSpacing(12)
        self.task = QLabel("Ready")
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(7)
        self.pct = QLabel("0%")
        self.pct.setObjectName("muted")
        self.elapsed = QLabel("Elapsed 00:00")
        self.elapsed.setObjectName("muted")
        self.cancel = QPushButton("Cancel")
        self.cancel.setEnabled(False)
        self.cancel.clicked.connect(self.cancel_requested.emit)
        lay.addWidget(self.task)
        lay.addWidget(self.bar, 1)
        lay.addWidget(self.pct)
        lay.addWidget(self.elapsed)
        lay.addWidget(self.cancel)
        self._t0 = None
        self._timer = QTimer(self)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self._tick)

    def start(self, text):
        self.task.setText(text)
        self.set_fraction(0.0)
        self._t0 = time.monotonic()
        self._tick()
        self._timer.start()
        self.cancel.setEnabled(True)

    def set_text(self, text):
        self.task.setText(text)

    def set_fraction(self, f):
        f = min(max(float(f), 0.0), 1.0)
        self.bar.setValue(int(round(f * 1000)))
        self.pct.setText(f"{int(f * 100)}%")

    def finish(self, text, fraction=None):
        self._timer.stop()
        self._tick()
        self.task.setText(text)
        if fraction is not None:
            self.set_fraction(fraction)
        self.cancel.setEnabled(False)

    def _tick(self):
        if self._t0 is None:
            return
        s = int(time.monotonic() - self._t0)
        self.elapsed.setText(f"Elapsed {s // 60:02d}:{s % 60:02d}")


class Segmented(QWidget):
    """Two (or more) side-by-side buttons, one selected (accent-filled)."""
    changed = Signal(int)

    def __init__(self, labels, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.buttons = []
        for i, t in enumerate(labels):
            b = QPushButton(t)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, k=i: self.set_index(k, emit=True))
            lay.addWidget(b)
            self.buttons.append(b)
        lay.addStretch(1)
        self.index = 0
        self.set_index(0)

    def set_index(self, k, emit=False):
        self.index = k
        for i, b in enumerate(self.buttons):
            b.setObjectName("segOn" if i == k else "segOff")
            b.style().unpolish(b)
            b.style().polish(b)
        if emit:
            self.changed.emit(k)


def section_label(text):
    lab = QLabel(text)
    lab.setObjectName("sectionLabel")
    return lab


def muted(text, wrap=True):
    lab = QLabel(text)
    lab.setObjectName("muted")
    lab.setWordWrap(wrap)
    return lab
