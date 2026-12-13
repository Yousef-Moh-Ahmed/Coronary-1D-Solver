"""Settings / Appearance: edit the colours of each mode separately, live; reset per mode."""
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QColorDialog, QComboBox, QDialog, QGridLayout, QHBoxLayout,
                               QLabel, QLineEdit, QPushButton, QVBoxLayout)

from .theme import DEFAULTS, EDITABLE


class AppearanceDialog(QDialog):
    def __init__(self, theme, on_change, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Appearance")
        self.setModal(True)
        self.theme, self.on_change = theme, on_change
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel("Edit colours of"))
        self.mode = QComboBox()
        self.mode.addItems(["Bright mode", "Dark mode"])
        self.mode.setCurrentIndex(0 if theme.mode == "bright" else 1)
        self.mode.currentIndexChanged.connect(self._fill)
        top.addWidget(self.mode)
        top.addStretch(1)
        lay.addLayout(top)
        note = QLabel("Changes apply immediately to the whole GUI (panels, tables, plots, "
                      "3D view) and are saved for your user account, not in case folders. "
                      "The PDF report always uses its own print style.")
        note.setObjectName("muted")
        note.setWordWrap(True)
        lay.addWidget(note)
        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(10)
        self.rows = {}
        for r, (key, label) in enumerate(EDITABLE):
            sw = QPushButton()
            sw.setFixedSize(34, 22)
            sw.setCursor(Qt.PointingHandCursor)
            sw.clicked.connect(lambda _=False, k=key: self._pick(k))
            ed = QLineEdit()
            ed.setFixedWidth(90)
            ed.editingFinished.connect(lambda k=key: self._typed(k))
            self.grid.addWidget(QLabel(label), r, 0)
            self.grid.addWidget(sw, r, 1)
            self.grid.addWidget(ed, r, 2)
            self.rows[key] = (sw, ed)
        lay.addLayout(self.grid)
        bot = QHBoxLayout()
        self.reset = QPushButton("Reset to default colors")
        self.reset.clicked.connect(self._reset)
        close = QPushButton("Close")
        close.setObjectName("primary")
        close.clicked.connect(self.accept)
        bot.addWidget(self.reset)
        bot.addStretch(1)
        bot.addWidget(close)
        lay.addLayout(bot)
        self._fill()

    def _m(self):
        return "bright" if self.mode.currentIndex() == 0 else "dark"

    def _value(self, key):
        m = self._m()
        return self.theme.overrides[m].get(key, DEFAULTS[m][key])

    def _fill(self, *_):
        self.reset.setText(f"Reset {'bright' if self._m() == 'bright' else 'dark'} "
                           f"mode to default colors")
        for key, (sw, ed) in self.rows.items():
            v = self._value(key)
            sw.setStyleSheet(f"background: {v}; border: 1px solid #8892a0; border-radius: 4px;")
            ed.setText(v)

    def _set(self, key, value):
        m = self._m()
        if value.lower() == DEFAULTS[m][key].lower():
            self.theme.overrides[m].pop(key, None)
        else:
            self.theme.overrides[m][key] = value
        self._fill()
        self.on_change()

    def _pick(self, key):
        c = QColorDialog.getColor(QColor(self._value(key)), self, "Choose colour")
        if c.isValid():
            self._set(key, c.name())

    def _typed(self, key):
        txt = self.rows[key][1].text().strip()
        if QColor(txt).isValid():
            self._set(key, QColor(txt).name())
        else:
            self._fill()

    def _reset(self):
        self.theme.overrides[self._m()] = {}
        self._fill()
        self.on_change()
