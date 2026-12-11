"""Save case as (modal, centred, dimmed window behind) and Saved cases dialogs."""
import os

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog,
                               QFileDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView,
                               QLabel, QLineEdit, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from . import case_io as ci
from .widgets import muted, section_label


class Dimmer(QWidget):
    """Semi-transparent cover over the main window while a dialog is open."""
    def __init__(self, win):
        super().__init__(win)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, False)
        self.setGeometry(win.rect())
        self.show()
        self.raise_()

    def paintEvent(self, _e):
        QPainter(self).fillRect(self.rect(), QColor(10, 16, 24, 110))


def _exec_dimmed(dlg, win):
    dim = Dimmer(win)
    try:
        return dlg.exec()
    finally:
        dim.deleteLater()


class SaveAsDialog(QDialog):
    def __init__(self, win, name, location, available, prepared_by="", stl_name=None,
                 has_result=True):
        """available: {item key: (enabled, reason)}."""
        super().__init__(win)
        self.setWindowTitle("Save case as")
        self.setModal(True)
        self.setMinimumWidth(640)
        self.stl_name = stl_name or "geometry.stl"
        self.has_result = has_result
        L = QVBoxLayout(self)
        L.setContentsMargins(22, 18, 22, 18)
        L.setSpacing(8)
        t = QLabel("Save case as")
        t.setObjectName("caseName")
        L.addWidget(t)

        L.addWidget(section_label("Location"))
        row = QHBoxLayout()
        self.loc = QLineEdit(location)
        b = QPushButton("Browse...")
        b.clicked.connect(self._browse)
        row.addWidget(self.loc, 1)
        row.addWidget(b)
        L.addLayout(row)
        L.addWidget(section_label("Case folder name"))
        self.name = QLineEdit(name)
        L.addWidget(self.name)

        L.addWidget(section_label("Saved in the folder"))
        g = QGridLayout()
        g.setHorizontalSpacing(18)
        self.checks = {}
        for k, (key, label) in enumerate(ci.ITEMS):
            on, why = available.get(key, (True, ""))
            c = QCheckBox(label)
            c.setChecked(on)
            c.setEnabled(on)
            if not on:
                c.setToolTip(why)
                c.setText(f"{label} — {why}")
            c.toggled.connect(self._update)
            self.checks[key] = c
            g.addWidget(c, k // 2, k % 2)
        L.addLayout(g)

        box = QFrame()
        box.setObjectName("grayBox")
        B = QGridLayout(box)
        B.setContentsMargins(12, 10, 12, 10)
        self.pdf = QCheckBox("Generate PDF report")
        self.pdf.setChecked(True)
        self.pdf.toggled.connect(self._update)
        self.paper = QComboBox()
        self.paper.addItems(["A4", "Letter"])
        self.waves = QComboBox()
        self.waves.addItem("All beats", "all")
        self.waves.addItem("Last beat only", "last")
        self.prep = QLineEdit(prepared_by)
        self.prep.setPlaceholderText("your name (shown on the report)")
        B.addWidget(self.pdf, 0, 0, 1, 4)
        B.addWidget(QLabel("Paper"), 1, 0)
        B.addWidget(self.paper, 1, 1)
        B.addWidget(QLabel("Waveforms"), 1, 2)
        B.addWidget(self.waves, 1, 3)
        B.addWidget(QLabel("Prepared by"), 2, 0)
        B.addWidget(self.prep, 2, 1, 1, 3)
        d = muted("The report: summary, geometry and tree images, every setting with its "
                  "source, the boundary conditions, the FFR table, every inlet/outlet "
                  "waveform, warnings and the folder's files.")
        d.setWordWrap(True)
        B.addWidget(d, 3, 0, 1, 4)
        for w in (self.paper, self.waves, self.prep):
            w.setEnabled(True)
        L.addWidget(box)

        L.addWidget(section_label("Folder layout"))
        self.preview = QLabel()
        self.preview.setObjectName("layoutPreview")
        self.preview.setTextInteractionFlags(Qt.TextSelectableByMouse)
        L.addWidget(self.preview)
        self.where = muted("")
        self.where.setWordWrap(True)
        L.addWidget(self.where)

        row = QHBoxLayout()
        row.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        self.ok = QPushButton("Save")
        self.ok.setObjectName("primary")
        self.ok.setDefault(True)
        self.ok.clicked.connect(self.accept)
        row.addWidget(cancel)
        row.addWidget(self.ok)
        L.addLayout(row)
        self.name.textChanged.connect(self._update)
        self.loc.textChanged.connect(self._update)
        self.setStyleSheet(
            f"QFrame#grayBox {{ background: {win.theme.c['note_bg']}; border-radius: 8px; }}"
            "QLabel#layoutPreview { font-family: Consolas, 'JetBrains Mono', monospace;"
            " font-size: 12px; }")
        self._update()

    def _browse(self):
        p = QFileDialog.getExistingDirectory(self, "Location", self.loc.text())
        if p:
            self.loc.setText(p)

    def _update(self, *_):
        for w in (self.paper, self.waves, self.prep):
            w.setEnabled(self.pdf.isChecked())
        n = ci.safe_name(self.name.text())
        self.preview.setText(ci.layout_text(n, self.items(), self.pdf.isChecked(),
                                            self.stl_name, self.has_result))
        folder = os.path.join(self.loc.text().strip(), n)
        exists = os.path.isdir(folder) and os.listdir(folder)
        is_case = ci.read_case(folder, quiet=True) is not None if exists else False
        self.where.setText(f"Folder: {folder}" + (
            " — a saved case is there: it will be replaced" if is_case else
            " — not empty: the case's files are added to it" if exists else ""))
        self.ok.setEnabled(bool(self.loc.text().strip()) and bool(self.name.text().strip()))

    def items(self):
        return {k for k, c in self.checks.items() if c.isChecked() and c.isEnabled()}

    def options(self):
        return dict(location=self.loc.text().strip(), name=ci.safe_name(self.name.text()),
                    items=sorted(self.items()), pdf=self.pdf.isChecked(),
                    paper=self.paper.currentText(), waves=self.waves.currentData(),
                    prepared_by=self.prep.text().strip())


class SavedCasesDialog(QDialog):
    """Recent cases (from the app settings) and a button to open any case folder."""
    def __init__(self, win, recent):
        super().__init__(win)
        self.setWindowTitle("Saved cases")
        self.setModal(True)
        self.setMinimumSize(720, 380)
        self.choice = None
        self.removed = []
        L = QVBoxLayout(self)
        L.setContentsMargins(22, 18, 22, 18)
        t = QLabel("Saved cases")
        t.setObjectName("caseName")
        L.addWidget(t)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Case", "Saved", "Lowest FFR", "Folder"])
        self.table.verticalHeader().hide()
        self.table.setShowGrid(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setStretchLastSection(True)
        hh.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.table.doubleClicked.connect(lambda _i: self._open())
        L.addWidget(self.table, 1)
        self.recent = list(recent)
        self._fill()
        row = QHBoxLayout()
        browse = QPushButton("Open a case folder...")
        browse.clicked.connect(self._browse)
        rm = QPushButton("Remove from list")
        rm.clicked.connect(self._remove)
        row.addWidget(browse)
        row.addWidget(rm)
        row.addStretch(1)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        self.open_btn = QPushButton("Open")
        self.open_btn.setObjectName("primary")
        self.open_btn.clicked.connect(self._open)
        row.addWidget(close)
        row.addWidget(self.open_btn)
        L.addLayout(row)
        L.addWidget(muted("The list is kept in your app settings; the cases stay in their "
                          "folders."))

    def _fill(self):
        self.table.setRowCount(len(self.recent))
        for r, c in enumerate(self.recent):
            ok = os.path.exists(os.path.join(c["folder"], "case.json"))
            m = c.get("min_ffr")
            vals = [c.get("name", "?"), (c.get("saved") or "").replace("T", " "),
                    "–" if m is None else f"{m:.2f}",
                    c["folder"] + ("" if ok else "  (missing)")]
            for j, v in enumerate(vals):
                it = QTableWidgetItem("" if j == 3 else v)
                if not ok:
                    it.setForeground(QColor("#8a94a0"))
                self.table.setItem(r, j, it)
            # the path as a label: the theme's item padding elides long cell text early
            lab = QLabel(vals[3])
            lab.setToolTip(vals[3])
            lab.setContentsMargins(8, 0, 8, 0)
            lab.setAttribute(Qt.WA_TransparentForMouseEvents)
            if not ok:
                lab.setStyleSheet("color: #8a94a0;")
            self.table.setCellWidget(r, 3, lab)
        if self.recent:
            self.table.selectRow(0)

    def _row(self):
        rows = self.table.selectionModel().selectedRows()
        return rows[0].row() if rows else None

    def _open(self):
        r = self._row()
        if r is not None:
            self.choice = self.recent[r]["folder"]
            self.accept()

    def _remove(self):
        r = self._row()
        if r is not None:
            self.removed.append(self.recent.pop(r)["folder"])
            self._fill()

    def _browse(self):
        start = self.recent[0]["folder"] if self.recent else ci.default_location()
        p = QFileDialog.getExistingDirectory(self, "Case folder", os.path.dirname(start))
        if p:
            self.choice = p
            self.accept()
