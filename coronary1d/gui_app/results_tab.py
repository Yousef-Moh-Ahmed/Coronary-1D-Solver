"""Tab 4 · Results: the tree coloured by FFR, the FFR table (two-way selection with the
3D view), every inlet/outlet waveform on its own (all beats, or the last), and the CSV
exports. Reads the result the Solve tab wrote (<tree>_ffr.json); never re-solves.
Definitions of lesion, DR and FFR: results_tools.py."""
import os

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFileDialog,
                               QHBoxLayout, QHeaderView, QLabel, QPushButton, QStyle,
                               QStyledItemDelegate, QTableWidget, QTableWidgetItem,
                               QWidget)

from . import results_tools as rt
from .plots import WavePlot
from .prep_tabs import _box, _fit_height, _set_box, _shrinkable
from .stl_tools import ROOT
from .tabs import Tab
from .widgets import Segmented, muted, section_label

HEAD = ["Segment", "FFR", "L [mm]", "r min", "DR %", "Lesions"]
PREFIX = "ffr:"
PAD = 3                    # px left of each cell's text (compact: all six columns fit)


class _Cells(QStyledItemDelegate):
    """Paints the FFR table itself: flagged rows light red, selected rows light blue,
    and FFR < 0.80 bold red even on a selected row (the style sheet would turn it to
    plain text colour)."""
    def __init__(self, tab):
        super().__init__(tab.table)
        self.tab = tab

    def paint(self, p, opt, idx):
        c = self.tab.win.theme.c
        sel = bool(opt.state & QStyle.State_Selected)
        bg = c["row_selected"] if sel else idx.data(Qt.UserRole + 1)
        if bg:
            p.fillRect(opt.rect, QColor(bg))
        p.save()
        f = QFont(opt.font)
        f.setBold(bool(idx.data(Qt.UserRole + 2)))
        p.setFont(f)
        p.setPen(QColor(c["flag_text"] if idx.data(Qt.UserRole + 2) else c["text"]))
        p.drawText(opt.rect.adjusted(PAD, 0, 0, 0), Qt.AlignLeft | Qt.AlignVCenter,
                   idx.data(Qt.DisplayRole) or "")
        p.setPen(QColor(c["row_line"]))
        p.drawLine(opt.rect.bottomLeft(), opt.rect.bottomRight())
        p.restore()

    def sizeHint(self, opt, idx):
        f = QFont(opt.font)
        f.setBold(bool(idx.data(Qt.UserRole + 2)))
        fm = QFontMetrics(f)
        return QSize(fm.horizontalAdvance(idx.data(Qt.DisplayRole) or "") + 2 * PAD,
                     fm.height() + 12)


class ResultsTab(Tab):
    title = "Tree coloured by FFR"

    def build(self):
        self.res = None
        self._loaded = None
        self.view_mode = 0
        self.wave = None

        self.s.addWidget(section_label("View"))
        self.mode = Segmented(["3D tree", "Waveforms"])
        self.mode.changed.connect(self.set_view)
        self.s.addWidget(self.mode)
        self.s.addWidget(section_label("Waveform"))
        self.wsel = QComboBox()
        _shrinkable(self.wsel)
        self.wsel.currentIndexChanged.connect(self.show_wave)
        self.s.addWidget(self.wsel)
        self.last = QCheckBox("Last beat only")
        self.last.setToolTip("Off: every beat the solve computed, dashed lines at the "
                             "beat boundaries. On: the last (converged) beat, from "
                             "which FFR is taken.")
        self.last.toggled.connect(self.show_wave)
        self.s.addWidget(self.last)
        self.exp_w = QPushButton("Export all waveforms (CSV)")
        self.exp_w.clicked.connect(lambda: self.export_waves())
        self.exp_t = QPushButton("Export FFR table (CSV)")
        self.exp_t.clicked.connect(lambda: self.export_table())
        self.s.addWidget(self.exp_w)
        self.s.addWidget(self.exp_t)

        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(6)
        self.b_conv = QLabel("")
        self.b_flag = QLabel("")
        self.b_state = QLabel("")
        for b in (self.b_conv, self.b_flag, self.b_state):
            h.addWidget(b)
        h.addStretch(1)
        self.i.addWidget(row)
        self.problem_box = _box("warn")
        self.problem_box.hide()
        self.i.addWidget(self.problem_box)
        self.table = QTableWidget(0, len(HEAD))
        self.table.setHorizontalHeaderLabels(HEAD)
        t = self.table
        t.verticalHeader().hide()
        t.setShowGrid(False)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.setSelectionMode(QAbstractItemView.SingleSelection)
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        t.setFocusPolicy(Qt.NoFocus)
        t.setTextElideMode(Qt.ElideNone)
        t.setItemDelegate(_Cells(self))
        t.horizontalHeader().setStyleSheet(
            f"QHeaderView::section {{ padding: 6px {PAD}px; font-weight: normal; }}")
        hh = t.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        t.itemSelectionChanged.connect(self._row_selected)
        self.i.addWidget(t)
        self.note = muted("")
        self.note.setWordWrap(True)
        self.i.addWidget(self.note)
        self._enable(False)

    # ---------------------------------------------------------------- loading
    def _result_path(self):
        st = self.win.tabs[2]
        p = getattr(st, "result", None)
        return (p, st.tree_path) if p and os.path.exists(p) and st.tree_path else (None, None)

    def load(self, force=False):
        p, tree = self._result_path()
        key = (p, os.path.getmtime(p)) if p else None
        if key == self._loaded and not force:
            return
        self._loaded = key
        self.res = None
        if p:
            try:
                self.res = rt.load_result(p, tree)
            except Exception as e:
                self.win.log.add(f"Could not read the result {p}: {e}", "error")
        self._fill()
        if self.res:
            self._log_summary()

    def _quantity(self):
        return "Pd/Pa" if self.res and self.res["state"] == "rest" else "FFR"

    def _fill(self):
        r = self.res
        t = self.table
        t.blockSignals(True)
        t.clearSelection()
        rows = r["rows"] if r else []
        t.setRowCount(len(rows))
        t.setHorizontalHeaderLabels([HEAD[0], self._quantity()] + HEAD[2:])
        c = self.win.theme.c
        for k, row in enumerate(rows):
            for j, txt in enumerate(rt.fmt_row(row)):
                it = QTableWidgetItem(txt)
                it.setData(Qt.UserRole, row["name"])
                it.setData(Qt.UserRole + 1, c["row_flagged"] if row["flagged"] else None)
                it.setData(Qt.UserRole + 2, j == 1 and row["low"])
                t.setItem(k, j, it)
        t.blockSignals(False)
        _fit_height(t, 30)
        self._enable(bool(r))
        if not r:
            for b in (self.b_conv, self.b_flag, self.b_state):
                b.hide()
            self.problem_box.hide()
            self.note.setText("No result yet: solve in step 3.")
            self._fill_waves()
            return
        n = r["cycles"]
        if r["converged"]:
            self._badge(self.b_conv, "badgeOk", "Converged" + (f" · {n} cycles" if n else ""))
        else:
            self._badge(self.b_conv, "badgeErr", "Not converged" +
                        (f" after {n} cycles" if n else ""))
        k = sum(row["low"] for row in rows)
        q = self._quantity()
        if not r["valid"]:
            self._badge(self.b_flag, "badgeErr", "RESULT INVALID")
            _set_box(self.problem_box, "warn", "The solver marked this result invalid: "
                     + "; ".join(r["problems"]) + ". The tree is not coloured.")
        else:
            self.problem_box.hide()
            self._badge(self.b_flag, "badgeWarn" if k else "badgeOk",
                        f"{k} segment{'s' if k != 1 else ''} {q} < 0.80" if k
                        else f"No segment {q} < 0.80")
        if r["state"] == "rest":
            self._badge(self.b_state, "badgeInfo", "Rest: Pd/Pa, not FFR")
        else:
            self.b_state.hide()
        self.note.setText(
            f"Shaded rows: a lesion, or {q} < 0.80 (bold red). {q}: cycle-mean pressure "
            "at the segment's distal end over the inlet mean, last beat. A lesion is a "
            "narrowing the solver models as a pressure-drop element (deepest point at "
            "least 10 % below the healthy reference radius). DR %: the largest diameter "
            "reduction among the segment's lesions, 1 − r min/r ref; – = no lesion. "
            "Click a row to highlight the segment in the 3D view.")
        self._fill_waves()

    def _badge(self, b, kind, text):
        b.setObjectName(kind)
        b.setText(text)
        b.style().unpolish(b)
        b.style().polish(b)
        b.show()

    def _enable(self, on):
        for w in (self.mode, self.wsel, self.last, self.exp_t):
            w.setEnabled(on)
        self.exp_w.setEnabled(on and bool(self.res and self.res["waves"]["items"]))

    def _log_summary(self):
        r = self.res
        from coronary1d.params import Params
        n = f" after {r['cycles']} cycles" if r["cycles"] else ""
        if r["converged"]:
            self.win.log.add(f"Converged{n} (tolerance {Params().tol * 100:g}%)")
        else:
            self.win.log.add(f"NOT converged{n}", "warn")
        k = sum(row["low"] for row in r["rows"])
        if k:
            self.win.log.add(f"{k} segment{'s' if k != 1 else ''} with {self._quantity()} "
                             "< 0.80", "warn")
        if not r["valid"]:
            self.win.log.add("RESULT INVALID: " + "; ".join(r["problems"]), "error")

    # ---------------------------------------------------------------- 3D
    def _draw(self):
        v = self.win.view
        v.clear("ffr")
        if not self.res:
            return
        c = self.win.theme
        for row in self.res["rows"]:
            cl = row["centerline"]
            if cl is None or len(cl) < 2:
                continue
            k = rt.ffr_class(row["ffr"]) if self.res["valid"] else None
            v.add_polyline(PREFIX + row["name"], cl, c.color(k or "text2"), width=6,
                           role="ffr")

    def activate(self):
        self.load()
        v = self.win.view
        if self.wave is None:
            self.wave = WavePlot(self.win.theme)
            v.add_page(self.wave)
        for role in ("demo", "surface", "tree", "outlet"):
            v.set_visible(role, False)
        v.select_recolors = False
        self._draw()
        v.set_visible("ffr", True)
        sel = self._selected_name()
        v.highlight(PREFIX + sel if sel else None)
        self.set_view(self.mode.index)

    def deactivate(self):
        v = self.win.view
        v.set_visible("ffr", False)
        v.select_recolors = True
        v.highlight(None)
        v.show_page(None)
        v.hint.show()
        v.reset_btn.show()

    def set_view(self, k):
        self.view_mode = k
        v = self.win.view
        if k == 1:
            v.show_page(self.wave)
            v.hint.hide()
            v.reset_btn.hide()
            self.win.set_view_title("Waveforms")
            self.show_wave()
        else:
            v.show_page(None)
            v.hint.show()
            v.reset_btn.show()
            self._title()
            self.win.set_footer(self._legend())

    def _legend(self):
        c = self.win.theme.c
        sq = lambda k: f'<span style="color:{c[k]}">■</span>'   # noqa: E731
        q = self._quantity()
        return (f"{q} {sq('ffr_green')} ≥ 0.90 green {sq('ffr_amber')} 0.80–0.90 "
                f"amber {sq('ffr_red')} &lt; 0.80 red")

    def _title(self):
        if self.view_mode == 1:
            return
        sel = self._selected_name()
        q = "Pd/Pa (rest)" if self._quantity() == "Pd/Pa" else "FFR"
        self.win.set_view_title(f"Tree coloured by {q}" +
                                (f" · selected: {sel}" if sel else ""))

    # ---------------------------------------------------------------- selection
    def _selected_name(self):
        rows = self.table.selectionModel().selectedRows()
        return self.table.item(rows[0].row(), 0).data(Qt.UserRole) if rows else None

    def _row_selected(self):
        n = self._selected_name()
        self.win.view.highlight(PREFIX + n if n else None)
        self._title()
        if n and self.view_mode == 1 and self.res:      # outlet row: show its pressure
            k = self.wsel.findData(f"pout:{n}")
            if k >= 0:
                self.wsel.setCurrentIndex(k)

    def picked(self, name):
        n = name[len(PREFIX):] if name.startswith(PREFIX) else None
        for k in range(self.table.rowCount()):
            if self.table.item(k, 0).data(Qt.UserRole) == n:
                self.table.selectRow(k)
                self.win.log.add(f"clicked: {n}")
                return
        self.table.clearSelection()

    # ---------------------------------------------------------------- waveforms
    def _fill_waves(self):
        self.wsel.blockSignals(True)
        self.wsel.clear()
        if self.res:
            for it in self.res["waves"]["items"]:
                self.wsel.addItem(it["label"], it["key"])
        self.wsel.blockSignals(False)
        if self.view_mode == 1:
            self.show_wave()

    def show_wave(self, *_):
        if self.wave is None or self.view_mode != 1:
            return
        if not self.res or not self.res["waves"]["items"]:
            self.wave.clear_plot("No waveforms in this result.")
            self.win.set_footer("")
            return
        w = self.res["waves"]
        it = w["items"][max(self.wsel.currentIndex(), 0)]
        last = self.last.isChecked() or not w["all_beats"]
        t, y, bounds = rt.series(w, it, last)
        nb = len(w["cycle_start"])
        what = (f"last beat (beat {nb})" if w["all_beats"] else "last beat") if last \
            else f"all {nb} beats"
        ylab = "Pressure [mmHg]" if it["kind"] == "pressure" else "Flow [mL/s]"
        self.wave.show_wave(t, y, bounds, ylab, f"{it['label']} · {what}")
        self.win.set_footer(f"{it['label']} · {what}" +
                            ("" if last else " · dashed lines: beat boundaries") +
                            f" · {self._quantity()} is taken from the last, converged beat")

    # ---------------------------------------------------------------- export
    def _ask(self, title, suffix):
        stem = os.path.splitext(os.path.basename(self.res["tree"]))[0]
        start = self.win.settings.get("last_export_dir") or os.path.dirname(self.res["path"])
        p, _ = QFileDialog.getSaveFileName(self.win, title,
                                           os.path.join(start, f"{stem}_{suffix}.csv"),
                                           "CSV (*.csv)")
        if p:
            self.win.settings.set("last_export_dir", os.path.dirname(p))
        return p

    def export_table(self, path=None):
        if not self.res:
            return None
        path = path or self._ask("Export FFR table", "ffr_table")
        if path:
            rt.write_ffr_csv(path, self.res)
            self.win.log.add(f"FFR table exported: {path}")
        return path

    def export_waves(self, path=None):
        if not self.res:
            return None
        path = path or self._ask("Export all waveforms", "waveforms")
        if path:
            try:
                rt.write_waveforms_csv(path, self.res)
            except (ValueError, OSError) as e:
                self.win.log.add(f"Not exported: {e}", "error")
                return None
            self.win.log.add(f"Waveforms exported ({len(self.res['waves']['items'])} "
                             f"columns, all beats): {path}")
        return path

    def theme_changed(self):
        keep = self._selected_name()
        if self.res:
            self._fill()
        if self.win.current == 3:
            self._draw()
            self.win.view.set_visible("ffr", True)
            self.set_view(self.view_mode)
        if keep:
            self.picked(PREFIX + keep)               # same row selected in the new colours
        if self.wave is not None:
            self.wave.recolor()
