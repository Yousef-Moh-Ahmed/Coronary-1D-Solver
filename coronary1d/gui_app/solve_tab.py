"""Tab 3 · Solve. Mode A (computed boundary conditions: generic or CSV inlet, outlet
rule ANSYS/Kim 2010 or the solver default, rest or hyperemia) and mode B (a case file:
coronary1d-case-bc v1, values editable). The solve runs as a subprocess (solve_tools);
the preview table shows the outlet values the solve will use:
  - Kim rule: outlet_rules.compute_for_tree, the function the solver's Kim path calls;
  - solver default: the solver's own setup, run with --setup-only --outlets-json;
  - case file: the file's values, paired to the tree's terminals like case_bc does."""
import json
import math
import os

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QFileDialog, QFormLayout,
                               QGridLayout, QHeaderView, QLabel, QLineEdit, QPushButton,
                               QSpinBox, QStackedWidget, QStyledItemDelegate,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from . import solve_tools as sv
from .jobs import ProcessJob
from .plots import PlotCanvas
from .prep_tabs import _box, _fit_height, _set_box, _shrinkable
from .stl_tools import ROOT
from .tabs import Tab
from .widgets import Segmented, muted, section_label

MMHG = sv.MMHG
R_COLS = ("Ra", "Ram", "Rv")
C_COLS = ("Ca", "Cim")
HEAD = {"Ra": "Ra", "Ram": "Ra,m", "Rv": "Rv", "Ca": "Ca", "Cim": "Cim"}


def _field(text="", tip=""):
    e = QLineEdit(text)
    e.setToolTip(tip)
    _shrinkable(e)
    return e


def _num(edit, name, lo=None, hi=None, positive=False):
    t = edit.text().strip()
    try:
        v = float(t)
    except ValueError:
        raise ValueError(f"{name}: '{t}' is not a number")
    if not math.isfinite(v) or (positive and v <= 0):
        raise ValueError(f"{name} must be a positive number")
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise ValueError(f"{name} must be within {lo:g}–{hi:g}")
    return v


def _grid(pairs):
    """Two-column grid of (label, widget) like the mock-up."""
    w = QWidget()
    g = QGridLayout(w)
    g.setContentsMargins(0, 0, 0, 0)
    g.setHorizontalSpacing(10)
    g.setVerticalSpacing(3)
    for k, (lab, wid) in enumerate(pairs):
        r, c = divmod(k, 2)
        g.addWidget(section_label(lab), 2 * r, c)
        g.addWidget(wid, 2 * r + 1, c)
    g.setColumnStretch(0, 1)
    g.setColumnStretch(1, 1)
    return w


class _EditedCells(QStyledItemDelegate):
    """Paints a cell's own background (amber for hand-edited values): the theme's
    QTableWidget::item rule makes the style sheet ignore per-cell backgrounds."""
    def paint(self, painter, option, index):
        bg = index.data(Qt.BackgroundRole)
        if bg is not None and bg.color().alpha() > 0:
            painter.fillRect(option.rect, bg)
        super().paint(painter, option, index)


def _fit_columns(t):
    """Every column wide enough for its widest cell (with the theme's item padding)."""
    t.resizeColumnsToContents()
    for c in range(t.columnCount()):
        t.setColumnWidth(c, t.columnWidth(c) + 14)


def _disclosure(title, body):
    b = QPushButton("▸ " + title)
    b.setObjectName("disclosure")
    body.hide()

    def flip():
        on = not body.isVisible()
        body.setVisible(on)
        b.setText(("▾ " if on else "▸ ") + title)
    b.clicked.connect(flip)
    return b


class SolveTab(Tab):
    title = "Tree with outlets"
    footer = "Click a segment to see its name and values"

    # ================================================================ build
    def build(self):
        self.tree_path = None
        self.items = []
        self.inlet_csv = None           # validate_inlet_csv summary, or None
        self.map_user = False           # MAP typed by hand (else follows the inlet mean)
        self.terr_over = {}             # {terminal: 'left'|'right'} chosen in the table
        self.preview = {}               # {outlet: dict(Ra, Ram, Rv, Ca, Cim, territory)}
        self.preview_job = None
        self.bc = None                  # loaded case file (case_bc dict) for mode B
        self.bc_rows = []
        self.bc_edits = {}              # {cap: {field: value}}
        self.result = None
        self._filling = False
        self._timer = QTimer()
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.update_preview)

        self.s.addWidget(section_label("Boundary conditions"))
        self.mode = Segmented(["A · Computed", "B · Case file"])
        self.mode.changed.connect(self._mode_changed)
        self.s.addWidget(self.mode)
        self.pages = QStackedWidget()
        self.pages.addWidget(self._build_a())
        self.pages.addWidget(self._build_b())
        self.s.addWidget(self.pages)

        # both modes
        self.min_c = QSpinBox()
        self.max_c = QSpinBox()
        for sp, v in ((self.min_c, sv.DEFAULT_CYCLES[0]), (self.max_c, sv.DEFAULT_CYCLES[1])):
            sp.setRange(1, 100)
            sp.setValue(v)
            sp.valueChanged.connect(self.changed)
            _shrinkable(sp)
        self.s.addWidget(_grid([("Min cycles", self.min_c), ("Max cycles", self.max_c)]))
        adv = QWidget()
        f = QFormLayout(adv)
        f.setContentsMargins(12, 0, 0, 0)
        self.outlet_model = QComboBox()
        self.outlet_model.addItem("coronary (5-element, Pim)", "coronary")
        self.outlet_model.addItem("rcr (3-element)", "rcr")
        self.outlet_model.setToolTip("rcr only with the solver-default rule (the ANSYS "
                                     "rule and case files set coronary outlets)")
        self.rho = _field(f"{sv.DEFAULT_RHO:g}", "blood density, kg/m³")
        self.mu = _field(f"{sv.DEFAULT_MU:g}", "blood viscosity, Pa·s")
        for w in (self.outlet_model,):
            w.currentIndexChanged.connect(self.changed)
            _shrinkable(w)
        for w in (self.rho, self.mu):
            w.textChanged.connect(self.changed)
        f.addRow("Outlet model", self.outlet_model)
        f.addRow("Density [kg/m³]", self.rho)
        f.addRow("Viscosity [Pa·s]", self.mu)
        rb = QPushButton("Reset to defaults")
        rb.setObjectName("small")
        rb.clicked.connect(self.reset_solver)
        f.addRow("", rb)
        self.s.addWidget(_disclosure("Advanced", adv))
        self.s.addWidget(adv)
        self.err_box = _box("warn")
        self.err_box.hide()
        self.s.addWidget(self.err_box)
        self.go = QPushButton("Solve FFR")
        self.go.setObjectName("primary")
        self.go.clicked.connect(self.solve)
        self.s.addWidget(self.go)
        self.solver_lab = muted("")
        self.s.addWidget(self.solver_lab)
        script, kind = sv.solver_script()
        self.solver_lab.setText("Solver: native (Rust)" if kind == "native" else
                                "Solver: Python (native binary not built)")

        # info: A and B pages
        self.info_pages = QStackedWidget()
        self.info_pages.addWidget(self._build_info_a())
        self.info_pages.addWidget(self._build_info_b())
        self.i.addWidget(self.info_pages)
        self.res_box = _box("note")
        self.res_box.hide()
        self.i.addWidget(self.res_box)
        self._inlet_changed()

    # ---------------------------------------------------------------- mode A
    def _build_a(self):
        w = QWidget()
        L = QVBoxLayout(w)
        L.setContentsMargins(0, 0, 0, 0)
        L.setSpacing(6)
        L.addWidget(section_label("Inlet"))
        self.inlet = QComboBox()
        self.inlet.addItem("Generic waveform (HR/BP)", "generic")
        self.inlet.addItem("Measured pressure (CSV)...", "csv")
        self.inlet.activated.connect(self._inlet_choice)
        _shrinkable(self.inlet)
        L.addWidget(self.inlet)
        self.csv_lab = muted("")
        self.csv_lab.hide()
        L.addWidget(self.csv_lab)
        self.hr = _field("", "Heart rate, bpm. Empty = the generic waveform "
                             "(period 0.9 s ≈ 67 bpm)")
        self.hr.setPlaceholderText("67")
        self.bp = _field("", "Cuff pressure SYS/DIA, mmHg. Empty = generic 120/80")
        self.bp.setPlaceholderText("120/80")
        for e in (self.hr, self.bp):
            e.textChanged.connect(self._inlet_changed)
        self.hrbp = _grid([("HR [bpm]", self.hr), ("BP [mmHg]", self.bp)])
        L.addWidget(self.hrbp)

        L.addWidget(section_label("State"))
        self.state = Segmented(["Hyperemia", "Rest"])
        self.state.setToolTip("Hyperemia: FFR. Rest: no hyperemic scaling, the result is "
                              "Pd/Pa at rest (to compare with rest-state ANSYS values)")
        self.state.changed.connect(self._state_changed)
        L.addWidget(self.state)
        self.rest_box = _box("warn", "Rest: the result is Pd/Pa at rest, not FFR.")
        self.rest_box.hide()
        L.addWidget(self.rest_box)

        L.addWidget(section_label("Outlets (rule inputs)"))
        L.addWidget(section_label("Rule"))
        self.rule = QComboBox()
        self.rule.addItem("ANSYS rule (Kim 2010)", sv.RULE_KIM)
        self.rule.addItem("Solver default", sv.RULE_DEFAULT)
        self.rule.currentIndexChanged.connect(self._rule_changed)
        _shrinkable(self.rule)
        L.addWidget(self.rule)

        d = sv.kim_defaults()
        self.k = {}
        self.k["co_l_min"] = _field(f"{d.co_l_min:g}", "cardiac output, L/min")
        self.map = _field("", "mean arterial pressure, mmHg (pre-filled with the inlet "
                              "waveform's mean; editable)")
        self.map.textEdited.connect(self._map_edited)
        self.k["cor_fraction"] = _field(f"{d.cor_fraction:g}", "coronary share of CO")
        self.k["murray_x"] = _field(f"{d.murray_x:g}", "Murray exponent on radius")
        self.kim_w = _grid([("CO [L/min]", self.k["co_l_min"]), ("MAP [mmHg]", self.map),
                            ("Coronary fraction", self.k["cor_fraction"]),
                            ("Murray exponent", self.k["murray_x"])])
        L.addWidget(self.kim_w)
        self.map_box = _box("warn")
        self.map_box.hide()
        L.addWidget(self.map_box)
        self.h = _field(f"{sv.DEFAULT_H:g}", "microvascular resistance multiplier at "
                                             "hyperemia (Ra, Ra,m and Rv with the ANSYS "
                                             "rule; Ram with the solver default)")
        self.h.textChanged.connect(self.changed)
        L.addWidget(_grid([("Hyperemia factor", self.h)]))
        self.default_note = muted("Flow from vessel calibre (van der Giessen 2011), split "
                                  "between outlets by r^2.7; the solver's default "
                                  "outlet calibration.")
        self.default_note.hide()
        L.addWidget(self.default_note)

        kadv = QWidget()
        KL = QVBoxLayout(kadv)
        KL.setContentsMargins(0, 0, 0, 0)
        for key, tip in (("pout_left_pa", "outlet back-pressure, left, Pa"),
                         ("pout_right_pa", "outlet back-pressure, right, Pa"),
                         ("ccor_left", "total coronary compliance, left, m³/Pa"),
                         ("ccor_right", "total coronary compliance, right, m³/Pa"),
                         ("ra_frac", "Ra share of R"), ("ram_frac", "Ra,m share of R"),
                         ("rv_frac", "Rv share of R"), ("ca_frac", "Ca share of C"),
                         ("cim_frac", "Cim share of C"),
                         ("outlet_avg_mm", "outlet radius = mean over the last this-many "
                                           "mm of the terminal vessel")):
            self.k[key] = _field(f"{getattr(d, key):g}", tip)
        self.pim = QComboBox()
        self.pim.addItem("solver (1.0 left / 0.30 right)", "solver")
        self.pim.addItem("SimVascular (1.5 / 0.5)", "simvascular")
        self.pim.currentIndexChanged.connect(self.changed)
        _shrinkable(self.pim)
        KL.addWidget(_grid([("P_out L [Pa]", self.k["pout_left_pa"]),
                            ("P_out R [Pa]", self.k["pout_right_pa"]),
                            ("C_cor L [m³/Pa]", self.k["ccor_left"]),
                            ("C_cor R [m³/Pa]", self.k["ccor_right"]),
                            ("Ra share", self.k["ra_frac"]),
                            ("Ra,m share", self.k["ram_frac"]),
                            ("Rv share", self.k["rv_frac"]),
                            ("Ca share", self.k["ca_frac"]),
                            ("Cim share", self.k["cim_frac"]),
                            ("Outlet avg [mm]", self.k["outlet_avg_mm"])]))
        KL.addWidget(section_label("Pim scaling"))
        KL.addWidget(self.pim)
        rk = QPushButton("Reset rule inputs")
        rk.setObjectName("small")
        rk.clicked.connect(self.reset_kim)
        KL.addWidget(rk)
        self.kadv_btn = _disclosure("Advanced rule inputs", kadv)
        L.addWidget(self.kadv_btn)
        L.addWidget(kadv)
        self.kadv = kadv
        for e in self.k.values():
            e.textChanged.connect(self.changed)
        return w

    def _build_info_a(self):
        w = QWidget()
        L = QVBoxLayout(w)
        L.setContentsMargins(0, 0, 0, 0)
        L.setSpacing(6)
        self.summary = _box("note")
        L.addWidget(self.summary)
        L.addWidget(QLabel("Per-outlet values (preview)"))
        self.pv = QTableWidget(0, 7)
        self.pv.setHorizontalHeaderLabels(["Outlet", "Side", "Ra", "Ra,m", "Rv", "Ca",
                                           "Cim"])
        self._table_style(self.pv)
        self.pv.itemSelectionChanged.connect(
            lambda: self._row_pick(self.pv, lambda r: self.pv.item(r, 0).text()))
        L.addWidget(self.pv)
        self.terr_lab = muted("")
        L.addWidget(self.terr_lab)
        self.units_lab = muted("")
        L.addWidget(self.units_lab)
        self.pv_warn = _box("warn")
        self.pv_warn.hide()
        L.addWidget(self.pv_warn)
        self.export_btn = QPushButton("Save these BCs as a case file")
        self.export_btn.clicked.connect(self.export_case)
        L.addWidget(self.export_btn)
        return w

    # ---------------------------------------------------------------- mode B
    def _build_b(self):
        w = QWidget()
        L = QVBoxLayout(w)
        L.setContentsMargins(0, 0, 0, 0)
        L.setSpacing(6)
        b = QPushButton("Load case file (JSON)...")
        b.clicked.connect(self.choose_case)
        L.addWidget(b)
        self.case_lab = muted("No case file loaded.")
        L.addWidget(self.case_lab)
        self.state_box = _box("note")
        self.state_box.hide()
        L.addWidget(self.state_box)
        L.addWidget(section_label("Inlet (from the file)"))
        self.inlet_plot = PlotCanvas(self.win.theme, 150)
        L.addWidget(self.inlet_plot)
        self.inlet_lab = muted("")
        L.addWidget(self.inlet_lab)
        L.addWidget(section_label("Pim curves (from the file)"))
        self.pim_plot = PlotCanvas(self.win.theme, 150)
        L.addWidget(self.pim_plot)
        return w

    def _build_info_b(self):
        w = QWidget()
        L = QVBoxLayout(w)
        L.setContentsMargins(0, 0, 0, 0)
        L.setSpacing(6)
        self.match = QLabel("")
        self.match.setObjectName("badgeInfo")
        self.match.setWordWrap(True)
        L.addWidget(self.match)
        L.addWidget(QLabel("Outlet values (double-click a value to edit it)"))
        self.bt = QTableWidget(0, 8)
        self.bt.setHorizontalHeaderLabels(["Outlet", "Cap", "Ra", "Ra,m", "Rv", "Ca", "Cim",
                                           "Pim"])
        self._table_style(self.bt, editable=True)
        self.bt.setItemDelegate(_EditedCells(self.bt))
        self.bt.itemChanged.connect(self._bc_edited)
        self.bt.itemSelectionChanged.connect(
            lambda: self._row_pick(self.bt, lambda r: self.bt.item(r, 0).text()))
        L.addWidget(self.bt)
        self.edit_note = QLabel("* edited by hand: modified from file, saved with the "
                                "result")
        self.edit_note.setObjectName("badgeWarn")
        self.edit_note.setWordWrap(True)
        self.edit_note.hide()
        L.addWidget(self.edit_note)
        L.addWidget(muted("Units: Ra, Ra,m, Rv in Pa·s/m³; Ca, Cim in m³/Pa."))
        self.bc_warn = _box("warn")
        self.bc_warn.hide()
        L.addWidget(self.bc_warn)
        return w

    def _table_style(self, t, editable=False):
        t.verticalHeader().hide()
        t.setShowGrid(False)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.setSelectionMode(QAbstractItemView.SingleSelection)
        t.setEditTriggers(QAbstractItemView.DoubleClicked if editable
                          else QAbstractItemView.NoEditTriggers)
        t.setTextElideMode(Qt.ElideNone)      # numbers are never cut off: scroll instead
        hh = t.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.Interactive)
        hh.setStretchLastSection(False)
        hh.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        _fit_height(t)

    # ================================================================ state
    def tree_changed(self):
        """Called on activate: reload the tree if Convert has a different one."""
        cv = self.win.tabs[1]
        if cv.tree_path == self.tree_path:
            return
        self.tree_path = cv.tree_path
        self.items = []
        self.terr_over = {}
        if self.tree_path:
            with open(self.tree_path) as f:
                self.items = json.load(f)["vessels"]
            tj = sv.outlets_path(self.tree_path).replace("_outlets.json",
                                                         "_territories.json")
            if os.path.exists(tj):
                try:
                    self.terr_over = json.load(open(tj))
                except ValueError:
                    self.terr_over = {}
        if self.bc is not None:
            self._show_bc()
        self.update_preview()

    def changed(self, *_):
        if self._filling:
            return
        if self.win.step_done[2]:
            self.win.mark_done(2, False)
            self.win.log.add("Solve settings changed: solve again for a result with them.",
                             "warn")
        self._timer.start(350)

    def _mode_changed(self, k):
        if k == 1:
            self.outlet_model.setCurrentIndex(0)       # case files are coronary outlets
        self.outlet_model.setEnabled(k == 0 and self.rule.currentData() != sv.RULE_KIM)
        self.pages.setCurrentIndex(k)
        self.info_pages.setCurrentIndex(k)
        self.changed()

    def _state_changed(self, k):
        self.rest_box.setVisible(k == 1)
        self.changed()

    def _rule_changed(self, _k):
        kim = self.rule.currentData() == sv.RULE_KIM
        self.kim_w.setVisible(kim)
        self.kadv_btn.setVisible(kim)
        if not kim:
            self.kadv.hide()
        self.map_box.setVisible(kim and bool(self.map_box.text()))
        self.default_note.setVisible(not kim)
        if kim:
            self.outlet_model.setCurrentIndex(0)
        self.outlet_model.setEnabled(not kim)
        self.changed()

    def _inlet_choice(self, k):
        if self.inlet.itemData(k) == "csv":
            start = self.win.settings.get("last_csv_dir") or ROOT
            p, _ = QFileDialog.getOpenFileName(self.win, "Inlet pressure CSV", start,
                                               "CSV (*.csv);;All files (*)")
            if not p:
                self.inlet.setCurrentIndex(0 if self.inlet_csv is None else 1)
                return
            try:
                self.inlet_csv = sv.csv_inlet(p)
            except Exception as e:
                self.win.log.add(f"Inlet CSV rejected: {e}", "error")
                self.inlet.setCurrentIndex(0)
                self.inlet_csv = None
            else:
                self.win.settings.set("last_csv_dir", os.path.dirname(p))
                self.win.log.add(f"Inlet CSV: {p} ({self.inlet_csv['rows']} rows, period "
                                 f"{self.inlet_csv['period_s']:.4g} s, mean "
                                 f"{self.inlet_csv['mean_mmhg']:.2f} mmHg)")
        self._inlet_changed()

    def inlet_info(self):
        """(dict(period_s, mean_mmhg, text), error) of the inlet chosen in mode A."""
        if self.inlet.currentData() == "csv" and self.inlet_csv:
            c = self.inlet_csv
            return dict(period_s=c["period_s"], mean_mmhg=c["mean_mmhg"],
                        text=f"CSV {os.path.basename(c['path'])} "
                             f"({60 / c['period_s']:.0f} bpm)"), None
        try:
            hr, bp = sv.parse_hr(self.hr.text()), sv.parse_bp(self.bp.text())
        except ValueError as e:
            return None, str(e)
        g = sv.generic_inlet(hr, bp)
        gen = "" if (hr or bp) else "generic "
        return dict(period_s=g["period_s"], mean_mmhg=g["mean_mmhg"],
                    text=f"{gen}{g['sys']:.0f}/{g['dia']:.0f} @ {g['hr']:.0f} bpm"), None

    def _inlet_changed(self, *_):
        csv = self.inlet.currentData() == "csv" and self.inlet_csv is not None
        self.hrbp.setVisible(not csv)
        self.csv_lab.setVisible(csv)
        if csv:
            self.csv_lab.setText(os.path.basename(self.inlet_csv["path"]))
        info, err = self.inlet_info()
        if info and not self.map_user:
            self._filling = True
            self.map.setText(f"{info['mean_mmhg']:.2f}")
            self._filling = False
        self._check_map()
        self.changed()

    def _map_edited(self, _t):
        self.map_user = True
        self._check_map()
        self.changed()

    def _check_map(self):
        info, _ = self.inlet_info()
        txt = ""
        try:
            m = float(self.map.text())
        except ValueError:
            m = None
        if info and m is not None and abs(m - info["mean_mmhg"]) > 0.5:
            txt = (f"MAP {m:.2f} mmHg differs from the inlet waveform's mean "
                   f"{info['mean_mmhg']:.2f} mmHg. The rule sizes the outlets with MAP; "
                   f"the solve is driven by the waveform.")
        self.map_box.setText(txt)
        self.map_box.setVisible(bool(txt) and self.rule.currentData() == sv.RULE_KIM)

    def reset_kim(self):
        d = sv.kim_defaults()
        self._filling = True
        for key, e in self.k.items():
            e.setText(f"{getattr(d, key):g}")
        self.pim.setCurrentIndex(0)
        self.map_user = False
        self._filling = False
        self._inlet_changed()

    def reset_solver(self):
        self._filling = True
        self.outlet_model.setCurrentIndex(0)
        self.rho.setText(f"{sv.DEFAULT_RHO:g}")
        self.mu.setText(f"{sv.DEFAULT_MU:g}")
        self._filling = False
        self.changed()

    # ================================================================ settings
    def settings(self):
        """The solve settings, validated. Raises ValueError with a readable message."""
        s = dict(min_cycles=self.min_c.value(), max_cycles=self.max_c.value())
        if s["min_cycles"] > s["max_cycles"]:
            raise ValueError("Min cycles must not exceed Max cycles")
        s["rho"] = _num(self.rho, "Density", positive=True)
        s["mu"] = _num(self.mu, "Viscosity", positive=True)
        if self.mode.index == 1:
            if self.bc is None:
                raise ValueError("Load a case file first")
            s.update(mode="B", bc_json=self.bc["path"], edits=dict(self.bc_edits))
            return s
        s["mode"] = "A"
        s["inlet"] = "csv" if (self.inlet.currentData() == "csv" and self.inlet_csv) \
            else "generic"
        if s["inlet"] == "csv":
            s["csv"] = self.inlet_csv["path"]
        else:
            s["hr"], s["bp"] = sv.parse_hr(self.hr.text()), sv.parse_bp(self.bp.text())
        s["state"] = "rest" if self.state.index == 1 else "hyperemia"
        s["h"] = _num(self.h, "Hyperemia factor", 0.01, 1.0)
        s["rule"] = self.rule.currentData()
        s["outlet"] = self.outlet_model.currentData()
        if s["rule"] == sv.RULE_KIM:
            vals = {k: _num(e, k) for k, e in self.k.items()}
            vals["map_pa"] = _num(self.map, "MAP", 20, 250) * MMHG
            sv.kim_inputs(vals, self.pim.currentData())          # validate
            s["kim_values"] = vals
            s["kim"] = sv.kim_changed(vals)
            s["pim_scaling"] = (self.pim.currentData()
                                if self.pim.currentData() != "solver" else None)
            s["territory_overrides"] = dict(self.terr_over)
        return s

    # ================================================================ preview
    def update_preview(self):
        if self.mode.index == 1:
            self._update_button()
            return
        try:
            s = self.settings()
        except ValueError as e:
            _set_box(self.err_box, "warn", str(e))
            self._fill_preview({}, f"Inputs not valid: {e}")
            self._update_button()
            return
        self.err_box.hide()
        info, _ = self.inlet_info()
        rule = "ANSYS rule" if s["rule"] == sv.RULE_KIM else "solver default rule"
        state = "rest" if s["state"] == "rest" else "hyperemic"
        _set_box(self.summary, "note",
                 f"Inlet: {info['text']} · Outlets: computed, {rule}, {state}")
        if not self.items:
            self._fill_preview({}, "Convert a tree first.")
        elif s["rule"] == sv.RULE_KIM:
            self._kim_preview(s)
        else:
            self._default_preview(s)
        self._update_button()

    def _kim_preview(self, s):
        from coronary1d.outlet_rules import TerritoryError
        unknown = sv.unknown_territories(self.items, self.terr_over)
        try:
            res, vals = sv.kim_preview(self.items, s["kim_values"], self.pim.currentData(),
                                       s["state"], s["h"], self.terr_over or None)
        except TerritoryError as e:
            rows = {n: dict(territory=None) for n in e.unknown}
            self._fill_preview(rows, "Choose the side (left/right) of every outlet "
                               "whose territory the branch names do not give.",
                               unknown=e.unknown)
            return
        except ValueError as e:
            self._fill_preview({}, f"Rule inputs not valid: {e}")
            return
        self.preview = vals
        lines = []
        for T, d in res["territories"].items():
            if d["names"]:
                lines.append(f"{T}: {len(d['names'])} outlets · Q {d['Q_m3_s'] * 1e6:.3f}"
                             f" mL/s · R_cor {sv.fmt_sci(d['R_cor'])} Pa·s/m³ (rest)")
        self.terr_lab.setText(f"Q_cor {res['Q_cor_m3_s'] * 1e6:.3f} mL/s at rest\n"
                              + "\n".join(lines))
        self.units_lab.setText("Computed from the rule inputs before solving (the same "
                               "function the solver uses). Units: Pa·s/m³, m³/Pa.")
        self._fill_preview(vals, None, unknown=unknown)

    def _default_preview(self, s):
        """Solver default: run the solver's own setup (no time stepping)."""
        if self.win.busy():
            return
        if self.preview_job is not None:
            self.preview_job.cancel()
        cmd = sv.solve_cmd(self.tree_path, s, setup_only=True)
        out = sv.outlets_path(self.tree_path, preview=True)
        if os.path.exists(out):
            os.remove(out)
        self.units_lab.setText("Computing with the solver's setup...")
        job = ProcessJob(cmd, ROOT, self.win)
        lines = []
        job.line.connect(lines.append)

        def done(code, cancelled, job=job):
            if job is not self.preview_job:
                return
            self.preview_job = None
            if cancelled:
                return
            if code != 0 or not os.path.exists(out):
                msg = next((l for l in reversed(lines) if l.strip()), f"exit {code}")
                self._fill_preview({}, f"Preview failed: {msg}")
                return
            d = json.load(open(out))
            self.preview = d["outlets"]
            q = d.get("q_total_rest_ml_s")
            self.terr_lab.setText(f"Total rest flow {q:.3f} mL/s (from calibre) · inlet "
                                  f"mean {d['p_mean_mmhg']:.2f} mmHg" if q else "")
            self.units_lab.setText("Computed by the solver's own setup before solving "
                                   "(--setup-only). Units: Pa·s/m³, m³/Pa.")
            self._fill_preview(self.preview, None)
        job.finished.connect(done)
        self.preview_job = job
        job.start()

    def _fill_preview(self, vals, warn, unknown=()):
        self.pv.blockSignals(True)
        rcr = any("Ra" not in v and "R1" in v for v in vals.values())
        cols = ["Outlet", "Side", "R1", "R2", "C", "", ""] if rcr else \
            ["Outlet", "Side", "Ra", "Ra,m", "Rv", "Ca", "Cim"]
        self.pv.setHorizontalHeaderLabels(cols)
        self.pv.setRowCount(len(vals))
        for r, (n, o) in enumerate(vals.items()):
            self.pv.setItem(r, 0, QTableWidgetItem(n))
            side = o.get("territory")
            if n in unknown:
                cb = QComboBox()
                cb.addItems(["?", "left", "right"])
                cb.setCurrentText(self.terr_over.get(n, "?"))
                cb.currentTextChanged.connect(lambda t, n=n: self._set_side(n, t))
                self.pv.setCellWidget(r, 1, cb)
            else:
                self.pv.removeCellWidget(r, 1)
                self.pv.setItem(r, 1, QTableWidgetItem(side or "–"))
            keys = ("R1", "R2", "C") if rcr else ("Ra", "Ram", "Rv", "Ca", "Cim")
            for c in range(5):
                v = o.get(keys[c]) if c < len(keys) else None
                self.pv.setItem(r, 2 + c, QTableWidgetItem(sv.fmt_sci(v) if v else ""))
        self.pv.blockSignals(False)
        _fit_columns(self.pv)
        _fit_height(self.pv, 12)
        _set_box(self.pv_warn, "warn", warn or "")
        if warn:
            self.preview = {}
        self.export_btn.setEnabled(bool(self.preview) and not rcr)
        self._paint_outlets()

    def _set_side(self, name, side):
        if side in ("left", "right"):
            self.terr_over[name] = side
        else:
            self.terr_over.pop(name, None)
        self.changed()

    def export_case(self, out_dir=None, case=None):
        """Save the previewed outlet values (mode A) as a case file (coronary1d-case-bc
        v1) with outlet_rules.export_case_bc, at the selected state. case: the name
        recorded in the file (default: the folder's name)."""
        try:
            s = self.settings()
        except ValueError as e:
            self.win.log.add(f"Not saved: {e}", "error")
            return None
        if not self.preview:
            return None
        if out_dir is None:
            base = QFileDialog.getExistingDirectory(
                self.win, "Folder for the case file",
                self.win.settings.get("last_case_dir") or ROOT)
            if not base:
                return None
            stem = os.path.splitext(os.path.basename(self.tree_path))[0]
            out_dir = os.path.join(base, f"{stem}_case_bc_{s['state']}")
        from coronary1d import outlet_rules as R
        from coronary1d.params import Params, patient_params
        if s["inlet"] == "csv":
            from coronary1d.inlet_csv import params_from_csv
            pat, inlet = params_from_csv(self.inlet_csv), dict(kind="csv", path=s["csv"])
        else:
            pat, inlet = patient_params(s["hr"], s["bp"]), dict(kind="generic")
        par = Params(hyperemia_factor=s["h"], **pat)
        by = {v["name"]: v for v in self.items}
        vals = {}
        if s["rule"] == sv.RULE_KIM:
            inp = sv.kim_inputs(s["kim_values"], self.pim.currentData())
            vals = self.preview
        else:
            inp = None
            terr = R.assign_territories(self.items, self.terr_over or None) \
                if not R.unknown_territories(self.items, self.terr_over or None) else None
            if terr is None:
                self.win.log.add("Not saved: some outlets have no left/right territory "
                                 "(needed for the Pim curves)", "error")
                return None
            for n, o in self.preview.items():
                vals[n] = dict(o, territory=terr[n],
                               r_mm=R.outlet_radius_mm(by[n], 3.0))
        try:
            path = R.export_case_bc(out_dir, case or os.path.basename(out_dir), self.items,
                                    vals,
                                    par, s["state"], inlet, rule_inputs=inp,
                                    rule=s["rule"], h=s["h"])
        except (ValueError, OSError) as e:
            self.win.log.add(f"Not saved: {e}", "error")
            return None
        self.win.log.add(f"Case file saved ({s['state']}): {path}")
        return path

    # ================================================================ save / reopen
    def gui_snapshot(self):
        """The settings of the last solve (or the current ones), JSON-safe."""
        s = getattr(self, "solve_settings", None) if self.win.step_done[2] else None
        if s is None:
            try:
                s = self.settings()
            except ValueError as e:
                return dict(invalid=str(e))
        s = dict(s)
        s["map_user"] = self.map_user
        return s

    def bc_writer(self, case):
        """For a case folder: write the computed BCs used (mode A) into a folder."""
        s = getattr(self, "solve_settings", None) or {}
        if s.get("mode") != "A" or s.get("outlet", "coronary") != "coronary":
            return None

        def write(out_dir):
            p = self.export_case(out_dir, case=case)
            if not p:
                raise ValueError("the computed boundary conditions could not be written")
            return sorted(f for f in os.listdir(out_dir) if f.endswith(".csv"))
        return write

    def apply_settings(self, s, case_bc=None, inlet_csv=None):
        """Restore the tab from saved settings (gui_snapshot) without counting it as a
        change. case_bc: the case file a mode-B case used; inlet_csv: a saved copy of the
        inlet CSV, used when the original is no longer there."""
        self._filling = True
        try:
            self.min_c.setValue(int(s.get("min_cycles", sv.DEFAULT_CYCLES[0])))
            self.max_c.setValue(int(s.get("max_cycles", sv.DEFAULT_CYCLES[1])))
            self.rho.setText(f"{s.get('rho', sv.DEFAULT_RHO):g}")
            self.mu.setText(f"{s.get('mu', sv.DEFAULT_MU):g}")
            if s.get("mode") == "B":
                self.mode.set_index(1, emit=True)
                if case_bc:
                    self.load_case(case_bc)
            else:
                self.mode.set_index(0, emit=True)
                self.inlet_csv = None
                if s.get("inlet") == "csv":
                    p = s.get("csv")
                    p = p if p and os.path.exists(p) else inlet_csv
                    try:
                        self.inlet_csv = sv.csv_inlet(p) if p else None
                    except Exception as e:
                        self.win.log.add(f"Inlet CSV not restored: {e}", "warn")
                self.inlet.setCurrentIndex(1 if self.inlet_csv else 0)
                self.hr.setText(f"{s['hr']:g}" if s.get("hr") else "")
                self.bp.setText(s.get("bp") or "")
                self.state.set_index(1 if s.get("state") == "rest" else 0, emit=True)
                self.rule.setCurrentIndex(0 if s.get("rule", sv.RULE_KIM) == sv.RULE_KIM
                                          else 1)
                self.h.setText(f"{s.get('h', sv.DEFAULT_H):g}")
                self.outlet_model.setCurrentIndex(
                    0 if s.get("outlet", "coronary") == "coronary" else 1)
                v = s.get("kim_values") or {}
                for k, e in self.k.items():
                    if k in v:
                        e.setText(f"{v[k]:g}")
                if "map_pa" in v:
                    self.map.setText(f"{round(v['map_pa'] / MMHG, 6):g}")
                self.map_user = bool(s.get("map_user", "map_pa" in v))
                self.pim.setCurrentIndex(1 if s.get("pim_scaling") == "simvascular" else 0)
                self.terr_over = dict(s.get("territory_overrides") or {})
                self._inlet_changed()
        finally:
            self._filling = False
        self.update_preview()

    # ================================================================ mode B
    def choose_case(self):
        start = self.win.settings.get("last_case_dir") or ROOT
        p, _ = QFileDialog.getOpenFileName(self.win, "Case boundary conditions", start,
                                           "Case BC JSON (*.json);;All files (*)")
        if p:
            self.load_case(p)

    def load_case(self, p):
        try:
            bc = sv.load_case(p)
        except Exception as e:
            self.win.log.add(f"Case file rejected: {e}", "error")
            return
        self.win.settings.set("last_case_dir", os.path.dirname(p))
        self.bc, self.bc_edits = bc, {}
        self.win.log.add(f"Case file: {p} (case {bc['case']}, state {bc['state']}, "
                         f"{len(bc['outlets'])} outlets)")
        self._show_bc()
        self.changed()

    def _show_bc(self):
        bc = self.bc
        self.case_lab.setText(f"{os.path.basename(bc['path'])} · case {bc['case']}")
        self.case_lab.setToolTip(bc["path"])
        hyp = str(bc["state"]).strip().lower().startswith("hyper")
        _set_box(self.state_box, "note" if hyp else "warn",
                 f"State in the file: {bc['state']}. " +
                 ("The values are hyperemic and are used as written: the result is FFR."
                  if hyp else "The values are used as written, without hyperemic "
                              "scaling: the result is Pd/Pa at this state, not FFR."))
        inl = bc["inlet"]
        t, p = sv.inlet_curve(csv_path=inl["path"])
        self.inlet_plot.plot([(t, p, None, "accent", False)], "Time [s]",
                             "Pressure [mmHg]", "Inlet pressure")
        self.inlet_lab.setText(f"{os.path.basename(inl['path'])} · period "
                               f"{bc['period_s']:.4g} s · mean {inl['mean_mmhg']:.2f} mmHg")
        import numpy as np
        ser = []
        for name, c in bc["curves"].items():
            tt = np.linspace(0, bc["period_s"], 300)
            ser.append((tt, [c["fun"](x) / MMHG for x in tt], name, None, False))
        self.pim_plot.plot(ser, "Time [s]", "Pim [mmHg]", "Intramyocardial pressure")
        rows, problem = (sv.pair_case(self.items, bc) if self.items else
                         ([], "convert a tree first"))
        self.bc_rows = rows
        n = len(bc["outlets"])
        n_term = sum(1 for v in self.items if not any(w.get("parent") == v["name"]
                                                       for w in self.items))
        if problem is None:
            self.match.setObjectName("badgeOk")
            self.match.setText(f"{len(rows)} of {n} outlets matched")
            self.bc_warn.hide()
        else:
            self.match.setObjectName("badgeWarn")
            self.match.setText(f"Outlets not matched: the tree has {n_term} outlets, the "
                               f"file {n}")
            _set_box(self.bc_warn, "warn", problem.split("\n")[0])
        self.match.style().unpolish(self.match)
        self.match.style().polish(self.match)
        caps = {o["cap"]: o for o in bc["outlets"]}
        order = ([(e["vessel"], e["cap"]) for e in rows] if rows else
                 [("–", o["cap"]) for o in bc["outlets"]])
        self.bt.blockSignals(True)
        self.bt.setRowCount(len(order))
        for r, (v, cap) in enumerate(order):
            o = caps[cap]
            for c, val in enumerate([v, cap]):
                it = QTableWidgetItem(val)
                it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                self.bt.setItem(r, c, it)
            for c, k in enumerate(R_COLS + C_COLS):
                val = self.bc_edits.get(cap, {}).get(k, o[k])
                it = QTableWidgetItem(sv.fmt_val(val))
                it.setData(Qt.UserRole, (cap, k))
                self.bt.setItem(r, 2 + c, it)
            it = QTableWidgetItem(o["pim"])
            it.setFlags(it.flags() & ~Qt.ItemIsEditable)
            self.bt.setItem(r, 7, it)
        self.bt.blockSignals(False)
        self._paint_edits()
        _fit_columns(self.bt)
        _fit_height(self.bt, 12)
        self.preview = {e["vessel"]: dict(caps[e["cap"]], **self.bc_edits.get(e["cap"], {}))
                        for e in rows}
        self._paint_outlets()
        self._update_button()

    def _bc_edited(self, it):
        key = it.data(Qt.UserRole)
        if not key:
            return
        cap, k = key
        orig = next(o[k] for o in self.bc["outlets"] if o["cap"] == cap)
        try:
            v = float(it.text().replace("*", "").strip())
            if not (math.isfinite(v) and v > 0):
                raise ValueError
        except ValueError:
            self.win.log.add(f"{cap} {HEAD[k]}: '{it.text()}' is not a positive number; "
                             "kept the previous value", "warn")
            v = self.bc_edits.get(cap, {}).get(k, orig)
        if math.isclose(v, orig, rel_tol=1e-12):
            self.bc_edits.get(cap, {}).pop(k, None)
            if not self.bc_edits.get(cap):
                self.bc_edits.pop(cap, None)
        else:
            self.bc_edits.setdefault(cap, {})[k] = v
            self.win.log.add(f"Edited {cap} {HEAD[k]}: {orig:.4g} -> {v:.4g}")
        self._show_bc()
        self.changed()

    def _paint_edits(self):
        amber = QColor(self.win.theme.c["row_edited"])
        self.bt.blockSignals(True)          # repainting is not an edit
        for r in range(self.bt.rowCount()):
            for c in range(2, 7):
                it = self.bt.item(r, c)
                cap, k = it.data(Qt.UserRole)
                ed = k in self.bc_edits.get(cap, {})
                it.setBackground(amber if ed else QColor(0, 0, 0, 0))
                it.setText(it.text().rstrip(" *") + (" *" if ed else ""))
        self.bt.blockSignals(False)
        self.edit_note.setVisible(bool(self.bc_edits))

    # ================================================================ 3D
    def _draw(self):
        v = self.win.view
        v.clear("outlet")
        col = self.win.theme.color("accent")
        leaves = [it for it in self.items if not any(w.get("parent") == it["name"]
                                                       for w in self.items)]
        import numpy as np
        pts = [p for it in self.items for p in (it.get("_centerline_mm") or [])]
        size = float(np.ptp(np.asarray(pts), axis=0).max()) if pts else 50.0
        for it in leaves:
            cl = it.get("_centerline_mm")
            if cl:     # visible at whole-tree zoom: ~1.2 % of the tree's size
                r = max(0.012 * size, (it.get("radius_profile_cm") or [0.1])[-1] * 16)
                v.add_sphere("outlet:" + it["name"], cl[-1], r, col, role="outlet")
        self._paint_outlets()

    def _paint_outlets(self):
        v = self.win.view
        for n, d in v.actors.items():
            if d["role"] == "outlet":
                ok = n.split(":", 1)[1] in self.preview
                v.set_color(n, self.win.theme.color("accent" if ok else "text2"))
        v.render()

    def activate(self):
        self.tree_changed()
        super().activate()
        v = self.win.view
        v.set_visible("demo", False)
        v.set_visible("surface", False)
        v.set_visible("tree", True)
        self._draw()
        v.set_visible("outlet", True)
        v.highlight(None)

    def deactivate(self):
        self.win.view.set_visible("outlet", False)

    def _row_pick(self, t, name_of):
        rows = t.selectionModel().selectedRows()
        if rows:
            n = name_of(rows[0].row())
            if n and n != "–":
                self._show_segment(n)

    def picked(self, name):
        if name.startswith("outlet:"):
            name = name.split(":", 1)[1]
        if name and any(it["name"] == name for it in self.items):
            self._show_segment(name)
            self.win.log.add(f"clicked: {name}")
        else:
            self.win.view.highlight(None)
            self.win.set_footer(self.footer)

    def _show_segment(self, name):
        self.win.view.highlight(name)
        it = next(i for i in self.items if i["name"] == name)
        r = [x * 10 for x in it.get("radius_profile_cm") or []]
        txt = f"<b>{name}</b> · L {it.get('length_cm', 0) * 10:.1f} mm"
        if r:
            txt += f" · r mean {sum(r) / len(r):.2f} mm · r min {min(r):.2f} mm"
        o = self.preview.get(name)
        if o:
            if "Ra" in o:
                txt += (" · outlet Ra " + sv.fmt_sci(o["Ra"]) + ", Ra,m " +
                        sv.fmt_sci(o["Ram"]) + ", Rv " + sv.fmt_sci(o["Rv"]) + ", Ca " +
                        sv.fmt_sci(o["Ca"]) + ", Cim " + sv.fmt_sci(o["Cim"]))
            elif "R1" in o:
                txt += (" · outlet R1 " + sv.fmt_sci(o["R1"]) + ", R2 " +
                        sv.fmt_sci(o["R2"]) + ", C " + sv.fmt_sci(o["C"]))
        self.win.set_footer(txt)
        self.win.set_view_title(f"{self.title} · selected: {name}")

    def theme_changed(self):
        self._paint_outlets()
        self.inlet_plot.recolor()
        self.pim_plot.recolor()
        if self.bc is not None:
            self._paint_edits()

    # ================================================================ solve
    def _update_button(self):
        ok = bool(self.items) and not self.win.busy()
        msg = ""
        try:
            self.settings()
        except ValueError as e:
            ok, msg = False, str(e)
        if self.mode.index == 0 and not self.preview:
            ok = False
            msg = msg or "The outlet values could not be computed (see the Info panel)"
        if self.mode.index == 1 and self.bc is not None and not self.bc_rows:
            ok, msg = False, "The case file's outlets do not match the tree"
        self.go.setEnabled(ok)
        self.go.setToolTip(msg)

    def solve(self):
        try:
            s = self.settings()
        except ValueError as e:
            _set_box(self.err_box, "warn", str(e))
            return
        tree = self.tree_path
        if s["mode"] == "B" and s["edits"]:
            s["bc_json"] = sv.write_edited_case(self.bc["path"], s["edits"],
                                                sv.edited_dir(tree))
            self.win.log.add(f"Hand-edited case file written: {s['bc_json']}")
        if s["mode"] == "A" and s["rule"] == sv.RULE_KIM and s["territory_overrides"]:
            tj = sv.outlets_path(tree).replace("_outlets.json", "_territories.json")
            with open(tj, "w") as f:
                json.dump(s["territory_overrides"], f, indent=1)
            s["territory_json"] = tj
        if self.preview_job is not None:
            self.preview_job.cancel()
            self.preview_job = None
        out = sv.result_path(tree)
        for p in (out, sv.outlets_path(tree), sv.params_path(tree)):   # never show an
            if os.path.exists(p):                                       # old result as new
                os.remove(p)
        self.win.mark_done(2, False)
        cmd = sv.solve_cmd(tree, s) + ["--params-json", sv.params_path(tree)]
        script, kind = sv.solver_script()
        self.last_cmd, self.solve_kind = cmd, kind
        if s["mode"] == "A":
            self.win.log.add(f"BC mode A (computed, "
                             f"{'ANSYS rule' if s['rule'] == sv.RULE_KIM else 'solver default rule'}"
                             f", {s['state']})")
        else:
            self.win.log.add(f"BC mode B (case file {os.path.basename(s['bc_json'])}"
                             + (", edited by hand" if s["edits"] else "") + ")")
        self.win.log.add("Solver: native (Rust)" if kind == "native" else
                         "Solver: Python (native binary not built: slow)")
        self.res_box.hide()
        self.solve_settings = s

        def done(code, cancelled):
            self._update_button()
            if cancelled:
                return
            if code in (0, 3) and os.path.exists(out):
                self._finished(out, code)
            else:
                _set_box(self.res_box, "warn", f"Solve refused or failed (exit {code}); "
                                               "the log shows why. No result.")

        if self.win.run_process(cmd, "Solving", done):
            self.win.status.set_text(f"Solving · cycle 1 of max {s['max_cycles']}")
            self._update_button()

    def _finished(self, out, code):
        r = sv.summarize_result(out)
        self.result = out
        st = "Pd/Pa at rest" if r["state"] == "rest" else "FFR"
        conv = "converged" if r["converged"] else "NOT converged"
        msg = (f"Solved ({r['solver']}): {conv}, {st} {r['ffr_min']:.3f}–{r['ffr_max']:.3f},"
               f" {r['n_low']}/{r['n']} vessels ≤ 0.80.")
        if not r["valid"]:
            msg += " RESULT INVALID: " + "; ".join(r["problems"])
        self.win.log.add(msg, "info" if (r["valid"] and r["converged"]) else "warn")
        _set_box(self.res_box, "note" if r["valid"] else "warn",
                 msg + " See 4 · Results.")
        self.win.mark_done(2, True)
