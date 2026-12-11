"""Tab 1 (Import: open an STL, confirm units) and Tab 2 (Convert: STL -> tree).

Both stages follow stl_viewer.py: the STL is read with trimesh to check it and to pick
units (40-300 mm across), and conversion runs tools/preprocess_stl.py as a subprocess.
The tree is saved as trees/gui/<stl name>.json (+ _graph.json, _centerlines.vtp)."""
import json
import os
import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QHBoxLayout, QHeaderView, QLabel,
                               QPushButton, QTableWidget, QTableWidgetItem, QWidget)

from . import stl_tools as st
from .tabs import Tab
from .widgets import muted, section_label

ROOT = st.ROOT


def _box(kind, text=""):
    lab = QLabel(text)
    lab.setObjectName({"info": "infoBox", "warn": "warnBox", "note": "noteBox"}[kind])
    lab.setWordWrap(True)
    return lab


def _set_box(lab, kind, text):
    lab.setObjectName({"info": "infoBox", "warn": "warnBox", "note": "noteBox"}[kind])
    lab.setText(text)
    lab.style().unpolish(lab)
    lab.style().polish(lab)
    lab.setVisible(bool(text))


def _shrinkable(*ws):
    """Let inputs shrink with the panel instead of clipping it."""
    for w in ws:
        if isinstance(w, QComboBox):
            w.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            w.setMinimumContentsLength(6)
        w.setMinimumWidth(60)


def _fit_height(t, max_rows=14):
    """Table as tall as its rows (up to max_rows), so the page scrolls, not the table."""
    t.resizeRowsToContents()
    n = t.rowCount()
    h = t.horizontalHeader().height() if t.horizontalHeader().isVisible() else 0
    h += sum(t.rowHeight(i) for i in range(min(n, max_rows))) + 6
    t.setFixedHeight(max(h, 60))


def kv_table(rows=()):
    t = QTableWidget(0, 2)
    t.horizontalHeader().hide()
    t.verticalHeader().hide()
    t.setShowGrid(False)
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    t.setSelectionMode(QAbstractItemView.NoSelection)
    t.setFocusPolicy(Qt.NoFocus)
    t.horizontalHeader().setSectionResizeMode(0, QHeaderView.Fixed)
    t.setColumnWidth(0, 110)
    t.horizontalHeader().setStretchLastSection(True)
    t.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    set_kv(t, rows)
    return t


def set_kv(t, rows):
    t.setRowCount(len(rows))
    for i, (k, v) in enumerate(rows):
        t.setItem(i, 0, QTableWidgetItem(k))
        t.setItem(i, 1, QTableWidgetItem(v))
    t.resizeRowsToContents()
    h = sum(t.rowHeight(i) for i in range(len(rows))) + 4
    t.setFixedHeight(max(h, 10))


# ======================================================================== Import
class ImportTab(Tab):
    title = "STL preview"
    footer = 'Click geometry: "surface"'

    def build(self):
        self.info = None              # stl_tools.inspect_stl result (without the mesh)
        self.units = None             # confirmed units, or None
        self.force = False

        self.open_btn = QPushButton("Open STL...")
        self.open_btn.clicked.connect(self.choose_file)
        self.s.addWidget(self.open_btn)
        self.file_lab = QLabel("No STL loaded. Open one, or drop it on the window.")
        self.file_lab.setObjectName("fileName")
        self.file_lab.setWordWrap(True)
        self.s.addWidget(self.file_lab)
        self.s.addWidget(section_label("Units"))
        self.unit_box = QComboBox()
        self.unit_box.setEnabled(False)
        self.unit_box.currentIndexChanged.connect(self._unit_changed)
        _shrinkable(self.unit_box)
        self.s.addWidget(self.unit_box)
        self.force_chk = QCheckBox("Force units")
        self.force_chk.setToolTip("Convert although the object is not 40–300 mm across "
                                  "(e.g. a single-vessel STL)")
        self.force_chk.toggled.connect(self._force_changed)
        self.force_chk.hide()
        self.s.addWidget(self.force_chk)
        self.size_box = _box("info")
        self.size_box.hide()
        self.s.addWidget(self.size_box)
        self.s.addWidget(muted('Segment names appear after conversion. Clicking the STL '
                               'now shows "surface".'))
        self.i_table = kv_table([("Faces", "–"), ("Extent", "–"), ("Open ends", "–"),
                                 ("Mesh check", "–")])
        self.i.addWidget(self.i_table)
        if self.win.demo:
            self._demo_tools()

    # ------------------------------------------------------------- loading
    def choose_file(self):
        start = self.win.settings.get("last_stl_dir") or os.path.join(ROOT, "stl")
        p, _ = QFileDialog.getOpenFileName(self.win, "Open STL", start,
                                           "STL surface (*.stl);;All files (*)")
        if p:
            self.load(p)

    def load(self, path, then=None):
        """Read an STL off the UI thread; then() runs after it is shown (reopening a
        case continues from there)."""
        self._then = then
        if self.win.busy():
            self.win.log.add("Busy: wait for the current job or Cancel it first.", "warn")
            return
        path = os.path.abspath(path)
        self.win.settings.set("last_stl_dir", os.path.dirname(path))
        self.win.log.add(f"Opening {path}")

        def work(job):
            info = st.inspect_stl(path, lambda f, t: job.progress.emit(f, t))
            return info

        self.win.run_thread(work, f"Loading {os.path.basename(path)}", self._loaded)

    def _loaded(self, info, err, cancelled):
        if cancelled or err:
            if err:
                self.win.log.add("Could not read the STL: " + err.splitlines()[0], "error")
            return
        mesh = info.pop("mesh")
        self.info = info
        name = os.path.splitext(os.path.basename(info["path"]))[0]
        self.win.case_folder = None          # a new STL is a new, unsaved case
        self.win.set_case_name(name)
        self.file_lab.setText(os.path.basename(info["path"]))
        self.file_lab.setToolTip(info["path"])
        self.win.log.add(f"Loaded {os.path.basename(info['path'])} "
                         f"({info['faces']:,} faces)".replace(",", " "))
        v = self.win.view
        v.clear()
        v.add_mesh("surface", mesh.vertices, mesh.faces, self.win.theme.color("stl"),
                   role="surface")
        v.reset_camera()
        self.win.set_tab(0)
        # units: auto-detect, as stl_viewer does
        auto = st.auto_units(info["raw_extent"])
        self.force = False
        self.force_chk.blockSignals(True)
        self.force_chk.setChecked(False)
        self.force_chk.blockSignals(False)
        self._fill_units(auto)
        if auto:
            self.win.log.add(f"Units auto-detected: {auto} · "
                             f"{st.size_mm(info['raw_extent'], auto):.0f} mm across")
        else:
            mm = ", ".join(f"{u}: {st.size_mm(info['raw_extent'], u):.0f} mm"
                           for u in st.TO_MM)
            self.win.log.add(f"Units: no reading gives a 40–300 mm tree ({mm}). Choose "
                             f"the units and tick Force units.", "warn")
        self.win.tabs[1].stl_loaded()
        then, self._then = getattr(self, "_then", None), None
        if then:
            then()

    def set_units(self, units, forced):
        """Units chosen programmatically (reopening a saved case)."""
        k = self.unit_box.findData(units)
        if k >= 0:
            self.unit_box.setCurrentIndex(k)
        self.force_chk.setChecked(bool(forced))
        self._apply_units()
        self.win.tabs[1].units_changed()

    def _fill_units(self, auto):
        self.unit_box.blockSignals(True)
        self.unit_box.clear()
        for u in st.TO_MM:
            self.unit_box.addItem(f"{u} (auto-detected)" if u == auto else u, u)
        self.unit_box.setCurrentIndex(list(st.TO_MM).index(auto or "mm"))
        self.unit_box.setEnabled(True)
        self.unit_box.blockSignals(False)
        self.auto = auto
        self._apply_units()

    def _unit_changed(self, _k):
        self._apply_units()
        self.win.tabs[1].units_changed()

    def _force_changed(self, on):
        self.force = on
        self._apply_units()
        self.win.tabs[1].units_changed()

    def _apply_units(self):
        """Confirm the units if plausible (or forced); update the boxes and the lock."""
        if self.info is None:
            return
        u = self.unit_box.currentData()
        good = u in st.plausible_units(self.info["raw_extent"])
        self.force_chk.setVisible(not good)
        if good and self.force:
            self.force_chk.blockSignals(True)
            self.force_chk.setChecked(False)
            self.force_chk.blockSignals(False)
            self.force = False
        level, text = st.size_check(self.info, u, forced=self.force)
        _set_box(self.size_box, level, text)
        self.units = u if (good or self.force) else None
        info = self.info
        ends = str(info["open_ends"])
        if info["open_ends"] == 0:
            ends = "0 (closed; ends are opened during conversion)"
        set_kv(self.i_table, [("Faces", f"{info['faces']:,}".replace(",", " ")),
                              ("Extent", st.extent_text(info, u)),
                              ("Open ends", ends),
                              ("Mesh check", st.mesh_check_text(info))])
        self.win.mark_done(0, self.units is not None)

    # ------------------------------------------------------------- view
    def activate(self):
        super().activate()
        v = self.win.view
        v.set_visible("tree", False)
        v.set_visible("outlet", False)
        v.set_visible("surface", True)
        v.set_opacity("surface", 1.0)
        v.set_pickable("surface", True)
        v.highlight(None)

    def picked(self, name):
        if name:
            self.win.set_footer(f'Clicked geometry: "{name}"')
            self.win.log.add(f"clicked: {name}")
        else:
            self.win.set_footer(self.footer)

    def theme_changed(self):
        self.win.view.set_color("surface", self.win.theme.color("stl"))
        for n, d in self.win.view.actors.items():
            if d["role"] == "demo":
                self.win.view.set_color(n, self.win.theme.color("tree"))
        self.win.view.render()

    # ------------------------------------------------------------- demo tools
    def _demo_tools(self):
        self.s.addSpacing(10)
        self.s.addWidget(QLabel("Demo tools (python run_gui.py --demo)"))
        b = QPushButton("Load demo tree (svCoronaryNormal)")
        b.clicked.connect(self.demo_tree)
        self.s.addWidget(b)
        b2 = QPushButton("Run test job (10 s)")
        b2.clicked.connect(self.test_job)
        self.s.addWidget(b2)

    def demo_tree(self):
        path = os.path.join(ROOT, "trees", "_v_svCoronaryNormal.json")
        items = json.load(open(path))["vessels"]
        v = self.win.view
        v.clear()
        for it in items:
            cl = it.get("_centerline_mm")
            if cl and len(cl) > 1:
                v.add_polyline(it["name"], cl, self.win.theme.color("tree"), width=5,
                               role="demo")
        v.reset_camera()
        self.win.log.add(f"demo: drew {len(items)} vessels from {os.path.relpath(path, ROOT)}")

    def test_job(self):
        code = ("import time,sys\n"
                "for c in range(1,6):\n"
                "  for k in range(20):\n"
                "    print(f'PROGRESS cycle {c} 5 {k/20:.3f}', flush=True); time.sleep(0.1)\n"
                "  print(f'    cycle {c}: test line', flush=True)\n"
                "  if c == 3: print('WARNING: this is a test warning', flush=True)\n"
                "print('test job finished', flush=True)\n")
        self.win.run_process([sys.executable, "-c", code], "Test job",
                             lambda code, cancelled: None)


# ======================================================================= Convert
class ConvertTab(Tab):
    title = "Extracted tree"
    footer = "Click a row in the segment table to highlight it here"

    def build(self):
        self.tree_path = None
        self.meta = None
        self.segs = []
        self.selected = None
        d = st.CONVERT_DEFAULTS

        self.s.addWidget(section_label("Units"))
        self.unit_lab = QComboBox()
        self.unit_lab.setEnabled(False)
        self.unit_lab.setToolTip("Units are chosen in step 1 · Import")
        self.s.addWidget(self.unit_lab)
        self.force_chk = QCheckBox("Force units")
        self.force_chk.setToolTip("Convert even if the units make the object other than "
                                  "40–300 mm across (passes --no-strict to the converter)")
        self.force_chk.toggled.connect(self._force_toggled)
        self.s.addWidget(self.force_chk)
        self.s.addWidget(section_label("Anatomical frame"))
        self.frame = QComboBox()
        for label, val in st.FRAMES:
            self.frame.addItem(label, val)
        self.frame.setToolTip("RAS: research/VMR models. LPS: STLs exported from CT "
                              "(DICOM) coordinates. Unoriented: names are topological only.")
        self.s.addWidget(self.frame)
        self.fast = QCheckBox("Fast preview")
        self.fast.setToolTip("Skips the tangent search for the smallest cross-section "
                             "(--no-refine). Round trip: LAD 0.3430 -> 0.4685. Preview only.")
        self.s.addWidget(self.fast)
        fast_note = muted("(less accurate at stenoses)")
        fast_note.setContentsMargins(22, 0, 0, 0)
        self.s.addWidget(fast_note)

        self.adv_btn = QPushButton("▸ Advanced")
        self.adv_btn.setObjectName("disclosure")
        self.adv_btn.clicked.connect(self._toggle_adv)
        self.s.addWidget(self.adv_btn)
        self.adv = QWidget()
        f = QFormLayout(self.adv)
        f.setContentsMargins(12, 0, 0, 0)
        self.aorta = QComboBox()
        for label, val in st.AORTA:
            self.aorta.addItem(label, val)
        self.aorta.setToolTip("Is an aortic root part of the STL? Auto decides from the "
                              "open ends (3 or more, the second ≥ 4 mm radius).")
        self.smooth = QDoubleSpinBox()
        self.smooth.setRange(0.0, 5.0)
        self.smooth.setSingleStep(0.1)
        self.smooth.setDecimals(2)
        self.smooth.setSuffix(" mm")
        self.smooth.setToolTip("smooth_mm: Savitzky-Golay window on the solver radius")
        self.minr = QDoubleSpinBox()
        self.minr.setRange(0.0, 2.0)
        self.minr.setSingleStep(0.05)
        self.minr.setDecimals(2)
        self.minr.setSuffix(" mm")
        self.minr.setToolTip("min_radius_mm: thinner sections are unresolved, not lesions")
        _shrinkable(self.unit_lab, self.frame, self.aorta, self.smooth, self.minr)
        f.addRow("Aorta", self.aorta)
        f.addRow("Smoothing", self.smooth)
        f.addRow("Min radius", self.minr)
        reset = QPushButton("Reset to defaults")
        reset.setObjectName("small")
        reset.clicked.connect(self.reset_defaults)
        f.addRow("", reset)
        self.adv.hide()
        self.s.addWidget(self.adv)

        self.go = QPushButton("Convert to tree")
        self.go.setObjectName("primary")
        self.go.clicked.connect(self.convert)
        self.s.addWidget(self.go)
        self.saved_lab = muted("")
        self.s.addWidget(self.saved_lab)
        self.stl_chk = QCheckBox("Show STL (faded)")
        self.stl_chk.setChecked(True)
        self.stl_chk.toggled.connect(lambda on: self.win.view.set_visible("surface", on))
        self.s.addWidget(self.stl_chk)
        self.reset_defaults()

        # info: segment table, warnings, saved trees
        self.i.addWidget(QLabel("Segments found (click a row to highlight it)"))
        self.table = QTableWidget(0, 3)
        self.table.setObjectName("segTable")
        self.table.setHorizontalHeaderLabels(["Segment", "Length [mm]", "r mean [mm]"])
        self.table.verticalHeader().hide()
        self.table.setShowGrid(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.Stretch)
        hh.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.table.itemSelectionChanged.connect(self._row_selected)
        self.table.setFocusPolicy(Qt.NoFocus)
        _fit_height(self.table)
        self.i.addWidget(self.table)
        self.labels_box = _box("note")
        self.labels_box.hide()
        self.i.addWidget(self.labels_box)
        self.warn_box = _box("warn")
        self.warn_box.hide()
        self.i.addWidget(self.warn_box)
        self.i.addWidget(QLabel("Saved trees"))
        self.saved_w = QWidget()
        self.saved_l = QFormLayout(self.saved_w)
        self.saved_l.setContentsMargins(0, 0, 0, 0)
        self.saved_l.setVerticalSpacing(2)
        self.i.addWidget(self.saved_w)
        self.refresh_saved()
        self.go.setEnabled(False)
        self.go.setToolTip("Open an STL in step 1 first")

    # ------------------------------------------------------------- settings
    def reset_defaults(self):
        d = st.CONVERT_DEFAULTS
        self.aorta.setCurrentIndex([v for _, v in st.AORTA].index(d["aorta"]))
        self.smooth.setValue(d["smooth_mm"])
        self.minr.setValue(d["min_radius_mm"])

    def _toggle_adv(self):
        on = not self.adv.isVisible()
        self.adv.setVisible(on)
        self.adv_btn.setText(("▾ " if on else "▸ ") + "Advanced")

    def settings_dict(self):
        imp = self.win.tabs[0]
        return dict(units=imp.unit_box.currentData(), force=imp.force,
                    coord_system=self.frame.currentData(), fast=self.fast.isChecked(),
                    aorta=self.aorta.currentData(), smooth_mm=self.smooth.value(),
                    min_radius_mm=self.minr.value())

    def apply_settings(self, s):
        if s.get("coord_system"):
            self.frame.setCurrentIndex(max(0, [v for _, v in st.FRAMES]
                                              .index(s["coord_system"])))
        self.fast.setChecked(bool(s.get("fast")))
        self.aorta.setCurrentIndex([v for _, v in st.AORTA].index(s.get("aorta", "auto")))
        self.smooth.setValue(float(s.get("smooth_mm", 0.6)))
        self.minr.setValue(float(s.get("min_radius_mm", 0.20)))

    # ------------------------------------------------------------- import events
    def stl_loaded(self):
        """A new STL: drop the old tree, then offer this STL's saved tree if it exists."""
        self.clear_tree()
        self.units_changed()
        imp = self.win.tabs[0]
        p = st.tree_path_for(imp.info["path"])
        if os.path.exists(p):
            try:
                meta, _ = st.load_tree(p)
            except Exception:
                meta = {}
            if st.same_file(meta.get("_source_stl"), imp.info["path"]) and \
                    meta.get("_units") == imp.units:
                self.apply_settings(st.settings_from_args(meta.get("_args")))
                self.show_tree(p, cached=True)

    def units_changed(self):
        imp = self.win.tabs[0]
        u = imp.unit_box.currentData()
        self.unit_lab.clear()
        if u:
            self.unit_lab.addItem(f"{u} (confirmed)" if imp.units else f"{u} (not confirmed)")
        self.force_chk.blockSignals(True)
        self.force_chk.setChecked(imp.force)
        self.force_chk.blockSignals(False)
        if self.meta is not None and self.meta.get("_units") != imp.units:
            self.win.log.add("Units changed: the tree on screen was made with "
                             f"{self.meta.get('_units')}; convert again.", "warn")
            self.clear_tree()
        self._update_button()

    def _force_toggled(self, on):
        imp = self.win.tabs[0]
        imp.force_chk.setChecked(on)        # one setting, shown in both tabs
        self._update_button()

    def _update_button(self):
        imp = self.win.tabs[0]
        ok = imp.info is not None and imp.units is not None and not self.win.busy()
        self.go.setEnabled(ok)
        if imp.info is None:
            self.go.setToolTip("Open an STL in step 1 first")
        elif imp.units is None:
            self.go.setToolTip("The units are not plausible: choose others or tick "
                               "Force units")
        else:
            self.go.setToolTip("")
        if self.meta is not None:
            self.go.setText("Convert again")
        else:
            self.go.setText("Convert to tree")

    # ------------------------------------------------------------- convert
    def convert(self):
        imp = self.win.tabs[0]
        if imp.info is None or imp.units is None:
            self._update_button()
            return
        s = self.settings_dict()
        os.makedirs(st.TREES_DIR, exist_ok=True)
        cmd = st.convert_cmd(imp.info["path"], s["units"], s["coord_system"], s["fast"],
                             s["force"], s["aorta"], s["smooth_mm"], s["min_radius_mm"])
        out = st.tree_path_for(imp.info["path"])
        self.clear_tree()
        self.win.log.add(f"Converting with {self.frame.currentText()} frame, units "
                         f"{s['units']}" + (" (forced)" if s["force"] else "")
                         + (", fast preview" if s["fast"] else ""))
        prog = st.ConvertProgress()

        def done(code, cancelled):
            self._update_button()
            if cancelled:
                return
            if code == 0 and os.path.exists(out):
                self.show_tree(out)
            else:
                _set_box(self.warn_box, "warn",
                         "Conversion failed; the log shows the converter's message.")

        if self.win.run_process(cmd, "Converting", done,
                                progress=lambda line: prog(line)):
            self.win.status.set_text("Converting...")
            self._update_button()

    # ------------------------------------------------------------- tree display
    def clear_tree(self):
        self.tree_path, self.meta, self.segs, self.selected = None, None, [], None
        self.win.view.clear("tree")
        self.table.setRowCount(0)
        _fit_height(self.table)
        self.saved_lab.setText("")
        self.labels_box.hide()
        self.warn_box.hide()
        self.win.mark_done(1, False)
        self._update_button()

    def show_tree(self, path, cached=False):
        try:
            meta, segs = st.load_tree(path)
        except Exception as e:
            self.win.log.add(f"Could not read {path}: {e}", "error")
            return
        self.tree_path, self.meta, self.segs = path, meta, segs
        v = self.win.view
        v.clear("tree")
        col = self.win.theme.color("tree")
        for sg in segs:
            if sg["centerline"] is not None and len(sg["centerline"]) > 1:
                v.add_polyline(sg["name"], sg["centerline"], col, width=5, role="tree")
        self.table.blockSignals(True)
        self.table.setRowCount(len(segs))
        for r, sg in enumerate(segs):
            for c, val in enumerate([sg["name"], f"{sg['length_mm']:.1f}",
                                     f"{sg['r_mean_mm']:.2f}"]):
                it = QTableWidgetItem(val)
                if c:
                    it.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
                self.table.setItem(r, c, it)
        self.table.clearSelection()
        self.table.blockSignals(False)
        _fit_height(self.table)
        rel = os.path.relpath(path, ROOT).replace("\\", "/")
        self.saved_lab.setText(f"Saved as {rel}" + (" (loaded, not recomputed)"
                                                    if cached else ""))
        lab = meta.get("_labels") or {}
        bits = []
        if lab.get("labeling"):
            bits.append(f"Names: {lab['labeling']} ({lab.get('coord_system', '?')})")
        if lab.get("dominance"):
            bits.append(f"dominance {lab['dominance']}")
        _set_box(self.labels_box, "note", " · ".join(bits))
        warns = list(lab.get("warnings") or [])
        _set_box(self.warn_box, "warn", "\n".join("• " + w for w in warns))
        self.win.log.add(f"{'Loaded saved' if cached else 'Converted'} tree: "
                         f"{len(segs)} segments · {rel}")
        if self.win.current == 1:
            self.activate()
        else:
            v.set_visible("tree", False)
        v.reset_camera()
        self.win.mark_done(1, True)
        self.refresh_saved()
        self._update_button()

    def refresh_saved(self):
        while self.saved_l.rowCount():
            self.saved_l.removeRow(0)
        paths = st.saved_trees()
        if not paths:
            self.saved_l.addRow(muted("None yet."))
            return
        for p in paths[:12]:
            b = QPushButton(os.path.basename(p))
            b.setObjectName("link")
            b.setCursor(Qt.PointingHandCursor)
            b.setToolTip(p)
            b.clicked.connect(lambda _=False, q=p: self.open_saved(q))
            self.saved_l.addRow(b)

    def open_saved(self, path):
        """Open a saved tree: its STL (if still there) then the tree with its settings."""
        if self.win.busy():
            self.win.log.add("Busy: wait for the current job or Cancel it first.", "warn")
            return
        try:
            meta, _ = st.load_tree(path)
        except Exception as e:
            self.win.log.add(f"Could not read {path}: {e}", "error")
            return
        src = meta.get("_source_stl")
        imp = self.win.tabs[0]
        if imp.info is not None and st.same_file(src, imp.info["path"]):
            self.apply_settings(st.settings_from_args(meta.get("_args")))
            self.show_tree(path, cached=True)
            return
        if src and os.path.exists(src):
            self.win.log.add(f"Opening the STL this tree was made from: {src}")
            imp.load(src)               # stl_loaded() then picks up the saved tree
        else:
            self.win.log.add(f"The STL this tree was made from is not available ({src}); "
                             "open it in step 1 to use this tree.", "warn")

    # ------------------------------------------------------------- selection
    def _row_selected(self):
        rows = self.table.selectionModel().selectedRows()
        name = self.segs[rows[0].row()]["name"] if rows else None
        self._select(name, from_table=True)

    def _select(self, name, from_table=False):
        self.selected = name
        self.win.view.highlight(name)
        self.win.set_view_title(f"{self.title} · selected: {name}" if name else self.title)
        if not from_table:
            self.table.blockSignals(True)
            self.table.clearSelection()
            for r, sg in enumerate(self.segs):
                if sg["name"] == name:
                    self.table.selectRow(r)
                    self.table.scrollToItem(self.table.item(r, 0))
            self.table.blockSignals(False)

    def picked(self, name):
        if name and any(sg["name"] == name for sg in self.segs):
            self._select(name)
            self.win.log.add(f"clicked: {name}")
        elif not name:
            self._select(None)

    # ------------------------------------------------------------- view
    def activate(self):
        super().activate()
        v = self.win.view
        v.set_visible("outlet", False)
        v.set_visible("demo", False)
        v.set_visible("tree", True)
        v.set_visible("surface", self.stl_chk.isChecked())
        v.set_opacity("surface", 0.15)
        v.set_pickable("surface", False)
        if self.selected:
            self.win.set_view_title(f"{self.title} · selected: {self.selected}")
        v.highlight(self.selected)

    def deactivate(self):
        self.win.view.set_pickable("surface", True)

    def theme_changed(self):
        v = self.win.view
        for n, d in v.actors.items():
            if d["role"] == "tree":
                v.set_color(n, self.win.theme.color("tree"))
        v.render()
