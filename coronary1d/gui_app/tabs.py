"""The four step tabs. Phase 2: the frame only (titles, footers, placeholder panels);
Import/Convert arrive in Phase 3, Solve in Phase 4, Results in Phase 5.

Tab interface used by MainWindow: settings_page, info_page (QWidgets), activate(),
deactivate(), picked(name), theme_changed()."""
import json
import os
import sys

from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget

from .widgets import muted

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _page():
    w = QWidget()
    lay = QVBoxLayout(w)
    lay.setContentsMargins(0, 4, 0, 4)
    lay.setSpacing(8)
    return w, lay


class Tab:
    title = ""
    footer = ""
    phase = ""

    def __init__(self, win):
        self.win = win
        self.settings_page, self.s = _page()
        self.info_page, self.i = _page()
        self.build()
        self.s.addStretch(1)
        self.i.addStretch(1)

    def build(self):
        self.s.addWidget(muted(f"The settings of this step arrive in {self.phase}."))
        self.i.addWidget(muted(f"The information of this step arrives in {self.phase}."))

    def activate(self):
        self.win.set_view_title(self.title)
        self.win.set_footer(self.footer)

    def deactivate(self):
        pass

    def picked(self, name):
        if name:
            self.win.log.add(f"clicked: {name}")

    def theme_changed(self):
        pass


class ImportTab(Tab):
    title = "STL preview"
    footer = 'Click geometry: "surface"'
    phase = "Phase 3"

    def build(self):
        super().build()
        if not self.win.demo:
            return
        self.s.addWidget(QLabel("Demo tools (python run_gui.py --demo)"))
        b = QPushButton("Load demo tree (svCoronaryNormal)")
        b.clicked.connect(self.demo_tree)
        self.s.addWidget(b)
        b2 = QPushButton("Run test job (10 s)")
        b2.clicked.connect(self.test_job)
        self.s.addWidget(b2)
        self.s.addWidget(muted("The test job is a separate Python process printing progress "
                               "lines; Cancel kills it. It changes no file."))

    def demo_tree(self):
        path = os.path.join(ROOT, "trees", "_v_svCoronaryNormal.json")
        items = json.load(open(path))["vessels"]
        v = self.win.view
        v.clear()
        n = 0
        for it in items:
            cl = it.get("_centerline_mm")
            if cl and len(cl) > 1:
                v.add_polyline(it["name"], cl, self.win.theme.color("tree"), width=5)
                n += 1
        v.reset_camera()
        self.win.log.add(f"demo: drew {n} vessels from {os.path.relpath(path, ROOT)}")
        self.win.set_case_name("demo")

    def picked(self, name):
        v = self.win.view
        v.highlight(name or None)
        self.win.set_view_title(f"{self.title} · selected: {name}" if name else self.title)
        self.win.log.add(f"clicked: {name or '(background)'}")

    def theme_changed(self):
        v = self.win.view
        for n, d in v.actors.items():
            if d["role"] == "tree":
                v.set_color(n, self.win.theme.color("tree"))
        v.render()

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


class ConvertTab(Tab):
    title = "Extracted tree"
    footer = "Click a row in the segment table to highlight it here"
    phase = "Phase 3"


class SolveTab(Tab):
    title = "Tree with outlets"
    footer = "Click a segment to see its name and values"
    phase = "Phase 4"


class ResultsTab(Tab):
    title = "Tree coloured by FFR"
    phase = "Phase 5"

    def activate(self):
        c = self.win.theme.c
        sq = lambda k: f'<span style="color:{c[k]}">■</span>'   # noqa: E731
        self.footer = (f"FFR {sq('ffr_green')} ≥ 0.90 green {sq('ffr_amber')} 0.80–0.90 "
                       f"amber {sq('ffr_red')} &lt; 0.80 red")
        super().activate()

    def theme_changed(self):
        if self.win.current == 3:
            self.activate()


def make_tabs(win):
    return [ImportTab(win), ConvertTab(win), SolveTab(win), ResultsTab(win)]
