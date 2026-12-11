"""The four step tabs: the base class and the tabs still to come (Solve in Phase 4,
Results in Phase 5). Import and Convert are in prep_tabs.py.

Tab interface used by MainWindow: settings_page, info_page (QWidgets), activate(),
deactivate(), picked(name), theme_changed()."""
import os

from PySide6.QtWidgets import QVBoxLayout, QWidget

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
    from .prep_tabs import ConvertTab, ImportTab
    return [ImportTab(win), ConvertTab(win), SolveTab(win), ResultsTab(win)]
