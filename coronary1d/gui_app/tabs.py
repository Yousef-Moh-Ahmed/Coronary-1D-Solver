"""The step tabs' base class. The tabs: prep_tabs.py (Import, Convert), solve_tab.py,
results_tab.py.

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


def make_tabs(win):
    from .prep_tabs import ConvertTab, ImportTab
    from .results_tab import ResultsTab
    from .solve_tab import SolveTab
    return [ImportTab(win), ConvertTab(win), SolveTab(win), ResultsTab(win)]
