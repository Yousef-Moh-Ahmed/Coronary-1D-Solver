"""Main window: top bar (case, step tabs, Saved cases / Save / Save as..., bright/dark
toggle, Appearance), SETTINGS | 3D view | INFO (resizable, collapsible), status bar, LOG.

Tabs plug in through a small interface (see tabs.py): each provides a settings page, an
info page, a view title and a footer, and is told when it becomes active."""
import base64
import os
import re

from PySide6.QtCore import QByteArray, Qt, QTimer
from PySide6.QtWidgets import (QApplication, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
                               QPushButton, QSplitter, QVBoxLayout, QWidget)

from .appearance import AppearanceDialog
from .jobs import ProcessJob, ThreadJob
from .settings_store import Settings
from .theme import Theme
from .view3d import View3D
from .widgets import Card, CollapsiblePanel, LogPanel, StatusBar

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # .../coronary1d
STEPS = ["1 · Import", "2 · Convert", "3 · Solve", "4 · Results"]
_PROGRESS = re.compile(r"^PROGRESS cycle (\d+) (\d+) ([0-9.]+)")


class MainWindow(QMainWindow):
    def __init__(self, demo=False):
        super().__init__()
        self.demo = demo
        self.settings = Settings()
        self.theme = Theme(self.settings.get("mode", "bright"),
                           self.settings.get("colors", {}))
        self.setWindowTitle("Coronary 1D FFR")
        self.job = None
        self.case_name = "(no case)"
        self.step_done = [False, False, False, False]
        self._expanded = False
        self._before_expand = None

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(10)
        outer.addWidget(self._topbar())

        self.settings_panel = CollapsiblePanel("Settings", "left")
        self.info_panel = CollapsiblePanel("Info", "right")
        self.view = View3D(self.theme)
        self.view.expand_toggled.connect(self.toggle_expand)
        self.view.picked.connect(self._on_pick)
        self.hsplit = QSplitter(Qt.Horizontal)
        self.hsplit.setChildrenCollapsible(False)
        self.hsplit.setHandleWidth(10)
        self.hsplit.addWidget(self.settings_panel)
        self.hsplit.addWidget(self.view)
        self.hsplit.addWidget(self.info_panel)
        self.hsplit.setStretchFactor(1, 1)
        for p in (self.settings_panel, self.info_panel):
            p.toggled.connect(lambda _on, panel=p: self._panel_toggled(panel))

        self.status = StatusBar()
        self.status.cancel_requested.connect(self.cancel_job)
        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.setSpacing(10)
        tl.addWidget(self.hsplit, 1)
        tl.addWidget(self.status)

        self.log = LogPanel(self.theme)
        self.log.hide_requested.connect(lambda: self.set_log_shown(False))
        self.log_rail = Card()
        rl = QHBoxLayout(self.log_rail)
        rl.setContentsMargins(14, 4, 14, 4)
        t = QLabel("LOG")
        t.setObjectName("panelTitle")
        show = QPushButton("Show")
        show.setObjectName("small")
        show.clicked.connect(lambda: self.set_log_shown(True))
        rl.addWidget(t)
        rl.addStretch(1)
        rl.addWidget(show)
        self.log_rail.hide()

        self.vsplit = QSplitter(Qt.Vertical)
        self.vsplit.setChildrenCollapsible(False)
        self.vsplit.setHandleWidth(10)
        self.vsplit.addWidget(top)
        self.vsplit.addWidget(self.log)
        self.vsplit.setStretchFactor(0, 1)
        outer.addWidget(self.vsplit, 1)
        outer.addWidget(self.log_rail)

        from .tabs import make_tabs
        self.tabs = make_tabs(self)
        from .case_actions import CaseManager
        self.cases = CaseManager(self)
        for t in self.tabs:
            self.settings_panel.add_page(t.settings_page)
            self.info_panel.add_page(t.info_page)
        self.current = 0
        self.apply_theme()
        self._restore_layout()
        self.set_tab(0)
        self.setAcceptDrops(True)          # drop an .stl anywhere on the window
        self.update_tabs()
        self.log.add("Ready. Appearance settings: " + self.settings.path)

    # ------------------------------------------------------------------ top bar
    def _topbar(self):
        bar = Card()
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(14, 8, 14, 8)
        lay.setSpacing(8)
        box = QVBoxLayout()
        box.setSpacing(0)
        cap = QLabel("Case")
        cap.setObjectName("caseCaption")
        self.case_label = QLabel("(no case)")
        self.case_label.setObjectName("caseName")
        box.addWidget(cap)
        box.addWidget(self.case_label)
        lay.addLayout(box)
        lay.addSpacing(14)
        self.tab_buttons = []
        for i, s in enumerate(STEPS):
            b = QPushButton(s)
            b.setObjectName("tab")
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, k=i: self.set_tab(k))
            lay.addWidget(b)
            self.tab_buttons.append(b)
        lay.addStretch(1)
        self.saved_btn = QPushButton("Saved cases")
        self.save_btn = QPushButton("Save")
        self.saveas_btn = QPushButton("Save as...")
        self.saveas_btn.setObjectName("primary")
        for b in (self.saved_btn, self.save_btn, self.saveas_btn):
            b.setCursor(Qt.PointingHandCursor)
            lay.addWidget(b)
        self.saved_btn.clicked.connect(lambda: self.cases.saved_cases())
        self.save_btn.clicked.connect(lambda: self.cases.save())
        self.saveas_btn.clicked.connect(lambda: self.cases.save_as())
        self.save_btn.setToolTip("Save into the current case folder (Save as... the first "
                                 "time)")
        lay.addSpacing(10)
        self.mode_btn = QPushButton()
        self.mode_btn.setToolTip("Switch bright / dark mode")
        self.mode_btn.setCursor(Qt.PointingHandCursor)
        self.mode_btn.clicked.connect(self.toggle_mode)
        self.appear_btn = QPushButton("Appearance...")
        self.appear_btn.setToolTip("Colours of each mode")
        self.appear_btn.clicked.connect(self.open_appearance)
        lay.addWidget(self.mode_btn)
        lay.addWidget(self.appear_btn)
        return bar

    def set_case_name(self, name):
        self.case_name = name
        self.case_label.setText(name)

    # ------------------------------------------------------------------ tabs
    def set_tab(self, k):
        if not self.tab_enabled(k):
            return
        if 0 <= self.current < len(self.tabs) and k != self.current:
            self.tabs[self.current].deactivate()
        self.current = k
        t = self.tabs[k]
        self.settings_panel.show_page(t.settings_page)
        self.info_panel.show_page(t.info_page)
        for i, b in enumerate(self.tab_buttons):
            b.setObjectName("tabActive" if i == k else "tab")
            b.style().unpolish(b)
            b.style().polish(b)
        t.activate()

    def tab_enabled(self, k):
        return self.demo or k == 0 or all(self.step_done[:k])

    def update_tabs(self):
        for i, b in enumerate(self.tab_buttons):
            on = self.tab_enabled(i)
            b.setEnabled(on)
            b.setToolTip("" if on else f"Locked: finish step {i} ({STEPS[i - 1]}) first")

    def mark_done(self, step, done=True):
        """step 0..3; un-doing a step also un-does every later one."""
        self.step_done[step] = done
        if not done:
            for j in range(step + 1, 4):
                self.step_done[j] = False
        self.update_tabs()

    def set_view_title(self, text):
        self.view.title.setText(text)

    def set_footer(self, html):
        self.view.footer.setText(html)

    # ------------------------------------------------------------------ drag & drop
    @staticmethod
    def _dropped_stl(e):
        md = e.mimeData()
        if md.hasUrls():
            for u in md.urls():
                p = u.toLocalFile()
                if p.lower().endswith(".stl"):
                    return p
        return None

    def dragEnterEvent(self, e):
        if self._dropped_stl(e):
            e.acceptProposedAction()

    def dropEvent(self, e):
        p = self._dropped_stl(e)
        if p:
            e.acceptProposedAction()
            self.open_stl(p)

    def open_stl(self, path):
        self.tabs[0].load(path)

    def _on_pick(self, name):
        self.tabs[self.current].picked(name)

    # ------------------------------------------------------------------ panels
    def _panel_toggled(self, panel):
        sizes = self.hsplit.sizes()
        i = 0 if panel is self.settings_panel else 2
        if panel.is_shown():
            w = self.settings.get("panel_w", {}).get(str(i), 320)
            sizes[1] = max(sizes[1] - (w - sizes[i]), 200)
            sizes[i] = w
        else:
            sizes[1] += sizes[i] - 28
            sizes[i] = 28
        self.hsplit.setSizes(sizes)

    def toggle_expand(self):
        if not self._expanded:
            self._before_expand = (self.settings_panel.is_shown(), self.info_panel.is_shown())
            self._remember_widths()
            total = sum(self.hsplit.sizes())
            self.settings_panel.hide()
            self.info_panel.hide()
            self.hsplit.setSizes([0, total, 0])
            self.view.expand_btn.setText("Restore panels")
            self._expanded = True
        else:
            self.settings_panel.show()
            self.info_panel.show()
            self.view.expand_btn.setText("Expand view")
            self._expanded = False
            QTimer.singleShot(0, self._apply_widths)

    def _remember_widths(self):
        s = self.hsplit.sizes()
        pw = self.settings.get("panel_w", {})
        if self.settings_panel.is_shown() and s[0] > 40:
            pw["0"] = s[0]
        if self.info_panel.is_shown() and s[2] > 40:
            pw["2"] = s[2]
        self.settings.set("panel_w", pw)

    def _apply_widths(self):
        pw = self.settings.get("panel_w", {})
        s = self.hsplit.sizes()
        total = sum(s)
        a = pw.get("0", 300) if self.settings_panel.is_shown() else 28
        c = pw.get("2", 380) if self.info_panel.is_shown() else 28
        self.hsplit.setSizes([a, max(total - a - c, 200), c])

    def set_log_shown(self, on):
        if not on and self.log.isVisible():
            self.settings.set("vsplit", self.vsplit.sizes())
        self.log.setVisible(on)
        self.log_rail.setVisible(not on)
        if on:
            vs = self.settings.get("vsplit") or [700, 170]
            total = max(sum(self.vsplit.sizes()), sum(vs))
            h = min(max(vs[1], 90), total // 2)
            self.vsplit.setSizes([total - h, h])

    # ------------------------------------------------------------------ theme
    def apply_theme(self):
        app = QApplication.instance()
        app.setStyleSheet(self.theme.qss())
        c = self.theme.c
        for p in (self.settings_panel, self.info_panel):
            p.rail.set_colors(c["text"], c["panel_bg"], c["border"])
        self.view.apply_theme()
        self.log.recolor()
        self.mode_btn.setText("☾  Dark mode" if self.theme.mode == "bright"
                              else "☀  Bright mode")
        for t in getattr(self, "tabs", []):
            t.theme_changed()

    def toggle_mode(self):
        self.theme.mode = "dark" if self.theme.mode == "bright" else "bright"
        self.apply_theme()
        self._save_settings()

    def open_appearance(self):
        def changed():
            self.apply_theme()
            self._save_settings()
        AppearanceDialog(self.theme, changed, self).exec()

    # ------------------------------------------------------------------ jobs
    def busy(self):
        return self.job is not None

    def run_process(self, cmd, task, on_done, on_line=None, progress=None):
        """Run a command-line tool off the UI thread. progress(line) -> (fraction, text)
        or None. PROGRESS lines are parsed by default and not written to the log."""
        if self.busy():
            self.log.add("Another job is still running; wait or Cancel it first.", "warn")
            return False
        self.log.add(f"{task}: " + " ".join(_q(c) for c in cmd))   # one line per command
        self.job = ProcessJob(cmd, ROOT, self)
        self.status.start(task)

        def line(s):
            m = _PROGRESS.match(s)
            if m:
                c, mx, f = int(m.group(1)), int(m.group(2)), float(m.group(3))
                self.status.set_fraction((c - 1 + f) / max(mx, 1))
                self.status.set_text(f"Solving · cycle {c} of max {mx}")
                return
            if progress:
                r = progress(s)
                if r:
                    self.status.set_fraction(r[0])
                    if r[1]:
                        self.status.set_text(r[1])
            if s.strip():
                self.log.add(s)
            if on_line:
                on_line(s)

        def done(code, cancelled):
            self.job = None
            if cancelled:
                self.status.finish("Cancelled")
                self.log.add(f"{task}: cancelled by the user", "warn")
            elif code == 0:
                self.status.finish("Done", 1.0)
            else:
                self.status.finish(f"Failed (exit {code})")
                self.log.add(f"{task}: failed with exit code {code}", "error")
            on_done(code, cancelled)

        self.job.line.connect(line)
        self.job.finished.connect(done)
        self.job.start()
        return True

    def run_thread(self, fn, task, on_done):
        """In-process callable fn(job) on a worker thread (save, report)."""
        if self.busy():
            self.log.add("Another job is still running; wait or Cancel it first.", "warn")
            return False
        self.log.add(task)
        self.job = ThreadJob(fn, self)
        self.status.start(task)
        self.job.line.connect(self.log.add)
        self.job.progress.connect(lambda f, t: (self.status.set_fraction(f),
                                                t and self.status.set_text(t)))

        def done(value, err, cancelled):
            self.job = None
            if cancelled:
                self.status.finish("Cancelled")
                self.log.add(f"{task}: cancelled", "warn")
            elif err:
                self.status.finish("Failed")
                self.log.add(f"{task} failed: {err}", "error")
            else:
                self.status.finish("Done", 1.0)
            on_done(value, err, cancelled)

        self.job.finished.connect(done)
        self.job.start()
        return True

    def cancel_job(self):
        if self.job is not None:
            self.status.set_text("Cancelling...")
            self.job.cancel()

    # ------------------------------------------------------------------ settings
    def _restore_layout(self):
        g = self.settings.get("geometry")
        if g:
            self.restoreGeometry(QByteArray(base64.b64decode(g)))
        else:                       # first run: the design size, but never larger than the screen
            av = QApplication.primaryScreen().availableGeometry()
            self.resize(min(1440, int(av.width() * 0.92)), min(980, int(av.height() * 0.9)))
            self.move(av.center() - self.rect().center())
        hs = self.settings.get("hsplit")
        vs = self.settings.get("vsplit")
        self.settings_panel.set_shown(self.settings.get("settings_shown", True))
        self.info_panel.set_shown(self.settings.get("info_shown", True))
        self.set_log_shown(self.settings.get("log_shown", True))
        self.hsplit.setSizes(hs if hs else [300, 720, 380])
        self.vsplit.setSizes(vs if vs else [700, 170])

    def _save_settings(self):
        if not self._expanded:
            self.settings.set("hsplit", self.hsplit.sizes())
            self._remember_widths()
            self.settings.set("settings_shown", self.settings_panel.is_shown())
            self.settings.set("info_shown", self.info_panel.is_shown())
        if self.log.isVisible():
            self.settings.set("vsplit", self.vsplit.sizes())
        self.settings.set("log_shown", self.log.isVisible())
        self.settings.set("geometry", base64.b64encode(bytes(self.saveGeometry())).decode())
        self.settings.set("mode", self.theme.mode)
        self.settings.set("colors", self.theme.overrides)
        try:
            self.settings.save()
        except OSError as e:
            self.log.add(f"could not save app settings: {e}", "warn")

    def closeEvent(self, e):
        if self.busy():
            r = QMessageBox.question(self, "Job running",
                                     "A job is still running. Cancel it and quit?")
            if r != QMessageBox.Yes:
                e.ignore()
                return
            self.cancel_job()
        if self._expanded:
            self.toggle_expand()
        self._save_settings()
        self.view.shutdown()
        super().closeEvent(e)


def _q(s):
    s = str(s)
    if "\n" in s:                       # inline script (python -c): do not spill it
        return "<script>"
    return f'"{s}"' if " " in s else s
