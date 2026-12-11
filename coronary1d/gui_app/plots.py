"""Embedded matplotlib plots in the theme's colours. Every axis is numbered and
labelled with its quantity and unit."""
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import QSizePolicy


class PlotCanvas(FigureCanvasQTAgg):
    def __init__(self, theme, height_px=170, parent=None):
        self.theme = theme
        self.fig = Figure(figsize=(3.2, height_px / 100), dpi=100)
        super().__init__(self.fig)
        self.setParent(parent)
        self.setMinimumHeight(height_px)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._last = None

    def plot(self, series, xlabel, ylabel, title=None, vlines=()):
        """series: [(x, y, label or None, colour key or None, dashed)]"""
        self._last = (series, xlabel, ylabel, title, vlines)
        c = self.theme.c
        st = self.theme.mpl_style()
        self.fig.clear()
        self.fig.set_facecolor(st["figure.facecolor"])
        ax = self.fig.add_subplot(111)
        ax.set_facecolor(st["axes.facecolor"])
        for sp in ax.spines.values():
            sp.set_color(st["axes.edgecolor"])
        ax.tick_params(colors=st["xtick.color"], labelsize=8)
        ax.grid(True, color=st["grid.color"], linewidth=0.6)
        cols = [c["accent"], c["ffr_amber"], c["ffr_green"], c["ffr_red"], c["text2"]]
        named = False
        for k, (x, y, lab, ck, dashed) in enumerate(series):
            ax.plot(x, y, color=c.get(ck, cols[k % len(cols)]) if ck else cols[k % len(cols)],
                    linewidth=1.4, linestyle="--" if dashed else "-", label=lab)
            named = named or bool(lab)
        for xv in vlines:
            ax.axvline(xv, color=st["axes.edgecolor"], linewidth=0.8, linestyle=":")
        ax.set_xlabel(xlabel, color=st["axes.labelcolor"], fontsize=8)
        ax.set_ylabel(ylabel, color=st["axes.labelcolor"], fontsize=8)
        if title:
            ax.set_title(title, color=st["text.color"], fontsize=9)
        if named:
            ax.legend(fontsize=7, frameon=False, labelcolor=st["text.color"])
        self.fig.tight_layout(pad=0.6)
        self.draw_idle()

    def recolor(self):
        if self._last:
            self.plot(*self._last)
