"""Embedded matplotlib plots in the theme's colours. Every axis is numbered and
labelled with its quantity and unit."""
import numpy as np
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


def draw_waveform(ax, t, y, bounds, ylabel, title, style, line_color, fontsize=8):
    """One waveform on its own axes: x ticks at the beat boundaries (thinned past 12
    beats), dashed vertical lines there, evenly spaced numbered y ticks, light
    horizontal gridlines. `style`: the matplotlib colours (Theme.mpl_style() in the GUI,
    a print-light dict in the report)."""
    from matplotlib.ticker import MaxNLocator
    ax.set_facecolor(style["axes.facecolor"])
    for sp in ax.spines.values():
        sp.set_color(style["axes.edgecolor"])
    ax.plot(t, y, color=line_color, linewidth=1.3)
    for b in bounds:
        ax.axvline(b, color=style["axes.edgecolor"], linewidth=0.8, linestyle="--",
                   alpha=0.8)
    if len(bounds) > 1:
        step = max(1, int(np.ceil((len(bounds) - 1) / 12)))
        ticks = list(bounds[::step])
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{v:.3g}" for v in ticks])
        ax.set_xlim(bounds[0], bounds[-1])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.grid(True, axis="y", color=style["grid.color"], linewidth=0.6)
    ax.tick_params(colors=style["xtick.color"], labelsize=fontsize)
    ax.set_xlabel("Time [s]", color=style["axes.labelcolor"], fontsize=fontsize)
    ax.set_ylabel(ylabel, color=style["axes.labelcolor"], fontsize=fontsize)
    ax.set_title(title, color=style["text.color"], fontsize=fontsize + 1)


class WavePlot(FigureCanvasQTAgg):
    """The Results tab's Waveforms view (fills the centre in place of the 3D view)."""
    def __init__(self, theme, parent=None):
        self.theme = theme
        self.fig = Figure(figsize=(6, 4), dpi=100)
        super().__init__(self.fig)
        self.setParent(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._last = None

    def show_wave(self, t, y, bounds, ylabel, title):
        self._last = (t, y, bounds, ylabel, title)
        st = self.theme.mpl_style()
        self.fig.clear()
        self.fig.set_facecolor(st["figure.facecolor"])
        ax = self.fig.add_subplot(111)
        draw_waveform(ax, t, y, bounds, ylabel, title, st, self.theme.c["accent"], 9)
        self.fig.tight_layout(pad=0.8)
        self.draw_idle()

    def clear_plot(self, text=""):
        self._last = None
        st = self.theme.mpl_style()
        self.fig.clear()
        self.fig.set_facecolor(st["figure.facecolor"])
        if text:
            self.fig.text(0.5, 0.5, text, ha="center", va="center",
                          color=st["text.color"])
        self.draw_idle()

    def recolor(self):
        if self._last:
            self.show_wave(*self._last)
        else:
            self.clear_plot()
