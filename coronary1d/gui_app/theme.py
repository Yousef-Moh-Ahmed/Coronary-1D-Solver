"""One theme definition per mode. Every colour the GUI uses comes from here: widgets get
it through the generated Qt stylesheet, the 3D view and the plots through Theme.color().
User overrides (Appearance dialog) are stored per mode in the app settings file and
applied on top of these defaults. The PDF report never uses these: it has its own fixed
print style (report.py)."""
from PySide6.QtGui import QColor, QFontDatabase

# Colours the Appearance dialog exposes, in this order, with their labels.
EDITABLE = [
    ("window_bg", "Window background"),
    ("panel_bg", "Panel background"),
    ("text", "Text"),
    ("text2", "Secondary text"),
    ("border", "Panel border"),
    ("accent", "Accent (tabs, primary buttons, progress)"),
    ("view_bg", "3D view background"),
    ("view_text", "3D view text"),
    ("tree", "Tree colour"),
    ("stl", "STL surface colour"),
    ("selection", "Selection highlight"),
    ("ffr_green", "FFR >= 0.90"),
    ("ffr_amber", "FFR 0.80-0.90"),
    ("ffr_red", "FFR < 0.80"),
]

BRIGHT = dict(
    window_bg="#eef1f4", panel_bg="#ffffff", border="#d8dee5",
    text="#1b2430", text2="#5a6573", accent="#1f5fa8", accent_text="#ffffff",
    button_bg="#ffffff", button_hover="#f2f5f8", input_bg="#ffffff",
    view_bg="#1c2430", view_text="#c5cfdb", view_button_bg="#ffffff",
    view_button_text="#1b2430",
    tree="#8fb8e6", selection="#ffd166", stl="#6c7a8a",
    ffr_green="#4fb37a", ffr_amber="#e8a23a", ffr_red="#e0533b",
    row_selected="#dce9f7", row_flagged="#fdecea", flag_text="#b3321d",
    row_convert_selected="#fff4d6", row_edited="#fdf1dc", row_line="#e6eaef",
    ok_bg="#e8f5ee", ok_text="#1d6b45", warn_bg="#fdf1dc", warn_text="#7a4a06",
    info_bg="#eaf2fb", info_text="#174a85", err_bg="#fdecea", err_text="#b3321d",
    note_bg="#f1f3f5", track="#e3e7ec",
    log_warn="#9a5a00", log_error="#c62828",
    plot_bg="#ffffff", plot_grid="#e6eaef", plot_line="#1f5fa8", plot_axis="#5a6573",
)

DARK = dict(
    window_bg="#11161c", panel_bg="#1a2129", border="#2b3440",
    text="#e4e9ef", text2="#9aa6b4", accent="#4a8fdb", accent_text="#ffffff",
    button_bg="#222a34", button_hover="#2a3440", input_bg="#141a21",
    view_bg="#0d1218", view_text="#c5cfdb", view_button_bg="#2a3440",
    view_button_text="#e4e9ef",
    tree="#8fb8e6", selection="#ffd166", stl="#7d8a99",
    ffr_green="#5cc48a", ffr_amber="#f0b04f", ffr_red="#ef6a52",
    row_selected="#22395a", row_flagged="#3b2224", flag_text="#ff8a75",
    row_convert_selected="#3d3520", row_edited="#3d3018", row_line="#27303b",
    ok_bg="#163525", ok_text="#86d9a8", warn_bg="#3a2c12", warn_text="#f2c46d",
    info_bg="#16304d", info_text="#9cc8f4", err_bg="#3b2224", err_text="#ff8a75",
    note_bg="#222a34", track="#2b3440",
    log_warn="#f0b04f", log_error="#ff6b5b",
    plot_bg="#1a2129", plot_grid="#2b3440", plot_line="#6aa8ec", plot_axis="#9aa6b4",
)

DEFAULTS = {"bright": BRIGHT, "dark": DARK}


def _pick(*families):
    have = set(QFontDatabase.families())
    for f in families:
        if f in have:
            return f
    return families[-1]


class Theme:
    def __init__(self, mode="bright", overrides=None):
        self.mode = mode if mode in DEFAULTS else "bright"
        self.overrides = {m: dict((overrides or {}).get(m, {})) for m in DEFAULTS}
        self.ui_font = _pick("Inter", "Segoe UI Variable Text", "Segoe UI", "Arial")
        self.mono_font = _pick("JetBrains Mono", "Cascadia Mono", "Consolas", "Courier New")

    @property
    def c(self):
        d = dict(DEFAULTS[self.mode])
        d.update({k: v for k, v in self.overrides[self.mode].items()
                  if k in d and QColor(v).isValid()})
        return d

    def color(self, key):
        return self.c[key]

    def rgb(self, key):
        q = QColor(self.c[key])
        return (q.redF(), q.greenF(), q.blueF())

    def ffr_color(self, v):
        if v is None:
            return self.c["stl"]
        return self.c["ffr_green"] if v >= 0.90 else (
            self.c["ffr_amber"] if v >= 0.80 else self.c["ffr_red"])

    # ------------------------------------------------------------ stylesheet
    def qss(self):
        c = self.c
        return f"""
* {{ font-family: "{self.ui_font}"; font-size: 13px; color: {c['text']}; }}
QMainWindow, QWidget#root {{ background: {c['window_bg']}; }}
QFrame#card {{ background: {c['panel_bg']}; border: 1px solid {c['border']};
               border-radius: 10px; }}
QFrame#card QLabel, QFrame#card QCheckBox {{ background: transparent; }}
QLabel#panelTitle {{ color: {c['text2']}; font-size: 12px; letter-spacing: 1px; }}
QLabel#caseCaption {{ color: {c['text2']}; font-size: 11px; }}
QLabel#caseName {{ font-size: 16px; font-weight: 600; }}
QLabel#muted, QLabel#fileName {{ color: {c['text2']}; }}
QLabel#sectionLabel {{ color: {c['text2']}; }}
QLabel#infoBox, QFrame#card QLabel#infoBox {{ background: {c['info_bg']}; color: {c['info_text']}; border-radius: 6px;
                 padding: 7px 9px; }}
QLabel#noteBox, QFrame#card QLabel#noteBox {{ background: {c['note_bg']}; color: {c['text']}; border-radius: 6px;
                 padding: 7px 9px; }}
QLabel#warnBox, QFrame#card QLabel#warnBox {{ background: {c['warn_bg']}; color: {c['warn_text']}; border-radius: 6px;
                 padding: 7px 9px; }}
QLabel#badgeOk, QFrame#card QLabel#badgeOk {{ background: {c['ok_bg']}; color: {c['ok_text']}; border-radius: 5px;
                 padding: 3px 8px; }}
QLabel#badgeWarn, QFrame#card QLabel#badgeWarn {{ background: {c['warn_bg']}; color: {c['warn_text']}; border-radius: 5px;
                   padding: 3px 8px; }}
QLabel#badgeInfo, QFrame#card QLabel#badgeInfo {{ background: {c['info_bg']}; color: {c['info_text']}; border-radius: 5px;
                   padding: 3px 8px; }}
QLabel#badgeErr, QFrame#card QLabel#badgeErr {{ background: {c['err_bg']}; color: {c['err_text']}; border-radius: 5px;
                  padding: 3px 8px; }}
QPushButton {{ background: {c['button_bg']}; border: 1px solid {c['border']};
              border-radius: 6px; padding: 6px 14px; }}
QPushButton:hover {{ background: {c['button_hover']}; }}
QPushButton:disabled {{ color: {c['text2']}; }}
QPushButton#primary, QPushButton#tabActive {{ background: {c['accent']};
              color: {c['accent_text']}; border: 1px solid {c['accent']}; font-weight: 600; }}
QPushButton#primary:disabled {{ background: {c['track']}; border-color: {c['track']};
              color: {c['text2']}; }}
QPushButton#tab {{ padding: 6px 13px; }}
QPushButton#tab:disabled {{ color: {c['text2']}; background: {c['window_bg']}; }}
QPushButton#small {{ padding: 2px 8px; font-size: 12px; }}
QPushButton#segOn {{ background: {c['accent']}; color: {c['accent_text']};
              border: 1px solid {c['accent']}; padding: 4px 10px; font-weight: 600; }}
QPushButton#segOff {{ padding: 4px 10px; }}
QPushButton#viewBtn {{ background: {c['view_button_bg']}; color: {c['view_button_text']};
              border: none; border-radius: 5px; padding: 3px 9px; font-size: 12px; }}
QAbstractButton#rail {{ background: {c['panel_bg']}; border: 1px solid {c['border']};
              border-radius: 8px; }}
QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox {{ background: {c['input_bg']};
              border: 1px solid {c['border']}; border-radius: 6px; padding: 5px 9px; }}
QComboBox QAbstractItemView {{ background: {c['panel_bg']}; selection-background-color:
              {c['row_selected']}; selection-color: {c['text']}; }}
QCheckBox::indicator {{ width: 14px; height: 14px; }}
QTableWidget, QTableView {{ background: {c['panel_bg']}; border: none;
              gridline-color: {c['row_line']}; selection-background-color: {c['row_selected']};
              selection-color: {c['text']}; }}
QTableWidget {{ outline: 0; }}
QTableWidget::item {{ padding: 3px 4px; border: none; }}
QTableWidget::item:selected {{ background: {c['row_selected']}; color: {c['text']}; }}
QTableWidget#segTable::item:selected {{ background: {c['row_convert_selected']}; }}
QPushButton#link {{ background: transparent; border: none; color: {c['accent']};
              padding: 0px; text-align: left; }}
QPushButton#link:hover {{ text-decoration: underline; }}
QPushButton#disclosure {{ background: transparent; border: none; color: {c['text2']};
              padding: 2px 0px; text-align: left; }}
QHeaderView::section {{ background: {c['panel_bg']}; color: {c['text2']}; border: none;
              border-bottom: 1px solid {c['row_line']}; padding: 6px 6px; }}
QPlainTextEdit#log {{ background: {c['panel_bg']}; border: none;
              font-family: "{self.mono_font}"; font-size: 14px; }}
QProgressBar {{ background: {c['track']}; border: none; border-radius: 3px; height: 7px; }}
QProgressBar::chunk {{ background: {c['accent']}; border-radius: 3px; }}
QSplitter::handle {{ background: {c['window_bg']}; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QToolTip {{ background: {c['panel_bg']}; color: {c['text']}; border: 1px solid {c['border']}; }}
QDialog {{ background: {c['window_bg']}; }}
"""

    def mpl_style(self):
        """matplotlib rc values for embedded plots (the PDF uses its own)."""
        c = self.c
        return {"figure.facecolor": c["plot_bg"], "axes.facecolor": c["plot_bg"],
                "axes.edgecolor": c["plot_axis"], "axes.labelcolor": c["text"],
                "xtick.color": c["plot_axis"], "ytick.color": c["plot_axis"],
                "grid.color": c["plot_grid"], "text.color": c["text"],
                "font.family": "sans-serif",
                "font.sans-serif": [self.ui_font, "Segoe UI", "DejaVu Sans"]}
