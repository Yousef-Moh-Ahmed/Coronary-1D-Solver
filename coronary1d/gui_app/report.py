"""PDF report of a case (reportlab + matplotlib), always in a light print style.

Layout after UI png/PDF report (A4).pdf: title + title block, 1 Summary, 2 Geometry
(two figures, captions above), 3 Settings (Setting / Value / Source tables; BCs), 4
Results (FFR table, flagged rows shaded, FFR < 0.80 bold), 5 Waveforms (each its own
figure, two per row), 6 Warnings and notes, 7 Files. Added: "Page N of M" in every
footer, and table headers repeated when a table continues on the next page."""
import io
import os

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4, letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

from . import results_tools as rt
from . import solve_tools as sv
from .plots import draw_waveform
from .stl_tools import CONVERT_DEFAULTS

INK, INK2, RULE = "#1b2430", "#5a6573", "#d8dee5"
SHADE, FFR_COL = "#fbe3e0", {"ffr_green": "#4fb37a", "ffr_amber": "#e8a23a",
                             "ffr_red": "#e0533b"}
PRINT_STYLE = {"figure.facecolor": "white", "axes.facecolor": "white",
               "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
               "ytick.color": INK, "grid.color": "#e3e7ec", "text.color": INK}
PAPER = {"A4": A4, "Letter": letter}
MARGIN = 0.75 * inch


# ---------------------------------------------------------------- fonts
def _fonts():
    """(regular, bold) font names: Segoe UI when present, else matplotlib's DejaVu."""
    if "R-Regular" in pdfmetrics.getRegisteredFontNames():
        return "R-Regular", "R-Bold"
    win = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    pairs = [(os.path.join(win, "segoeui.ttf"), os.path.join(win, "seguisb.ttf"))]
    import matplotlib
    ttf = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    pairs.append((os.path.join(ttf, "DejaVuSans.ttf"), os.path.join(ttf, "DejaVuSans-Bold.ttf")))
    for reg, bold in pairs:
        if os.path.exists(reg) and os.path.exists(bold):
            pdfmetrics.registerFont(TTFont("R-Regular", reg))
            pdfmetrics.registerFont(TTFont("R-Bold", bold))
            pdfmetrics.registerFontFamily("R", normal="R-Regular", bold="R-Bold",
                                          italic="R-Regular", boldItalic="R-Bold")
            return "R-Regular", "R-Bold"
    return "Helvetica", "Helvetica-Bold"


def _styles():
    reg, bold = _fonts()
    S = lambda name, **k: ParagraphStyle(name, fontName=k.pop("font", reg),   # noqa: E731
                                         textColor=colors.HexColor(k.pop("color", INK)),
                                         alignment=TA_LEFT, **k)
    return dict(
        title=S("title", font=bold, fontSize=21, leading=26, spaceAfter=4),
        sub=S("sub", fontSize=9.8, leading=13, color=INK2, spaceAfter=12),
        h1=S("h1", font=bold, fontSize=15, leading=19, spaceBefore=20, spaceAfter=10,
             keepWithNext=1),
        h2=S("h2", font=bold, fontSize=12, leading=15, spaceBefore=12, spaceAfter=8,
             keepWithNext=1),
        body=S("body", fontSize=11.2, leading=17, spaceAfter=6),
        cell=S("cell", fontSize=9.8, leading=12.5),
        cellb=S("cellb", font=bold, fontSize=9.8, leading=12.5),
        cap=S("cap", fontSize=9, leading=12, color=INK2, spaceAfter=4),
        note=S("note", fontSize=9, leading=12, color=INK2, spaceBefore=4),
        legend=S("legend", fontSize=7.9, leading=10, color=INK2),
        fonts=(reg, bold))


# ---------------------------------------------------------------- page numbers
def _numbered_canvas(footer_left, font):
    class NumberedCanvas(rl_canvas.Canvas):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self._pages = []

        def showPage(self):
            self._pages.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            n = len(self._pages)
            for st in self._pages:
                self.__dict__.update(st)
                w, _h = self._pagesize
                self.setFont(font, 8.5)
                self.setFillColor(colors.HexColor(INK2))
                self.drawString(MARGIN, 0.45 * inch, footer_left)
                self.drawRightString(w - MARGIN, 0.45 * inch,
                                     f"Page {self._pageNumber} of {n}")
                super().showPage()
            super().save()
    return NumberedCanvas


# ---------------------------------------------------------------- tables
def _table(rows, widths, st, header=True, right=(), shade_rows=(), bold_cells=()):
    """rows: lists of strings. Header bold with a dark rule; light rules between rows;
    the header repeats on every page the table continues to."""
    data = []
    for i, r in enumerate(rows):
        line = []
        for j, v in enumerate(r):
            style = st["cellb"] if (header and i == 0) or (i, j) in bold_cells else st["cell"]
            if j in right:
                style = ParagraphStyle(style.name + "r", parent=style, alignment=2)
            line.append(Paragraph(str(v), style))
        data.append(line)
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    cmds = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 5.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("LINEBELOW", (0, 0), (-1, -1), 0.5, colors.HexColor(RULE))]
    if header:
        cmds.append(("LINEBELOW", (0, 0), (-1, 0), 1.0, colors.HexColor(INK)))
    for i in shade_rows:
        cmds.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor(SHADE)))
    t.setStyle(TableStyle(cmds))
    return t


def _img(path, w, h, crop=True):
    """An image scaled into w x h points, white margins trimmed."""
    from PIL import Image as PImage
    im = PImage.open(path).convert("RGB")
    if crop:
        a = np.asarray(im).astype(int)
        bg = a[0, 0]
        mask = np.abs(a - bg).sum(axis=2) > 30
        if mask.any():
            ys, xs = np.where(mask)
            pad = int(0.04 * max(im.size))
            im = im.crop((max(xs.min() - pad, 0), max(ys.min() - pad, 0),
                          min(xs.max() + pad, im.width), min(ys.max() + pad, im.height)))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    buf.seek(0)
    s = min(w / im.width, h / im.height)
    return Image(buf, width=im.width * s, height=im.height * s)


def _box(content, w, h):
    t = Table([[c] for c in content], colWidths=[w], rowHeights=None)
    t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(RULE)),
                           ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 6),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return t


def _wave_png(t, y, bounds, ylabel, font_family):
    fig = Figure(figsize=(3.3, 2.25), dpi=200)
    FigureCanvasAgg(fig)
    fig.set_facecolor("white")
    ax = fig.add_subplot(111)
    draw_waveform(ax, t, y, bounds, ylabel, "", PRINT_STYLE, "#1f5fa8", fontsize=7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for ln in ax.lines[1:]:
        ln.set_color("#9aa4b0")
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_family(font_family)
    ax.xaxis.label.set_family(font_family)
    ax.yaxis.label.set_family(font_family)
    fig.tight_layout(pad=0.4)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, facecolor="white")
    buf.seek(0)
    return buf


# ---------------------------------------------------------------- settings rows
def _src(default, value):
    return "Default" if value == default else "User"


def converter_rows(conv, stl):
    g = conv or {}
    d = CONVERT_DEFAULTS
    if stl:
        u = stl.get("units")
        usrc = ("Forced (user)" if stl.get("forced") else
                "Auto-detected, confirmed" if u == stl.get("auto_units") else "User")
    else:
        u, usrc = g.get("units"), "User"
    yn = lambda b: "On" if b else "Off"     # noqa: E731
    aorta = {"auto": "Auto", "yes": "Yes", "no": "No"}.get(g.get("aorta"), g.get("aorta"))
    return [["Setting", "Value", "Source"],
            ["Units", u or "–", usrc],
            ["Anatomical frame", g.get("coord_system", "–"),
             _src(d["coord_system"], g.get("coord_system"))],
            ["Fast preview", yn(g.get("fast")), _src(d["fast"], bool(g.get("fast")))],
            ["Aorta", aorta, _src(d["aorta"], g.get("aorta"))],
            ["Radius smoothing", f"{g.get('smooth_mm', 0):.1f} mm",
             _src(d["smooth_mm"], g.get("smooth_mm"))],
            ["Minimum radius", f"{g.get('min_radius_mm', 0):.2f} mm",
             _src(d["min_radius_mm"], g.get("min_radius_mm"))]]


def solver_rows(gui, solver, params, result):
    g = gui or {}
    P = params or {}
    rows = [["Setting", "Value", "Source"]]
    add = lambda *r: rows.append(list(r))     # noqa: E731
    if g.get("mode") == "B":
        add("Boundary conditions", "B · case file", "User")
        add("Case file", os.path.basename(g.get("bc_json", "")), "User")
        ed = g.get("edits") or {}
        add("Values edited by hand", f"{sum(len(v) for v in ed.values())}" if ed else "None",
            "User" if ed else "Default")
        add("State", (result or {}).get("bc_state", "–") + " (from the file)", "User")
    else:
        add("Boundary conditions", "A · computed", "Default")
        if g.get("inlet") == "csv":
            add("Inlet", f"Measured pressure CSV ({os.path.basename(g.get('csv', ''))})",
                "User")
        else:
            gi = sv.generic_inlet(g.get("hr"), g.get("bp"))
            add("Inlet", f"Generic waveform {gi['sys']:.0f}/{gi['dia']:.0f} mmHg at "
                         f"{gi['hr']:.0f} bpm",
                "Default" if not (g.get("hr") or g.get("bp")) else "User")
        add("State", "Rest" if g.get("state") == "rest" else "Hyperemia",
            _src("hyperemia", g.get("state")))
        kim = g.get("rule") == sv.RULE_KIM
        add("Outlet rule", "ANSYS rule (Kim 2010)" if kim else "Solver default",
            _src(sv.RULE_KIM, g.get("rule")))
        if kim:
            v, ch = g.get("kim_values") or {}, g.get("kim") or {}
            s = lambda k: "User" if k in ch else "Default"       # noqa: E731
            add("Cardiac output", f"{v.get('co_l_min', 0):g} L/min", s("co_l_min"))
            add("Mean arterial pressure", f"{v.get('map_pa', 0) / sv.MMHG:.1f} mmHg",
                "User" if g.get("map_user") else "From inlet waveform")
            add("Coronary fraction", f"{v.get('cor_fraction', 0):g}", s("cor_fraction"))
            add("Murray exponent", f"{v.get('murray_x', 0):g}", s("murray_x"))
            add("Outlet back-pressure L / R",
                f"{v.get('pout_left_pa', 0):g} / {v.get('pout_right_pa', 0):g} Pa",
                "User" if {"pout_left_pa", "pout_right_pa"} & set(ch) else "Default")
            add("Coronary compliance L / R",
                f"{v.get('ccor_left', 0):.3g} / {v.get('ccor_right', 0):.3g} m³/Pa",
                "User" if {"ccor_left", "ccor_right"} & set(ch) else "Default")
            add("Ra : Ra,micro : Rv", f"{v.get('ra_frac', 0):g} : {v.get('ram_frac', 0):g}"
                f" : {v.get('rv_frac', 0):g}",
                "User" if {"ra_frac", "ram_frac", "rv_frac"} & set(ch) else "Default")
            add("Ca : Cim", f"{v.get('ca_frac', 0):g} : {v.get('cim_frac', 0):g}",
                "User" if {"ca_frac", "cim_frac"} & set(ch) else "Default")
            add("Outlet radius averaged over", f"{v.get('outlet_avg_mm', 0):g} mm",
                s("outlet_avg_mm"))
            add("Pim scaling", "SimVascular (1.5 / 0.5)" if g.get("pim_scaling")
                else "Solver (1.0 / 0.30)", "User" if g.get("pim_scaling") else "Default")
            if g.get("territory_overrides"):
                add("Outlet sides set by hand", ", ".join(
                    f"{k}: {v}" for k, v in g["territory_overrides"].items()), "User")
        else:
            add("Rest flow", "From vessel calibre, split by r^2.7", "Default")
        add("Hyperemia factor", f"{g.get('h', sv.DEFAULT_H):g}" +
            (" (not applied: rest)" if g.get("state") == "rest" else ""),
            _src(sv.DEFAULT_H, g.get("h", sv.DEFAULT_H)))
        add("Outlet model", "Coronary (with Pim)" if g.get("outlet", "coronary") == "coronary"
            else "RCR (3-element)", _src("coronary", g.get("outlet", "coronary")))
    add("Blood density / viscosity",
        f"{g.get('rho', sv.DEFAULT_RHO):g} kg/m³ / {g.get('mu', sv.DEFAULT_MU) * 1e3:g} mPa·s",
        "Default" if (g.get("rho", sv.DEFAULT_RHO), g.get("mu", sv.DEFAULT_MU)) ==
        (sv.DEFAULT_RHO, sv.DEFAULT_MU) else "User")
    add("Cardiac cycles (min / max)", f"{g.get('min_cycles')} / {g.get('max_cycles')}",
        "Default" if (g.get("min_cycles"), g.get("max_cycles")) == sv.DEFAULT_CYCLES
        else "User")
    tol = P.get("tol", 2e-3)
    add("Convergence tolerance", f"{tol * 100:g} %", "Default")
    add("Measured-geometry numerics", "On (MEASURED_GEOMETRY preset)"
        if P.get("char_source") else ("Off" if P else "–"), "Default")
    add("Solver", {"native": "Native (Rust)", "python": "Python"}.get(solver, solver or "–"),
        "Default")
    return rows


# ---------------------------------------------------------------- the report
def make_report(path, ctx):
    """ctx: case (case.json dict), folder, stl, converter, tree_path, solve (gui,
    solver), result_path, outlets_path, params_path, images {stl, tree_ffr|tree}, warnings,
    prepared_by, paper ('A4'|'Letter'), waves ('all'|'last')."""
    st = _styles()
    reg, bold = st["fonts"]
    mfont = "Segoe UI" if reg == "R-Regular" and os.path.exists(
        os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "segoeui.ttf")) \
        else "DejaVu Sans"
    case = ctx["case"]
    name = case["name"]
    page = PAPER.get(ctx.get("paper", "A4"), A4)
    W = page[0] - 2 * MARGIN
    res = None
    if ctx.get("result_path") and ctx.get("tree_path") and os.path.exists(ctx["result_path"]):
        res = rt.load_result(ctx["result_path"], ctx["tree_path"])
    raw = res["raw"] if res else {}
    q = "Pd/Pa" if res and res["state"] == "rest" else "FFR"
    gui = (ctx.get("solve") or {}).get("gui") or {}
    used = {}
    if ctx.get("outlets_path") and os.path.exists(ctx["outlets_path"]):
        import json
        with open(ctx["outlets_path"]) as f:
            used = json.load(f)
    params = {}
    if ctx.get("params_path") and os.path.exists(ctx["params_path"]):
        import json
        with open(ctx["params_path"]) as f:
            params = json.load(f)
    P = []
    B = lambda x: f"<b>{x}</b>"      # noqa: E731

    # title
    P.append(Paragraph(f"1D FFR analysis report: case {_esc(name)}", st["title"]))
    P.append(Paragraph("Generated automatically on save · light print style", st["sub"]))
    tb = [["Case folder", ctx.get("folder", "")],
          ["Geometry file", os.path.basename((ctx.get("stl") or {}).get("path", "")) or "–"],
          ["Date and time", case.get("saved", "").replace("T", " ")],
          ["Software version", case.get("software", "unknown")],
          ["Prepared by", ctx.get("prepared_by") or "–"]]
    P.append(_table([[_esc(a), _esc(b)] for a, b in tb], [W * 0.34, W * 0.66], st,
                    header=False))

    # 1. summary
    P.append(Paragraph("1. Summary", st["h1"]))
    if res:
        rows = [r for r in res["rows"] if r["ffr"] is not None]
        lo = min(rows, key=lambda r: r["ffr"]) if rows else None
        low = [r["name"] for r in rows if r["low"]]
        nles = sum(r["lesions"] for r in res["rows"])
        txt = (f"Lowest {q}: {B(f'{lo['ffr']:.2f}')} in {_esc(lo['name'])}. " if lo else "")
        txt += (f"Segments with {q} below 0.80: {B(len(low))}"
                + (f" ({_esc(', '.join(low))})." if low else "."))
        txt += f" Lesions detected: {B(nles)}. "
        cyc = f" after {res['cycles']} cardiac cycles" if res["cycles"] else ""
        tol = params.get("tol", 2e-3) * 100
        txt += (f"The solution converged{cyc} (tolerance {tol:g}%)." if res["converged"]
                else f"The solution did NOT converge{cyc} (tolerance {tol:g}%).")
        P.append(Paragraph(txt, st["body"]))
        if not res["valid"]:
            P.append(Paragraph(B("The solver marked this result invalid: ")
                               + _esc("; ".join(res["problems"])), st["body"]))
        P.append(Paragraph("Boundary conditions: " + _esc(_bc_sentence(gui, raw)) + ".",
                           st["body"]))
        if res["state"] == "rest":
            P.append(Paragraph("Rest state: the values are Pd/Pa at rest, not FFR.",
                               st["body"]))
    else:
        P.append(Paragraph("This case has no solver result (not solved, or the "
                           "settings changed after the last solve).", st["body"]))

    # 2. geometry
    P.append(Paragraph("2. Geometry", st["h1"]))
    imgs = ctx.get("images") or {}
    stl = ctx.get("stl") or {}
    cw, ch = (W - 18) / 2, 175
    cap1 = "Figure 1. Imported STL surface" + (
        f" (units {stl.get('units')}, {stl.get('size_mm', 0):.0f} mm across)" if stl else "")
    tkey = "tree_ffr" if imgs.get("tree_ffr") else "tree"
    cap2 = "Figure 2. Extracted tree coloured by FFR" if tkey == "tree_ffr" else \
        "Figure 2. Extracted tree"
    cells = []
    for key in ("stl", tkey):
        p = imgs.get(key)
        content = [_img(p, cw - 14, ch - (20 if key == "tree_ffr" else 8))] if p and \
            os.path.exists(p) else [Paragraph("Image not saved.", st["note"])]
        if key == "tree_ffr":
            c = FFR_COL
            content.append(Paragraph(
                f"{q}: <font color='{c['ffr_green']}'>■</font> green ≥ 0.90 · "
                f"<font color='{c['ffr_amber']}'>■</font> amber 0.80–0.90 · "
                f"<font color='{c['ffr_red']}'>■</font> red &lt; 0.80", st["legend"]))
        cells.append(_box(content, cw, ch))
    g = Table([[Paragraph(cap1, st["cap"]), Paragraph(cap2, st["cap"])], cells],
              colWidths=[cw + 9, cw + 9], hAlign="LEFT")
    g.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 0),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 9)]))
    P.append(KeepTogether(g))

    # 3. settings
    P.append(Paragraph("3. Settings", st["h1"]))
    P.append(Paragraph("3.1 Converter", st["h2"]))
    P.append(_table(converter_rows(ctx.get("converter"), stl), [W * .34, W * .19, W * .47],
                    st))
    P.append(Paragraph("3.2 Solver", st["h2"]))
    if ctx.get("solve"):
        P.append(_table(solver_rows(gui, ctx["solve"].get("solver"), params,
                                    raw), [W * .45, W * .38, W * .17], st))
        P.append(Paragraph("Default: the GUI's default for that setting. Every solver "
                           "parameter, hidden ones included, is in settings/solver.json.",
                           st["note"]))
    else:
        P.append(Paragraph("Not solved.", st["body"]))
    P.append(Paragraph("3.3 Boundary conditions", st["h2"]))
    if res:
        inl = raw.get("inlet") or {}
        mode = ("Mode B, case file " + os.path.basename(gui.get("bc_json", ""))
                if gui.get("mode") == "B" else "Mode A, outlets computed by the solver")
        il = ("generic waveform" if gui.get("mode") != "B" and gui.get("inlet") != "csv"
              else f"measured pressure ({os.path.basename(inl.get('path') or gui.get('csv') or '') or inl.get('label', '?')})")
        P.append(Paragraph(
            f"{_esc(mode)}. Inlet: {_esc(il)}, period "
            f"{inl.get('period_s', 0):.2f} s, mean {inl.get('mean_mmhg', 0):.0f} mmHg.",
            st["body"]))
        outs = used.get("outlets") or {}
        if outs:
            rcr = not any("Ra" in o for o in outs.values())
            if rcr:
                head, keys = ["Outlet", "R1", "R2", "C"], ("R1", "R2", "C")
            else:
                head, keys = (["Outlet", "Ra", "Ra,micro", "Rv", "Ca", "Cim"],
                              ("Ra", "Ram", "Rv", "Ca", "Cim"))
            rows = [head] + [[_esc(n)] + [sv.fmt_sci(o.get(k)) for k in keys]
                             for n, o in outs.items()]
            n = len(keys)
            P.append(_table(rows, [W * .25] + [W * .75 / n] * n, st,
                            right=tuple(range(1, n + 1))))
            where = "bc/case_bc.json" if "bc/case_bc.json" in case.get("files", {}) else \
                "bc/outlets_used.json"
            P.append(Paragraph(f"Resistances in Pa·s/m³, compliances in m³/Pa: the values "
                               f"the solver used, all {len(outs)} outlets (also in "
                               f"{where}).", st["note"]))
    else:
        P.append(Paragraph("Not solved.", st["body"]))

    # 4. results
    P.append(Paragraph("4. Results", st["h1"]))
    if res:
        rows = [["Segment", q, "Length [mm]", "r min [mm]", "DR [%]", "Lesions"]]
        shade, boldc = [], []
        for i, r in enumerate(res["rows"], start=1):
            c = rt.fmt_row(r)
            rows.append([_esc(c[0]), c[1], c[2], c[3], c[4], c[5]])
            if r["flagged"]:
                shade.append(i)
            if r["low"]:
                boldc.append((i, 1))
        P.append(_table(rows, [W * .22, W * .13, W * .18, W * .17, W * .14, W * .16], st,
                        right=(1, 2, 3, 4, 5), shade_rows=shade, bold_cells=boldc))
        P.append(Paragraph(
            f"Shaded rows: {q} below 0.80 (bold) or a detected lesion. {q}: cycle-mean "
            "pressure at the segment's distal end over the inlet mean, last beat. "
            "Lesion: a narrowing the solver models as a pressure-drop element (deepest "
            "point at least 10 % below the healthy reference radius). DR = diameter "
            "reduction at the lesion's narrowest point relative to the reference diameter, "
            "the largest in the segment; – = no lesion.", st["note"]))
    else:
        P.append(Paragraph("Not solved.", st["body"]))

    # 5. waveforms (heading and sentence kept with the first row of figures)
    head5 = [Paragraph("5. Waveforms", st["h1"])]
    w = res["waves"] if res else {"items": []}
    if w["items"]:
        last = ctx.get("waves") == "last" or not w["all_beats"]
        head5.append(Paragraph(
            ("The last, converged beat is shown. " if last else
             "All computed cardiac cycles are shown. Dashed lines mark beat boundaries; ")
            + f"{q} is taken from the last, converged beat.", st["body"]))
        figs, k = [], 3
        for it in w["items"]:
            t, y, bounds = rt.series(w, it, last)
            ylab = "Pressure [mmHg]" if it["kind"] == "pressure" else "Flow [mL/s]"
            buf = _wave_png(t, y, bounds, ylab, mfont)
            figs.append((f"Figure {k}. {_caption(it)}", Image(buf, width=cw, height=cw * 2.25 / 3.3)))
            k += 1
        for i in range(0, len(figs), 2):
            pair = figs[i:i + 2] + [("", "")] * (2 - len(figs[i:i + 2]))
            t = Table([[Paragraph(_esc(a[0]), st["cap"]) for a in pair],
                       [a[1] for a in pair]], colWidths=[cw + 9, cw + 9], hAlign="LEFT")
            t.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0),
                                   ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                                   ("BOTTOMPADDING", (0, 1), (-1, 1), 12),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP")]))
            P.append(KeepTogether(head5 + [t]) if i == 0 else KeepTogether(t))
    else:
        P.extend(head5)
        P.append(Paragraph("No waveforms in this case.", st["body"]))

    # 6. warnings
    P.append(Paragraph("6. Warnings and notes", st["h1"]))
    wr = ctx.get("warnings") or []
    if wr:
        P.append(_table([["Time", "Message"]] + [[e[0], _esc(e[2])] for e in wr],
                        [W * .2, W * .8], st))
    else:
        P.append(Paragraph("No warnings or errors were logged.", st["body"]))
    if case.get("bc_note"):
        P.append(Paragraph("Note: " + _esc(case["bc_note"]), st["note"]))

    # 7. files
    P.append(Paragraph("7. Files in this case folder", st["h1"]))
    groups = {}
    for rel in case.get("files", {}):
        top = rel.split("/")[0] + ("/" if "/" in rel else "")
        groups.setdefault(top, []).append(rel.split("/")[-1])
    order = ["case.json", "geometry/", "settings/", "bc/", "results/", "report/", "log.txt"]
    rows = [["File", "Contents"]]
    for gname in order:
        if gname in groups:
            names = groups[gname]
            extra = "" if gname.endswith((".json", ".txt")) else \
                f"<br/><font color='{INK2}' size='8.5'>{_esc(' · '.join(sorted(names)))}</font>"
            from .case_io import DESCRIBE
            rows.append([gname, _esc(DESCRIBE.get(gname, "")) + extra])
    P.append(_table(rows, [W * .34, W * .66], st))

    doc = SimpleDocTemplate(path, pagesize=page, leftMargin=MARGIN, rightMargin=MARGIN,
                            topMargin=MARGIN, bottomMargin=MARGIN,
                            title=f"1D FFR analysis report: case {name}",
                            author=ctx.get("prepared_by") or "")
    doc.build(P, canvasmaker=_numbered_canvas(f"1D FFR analysis report · case {name}", reg))
    return path


def _caption(it):
    n = it["key"].split(":", 1)[1] if ":" in it["key"] else None
    return {"pa": "Inlet pressure"}.get(it["key"]) or (
        f"Inlet flow ({n})" if it["key"].startswith("qin:") else
        f"{n} outlet pressure" if it["key"].startswith("pout:") else f"{n} outlet flow")


def _bc_sentence(gui, raw):
    if gui.get("mode") == "B":
        s = f"case file {os.path.basename(gui.get('bc_json', ''))}"
        if gui.get("edits"):
            s += " with values edited by hand"
        return s + f", state {raw.get('bc_state', '?')}"
    if gui.get("inlet") == "csv":
        inl = f"measured inlet pressure ({os.path.basename(gui.get('csv', ''))})"
    else:
        gi = sv.generic_inlet(gui.get("hr"), gui.get("bp"))
        inl = (f"{'generic ' if not (gui.get('hr') or gui.get('bp')) else ''}inlet "
               f"waveform ({gi['sys']:.0f}/{gi['dia']:.0f} mmHg at {gi['hr']:.0f} bpm)")
    rule = "the ANSYS rule" if gui.get("rule") == sv.RULE_KIM else "the solver default rule"
    st = "at rest" if gui.get("state") == "rest" else "hyperemic"
    return f"{inl}; outlets computed with {rule}, {st}"


def _esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
