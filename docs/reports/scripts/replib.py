"""Shared PDF building blocks for the three validation reports (reportlab + matplotlib)."""
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "pylib"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,  # noqa: E402
                                SimpleDocTemplate, Spacer, Table, TableStyle)

W = A4[0] - 3.6 * cm            # usable width

_ss = getSampleStyleSheet()
ST = dict(
    title=ParagraphStyle("t", parent=_ss["Title"], fontSize=19, leading=23, spaceAfter=6),
    sub=ParagraphStyle("s", parent=_ss["Normal"], fontSize=10.5, leading=14,
                       textColor=colors.HexColor("#444444"), alignment=TA_CENTER),
    h1=ParagraphStyle("h1", parent=_ss["Heading1"], fontSize=15, leading=19, spaceBefore=8,
                      spaceAfter=6, textColor=colors.HexColor("#1a3c6e")),
    h2=ParagraphStyle("h2", parent=_ss["Heading2"], fontSize=12.5, leading=16, spaceBefore=8,
                      spaceAfter=4, textColor=colors.HexColor("#1a3c6e")),
    h3=ParagraphStyle("h3", parent=_ss["Heading3"], fontSize=11, leading=14, spaceBefore=6,
                      spaceAfter=3),
    body=ParagraphStyle("b", parent=_ss["Normal"], fontSize=9.6, leading=13.2, spaceAfter=5),
    small=ParagraphStyle("sm", parent=_ss["Normal"], fontSize=8.2, leading=10.5,
                         textColor=colors.HexColor("#333333"), spaceAfter=4),
    cell=ParagraphStyle("c", parent=_ss["Normal"], fontSize=7.8, leading=9.4),
    cellb=ParagraphStyle("cb", parent=_ss["Normal"], fontSize=7.8, leading=9.4,
                         fontName="Helvetica-Bold"),
    box=ParagraphStyle("box", parent=_ss["Normal"], fontSize=9.6, leading=13.2,
                       backColor=colors.HexColor("#eef3fa"), borderColor=colors.HexColor("#9db3d6"),
                       borderWidth=0.6, borderPadding=6, spaceBefore=4, spaceAfter=10),
    warn=ParagraphStyle("warn", parent=_ss["Normal"], fontSize=9.6, leading=13.2,
                        backColor=colors.HexColor("#fdf3e6"), borderColor=colors.HexColor("#e0a458"),
                        borderWidth=0.6, borderPadding=6, spaceBefore=4, spaceAfter=10),
)


def P(text, style="body"):
    return Paragraph(text, ST[style])


def bullets(items, style="body"):
    return [Paragraph("&bull;&nbsp; " + t, ST[style]) for t in items]


def table(rows, col_w=None, header_rows=1, zebra=True, font=7.8, highlight=None):
    """rows: list of lists of str/float; first row(s) = header. highlight: {row: hexcolour}."""
    data = []
    for i, r in enumerate(rows):
        st = ST["cellb"] if i < header_rows else ST["cell"]
        data.append([c if not isinstance(c, str) else Paragraph(c, st) for c in r])
    t = Table(data, colWidths=col_w, repeatRows=header_rows, hAlign="LEFT")
    sty = [("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#b8b8b8")),
           ("BACKGROUND", (0, 0), (-1, header_rows - 1), colors.HexColor("#dfe7f3")),
           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
           ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
           ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    if zebra:
        for i in range(header_rows, len(rows)):
            if (i - header_rows) % 2:
                sty.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f6f8fb")))
    for i, c in (highlight or {}).items():
        sty.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor(c)))
    t.setStyle(TableStyle(sty))
    return t


_DUMP = [0]


def fig_image(fig, width=W, dpi=150):
    if os.environ.get("FIGDUMP"):                 # also save PNGs for inspection
        _DUMP[0] += 1
        fig.savefig(os.path.join(os.environ["FIGDUMP"], f"fig{_DUMP[0]:02d}.png"), dpi=70,
                    bbox_inches="tight")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(buf).getSize()
    buf.seek(0)
    return Image(buf, width=width, height=width * ih / iw)


def caption(text):
    return Paragraph("<i>" + text + "</i>", ST["small"])


def f3(x, nd=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{x:.{nd}f}"


def build(path, story, title):
    def _page(c, d):
        c.saveState()
        c.setFont("Helvetica", 7.5)
        c.setFillColor(colors.HexColor("#777777"))
        c.drawString(1.8 * cm, 1.1 * cm, title)
        c.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"page {d.page}")
        c.restoreState()
    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.6 * cm, bottomMargin=1.7 * cm, title=title,
                            author="coronary1d validation")
    doc.build(story, onFirstPage=_page, onLaterPages=_page)


def scatter_ratio(ax, r3, r1, title, color="C0", label=None, lim=None):
    r3, r1 = np.asarray(r3), np.asarray(r1)
    lo = lim[0] if lim else min(0.5, float(np.nanmin(np.r_[r3, r1])) - 0.03)
    hi = lim[1] if lim else 1.05
    ax.fill_between([lo, 0.8], lo, 0.8, color="#f3d6d6", alpha=0.5, lw=0)
    ax.fill_between([0.8, hi], 0.8, hi, color="#d8efd8", alpha=0.5, lw=0)
    ax.plot([lo, hi], [lo, hi], "k:", lw=0.8)
    ax.axhline(0.8, color="#999999", lw=0.6)
    ax.axvline(0.8, color="#999999", lw=0.6)
    ax.scatter(r3, r1, s=16, color=color, label=label, zorder=3, edgecolor="white", lw=0.4)
    ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="3D", ylabel="1D", title=title)
    ax.set_aspect("equal")


__all__ = ["P", "bullets", "table", "fig_image", "caption", "f3", "build", "scatter_ratio",
           "plt", "np", "W", "cm", "Spacer", "PageBreak", "KeepTogether", "ST"]
