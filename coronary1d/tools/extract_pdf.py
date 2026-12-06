"""Extract text from a PDF to a .txt beside it (or to --out).

The Read tool cannot open PDFs in this environment (pdftoppm is not installed), so
page text has to come through pypdf. Usage:

    python tools/extract_pdf.py "1d solver paper.pdf"
    python tools/extract_pdf.py paper.pdf --out /tmp/paper.txt
"""
import os, sys
import pypdf


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 1
    src = argv[0]
    out = None
    if "--out" in argv:
        out = argv[argv.index("--out") + 1]
    if out is None:
        out = os.path.splitext(os.path.abspath(src))[0] + ".txt"

    r = pypdf.PdfReader(src)
    meta = r.metadata or {}
    print(f"pages : {len(r.pages)}")
    for k in ("/Title", "/Author", "/Subject"):
        if meta.get(k):
            print(f"{k[1:].lower():6s}: {meta[k]}")

    parts = []
    for i, p in enumerate(r.pages):
        parts.append("\n===== PAGE %d =====\n" % (i + 1) + (p.extract_text() or ""))
    text = "\n".join(parts)
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"chars : {len(text)}")
    print(f"out   : {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
