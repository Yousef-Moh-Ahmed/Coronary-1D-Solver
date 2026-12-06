"""Download coronary models from the Vascular Model Repository.  PLAN.md Step 3.

No login required: https://www.vascularmodel.com/svprojects/<NAME>.zip

Model names encode anatomy and disease, e.g. 0250_H_CORO_CAD = human coronary, coronary
artery disease. 87 coronary models exist (22 CAD, 24 healthy, 27 Kawasaki, 14 saphenous
vein graft disease). Sizes range from ~0.5 MB (geometry only) to ~350 MB (with images).

    python tools/fetch_vmr.py --list-coronary
    python tools/fetch_vmr.py 0250_H_CORO_CAD --out vmr/
    python tools/fetch_vmr.py --smallest-cad 3 --out vmr/
"""
import argparse
import csv
import io
import os
import sys
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX = "https://raw.githubusercontent.com/SimVascular/vascularmodel/main/dataset/"
DL = "https://www.vascularmodel.com/svprojects/{}.zip"
# 3D reference solutions -- the oracle Step 3 and Step 7 need. Note the nested path:
# svresults/<MODEL>/<MODEL>_<SIM>.zip, which differs from the flat svprojects layout.
# Most are 0.5-6 GB; a few are tractable (0069_H_CORO_KD hyperemic surface is 55 MB).
DL_RESULTS = "https://www.vascularmodel.com/svresults/{model}/{name}"
UA = {"User-Agent": "Mozilla/5.0"}


def _get(url, timeout=120):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def index():
    proj = list(csv.DictReader(io.StringIO(
        _get(INDEX + "dataset-svprojects.csv").decode("utf-8", "replace"))))
    sizes = {}
    for row in csv.DictReader(io.StringIO(
            _get(INDEX + "file_sizes.csv").decode("utf-8", "replace"))):
        if row.get("Name"):
            sizes[row["Name"].strip()] = int(row["Size"])
    for p in proj:
        p["_zip_bytes"] = sizes.get(f"svprojects/{p['Name']}.zip")
    return proj


def coronary(proj):
    return [p for p in proj if "CORO" in (p.get("Name") or "")]


def download(name, out_dir, extract=True):
    os.makedirs(out_dir, exist_ok=True)
    zpath = os.path.join(out_dir, f"{name}.zip")
    if not os.path.exists(zpath):
        url = DL.format(name)
        print(f"  downloading {url}")
        data = _get(url, timeout=900)
        with open(zpath, "wb") as f:
            f.write(data)
    print(f"  {name}.zip  {os.path.getsize(zpath) / 1e6:.1f} MB")
    if not extract:
        return zpath
    dest = os.path.join(out_dir, name)
    if not os.path.isdir(dest):
        with zipfile.ZipFile(zpath) as z:
            z.extractall(dest)
    # report the geometry files, which is what the pipeline consumes
    geo = []
    for dp, _, fns in os.walk(dest):
        for fn in fns:
            if fn.lower().endswith((".stl", ".vtp", ".vtu")):
                full = os.path.join(dp, fn)
                geo.append((os.path.relpath(full, dest), os.path.getsize(full)))
    geo.sort(key=lambda t: -t[1])
    print(f"  extracted -> {dest}   ({len(geo)} geometry file(s))")
    for rel, sz in geo[:8]:
        print(f"      {rel}  ({sz / 1e3:.0f} kB)")
    return dest


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*")
    ap.add_argument("--out", default=os.path.join(ROOT, "vmr"))
    ap.add_argument("--list-coronary", action="store_true")
    ap.add_argument("--smallest-cad", type=int, metavar="N",
                    help="fetch the N smallest coronary-artery-disease models")
    ap.add_argument("--results", metavar="SIM",
                    help="also fetch a 3D reference result, e.g. 3D_FSI_HYPER_VTP. "
                         "This is the oracle PLAN.md Steps 3 and 7 need. Hyperemic "
                         "surface results are what FFR compares against; sizes run "
                         "32 MB to 6 GB, so check before pulling")
    a = ap.parse_args()

    proj = index()
    cor = coronary(proj)

    if a.list_coronary:
        print(f"{len(cor)} coronary models")
        print(f"{'name':22s} {'MB':>7s}  {'sex':6s} {'age':>5s}  disease")
        for p in sorted(cor, key=lambda p: (p["_zip_bytes"] or 1 << 60)):
            print(f"{p['Name']:22s} {(p['_zip_bytes'] or 0) / 1e6:7.1f}  "
                  f"{(p.get('Sex') or '-')[:6]:6s} {(p.get('Age') or '-')[:5]:>5s}  "
                  f"{(p.get('Disease') or '')[:40]}")
        return 0

    names = list(a.names)
    if a.smallest_cad:
        cad = [p for p in cor if p["Name"].endswith("_CAD") and p["_zip_bytes"]]
        cad.sort(key=lambda p: p["_zip_bytes"])
        names += [p["Name"] for p in cad[:a.smallest_cad]]
    if not names:
        ap.error("give model name(s), --smallest-cad N, or --list-coronary")

    for n in names:
        print(f"\n{n}")
        download(n, a.out)
        if a.results:
            fn = f"{n}_{a.results}.zip"
            url = DL_RESULTS.format(model=n, name=fn)
            dest = os.path.join(a.out, f"{n}_results")
            zpath = os.path.join(a.out, fn)
            if not os.path.exists(zpath):
                print(f"  downloading {url}")
                try:
                    with open(zpath, "wb") as f:
                        f.write(_get(url, timeout=1800))
                except Exception as e:
                    print(f"  results unavailable: {type(e).__name__} {e}")
                    continue
            print(f"  {fn}  {os.path.getsize(zpath) / 1e6:.1f} MB")
            if not os.path.isdir(dest):
                with zipfile.ZipFile(zpath) as z:
                    z.extractall(dest)
            got = [os.path.relpath(os.path.join(dp, f), dest)
                   for dp, _, fns in os.walk(dest) for f in fns]
            print(f"  extracted -> {dest}  ({len(got)} files)")
            for g in sorted(got)[:6]:
                print(f"      {g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
