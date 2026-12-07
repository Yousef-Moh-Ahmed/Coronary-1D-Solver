"""Download coronary models from the Vascular Model Repository.  PLAN.md Step 3.

No login required: https://www.vascularmodel.com/svprojects/<NAME>.zip

Model names encode anatomy and disease, e.g. 0250_H_CORO_CAD = human coronary, coronary
artery disease. 87 coronary models exist (22 CAD, 24 healthy, 27 Kawasaki, 14 saphenous
vein graft disease). Sizes range from ~0.5 MB (geometry only) to ~350 MB (with images).

    python tools/fetch_vmr.py --list-coronary
    python tools/fetch_vmr.py 0250_H_CORO_CAD --out vmr/
    python tools/fetch_vmr.py --smallest-cad 3 --out vmr/
    python tools/fetch_vmr.py 0171_H_CORO_KD --results 3D_FSI_HYPER_VTP,3D_FSI_REST_VTP

Each result goes to vmr/<MODEL>_<SIM>/ (rest and hyperemia used to share
<MODEL>_results/, so whichever came second was silently never extracted). Downloads
stream to a .part file and are renamed only when complete, so an interrupted download
is never mistaken for a finished one; result zips are deleted after extraction unless
--keep-zip.
"""
import argparse
import csv
import io
import os
import sys
import urllib.request
import urllib.error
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


def _fetch(url, path, timeout=60, retries=20, log=print):
    """Stream url to path via path.part (archives run to 6 GB: never in memory).

    Resumes: an existing .part is continued with an HTTP Range request, and a stalled
    connection (no bytes for `timeout` s -- seen on this server with several parallel
    downloads, where a socket sat at 0 B/s indefinitely) is dropped and resumed, up to
    `retries` times. The result is renamed only once its size equals the server's total,
    so a .part file is never mistaken for a finished archive."""
    import shutil
    import time
    part = path + ".part"
    total = None
    for attempt in range(retries + 1):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if total is not None and have >= total:
            break
        hdr = dict(UA)
        if have:
            hdr["Range"] = f"bytes={have}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr),
                                        timeout=timeout) as r:
                if have and r.status == 206:
                    cr = r.headers.get("Content-Range", "")       # bytes a-b/total
                    total = int(cr.rsplit("/", 1)[1]) if "/" in cr else None
                    mode = "ab"
                else:                                             # full body from 0
                    cl = r.headers.get("Content-Length")
                    total = int(cl) if cl else None
                    mode, have = "wb", 0
                with open(part, mode) as f:
                    shutil.copyfileobj(r, f, 1 << 22)
        except urllib.error.HTTPError as e:
            if e.code == 416 and have:                            # already complete
                total = have
                break
            raise
        except (OSError, TimeoutError) as e:                      # stall / reset: resume
            if attempt == retries:
                raise
            log(f"  connection lost at {os.path.getsize(part) / 1e6:.0f} MB "
                f"({type(e).__name__}); resuming")
            time.sleep(min(5 * (attempt + 1), 30))
            continue
        if total is None or os.path.getsize(part) >= total:
            break
    size = os.path.getsize(part)
    if total is not None and size != total:
        raise IOError(f"{url}: got {size} of {total} bytes")
    os.replace(part, path)


def result_dir(out_dir, model, sim):
    return os.path.join(out_dir, f"{model}_{sim}")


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
        _fetch(url, zpath)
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
    ap.add_argument("--keep-zip", action="store_true",
                    help="keep result archives after extracting them")
    ap.add_argument("--no-project", action="store_true",
                    help="results only, skip the project archive")
    ap.add_argument("--results", metavar="SIM[,SIM]",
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
        if not a.no_project:
            download(n, a.out)
        for sim in (a.results.split(",") if a.results else []):
            fn = f"{n}_{sim}.zip"
            url = DL_RESULTS.format(model=n, name=fn)
            dest = result_dir(a.out, n, sim)
            zpath = os.path.join(a.out, fn)
            if os.path.isdir(dest) and not os.path.exists(dest + ".incomplete"):
                print(f"  {sim}: already extracted -> {dest}")
                continue
            if not os.path.exists(zpath):
                print(f"  downloading {url}")
                try:
                    _fetch(url, zpath)
                except Exception as e:
                    print(f"  results unavailable: {type(e).__name__} {e}")
                    continue
            print(f"  {fn}  {os.path.getsize(zpath) / 1e6:.1f} MB")
            open(dest + ".incomplete", "w").close()
            with zipfile.ZipFile(zpath) as z:
                z.extractall(dest)
            os.remove(dest + ".incomplete")
            if not a.keep_zip:
                os.remove(zpath)
            got = [os.path.relpath(os.path.join(dp, f), dest)
                   for dp, _, fns in os.walk(dest) for f in fns]
            print(f"  extracted -> {dest}  ({len(got)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
