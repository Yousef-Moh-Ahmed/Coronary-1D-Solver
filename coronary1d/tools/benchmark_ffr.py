#!/usr/bin/env python3
"""1D FFR against INVASIVE FFR: the Carson et al. 2019 benchmark, through the app's path.

Data: Carson J.M. et al., "Non-invasive coronary CT angiography-derived fractional flow
reserve: a benchmark study comparing the diagnostic performance of four different
computational methodologies", Int J Numer Meth Biomed Eng 2019 (PMC6851543); files at
https://doi.org/10.6084/m9.figshare.8047742.v2 (one zip, ~941 MB; the figshare record
states no licence -- keep it local, cite the paper). 10 patients, 14 lesions with
invasive FFR, surface meshes in CT (DICOM LPS) coordinates, and HR / BP.

What it does, per patient, exactly as the app does it:
  1. tools/preprocess_stl.py <Patient k>/polydataSurface.stl --units mm --coord-system LPS
  2. coronary1d_rs/solve_native.py <tree> --flow-from-calibre --hr HR --bp SYS/DIA
  3. reads the 1D FFR at the measured site and compares with the invasive value and the
     paper's four methods (M1, M3, M4 reduced-order; M2 3D) on the same sites.

SITE RULE. The paper gives the measurement sites only as physicians' sketches
(Clinical_Data/Annotations). Rule used: the distal end of the named vessel (LAD sites:
the deepest LAD_* vessel; 'LAD prox': LAD_prox; LCx: deepest LCx_*; RCA: deepest RCA_*;
the diagonal: D1). The labeler can swap the LAD with a long diagonal, so every site also
reports the range over all leaves under that trunk. A result the app refuses (validity
guard) is listed and excluded from the statistics, as the app would show no number.

    python tools/benchmark_ffr.py --data "../ffr_benchmark/data/1D Meshes" --work /tmp/bench
    python tools/benchmark_ffr.py --data ... --work ... --score-only     # re-score
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# patient: (HR bpm, "SYS/DIA" mmHg)  -- Table 1 of the paper (P9: cuff pressure)
PATIENT = {1: (67, "174/76"), 2: (80, "104/65"), 3: (72, "187/83"), 4: (88, "130/66"),
           5: (73, "138/74"), 6: (48, "142/70"), 7: (48, "140/73"), 8: (85, "133/86"),
           9: (75, "111/76"), 10: (58, "130/60")}
# (patient, lesion, site, invasive FFR, published (M1, M2, M3, M4))  -- Table 5
SITES = [(1, 1, "LAD", .89, (.75, .70, .71, .56)), (2, 2, "LAD", .86, (.93, .75, .89, .53)),
         (3, 3, "RCA", .88, (.81, .95, .85, .23)), (4, 4, "LAD", .82, (.85, .59, .84, .26)),
         (5, 5, "LAD", .82, (.85, .77, .71, .59)),
         (6, 6, "LAD_prox", .90, (.96, .97, .97, .85)),
         (6, 7, "LAD", .82, (.86, .91, .90, .39)), (6, 8, "DIAG", .81, (.75, .78, .59, .37)),
         (7, 9, "LAD", .75, (.86, .91, .92, .63)), (7, 10, "LCx", .84, (.78, .97, .68, .53)),
         (8, 11, "LAD", .88, (.95, .96, .88, .72)),
         (8, 12, "LCx", .89, (.92, 1.00, .9878, .79)),
         (9, 13, "LAD", .83, (.89, .95, .89, .60)), (10, 14, "LAD", .72, (.80, .68, .87, .60))]
METHODS = ("M1 1D", "M2 3D", "M3 1D", "M4 1D")


def run(cmd, log):
    with open(log, "w") as fh:
        return subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode


FLOW_ARGS = {"calibre": ["--flow-from-calibre"], "co": ["--flow-from-co"]}


def extract_and_solve(data, work, k, force=False, rule="calibre", params=()):
    tree = os.path.join(work, f"P{k}.json")
    res = os.path.join(work, f"P{k}_ffr.json")
    if force or not os.path.exists(tree):
        stl = os.path.join(data, f"Patient{k}", "polydataSurface.stl")
        rc = run([sys.executable, os.path.join("tools", "preprocess_stl.py"), stl,
                  "--units", "mm", "--coord-system", "LPS", "--out-dir", work,
                  "--stem", f"P{k}"], os.path.join(work, f"P{k}_extract.log"))
        if rc:
            return f"extraction failed ({rc})"
    hr, bp = PATIENT[k]
    rc = run([sys.executable, os.path.join(os.path.dirname(ROOT), "coronary1d_rs",
                                           "solve_native.py"), tree,
              *FLOW_ARGS[rule], *[f"--param={p}" for p in params], "--hr", str(hr), "--bp", bp, "--out-json", res],
             os.path.join(work, f"P{k}_solve.log"))
    return None if rc in (0, 3) else f"solve failed ({rc})"    # 3 = refused, scored


def _depth(par, n):
    k = 0
    while par.get(n):
        n, k = par[n], k + 1
    return k


def _leaves(items, root):
    kids = {}
    for v in items:
        kids.setdefault(v.get("parent"), []).append(v["name"])
    out, todo = [], [root]
    while todo:
        n = todo.pop()
        if n in kids:
            todo += kids[n]
        else:
            out.append(n)
    return out


def site_value(items, ffr, site):
    """(vessel, FFR at its distal end, (min, max) over the trunk's leaves)."""
    names = [v["name"] for v in items]
    par = {v["name"]: v.get("parent") for v in items}
    prefix = {"LAD": "LAD", "LAD_prox": "LAD_prox", "LCx": "LCx", "RCA": "RCA",
              "DIAG": "D1"}[site]
    cand = [n for n in names if n == prefix or n.startswith(prefix + "_")]
    if site == "LAD":
        cand = [n for n in cand if n != "LAD_prox"] or cand
    if not cand:
        return None, float("nan"), (float("nan"), float("nan"))
    prim = max(cand, key=lambda n: _depth(par, n))
    top = min(cand, key=lambda n: _depth(par, n)) if site != "LAD" else \
        ("LAD_prox" if "LAD_prox" in names else min(cand, key=lambda n: _depth(par, n)))
    alt = [prim] if site == "LAD_prox" else _leaves(items, top)
    vals = [ffr[n] for n in alt + [prim] if n in ffr]
    return prim, ffr[prim], (min(vals), max(vals))


def score(work):
    rows = []
    for p, les, site, inv, pub in SITES:
        f = os.path.join(work, f"P{p}_ffr.json")
        if not os.path.exists(f):
            print(f"P{p} lesion {les}: no result in {work} (not run)")
            continue
        R = json.load(open(f))
        items = json.load(open(os.path.join(work, f"P{p}.json")))["vessels"]
        prim, v, rng = site_value(items, R["ffr_distal"], site)
        rows.append(dict(p=p, les=les, site=site, inv=inv, vessel=prim, ffr=v, rng=rng,
                         valid=R.get("valid", True), problems=R.get("problems", []),
                         pub=pub))
    print(f"{'pt':>2} {'les':>3} {'site':9s} {'inv':>5} {'vessel':10s} {'1D':>6} "
          f"{'leaf range':>12}   " + "  ".join(m[:2] for m in METHODS))
    for r in rows:
        print(f"{r['p']:2d} {r['les']:3d} {r['site']:9s} {r['inv']:5.2f} {r['vessel']:10s} "
              f"{r['ffr']:6.3f} {r['rng'][0]:5.3f}-{r['rng'][1]:5.3f}   "
              + "  ".join(f"{x:.2f}" for x in r["pub"])
              + ("" if r["valid"] else "   REFUSED: " + "; ".join(r["problems"])))
    ok = [r for r in rows if r["valid"]]
    inv = np.array([r["inv"] for r in ok])
    one = np.array([r["ffr"] for r in ok])
    pos = inv <= 0.80
    out = dict(n_valid=len(ok), n=len(rows), mean_diff=float(np.mean(one - inv)),
               mad=float(np.mean(np.abs(one - inv))),
               correct_side=int(np.sum((one <= .8) == pos)), n_positive=int(pos.sum()),
               true_positive=int(np.sum((one <= .8) & pos)))
    print(f"\nscored {len(ok)}/{len(rows)} sites ({len(rows) - len(ok)} refused by the "
          f"validity guard); invasive FFR <= 0.80 at {out['n_positive']} of them")
    print(f"this 1D : mean diff {out['mean_diff']:+.3f}  MAD {out['mad']:.3f}  correct side "
          f"of 0.80 {out['correct_side']}/{len(ok)}  (positives found "
          f"{out['true_positive']}/{out['n_positive']})")
    for k, m in enumerate(METHODS):
        pm = np.array([r["pub"][k] for r in ok])
        print(f"{m:8s}: mean diff {np.mean(pm - inv):+.3f}  MAD {np.mean(np.abs(pm - inv)):.3f}"
              f"  correct side {np.sum((pm <= .8) == pos)}/{len(ok)}  (positives found "
              f"{np.sum((pm <= .8) & pos)}/{out['n_positive']})")
    json.dump(dict(summary=out, rows=rows), open(os.path.join(work, "benchmark.json"), "w"),
              indent=1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help='the zip\'s "1D Meshes" folder')
    ap.add_argument("--work", required=True, help="output folder (trees, results)")
    ap.add_argument("--patients", type=int, nargs="*", default=sorted(PATIENT))
    ap.add_argument("--re-extract", action="store_true",
                    help="extract again even if the tree is there")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--flow-rule", choices=sorted(FLOW_ARGS), default="calibre",
                    help="calibre (the app's default) or co (cardiac output, Blanco 2018)")
    ap.add_argument("--param", action="append", default=[], metavar="NAME=VALUE",
                    help="Params override passed to solve_native.py (experiments)")
    ap.add_argument("--trees-from", metavar="DIR",
                    help="reuse extracted P<k>.json trees from this folder (no extraction)")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    if not a.score_only:
        for k in a.patients:
            if a.trees_from:
                import shutil
                shutil.copy(os.path.join(a.trees_from, f"P{k}.json"),
                            os.path.join(a.work, f"P{k}.json"))
            err = extract_and_solve(os.path.abspath(a.data), os.path.abspath(a.work), k,
                                    a.re_extract, a.flow_rule, a.param)
            print(f"P{k}: {err or 'ok'}", flush=True)
    score(a.work)


if __name__ == "__main__":
    main()
