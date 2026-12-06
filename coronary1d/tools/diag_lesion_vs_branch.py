"""Do the false lesions sit at BIFURCATIONS?

A coronary lumen legitimately steps down where a side branch leaves: the parent carries
less flow afterwards, so Murray's law says it must be narrower. An extracted vessel is a
path through several such junctions, and the detector fits ONE smooth envelope across all
of them -- so every step reads as disease.

If detected lesions cluster near junctions, that premise is the bug and the reference must
be fitted piecewise between branch points. If they sit mid-segment, something else is wrong.

Junction positions come from where a CHILD vessel's centerline meets the parent, which is
geometry the extraction already recorded (`_centerline_mm`).

    python tools/diag_lesion_vs_branch.py [tree.json]
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from coronary1d import Params, load_tree


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        ROOT, "trees", "_v_svCoronaryNormal.json")
    par = Params(flow_exponent=2.7)
    V = load_tree(path, par)
    raw = {v["name"]: v for v in json.load(open(path))["vessels"]}
    cl = {n: np.asarray(v["_centerline_mm"], float)
          for n, v in raw.items() if v.get("_centerline_mm")}

    # where does each child leave its parent, as arclength along the parent (mm)?
    junc = {n: [] for n in raw}
    for n, v in raw.items():
        p = v.get("parent")
        if not p or p not in cl or n not in cl:
            continue
        d = np.linalg.norm(cl[p] - cl[n][0], axis=1)
        i = int(np.argmin(d))
        s = np.concatenate([[0.0], np.cumsum(
            np.linalg.norm(np.diff(cl[p], axis=0), axis=1))])
        junc[p].append(float(s[i]))

    print(f"{os.path.basename(path)}\n")
    print(f"{'vessel':20s} {'DR%':>5s} {'x mm':>7s} {'L mm':>7s} "
          f"{'nearest junction':>17s} {'dist mm':>8s}")
    rows = []
    for name, v in V.items():
        if not v.stenoses:
            continue
        L = raw[name]["length_cm"] * 10.0
        js = junc.get(name, [])
        for st in v.stenoses:
            xs = st.xs * 1e3
            if js:
                k = int(np.argmin([abs(xs - j) for j in js]))
                dist = abs(xs - js[k]); near = f"{js[k]:.1f}"
            else:
                dist = float("nan"); near = "—"
            rows.append((name, st.dr * 100, xs, L, dist, len(js)))
            print(f"{name:20s} {st.dr*100:5.1f} {xs:7.2f} {L:7.2f} {near:>17s} "
                  f"{dist:8.2f}" + ("  <-- at a branch" if dist == dist and dist < 5 else ""))

    d = np.array([r[4] for r in rows], float)
    has = np.isfinite(d)
    print(f"\n{len(rows)} lesions; {has.sum()} on vessels that have a child branch")
    if has.sum():
        print(f"  distance to nearest branch point: median {np.median(d[has]):.2f} mm, "
              f"within 5 mm: {(d[has] < 5).sum()}/{has.sum()}")
    nb = [r for r in rows if not np.isfinite(r[4])]
    print(f"  {len(nb)} lesions are on TERMINAL vessels (no child to explain a step)")

    # control: how far apart would random positions be?
    rng = np.random.default_rng(0)
    ctrl = []
    for name, _dr, _xs, L, _d, nj in rows:
        if nj:
            js = junc[name]
            x = rng.uniform(0, L, 200)
            ctrl.append(np.median([min(abs(xi - j) for j in js) for xi in x]))
    if ctrl:
        print(f"  random-position control: median {np.median(ctrl):.2f} mm")
        print("  (lesions much closer than the control => they track branch points)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
