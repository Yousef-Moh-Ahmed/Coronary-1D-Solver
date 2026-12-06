"""Compare extracted 1D FFR against a VMR 3D reference pressure field.  PLAN.md Step 3.

The VMR hyperemic result archives contain `average_result.vtp` -- a CYCLE-AVERAGED
surface field, which is exactly what FFR is defined on, so no time integration is needed.

Method: for each extracted vessel, take its distal centerline point, gather the 3D surface
points within a few radii, and average their pressure. FFR_3D = p_distal / p_ostium, with
the ostium taken as the point of highest pressure (no significant drop upstream of it).
Pressure units cancel in the ratio; an additive offset would not, so the script reports the
raw pressure range for a sanity check.

    python tools/compare_3d.py --result vmr/0171_H_CORO_KD_results \
        --extracted trees/vmr0171.json --units cm
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def load_reference(result_dir):
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    avg = glob.glob(os.path.join(result_dir, "**", "average_result.vtp"), recursive=True)
    if not avg:
        cands = sorted(glob.glob(os.path.join(result_dir, "**", "*.vtp"), recursive=True))
        if not cands:
            raise SystemExit(f"no .vtp under {result_dir}")
        avg = [cands[len(cands) // 2]]
        print(f"  no average_result.vtp; using mid-cycle {os.path.basename(avg[0])}")
    rd = vtk.vtkXMLPolyDataReader()
    rd.SetFileName(avg[0])
    rd.Update()
    poly = rd.GetOutput()
    pts = vtk_to_numpy(poly.GetPoints().GetData())
    # the cycle-averaged file names its field differently from the time-resolved ones,
    # and helpfully ships a pre-converted mmHg copy
    pd = poly.GetPointData()
    names = [pd.GetArrayName(i) for i in range(pd.GetNumberOfArrays())]
    for want in ("pressure_avg_mmHg", "pressure_avg", "pressure"):
        if want in names:
            return pts, vtk_to_numpy(pd.GetArray(want)), os.path.basename(avg[0]), want
    raise SystemExit(f"no pressure array in the reference; found {names}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--result", required=True)
    ap.add_argument("--extracted", required=True)
    ap.add_argument("--units", choices=["mm", "cm", "m"], required=True,
                    help="units of the VTP coordinates")
    ap.add_argument("--radii", type=float, default=2.5,
                    help="sample 3D points within this many local radii of the centerline")
    ap.add_argument("--solved", help="FFR json from solve_extracted.py --out-json; "
                                     "turns this into the 1D-vs-3D error distribution")
    a = ap.parse_args()

    pts, pres, src, field = load_reference(a.result)
    to_mm = {"mm": 1.0, "cm": 10.0, "m": 1000.0}[a.units]
    pts_mm = pts * to_mm
    print(f"reference {src}: {len(pts)} surface points, field '{field}'")
    print(f"  extent   {np.round(pts_mm.max(0) - pts_mm.min(0), 1)} mm")
    print(f"  pressure {pres.min():.4g} .. {pres.max():.4g} "
          f"(ratio max/min = {pres.max() / max(pres.min(), 1e-9):.3f})")

    vessels = json.load(open(a.extracted))["vessels"]
    have_cl = [v for v in vessels if v.get("_centerline_mm")]
    if not have_cl:
        raise SystemExit("extracted tree has no _centerline_mm; re-run stl_to_tree.py")

    # ostium = highest-pressure surface point; nothing upstream of it should be lower
    p_ost = float(np.percentile(pres, 99.5))
    print(f"  ostial pressure (99.5th pct) = {p_ost:.4g}\n")

    from scipy.spatial import cKDTree
    tree = cKDTree(pts_mm)

    print(f"{'vessel':22s} {'r mm':>6s} {'n3D':>5s} {'p_3D':>10s} {'FFR_3D':>8s}")
    rows = []
    for v in have_cl:
        cl = np.asarray(v["_centerline_mm"])
        r_mm = float(np.asarray(v["radius_profile_cm"])[-1] * 10.0)
        probe = cl[-1]
        idx = tree.query_ball_point(probe, a.radii * max(r_mm, 0.3))
        if len(idx) < 5:
            print(f"{v['name']:22s} {r_mm:6.3f} {len(idx):5d}   (too few 3D points)")
            continue
        p3 = float(np.mean(pres[idx]))
        rows.append((v["name"], p3 / p_ost))
        print(f"{v['name']:22s} {r_mm:6.3f} {len(idx):5d} {p3:10.4g} {p3 / p_ost:8.4f}")

    if rows:
        f = np.array([r[1] for r in rows])
        print(f"\nFFR_3D range {f.min():.4f} .. {f.max():.4f}  "
              f"({(f <= 0.8).sum()}/{len(f)} at or below 0.80)")
        if f.max() > 1.02:
            print("  ! FFR_3D above 1 -- the ostium estimate or a pressure offset is wrong")

    if a.solved and rows:
        solved = json.load(open(a.solved))["ffr_distal"]
        pairs = [(n, f3, solved[n]) for n, f3 in rows if n in solved]
        if not pairs:
            print("\n  no vessel names in common with the solved FFR")
            return 0
        print(f"\n{'=' * 64}\n1D vs 3D  ({len(pairs)} vessels)\n{'=' * 64}")
        print(f"{'vessel':30s} {'FFR_3D':>8s} {'FFR_1D':>8s} {'diff':>8s}")
        d = []
        for n, f3, f1 in sorted(pairs, key=lambda p: p[1]):
            d.append(f1 - f3)
            flag = "  <<<" if abs(f1 - f3) > 0.10 else ""
            print(f"{n[-30:]:30s} {f3:8.4f} {f1:8.4f} {f1 - f3:+8.4f}{flag}")
        d = np.array(d)
        f3 = np.array([p[1] for p in pairs])
        f1 = np.array([p[2] for p in pairs])
        print(f"\nmean error {d.mean():+.4f}   mean |error| {np.abs(d).mean():.4f}   "
              f"max |error| {np.abs(d).max():.4f}   rms {np.sqrt((d ** 2).mean()):.4f}")
        if len(d) > 2:
            print(f"correlation {np.corrcoef(f3, f1)[0, 1]:.4f}")
        # the number that actually matters clinically
        agree = ((f3 <= 0.8) == (f1 <= 0.8)).sum()
        print(f"agreement on the 0.80 call: {agree}/{len(d)} vessels "
              f"({agree / len(d) * 100:.0f}%)")


if __name__ == "__main__":
    sys.exit(main())
