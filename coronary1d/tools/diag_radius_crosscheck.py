"""Is the measured radius oscillation REAL anatomy or a slicing artefact?

The emitted profile comes from perpendicular slice AREA, which depends on the centerline
tangent -- and a voxel skeleton's tangent is noisy. An independent check is the inscribed
radius: the distance from the centerline point to the nearest surface, which uses no
tangent and no sectioning at all.

  both oscillate together  -> the lumen really does vary; the lesions may be real
  only the slice oscillates -> tangent/section artefact, and the fix is upstream of the
                               detector

    python tools/diag_radius_crosscheck.py [stl] [units] [tree.json]
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main():
    stl = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "svCoronaryNormal.stl")
    units = sys.argv[2] if len(sys.argv) > 2 else "cm"
    tree = sys.argv[3] if len(sys.argv) > 3 else os.path.join(
        ROOT, "trees", "_v_svCoronaryNormal.json")

    import trimesh
    to_mm = {"mm": 1.0, "cm": 10.0, "m": 1000.0}[units]
    mesh = trimesh.load(stl, process=True, force="mesh")
    mesh.apply_scale(to_mm)
    pq = trimesh.proximity.ProximityQuery(mesh)

    vs = {v["name"]: v for v in json.load(open(tree))["vessels"]}
    print(f"{os.path.basename(stl)} vs {os.path.basename(tree)}\n")
    print(f"{'vessel':20s} {'n':>4s} {'slice cv':>9s} {'inscr cv':>9s} "
          f"{'corr':>6s} {'slice/inscr':>12s}")
    rows = []
    for name, v in vs.items():
        cl = np.asarray(v.get("_centerline_mm", []), float)
        if cl.size == 0:
            continue
        r_slice = np.asarray(v["radius_profile_cm"], float) * 10.0
        n = min(len(cl), len(r_slice))
        cl, r_slice = cl[:n], r_slice[:n]
        r_ins = np.abs(pq.signed_distance(cl))        # inscribed radius, mm
        ok = np.isfinite(r_ins) & (r_ins > 1e-6)
        if ok.sum() < 10:
            continue
        a, b = r_slice[ok], r_ins[ok]
        # detrend both, so we compare the WOBBLE rather than the taper
        s = np.linspace(0, 1, ok.sum())
        da = a - np.polyval(np.polyfit(s, a, 2), s)
        db = b - np.polyval(np.polyfit(s, b, 2), s)
        cv_a, cv_b = da.std() / a.mean(), db.std() / b.mean()
        corr = float(np.corrcoef(da, db)[0, 1]) if da.std() > 0 and db.std() > 0 else 0.0
        rows.append((cv_a, cv_b, corr, (a / np.maximum(b, 1e-9)).mean()))
        print(f"{name:20s} {ok.sum():4d} {cv_a:9.3f} {cv_b:9.3f} {corr:6.2f} "
              f"{rows[-1][3]:12.3f}")

    A = np.array(rows)
    print(f"\nover {len(A)} vessels, after removing the smooth taper from each:")
    print(f"  slice-area wobble      cv {A[:,0].mean():.3f}")
    print(f"  inscribed-radius wobble cv {A[:,1].mean():.3f}")
    print(f"  correlation of the two  {A[:,2].mean():+.2f}")
    print(f"  slice/inscribed ratio   {A[:,3].mean():.3f}")
    print("\nreading:")
    print("  high correlation  -> the lumen genuinely varies; detector input is sound")
    print("  low correlation   -> the slice wobble is an artefact the detector then")
    print("                       reports as disease")
    return 0


if __name__ == "__main__":
    sys.exit(main())
