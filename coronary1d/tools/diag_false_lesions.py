"""Where do the false lesions on a HEALTHY mesh come from?

svCoronaryNormal.stl is a healthy model, so EVERY lesion the pipeline reports is wrong by
construction -- 22 of them, up to DR 51%, dragging FFR to 0.81 where the truth is ~1.0.
That makes it the ideal test case: any fix has an unambiguous score.

This prints, per detected lesion: where it sits along the vessel, the measured radius
there, the fitted reference there, and the distance to the nearest vessel END. A lesion
hugging an end is a reference-fit artefact (the fit is extrapolated into the junction
region that perpendicular slicing cannot measure); one in mid-vessel is something else.

    python tools/diag_false_lesions.py [tree.json]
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

    print(f"{os.path.basename(path)}: {len(V)} vessels\n")
    print(f"{'vessel':22s} {'DR%':>5s} {'r_min':>6s} {'x/L':>6s} {'ref@x':>6s} "
          f"{'meas@x':>7s} {'d_end mm':>9s} {'measured?':>10s}")
    n = 0
    near_end = 0
    for name, v in V.items():
        if not v.stenoses:
            continue
        item = raw[name]
        r = np.asarray(item["radius_profile_cm"], float) * 10.0
        ref = np.asarray(item.get("reference_radius_profile_cm",
                                  item["radius_profile_cm"]), float) * 10.0
        L = item["length_cm"] * 10.0
        x = np.linspace(0, L, len(r))
        for st in v.stenoses:
            n += 1
            xs = st.xs * 1e3                      # m -> mm
            i = int(np.clip(np.searchsorted(x, xs), 0, len(r) - 1))
            d_end = min(xs, L - xs)
            if d_end < 0.15 * L:
                near_end += 1
            print(f"{name:22s} {st.dr * 100:5.1f} {st.r_min * 1e3:6.3f} "
                  f"{xs / L:6.2f} {ref[i]:6.3f} {r[i]:7.3f} {d_end:9.2f}"
                  f"{'  <-- near end' if d_end < 0.15 * L else ''}")

    print(f"\n{n} lesion(s) on a HEALTHY model — all of them false by construction")
    print(f"  {near_end}/{n} sit within 15% of a vessel end")
    print("\nreference vs measured, per vessel (how far the fit sits above the lumen):")
    print(f"{'vessel':22s} {'ref/meas p50':>13s} {'ref/meas max':>13s} {'slope':>8s}")
    for name, v in V.items():
        item = raw[name]
        r = np.asarray(item["radius_profile_cm"], float) * 10.0
        ref = np.asarray(item.get("reference_radius_profile_cm",
                                  item["radius_profile_cm"]), float) * 10.0
        ratio = ref / np.maximum(r, 1e-9)
        flat = "FLAT" if ref.max() - ref.min() < 1e-6 else ""
        print(f"{name:22s} {np.median(ratio):13.3f} {ratio.max():13.3f} "
              f"{(ref[-1] - ref[0]) / max(len(ref) - 1, 1) * 1e3:8.3f} {flat}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
