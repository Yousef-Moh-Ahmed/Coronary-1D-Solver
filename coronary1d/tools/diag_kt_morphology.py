"""Which lesion SHAPE features would a calibrated Kt need?  PLAN.md Step 7 (scoped).

Kt cannot be calibrated here: that needs 3D references on stenotic coronaries under
hyperemia, and the VMR holds none (every hyperemic coronary result is Kawasaki disease,
i.e. aneurysms rather than stenoses). What is still worth knowing is which shape features
FFR actually responds to -- that is what a future oracle would have to resolve, and it
tells you whether a shape-dependent Kt is worth the effort at all.

Method: give Kt a per-lesion multiplier that is linear in one normalised shape feature,
sweep that feature's coefficient, and measure dFFR. Features available from the radius
profile alone (eccentricity is NOT -- it needs the 3D lumen):

  L/D    lesion length over reference diameter
  asym   (exit ramp - entrance ramp) / (exit + entrance); Young & Tsai found an abrupt
         exit dissipates more than a gradual one, so sign matters
  DR     diameter reduction (already inside Kt via the area ratio; included as a control)

    python tools/diag_kt_morphology.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from coronary1d import Params, load_tree, run_case, summarize

TREES = ["tree_44", "tree_5", "tree_9"]
Q_TOTAL = 6.05e-6


def features(st):
    """Normalised shape features of one lesion."""
    D = 2.0 * st.r_ref
    length = max(st.x1 - st.x0, 1e-9)
    entrance = max(st.xs - st.x0, 1e-9)
    exit_ = max(st.x1 - st.xs, 1e-9)
    return {"L/D": length / D,
            "asym": (exit_ - entrance) / (exit_ + entrance),
            "DR": st.dr}


def describe():
    print("lesion morphology in the example trees:")
    print(f"{'tree':9s} {'vessel':12s} {'DR%':>5s} {'L/D':>6s} {'asym':>7s} "
          f"{'L mm':>6s} {'ent mm':>7s} {'exit mm':>8s}")
    rows = []
    for t in TREES:
        par = Params(flow_exponent=2.7)
        V = load_tree(os.path.join(ROOT, "examples", f"{t}.json"), par)
        for n, v in V.items():
            for st in v.stenoses:
                f = features(st)
                rows.append(f)
                print(f"{t:9s} {n:12s} {st.dr * 100:5.0f} {f['L/D']:6.2f} "
                      f"{f['asym']:+7.3f} {(st.x1 - st.x0) * 1e3:6.2f} "
                      f"{(st.xs - st.x0) * 1e3:7.2f} {(st.x1 - st.xs) * 1e3:8.2f}")
    for k in ("L/D", "asym", "DR"):
        vals = np.array([r[k] for r in rows])
        print(f"  {k:5s} range {vals.min():+.3f} .. {vals.max():+.3f}  "
              f"mean {vals.mean():+.3f}")
    return rows


def sweep(feature, coeffs):
    """Kt multiplier = 1 + coef*(feature - centre); report dFFR on lesion vessels."""
    out = {}
    base = None
    for coef in coeffs:
        def kt_fun(st, _c=coef, _f=feature):
            f = features(st)
            centre = {"L/D": 2.0, "asym": 0.0, "DR": 0.5}[_f]
            return max(1.0 + _c * (f[_f] - centre), 0.05)

        ffr = {}
        for t in TREES:
            par = Params(flow_exponent=2.7, kt_fun=(None if coef == 0 else kt_fun))
            V = load_tree(os.path.join(ROOT, "examples", f"{t}.json"), par)
            case = run_case(V, par, q_total=Q_TOTAL, do_rest=False, verbose=False)
            S = summarize(case, par, V)
            for n, d in S["vessels"].items():
                if d["stenoses"]:
                    ffr[f"{t}/{n}"] = d["ffr_distal"]
        if base is None:
            base = ffr
        out[coef] = ffr
    return base, out


def main():
    rows = describe()

    print("\nFFR sensitivity to a shape-dependent Kt")
    print("  Kt_mult = 1 + coef*(feature - centre); coef=0 reproduces the constant")
    for feature, coeffs in (("L/D", [0.0, 0.2, 0.5]), ("asym", [0.0, 0.5, 1.0])):
        print(f"\n--- feature {feature} ---")
        base, out = sweep(feature, coeffs)
        keys = sorted(base)
        hdr = "  ".join(f"c={c:g}" for c in coeffs)
        print(f"{'lesion vessel':22s} {hdr}      max |dFFR|")
        worst = 0.0
        for k in keys:
            vals = [out[c][k] for c in coeffs]
            d = max(abs(v - vals[0]) for v in vals)
            worst = max(worst, d)
            print(f"{k:22s} " + "  ".join(f"{v:.4f}" for v in vals) + f"      {d:.4f}")
        print(f"{'':22s} {'':{len(hdr)}s}      worst {worst:.4f}")
        print(f"  context: numerical floor 0.008; Kt 1.0<->2.0 spans 0.072 FFR")


if __name__ == "__main__":
    sys.exit(main())
