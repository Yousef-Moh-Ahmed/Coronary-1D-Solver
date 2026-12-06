"""Solve a tree extracted from a real surface mesh, with the settings that geometry needs.

    python tools/solve_extracted.py trees/vmr0250.json

Differences from run_ffr.py, both required for measured (as opposed to analytic) geometry:
  * taper_grad_len = 2e-3   -- robust dr/dx; see Params
  * q_total scaled to the number of terminals, so per-terminal flow stays physiological
    rather than inheriting a whole-heart value on a partial tree
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from coronary1d import Params, load_tree, run_case, summarize

Q_PER_TERMINAL = 0.55e-6      # m^3/s at rest; typical resting flow per coronary terminal


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tree")
    ap.add_argument("--flow-exponent", type=float, default=2.7)
    ap.add_argument("--q-per-terminal", type=float, default=Q_PER_TERMINAL * 1e6,
                    help="resting mL/s per terminal (default 0.55)")
    ap.add_argument("--taper-grad-len-mm", type=float, default=2.0)
    ap.add_argument("--out-json", help="write per-vessel FFR here, for compare_3d.py")
    ap.add_argument("--vmr-bcs", metavar="PROJECT",
                    help="VMR project whose boundary conditions to adopt. Each terminal "
                         "is matched to the nearest coronary cap and given that outlet's "
                         "steady flow Q = (Pa - Pv)/Rtot. Without this the comparison "
                         "against a 3D reference measures the BC mismatch, not geometry")
    ap.add_argument("--bc-units", default="cm", choices=["mm", "cm", "m"])
    ap.add_argument("--bc-condition", default="hyperemic", choices=["hyperemic", "rest"],
                    help="what condition the project's BC resistances represent")
    a = ap.parse_args()

    items = json.load(open(a.tree))["vessels"]
    leaves = [v["name"] for v in items
              if not any(w.get("parent") == v["name"] for w in items)]
    roots = [v["name"] for v in items if v.get("parent") is None]
    qt = a.q_per_terminal * 1e-6 * len(leaves)
    print(f"{os.path.basename(a.tree)}: {len(items)} vessels, {len(roots)} root(s), "
          f"{len(leaves)} terminal(s)")
    print(f"q_total = {qt * 1e6:.2f} mL/s at rest "
          f"({a.q_per_terminal:.2f} mL/s per terminal)\n")

    par = Params(flow_exponent=a.flow_exponent,
                 taper_grad_len=a.taper_grad_len_mm * 1e-3)

    if a.vmr_bcs:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from vmr_bcs import load as load_bcs
        bc = load_bcs(a.vmr_bcs, a.bc_units)
        cor = {n: d for n, d in bc["outlets"].items()
               if d["kind"] == "CORONARY" and d.get("centroid_mm") is not None}
        if not cor:
            raise SystemExit("no coronary outlets with centroids in that project")
        pa = 90.0 * 133.322                      # Pa, mean aortic
        pv = par.p_venous_mmhg * 133.322
        tf, used = {}, {}
        for v in items:
            if any(w.get("parent") == v["name"] for w in items):
                continue                         # not a terminal
            cl = v.get("_centerline_mm")
            if not cl:
                raise SystemExit(f"{v['name']} has no _centerline_mm; re-run stl_to_tree")
            # Match on whichever END is nearest a cap. The ostium heuristic ("widest free
            # end") can orient a branch backwards once the aorta has been masked away --
            # measured: root1's outlet cap sat at cl[0], so matching cl[-1] alone put it
            # 22.6 mm from its true cap instead of 0.5 mm.
            ends = [np.asarray(cl[-1]), np.asarray(cl[0])]
            name, d, dist = min(
                ((n, dd, float(np.linalg.norm(dd["centroid_mm"] - e)))
                 for n, dd in cor.items() for e in ends),
                key=lambda t: t[2])
            q = (pa - pv) / d["Rtot_SI"]
            # cort.dat holds the resistance for the condition that simulation was run
            # at. For a *_HYPER result that is the dilated resistance, so the implied
            # flow is already hyperemic -- 5.33 mL/s total here, far above a resting
            # coronary flow. Params.terminal_flows wants RESTING flow, which the solver
            # then divides by hyperemia_factor; passing the hyperemic value straight in
            # inflated flow ~4x and drove every FFR to 0.36-0.53.
            if a.bc_condition == "hyperemic":
                q *= par.hyperemia_factor
            tf[v["name"]] = q
            used[v["name"]] = (name, dist, q)
        par.terminal_flows = tf
        qt = sum(tf.values())
        print("adopting VMR coronary outlet conditions:")
        for vn, (cn, dist, q) in used.items():
            flag = "  <-- far, check mapping" if dist > 5.0 else ""
            print(f"  {vn:16s} -> {cn:12s} ({dist:5.2f} mm away)  "
                  f"Q_rest {q * 1e6:6.3f} mL/s{flag}")
        print(f"  total {qt * 1e6:.3f} mL/s\n")

    V = load_tree(a.tree, par)
    nles = sum(len(v.stenoses) for v in V.values())
    print(f"detected {nles} lumped lesion(s)")
    case = run_case(V, par, q_total=qt, do_rest=False, verbose=True)
    S = summarize(case, par, V)

    print(f"\nmean Pa {S['pa_mean_mmhg']:.1f} mmHg   cycles {S['cycles']}   "
          f"converged {S['hyperemia_converged']}   "
          f"ringing {S['numerical_noise']['max_mmhg']:.3f} mmHg "
          f"@ {S['numerical_noise']['vessel']}")
    print(f"\n{'vessel':20s} {'FFR':>8s} {'FFR_min':>8s} {'q mL/s':>8s} {'les':>4s}  lesions")
    for n, d in S["vessels"].items():
        les = "; ".join(f"DR{s['diameter_reduction'] * 100:.0f}% dP{s['pressure_drop_mmhg']:.1f}"
                        for s in d["stenoses"])
        flag = "  <-- FFR<=0.80" if d["ffr_distal"] <= 0.8 else ""
        print(f"{n:20s} {d['ffr_distal']:8.4f} {d['ffr_min']:8.4f} "
              f"{d['mean_flow_ml_s']:8.3f} {len(d['stenoses']):4d}  {les}{flag}")

    ffrs = np.array([d["ffr_distal"] for d in S["vessels"].values()])
    print(f"\nFFR range {ffrs.min():.4f} .. {ffrs.max():.4f}   "
          f"{(ffrs <= 0.80).sum()}/{len(ffrs)} vessels at or below 0.80")
    if ffrs.max() > 1.05 or ffrs.min() < 0.05:
        print("  ! implausible FFR -- check the extracted geometry before trusting this")

    if a.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
        with open(a.out_json, "w") as f:
            json.dump({"source": os.path.basename(a.tree),
                       "pa_mean_mmhg": S["pa_mean_mmhg"],
                       "converged": bool(S["hyperemia_converged"]),
                       "ffr_distal": {n: d["ffr_distal"] for n, d in S["vessels"].items()},
                       "n_lesions": {n: len(d["stenoses"]) for n, d in S["vessels"].items()},
                       # Per-point FFR along each vessel, so a viewer can colour the
                       # centerline as a gradient instead of flat-shading a whole vessel
                       # by its distal value -- which hides WHERE the pressure is lost.
                       "centerline": {n: {"x_cm": d["centerline"]["x_cm"],
                                          "ffr": d["centerline"]["ffr"]}
                                      for n, d in S["vessels"].items()
                                      if "centerline" in d},
                       "lesions": {n: [{"dr": st["diameter_reduction"],
                                        "r_min_mm": st["r_min_mm"],
                                        "dp_mmhg": st["pressure_drop_mmhg"]}
                                       for st in d["stenoses"]]
                                   for n, d in S["vessels"].items()}},
                      f, indent=1)
        print(f"\nwrote {a.out_json}")


if __name__ == "__main__":
    sys.exit(main())
