"""End-to-end acceptance test for the Step 2 geometry pipeline.

    tree JSON  ->  STL  ->  centerline + perpendicular areas  ->  tree JSON  ->  FFR

and compares that FFR against solving the ORIGINAL tree. Ground truth at both ends, so
"did the geometry pipeline work" becomes a number rather than an opinion.

The FFR comparison is the one that counts: radius errors are amplified by 1/r^4 and by
(A_ref/A_min - 1)^2, so agreement on radii does not imply agreement on FFR.

    python tools/roundtrip_test.py --tree examples/tree_44.json --subtree RCA \
        --stl stl/rca44.stl --extracted trees/rca44_extracted.json
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from coronary1d import Params, load_tree, run_case, summarize

Q_TOTAL = 6.05e-6
FLOW_EXPONENT = 2.7


def prune(items, subtree):
    keep, stack = set(), [subtree]
    while stack:
        n = stack.pop()
        keep.add(n)
        stack += [it["name"] for it in items if it.get("parent") == n]
    out = [dict(it) for it in items if it["name"] in keep]
    for it in out:
        if it["name"] == subtree:
            it["parent"] = None
    return out


def describe(items):
    """Per-vessel reference radii and max diameter reduction, as the solver will see them."""
    rows = {}
    for it in items:
        if "radius_profile_cm" in it:
            r = np.asarray(it["radius_profile_cm"], float)
        else:
            r = np.array([it["r0_cm"], it.get("r_end_cm", it["r0_cm"])])
        x = np.linspace(0, 1, len(r))
        ref = r[0] + (r[-1] - r[0]) * x          # the solver's own linear baseline
        rows[it["name"]] = dict(
            parent=it.get("parent"), L=it["length_cm"],
            r0=float(r[0]), r1=float(r[-1]), rmin=float(r.min()),
            dr=float(np.max(1.0 - r / np.maximum(ref, 1e-12))))
    return rows


def subtree_q_total(all_items, sub_items, q_total_full=Q_TOTAL, k=FLOW_EXPONENT):
    """Scale total flow to the pruned subtree's Murray share of the full tree.

    Keeping the full tree's q_total on a 2-terminal subtree is badly wrong: each branch
    then carries ~6x physiological flow (measured 18.7 mL/s through one RCA at hyperemia
    against a realistic 1-3), the R_tot floor in calibrate_outlets binds, the epicardial
    vessels absorb most of the pressure budget, and FFR becomes hypersensitive. It also
    makes the FFRs incomparable to the full tree -- true RCA_b2 read 0.6105 pruned vs
    0.8305 in tree_44.
    """
    def leaves(items):
        return [v for v in items
                if not any(w.get("parent") == v["name"] for w in items)]

    def weight(v):
        if "radius_profile_cm" in v:
            r = float(np.asarray(v["radius_profile_cm"], float)[-1])
        else:
            r = float(v.get("r_end_cm", v["r0_cm"]))
        return max(r, 1e-9) ** k

    tot = sum(weight(v) for v in leaves(all_items))
    sub = sum(weight(v) for v in leaves(sub_items))
    return q_total_full * sub / tot


def solve(items, label, tmp, q_total, taper_grad_len=2.0e-3):
    """Both trees are solved with identical Params, so the comparison isolates geometry.

    taper_grad_len is set for BOTH even though only the extracted profile is noisy: a
    robust dr/dx is what makes a measured profile solvable at all, and on the analytic
    tree it costs almost nothing here (tree_44 moved 0.0015 FFR).
    """
    path = os.path.join(tmp, f"{label}.json")
    with open(path, "w") as f:
        json.dump({"vessels": items}, f)
    par = Params(flow_exponent=FLOW_EXPONENT, taper_grad_len=taper_grad_len)
    V = load_tree(path, par)
    case = run_case(V, par, q_total=q_total, do_rest=False, verbose=False)
    return summarize(case, par, V)


def match(true_rows, ext_rows):
    """Pair extracted vessels to true ones: roots together, then children by length,
    recursing so grandchildren are compared too.

    Both `L` values are centimetres -- `describe` reads `length_cm` from each side and
    stl_to_tree.py writes genuine cm (extracted RCA root 3.06 vs true 2.99). An earlier
    version compared `ext.L` against `true.L * 10`, a 10x unit error; it happened to be
    harmless because iterating true children longest-first degenerates into rank-order
    pairing, but it ranked by the wrong quantity and stopped at depth 1.
    """
    t_root = next(n for n, d in true_rows.items() if d["parent"] is None)
    e_root = next(n for n, d in ext_rows.items() if d["parent"] is None)
    pairs = [(t_root, e_root)]
    used = {e_root}

    def kids(rows, parent):
        return [n for n, d in rows.items() if d["parent"] == parent]

    def walk(t, e):
        t_kids = sorted(kids(true_rows, t), key=lambda n: -true_rows[n]["L"])
        e_kids = [n for n in kids(ext_rows, e) if n not in used]
        for tk in t_kids:
            cand = [x for x in e_kids if x not in used]
            if not cand:
                break
            ek = min(cand, key=lambda x: abs(ext_rows[x]["L"] - true_rows[tk]["L"]))
            used.add(ek)
            pairs.append((tk, ek))
            walk(tk, ek)

    walk(t_root, e_root)
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tree", required=True)
    ap.add_argument("--subtree")
    ap.add_argument("--extracted", required=True)
    ap.add_argument("--stl", help="only for the report header")
    a = ap.parse_args()

    tmp = os.path.join(ROOT, "stl", "_roundtrip")
    os.makedirs(tmp, exist_ok=True)

    d = json.load(open(a.tree))
    items = d["vessels"] if isinstance(d, dict) else d
    if a.subtree:
        items = prune(items, a.subtree)
    ext = json.load(open(a.extracted))["vessels"]
    ext = [{k: v for k, v in e.items() if not k.startswith("_")} for e in ext]

    print(f"original : {a.tree}" + (f" [{a.subtree} subtree]" if a.subtree else ""))
    print(f"extracted: {a.extracted}" + (f"  (via {a.stl})" if a.stl else ""))
    print(f"           {len(items)} true vessels vs {len(ext)} extracted\n")

    tr, er = describe(items), describe(ext)
    pairs = match(tr, er)

    print("GEOMETRY")
    print(f"{'true':10s} {'extracted':12s} {'L cm':>14s} {'r_prox mm':>16s} "
          f"{'r_min mm':>16s} {'maxDR %':>14s}")
    for t, e in pairs:
        T, E = tr[t], er[e]
        print(f"{t:10s} {e:12s} {T['L']:6.2f}/{E['L']:6.2f} "
              f"{T['r0'] * 10:7.3f}/{E['r0'] * 10:7.3f} "
              f"{T['rmin'] * 10:7.3f}/{E['rmin'] * 10:7.3f} "
              f"{T['dr'] * 100:6.1f}/{E['dr'] * 100:6.1f}")

    all_items = d["vessels"] if isinstance(d, dict) else d
    qt = subtree_q_total(all_items, items) if a.subtree else Q_TOTAL
    print(f"\nsolving both at q_total = {qt * 1e6:.3f} mL/s"
          + (f"  (Murray share of the full tree's {Q_TOTAL * 1e6:.2f})" if a.subtree else ""))
    # the SAME q_total for both, so the comparison isolates geometry
    St = solve(items, "true", tmp, qt)
    Se = solve(ext, "extracted", tmp, qt)

    print(f"\nFFR  (mean Pa: true {St['pa_mean_mmhg']:.2f}, "
          f"extracted {Se['pa_mean_mmhg']:.2f} mmHg)")
    print(f"{'true':10s} {'extracted':12s} {'FFR true':>9s} {'FFR ext':>9s} {'diff':>8s} "
          f"{'q true':>8s} {'q ext':>8s} {'les t/e':>8s}")
    worst = 0.0
    for t, e in pairs:
        dt, de = St["vessels"][t], Se["vessels"][e]
        ft, fe = dt["ffr_distal"], de["ffr_distal"]
        worst = max(worst, abs(fe - ft))
        flag = "  <<<" if abs(fe - ft) > 0.05 else ""
        print(f"{t:10s} {e:12s} {ft:9.4f} {fe:9.4f} {fe - ft:+8.4f} "
              f"{dt['mean_flow_ml_s']:8.3f} {de['mean_flow_ml_s']:8.3f} "
              f"{len(dt['stenoses']):3d}/{len(de['stenoses']):<3d}{flag}")

    # lesion detail: a radius error reaches FFR through kv and kt, so compare those
    print("\nlesion elements (as the solver detected them)")
    for t, e in pairs:
        for lbl, S, n in (("true", St, t), ("ext ", Se, e)):
            for st in S["vessels"][n]["stenoses"]:
                print(f"  {lbl} {n:12s} DR {st['diameter_reduction'] * 100:4.1f}%  "
                      f"r_min {st['r_min_mm']:.3f}mm  dP {st['pressure_drop_mmhg']:6.2f}mmHg"
                      f"  q {st['flow_ml_s']:.3f} mL/s")

    print("\nterminal calibration (Murray split is driven by the reference distal radius)")
    for lbl, S, items_ in (("true", St, items), ("ext ", Se, ext)):
        leaves = [v["name"] for v in items_
                  if not any(w.get("parent") == v["name"] for w in items_)]
        tot = sum(S["vessels"][n]["mean_flow_ml_s"] for n in leaves)
        for n in leaves:
            d = S["vessels"][n]
            print(f"  {lbl} {n:12s} r_dist {d['r_dist_cm'] * 10:.3f}mm  "
                  f"q {d['mean_flow_ml_s']:7.3f} mL/s  ({d['mean_flow_ml_s'] / tot * 100:4.1f}% "
                  f"of {tot:.2f})")
    print(f"\nmax |dFFR| through the whole pipeline = {worst:.4f}")
    print("  context: numerical noise floor 0.008; 1D-vs-0D agreement on lesions 0.004;")
    print("           +-10% throat radius moves FFR by 0.114")


if __name__ == "__main__":
    main()
