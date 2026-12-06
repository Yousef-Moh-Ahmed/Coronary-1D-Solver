#!/usr/bin/env python3
"""python run_ffr.py tree_1.json --flow-csv inlet.csv --plot"""
import argparse, csv, json, os, sys
import numpy as np
from coronary1d import Params, load_tree, run_case, summarize


def main():
    ap = argparse.ArgumentParser(description="1D coronary-tree FFR solver (reduced Navier-Stokes + RCR outlets)")
    ap.add_argument("tree"); ap.add_argument("--out", default="results")
    ap.add_argument("--pressure-csv", help="aortic pressure: time_s,pressure_mmHg (one beat)")
    ap.add_argument("--flow-csv", help="time_s,flow_cm3_s ; its mean sets the total resting coronary flow")
    ap.add_argument("--q-rest-ml-s", type=float, help="total resting coronary flow [mL/s]")
    ap.add_argument("--psys", type=float, default=120); ap.add_argument("--pdia", type=float, default=80)
    ap.add_argument("--period", type=float, default=0.9)
    ap.add_argument("--hyperemia", type=float, default=0.24, help="microvascular resistance multiplier")
    ap.add_argument("--dx-mm", type=float, default=2.0)
    ap.add_argument("--cfl", type=float, default=0.3, help="lower = more robust, slower")
    ap.add_argument("--flow-exponent", type=float, default=3.0, help="terminal flow ~ r_distal**exponent (3 Murray, 2.333 Kassab)")
    ap.add_argument("--terminal-flows", help='JSON {"LAD_b1": 1.2, ...} resting flow per terminal in mL/s')
    ap.add_argument("--no-rest", action="store_true"); ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    par = Params(p_sys_mmhg=a.psys, p_dia_mmhg=a.pdia, period=a.period,
                 hyperemia_factor=a.hyperemia, dx=a.dx_mm * 1e-3, cfl=a.cfl, flow_exponent=a.flow_exponent)
    if a.terminal_flows:
        par.terminal_flows = {k: v * 1e-6 for k, v in json.load(open(a.terminal_flows)).items()}
    qtot = None
    if a.q_rest_ml_s: qtot = a.q_rest_ml_s * 1e-6
    elif a.flow_csv:
        rows = [r for r in csv.reader(open(a.flow_csv))][1:]
        t = np.array([float(r[0]) for r in rows]); q = np.array([float(r[1]) for r in rows])
        tr = getattr(np, "trapezoid", None) or np.trapz
        qtot = float(tr(q, t) / (t[-1] - t[0])) * 1e-6
    if qtot: print(f"total resting coronary flow target: {qtot * 1e6:.2f} mL/s")
    os.makedirs(a.out, exist_ok=True)
    V = load_tree(a.tree, par)
    print(f"{a.tree}: {len(V)} vessels, " + ", ".join(f"{n}: {len(v.stenoses)} stenosis" for n, v in V.items() if v.stenoses))
    case = run_case(V, par, a.pressure_csv, qtot, do_rest=not a.no_rest)
    S = summarize(case, par, V)
    base = os.path.splitext(os.path.basename(a.tree))[0]
    slim = json.loads(json.dumps(S))
    for d in slim["vessels"].values(): d.pop("centerline")
    json.dump(slim, open(os.path.join(a.out, f"{base}_ffr.json"), "w"), indent=2)
    with open(os.path.join(a.out, f"{base}_centerline_ffr.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["vessel", "x_cm", "ffr"])
        for n, d in S["vessels"].items():
            for x, y in zip(d["centerline"]["x_cm"], d["centerline"]["ffr"]): w.writerow([n, f"{x:.4f}", f"{min(y, 1.0):.5f}"])
    print(f"\nMean aortic pressure {S['pa_mean_mmhg']:.1f} mmHg  (cycles={S['cycles']}, converged={S['hyperemia_converged']})")
    print(f"{'vessel':12s} {'FFR_distal':>10s} {'FFR_min':>8s}  lesions: DR% | FFR before -> after | dP mmHg | flow mL/s")
    for n, d in S["vessels"].items():
        st = "; ".join(f"{s['diameter_reduction'] * 100:.0f}% | {s['ffr_proximal']:.3f} -> {s['ffr_distal_of_lesion']:.3f} | {s['pressure_drop_mmhg']:.1f} | {s['flow_ml_s']:.2f}" for s in d["stenoses"])
        flag = "  <-- FFR<=0.80" if d["ffr_distal"] <= 0.8 else ""
        print(f"{n:12s} {d['ffr_distal']:10.3f} {d['ffr_min']:8.3f}  {st}{flag}")
    if a.plot:
        from coronary1d.plots import make_plots
        make_plots(case, S, V, os.path.join(a.out, f"{base}_plots.png"))
    print(f"\nresults written to {a.out}/")


if __name__ == "__main__":
    main()
