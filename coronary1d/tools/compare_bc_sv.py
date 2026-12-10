"""Compare a case-BC solve (--bc-json result) with SimVascular outlet results, per cap.

    python tools/compare_bc_sv.py <result_ffr.json> <SV_flows_mLs.csv> <SV_pressures_mmHg.csv>

The result's "bc_pairing" (written by solve_native.py / solve_extracted.py --bc-json)
carries, per 1D outlet, its BC cap and the cycle-mean flow and pressure at the terminal
end node. The SV CSVs have a time_s column and one column per cap name (flow mL/s,
pressure mmHg) over one cycle; their mean is the trapezoid integral over the sampled
span divided by that span (so a repeated endpoint is not double-counted).
Read-only on the SV files.
"""
import argparse
import csv
import json
import sys

import numpy as np


def cycle_means(path):
    with open(path) as f:
        rows = list(csv.reader(f))
    head = rows[0]
    data = np.array([[float(x) for x in r] for r in rows[1:] if r])
    t = data[:, head.index("time_s")]
    span = float(t[-1] - t[0])
    integ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return {h: float(integ(data[:, k], t) / span) for k, h in enumerate(head)}, span, len(t)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result_json")
    ap.add_argument("sv_flows")
    ap.add_argument("sv_pressures")
    a = ap.parse_args()
    res = json.load(open(a.result_json))
    rows = res.get("bc_pairing")
    if not rows:
        print("no bc_pairing in this result (not a --bc-json solve)")
        return 1
    qsv, qspan, qn = cycle_means(a.sv_flows)
    psv, pspan, pn = cycle_means(a.sv_pressures)
    print(f"result {a.result_json}: case {res.get('bc_case')}, hyperemia "
          f"{res.get('hyperemia')}, solver {res.get('solver')}, converged "
          f"{res.get('converged')}")
    print(f"SV flows: {qn} samples over {qspan:g} s; SV pressures: {pn} samples over "
          f"{pspan:g} s (trapezoid means)\n")
    print(f"{'cap':12s} {'1D outlet':14s} {'Q 1D':>8s} {'Q SV':>8s} {'dQ %':>7s}   "
          f"{'P 1D':>7s} {'P SV':>7s} {'dP mmHg':>8s}")
    dq, dp = [], []
    tot = {"left": [0.0, 0.0], "right": [0.0, 0.0]}
    for e in sorted(rows, key=lambda e: e["cap"]):
        c = e["cap"]
        q1, p1 = e["q_mean_ml_s"], e["p_mean_mmhg"]
        q3, p3 = qsv.get(c), psv.get(c)
        if q3 is None or p3 is None:
            print(f"{c:12s} {e['vessel']:14s} no SV column")
            continue
        d_q = 100.0 * (q1 - q3) / q3
        d_p = p1 - p3
        dq.append(d_q); dp.append(d_p)
        side = "right" if c.startswith("rca") else "left"
        tot[side][0] += q1; tot[side][1] += q3
        print(f"{c:12s} {e['vessel']:14s} {q1:8.4f} {q3:8.4f} {d_q:+7.2f}   "
              f"{p1:7.2f} {p3:7.2f} {d_p:+8.2f}")
    dq, dp = np.array(dq), np.array(dp)
    print(f"\nflow  dQ %:    mean {dq.mean():+.2f}  mean|.| {np.abs(dq).mean():.2f}  "
          f"min {dq.min():+.2f}  max {dq.max():+.2f}   (n={dq.size})")
    print(f"press dP mmHg: mean {dp.mean():+.2f}  mean|.| {np.abs(dp).mean():.2f}  "
          f"min {dp.min():+.2f}  max {dp.max():+.2f}")
    for side, (a1, a3) in tot.items():
        print(f"{side:5s} total  1D {a1:.4f}  SV {a3:.4f} mL/s  "
              f"({100 * (a1 - a3) / a3:+.2f}%)")
    a1 = tot["left"][0] + tot["right"][0]
    a3 = tot["left"][1] + tot["right"][1]
    print(f"coronary total 1D {a1:.4f}  SV {a3:.4f} mL/s  ({100 * (a1 - a3) / a3:+.2f}%)"
          + (f"   SV coronary_total column {qsv['coronary_total']:.4f}"
             if "coronary_total" in qsv else ""))
    if "inflow" in psv:
        print(f"SV inflow mean pressure {psv['inflow']:.2f} mmHg   1D pa_mean "
              f"{res.get('pa_mean_mmhg', float('nan')):.2f} mmHg")
    mb = res.get("mass_balance") or {}
    if mb:
        print(f"1D mass balance: inlet {mb.get('inlet_ml_s', float('nan')):.4f}  outlet "
              f"{mb.get('outlet_ml_s', float('nan')):.4f} mL/s  imbalance "
              f"{mb.get('imbalance_pct', float('nan')):.4f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
