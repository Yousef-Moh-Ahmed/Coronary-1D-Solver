"""Export the last-cycle waveforms stored in a solve result (_ffr.json) to one wide CSV.

    python tools/export_waves.py <result_ffr.json> [--out <file.csv>]

Default output: next to the json, same stem + "_waves.csv".
Reads the "waves" block written by coronary1d_rs/solve_native.py (_waves); results from
the Python solver, or from before waveform output existed, have none -> exit 1.

Units: time s, pressure mmHg, flow mL/s (volumetric). The json stores mass flow in g/s,
made as q[m^3/s] * rho[kg/m^3] * 1e3, so
    q[mL/s] = q[m^3/s] * 1e6 = q[g/s] * 1e3 / rho[kg/m^3]
(rho = 1060 kg/m^3 -> divide g/s by 1.06).
"""
import argparse
import csv
import json
import os
import sys

import numpy as np


class NoWaves(Exception):
    pass


def default_out(json_path):
    return os.path.splitext(json_path)[0] + "_waves.csv"


def export_waves(result, out_path, source=""):
    """Write result["waves"] to out_path. Returns (n_rows, columns, qin_total_mean_ml_s)."""
    w = (result or {}).get("waves") or {}
    if not w.get("t"):
        raise NoWaves("no 'waves' in this result (Python solver or a result from before "
                      "waveform output) -- re-solve with the native solver to record them")
    t = np.asarray(w["t"], float)
    rho = float(w["rho"])                      # kg/m^3
    g2ml = 1e3 / rho                           # g/s -> mL/s
    pa = np.asarray(w["pa_mmhg"], float)
    qin = np.asarray(w["qin_g_s"], float).reshape(len(t), -1) * g2ml
    qout = np.asarray(w["qout_g_s"], float).reshape(len(t), -1) * g2ml
    pout = np.asarray(w["pout_mmhg"], float).reshape(len(t), -1)
    roots, terms = list(w["roots"]), list(w["terminals"])
    assert qin.shape[1] == len(roots) and qout.shape[1] == pout.shape[1] == len(terms)

    cols = (["t_s", "t_cycle_s", "pa_mmHg"]
            + [f"qin_{n}_mL_s" for n in roots] + ["qin_total_mL_s"]
            + [f"pout_{n}_mmHg" for n in terms]
            + [f"qout_{n}_mL_s" for n in terms] + ["qout_total_mL_s"])
    data = np.column_stack([t, t - t[0], pa, qin, qin.sum(axis=1),
                            pout, qout, qout.sum(axis=1)])

    n = len(t)
    dt = float(np.mean(np.diff(t))) if n > 1 else 0.0
    period = n * dt                            # samples cover one cycle, endpoint excluded
    with open(out_path, "w", newline="") as fh:
        fh.write(f"# source: {source}   tree: {result.get('source', '?')}   "
                 f"solver: {result.get('solver', '?')}\n")
        fh.write(f"# heart period: {period:.6g} s (= samples x dt, dt {dt:.6g} s)   "
                 f"samples: {n}   flow mL/s = g/s * 1000 / rho, rho {rho:g} kg/m^3\n")
        wr = csv.writer(fh)
        wr.writerow(cols)
        for row in data:
            wr.writerow([repr(float(x)) for x in row])   # repr = full round-trip precision
    return n, cols, float(qin.sum(axis=1).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result_json")
    ap.add_argument("--out")
    a = ap.parse_args()
    out = a.out or default_out(a.result_json)
    with open(a.result_json) as fh:
        res = json.load(fh)
    try:
        n, cols, qmean = export_waves(res, out, a.result_json)
    except NoWaves as e:
        print(f"{a.result_json}: {e}")
        return 1
    mb = (res.get("mass_balance") or {}).get("inlet_ml_s")
    print(f"wrote {out}: {n} rows x {len(cols)} columns")
    print(f"mean qin_total {qmean:.6f} mL/s"
          + (f"   mass-balance inlet {mb:.6f} mL/s   "
             f"diff {100 * (qmean - mb) / mb:+.4f}%" if mb else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
