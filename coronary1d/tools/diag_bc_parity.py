"""Python vs Rust parity WITH case boundary conditions (coronary1d.case_bc).

Runs the Python Solver and the native solver on the SAME Network / outlet dicts built
from a --bc-json file (tabulated Pim per outlet, file Ra/Ram/Rv/Ca/Cim, venous pressure,
inlet CSV) for a fixed number of cycles, and reports max |dFFR| (p_mean/pa_mean over all
nodes) and |dQ| per outlet (cycle-mean flow at each terminal end node).

    python tools/diag_bc_parity.py <tree.json> <bc.json> [--cycles 2]

Pass: max |dFFR| < 1e-9 and identical cycle counts (validate.py's criterion).
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "coronary1d_rs"))

from bridge import run_native, step_count                   # noqa: E402
from coronary1d import Params, Solver                       # noqa: E402
from coronary1d.case_bc import build, load_case_bc, params_overrides   # noqa: E402
from coronary1d.params import MEASURED_GEOMETRY             # noqa: E402

TOL_FFR = 1e-9


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tree")
    ap.add_argument("bc_json")
    ap.add_argument("--cycles", type=int, default=2,
                    help="fixed cycle count for both solvers (min = max)")
    a = ap.parse_args()

    bc = load_case_bc(a.bc_json)
    par = Params(flow_exponent=2.7, taper_grad_len=2e-3, **MEASURED_GEOMETRY,
                 **params_overrides(bc), min_cycles=a.cycles, max_cycles=a.cycles)
    V, net, pa_fun, T, p_mean, wk, rows = build(a.tree, bc, par)
    nsteps, dt = step_count(net, par, T)
    print(f"{os.path.basename(a.tree)} + {os.path.basename(a.bc_json)}: "
          f"{net.n_nodes} nodes, {len(net.terminals)} outlets, {nsteps} steps/cycle, "
          f"{a.cycles} cycle(s), MEASURED_GEOMETRY, outlet coronary, hyperemia off")

    t0 = time.perf_counter()
    rp = Solver(net, par, wk, pa_fun, T, p_mean, verbose=False).run()
    wp = time.perf_counter() - t0
    rp["pa_mean"] = float(np.mean(rp["rec"]["pa"]))
    rn = run_native(net, par, wk, pa_fun, T, p_mean, tag="bcpar", quiet=True)

    fp = rp["p_mean"] / rp["pa_mean"]
    fn = rn["p_mean"] / rn["pa_mean"]
    dffr = float(np.abs(fp - fn).max())
    print(f"python {wp:.1f}s   native {rn['wall']:.2f}s   cycles {rp['cycles']} vs "
          f"{rn['cycles']}")
    print(f"pa_mean diff {abs(rp['pa_mean'] - rn['pa_mean']):.3e} Pa")
    print(f"max |dFFR| over all nodes {dffr:.3e}")
    print(f"\n  {'1D outlet':14s} {'cap':12s} {'Q py mL/s':>14s} {'Q rs mL/s':>14s} "
          f"{'|dQ| mL/s':>10s}")
    cap = {e["vessel"]: e["cap"] for e in rows}
    worst = 0.0
    for s in net.terminals:
        i = net.last[s]
        v = net.segs[s].vessel
        qp, qn = rp["q_mean"][i] * 1e6, rn["q_mean"][i] * 1e6
        worst = max(worst, abs(qp - qn))
        print(f"  {v:14s} {cap[v]:12s} {qp:14.10f} {qn:14.10f} {abs(qp - qn):10.2e}")
    print(f"\nmax |dQ| per outlet {worst:.3e} mL/s")
    ok = dffr < TOL_FFR and rp["cycles"] == rn["cycles"]
    print("VERDICT:", "identical (dFFR < 1e-9)" if ok else "DIFFERS")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
