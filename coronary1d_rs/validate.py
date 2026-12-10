"""Prove the native solver on the whole corpus, not one case.

Runs the Python reference and the Rust solver on the SAME Network and Windkessel objects
for every committed tree plus any extracted real-anatomy trees, and reports the FFR
difference. A port is only trustworthy if it is identical everywhere, including on
geometry with stenosis junctions, trifurcations, multiple roots and short segments.

    python validate.py            # all trees
    python validate.py --quick    # three representative trees
"""
import argparse
import glob
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.join(os.path.dirname(HERE), "coronary1d")
sys.path.insert(0, HERE)
sys.path.insert(0, PROJ)

from bridge import run_native, setup, step_count          # noqa: E402
from coronary1d.solver import Solver                      # noqa: E402

TOL_FFR = 1e-9


def cases(quick):
    out = []
    for d in ("examples", "generated_trees"):
        out += sorted(glob.glob(os.path.join(PROJ, d, "tree_*.json")))
    for p in sorted(glob.glob(os.path.join(PROJ, "trees", "_v_*.json"))):
        # results and sidecars are not trees: _graph.json (stlprep naming evidence),
        # _inlet.json (stl_viewer's remembered inlet-pressure CSV)
        if not p.endswith(("_ffr.json", "_graph.json", "_inlet.json")):
            out.append(p)
    seen, uniq = set(), []
    for p in out:
        key = os.path.getsize(p)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(p)
    return uniq[:3] if quick else uniq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--q-per-terminal", type=float, default=0.55)
    a = ap.parse_args()

    paths = cases(a.quick)
    print(f"{len(paths)} case(s)\n")
    print(f"{'case':30s} {'nodes':>6s} {'steps':>8s} {'py s':>8s} {'rs s':>7s} "
          f"{'speedup':>8s} {'max dFFR':>10s}  verdict")
    worst = 0.0
    fails = []
    tpy = trs = 0.0
    for p in paths:
        name = os.path.basename(p)[:-5]
        try:
            par, V, net, pa_fun, T, p_mean, wk, _q = setup(p, a.q_per_terminal, 2.7, 2.0e-3)
            nsteps, dt = step_count(net, par, T)
            sol = Solver(net, par, wk, pa_fun, T, p_mean, verbose=False)
            t0 = time.perf_counter()
            rp = sol.run()
            wp = time.perf_counter() - t0
            rp["pa_mean"] = float(np.mean(rp["rec"]["pa"]))
            rn = run_native(net, par, wk, pa_fun, T, p_mean, tag="val", quiet=True)
            fp = rp["p_mean"] / rp["pa_mean"]
            fn = rn["p_mean"] / rn["pa_mean"]
            d = float(np.abs(fp - fn).max())
            worst = max(worst, d)
            tpy += wp
            trs += rn["wall"]
            ok = d < TOL_FFR and rp["cycles"] == rn["cycles"]
            if not ok:
                fails.append((name, d, rp["cycles"], rn["cycles"]))
            print(f"{name:30s} {net.n_nodes:6d} {nsteps:8d} {wp:8.1f} {rn['wall']:7.2f} "
                  f"{wp / max(rn['wall'], 1e-9):7.1f}x {d:10.2e}  "
                  f"{'ok' if ok else 'MISMATCH'}")
        except Exception as exc:
            fails.append((name, repr(exc), 0, 0))
            print(f"{name:30s} FAILED {type(exc).__name__}: {str(exc)[:60]}")

    print(f"\ntotal  python {tpy:.1f}s   native {trs:.1f}s   "
          f"overall {tpy / max(trs, 1e-9):.1f}x")
    print(f"worst FFR difference {worst:.2e}  (tolerance {TOL_FFR:.0e})")
    if fails:
        print(f"\n{len(fails)} FAILURE(S):")
        for f in fails:
            print("   ", f)
        return 1
    print("\nALL CASES IDENTICAL — native solver is a faithful port")
    return 0


if __name__ == "__main__":
    sys.exit(main())
