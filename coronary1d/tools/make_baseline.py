"""Regenerate tests/baseline_ffr.json -- the reference FFR for every example tree.

Run this ONLY to establish a new intentional baseline, never to make a failing
test pass. If test_baseline.py fails, the question is why FFR moved, not how to
update the file. Commit the regenerated file with the change that justified it.

    python tools/make_baseline.py

Hyperemia only: run_case builds a fresh Solver per state, so rest and hyperemia are
independent and skipping rest halves the runtime without changing FFR.
"""
import glob
import json
import os
import platform
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from coronary1d import Params, load_tree, run_case, summarize

Q_TOTAL = 6.05e-6          # mean of examples/inlet.csv
FLOW_EXPONENT = 2.7        # the documented invocation in "read me.txt"
OUT = os.path.join(ROOT, "tests", "baseline_ffr.json")


def main():
    trees = sorted(glob.glob(os.path.join(ROOT, "examples", "*.json")))
    data = {
        "_meta": {
            "generated": time.strftime("%Y-%m-%d"),
            "python": platform.python_version(),
            "numpy": __import__("numpy").__version__,
            "q_total_m3_s": Q_TOTAL,
            "flow_exponent": FLOW_EXPONENT,
            "params": "coronary1d.Params defaults otherwise",
            "note": "hyperemia-only run; FFR is unaffected by whether rest also ran",
        },
        "trees": {},
    }

    for path in trees:
        name = os.path.splitext(os.path.basename(path))[0]
        t0 = time.time()
        par = Params(flow_exponent=FLOW_EXPONENT)
        V = load_tree(path, par)
        case = run_case(V, par, q_total=Q_TOTAL, do_rest=False, verbose=False)
        S = summarize(case, par, V)
        data["trees"][name] = {
            "pa_mean_mmhg": round(S["pa_mean_mmhg"], 4),
            "cycles": S["cycles"],
            "converged": bool(S["hyperemia_converged"]),
            # numerical ringing: rises if a later scheme change destabilises the
            # explicit solver (e.g. adding a time-varying p_ext forcing term)
            "noise_max_mmhg": round(S["numerical_noise"]["max_mmhg"], 4),
            "noise_vessel": S["numerical_noise"]["vessel"],
            "ffr_distal": {v: round(d["ffr_distal"], 6) for v, d in S["vessels"].items()},
            "ffr_min": {v: round(d["ffr_min"], 6) for v, d in S["vessels"].items()},
        }
        n_les = sum(len(d["stenoses"]) for d in S["vessels"].values())
        worst = min(d["ffr_distal"] for d in S["vessels"].values())
        print(f"{name:10s} {len(V):2d} vessels  {n_les} lesions  "
              f"min FFR {worst:.4f}  ({time.time() - t0:.0f}s)")

    with open(OUT, "w") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
