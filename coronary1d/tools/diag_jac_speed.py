"""Is the analytic Jacobian actually faster?  PLAN.md Step 8 (scoped).

Comparing two separate profiler runs did not work: _boundaries tottime moved 49% between
runs even though its code was identical, i.e. machine drift swamped the effect. So A/B
INTERLEAVED IN ONE PROCESS and take medians -- that cancels drift and removes cProfile's
per-call overhead, which itself biases against whichever variant makes more calls.

    python tools/diag_jac_speed.py
"""
import os
import statistics
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from coronary1d import Params, load_tree, run_case
from coronary1d import solver as solver_mod

REPEATS = 3


def solve_jn_fd(self, X, bet, sA0, c0, W, sg, sten, kin=1.0):
    """The original finite-difference Jacobian version, kept here as the A/B baseline."""
    n = len(X); X = list(X)
    for it in range(30):
        F, qs = self._jn_eval(X, bet, sA0, c0, W, sg, sten, kin)
        J = np.empty((n, n))
        for j in range(n):
            h = 1e-7 * X[j]; Xp = X.copy(); Xp[j] += h
            Fp, _ = self._jn_eval(Xp, bet, sA0, c0, W, sg, sten, kin)
            for i in range(n):
                J[i, j] = (Fp[i] - F[i]) / h
        dX = np.linalg.solve(J, -np.array(F))
        rel = 0.0
        for j in range(n):
            step = max(min(dX[j], 0.3 * X[j]), -0.3 * X[j])
            X[j] += step
            rel = max(rel, abs(step) / X[j])
        if rel < 1e-9: break
    F, qs = self._jn_eval(X, bet, sA0, c0, W, sg, sten, kin)
    return X, qs


SOLVE_JN_ANALYTIC = solver_mod.Solver._solve_jn


def timed(variant, tree):
    solver_mod.Solver._solve_jn = variant
    par = Params(flow_exponent=2.7, min_cycles=1, max_cycles=1)
    V = load_tree(os.path.join(ROOT, "examples", f"{tree}.json"), par)
    t0 = time.perf_counter()
    case = run_case(V, par, q_total=6.05e-6, do_rest=False, verbose=False)
    return time.perf_counter() - t0, case


def main():
    tree = sys.argv[1] if len(sys.argv) > 1 else "tree_44"
    print(f"{tree}, 1 cycle, hyperemia only, {REPEATS} interleaved repeats\n")

    res = {"fd": [], "analytic": []}
    for r in range(REPEATS):
        for name, fn in (("fd", solve_jn_fd), ("analytic", SOLVE_JN_ANALYTIC)):
            dt, case = timed(fn, tree)
            res[name].append(dt)
            print(f"  rep {r + 1} {name:9s} {dt:7.2f} s")

    solver_mod.Solver._solve_jn = SOLVE_JN_ANALYTIC
    mfd = statistics.median(res["fd"]); man = statistics.median(res["analytic"])
    print(f"\nmedian  finite-difference {mfd:7.2f} s")
    print(f"median  analytic          {man:7.2f} s")
    print(f"speedup {mfd / man:.2f}x   ({100 * (1 - man / mfd):+.0f}% wall time)")
    print(f"spread  fd {min(res['fd']):.1f}-{max(res['fd']):.1f} s, "
          f"analytic {min(res['analytic']):.1f}-{max(res['analytic']):.1f} s "
          f"(machine drift; compare medians, not single runs)")


if __name__ == "__main__":
    sys.exit(main())
