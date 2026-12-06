"""Does the analytic junction Jacobian match finite differences?  PLAN.md Step 8 (scoped).

Solver._jn_jac replaces an (n+1)-call finite-difference Jacobian inside _solve_jn. That is
a correctness-critical swap: a wrong derivative does not raise, it just sends Newton
somewhere else, and the result would still look like a plausible FFR. So compare the two
on states captured from a REAL solve (not synthetic ones), including stenosis junctions
where the lumped dp term contributes ddp/dq.

    python tools/diag_jacobian.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from coronary1d import Params, load_tree, run_case
from coronary1d import solver as solver_mod

MAX_CAPTURE = 4000


def main():
    captured = []
    orig = solver_mod.Solver._solve_jn

    def spy(self, X, bet, sA0, c0, W, sg, sten, kin=1.0):
        if len(captured) < MAX_CAPTURE:
            captured.append((self, list(X), list(bet), list(sA0), list(c0),
                             list(W), list(sg),
                             None if sten is None else dict(sten), kin))
        return orig(self, X, bet, sA0, c0, W, sg, sten, kin)

    solver_mod.Solver._solve_jn = spy
    par = Params(flow_exponent=2.7)
    V = load_tree(os.path.join(ROOT, "examples", "tree_44.json"), par)
    run_case(V, par, q_total=6.05e-6, do_rest=False, verbose=False)
    solver_mod.Solver._solve_jn = orig

    print(f"captured {len(captured)} junction states from a real hyperemic solve")

    worst = 0.0; worst_at = None; nsten = 0
    sizes = {}
    for (slf, X, bet, sA0, c0, W, sg, sten, kin) in captured:
        n = len(X)
        sizes[n] = sizes.get(n, 0) + 1
        if sten is not None:
            nsten += 1
        Ja = slf._jn_jac(X, bet, sA0, c0, W, sg, sten, kin)
        # finite-difference reference: exactly the construction _solve_jn used before
        F, _ = slf._jn_eval(X, bet, sA0, c0, W, sg, sten, kin)
        Jf = np.empty((n, n))
        for j in range(n):
            h = 1e-7 * X[j]; Xp = list(X); Xp[j] += h
            Fp, _ = slf._jn_eval(Xp, bet, sA0, c0, W, sg, sten, kin)
            for i in range(n):
                Jf[i, j] = (Fp[i] - F[i]) / h
        scale = np.maximum(np.abs(Jf).max(), 1e-30)
        rel = np.abs(Ja - Jf).max() / scale
        if rel > worst:
            worst, worst_at = rel, (n, sten is not None)

    print(f"  junction sizes: " + ", ".join(f"n={k}: {v}" for k, v in sorted(sizes.items())))
    print(f"  stenosis junctions: {nsten}")
    print(f"\nmax relative deviation analytic vs finite-difference: {worst:.2e}")
    print(f"  worst case: n={worst_at[0]}, stenosis={worst_at[1]}")
    # FD with h = 1e-7*X carries its own truncation+roundoff error of roughly this order,
    # so agreement near 1e-6 is the FD reference being wrong, not the analytic form.
    ok = worst < 1e-4
    print("\nVERDICT: " + ("analytic Jacobian agrees with FD" if ok else
                           "MISMATCH -- do not use the analytic Jacobian"))
    if ok:
        ok = ffr_equivalence() and ok
    return 0 if ok else 1


def ffr_equivalence():
    """Matching derivatives is necessary but not sufficient: Newton still takes a slightly
    different path, so confirm the quantity we actually report is unchanged. The baseline
    suite only asserts |dFFR| < 2e-3; this measures how much of that budget the swap uses.
    """
    from coronary1d import summarize
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from diag_jac_speed import solve_jn_fd   # no tools/__init__.py, so import by dir

    # The lesion-bearing trees: stenosis junctions are where the Jacobian gains its extra
    # ddp/dq term, so they exercise the part of _jn_jac most likely to be wrong.
    trees = sys.argv[1:] or ["tree_44", "tree_5", "tree_9"]
    print(f"\nFFR equivalence, finite-difference vs analytic ({', '.join(trees)}):")
    worst = 0.0; worst_at = None
    for t in trees:
        got = {}
        for name, fn in (("fd", solve_jn_fd), ("an", SOLVE_JN_ANALYTIC)):
            solver_mod.Solver._solve_jn = fn
            par = Params(flow_exponent=2.7)
            V = load_tree(os.path.join(ROOT, "examples", f"{t}.json"), par)
            case = run_case(V, par, q_total=6.05e-6, do_rest=False, verbose=False)
            S = summarize(case, par, V)
            got[name] = {n: d["ffr_distal"] for n, d in S["vessels"].items()}
        solver_mod.Solver._solve_jn = SOLVE_JN_ANALYTIC
        d = max(abs(got["fd"][n] - got["an"][n]) for n in got["fd"])
        if d > worst:
            worst, worst_at = d, t
        print(f"  {t:10s} {len(got['fd']):2d} vessels   max |dFFR| {d:.2e}")
    print(f"\nworst over all trees: {worst:.2e} ({worst_at}); baseline tolerance 2.0e-03")
    ok = worst < 2e-3
    print("VERDICT: " + ("FFR unchanged by the swap" if ok else
                         "FFR MOVED -- the swap is not result-preserving"))
    return ok


SOLVE_JN_ANALYTIC = solver_mod.Solver._solve_jn


if __name__ == "__main__":
    sys.exit(main())
