"""The analytic junction Jacobian must agree with finite differences.

`Solver._jn_jac` supplies dF/dA analytically to the junction Newton solve, replacing an
(n+1)-call finite-difference Jacobian. This test exists because **a wrong derivative here
does not raise**: Newton would simply converge somewhere else and the run would still
return a plausible-looking FFR, within the range the baseline suite tolerates. So the
derivative needs a direct check, not just an end-to-end one.

Cheap by construction: it builds the junction argument lists exactly the way
`Solver._boundaries` does but from the solver's *initial* state, so no time marching runs.
`tools/diag_jacobian.py` is the heavier version that captures states mid-solve.
"""
import numpy as np
import pytest

from coronary1d import Network, Params, load_tree
from coronary1d.params import MMHG
from coronary1d.solver import Solver
from coronary1d.windkessel import calibrate_outlets

from conftest import Q_TOTAL, TREE1, run_steady, single_vessel


def fd_jacobian(sol, X, bet, sA0, c0, W, sg, sten, kin):
    """The finite-difference construction _solve_jn used before _jn_jac existed."""
    n = len(X)
    F, _ = sol._jn_eval(X, bet, sA0, c0, W, sg, sten, kin)
    J = np.empty((n, n))
    for j in range(n):
        h = 1e-7 * X[j]
        Xp = list(X); Xp[j] += h
        Fp, _ = sol._jn_eval(Xp, bet, sA0, c0, W, sg, sten, kin)
        for i in range(n):
            J[i, j] = (Fp[i] - F[i]) / h
    return J


def junction_args(sol):
    """Replicates Solver._boundaries' per-junction argument assembly."""
    n = sol.net
    WfL, WbF = sol._chars(sol.A, sol.q)
    out = []
    for k, j in enumerate(n.junctions):
        ps, cs = j["parent"], j["children"]
        idx = [n.last[ps]] + [n.first[c] for c in cs]
        sten = None
        if j["kind"] == "sten":
            sten = dict(sol.sten[k], qold=sol.q_sten[k])
        kin = 1.0 if (sten is not None or sol.par.junction_pressure == 'total') else 0.0
        out.append((j["kind"],
                    [sol.A[i] for i in idx],
                    [n.beta[i] for i in idx],
                    [n.sA0[i] for i in idx],
                    [n.c0[i] for i in idx],
                    [WfL[ps]] + [WbF[c] for c in cs],
                    [1] + [-1] * len(cs),
                    sten, kin))
    return out


def check(sol, kinds_expected):
    args = junction_args(sol)
    assert args, "no junctions to check"
    kinds = {a[0] for a in args}
    assert kinds_expected <= kinds, f"expected {kinds_expected} junctions, got {kinds}"
    worst = 0.0
    for kind, X, bet, sA0, c0, W, sg, sten, kin in args:
        Ja = sol._jn_jac(X, bet, sA0, c0, W, sg, sten, kin)
        Jf = fd_jacobian(sol, X, bet, sA0, c0, W, sg, sten, kin)
        scale = max(np.abs(Jf).max(), 1e-30)
        worst = max(worst, np.abs(Ja - Jf).max() / scale)
    # The h=1e-7 difference scheme carries its own truncation+roundoff error of order
    # 1e-7, so this bound tests the analytic form, not the reference.
    assert worst < 1e-4, f"analytic Jacobian disagrees with finite differences: {worst:.2e}"
    return worst


def test_jacobian_matches_fd_at_stenosis_junction(tmp_path):
    """n=2 with the lumped dp term, i.e. the ddp/dq contribution to column 0."""
    par, V, _ = single_vessel(tmp_path, severity=0.6, tau_rest=0.05, period=0.5)
    net = Network(V, par)
    # run_steady builds the Solver; take it apart rather than time-marching.
    Pin, Rtot = 100 * MMHG, 5e10
    i = net.segs[-1].i1
    R1 = par.rho * net.c0[i] / net.A0[i]
    R2 = Rtot - R1
    wk = {net.terminals[0]: dict(R1=R1, R2=R2, C=par.tau_rest / R2,
                                 Rtot=Rtot, Q_rest=0, vessel="V")}
    sol = Solver(net, par, wk, lambda t: Pin, par.period, Pin, verbose=False)
    assert check(sol, {"sten"}) < 1e-4


def test_jacobian_matches_fd_at_bifurcations():
    """n=3 bifurcations on a real tree, both junction_pressure conventions."""
    for conv in ("total", "static"):
        par = Params(junction_pressure=conv)
        V = load_tree(TREE1, par)
        net = Network(V, par)
        p_mean = 0.5 * (par.p_sys_mmhg + par.p_dia_mmhg) * MMHG
        wk = calibrate_outlets(net, par, p_mean, q_total=Q_TOTAL)
        sol = Solver(net, par, wk, lambda t: p_mean, par.period, p_mean, verbose=False)
        assert check(sol, {"bif"}) < 1e-4
