"""Shared fixtures.

Expensive solves are session-scoped: the tree_1 rest+hyperemia case backs four
separate assertions and takes ~1 min, so it must not re-run per test.
"""
import json
import os

import pytest

from coronary1d import Params, Network, load_tree, run_case
from coronary1d.params import MMHG
from coronary1d.solver import Solver

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(REPO, "examples")
TREE1 = os.path.join(EXAMPLES, "tree_1.json")

# mean of examples/inlet.csv; the value every committed result was produced with
Q_TOTAL = 6.05e-6


def write_tree(tmp_path, items, name="tree.json"):
    p = tmp_path / name
    p.write_text(json.dumps({"vessels": items}))
    return str(p)


def single_vessel(tmp_path, severity=0.0, r0=1.5e-3, r1=1.3e-3, L=0.04,
                  sten_len_cm=1.0, **par_kw):
    """One tapered vessel, optionally with a cosine stenosis carved into it.

    Short tau_rest/period keep the steady-state tests cheap; they are not
    physiological and must not be used for FFR assertions.
    """
    it = dict(name="V", parent=None, length_cm=L * 100,
              r0_cm=r0 * 100, r_end_cm=r1 * 100)
    if severity:
        it["stenosis"] = dict(severity=severity, position=0.5, length_cm=sten_len_cm)
    par = Params(**par_kw)
    return par, load_tree(write_tree(tmp_path, [it]), par), it


def run_steady(par, V, Pin=100 * MMHG, Rtot=5e10):
    """Drive a single-vessel tree with constant inlet pressure to steady state."""
    net = Network(V, par)
    i = net.segs[-1].i1
    Zc = par.rho * net.c0[i] / net.A0[i]
    R1 = Zc
    R2 = Rtot - R1
    wk = {net.terminals[0]: dict(R1=R1, R2=R2, C=par.tau_rest / R2,
                                 Rtot=Rtot, Q_rest=0, vessel="V")}
    sol = Solver(net, par, wk, lambda t: Pin, par.period, Pin, verbose=False)
    return net, sol.run(), Rtot, Pin


@pytest.fixture(scope="session")
def tree1_case():
    """tree_1 with both rest and hyperemia solved. Shared by the tree-level tests."""
    par = Params()
    V = load_tree(TREE1, par)
    case = run_case(V, par, q_total=Q_TOTAL, verbose=False)
    return par, V, case


@pytest.fixture(scope="session")
def steady_healthy(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("steady_healthy")
    par, V, it = single_vessel(tmp, tau_rest=0.05, period=0.5)
    net, res, Rtot, Pin = run_steady(par, V)
    return par, V, it, net, res, Rtot, Pin
