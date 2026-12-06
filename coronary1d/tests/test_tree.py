"""Tree-level conservation and calibration checks on examples/tree_1.json."""
import numpy as np
import pytest

from coronary1d import Params, load_tree, run_case, summarize

from conftest import Q_TOTAL, TREE1


@pytest.mark.parametrize("tag", ["rest", "hyperemia"])
def test_tree_mass_balance(tree1_case, tag):
    """Total inflow at the three ostia matches total outflow at the terminals."""
    _, _, case = tree1_case
    rec = case[tag]["rec"]
    qi = rec["qin"].mean(0).sum()
    qo = rec["qout"].mean(0).sum()
    assert abs(qi / qo - 1) < 0.015, f"{tag}: in {qi * 1e6:.3f} / out {qo * 1e6:.3f} mL/s"


def test_murray_flow_split_reproduced_at_rest(tree1_case):
    """The solved resting outlet flows match the flow split the calibration prescribed.

    This is the check that the windkessel calibration and the PDE agree — if the
    epicardial drop were mis-subtracted, the split would come out skewed.
    """
    _, _, case = tree1_case
    expected = np.array([case["wk_rest"][s]["Q_rest"] for s in case["net"].terminals])
    got = case["rest"]["rec"]["qout"].mean(0)
    dev = np.max(np.abs(got / expected - 1))
    assert dev < 0.03, f"max deviation {dev * 100:.1f}%"


def test_hyperemic_flow_reserve(tree1_case):
    """CFR should land near 1/hyperemia_factor = 1/0.24 = 4.17."""
    par, _, case = tree1_case
    rest = case["rest"]["rec"]["qout"].mean(0).sum()
    hyp = case["hyperemia"]["rec"]["qout"].mean(0).sum()
    ratio = hyp / rest
    assert 3.5 < ratio < 4.5, f"CFR = {ratio:.2f} (requested 1/{par.hyperemia_factor})"


def test_hyperemia_factor_actually_achieved(tree1_case):
    """Guard against silent r1_cap / R2-floor clamping.

    R1 = min(Zc, r1_cap*Rtot) is not scaled at hyperemia, so on a thin terminal with
    high characteristic impedance the R2 floor can bind and quietly weaken the
    resistance reduction. hyperemic() records what was actually achieved; assert it.
    """
    par, _, case = tree1_case
    achieved = np.array([d["hyperemia_achieved"] for d in case["wk_hyp"].values()])
    worst = achieved.max()
    assert worst <= par.hyperemia_factor * 1.01, (
        f"R2 floor clamped: achieved {worst:.4f} vs requested {par.hyperemia_factor:.4f} "
        f"on at least one terminal — lower par.r1_cap")


@pytest.mark.slow
def test_grid_convergence():
    """FFR must be converged in dx at the 2 mm default.

    Establishes the discretisation component of the ~0.008 FFR numerical floor; see
    PLAN.md section 1. Three full tree solves, so it is marked slow.
    """
    out = []
    for dx in (3e-3, 2e-3, 1e-3):
        par = Params(dx=dx)
        V = load_tree(TREE1, par)
        case = run_case(V, par, q_total=Q_TOTAL, do_rest=False, verbose=False)
        S = summarize(case, par, V)["vessels"]
        out.append([S[n]["ffr_distal"]
                    for n in ("RCA_b1", "RCA_b2", "LAD_b1", "RCA_b1_d1")])
    out = np.array(out)
    fine = np.abs(out[1] - out[2]).max()
    coarse = np.abs(out[0] - out[2]).max()
    assert fine < 0.005 and coarse < 0.01, (
        f"max |FFR(2mm)-FFR(1mm)| = {fine:.4f}, |FFR(3mm)-FFR(1mm)| = {coarse:.4f}")
