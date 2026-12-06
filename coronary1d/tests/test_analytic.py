"""Single-vessel checks against closed-form solutions.

These are the load-bearing tests: they compare against algebra, not against a
previous run, so they catch a wrong discretisation rather than just a changed one.
Tolerances are the originals from the pre-pytest validate.py — do not loosen them
to make a change pass.
"""
import math

import numpy as np
import pytest

from coronary1d import Params, load_tree, run_case, summarize
from coronary1d.geometry import _synthetic_profile, _trapz
from coronary1d.params import MMHG

from conftest import run_steady, single_vessel, write_tree


def test_steady_poiseuille_with_rcr(steady_healthy):
    """Q = (Pin - Pv) / (Rtot + R_vessel) for a tapered vessel at steady state."""
    par, V, _, net, res, Rtot, Pin = steady_healthy
    v = V["V"]
    r = np.linspace(v.r_a, v.r_b, 400)
    Rv = 8 * par.mu / math.pi * _trapz(1 / r ** 4, np.linspace(0, v.length, 400))
    Qex = (Pin - par.p_venous_mmhg * MMHG) / (Rtot + Rv)
    Q = res["rec"]["qout"][:, 0].mean()
    assert abs(Q / Qex - 1) < 0.01, (
        f"Q={Q * 1e6:.4f} vs analytic {Qex * 1e6:.4f} mL/s ({(Q / Qex - 1) * 100:+.2f}%)")


def test_steady_mass_conservation(steady_healthy):
    """Inlet-node flow matches outlet flow. 2% allows the 1st-order boundary-node error."""
    _, _, _, net, res, _, _ = steady_healthy
    Q = res["rec"]["qout"][:, 0].mean()
    inlet = res["q_mean"][net.segs[0].i0]
    assert abs(inlet / Q - 1) < 0.02, f"inlet {inlet * 1e6:.4f} vs outlet {Q * 1e6:.4f} mL/s"


@pytest.mark.parametrize("severity", [0.5, 0.7])
def test_steady_stenosis_against_young_tsai(tmp_path, severity):
    """Pin - Pv = Q(Rtot + Rv_full) + kt*Q^2 — the analytic quadratic root.

    Rv is integrated over the *carved* profile, so this simultaneously checks that
    the lumped element supplies exactly the excess loss and nothing more.
    """
    par, V, it = single_vessel(tmp_path, severity=severity, tau_rest=0.05, period=0.5)
    net, res, Rtot, Pin = run_steady(par, V)

    x, rr = _synthetic_profile(it, V["V"].length,
                               it["r0_cm"] * 1e-2, it["r_end_cm"] * 1e-2, n=4000)
    Rv = 8 * par.mu / math.pi * _trapz(1 / rr ** 4, x)
    st = V["V"].stenoses[0]
    Aref, Amin = math.pi * st.r_ref ** 2, math.pi * st.r_min ** 2
    kt = par.rho * par.kt / (2 * Aref ** 2) * (Aref / Amin - 1) ** 2

    a, b, c = kt, Rtot + Rv, -(Pin - par.p_venous_mmhg * MMHG)
    Qex = (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)
    Q = res["rec"]["qout"][:, 0].mean()
    assert abs(Q / Qex - 1) < 0.02, (
        f"DR={st.dr * 100:.0f}%: Q={Q * 1e6:.4f} vs analytic {Qex * 1e6:.4f} mL/s "
        f"({(Q / Qex - 1) * 100:+.2f}%)")


def test_ffr_decreases_with_severity(tmp_path):
    """Pulsatile, RCR outlet. Monotonicity is the weakest useful property here —
    there is no closed form, but a sign error or a mis-scaled lumped term breaks it."""
    ffr = []
    for sev in (0.0, 0.5, 0.7, 0.85):
        par = Params()
        it = dict(name="V", parent=None, length_cm=4.0, r0_cm=0.15, r_end_cm=0.13)
        if sev:
            it["stenosis"] = dict(severity=sev, position=0.5, length_cm=1.2)
        V = load_tree(write_tree(tmp_path, [it], f"sev{sev}.json"), par)
        case = run_case(V, par, q_total=1.0e-6, do_rest=False, verbose=False)
        ffr.append(summarize(case, par, V)["vessels"]["V"]["ffr_distal"])

    pretty = ", ".join(f"{x:.3f}" for x in ffr)
    assert all(np.diff(ffr) < 0), f"FFR not monotonic for DR 0/50/70/85%: {pretty}"
