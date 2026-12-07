"""Numerics for measured geometry (params.MEASURED_GEOMETRY), validated against 3D with
tools/validate_3d.py. These tests pin the mechanisms; the 3D numbers are in params.py.
"""
import math

import numpy as np

from coronary1d import Network, Params, load_tree
from coronary1d.geometry import _trapz
from coronary1d.params import MEASURED_GEOMETRY, MMHG

from conftest import TREE1, run_steady, single_vessel, write_tree


def test_preset_is_valid_and_off_by_default():
    """The preset names real Params fields, and the defaults (which the committed
    baselines were recorded with) keep every new mechanism off."""
    par = Params(**MEASURED_GEOMETRY)
    for k, v in MEASURED_GEOMETRY.items():
        assert getattr(par, k) == v
    d = Params()
    assert (d.pde_smooth_len, d.taper_step, d.friction_zeta, d.inlet_pressure,
            d.char_source, d.pde_keep_ectasia) == (0.0, 0.0, 2.0, "static", False, False)
    net = Network(load_tree(TREE1, d), d)
    assert {j["kind"] for j in net.junctions} <= {"sten", "bif"}


def test_zeta_friction_scales_vessel_resistance(tmp_path):
    """friction -2(zeta+2) pi nu q/A: at steady state the vessel's own resistance
    (pressure drop / flow, uniform radius so no Bernoulli term) scales by (zeta+2)/4,
    and zeta=2 is Poiseuille."""
    R = {}
    for zeta in (2.0, 9.0):
        par, V, _ = single_vessel(tmp_path, r0=0.5e-3, r1=0.5e-3, tau_rest=0.05,
                                  period=0.5, friction_zeta=zeta)
        net, res, Rtot, Pin = run_steady(par, V, Rtot=1e11)
        i0, i1 = net.segs[0].i0, net.segs[-1].i1
        Q = res["rec"]["qout"][:, 0].mean()
        R[zeta] = (res["p_mean"][i0] - res["p_mean"][i1]) / Q
        Rp = 8 * par.mu * V["V"].length / (math.pi * V["V"].r_a ** 4)
        assert abs(R[zeta] / ((zeta + 2) / 4 * Rp) - 1) < 0.05, (zeta, R[zeta] / Rp)
    assert abs(R[9.0] / R[2.0] / 2.75 - 1) < 0.02, R[9.0] / R[2.0]


def _steep_vessel(tmp_path, **kw):
    """An aneurysm outflow (VMR 0069's LAD shape): r 2.0 mm for 30 mm, then down to
    0.6 mm over ~6 mm. Its own profile is the healthy reference, so no lumped lesion
    is cut -- the PDE must carry the whole taper."""
    x = np.linspace(0.0, 4.0, 161)                                   # cm
    r = (0.06 + 0.14 / (1 + np.exp((x - 3.3) / 0.1))).tolist()       # cm
    it = dict(name="V", parent=None, length_cm=4.0, radius_profile_cm=r,
              reference_radius_profile_cm=r)
    par = Params(tau_rest=0.05, period=0.5, **kw)
    return par, load_tree(write_tree(tmp_path, [it]), par)


def _analytic_q(par, v, Rtot, Pin):
    """Steady rigid-tube flow: Poiseuille along the profile + Bernoulli end to end."""
    from scipy.optimize import brentq
    x = np.linspace(0, v.length, 4001)
    Rv = 8 * par.mu / math.pi * _trapz(np.interp(x, v.x_prof, v.r_prof) ** -4, x)
    a1, a2 = math.pi * v.r_prof[0] ** 2, math.pi * v.r_prof[-1] ** 2
    f = lambda q: (Pin - par.p_venous_mmhg * MMHG - q * (Rtot + Rv)        # noqa: E731
                   - 0.5 * par.rho * q * q * (1 / a2 ** 2 - 1 / a1 ** 2))
    return brentq(f, 0.0, 1e-3)


def test_steep_taper_is_refined_not_cut(tmp_path):
    """taper_step refines the cells of a steep segment; it adds no segments or
    junctions, and a mild vessel is untouched."""
    par, V = _steep_vessel(tmp_path, taper_step=0.1)
    net = Network(V, par)
    off = Network(V, Params(tau_rest=0.05, period=0.5))
    assert len(net.segs) == len(off.segs) == 1 and not net.junctions
    assert net.segs[0].n > 4 * off.segs[0].n
    lnr = np.log(np.sqrt(net.A0 / math.pi))
    assert np.abs(np.diff(lnr)).max() < 0.1 + 1e-9
    mild = Params(taper_step=0.1)
    t1 = Network(load_tree(TREE1, mild), mild)
    t0 = Network(load_tree(TREE1, Params()), Params())
    assert [s.n for s in t1.segs] == [s.n for s in t0.segs]


def test_steep_taper_steady_flow_matches_analytic(tmp_path):
    """The defect, and the fix. At 2 mm cells the taper term mis-integrates the steep
    outflow: pressure RISES along the narrowing vessel and the flow is 34% too high
    (measured). Refined, flow is within the wall-distension difference (~2%) of the
    rigid analytic value and inlet = outlet."""
    Rtot, Pin = 1e10, 100 * MMHG
    par, V = _steep_vessel(tmp_path)
    q_ex = _analytic_q(par, V["V"], Rtot, Pin)
    _, res, _, _ = run_steady(par, V, Rtot=Rtot, Pin=Pin)
    assert res["rec"]["qout"][:, 0].mean() / q_ex - 1 > 0.15          # the defect
    par, V = _steep_vessel(tmp_path, taper_step=0.1)
    net, res, _, _ = run_steady(par, V, Rtot=Rtot, Pin=Pin)
    Q = res["rec"]["qout"][:, 0].mean()
    assert abs(Q / q_ex - 1) < 0.04, Q / q_ex
    assert abs(res["q_mean"][net.segs[0].i0] / Q - 1) < 0.005
    assert res["p_mean"][net.segs[0].i0] > res["p_mean"][net.segs[0].i1]


def _mild_vessel(tmp_path, **kw):
    """r 2.0 -> 1.0 mm linearly over 40 mm: a mild taper the 2 mm cells resolve."""
    x = np.linspace(0.0, 4.0, 81)
    r = (0.2 - 0.025 * x).tolist()
    it = dict(name="V", parent=None, length_cm=4.0, radius_profile_cm=r,
              reference_radius_profile_cm=r)
    par = Params(tau_rest=0.05, period=0.5, **kw)
    return par, load_tree(write_tree(tmp_path, [it]), par)


def test_char_source_balances_mass_at_segment_ends(tmp_path):
    """Without the source term along the end characteristics, the inlet node's mean flow
    differs from the outlet's by ~2.4% on a mild taper (and 12-19% on extracted trees);
    with it, inlet = outlet and the pressure drop matches the analytic value."""
    Rtot, Pin = 1e10, 100 * MMHG
    imb, dp = {}, {}
    for cs in (False, True):
        par, V = _mild_vessel(tmp_path, char_source=cs)
        net, res, _, _ = run_steady(par, V, Rtot=Rtot, Pin=Pin)
        Q = res["rec"]["qout"][:, 0].mean()
        imb[cs] = res["q_mean"][net.segs[0].i0] / Q - 1
        dp[cs] = (res["p_mean"][net.segs[0].i0] - res["p_mean"][net.segs[0].i1]) / MMHG
        if cs:
            assert abs(Q / _analytic_q(par, V["V"], Rtot, Pin) - 1) < 0.01
    assert abs(imb[False]) > 0.01                    # the defect
    assert abs(imb[True]) < 0.002, imb
    assert abs(dp[True]) < abs(dp[False]), dp


def test_pde_keeps_aneurysm_not_flare():
    """pde_keep_ectasia: the PDE follows the measured lumen over a bulge that reaches
    1.5x the reference (an aneurysm), but not over a junction flare (<1.5x), and the
    result is continuous at the bulge ends."""
    from coronary1d.geometry import _keep_aneurysms
    x = np.linspace(0, 1, 201)
    ref = np.full_like(x, 1.0)
    r = ref.copy()
    r += 2.0 * np.exp(-((x - 0.3) / 0.05) ** 2)      # aneurysm, 3x
    r += 0.3 * np.exp(-((x - 0.8) / 0.03) ** 2)      # flare, 1.3x
    out = _keep_aneurysms(r, ref)
    a = np.abs(x - 0.3) < 0.1
    f = np.abs(x - 0.8) < 0.1
    assert np.allclose(out[a], r[a]) and np.allclose(out[f], ref[f])
    assert np.abs(np.diff(out)).max() <= np.abs(np.diff(r)).max() + 1e-12
