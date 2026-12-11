"""coronary1d.outlet_rules: the ANSYS / Kim 2010 outlet rule, territories, case-BC export.

Reference (a): Jana's real ANSYS patient case ("UI png/final_panel_values.txt", the
5-element coronary panel, values rounded to 5 significant figures). Inputs of that case:
CO 9.2233e-5 m3/s (5.534 L/min), coronary fraction 0.04, MAP 12442 Pa, P_out 667 Pa left /
800 Pa right, C_cor 3.6e-10 left / 2.5e-10 right, Murray x 2.6. The aortic row and the
"P init / Pa init / Pim init / Pout init" columns are not outlet parameters and are not used.

The panel has no outlet areas. The rule only uses area RATIOS, so they are recovered:
  * within a territory: A_i proportional to Ca_i (C_i = A_i / sum A * C_cor)
  * left/right: from the territory flow split, sum A_L / sum A_R = (Q_L / Q_R)^(2/x),
    with Q_T the sum of the panel's per-outlet Q init over that territory.
Which checks that makes INDEPENDENT and which CIRCULAR is stated at each check.
"""
import json
import math
import os

import numpy as np
import pytest

from coronary1d.outlet_rules import (KimInputs, TerritoryError, apply_state,
                                     assign_territories, export_case_bc, kim2010,
                                     outlet_radius_mm, territory_of)

# zone: (Ra, Ra_micro, Rv, Ca, Cim, Q init) -- SI, copied from final_panel_values.txt
PANEL = {
    "rca": (7.7458e+09, 1.2587e+10, 3.8729e+09, 1.1008e-11, 8.9067e-11, 4.8096e-07),
    "rma": (9.4070e+09, 1.5286e+10, 4.7035e+09, 9.4801e-12, 7.6702e-11, 3.9603e-07),
    "lad": (4.0574e+09, 6.5933e+09, 2.0287e+09, 1.2371e-11, 1.0009e-10, 9.2867e-07),
    "pda": (1.3923e+10, 2.2626e+10, 6.9617e+09, 7.0116e-12, 5.6730e-11, 2.6757e-07),
    "d1":  (7.9431e+09, 1.2908e+10, 3.9716e+09, 7.3789e-12, 5.9702e-11, 4.7437e-07),
    "lcx": (9.5772e+09, 1.5563e+10, 4.7886e+09, 6.3899e-12, 5.1700e-11, 3.9344e-07),
    "om1": (1.8239e+10, 2.9639e+10, 9.1196e+09, 3.8930e-12, 3.1498e-11, 2.0659e-07),
    "om2": (1.6616e+10, 2.7000e+10, 8.3078e+09, 4.1825e-12, 3.3840e-11, 2.2677e-07),
    "lca": (1.1964e+10, 1.9442e+10, 5.9822e+09, 5.3845e-12, 4.3566e-11, 3.1493e-07),
}
LEFT = ("lad", "d1", "lcx", "om1", "om2", "lca")
RIGHT = ("rca", "rma", "pda")
RTOL_PANEL = 5e-4          # half a unit in the 4th significant figure
INP = KimInputs(co_l_min=9.2233e-5 * 6e4, cor_fraction=0.04, map_pa=12442.0,
                pout_left_pa=667.0, pout_right_pa=800.0, ccor_left=3.6e-10,
                ccor_right=2.5e-10, murray_x=2.6)


def _panel_outlets():
    x2 = INP.murray_x / 2
    qL = sum(PANEL[n][5] for n in LEFT)
    qR = sum(PANEL[n][5] for n in RIGHT)
    sumA = {"left": (qL / qR) ** (1 / x2), "right": 1.0}     # arbitrary common scale
    out = {}
    for T, names in (("left", LEFT), ("right", RIGHT)):
        sca = sum(PANEL[n][3] for n in names)
        for n in names:
            out[n] = dict(territory=T, area_m2=1e-6 * sumA[T] * PANEL[n][3] / sca)
    return out


@pytest.fixture(scope="module")
def panel():
    return kim2010(_panel_outlets(), INP)


def _rel(a, b):
    return abs(a - b) / abs(b)


def test_panel_resistances_independent(panel):
    """INDEPENDENT of the R columns: Ra, Ram, Rv come from CO, fraction, MAP, P_out,
    Murray x, the 0.32/0.52/0.16 split and the area ratios (from Ca and the flow split).
    A wrong exponent, R_cor formula, per-outlet distribution or split fails this."""
    worst = 0.0
    for n, ref in PANEL.items():
        o = panel["outlets"][n]
        for k, i in (("Ra", 0), ("Ram", 1), ("Rv", 2)):
            e = _rel(o[k], ref[i])
            worst = max(worst, e)
            assert e <= RTOL_PANEL, f"{n} {k}: rule {o[k]:.5e} vs ANSYS {ref[i]:.5e} (rel {e:.2e})"
    print(f"\nworst Ra/Ram/Rv relative error vs ANSYS panel: {worst:.2e}")


def test_panel_flow_distribution_independent(panel):
    """INDEPENDENT within each territory: areas come from Ca, the per-outlet Q init
    column is not used for them, so Q_i = Q_T A_i^(x/2) / sum A^(x/2) checks the Murray
    exponent. (Each territory's TOTAL Q is circular: it set the left/right area ratio.)
    Q_cor = fraction x CO is independent."""
    for n, ref in PANEL.items():
        assert _rel(panel["outlets"][n]["Q_m3_s"], ref[5]) <= RTOL_PANEL, n
    assert _rel(panel["Q_cor_m3_s"], sum(r[5] for r in PANEL.values())) <= RTOL_PANEL


def test_panel_compliance_partly_circular(panel):
    """CIRCULAR for the distribution of Ca within a territory (the areas were taken from
    Ca). What it still checks independently: C_cor,T and the 0.11 split (sum Ca_T =
    0.11 C_cor,T), and Cim = 0.89/0.11 Ca against the Cim column (not used for areas)."""
    for n, ref in PANEL.items():
        o = panel["outlets"][n]
        assert _rel(o["Ca"], ref[3]) <= RTOL_PANEL, n           # circular (distribution)
        assert _rel(o["Cim"], ref[4]) <= RTOL_PANEL, n          # Cim column independent
    for T, names, cc in (("left", LEFT, 3.6e-10), ("right", RIGHT, 2.5e-10)):
        assert _rel(sum(PANEL[n][3] for n in names), 0.11 * cc) <= RTOL_PANEL


def test_parallel_resistance_equals_territory_rcor(panel):
    """(b) Outlets of a territory are in parallel: 1 / sum(1/R_i) == R_cor,T."""
    for d in panel["territories"].values():
        R = [panel["outlets"][n]["R"] for n in d["names"]]
        par = 1.0 / sum(1.0 / r for r in R)
        assert _rel(par, d["R_cor"]) < 1e-12
        # also Ra+Ram+Rv = R_i, so the 5-element outlets add up the same way
        tot = [sum(panel["outlets"][n][k] for k in ("Ra", "Ram", "Rv")) for n in d["names"]]
        assert _rel(1.0 / sum(1.0 / r for r in tot), d["R_cor"]) < 1e-12
        assert _rel(d["R_cor"], (INP.map_pa - d["P_out_pa"]) / d["Q_m3_s"]) < 1e-14


def test_parallel_on_random_tree():
    rng = np.random.default_rng(3)
    outs = {f"o{k}": dict(territory="left" if k < 5 else "right",
                          area_m2=math.pi * (rng.uniform(0.4, 1.5) * 1e-3) ** 2)
            for k in range(8)}
    res = kim2010(outs, KimInputs())
    for d in res["territories"].values():
        R = [res["outlets"][n]["R"] for n in d["names"]]
        assert _rel(1.0 / sum(1.0 / r for r in R), d["R_cor"]) < 1e-12
        C = sum(res["outlets"][n]["C"] for n in d["names"])
        assert _rel(C, d["C_cor"]) < 1e-12
    assert _rel(sum(d["Q_m3_s"] for d in res["territories"].values()),
                5.0 * 0.04 / 60e3) < 1e-14


def test_hyperemia_scales_three_resistances_only(panel):
    hyp = apply_state(panel, "hyperemia", 0.24)
    rest = apply_state(panel, "rest", 0.24)
    for n, o in panel["outlets"].items():
        for k in ("Ra", "Ram", "Rv"):
            assert hyp[n][k] == pytest.approx(0.24 * o[k], rel=1e-15)
            assert rest[n][k] == o[k]
        for k in ("Ca", "Cim"):
            assert hyp[n][k] == o[k] and rest[n][k] == o[k]
    with pytest.raises(ValueError):
        apply_state(panel, "stress", 0.24)


def test_territory_from_names():
    items = [dict(name="LM", parent=None), dict(name="LAD_prox", parent="LM"),
             dict(name="D1", parent="LAD_prox"), dict(name="LAD_dist", parent="LAD_prox"),
             dict(name="LCx_prox", parent="LM"), dict(name="OM2", parent="LCx_prox"),
             dict(name="PDA", parent="LCx_prox"),            # left-dominant PDA
             dict(name="RCA_prox", parent=None), dict(name="AM1", parent="RCA_prox"),
             dict(name="RCA_dist", parent="RCA_prox"), dict(name="PL", parent="RCA_dist")]
    t = assign_territories(items)
    assert t == {"D1": "left", "LAD_dist": "left", "OM2": "left", "PDA": "left",
                 "AM1": "right", "PL": "right"}


def test_unknown_territory_is_reported_not_guessed():
    items = [dict(name="Tree1_Root", parent=None), dict(name="Tree1_Main", parent="Tree1_Root"),
             dict(name="Tree1_Branch1", parent="Tree1_Root"),
             dict(name="RCA", parent=None)]
    with pytest.raises(TerritoryError) as e:
        assign_territories(items)
    assert sorted(e.value.unknown) == ["Tree1_Branch1", "Tree1_Main"]
    ok = assign_territories(items, {"Tree1_Main": "left", "Tree1_Branch1": "right"})
    assert ok["Tree1_Main"] == "left" and ok["RCA"] == "right"
    assert territory_of("rma", {}) is None          # the panel's 'rma' is not decisive
    assert territory_of("pda", {}) is None


def test_outlet_radius_mean_over_last_mm():
    # 10 mm vessel, radius 2.0 -> 1.0 mm linearly: mean over the last 3 mm = 1.15 mm
    it = dict(name="v", length_cm=1.0, radius_profile_cm=list(np.linspace(0.2, 0.1, 101)))
    assert outlet_radius_mm(it, 3.0) == pytest.approx(1.15, rel=1e-12)
    assert outlet_radius_mm(it, 50.0) == pytest.approx(1.5, rel=1e-12)   # whole vessel


def test_inputs_validated():
    with pytest.raises(ValueError):
        KimInputs(ra_frac=0.5).validate()
    with pytest.raises(ValueError):
        KimInputs(pout_left_pa=20000.0).validate()
    with pytest.raises(ValueError):
        KimInputs(pim_scaling="other").validate()


@pytest.mark.parametrize("state", ["hyperemia", "rest"])
def test_export_case_bc_roundtrip(tmp_path, panel, state):
    """export_case_bc writes a file case_bc.load_case_bc accepts, with the values given,
    'hyperemia': false (no further scaling), and 'state' naming the actual state."""
    from coronary1d import Params
    from coronary1d.case_bc import load_case_bc
    vals = apply_state(panel, state, 0.24)
    items, k = [], 0
    for n, o in vals.items():
        o["r_mm"] = math.sqrt(o["area_m2"] / math.pi) * 1e3
        items.append(dict(name=n, parent=None, _centerline_mm=[[0, 0, 0], [k * 10.0, 5.0, 1.0]]))
        k += 1
    par = Params()
    path = export_case_bc(str(tmp_path), "panel", items, vals, par, state,
                          dict(kind="generic"), rule_inputs=INP, h=0.24)
    bc = load_case_bc(path)
    assert bc["state"] == state and bc["hyperemia"] is False
    assert sorted(bc["curve_names"]) == ["left", "right"]
    assert abs(bc["period_s"] - par.period) < 1e-12
    by = {o["cap"]: o for o in bc["outlets"]}
    for n, o in vals.items():
        for key in ("Ra", "Ram", "Rv", "Ca", "Cim"):
            assert by[n][key] == o[key]
        assert by[n]["pim"] == o["territory"]
    raw = json.load(open(path))
    assert raw["outlet_rule"] == "ansys_kim2010"
    assert raw["hyperemia_factor_applied"] == (None if state == "rest" else 0.24)
    assert raw["rule_inputs"]["murray_x"] == 2.6
    # inlet CSV reproduces the synthetic waveform's mean (what the solver would use)
    from coronary1d.waveforms import aortic_pressure_fun
    _f, T, m = aortic_pressure_fun(par, None)
    assert bc["inlet"]["mean_mmhg"] * 133.322 == pytest.approx(m, rel=1e-9)
    # Pim curve = pim_scale * p_lv: left 1.0, right 0.30 (solver scaling)
    assert bc["curves"]["right"]["max_pa"] == pytest.approx(0.30 * 120 * 133.322, rel=1e-3)
