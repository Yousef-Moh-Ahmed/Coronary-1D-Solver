"""Command-line flags for the selectable outlet rule, state, blood properties, progress
and all-cycle waveforms -- shared by tools/solve_extracted.py and
coronary1d_rs/solve_native.py so the two stay identical. Every default reproduces the
behaviour before these flags existed (no new key in the output JSON, same numbers)."""
from dataclasses import fields

import numpy as np

from .outlet_rules import KimInputs, PIM_SCALING, RULES, STATES

_KIM_FLAGS = {  # flag -> KimInputs field
    "--co-l-min": "co_l_min", "--cor-fraction": "cor_fraction", "--map-pa": "map_pa",
    "--pout-left-pa": "pout_left_pa", "--pout-right-pa": "pout_right_pa",
    "--ccor-left": "ccor_left", "--ccor-right": "ccor_right", "--murray-x": "murray_x",
    "--kim-ra-frac": "ra_frac", "--kim-ram-frac": "ram_frac", "--kim-rv-frac": "rv_frac",
    "--kim-ca-frac": "ca_frac", "--kim-cim-frac": "cim_frac",
    "--outlet-avg-mm": "outlet_avg_mm",
}


def add_arguments(ap):
    d = KimInputs()
    g = ap.add_argument_group("outlet rule (default: unchanged solver rule)")
    g.add_argument("--outlet-rule", choices=RULES, default="default",
                   help="'default' = windkessel.calibrate_outlets (unchanged); "
                        "'ansys_kim2010' = ANSYS / SimVascular-tutorial rule after Kim "
                        "et al. 2010 (coronary outlets; see coronary1d/outlet_rules.py)")
    g.add_argument("--state", choices=STATES, default="hyperemia",
                   help="'hyperemia' (default, FFR) or 'rest' (no hyperemic scaling: "
                        "pressure ratios are Pd/Pa at rest, not FFR)")
    g.add_argument("--hyperemia-factor", type=float, default=None,
                   help="override Params.hyperemia_factor (default 0.24)")
    for flag, name in _KIM_FLAGS.items():
        g.add_argument(flag, type=float, default=None,
                       help=f"ansys_kim2010: {name} (default {getattr(d, name):g})")
    g.add_argument("--pim-scaling", choices=list(PIM_SCALING), default=None,
                   help="ansys_kim2010: Pim = scale x p_lv, left/right: 'solver' "
                        "(1.0/0.30, default) or 'simvascular' (1.5/0.5)")
    g.add_argument("--territory-json", metavar="PATH",
                   help="ansys_kim2010: {terminal: 'left'|'right'} for terminals whose "
                        "territory the branch names do not give")
    g.add_argument("--rho", type=float, default=None,
                   help="override blood density, kg/m3 (default 1060)")
    g.add_argument("--mu", type=float, default=None,
                   help="override blood viscosity, Pa.s (default 3.5e-3)")
    g.add_argument("--progress", action="store_true",
                   help="print PROGRESS lines and stream the solver output live")
    g.add_argument("--waves-all-cycles", action="store_true",
                   help="write every cycle's inlet/outlet waveforms ('waves_all')")
    g.add_argument("--outlets-json", metavar="PATH",
                   help="write the outlet values this solve uses (one row per terminal) "
                        "to PATH, before the time loop")
    g.add_argument("--params-json", metavar="PATH",
                   help="write every solver parameter of this solve (Params, defaults "
                        "and presets included) to PATH, before the time loop")
    g.add_argument("--setup-only", action="store_true",
                   help="stop before the time loop (with --outlets-json: a preview of "
                        "the outlets; no result is written)")


def kim_inputs(a):
    kw = {name: getattr(a, flag[2:].replace("-", "_"))
          for flag, name in _KIM_FLAGS.items()}
    kw = {k: v for k, v in kw.items() if v is not None}
    if a.pim_scaling:
        kw["pim_scaling"] = a.pim_scaling
    return KimInputs(**kw).validate()


def kim_flags_given(a):
    return [f for f in _KIM_FLAGS if getattr(a, f[2:].replace("-", "_")) is not None] \
        + (["--pim-scaling"] if a.pim_scaling else []) \
        + (["--territory-json"] if a.territory_json else [])


def params_overrides(a):
    out = {}
    if a.hyperemia_factor is not None:
        out["hyperemia_factor"] = a.hyperemia_factor
    if a.rho is not None:
        out["rho"] = a.rho
    if a.mu is not None:
        out["mu"] = a.mu
    return out


def check(a, bc_json=None, outlet=None):
    """Error message for an invalid combination, or None."""
    if a.outlet_rule == "ansys_kim2010":
        if bc_json:
            return "--outlet-rule ansys_kim2010 cannot be combined with --bc-json"
        if outlet == "rcr":
            return "--outlet-rule ansys_kim2010 sets coronary outlets; not with --outlet rcr"
    else:
        given = kim_flags_given(a)
        if given:
            return f"{', '.join(given)} need --outlet-rule ansys_kim2010"
    if bc_json and (a.state != "hyperemia" or a.hyperemia_factor is not None):
        return ("--state / --hyperemia-factor cannot be combined with --bc-json (the case "
                "file's values are used as written)")
    return None


def result_keys(a, par, kim=None):
    """Keys added to --out-json only when a non-default flag was used."""
    out = {}
    if a.outlet_rule != "default":
        out["outlet_rule"] = a.outlet_rule
    if a.state != "hyperemia":
        out["state"] = a.state
    if a.hyperemia_factor is not None:
        out["hyperemia_factor"] = par.hyperemia_factor
    if a.rho is not None or a.mu is not None:
        out["blood"] = {"rho": par.rho, "mu": par.mu}
    if kim is not None:
        inp, res, vals = kim
        out["rule_inputs"] = {f.name: getattr(inp, f.name) for f in fields(inp)}
        out["territories"] = {T: {k: v for k, v in d.items()}
                              for T, d in res["territories"].items()}
        out["outlet_values"] = {n: {k: o[k] for k in ("territory", "r_mm", "Ra", "Ram",
                                                       "Rv", "Ca", "Cim", "pim_scale",
                                                       "Q_m3_s")}
                                for n, o in vals.items()}
        out["hyperemia_factor_applied"] = (None if a.state == "rest"
                                           else par.hyperemia_factor)
    return out


def write_outlets(path, a, wk, net, par, p_mean, T, q_total=None, bc_rows=None,
                  kim=None):
    """--outlets-json: the outlet values handed to the time loop, per terminal vessel.
    Coronary outlets: Ra, Ram, Rv [Pa.s/m3], Ca, Cim [m3/Pa], pim_scale; RCR outlets: R1,
    R2 [Pa.s/m3], C [m3/Pa]. Writes nothing else and changes nothing."""
    import json
    import os
    from .params import MMHG
    keys = ("Ra", "Ram", "Rv", "Ca", "Cim", "pim_scale", "R1", "R2", "C", "Rtot",
            "territory", "cap", "hyperemia_achieved")
    rows = {}
    for s in net.terminals:
        d = wk[s]
        e = {k: (d[k] if isinstance(d[k], str) else float(d[k]))
             for k in keys if k in d and d[k] is not None}
        if "Q_rest" in d:
            e["Q_rest_ml_s"] = float(d["Q_rest"]) * 1e6
        rows[net.segs[s].vessel] = e
    doc = {"outlet_model": par.outlet_model,
           "outlet_rule": ("case_bc" if bc_rows is not None else a.outlet_rule),
           "state": (None if bc_rows is not None else a.state),
           "hyperemia_factor": float(par.hyperemia_factor),
           "p_mean_mmhg": float(p_mean / MMHG), "period_s": float(T),
           "p_venous_mmhg": float(par.p_venous_mmhg),
           "q_total_rest_ml_s": (None if q_total is None else float(q_total) * 1e6),
           "outlets": rows}
    if kim is not None:
        doc["territories"] = {k: dict(v) for k, v in kim[1]["territories"].items()}
    if bc_rows is not None:
        doc["bc_pairing"] = [{k: e[k] for k in ("vessel", "cap", "distance_mm",
                                                "limit_mm", "ok")} for e in bc_rows]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(doc, f, indent=1)
    print(f"outlet values written to {path}")


def write_params(a, par):
    """--params-json: every Params field this solve runs with (defaults, presets,
    overrides), as JSON. Nothing without the flag."""
    path = getattr(a, "params_json", None)
    if not path:
        return
    import json
    with open(path, "w") as f:
        json.dump(_params_doc(par), f, indent=1)
    print(f"solver parameters written to {path}")


def _params_doc(par):
    """Params as JSON: numbers, strings, booleans, dicts and lists only."""
    import dataclasses

    def conv(v):
        if isinstance(v, dict):
            return {str(k): conv(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [conv(x) for x in v]
        if isinstance(v, (bool, str)) or v is None:
            return v
        try:
            return float(v) if not isinstance(v, int) else v
        except (TypeError, ValueError):
            return str(v)
    return {f.name: conv(getattr(par, f.name)) for f in dataclasses.fields(par)}


def waves_all(res, net):
    """Every cycle's inlet/outlet waveforms for the output JSON (absolute time, s;
    pressure mmHg; flow mL/s), or None when the run did not keep them."""
    ra = res.get("rec_all")
    if not ra or len(ra["t"]) == 0:
        return None
    from .params import MMHG
    return dict(t=np.asarray(ra["t"]).tolist(),
                cycle_start=np.asarray(ra["cycle_start"]).tolist(),
                pa_mmhg=(np.asarray(ra["pa"]) / MMHG).tolist(),
                roots=[net.segs[s].vessel for s in net.roots],
                terminals=[net.segs[s].vessel for s in net.terminals],
                qin_ml_s=(np.asarray(ra["qin"]) * 1e6).tolist(),
                qout_ml_s=(np.asarray(ra["qout"]) * 1e6).tolist(),
                pout_mmhg=(np.asarray(ra["pout"]) / MMHG).tolist())
