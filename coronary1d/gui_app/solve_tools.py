"""Solve-tab helpers with no Qt in them (tests import them).

The solve always runs as a subprocess: coronary1d_rs/solve_native.py when the Rust
binary is built, else tools/solve_extracted.py -- the same choice stl_viewer makes
(_solver_script). With the Solver-default rule, generic inlet and no edits, the command
is stl_viewer's (--flow-from-calibre, --min/--max-cycles) plus output-only flags
(--progress, --waves-all-cycles, --outlets-json), which change no number."""
import json
import math
import os
import shutil
import sys

from .stl_tools import ROOT, TREES_DIR

MMHG = 133.322
RULE_KIM, RULE_DEFAULT = "ansys_kim2010", "default"
DEFAULT_CYCLES = (3, 10)            # Params.min_cycles / max_cycles (test checks)
DEFAULT_H = 0.24                    # Params.hyperemia_factor
DEFAULT_RHO, DEFAULT_MU = 1060.0, 3.5e-3

# KimInputs field -> CLI flag (cli_rules._KIM_FLAGS, inverted)
KIM_FLAGS = {"co_l_min": "--co-l-min", "cor_fraction": "--cor-fraction",
             "map_pa": "--map-pa", "pout_left_pa": "--pout-left-pa",
             "pout_right_pa": "--pout-right-pa", "ccor_left": "--ccor-left",
             "ccor_right": "--ccor-right", "murray_x": "--murray-x",
             "ra_frac": "--kim-ra-frac", "ram_frac": "--kim-ram-frac",
             "rv_frac": "--kim-rv-frac", "ca_frac": "--kim-ca-frac",
             "cim_frac": "--kim-cim-frac", "outlet_avg_mm": "--outlet-avg-mm"}


def solver_script():
    """(script, 'native'|'python'): stl_viewer._solver_script, copied."""
    rs = os.path.join(os.path.dirname(ROOT), "coronary1d_rs")
    native = os.path.join(rs, "solve_native.py")
    exe = os.path.join(rs, "target", "release",
                       "coronary_solve.exe" if os.name == "nt" else "coronary_solve")
    if os.path.exists(native) and os.path.exists(exe):
        return native, "native"
    return os.path.join(ROOT, "tools", "solve_extracted.py"), "python"


def kim_defaults():
    from coronary1d.outlet_rules import KimInputs
    return KimInputs()


# ------------------------------------------------------------------ inlet
def parse_hr(text):
    """'' -> None (generic); else bpm in 30-220 (stl_viewer's range) or ValueError."""
    t = (text or "").strip()
    if not t:
        return None
    v = float(t)
    if not 30 <= v <= 220:
        raise ValueError("heart rate must be 30-220 bpm")
    return v


def parse_bp(text):
    """'' -> None (generic); else 'SYS/DIA' accepted by params.patient_params."""
    t = (text or "").strip()
    if not t:
        return None
    from coronary1d.params import patient_params
    patient_params(None, t)                  # raises ValueError if not SYS/DIA
    return t


def generic_inlet(hr=None, bp=None):
    """Period, mean and SYS/DIA of the synthetic inlet the solver will build
    (Params + patient_params -> waveforms.aortic_pressure_fun, as solve_native does)."""
    from coronary1d.params import Params, patient_params
    from coronary1d.waveforms import aortic_pressure_fun
    par = Params(**patient_params(hr, bp))
    _f, T, pm = aortic_pressure_fun(par, None)
    return dict(period_s=T, mean_mmhg=pm / MMHG, sys=par.p_sys_mmhg, dia=par.p_dia_mmhg,
                hr=60.0 / T)


def csv_inlet(path):
    """inlet_csv.validate_inlet_csv (raises InletCSVError with a readable message)."""
    from coronary1d.inlet_csv import validate_inlet_csv
    return validate_inlet_csv(path)


def inlet_curve(par_kw=None, csv_path=None, n=400):
    """(t, p_mmHg) of one inlet period, for plots."""
    import numpy as np
    from coronary1d.params import Params
    from coronary1d.waveforms import aortic_pressure_fun
    f, T, _m = aortic_pressure_fun(Params(**(par_kw or {})) if csv_path is None else None,
                                   csv_path)
    t = np.linspace(0.0, T, n)
    return t, np.array([f(x) for x in t]) / MMHG


# ------------------------------------------------------------------ commands
def result_path(tree_path):
    stem = os.path.splitext(os.path.basename(tree_path))[0]
    return os.path.join(os.path.dirname(tree_path), f"{stem}_ffr.json")


def outlets_path(tree_path, preview=False):
    stem = os.path.splitext(os.path.basename(tree_path))[0]
    return os.path.join(os.path.dirname(tree_path),
                        f"{stem}_outlets{'_preview' if preview else ''}.json")


def params_path(tree_path):
    """<stem>_params.json: every solver parameter of the last solve (--params-json)."""
    stem = os.path.splitext(os.path.basename(tree_path))[0]
    return os.path.join(os.path.dirname(tree_path), f"{stem}_params.json")


def _g(x):
    return f"{x:.10g}"


def solve_cmd(tree, s, out_json=None, setup_only=False, python=None, script=None):
    """The solver command for settings dict s (see SolveTab.settings()).

    s keys: mode 'A'|'B'; A: inlet 'generic'|'csv', hr, bp (None = generic), csv,
    rule, state, h, kim (dict of KimInputs fields that differ from the defaults),
    pim_scaling (None = default), territory_json, outlet ('coronary'|'rcr');
    B: bc_json; both: min_cycles, max_cycles, rho, mu (None = default)."""
    script = script or solver_script()[0]
    cmd = [python or sys.executable, script, tree]
    if setup_only:
        cmd += ["--setup-only", "--outlets-json", outlets_path(tree, preview=True)]
    else:
        cmd += ["--out-json", out_json or result_path(tree)]
    if s["mode"] == "B":
        cmd += ["--bc-json", s["bc_json"]]
    else:
        if s["inlet"] == "csv":
            cmd += ["--inlet-csv", s["csv"]]
        else:
            if s.get("hr") is not None:
                cmd += ["--hr", _g(s["hr"])]
            if s.get("bp"):
                cmd += ["--bp", s["bp"]]
        if s["rule"] == RULE_KIM:
            cmd += ["--outlet-rule", RULE_KIM]
            for k, v in (s.get("kim") or {}).items():
                cmd += [KIM_FLAGS[k], _g(v)]
            if s.get("pim_scaling"):
                cmd += ["--pim-scaling", s["pim_scaling"]]
            if s.get("territory_json"):
                cmd += ["--territory-json", s["territory_json"]]
        else:
            cmd += ["--flow-from-calibre"]          # stl_viewer's default flow rule
            if s.get("outlet") == "rcr":
                cmd += ["--outlet", "rcr"]
        if s.get("state") == "rest":
            cmd += ["--state", "rest"]
        if s.get("h") is not None and not math.isclose(s["h"], DEFAULT_H):
            cmd += ["--hyperemia-factor", _g(s["h"])]
    cmd += ["--min-cycles", str(s["min_cycles"]), "--max-cycles", str(s["max_cycles"])]
    if s.get("rho") is not None and not math.isclose(s["rho"], DEFAULT_RHO):
        cmd += ["--rho", _g(s["rho"])]
    if s.get("mu") is not None and not math.isclose(s["mu"], DEFAULT_MU):
        cmd += ["--mu", _g(s["mu"])]
    if not setup_only:
        cmd += ["--progress", "--waves-all-cycles", "--outlets-json", outlets_path(tree)]
    return cmd


def kim_changed(values):
    """{field: value} of the Kim inputs that differ from KimInputs defaults."""
    d = kim_defaults()
    return {k: v for k, v in values.items()
            if k in KIM_FLAGS and not math.isclose(v, getattr(d, k), rel_tol=1e-12)}


def kim_inputs(values, pim_scaling=None):
    from coronary1d.outlet_rules import KimInputs
    kw = {k: v for k, v in values.items() if k in KIM_FLAGS}
    if pim_scaling:
        kw["pim_scaling"] = pim_scaling
    return KimInputs(**kw).validate()


# ------------------------------------------------------------------ Kim preview
def kim_preview(items, values, pim_scaling, state, h, overrides=None):
    """outlet_rules.compute_for_tree: the same function the solver's Kim path calls.
    Returns (rest result, values at state) or raises TerritoryError / ValueError."""
    from coronary1d import outlet_rules as R
    return R.compute_for_tree(items, kim_inputs(values, pim_scaling), state, h, overrides)


def unknown_territories(items, overrides=None):
    from coronary1d.outlet_rules import unknown_territories as u
    return u(items, overrides)


# ------------------------------------------------------------------ case file (mode B)
def load_case(path):
    from coronary1d.case_bc import load_case_bc
    return load_case_bc(path)


def pair_case(items, bc):
    """(rows, problem) pairing the tree's terminals to the file's caps exactly as
    case_bc.pair_outlets does (terminal end = last _centerline_mm point). problem is
    None or the refusal message."""
    import numpy as np
    from coronary1d.case_bc import CaseBCError, pair_outlets
    names = [v["name"] for v in items if not any(w.get("parent") == v["name"]
                                                  for w in items)]
    by = {v["name"]: v for v in items}
    pts = {}
    for n in names:
        cl = by[n].get("_centerline_mm")
        if not cl:
            return [], f"terminal {n} has no _centerline_mm"
        pts[n] = np.asarray(cl[-1], float)
    try:
        return pair_outlets(pts, bc), None
    except CaseBCError as e:
        return [], str(e)


def write_edited_case(bc_path, edits, out_dir):
    """Copy a case file (and the CSVs it names) to out_dir with hand edits applied.
    edits: {cap: {field: new value}}. The copy records the edits under "edited_by_hand"
    ({cap: {field: [file value, new value]}}). Returns the new JSON path."""
    with open(bc_path) as f:
        doc = json.load(f)
    src = os.path.dirname(os.path.abspath(bc_path))
    os.makedirs(out_dir, exist_ok=True)
    for rel in [doc["inlet_pressure_csv"], *doc["pim_curves"].values()]:
        dst = os.path.join(out_dir, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(os.path.join(src, rel), dst)
    rec = {}
    for o in doc["outlets"]:
        for k, v in (edits.get(o["cap"]) or {}).items():
            rec.setdefault(o["cap"], {})[k] = [o[k], v]
            o[k] = v
    doc["edited_by_hand"] = rec
    doc["edited_from"] = os.path.abspath(bc_path)
    out = os.path.join(out_dir, os.path.basename(bc_path))
    with open(out, "w") as f:
        json.dump(doc, f, indent=1)
    return out


def edited_dir(tree_path):
    stem = os.path.splitext(os.path.basename(tree_path))[0]
    return os.path.join(TREES_DIR, f"{stem}_case_bc_edited")


# ------------------------------------------------------------------ results
def summarize_result(path):
    """Short facts from a solve result JSON for the log and the next tab."""
    with open(path) as f:
        r = json.load(f)
    ffr = r.get("ffr_distal") or {}
    vals = list(ffr.values())
    return dict(converged=bool(r.get("converged")), valid=bool(r.get("valid", True)),
                problems=r.get("problems") or [], n=len(vals),
                ffr_min=min(vals) if vals else None, ffr_max=max(vals) if vals else None,
                n_low=sum(1 for v in vals if v <= 0.80),
                cycles=(r.get("waves_all") or {}).get("cycle_start") and
                len(r["waves_all"]["cycle_start"]),
                state=result_state(r), rule=r.get("outlet_rule", "default"),
                solver=r.get("solver"), inlet=r.get("inlet"))


def result_state(r):
    """'hyperemia' or 'rest' for a result: mode A records 'state' (absent = hyperemia);
    a case-file result records the file's state as 'bc_state'."""
    if "bc_state" in r:
        return "hyperemia" if str(r["bc_state"]).strip().lower().startswith("hyper") \
            else "rest"
    return r.get("state", "hyperemia")


def fmt_val(v):
    """4 significant figures, compact exponent (2.146e10): editable table cells."""
    s = f"{v:.4g}"
    if "e" in s:
        m, e = s.split("e")
        s = f"{m}e{int(e)}"
    return s


def fmt_sci(v):
    """2-significant-figure engineering-style text like the mock-up (1.9e9, 2.6e-11)."""
    if v is None or not math.isfinite(v):
        return "–"
    if v == 0:
        return "0"
    e = int(math.floor(math.log10(abs(v))))
    m = v / 10 ** e
    if round(m, 1) >= 10:
        m, e = m / 10, e + 1
    return f"{m:.1f}e{e}"
