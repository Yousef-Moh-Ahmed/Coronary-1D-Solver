"""Case boundary conditions from a JSON file ("coronary1d-case-bc", version 1).

Opt-in: used only when a solve is given --bc-json (or the viewer has a case BC file
loaded). It replaces, for that solve:
  * the inlet  -> the file's inlet_pressure_csv, through the same reader and rules as
                  --inlet-csv (period from the CSV; HR/BP not used);
  * the outlets -> outlet_model 'coronary' with Ra, Ram, Rv, Ca, Cim taken as-is from the
                  paired BC outlet. calibrate_outlets / hyperemic are NOT called: no flow
                  rule, no hyperemia scaling ("hyperemia": false is required in v1);
  * Pim        -> a tabulated curve per outlet (pim_curves), periodic with period_s;
  * venous pressure -> venous_pressure_Pa.

Pim reference convention (unchanged from the solver): the Cim node is referenced to Pim,
    -g P1 + (Cim/dt + g + gv) P2 = Cim/dt * (P2_old + Pim_new - Pim_old) + gv * Pv,
i.e. the Cim capacitor sits between the distal node P2 and Pim(t), with Pim in absolute
(gauge) Pa like every other pressure in the solver. The tabulated value is used directly
(pim_scale is not applied to it).

File layout (paths relative to the JSON's folder):
    {"format": "coronary1d-case-bc", "version": 1, "case": "...",
     "units": {"R": "Pa.s/m3", "C": "m3/Pa", "pressure": "Pa", "length": "mm", "time": "s"},
     "state": "rest", "hyperemia": false, "period_s": 1.0,
     "inlet_pressure_csv": "x.csv",            # time_s,pressure_mmHg (inlet_csv rules)
     "venous_pressure_Pa": 0.0,
     "pim_curves": {"left": "pim_left.csv"},   # time_s,pim_Pa
     "outlets": [{"cap": "lad", "centroid_mm": [x, y, z], "cap_radius_mm": 0.68,
                  "Ra": .., "Ram": .., "Rv": .., "Ca": .., "Cim": .., "pim": "left"}, ...]}
"""
import csv
import json
import math
import os

import numpy as np

FORMAT = "coronary1d-case-bc"
VERSION = 1
UNITS = {"R": "Pa.s/m3", "C": "m3/Pa", "pressure": "Pa", "length": "mm", "time": "s"}
OUTLET_R = ("Ra", "Ram", "Rv")
OUTLET_C = ("Ca", "Cim")
PAIR_MIN_MM = 2.0          # pairing limit: max(PAIR_MIN_MM, PAIR_RADII * cap_radius_mm)
PAIR_RADII = 3.0


class CaseBCError(ValueError):
    pass


def _num(v):
    if isinstance(v, bool):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _read_curve_csv(path, field):
    """Two numeric columns after one header row, strictly increasing time."""
    if not os.path.isfile(path):
        raise CaseBCError(f"{field}: file not found: {path}")
    try:
        with open(path) as f:
            rows = list(csv.reader(f))
    except (OSError, UnicodeDecodeError, csv.Error) as e:
        raise CaseBCError(f"{field}: cannot read {path}: {e}")
    if len(rows) < 3:
        raise CaseBCError(f"{field}: {path} has {len(rows)} line(s); need a header and "
                          f"at least 2 data rows")
    head = rows[0]
    if len(head) != 2 or all(_num(c) is not None for c in head):
        raise CaseBCError(f"{field}: line 1 of {path} must be a header with two column "
                          f"names (time_s,pim_Pa); got {head!r}")
    t, p = [], []
    for i, r in enumerate(rows[1:], start=2):
        if not r or all(not c.strip() for c in r):
            raise CaseBCError(f"{field}: line {i} of {path} is blank")
        if len(r) != 2:
            raise CaseBCError(f"{field}: line {i} of {path} has {len(r)} columns, need 2")
        a, b = _num(r[0]), _num(r[1])
        if a is None or b is None:
            raise CaseBCError(f"{field}: line {i} of {path} is not two numbers: {r!r}")
        t.append(a); p.append(b)
    t, p = np.asarray(t), np.asarray(p)
    bad = np.nonzero(np.diff(t) <= 0)[0]
    if bad.size:
        i = int(bad[0])
        raise CaseBCError(f"{field}: time must strictly increase in {path}: line {i + 3} "
                          f"has t={float(t[i + 1]):g} after t={float(t[i]):g}")
    return t, p


def periodic_curve(t, p, T):
    """Periodic Pim(t) with period T from the samples with t < T (time shifted to t[0] = 0
    is NOT done: the file must start at 0). Closed with (T, p(0)); no smoothing. Returns
    (fun, t_used, p_used) where t_used/p_used include the closing point."""
    keep = t < T - 1e-12 * T
    tu, pu = t[keep], p[keep]
    tu = np.append(tu, T)
    pu = np.append(pu, pu[0])

    def fun(tt):
        return float(np.interp(tt % T, tu, pu))
    return fun, tu, pu


def _curve_info(name, path, T):
    field = f"pim_curves.{name}"
    t, p = _read_curve_csv(path, field)
    if abs(t[0]) > 1e-9:
        raise CaseBCError(f"{field}: first time must be 0 (got {t[0]:g} s in {path})")
    n_used = int(np.sum(t < T - 1e-12 * T))
    if n_used < 2:
        raise CaseBCError(f"{field}: fewer than 2 points with t < period_s ({T:g} s)")
    if t[-1] < T - (t[1] - t[0]) * 1.5:
        raise CaseBCError(f"{field}: {path} ends at t={t[-1]:g} s, short of period_s "
                          f"{T:g} s (one cycle needed)")
    fun, tu, pu = periodic_curve(t, p, T)
    at_T = np.nonzero(np.abs(t - T) <= 1e-9 * max(T, 1.0))[0]
    p_T = float(p[at_T[0]]) if at_T.size else None
    mean = float(np.trapezoid(pu, tu) / T) if hasattr(np, "trapezoid") \
        else float(np.trapz(pu, tu) / T)
    return dict(name=name, path=os.path.abspath(path), fun=fun, rows=int(len(t)),
                n_used=n_used, p0=float(p[0]), pT=p_T,
                jump_pa=(None if p_T is None else p_T - float(p[0])),
                last_used_t=float(tu[-2]), last_used_p=float(pu[-2]),
                mean_pa=mean, min_pa=float(pu.min()), max_pa=float(pu.max()))


def load_case_bc(path):
    """Read and validate a case BC file. Returns a dict; raises CaseBCError naming the
    bad field."""
    if not path or not os.path.isfile(path):
        raise CaseBCError(f"file not found: {path}")
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, UnicodeDecodeError, ValueError) as e:
        raise CaseBCError(f"cannot read {path} as JSON: {e}")
    if not isinstance(d, dict):
        raise CaseBCError("top level must be a JSON object")
    base = os.path.dirname(os.path.abspath(path))

    def need(key, where=d, label=None):
        if key not in where:
            raise CaseBCError(f"missing field '{label or key}'")
        return where[key]

    if need("format") != FORMAT:
        raise CaseBCError(f"format: expected '{FORMAT}', got {d['format']!r}")
    if need("version") != VERSION:
        raise CaseBCError(f"version: expected {VERSION}, got {d['version']!r}")
    units = need("units")
    if not isinstance(units, dict):
        raise CaseBCError("units: must be an object")
    for k, v in UNITS.items():
        got = need(k, units, f"units.{k}")
        if got != v:
            raise CaseBCError(f"units.{k}: expected '{v}', got {got!r}")
    case = need("case")
    if not isinstance(case, str) or not case.strip():
        raise CaseBCError("case: must be a non-empty string")
    state = need("state")
    if not isinstance(state, str):
        raise CaseBCError("state: must be a string")
    hyp = need("hyperemia")
    if not isinstance(hyp, bool):
        raise CaseBCError(f"hyperemia: must be true or false, got {hyp!r}")
    if hyp:
        raise CaseBCError("hyperemia: true is not supported in version 1 (the file's "
                          "resistances are used as-is, with no hyperemic scaling)")
    T = _num(need("period_s"))
    if T is None or T <= 0:
        raise CaseBCError(f"period_s: must be a positive number, got {d['period_s']!r}")
    pv = _num(need("venous_pressure_Pa"))
    if pv is None:
        raise CaseBCError(f"venous_pressure_Pa: must be a number, got "
                          f"{d['venous_pressure_Pa']!r}")

    # inlet: exactly the --inlet-csv reader and rules
    inl = need("inlet_pressure_csv")
    if not isinstance(inl, str) or not inl:
        raise CaseBCError("inlet_pressure_csv: must be a file name")
    from .inlet_csv import InletCSVError, validate_inlet_csv
    try:
        inlet = validate_inlet_csv(os.path.join(base, inl))
    except InletCSVError as e:
        raise CaseBCError(f"inlet_pressure_csv ({inl}): {e}")
    if abs(inlet["period_s"] - T) > 1e-6 * T:
        raise CaseBCError(f"inlet_pressure_csv: its period {inlet['period_s']:.9g} s "
                          f"differs from period_s {T:.9g} s; Pim and inlet would drift "
                          f"out of phase")

    curves_in = need("pim_curves")
    if not isinstance(curves_in, dict) or not curves_in:
        raise CaseBCError("pim_curves: must be a non-empty object {name: csv}")
    curves = {}
    for name, rel in curves_in.items():
        if not isinstance(rel, str) or not rel:
            raise CaseBCError(f"pim_curves.{name}: must be a file name")
        curves[name] = _curve_info(name, os.path.join(base, rel), T)

    outs_in = need("outlets")
    if not isinstance(outs_in, list) or not outs_in:
        raise CaseBCError("outlets: must be a non-empty list")
    outlets, seen = [], set()
    for i, o in enumerate(outs_in):
        if not isinstance(o, dict):
            raise CaseBCError(f"outlets[{i}]: must be an object")
        cap = o.get("cap")
        where = f"outlets[{i}]" + (f" (cap {cap})" if isinstance(cap, str) else "")
        if not isinstance(cap, str) or not cap:
            raise CaseBCError(f"{where}: missing or empty 'cap'")
        if cap in seen:
            raise CaseBCError(f"{where}: duplicate cap name '{cap}'")
        seen.add(cap)
        for k in ("centroid_mm", "cap_radius_mm", *OUTLET_R, *OUTLET_C, "pim"):
            if k not in o:
                raise CaseBCError(f"{where}: missing field '{k}'")
        c = o["centroid_mm"]
        if (not isinstance(c, list) or len(c) != 3
                or any(_num(x) is None for x in c)):
            raise CaseBCError(f"{where}.centroid_mm: must be 3 numbers, got {c!r}")
        e = dict(cap=cap, centroid_mm=np.array([float(x) for x in c]))
        for k in ("cap_radius_mm", *OUTLET_R, *OUTLET_C):
            v = _num(o[k])
            if v is None or v <= 0:
                raise CaseBCError(f"{where}.{k}: must be a positive number, got {o[k]!r}")
            e[k] = v
        if o["pim"] not in curves:
            raise CaseBCError(f"{where}.pim: curve '{o['pim']}' is not in pim_curves "
                              f"({', '.join(curves)})")
        e["pim"] = o["pim"]
        outlets.append(e)

    return dict(path=os.path.abspath(path), case=case, state=state, hyperemia=False,
                period_s=T, venous_pa=pv, inlet=inlet, curves=curves,
                curve_names=list(curves), outlets=outlets,
                source=d.get("source", ""))


def describe(bc):
    """Log lines shared by the CLIs and the viewer."""
    inl = bc["inlet"]
    out = [f"case boundary conditions: {bc['path']}",
           f"  case {bc['case']}   state {bc['state']}   hyperemia off   "
           f"period {bc['period_s']:.6g} s   venous {bc['venous_pa']:g} Pa   "
           f"{len(bc['outlets'])} outlets",
           f"  inlet {os.path.basename(inl['path'])}: {inl['rows']} rows   mean "
           f"{inl['mean_mmhg']:.2f}   max {inl['max_mmhg']:.2f}   min {inl['min_mmhg']:.2f} mmHg"]
    for name, c in bc["curves"].items():
        n_out = sum(1 for o in bc["outlets"] if o["pim"] == name)
        jump = ("no sample at t = period_s; loop closed to p(0)" if c["jump_pa"] is None
                else f"p(T) - p(0) = {c['jump_pa']:+.2f} Pa "
                     f"({c['jump_pa'] / 133.322:+.2f} mmHg)"
                     + ("  <-- JUMP at the wrap, not smoothed"
                        if abs(c["jump_pa"]) > 1e-6 * max(abs(c["p0"]), 1.0) else ""))
        out.append(f"  Pim '{name}' ({os.path.basename(c['path'])}, {n_out} outlets): "
                   f"{c['n_used']} pts used   mean {c['mean_pa']:.1f}   min "
                   f"{c['min_pa']:.1f}   max {c['max_pa']:.1f} Pa   {jump}")
    return out


# ----------------------------------------------------------------- outlet pairing
def terminal_points(items, net):
    """{vessel: distal end position (mm)} for every terminal of the network, from the
    tree JSON's _centerline_mm (last point = the terminal end node)."""
    by = {v["name"]: v for v in items}
    out = {}
    for s in net.terminals:
        name = net.segs[s].vessel
        cl = by.get(name, {}).get("_centerline_mm")
        if not cl:
            raise CaseBCError(f"terminal {name} has no _centerline_mm in the tree file; "
                              f"case BCs need an extracted tree with positions in mm")
        out[name] = np.asarray(cl[-1], float)
    return out


def pair_outlets(points, bc):
    """One-to-one pairing of 1D terminals and BC caps by distance (Hungarian method).
    Returns rows [dict(vessel, cap, distance_mm, limit_mm, ok)] in terminal order.
    Raises CaseBCError (message includes the table) if the counts differ or any pair is
    farther apart than max(2 mm, 3 x cap_radius_mm)."""
    from scipy.optimize import linear_sum_assignment
    names = list(points)
    caps = bc["outlets"]
    D = np.array([[float(np.linalg.norm(points[n] - c["centroid_mm"])) for c in caps]
                  for n in names])
    ri, ci = linear_sum_assignment(D)
    rows = []
    for r, c in zip(ri, ci):
        lim = max(PAIR_MIN_MM, PAIR_RADII * caps[c]["cap_radius_mm"])
        rows.append(dict(vessel=names[r], cap=caps[c]["cap"], cap_index=int(c),
                         distance_mm=float(D[r, c]), limit_mm=lim,
                         ok=bool(D[r, c] <= lim)))
    order = {n: k for k, n in enumerate(names)}
    rows.sort(key=lambda e: order[e["vessel"]])
    problems = []
    if len(names) != len(caps):
        un_v = [n for n in names if n not in {e["vessel"] for e in rows}]
        un_c = [c["cap"] for c in caps if c["cap"] not in {e["cap"] for e in rows}]
        problems.append(f"{len(names)} 1D outlets but {len(caps)} BC outlets"
                        + (f"; unpaired 1D: {', '.join(un_v)}" if un_v else "")
                        + (f"; unpaired caps: {', '.join(un_c)}" if un_c else ""))
    far = [e for e in rows if not e["ok"]]
    if far:
        problems.append(f"{len(far)} pair(s) farther than max({PAIR_MIN_MM:g} mm, "
                        f"{PAIR_RADII:g} x cap radius)")
    if problems:
        raise CaseBCError("outlet pairing refused: " + "; ".join(problems) + "\n"
                          + "\n".join(pairing_lines(rows)))
    return rows


def pairing_lines(rows):
    out = [f"  {'1D outlet':22s} {'cap':14s} {'dist mm':>8s} {'limit mm':>9s}"]
    for e in rows:
        out.append(f"  {e['vessel']:22s} {e['cap']:14s} {e['distance_mm']:8.3f} "
                   f"{e['limit_mm']:9.3f}" + ("" if e["ok"] else "   <-- TOO FAR"))
    return out


def outlet_windkessels(net, bc, rows):
    """{terminal segment: outlet dict} for Solver / bridge, coronary model, values from
    the paired cap. R1/R2/C/Rtot are filled only because the bridge serialises them; the
    coronary outlet does not use them."""
    caps = bc["outlets"]
    by_vessel = {e["vessel"]: e for e in rows}
    cidx = {n: k for k, n in enumerate(bc["curve_names"])}
    wk = {}
    for s in net.terminals:
        v = net.segs[s].vessel
        o = caps[by_vessel[v]["cap_index"]]
        Rt = o["Ra"] + o["Ram"] + o["Rv"]
        wk[s] = dict(vessel=v, cap=o["cap"], Ra=o["Ra"], Ram=o["Ram"], Rv=o["Rv"],
                     Ca=o["Ca"], Cim=o["Cim"], R1=o["Ra"], R2=o["Ram"] + o["Rv"],
                     Rtot=Rt, C=o["Ca"] + o["Cim"], pim_scale=1.0,
                     pim_curve=cidx[o["pim"]], pim_fun=bc["curves"][o["pim"]]["fun"])
    return wk


def params_overrides(bc):
    """Params overrides that go with case BCs (applied after MEASURED_GEOMETRY etc.)."""
    from .params import MMHG
    return {"outlet_model": "coronary", "p_venous_mmhg": bc["venous_pa"] / MMHG}


def build(tree_path, bc, par):
    """Everything a solve needs, with the case BCs. Returns
    (V, net, pa_fun, T, p_mean, wk, rows)."""
    from .geometry import load_tree
    from .network import Network
    from .waveforms import aortic_pressure_fun
    if par.outlet_model != "coronary":
        raise CaseBCError("case BCs need outlet_model 'coronary'")
    V = load_tree(tree_path, par)
    pa_fun, T, p_mean = aortic_pressure_fun(par, bc["inlet"]["path"])
    net = Network(V, par)
    with open(tree_path) as f:
        items = json.load(f)["vessels"]
    rows = pair_outlets(terminal_points(items, net), bc)
    wk = outlet_windkessels(net, bc, rows)
    return V, net, pa_fun, T, p_mean, wk, rows


def result_keys(bc, rows, res=None, net=None):
    """Keys added to a solve's --out-json when case BCs were used (absent otherwise).
    With res/net, each pairing row also carries the cycle-mean flow and pressure at the
    1D terminal end node."""
    from .params import MMHG
    pairing = []
    term = {net.segs[s].vessel: s for s in net.terminals} if net is not None else {}
    for e in rows:
        r = dict(vessel=e["vessel"], cap=e["cap"], distance_mm=e["distance_mm"],
                 limit_mm=e["limit_mm"])
        if res is not None and e["vessel"] in term:
            i = net.last[term[e["vessel"]]]
            r["q_mean_ml_s"] = float(res["q_mean"][i] * 1e6)
            r["p_mean_mmhg"] = float(res["p_mean"][i] / MMHG)
        pairing.append(r)
    return {"bc_json": bc["path"], "bc_case": bc["case"], "bc_state": bc["state"],
            "hyperemia": False, "bc_pairing": pairing}
