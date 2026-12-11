"""Selectable outlet-parameter rules for the coronary (5-element) outlet.

    'default'        windkessel.calibrate_outlets + windkessel.hyperemic (unchanged; not here)
    'ansys_kim2010'  the ANSYS / SimVascular-tutorial rule after Kim et al. 2010 (this file)

Kim 2010 rule, all SI (m, s, Pa):
  1. Q_cor = fraction * CO
  2. territory split  Q_T = Q_cor * (sum A_T)^(x/2) / sum_T' (sum A_T')^(x/2)
  3. R_cor,T = (MAP - P_out,T) / Q_T
  4. per outlet i:  R_i = R_cor,T * sum_j A_j^(x/2) / A_i^(x/2)   (j over territory T)
                    Ra = ra_frac R_i,  Ram = ram_frac R_i,  Rv = rv_frac R_i
  5.               C_i = A_i / sum A_T * C_cor,T;  Ca = ca_frac C_i,  Cim = cim_frac C_i
The outlets of one territory are in parallel and sum to R_cor,T exactly (step 4).

These are REST values. Hyperemia multiplies Ra, Ram and Rv each by the hyperemia factor
h (total resistance h * R_i, as the default rule's total); Ca and Cim are unchanged.
The default rule cannot be copied literally here: it keeps Ra and Rv at their rest values
and lets Ram absorb the change, but Kim's rest Ra + Rv = 0.48 R_i already exceeds the
whole hyperemic budget 0.24 R_i (Ram would hit its floor; reserve ~0.49 instead of 0.24).

Known simplifications (documented, not hidden):
  * P_out,T is used only to compute R_cor,T. The solve has ONE venous pressure for every
    outlet (Params.p_venous_mmhg = 5 mmHg = 666.6 Pa).
  * The rule gives the whole R_cor to the outlets; the 1D tree's own (epicardial)
    resistance is in series, so the solved flow is somewhat below Q_cor.
  * MAP is an input; it need not equal the mean of the inlet waveform the solve uses.

Territory comes from branch names (stlprep naming): the terminal's lineage is walked
toward its root and the first decisive name wins: RCA / AM -> right; LM / LAD / LCx /
D / OM / RI / LCA -> left. PDA and PL are not decisive (they can come from either side)
and are walked past. Topological names (Tree1_*, t0, root_b2, ...) give no territory:
such terminals are REPORTED (TerritoryError), never guessed.
"""
import csv
import json
import math
import os
import re
from dataclasses import asdict, dataclass, fields

import numpy as np

MMHG = 133.322
RULES = ("default", "ansys_kim2010")
STATES = ("hyperemia", "rest")
# Pim = scale * p_lv(t). 'solver': what the solver does today (windkessel.pim_scale_by_side,
# 1.0 left / 0.30 right); 'simvascular': the SimVascular coronary tutorial (1.5 / 0.5).
PIM_SCALING = {"solver": (1.0, 0.30), "simvascular": (1.5, 0.5)}


@dataclass
class KimInputs:
    co_l_min: float = 5.0           # cardiac output [L/min]
    cor_fraction: float = 0.04      # coronary share of CO
    map_pa: float = 12442.0         # mean arterial pressure [Pa] (~93 mmHg)
    pout_left_pa: float = 667.0     # outlet back-pressure, left territory [Pa]
    pout_right_pa: float = 800.0    # ... right territory [Pa]
    ccor_left: float = 3.6e-10      # total coronary compliance, left [m^3/Pa]
    ccor_right: float = 2.5e-10     # ... right [m^3/Pa]
    murray_x: float = 2.6           # Murray exponent on radius (x/2 on area)
    ra_frac: float = 0.32
    ram_frac: float = 0.52
    rv_frac: float = 0.16
    ca_frac: float = 0.11
    cim_frac: float = 0.89
    outlet_avg_mm: float = 3.0      # outlet radius = mean over the last this-many mm
    pim_scaling: str = "solver"     # 'solver' (1.0/0.30) or 'simvascular' (1.5/0.5)

    def validate(self):
        bad = []
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name == "pim_scaling":
                if v not in PIM_SCALING:
                    bad.append(f"pim_scaling must be one of {list(PIM_SCALING)}, got {v!r}")
            elif not (isinstance(v, (int, float)) and math.isfinite(v)):
                bad.append(f"{f.name} must be a finite number, got {v!r}")
        if bad:
            raise ValueError("; ".join(bad))
        for k in ("co_l_min", "cor_fraction", "map_pa", "ccor_left", "ccor_right",
                  "murray_x", "ra_frac", "ram_frac", "rv_frac", "ca_frac", "cim_frac",
                  "outlet_avg_mm"):
            if getattr(self, k) <= 0:
                bad.append(f"{k} must be > 0")
        for k in ("pout_left_pa", "pout_right_pa"):
            if getattr(self, k) >= self.map_pa:
                bad.append(f"{k} ({getattr(self, k):g}) must be below MAP ({self.map_pa:g})")
        if abs(self.ra_frac + self.ram_frac + self.rv_frac - 1) > 1e-9:
            bad.append("ra_frac + ram_frac + rv_frac must be 1")
        if abs(self.ca_frac + self.cim_frac - 1) > 1e-9:
            bad.append("ca_frac + cim_frac must be 1")
        if bad:
            raise ValueError("; ".join(bad))
        return self


class TerritoryError(ValueError):
    """Some terminals have no left/right territory. .unknown lists them."""

    def __init__(self, unknown):
        self.unknown = list(unknown)
        super().__init__(
            "cannot tell the territory (left/right) of terminal(s): "
            + ", ".join(self.unknown)
            + ". Assign them explicitly (--territory-json / the GUI); they are never guessed.")


# ------------------------------------------------------------------ territory
_LEFT = ("LM", "LAD", "LCX", "LCA", "D", "OM", "RI")
_RIGHT = ("RCA", "AM")


def _base(name):
    """'LCx_mid1' -> 'LCX', 'OM2' -> 'OM', 'LM_b1' -> 'LM', 'RI2' -> 'RI'."""
    head = re.split(r"[_\s]", str(name).strip())[0].upper()
    return re.sub(r"\d+$", "", head)


def territory_of(name, parent_of):
    """'left', 'right' or None, from the names along the lineage (terminal -> root)."""
    m, seen = name, set()
    while m is not None and m not in seen:
        seen.add(m)
        b = _base(m)
        if b in _RIGHT:
            return "right"
        if b in _LEFT:
            return "left"
        m = parent_of.get(m)
    return None


def terminal_names(items):
    parents = {v.get("parent") for v in items}
    return [v["name"] for v in items if v["name"] not in parents]


def assign_territories(items, overrides=None):
    """{terminal: 'left'|'right'} for every terminal. overrides ({name: side}) win.
    Raises TerritoryError listing every terminal still unknown."""
    overrides = dict(overrides or {})
    for k, v in overrides.items():
        if v not in ("left", "right"):
            raise ValueError(f"territory for {k} must be 'left' or 'right', got {v!r}")
    parent_of = {v["name"]: v.get("parent") for v in items}
    out, unknown = {}, []
    for n in terminal_names(items):
        side = overrides.get(n) or territory_of(n, parent_of)
        if side is None:
            unknown.append(n)
        else:
            out[n] = side
    if unknown:
        raise TerritoryError(unknown)
    return out


def unknown_territories(items, overrides=None):
    try:
        assign_territories(items, overrides)
        return []
    except TerritoryError as e:
        return e.unknown


# ------------------------------------------------------------------ outlet radius
def outlet_radius_mm(item, avg_mm):
    """Mean radius over the last `avg_mm` of a vessel's radius profile (whole vessel if
    shorter). Profile samples are uniform along length_cm, as geometry.load_tree reads
    them. Parametric vessels (r0_cm / r_end_cm) use r_end_cm."""
    L = float(item["length_cm"]) * 10.0
    if "radius_profile_cm" not in item:
        return float(item.get("r_end_cm", item["r0_cm"])) * 10.0
    r = np.asarray(item["radius_profile_cm"], float) * 10.0
    x = np.linspace(0.0, L, len(r))
    x0 = max(L - float(avg_mm), 0.0)
    if L <= 0 or len(r) == 1:
        return float(r[-1])
    keep = x > x0
    xs = np.concatenate([[x0], x[keep]])
    rs = np.concatenate([[np.interp(x0, x, r)], r[keep]])
    if xs[-1] - xs[0] <= 0:
        return float(r[-1])
    tr = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(tr(rs, xs) / (xs[-1] - xs[0]))


# ------------------------------------------------------------------ the rule
def kim2010(outlets, inp):
    """The rule on plain data. outlets: {name: dict(territory='left'|'right', area_m2=A)}.
    Returns dict(outlets={name: {...rest values...}}, territories={T: {...}}, Q_cor=...).
    Rest values only; see apply_state for hyperemia."""
    inp.validate()
    x2 = inp.murray_x / 2.0
    q_cor = inp.cor_fraction * inp.co_l_min * 1e-3 / 60.0
    terr = {}
    for T in ("left", "right"):
        names = [n for n, o in outlets.items() if o["territory"] == T]
        sA = sum(outlets[n]["area_m2"] for n in names)
        sAx = sum(outlets[n]["area_m2"] ** x2 for n in names)
        terr[T] = dict(names=names, sum_area_m2=sA, sum_area_x=sAx)
    w = {T: (terr[T]["sum_area_m2"] ** x2 if terr[T]["names"] else 0.0) for T in terr}
    wsum = sum(w.values())
    if wsum <= 0:
        raise ValueError("no outlets")
    pout = {"left": inp.pout_left_pa, "right": inp.pout_right_pa}
    ccor = {"left": inp.ccor_left, "right": inp.ccor_right}
    for T, d in terr.items():
        d["Q_m3_s"] = q_cor * w[T] / wsum
        d["P_out_pa"] = pout[T]
        d["C_cor"] = ccor[T]
        d["R_cor"] = ((inp.map_pa - pout[T]) / d["Q_m3_s"]) if d["names"] else None
    pim_left, pim_right = PIM_SCALING[inp.pim_scaling]
    out = {}
    for n, o in outlets.items():
        T, A = o["territory"], o["area_m2"]
        d = terr[T]
        R = d["R_cor"] * d["sum_area_x"] / A ** x2
        C = A / d["sum_area_m2"] * d["C_cor"]
        out[n] = dict(territory=T, area_m2=A, R=R, C=C,
                      Q_m3_s=d["Q_m3_s"] * A ** x2 / d["sum_area_x"],
                      Ra=inp.ra_frac * R, Ram=inp.ram_frac * R, Rv=inp.rv_frac * R,
                      Ca=inp.ca_frac * C, Cim=inp.cim_frac * C,
                      pim_scale=pim_left if T == "left" else pim_right)
    return dict(outlets=out, territories=terr, Q_cor_m3_s=q_cor)


def apply_state(res, state, h):
    """Copy of kim2010()'s outlets at `state`: 'rest' as computed; 'hyperemia' with Ra,
    Ram and Rv each multiplied by h (Ca, Cim unchanged)."""
    if state not in STATES:
        raise ValueError(f"state must be one of {STATES}, got {state!r}")
    k = 1.0 if state == "rest" else float(h)
    out = {}
    for n, d in res["outlets"].items():
        e = dict(d)
        e.update(Ra=d["Ra"] * k, Ram=d["Ram"] * k, Rv=d["Rv"] * k, R=d["R"] * k,
                 hyperemia_factor_applied=(None if state == "rest" else k))
        out[n] = e
    return out


def tree_outlets(items, inp, territory_overrides=None):
    """{terminal: dict(territory, r_mm, area_m2)} from a tree JSON's vessel list."""
    terr = assign_territories(items, territory_overrides)
    by = {v["name"]: v for v in items}
    out = {}
    for n in terminal_names(items):
        r = outlet_radius_mm(by[n], inp.outlet_avg_mm)
        out[n] = dict(territory=terr[n], r_mm=r, area_m2=math.pi * (r * 1e-3) ** 2)
    return out


def compute_for_tree(items, inp, state="hyperemia", h=0.24, territory_overrides=None):
    """Everything the GUI preview / the solve needs: (rest result, values at state)."""
    outs = tree_outlets(items, inp, territory_overrides)
    res = kim2010(outs, inp)
    for n in res["outlets"]:
        res["outlets"][n]["r_mm"] = outs[n]["r_mm"]
    return res, apply_state(res, state, h)


def windkessels(net, items, par, inp, state="hyperemia", territory_overrides=None):
    """{terminal segment: outlet dict} for Solver / bridge (coronary model), in the same
    shape as case_bc.outlet_windkessels. h = par.hyperemia_factor."""
    if par.outlet_model != "coronary":
        raise ValueError("the ansys_kim2010 rule sets coronary (5-element) outlets; "
                         "outlet_model must be 'coronary'")
    res, vals = compute_for_tree(items, inp, state, par.hyperemia_factor,
                                 territory_overrides)
    wk = {}
    for s in net.terminals:
        v = net.segs[s].vessel
        o = vals[v]
        Rt = o["Ra"] + o["Ram"] + o["Rv"]
        wk[s] = dict(vessel=v, Ra=o["Ra"], Ram=o["Ram"], Rv=o["Rv"], Ca=o["Ca"],
                     Cim=o["Cim"], R1=o["Ra"], R2=o["Ram"] + o["Rv"], Rtot=Rt,
                     C=o["Ca"] + o["Cim"], pim_scale=o["pim_scale"],
                     Q_rest=o["Q_m3_s"], territory=o["territory"])
    return wk, res, vals


def describe(res, vals, inp, state, h):
    """Log lines for the CLIs / GUI log."""
    L = [f"outlet rule ansys_kim2010 (Kim 2010): CO {inp.co_l_min:g} L/min x "
         f"{inp.cor_fraction:g} = Q_cor {res['Q_cor_m3_s'] * 1e6:.4f} mL/s   MAP "
         f"{inp.map_pa:g} Pa ({inp.map_pa / MMHG:.2f} mmHg)   Murray x {inp.murray_x:g}   "
         f"outlet radius = mean over last {inp.outlet_avg_mm:g} mm   Pim scaling "
         f"{inp.pim_scaling} {PIM_SCALING[inp.pim_scaling]}",
         f"  state {state}" + (f": Ra, Ram, Rv x {h:g}; Ca, Cim unchanged"
                               if state == "hyperemia" else ": rest values as computed")]
    for T, d in res["territories"].items():
        if d["names"]:
            L.append(f"  {T:5s}: {len(d['names'])} outlets  Q {d['Q_m3_s'] * 1e6:.4f} mL/s"
                     f"  R_cor {d['R_cor']:.4e} Pa.s/m3  P_out {d['P_out_pa']:g} Pa"
                     f"  C_cor {d['C_cor']:.3e} m3/Pa")
    L.append(f"  {'outlet':20s} {'side':5s} {'r mm':>6s} {'Ra':>11s} {'Ram':>11s} "
             f"{'Rv':>11s} {'Ca':>11s} {'Cim':>11s}")
    for n, o in vals.items():
        L.append(f"  {n:20s} {o['territory']:5s} {o['r_mm']:6.3f} {o['Ra']:11.4e} "
                 f"{o['Ram']:11.4e} {o['Rv']:11.4e} {o['Ca']:11.4e} {o['Cim']:11.4e}")
    return L


def read_territory_json(path):
    with open(path) as f:
        d = json.load(f)
    if not isinstance(d, dict):
        raise ValueError(f"{path}: must be a JSON object {{terminal: 'left'|'right'}}")
    return d


# ------------------------------------------------------------------ case-BC export
def _write_curve(path, header, t, v):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for a, b in zip(t, v):
            w.writerow([repr(float(a)), repr(float(b))])


def export_case_bc(out_dir, case, items, vals, par, state, inlet, rule_inputs=None,
                   rule="ansys_kim2010", h=None, n_samples=2001, name="case_bc.json"):
    """Write a coronary1d-case-bc v1 file (read by case_bc.load_case_bc) from computed
    outlet values `vals` ({terminal: dict(Ra, Ram, Rv, Ca, Cim, pim_scale, territory,
    r_mm)}) at `state`.

    "hyperemia" is always false: in format v1 it means "the solver applies no further
    scaling" -- the values are used as written. "state" says which state they ARE
    ('hyperemia' or 'rest'); hyperemic values are never labelled rest.

    inlet: dict(kind='generic') -> the synthetic waveform of `par` sampled on the same
           2001-point grid it is built from (so the solver's interpolation matches it);
           dict(kind='csv', path=...) -> that CSV is copied.
    Pim curves: pim_scale * p_lv(t) per territory, sampled n_samples points over one period.
    Returns the path written."""
    from .waveforms import aortic_pressure_fun, lv_pressure_fun
    if state not in STATES:
        raise ValueError(f"state must be one of {STATES}")
    os.makedirs(out_dir, exist_ok=True)
    by = {v["name"]: v for v in items}
    if inlet.get("kind") == "csv":
        import shutil
        inlet_name = "inlet.csv"
        shutil.copyfile(inlet["path"], os.path.join(out_dir, inlet_name))
        _f, T, _m = aortic_pressure_fun(par, inlet["path"])
    else:
        _f, T, _m = aortic_pressure_fun(par, None)
        from .waveforms import _shape
        s = np.linspace(0, 1, 2001)
        pp = par.p_dia_mmhg + (par.p_sys_mmhg - par.p_dia_mmhg) * _shape(s)
        inlet_name = "inlet.csv"
        _write_curve(os.path.join(out_dir, inlet_name), ["time_s", "pressure_mmHg"],
                     s * T, pp)
    plv = lv_pressure_fun(par, T)
    curves, scales = {}, {}
    for n, o in vals.items():
        scales.setdefault(o["territory"], set()).add(float(o["pim_scale"]))
    for side, sc in scales.items():
        if len(sc) != 1:
            raise ValueError(f"outlets of the {side} territory have different pim_scale "
                             f"{sorted(sc)}; one Pim curve per territory is written")
        k = sc.pop()
        t = np.linspace(0.0, T, n_samples)
        fname = f"pim_{side}.csv"
        _write_curve(os.path.join(out_dir, fname), ["time_s", "pim_Pa"], t,
                     [k * plv(tt) for tt in t])
        curves[side] = fname
    outlets = []
    for n, o in vals.items():
        cl = by[n].get("_centerline_mm")
        if not cl:
            raise ValueError(f"terminal {n} has no _centerline_mm; case BC files need an "
                             f"extracted tree with positions in mm")
        outlets.append(dict(cap=n, centroid_mm=[float(c) for c in cl[-1]],
                            cap_radius_mm=float(o["r_mm"]), Ra=o["Ra"], Ram=o["Ram"],
                            Rv=o["Rv"], Ca=o["Ca"], Cim=o["Cim"], pim=o["territory"],
                            territory=o["territory"]))
    doc = {"format": "coronary1d-case-bc", "version": 1, "case": case,
           "units": {"R": "Pa.s/m3", "C": "m3/Pa", "pressure": "Pa", "length": "mm",
                     "time": "s"},
           "state": state, "hyperemia": False,
           "hyperemia_note": "false = the solver applies no further scaling; 'state' "
                             "says which state these values are",
           "hyperemia_factor_applied": (None if state == "rest" else
                                        float(h if h is not None else par.hyperemia_factor)),
           "outlet_rule": rule,
           "rule_inputs": (asdict(rule_inputs) if rule_inputs is not None else None),
           "period_s": float(T), "inlet_pressure_csv": inlet_name,
           "venous_pressure_Pa": float(par.p_venous_mmhg * MMHG),
           "pim_curves": curves, "outlets": outlets,
           "source": f"coronary1d outlet_rules.export_case_bc ({rule}, {state})"}
    path = os.path.join(out_dir, name)
    with open(path, "w") as f:
        json.dump(doc, f, indent=1)
    return path
