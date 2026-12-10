"""Check a measured inlet (aortic) pressure CSV before a solve uses it.

    time_s,pressure_mmHg          <- header row (required; it is skipped, not read)
    0.000,89.66
    0.005,90.58
    ...

One cardiac cycle. `waveforms.aortic_pressure_fun(par, path)` is what the solver reads;
it shifts time to start at 0, takes the period from the last time stamp, and closes the
loop with one extra sample (one dt later, p = p[0]) when the last pressure differs from
the first. The period and mean reported here come from that same function, so they are
exactly the numbers the solve uses.

Used by coronary1d_rs/solve_native.py, tools/solve_extracted.py (--inlet-csv) and the
stl_viewer "Import inlet pressure (CSV)" button.
"""
import csv
import math
import os

import numpy as np

MIN_ROWS = 50
P_MIN_MMHG, P_MAX_MMHG = 20.0, 250.0
# Not in the original spec: a guard against time in ms (period 800 -> 1000x the steps,
# a solve that never finishes). 0.2-3.0 s is 20-300 bpm.
PERIOD_MIN_S, PERIOD_MAX_S = 0.2, 3.0


class InletCSVError(ValueError):
    pass


def _num(s):
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def validate_inlet_csv(path):
    """Return a summary dict, or raise InletCSVError with a message a user can act on."""
    if not path or not os.path.isfile(path):
        raise InletCSVError(f"file not found: {path}")
    try:
        with open(path) as f:                       # same open() as aortic_pressure_fun
            rows = list(csv.reader(f))
    except (OSError, UnicodeDecodeError, csv.Error) as e:
        raise InletCSVError(f"cannot read {path}: {e}")
    if not rows:
        raise InletCSVError("file is empty")
    head = rows[0]
    if len(head) != 2 or all(_num(c) is not None for c in head):
        raise InletCSVError(
            f"line 1 must be a header with two column names (time_s,pressure_mmHg); "
            f"got {head!r}")
    t, p = [], []
    for i, r in enumerate(rows[1:], start=2):
        if not r or all(not c.strip() for c in r):
            raise InletCSVError(f"line {i} is blank; remove blank lines")
        if len(r) != 2:
            raise InletCSVError(f"line {i} has {len(r)} columns, need exactly 2 "
                                f"(time_s, pressure_mmHg): {r!r}")
        a, b = _num(r[0]), _num(r[1])
        if a is None or b is None:
            raise InletCSVError(f"line {i} is not two numbers: {r!r}")
        t.append(a); p.append(b)
    if len(t) < MIN_ROWS:
        raise InletCSVError(f"{len(t)} data rows; need at least {MIN_ROWS} for one cycle")
    t, p = np.asarray(t), np.asarray(p)
    bad = np.nonzero(np.diff(t) <= 0)[0]
    if bad.size:
        i = int(bad[0])
        raise InletCSVError(f"time must strictly increase: line {i + 3} has t={float(t[i + 1]):g} "
                            f"after t={float(t[i]):g} on line {i + 2}")
    out = np.nonzero((p < P_MIN_MMHG) | (p > P_MAX_MMHG))[0]
    if out.size:
        i = int(out[0])
        raise InletCSVError(f"pressure {float(p[i]):g} mmHg on line {i + 2} is outside "
                            f"{P_MIN_MMHG:g}-{P_MAX_MMHG:g} mmHg (is the column in mmHg?); "
                            f"{out.size} row(s) out of range")

    from .params import MMHG
    from .waveforms import aortic_pressure_fun
    _fun, T, mean_pa = aortic_pressure_fun(None, path)
    if not PERIOD_MIN_S <= T <= PERIOD_MAX_S:
        raise InletCSVError(f"period {T:g} s is outside {PERIOD_MIN_S:g}-{PERIOD_MAX_S:g} s "
                            f"(is time in seconds? one cycle expected)")
    return dict(path=os.path.abspath(path), rows=int(len(t)), period_s=float(T),
                mean_mmhg=float(mean_pa / MMHG), max_mmhg=float(p.max()),
                min_mmhg=float(p.min()),
                closed=bool(abs(p[-1] - p[0]) <= 1e-6))


def describe(info):
    """Log lines shared by the CLIs and the viewer."""
    return [f"inlet pressure: from CSV {info['path']}",
            f"  {info['rows']} rows   period {info['period_s']:.6g} s "
            f"({60.0 / info['period_s']:.1f} bpm)   mean {info['mean_mmhg']:.2f}   "
            f"max {info['max_mmhg']:.2f}   min {info['min_mmhg']:.2f} mmHg"
            + ("" if info["closed"] else "   (loop closed: p(T) = p(0) added one dt "
                                         "after the last row)")]


def params_from_csv(info):
    """Params overrides that go with a CSV inlet: LV systolic pressure = CSV maximum, the
    same rule patient_params applies to a cuff BP (equal without aortic-valve disease).
    p_lv_dia_mmhg and systolic_fraction stay at their Params values."""
    return {"p_lv_sys_mmhg": info["max_mmhg"]}


def inlet_record(T, p_mean_pa, par=None, inlet=None, bc=None):
    """The "inlet" key every solve result carries: the inlet source ACTUALLY used and the
    period / mean the solver ran with (T and p_mean straight from aortic_pressure_fun).
    source: "bc_json" (case BC file; csv = the inlet CSV it names), "inlet_csv", or
    "generic" (synthetic waveform from Params p_sys/p_dia/period, i.e. HR/BP)."""
    from .params import MMHG
    rec = dict(period_s=float(T), mean_mmhg=float(p_mean_pa / MMHG))
    if bc is not None:
        rec.update(source="bc_json", label="case BC JSON", path=bc["path"],
                   csv=bc["inlet"]["path"])
    elif inlet is not None:
        rec.update(source="inlet_csv", label="inlet CSV", path=inlet["path"])
    else:
        rec.update(source="generic", label="generic HR/BP", path=None,
                   p_sys_mmhg=float(par.p_sys_mmhg), p_dia_mmhg=float(par.p_dia_mmhg),
                   hr_bpm=float(60.0 / par.period))
    return {"inlet": rec}


def describe_record(rec):
    """One log line for a result's "inlet" record."""
    where = ("" if rec.get("path") is None else f" {rec['path']}") + (
        f" (inlet {os.path.basename(rec['csv'])})" if rec.get("csv") else "")
    gen = (f" {rec['p_sys_mmhg']:.0f}/{rec['p_dia_mmhg']:.0f} mmHg at "
           f"{rec['hr_bpm']:.0f} bpm" if rec.get("source") == "generic" else "")
    return (f"inlet used: {rec.get('label', rec.get('source'))}{where}{gen}   "
            f"period {rec['period_s']:.6g} s   mean {rec['mean_mmhg']:.2f} mmHg")


def result_keys(info):
    """Keys added to a solve's --out-json when a CSV inlet was used (absent otherwise)."""
    return {"inlet_csv": info["path"], "inlet_period_s": info["period_s"],
            "inlet_mean_mmhg": info["mean_mmhg"]}
