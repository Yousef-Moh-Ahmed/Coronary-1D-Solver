"""Results tab logic, without Qt (the PDF report reuses it): the FFR table, the FFR
colour classes, the inlet/outlet waveforms and the two CSV exports.

Definitions (from what the solver computes, coronary1d/geometry.py):
  lesion  a run of the vessel where the measured radius is more than 2 % below the
          healthy reference radius (Params.sten_extent_thr) and whose deepest point is
          at least 10 % below it (Params.sten_min_dr). The reference is the tree's
          reference_radius_profile_cm (the converter's healthy-lumen fit) when present,
          else a straight taper between the vessel's end radii. Each lesion is solved
          as a lumped pressure-drop element.
  DR      diameter reduction at a lesion's deepest point, 1 - r_min / r_ref (radius
          ratio = diameter ratio). The table's DR % is the largest over the segment's
          lesions; "–" when the segment has none.
  FFR     the cycle-mean pressure at the segment's distal end over the cycle-mean
          inlet pressure, last (converged) beat (result key ffr_distal).
"""
import csv
import json

import numpy as np

from .solve_tools import result_state
from .stl_tools import load_tree

GREEN_MIN = 0.90          # FFR >= 0.90 green
FLAG_BELOW = 0.80         # FFR < 0.80 red, and the row is flagged


def ffr_class(v):
    """'ffr_green' | 'ffr_amber' | 'ffr_red' (theme colour keys); None = no value."""
    if v is None or not np.isfinite(v):
        return None
    if v >= GREEN_MIN:
        return "ffr_green"
    return "ffr_amber" if v >= FLAG_BELOW else "ffr_red"


def load_result(result_path, tree_path):
    """The result in the form the tab and the report show it."""
    with open(result_path) as f:
        r = json.load(f)
    _meta, segs = load_tree(tree_path)
    ffr, les = r.get("ffr_distal", {}), r.get("lesions", {})
    rows = []
    for sg in segs:
        n = sg["name"]
        v = ffr.get(n)
        drs = [d["dr"] for d in les.get(n, [])]
        nl = int(r.get("n_lesions", {}).get(n, len(drs)))
        low = v is not None and v < FLAG_BELOW
        rows.append(dict(name=n, ffr=v, length_mm=sg["length_mm"], r_min_mm=sg["r_min_mm"],
                         dr_pct=100.0 * max(drs) if drs else None, lesions=nl,
                         low=low, flagged=low or nl > 0, centerline=sg["centerline"]))
    wa = r.get("waves_all") or {}
    cycles = len(wa.get("cycle_start", [])) or None
    return dict(path=result_path, tree=tree_path, raw=r, rows=rows,
                state=result_state(r), converged=bool(r.get("converged")),
                valid=bool(r.get("valid", True)), problems=r.get("problems", []),
                cycles=cycles, solver=r.get("solver", "?"),
                period_s=(r.get("inlet") or {}).get("period_s") or r.get("inlet_period_s"),
                waves=waveforms(r))


def fmt_row(row):
    """Table strings: Segment, FFR, L [mm], r min, DR %, Lesions."""
    f = lambda v, p: "–" if v is None else f"{v:.{p}f}"          # noqa: E731
    return [row["name"], f(row["ffr"], 2), f(row["length_mm"], 1), f(row["r_min_mm"], 2),
            "–" if row["dr_pct"] is None else f"{row['dr_pct']:.0f}", str(row["lesions"])]


# ---------------------------------------------------------------- waveforms
def waveforms(r):
    """dict(t, cycle_start, all_beats, items=[dict(key, label, kind, unit, y)]).

    Every beat when the solve kept them (waves_all); otherwise the last beat only
    (waves, flow converted from g/s to mL/s). Empty items when there are none."""
    wa = r.get("waves_all")
    if wa and wa.get("t"):
        t = np.asarray(wa["t"], float)
        cs = [float(c) for c in wa["cycle_start"]]
        qin, qout = wa["qin_ml_s"], wa["qout_ml_s"]
        all_beats = True
    else:
        w = r.get("waves") or {}
        if not w.get("t"):
            return dict(t=np.zeros(0), cycle_start=[], all_beats=False, items=[])
        t = np.asarray(w["t"], float)
        k = 1e3 / w.get("rho", 1060.0)                 # g/s -> mL/s
        qin = (np.asarray(w["qin_g_s"]) * k).tolist()
        qout = (np.asarray(w["qout_g_s"]) * k).tolist()
        cs = [float(t[0])]
        wa, all_beats = w, False
    n = len(t)

    def cols(a, m):
        a = np.asarray(a, float).reshape(n, -1) if len(a) else np.zeros((n, 0))
        return [a[:, i] for i in range(min(m, a.shape[1]))]
    roots, terms = wa.get("roots", []), wa.get("terminals", [])
    items = [dict(key="pa", label="Inlet pressure", kind="pressure", unit="mmHg",
                  y=np.asarray(wa["pa_mmhg"], float))]
    for name, y in zip(roots, cols(qin, len(roots))):
        items.append(dict(key=f"qin:{name}", label=f"Inlet flow · {name}", kind="flow",
                          unit="mL/s", y=y))
    pout, qo = cols(wa["pout_mmhg"], len(terms)), cols(qout, len(terms))
    for k, name in enumerate(terms):
        items.append(dict(key=f"pout:{name}", label=f"Outlet pressure · {name}",
                          kind="pressure", unit="mmHg", y=pout[k]))
        items.append(dict(key=f"qout:{name}", label=f"Outlet flow · {name}", kind="flow",
                          unit="mL/s", y=qo[k]))
    return dict(t=t, cycle_start=cs, all_beats=all_beats, items=items)


def series(w, item, last_beat=False):
    """(t, y, beat boundaries) to plot. Last beat: time from 0 at that beat's start."""
    t, y, cs = w["t"], item["y"], list(w["cycle_start"])
    if not last_beat or not cs:
        end = t[-1] if len(t) else 0.0
        T = cs[1] - cs[0] if len(cs) > 1 else None
        bounds = cs + ([cs[-1] + T] if T and cs[-1] + T <= end + 0.02 * T else [])
        return t, y, bounds
    m = t >= cs[-1] - 1e-12
    T = cs[1] - cs[0] if len(cs) > 1 else (t[-1] - cs[-1])
    return t[m] - cs[-1], y[m], [0.0, T]


# ---------------------------------------------------------------- CSV export
def write_ffr_csv(path, res):
    head = "Pd/Pa (rest)" if res["state"] == "rest" else "FFR"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Segment", head, "L [mm]", "r min [mm]", "DR [%]", "Lesions"])
        for row in res["rows"]:
            w.writerow([row["name"],
                        "" if row["ffr"] is None else f"{row['ffr']:.6f}",
                        f"{row['length_mm']:.3f}", f"{row['r_min_mm']:.4f}",
                        "" if row["dr_pct"] is None else f"{row['dr_pct']:.2f}",
                        row["lesions"]])
    return path


def write_waveforms_csv(path, res):
    """One file: time + one column per inlet/outlet quantity, every beat solved."""
    w = res["waves"]
    if not w["items"]:
        raise ValueError("this result has no waveforms")
    names = [f"{it['label'].replace(' · ', ' ')} [{it['unit']}]" for it in w["items"]]
    data = np.column_stack([w["t"]] + [it["y"] for it in w["items"]])
    with open(path, "w", newline="", encoding="utf-8") as f:
        cw = csv.writer(f)
        cw.writerow(["Time [s]"] + names)
        for row in data:
            cw.writerow([f"{v:.6g}" for v in row])
    return path
