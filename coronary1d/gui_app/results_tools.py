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
import os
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


# ================================================================ FFR colour scale
# One scale for every place FFR is coloured (3D tree, FFR surface, table, legend):
#   FFR >= 0.90          green
#   0.80 <= FFR < 0.90   smooth yellow (just below 0.90) -> orange (at 0.80)
#   FFR < 0.80           red, darkening linearly toward 0.60, darkest below 0.60
# Sharp changes at exactly 0.90 and 0.80, so 0.79 is never orange and 0.89 never green.
FFR_PALETTE = dict(green="#3aa757", yellow="#f2cf2e", orange="#f07e1f",
                   red="#e0332a", red_dark="#6e0f0b")
RED_DARKEST = 0.60
FFR_SCALE_RANGE = (0.50, 1.00)     # value range of the colour table / colour bar


def _hex_rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])


def ffr_rgb(v, palette=None):
    """(r, g, b) in 0..1 for an FFR value; None for None / NaN (draw it neutral)."""
    if v is None or not np.isfinite(v):
        return None
    p = {k: _hex_rgb(c) for k, c in (palette or FFR_PALETTE).items()}
    if v >= GREEN_MIN:
        c = p["green"]
    elif v >= FLAG_BELOW:
        t = (GREEN_MIN - v) / (GREEN_MIN - FLAG_BELOW)        # 0 at 0.90 .. 1 at 0.80
        c = (1 - t) * p["yellow"] + t * p["orange"]
    else:
        t = min((FLAG_BELOW - v) / (FLAG_BELOW - RED_DARKEST), 1.0)   # 0 at 0.80 .. 1 at 0.60
        c = (1 - t) * p["red"] + t * p["red_dark"]
    return tuple(float(x) for x in c)


def ffr_hex(v, palette=None):
    c = ffr_rgb(v, palette)
    return None if c is None else "#" + "".join(f"{round(x * 255):02x}" for x in c)


def ffr_legend_html(quantity="FFR", invalid=False, palette=None):
    """The legend under both 3D views (rich text), drawn from ffr_rgb itself."""
    sq = lambda v: f'<span style="color:{ffr_hex(v, palette)}">■</span>'   # noqa: E731
    txt = (f"{quantity} {sq(0.95)} ≥ 0.90 green · {sq(0.895)}{sq(0.85)}{sq(0.80)} "
           f"0.80–0.90 yellow → orange · {sq(0.79)}{sq(0.70)}{sq(0.60)} &lt; 0.80 red "
           f"(darkest ≤ {RED_DARKEST:.2f})")
    return txt + (" · result invalid: not coloured" if invalid else "")


def ffr_color_table(n=1000, palette=None):
    """(lo, hi, rgb (n, 3)): table for a VTK lookup table over FFR_SCALE_RANGE.

    Entry i covers [lo + i*h, lo + (i+1)*h), h = (hi-lo)/n, coloured at its centre. With
    n = 1000 over 0.50..1.00 the bin edges fall exactly on 0.80 and 0.90."""
    lo, hi = FFR_SCALE_RANGE
    h = (hi - lo) / n
    rgb = np.array([ffr_rgb(lo + (i + 0.5) * h, palette) for i in range(n)])
    return lo, hi, rgb


# ================================================================ FFR along the centerline
def arc_length(pts):
    """Cumulative arc length of a polyline (same units as pts), starting at 0."""
    pts = np.asarray(pts, float)
    if len(pts) < 2:
        return np.zeros(len(pts))
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])


def node_ffr_at(x, x_nodes, f_nodes):
    """FFR at positions x along a vessel from the solver's nodes (x in the nodes' unit).

    Linear between nodes, clamped at the ends. A lesion is cut into the vessel as two
    nodes at the same x (proximal, distal) with a pressure jump between them: positions
    before the cut take the proximal side, positions at or after it the distal side."""
    xn = np.asarray(x_nodes, float)
    fn = np.asarray(f_nodes, float)
    x = np.atleast_1d(np.asarray(x, float))
    if len(xn) == 1:
        return np.full(len(x), fn[0])
    i = np.searchsorted(xn, x, side="right") - 1            # last node with xn <= x
    i = np.clip(i, 0, len(xn) - 1)
    out = fn[i].copy()
    inner = (i < len(xn) - 1) & (x >= xn[0])
    j = i[inner]
    t = (x[inner] - xn[j]) / (xn[j + 1] - xn[j])            # xn[j+1] > xn[j] by construction
    out[inner] = fn[j] + t * (fn[j + 1] - fn[j])
    out[x < xn[0]] = fn[0]
    return out


def _radius_mm(v, s_mm):
    """Lumen radius [mm] at arc positions s_mm (0..length), as the solver reads it."""
    L = float(v["length_cm"]) * 10.0
    if v.get("radius_profile_cm"):
        r = np.asarray(v["radius_profile_cm"], float) * 10.0
        return np.interp(s_mm, np.linspace(0.0, L, len(r)), r)
    ra = float(v.get("r0_cm", np.nan)) * 10.0
    rb = float(v.get("r_end_cm", v.get("r0_cm", np.nan))) * 10.0
    return ra + (rb - ra) * np.clip(np.asarray(s_mm) / L, 0, 1)


ARC_TOL = 0.02          # warn when centerline arc length and length_cm differ by more


def centerline_ffr(tree, result):
    """FFR on every exported centerline point.

    tree: the tree JSON dict (vessels with "_centerline_mm"); result: the <tree>_ffr.json
    dict (top-level "centerline": {vessel: {x_cm, ffr}}).

    The solver's position along a vessel is x in [0, length_cm]. The centerline's own
    arc length is scaled onto that range (s * length / arc), so both ends match exactly;
    a warning is returned when the two lengths differ by more than ARC_TOL.

    Returns (per_vessel, warnings). per_vessel[name] = dict(pts (N,3) mm, s_mm (N,)
    distance along the vessel in the solver's coordinate, ffr (N,), x_nodes_mm, f_nodes,
    length_mm, arc_mm, root)."""
    nodes = result.get("centerline") or {}
    out, warns = {}, []
    for v in tree.get("vessels", []):
        n = v["name"]
        cl = v.get("_centerline_mm")
        if not cl or len(cl) < 2 or n not in nodes:
            if n not in nodes:
                warns.append(f"{n}: no FFR along this vessel in the result")
            continue
        pts = np.asarray(cl, float)
        s = arc_length(pts)
        arc, L = float(s[-1]), float(v["length_cm"]) * 10.0
        if arc <= 0:
            warns.append(f"{n}: centerline has zero length")
            continue
        if abs(arc - L) > ARC_TOL * L:
            warns.append(f"{n}: centerline arc length {arc:.2f} mm differs from "
                         f"length_cm ({L:.2f} mm) by {100 * abs(arc - L) / L:.1f} % "
                         f"(> {100 * ARC_TOL:.0f} %); FFR placed by scaled distance")
        s_mm = s * (L / arc)
        xn = np.asarray(nodes[n]["x_cm"], float) * 10.0
        fn = np.asarray(nodes[n]["ffr"], float)
        out[n] = dict(pts=pts, s_mm=s_mm, ffr=node_ffr_at(s_mm, xn, fn), x_nodes_mm=xn,
                      f_nodes=fn, length_mm=L, arc_mm=arc, root=v.get("parent") is None,
                      vessel=v)
    return out, warns


def line_with_cuts(c, with_distance=False):
    """(pts, ffr) for drawing one vessel of centerline_ffr's output as a line coloured
    along its length. Each lesion cut is inserted as two coincident points (proximal,
    then distal value), so the colour steps at the cut instead of blending over the
    next centerline interval. with_distance: also each point's distance along the
    vessel [mm]."""
    pts, s, f = c["pts"], c["s_mm"], c["ffr"]
    xn, fn = c["x_nodes_mm"], c["f_nodes"]
    cuts = [i for i in np.flatnonzero(np.diff(xn) == 0) if s[0] < xn[i] < s[-1]]
    if not cuts:
        return (pts, f, s) if with_distance else (pts, f)
    P, F = [pts], [f]
    for i in cuts:
        x = xn[i]
        q = np.array([np.interp(x, s, pts[:, j]) for j in range(3)])
        P += [q[None], q[None]]
        F += [np.array([fn[i]]), np.array([fn[i + 1]])]
    key = np.concatenate([s] + [np.array([xn[i] - 1e-9, xn[i] + 1e-9])
                                for i in cuts for _ in [0]])
    o = np.argsort(key, kind="stable")
    if with_distance:
        S = np.concatenate([s] + [np.array([xn[i], xn[i]]) for i in cuts])
        return np.vstack(P)[o], np.concatenate(F)[o], S[o]
    return np.vstack(P)[o], np.concatenate(F)[o]


def tree_lines(tree_path, raw):
    """{vessel: (pts (N,3) mm, ffr (N,))} for the 3D tree, and warnings (for the log)."""
    with open(tree_path, encoding="utf-8") as fh:
        tree = json.load(fh)
    cl, warns = centerline_ffr(tree, raw)
    return {n: line_with_cuts(c) for n, c in cl.items()}, warns


def tree_line_distances(tree_path, raw):
    """{vessel: distance along it [mm] at every point tree_lines draws}."""
    with open(tree_path, encoding="utf-8") as fh:
        tree = json.load(fh)
    cl, _ = centerline_ffr(tree, raw)
    return {n: line_with_cuts(c, with_distance=True)[2] for n, c in cl.items()}


# ================================================================ hover probe
def probe_point(ids, weights, ffr, dist, seg=None):
    """FFR and distance at a picked point, interpolated inside the picked cell.

    ids / weights: the cell's corners and their barycentric (triangle) or linear (line)
    weights. seg (surface only): branch id per point; the corner with the largest
    weight picks the branch and only that branch's corners are averaged, so a point
    on the seam between two branches never mixes their values.
    Returns (ffr, distance_mm, branch id or None), or None where there is no value
    (no branch, NaN)."""
    ids = np.asarray(ids, np.int64)
    w = np.clip(np.asarray(weights, float), 0.0, None)
    if not len(ids) or w.sum() <= 0:
        return None
    k = None
    if seg is not None:
        k = int(seg[ids[int(np.argmax(w))]])
        if k < 0:
            return None
        w = np.where(np.asarray(seg)[ids] == k, w, 0.0)
    f = np.asarray(ffr)[ids]
    ok = np.isfinite(f) & (w > 0)
    if not ok.any():
        return None
    w = w[ok] / w[ok].sum()
    return (float(w @ f[ok]), float(w @ np.asarray(dist)[ids][ok]), k)


def probe_at_nodes(hit, x_nodes_mm, f_nodes):
    """FFR at the probed distance from the solver's own nodes, instead of the corners'
    blended FFR: inside a triangle or line piece that straddles a lesion cut, blending
    would invent a value between the proximal and distal FFR; the distance is
    continuous, so the value read at it keeps the step exact.
    hit: probe_point's (ffr, distance_mm, branch) or None -> same tuple or None."""
    if hit is None:
        return None
    return (float(node_ffr_at(hit[1], x_nodes_mm, f_nodes)[0]), hit[1], hit[2])


def node_table(raw):
    """{vessel: (x_nodes_mm, f_nodes)} from a result's per-vessel node FFR."""
    return {n: (np.asarray(c["x_cm"], float) * 10.0, np.asarray(c["ffr"], float))
            for n, c in (raw.get("centerline") or {}).items()}


def probe_text(quantity, value, pa_mean_mmhg, segment, distance_mm):
    """Tooltip text: '<quantity> 0.873 · 79.1 mmHg' / '<segment> · 12.4 mm along'.
    Pressure = value x the run's own mean aortic pressure (omitted if unknown)."""
    p = ""
    if pa_mean_mmhg is not None and np.isfinite(pa_mean_mmhg):
        p = f" · {value * pa_mean_mmhg:.1f} mmHg"
    return f"{quantity} {value:.3f}{p}\n{segment} · {distance_mm:.1f} mm along"


# ================================================================ FFR on the STL surface
MAP_VERSION = 1           # bump when the mapping changes: old caches are rebuilt
SAMPLE_MM = 0.1           # centerline resampling step for the mapping
K_NEAR = 32               # candidate centerline samples per vertex
MAX_D_OVER_R = 2.5        # farther than this many local radii from every branch: NaN
MIN_COS = 0.3             # outward normal must point away from the branch's centerline
BEHIND_ROOT = 0.25        # this many root radii behind a root's first point: NaN (aorta)


def _samples(cl):
    """Every vessel's centerline resampled every SAMPLE_MM: points, unit tangents, local
    radius, distance along the vessel (solver coordinate), vessel index."""
    P, T, R, S, V = [], [], [], [], []
    names = list(cl)
    for k, n in enumerate(names):
        c = cl[n]
        L = c["length_mm"]
        m = max(int(np.ceil(L / SAMPLE_MM)) + 1, 2)
        s = np.linspace(0.0, L, m)
        p = np.column_stack([np.interp(s, c["s_mm"], c["pts"][:, j]) for j in range(3)])
        t = np.gradient(p, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
        P.append(p), T.append(t), S.append(s), V.append(np.full(m, k))
        R.append(_radius_mm(c["vessel"], s))
    return (names, np.vstack(P), np.vstack(T), np.concatenate(R), np.concatenate(S),
            np.concatenate(V))


def _vertex_normals(vertices, faces):
    """Area-weighted vertex normals and each vertex's connected-body label."""
    import trimesh
    from stlprep.mesh import face_components
    m = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    _, vlab = face_components(m)
    return np.asarray(m.vertex_normals, float), vlab


def _candidates(v, nrm, kd, P, T, R, S, VI, is_root, k):
    """Per vertex: candidate sample ids, d/r, cos(normal, centerline->vertex), admissible
    by distance and ostium (not yet by normal), and the signed along-tangent offset."""
    _, idx = kd.query(v, k=k)
    idx = idx.reshape(len(v), k)
    dv = v[:, None, :] - P[idx]                                   # (n, k, 3)
    d = np.maximum(np.linalg.norm(dv, axis=2), 1e-12)
    r = np.maximum(R[idx], 1e-6)
    cos = np.einsum("nkj,nj->nk", dv, nrm) / d
    along = np.einsum("nkj,nkj->nk", dv, T[idx])
    ok = d / r < MAX_D_OVER_R
    near_ostium = is_root[VI[idx]] & (S[idx] < 3.0 * r)
    ok &= ~(near_ostium & (S[idx] + along < -BEHIND_ROOT * r))     # behind a root's start
    return idx, np.abs(np.log(d / r)), cos, ok, along


def map_surface(vertices, faces, cl, chunk=40000):
    """Assign every surface vertex a branch and a distance along it.

    For each vertex, the K_NEAR nearest resampled centerline points (all vessels) are
    candidates. A candidate is admissible when
      * the vertex lies within MAX_D_OVER_R local radii of it (d / r),
      * the vertex's outward normal points away from it (cos > MIN_COS): a vertex on a
        thick vessel's wall is never taken by a thin branch running along that wall,
      * near a root vessel's first point: the vertex is not behind it (the aorta).
    Among admissible candidates, the one whose wall the vertex lies on best wins:
    minimum |log(d / r)| (0 = exactly on that branch's lumen radius). No admissible
    candidate: no branch (-1, shown as NaN), e.g. the aorta.

    Normal orientation is checked per connected body first (a body wound inward has its
    normals flipped), so open or inconsistently wound STLs work too.

    Returns dict(names, seg (N,) int (-1 = none), s_mm (N,) distance along the branch
    in the solver's coordinate, flipped_bodies)."""
    from scipy.spatial import cKDTree

    V = np.asarray(vertices, float)
    F = np.asarray(faces, np.int64)
    names, P, T, R, S, VI = _samples(cl)
    is_root = np.array([cl[n]["root"] for n in names])
    L_of = np.array([cl[n]["length_mm"] for n in names])
    nrm, vlab = _vertex_normals(V, F)
    kd = cKDTree(P)
    k = min(K_NEAR, len(P))
    args = (kd, P, T, R, S, VI, is_root, k)

    # orientation: on up to 2000 vertices per body, the best candidate ignoring normals
    rng = np.random.default_rng(0)
    flipped = []
    for body in np.unique(vlab[vlab >= 0]):
        ids = np.flatnonzero(vlab == body)
        ids = ids if len(ids) <= 2000 else rng.choice(ids, 2000, replace=False)
        idx, score, cos, ok, _ = _candidates(V[ids], nrm[ids], *args)
        score = np.where(ok, score, np.inf)
        b = np.argmin(score, axis=1)
        rows = np.arange(len(ids))
        got = np.isfinite(score[rows, b])
        if got.any() and np.median(cos[rows, b][got]) < 0:
            nrm[vlab == body] *= -1
            flipped.append(int(body))

    seg = np.full(len(V), -1, np.int64)
    s_out = np.full(len(V), np.nan)
    for a in range(0, len(V), chunk):
        v = V[a:a + chunk]
        idx, score, cos, ok, along = _candidates(v, nrm[a:a + chunk], *args)
        score = np.where(ok & (cos > MIN_COS), score, np.inf)
        best = np.argmin(score, axis=1)
        rows = np.arange(len(v))
        got = np.isfinite(score[rows, best])
        b = idx[rows, best]
        vi = VI[b]
        s = np.clip(S[b] + np.clip(along[rows, best], -SAMPLE_MM, SAMPLE_MM), 0.0, L_of[vi])
        seg[a:a + chunk] = np.where(got, vi, -1)
        s_out[a:a + chunk] = np.where(got, s, np.nan)
    return dict(names=names, seg=seg, s_mm=s_out, flipped_bodies=flipped)


def surface_values(mapping, cl, pa_mean_mmhg):
    """Point arrays for the mapped surface: FFR, pressure_mmHg, SegmentId, SegmentName,
    distance_mm (NaN / -1 / "" where no branch)."""
    seg, s = mapping["seg"], mapping["s_mm"]
    ffr = np.full(len(seg), np.nan)
    for k, n in enumerate(mapping["names"]):
        m = seg == k
        if m.any():
            ffr[m] = node_ffr_at(s[m], cl[n]["x_nodes_mm"], cl[n]["f_nodes"])
    names = np.array([""] + list(mapping["names"]), dtype=object)
    return dict(FFR=ffr, pressure_mmHg=ffr * float(pa_mean_mmhg),
                SegmentId=seg.astype(np.int32), SegmentName=names[seg + 1],
                distance_mm=s)


# ---------------------------------------------------------------- STL, cache, state
def surface_source(tree):
    """(stl_path or None, units) recorded by the converter in the tree JSON."""
    return tree.get("_source_stl") or None, tree.get("_units") or "mm"


def tree_stl(tree_path):
    """(stl_path or None, units) of a tree file (see surface_source)."""
    with open(tree_path, encoding="utf-8") as fh:
        return surface_source(json.load(fh))


def branch_faces(faces, seg_id, k):
    """Faces of branch k: at least two of their three vertices assigned to it."""
    F = np.asarray(faces)
    return F[(np.asarray(seg_id)[F] == k).sum(axis=1) >= 2]


def branch_at(point_ids, pcoords, seg_id, names):
    """Branch name under a picked triangle: the vertex with the largest barycentric
    weight decides; None over a part that belongs to no branch."""
    ids = list(point_ids)
    if len(ids) == 3:
        r, s = pcoords[0], pcoords[1]
        w = [1.0 - r - s, r, s]
        v = ids[int(np.argmax(w))]
    elif ids:
        v = ids[0]
    else:
        return None
    k = int(seg_id[v])
    return names[k] if 0 <= k < len(names) else None


def surface_cache_path(result_path):
    """<tree>_surface_ffr.vtp next to the result <tree>_ffr.json."""
    d, b = os.path.split(result_path)
    stem = b[:-len("_ffr.json")] if b.endswith("_ffr.json") else os.path.splitext(b)[0]
    return os.path.join(d, f"{stem}_surface_ffr.vtp")


def _same_path(a, b):
    return bool(a and b) and os.path.normcase(os.path.abspath(a)) == \
        os.path.normcase(os.path.abspath(b))


def write_surface_vtp(path, vertices, faces, arrays, meta):
    """Binary XML PolyData (opens in ParaView). meta -> field data (strings / numbers)."""
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
    from vtkmodules.vtkCommonCore import vtkPoints, vtkStringArray
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
    from vtkmodules.vtkIOXML import vtkXMLPolyDataWriter

    pd = vtkPolyData()
    pts = vtkPoints()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray(vertices, np.float64), deep=True))
    pd.SetPoints(pts)
    f = np.asarray(faces, np.int64)
    cells = vtkCellArray()
    cells.SetData(numpy_to_vtkIdTypeArray(np.arange(0, 3 * len(f) + 1, 3, dtype=np.int64),
                                          deep=True),
                  numpy_to_vtkIdTypeArray(f.ravel(), deep=True))
    pd.SetPolys(cells)
    for name, a in arrays.items():
        if name == "SegmentName":
            sa = vtkStringArray()
            sa.SetName(name)
            sa.SetNumberOfValues(len(a))
            for i, x in enumerate(a):
                sa.SetValue(i, x)
            pd.GetPointData().AddArray(sa)
        else:
            va = numpy_to_vtk(np.ascontiguousarray(a), deep=True)
            va.SetName(name)
            pd.GetPointData().AddArray(va)
    pd.GetPointData().SetActiveScalars("FFR")
    for k, x in meta.items():
        if isinstance(x, (list, tuple)):
            sa = vtkStringArray()
            sa.SetName(k)
            for y in x:
                sa.InsertNextValue(str(y))
            pd.GetFieldData().AddArray(sa)
        elif isinstance(x, str):
            sa = vtkStringArray()
            sa.SetName(k)
            sa.InsertNextValue(x)
            pd.GetFieldData().AddArray(sa)
        else:
            va = numpy_to_vtk(np.array([float(x)]), deep=True)
            va.SetName(k)
            pd.GetFieldData().AddArray(va)
    w = vtkXMLPolyDataWriter()
    w.SetFileName(path)
    w.SetInputData(pd)
    w.SetDataModeToAppended()
    w.SetCompressorTypeToZLib()
    if not w.Write():
        raise IOError(f"vtk failed to write {path}")
    return path


def read_surface_vtp(path):
    """-> (vertices, faces, arrays, meta) from write_surface_vtp's file."""
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkIOXML import vtkXMLPolyDataReader
    r = vtkXMLPolyDataReader()
    r.SetFileName(path)
    r.Update()
    pd = r.GetOutput()
    if pd.GetNumberOfPoints() == 0:
        raise IOError(f"empty or unreadable surface file {path}")
    V = vtk_to_numpy(pd.GetPoints().GetData()).astype(float)
    F = vtk_to_numpy(pd.GetPolys().GetConnectivityArray()).reshape(-1, 3).astype(np.int64)
    arrays = {}
    p = pd.GetPointData()
    for i in range(p.GetNumberOfArrays()):
        a = p.GetAbstractArray(i)
        if a.GetName() == "SegmentName":
            arrays["SegmentName"] = np.array([a.GetValue(j) for j in
                                              range(a.GetNumberOfValues())], dtype=object)
        else:
            arrays[a.GetName()] = vtk_to_numpy(a).copy()
    meta = {}
    fd = pd.GetFieldData()
    for i in range(fd.GetNumberOfArrays()):
        a = fd.GetAbstractArray(i)
        if a.IsA("vtkStringArray"):
            vals = [a.GetValue(j) for j in range(a.GetNumberOfValues())]
            meta[a.GetName()] = vals if a.GetName() == "segment_names" else vals[0]
        else:
            meta[a.GetName()] = float(vtk_to_numpy(a)[0])
    return V, F, arrays, meta


def _cache_ok(cache, result_path, tree_path, stl):
    if not os.path.exists(cache):
        return False
    t = os.path.getmtime(cache)
    if any(os.path.getmtime(p) >= t for p in (result_path, tree_path, stl)):
        return False
    try:
        _, _, _, meta = read_surface_vtp(cache)
    except Exception:
        return False
    return meta.get("map_version") == MAP_VERSION and _same_path(meta.get("source_stl"), stl)


def surface_ffr(tree_path, result_path, stl_path=None, use_cache=True):
    """FFR on the STL surface, for the Results tab's FFR-surface view.

    stl_path overrides the tree's "_source_stl" (the user located a moved STL).
    Returns dict(state, ...):
      state "no_stl"         the tree records no source STL (e.g. a synthetic tree)
      state "stl_not_found"  it does, but the file is not there: stl = that path
      state "ok"             vertices, faces, arrays (see surface_values), names,
                             cache (path), cached (bool), stl, units, warnings, stats
    """
    with open(tree_path, encoding="utf-8") as fh:
        tree = json.load(fh)
    with open(result_path, encoding="utf-8") as fh:
        result = json.load(fh)
    stl, units = surface_source(tree)
    stl = stl_path or stl
    if not stl:
        return dict(state="no_stl")
    if not os.path.exists(stl):
        return dict(state="stl_not_found", stl=stl)
    cache = surface_cache_path(result_path)
    cl, warns = centerline_ffr(tree, result)
    if use_cache and _cache_ok(cache, result_path, tree_path, stl):
        V, F, arrays, meta = read_surface_vtp(cache)
        cached = True
        names = meta.get("segment_names", [])
    else:
        from stlprep.mesh import load_mesh
        mesh, rep = load_mesh(stl, units, strict=False)
        V, F = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64)
        mp = map_surface(V, F, cl)
        arrays = surface_values(mp, cl, result.get("pa_mean_mmhg", np.nan))
        names = mp["names"]
        if mp["flipped_bodies"]:
            warns.append(f"normals flipped on {len(mp['flipped_bodies'])} inward-wound "
                         "body/bodies of the STL")
        write_surface_vtp(cache, V, F, arrays, dict(
            map_version=MAP_VERSION, source_stl=os.path.abspath(stl), units=units,
            result=os.path.abspath(result_path), tree=os.path.abspath(tree_path),
            pa_mean_mmhg=float(result.get("pa_mean_mmhg", np.nan)),
            quantity="Pd/Pa (rest)" if result_state(result) == "rest" else "FFR",
            segment_names=list(names)))
        cached = False
    seg = arrays["SegmentId"]
    nan_frac = float(np.mean(seg < 0)) if len(seg) else 1.0
    if nan_frac > 0.5:
        warns.append(f"{100 * nan_frac:.0f} % of the surface matches no branch: is this "
                     "the STL the tree was converted from?")
    return dict(state="ok", vertices=V, faces=F, arrays=arrays, names=list(names),
                cache=cache, cached=cached, stl=stl, units=units, warnings=warns,
                stats=dict(n_vertices=len(V), n_faces=len(F), unassigned_fraction=nan_frac))
