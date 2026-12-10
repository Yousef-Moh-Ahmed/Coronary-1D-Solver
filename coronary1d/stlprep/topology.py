"""Stage 3a: branch trees -> one networkx DiGraph with measured geometry on every edge.

Nodes: inlet / outlet / junction / ostium / aortic_inlet / aortic_outlet, with exact
coordinates. Edges (directed proximal -> distal) carry:

    pts (n,3) mm, s (n,) mm arc length, length_mm
    r_mis (n,)     maximum inscribed sphere radius -- distance to the wall
    r_slice (n,)   sqrt(A/pi) of the perpendicular cross-section, NaN where unmeasured
    r_solver (n,)  r_slice refilled + Savitzky-Golay smoothed: what the solver gets
    r_ref (n,)     healthy exponential reference taper
    r_prox, r_dist mean R_MIS just outside the junction zones at each end
    v_prox, v_dist unit tangents leaving the proximal / arriving at the distal node
    region         'aorta' | 'ostial_stub' | 'coronary'

Why two radii: CLAUDE.md's measured rule -- solver radius comes from perpendicular
slice area, never from the inscribed sphere (eccentric 3:1 lesion: slicing +3.3%,
MISR -33.9% at the throat). R_MIS is still the right quantity for the CENTERLINE (it is
what the Eikonal path is built on) and is exported for inspection.
"""

import networkx as nx
import numpy as np

from .centerline import arclength, resample

def stl_to_tree():
    """The slicing / reference-fit / refill functions (stlprep.sections). Kept under
    this name for callers written when they lived in tools/stl_to_tree.py."""
    from . import sections
    return sections


def assemble(trees, ds):
    """Merge per-component BranchTrees into one DiGraph with globally unique node ids,
    resampling every edge at ds with its end points kept exactly on the nodes."""
    G = nx.DiGraph()
    for t, (T, tree_id) in enumerate(trees):
        off = {nid: f"n{t}_{nid}" for nid in T.nodes}
        for nid, nd in T.nodes.items():
            G.add_node(off[nid], xyz=nd["xyz"], kind=nd["kind"], loop=nd["loop"],
                       tree=tree_id)
        for e in T.edges:
            pts = np.asarray(e["pts"], float)
            pts[0], pts[-1] = T.nodes[e["u"]]["xyz"], T.nodes[e["v"]]["xyz"]
            pts = _dedupe(pts)
            q, s, _ = resample(pts, ds)
            G.add_edge(off[e["u"]], off[e["v"]], pts=q, s=s, length_mm=float(s[-1]),
                       region="coronary", tree=tree_id)
    _relabel_edges(G)
    return G


def _dedupe(p):
    keep = np.concatenate([[True], np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-9])
    keep[-1] = True
    return p[keep]


def _relabel_edges(G):
    for k, (u, v) in enumerate(nx.topological_sort(nx.line_graph(G))):
        G.edges[u, v]["eid"] = k


def mark_aorta(G, ds, mis_fn, n_coronary_ostia=2):
    """With an aortic trunk: tag its edges, and split each branch leaving it where its
    centerline exits the aortic lumen. That exit point is the OSTIUM: the vessel starts
    there, and the piece inside the aorta becomes an 'ostial_stub'.

    Only the `n_coronary_ostia` ostia closest to the aortic inlet (by arc length along
    the aorta) are coronary: the coronaries are the first branches of the aorta, off the
    sinuses just above the valve. Ranking by calibre instead is wrong on real data --
    on VMR 0069 the two aortic-arch branches (r 4.7 and 3.4 mm) out-ranked both
    coronaries and were labelled RCA and LM. Later branches become 'aortic_branch'
    (whole subtree) and are not exported to the solver.

    Returns [(ostium node, arc position mm, is_coronary)] in aortic order."""
    a_in = next(n for n, d in G.nodes(data=True) if d["kind"] == "aortic_inlet")
    a_out = next(n for n, d in G.nodes(data=True) if d["kind"] == "aortic_outlet")
    trunk = nx.shortest_path(G, a_in, a_out)
    aorta_edges = list(zip(trunk[:-1], trunk[1:]))
    for u, v in aorta_edges:
        G.edges[u, v]["region"] = "aorta"
    ap = np.vstack([G.edges[e]["pts"] for e in aorta_edges])
    ar = mis_fn(ap)
    sa = np.concatenate([G.edges[e]["s"] + off for e, off in
                         zip(aorta_edges, np.cumsum([0.0] + [G.edges[e]["length_mm"]
                                                             for e in aorta_edges[:-1]]))])
    from scipy.spatial import cKDTree
    kd = cKDTree(ap)
    ostia = []
    for n in trunk:
        for c in list(G.successors(n)):
            if (n, c) in aorta_edges:
                continue
            e = G.edges[n, c]
            d, j = kd.query(e["pts"])
            out = np.flatnonzero(d > ar[j])
            if not len(out):
                raise ValueError(f"branch {n}->{c} never leaves the aortic lumen")
            o = int(np.clip(out[0], 1, len(e["pts"]) - 2))
            new = f"{n}_ostium{len(ostia)}"
            G.add_node(new, xyz=e["pts"][o].copy(), kind="ostium", loop=None,
                       tree=e["tree"])
            data = dict(e)
            G.remove_edge(n, c)
            for (a, b, sl, region) in ((n, new, slice(0, o + 1), "ostial_stub"),
                                       (new, c, slice(o, None), "coronary")):
                p = _dedupe(data["pts"][sl])
                q, s, _ = resample(p, ds)
                G.add_edge(a, b, pts=q, s=s, length_mm=float(s[-1]), region=region,
                           tree=data["tree"])
            ostia.append((new, float(sa[kd.query(e["pts"][o])[1]])))
    ostia.sort(key=lambda t: t[1])
    out = []
    for k, (n, pos) in enumerate(ostia):
        coronary = k < n_coronary_ostia
        if not coronary:
            sub = [(n, w) for w in G.successors(n)]
            sub += list(nx.edge_dfs(G, list(G.successors(n))))
            for e in sub + [(p, n) for p in G.predecessors(n)]:
                G.edges[e]["region"] = "aortic_branch"
        out.append((n, pos, coronary))
    _relabel_edges(G)
    return out


def mark_aortic_stump(G, ds, mis_fn, inlet_radius, min_bulb_mm=3.0, bulb_frac=0.35):
    """A coronary tree whose inlet loop is AORTIC in calibre (radius `inlet_radius` >=
    Config.aorta_min_radius_mm) but with no aortic outlet: a closed aortic-root bulb cut
    open once (the Carson 2019 FFR benchmark surfaces: inlet r 15.7 mm). Without this the
    root vessel started inside the bulb (r up to 15 mm) and the solver saw a 30 mm tube
    narrowing to the LM -- a giant false "lesion".

    Same rule as mark_aorta: the vessel starts where its centerline LEAVES the aortic
    lumen. The lumen is the union of the inscribed spheres at bulb samples (R_MIS >=
    max(min_bulb_mm, bulb_frac x inlet radius)), walked from the inlet: an edge entirely
    inside becomes 'aorta', an edge that leaves is split at the exit point -- 'ostial_stub'
    before, an 'ostium' node, 'coronary' after. Returns the ostium nodes."""
    thr = max(min_bulb_mm, bulb_frac * float(inlet_radius))
    inlets = [n for n, d in G.nodes(data=True) if d["kind"] == "inlet"]
    centres, radii, ostia = [], [], []
    todo = [(u, v) for u in inlets for v in list(G.successors(u))]
    while todo:
        u, v = todo.pop(0)
        e = G.edges[u, v]
        pts = e["pts"]
        r = mis_fn(pts)
        big = r >= thr
        c = np.vstack(centres + [pts[big]]) if (centres or big.any()) else np.zeros((0, 3))
        rr = np.concatenate(radii + [r[big]]) if len(c) else np.zeros(0)
        if not len(c):
            continue                                 # no bulb on this path: a real coronary inlet
        centres.append(pts[big]); radii.append(r[big])
        from scipy.spatial import cKDTree
        kd = cKDTree(c)
        inside = np.zeros(len(pts), bool)
        for k, p in enumerate(pts):
            ids = kd.query_ball_point(p, float(rr.max()))
            inside[k] = bool(ids) and bool(np.any(np.linalg.norm(c[ids] - p, axis=1) < rr[ids]))
        last_in = np.flatnonzero(inside)
        if not len(last_in):
            continue
        o = int(last_in[-1]) + 1
        if o >= len(pts) - 1:                        # wholly inside: aortic, walk on
            e["region"] = "aorta"
            todo += [(v, w) for w in G.successors(v)]
            continue
        o = max(o, 1)
        new = f"{u}_ostium{len(ostia)}"
        G.add_node(new, xyz=pts[o].copy(), kind="ostium", loop=None, tree=e["tree"])
        data = dict(e)
        G.remove_edge(u, v)
        for (a, b, sl, region) in ((u, new, slice(0, o + 1), "ostial_stub"),
                                   (new, v, slice(o, None), "coronary")):
            q, s_, _ = resample(_dedupe(data["pts"][sl]), ds)
            G.add_edge(a, b, pts=q, s=s_, length_mm=float(s_[-1]), region=region,
                       tree=data["tree"])
        ostia.append(new)
    _relabel_edges(G)
    return ostia


def _end_vector(pts, s, from_start, dist):
    if from_start:
        j = int(np.searchsorted(s, dist))
        j = min(max(j, 1), len(pts) - 1)
        d = pts[j] - pts[0]
    else:
        j = int(np.searchsorted(s, s[-1] - dist))
        j = min(max(j, 0), len(pts) - 2)
        d = pts[-1] - pts[j]
    n = np.linalg.norm(d)
    return d / n if n > 0 else d


def mis_function(mesh_mm):
    """R_MIS(p): exact unsigned distance from p to the nearest wall triangle. (Unsigned on
    purpose: inside/outside is ambiguous on an open surface, and every query point is a
    centerline point, inside by construction.)"""
    import trimesh
    pq = trimesh.proximity.ProximityQuery(mesh_mm)

    def mis(p, chunk=64):
        # in chunks: trimesh gathers every point's candidate triangles at once, and a
        # path through a large aorta on a 171k-face mesh (VMR 0074) needed 45.8 M of
        # them -> MemoryError. Chunking changes the memory, not the result.
        p = np.atleast_2d(p)
        return np.concatenate([pq.on_surface(p[i:i + chunk])[1]
                               for i in range(0, len(p), chunk)]) if len(p) else np.zeros(0)
    return mis


def measure(G, mesh_mm, cfg, mis, log=print):
    """Fill R_MIS, slice radius, solver radius, reference and end vectors on every edge."""
    stt = stl_to_tree()
    for u, v, e in G.edges(data=True):
        e["r_mis"] = np.maximum(mis(e["pts"]), 1e-6)

    node_r = {}
    for n in G.nodes:
        rs = [G.edges[u, n]["r_mis"][-1] for u in G.predecessors(n)]
        rs += [G.edges[n, w]["r_mis"][0] for w in G.successors(n)]
        node_r[n] = max(rs) if rs else 0.0

    stats = {"sections": 0, "measured": 0}
    # windows first, then ALL edges' sections in one (pooled) call: a pool per edge
    # would pay its start-up 40+ times. Same points, same order, same areas.
    wins, todo = {}, []
    for u, v, e in G.edges(data=True):
        s = e["s"]
        # junction-zone exclusion: near a junction or ostium the plane cuts the merged
        # lumen; near an open end it grazes the rim
        lo = (cfg.junction_margin * node_r[u] if G.nodes[u]["kind"] in ("junction", "ostium")
              else cfg.cap_margin * e["r_mis"][0])
        hi = (cfg.junction_margin * node_r[v] if G.nodes[v]["kind"] in ("junction", "ostium")
              else cfg.cap_margin * e["r_mis"][-1])
        win = (s >= lo) & (s <= s[-1] - hi)
        win &= ~_overlap_zone(G, (u, v), cfg.overlap_factor)
        wins[(u, v)] = (lo, hi, win)
        if e["region"] == "coronary" and win.any():
            todo.append((u, v))
    areas_of = {}
    if todo:
        P = [G.edges[k]["pts"][wins[k][2]] for k in todo]
        Tn = [stt.tangents(G.edges[k]["pts"])[wins[k][2]] for k in todo]
        Rh = [G.edges[k]["r_mis"][wins[k][2]] for k in todo]
        flat = stt.perpendicular_areas_parallel(
            mesh_mm, np.concatenate(P), np.concatenate(Tn), refine=cfg.refine,
            r_hint=np.concatenate(Rh), workers=getattr(cfg, "workers", 0), log=log)
        for k, a in zip(todo, np.split(flat, np.cumsum([len(p) for p in P])[:-1])):
            areas_of[k] = a

    for u, v, e in G.edges(data=True):
        s, pts = e["s"], e["pts"]
        lo, hi, win = wins[(u, v)]
        e["v_prox"] = _end_vector(pts, s, True, min(s[-1] / 2, max(3.0, 2 * e["r_mis"][0])))
        e["v_dist"] = _end_vector(pts, s, False, min(s[-1] / 2, max(3.0, 2 * e["r_mis"][-1])))
        e["r_prox"] = float(_window_mean(e["r_mis"], s, lo, lo + 2.0))
        e["r_dist"] = float(_window_mean(e["r_mis"], s, s[-1] - hi - 2.0, s[-1] - hi))

        r_slice = np.full(len(s), np.nan)
        if (u, v) in areas_of:
            r_slice[win] = np.sqrt(areas_of[(u, v)] / np.pi)
            stats["sections"] += int(win.sum())
        bad = ~(r_slice > cfg.min_radius_mm)
        # a section much wider than the inscribed sphere has cut a neighbouring branch or
        # the aortic wall, not this lumen (an eccentric lesion stays well under 3x)
        bad |= r_slice > cfg.max_slice_to_mis * e["r_mis"]
        r_slice[bad] = np.nan
        ok = np.isfinite(r_slice)
        stats["measured"] += int(ok.sum())
        e["r_slice"] = r_slice
        e["r_solver"], e["r_ref"], e["radius_source"] = _solver_profile(
            s, r_slice, ok, e["r_mis"], cfg, stt)
    log(f"  slicing: {stats['measured']}/{stats['sections']} sections usable")


def _overlap_zone(G, edge, factor):
    """Samples near a junction where this vessel's tube still overlaps a neighbour's.

    A fixed margin of k*R is not enough: at an oblique branch angle the child runs
    inside or alongside the parent for several radii, and a perpendicular plane there
    cuts the merged lumen. Measured on the synthetic tree with only the margin, side
    branches of r ~0.8 mm read r_solver up to 2.5 mm. The geometric test: sample i of
    this edge overlaps neighbour o while  dist(p_i, axis_o) < R_o + factor * r_i.
    The exclusion runs contiguously from the junction to the last overlapping sample.
    """
    from scipy.spatial import cKDTree
    u, v = edge
    e = G.edges[edge]
    n = len(e["s"])
    bad = np.zeros(n, bool)
    for node, from_start in ((u, True), (v, False)):
        if G.nodes[node]["kind"] not in ("junction", "ostium"):
            continue
        others = [(p, node) for p in G.predecessors(node)] + \
                 [(node, c) for c in G.successors(node)]
        others = [o for o in others if o != edge]
        over = np.zeros(n, bool)
        for o in others:
            d, j = cKDTree(G.edges[o]["pts"]).query(e["pts"])
            over |= d < G.edges[o]["r_mis"][j] + factor * e["r_mis"]
        if from_start:
            # contiguous from the start: up to the first sample that is clear
            clear = np.flatnonzero(~over)
            stop = clear[0] if len(clear) else n
            bad[:stop] = True
        else:
            clear = np.flatnonzero(~over)
            start = clear[-1] + 1 if len(clear) else 0
            bad[start:] = True
    return bad


def _window_mean(r, s, a, b):
    m = (s >= a) & (s <= b)
    return r[m].mean() if m.any() else r[len(r) // 2]


def _local_median(s, y, keep, half_mm):
    out = np.full(len(s), np.inf)
    for i, x in enumerate(s):
        w = keep & (np.abs(s - x) <= half_mm)
        if w.sum() >= 5:
            out[i] = np.median(y[w])
    return out


def ectatic_mask(s, r, factor=1.5, shoulder=1.05, iters=8, half_mm=15.0):
    """Samples that are aneurysmal: lumen >= `factor` x the vessel's CENTRAL calibre trend.

    The healthy reference is an upper envelope (robust_taper_log), which is right for
    atherosclerosis -- disease narrows -- and wrong for an aneurysm, which it takes as the
    healthy lumen. VMR 0069 (Kawasaki) has LAD/LCx aneurysms of 2-4 mm MIS radius on
    vessels whose own calibre is 0.6-1 mm: anchored there, the reference read the vessel
    itself as 66-82% lesions, put an 80x area taper into the LAD, and the solve went
    unstable (area negative within 0.3 s).

    Central trend = Theil-Sen line through log r (median-based, so aneurysms shorter than
    half the vessel cannot drag it), refitted without the flagged samples until stable.
    1.5x is the usual clinical aneurysm criterion (diameter >= 1.5x adjacent normal
    segment). A healthy or stenosed vessel has nothing that far above its median trend.
    """
    from scipy.stats import theilslopes
    ok = np.isfinite(r) & (r > 0)
    ect = np.zeros(len(r), bool)
    if ok.sum() < 5:
        return ect
    y = np.log(np.where(ok, r, 1.0))
    for _ in range(iters):
        keep = ok & ~ect
        if keep.sum() < 5:
            break
        sub = np.flatnonzero(keep)
        if len(sub) > 300:                              # Theil-Sen is O(n^2)
            sub = sub[np.linspace(0, len(sub) - 1, 300).astype(int)]
        slope, icpt = theilslopes(y[sub], s[sub])[:2]
        # Above the trend AND at least the vessel's median calibre: an aneurysm is by
        # definition wider than the vessel's normal lumen. Without the second test a
        # steep aneurysm OUTFLOW (VMR 0172 LAD_prox: 2.7 mm for 5 mm, then 1.0-1.3 mm)
        # tilted the trend until the normal distal lumen sat 1.5x above it; those
        # samples were flagged, the refit tilted further, and the real aneurysm was
        # never flagged -- the reference then made the outflow a 32% "lesion" (1D FFR
        # 0.754 against 3D 0.970).
        med = np.median(y[keep])
        new = ok & (y > icpt + slope * s + np.log(factor)) & (y >= med)
        # ... or 1.5x the LOCAL normal calibre (median within +-half_mm of the samples
        # not flagged): the clinical "adjacent normal segment". Catches an aneurysm the
        # trend tilts under; an aneurysm longer than the window is left to the trend.
        new |= ok & (y > _local_median(s, y, keep, half_mm) + np.log(factor))
        if (new == ect).all():
            break
        ect = new
    if not ect.any():
        return ect
    # Grow each aneurysm over its whole bulge: its shoulders (1.0-1.5x) are not
    # aneurysmal by the criterion, but the upper envelope latches onto them (a synthetic
    # 3.5x aneurysm still gave a reference 1.56x the true calibre).
    raised = ok & (y > icpt + slope * s + np.log(shoulder))
    lab = np.cumsum(np.r_[True, raised[1:] != raised[:-1]])     # contiguous runs
    hit = np.unique(lab[ect])
    return raised & np.isin(lab, hit) | ect


def local_reference(s, r, fit, ref, half_mm=15.0, pct=85.0, sigma_mm=4.0):
    """min(global reference, local healthy calibre within +-half_mm).

    One exponential cannot follow a long real vessel, which tapers in steps at its
    branch points: on svCoronaryNormal (a NORMAL model) LAD_dist, 121 mm, got a 74 mm
    long "30% lesion" (19-94 mm) that is only its taper, read at 6.7 mmHg -- and the
    lumped element charges a sudden-expansion loss a gradual taper does not have
    (its friction is resolved by the PDE either way). The local 85th percentile is the
    QCA idea of an interpolated reference from the adjacent segments: a focal lesion
    shorter than the window is still compared with healthy lumen on both sides. Cost:
    diffuse disease longer than ~2*half_mm is absorbed into the reference.
    """
    from scipy.ndimage import gaussian_filter1d
    if fit.sum() < 3 or len(s) < 3:
        return ref
    loc = ref.copy()
    for i, x in enumerate(s):
        w = fit & (np.abs(s - x) <= half_mm)
        if w.sum() >= 3:
            loc[i] = np.percentile(r[w], pct)
    ds = float(np.median(np.diff(s))) or 1.0
    loc = gaussian_filter1d(loc, max(sigma_mm / ds, 1.0), mode="nearest")
    return np.minimum(ref, loc)


def _long_runs(s, mask, max_len):
    """Samples of `mask` in contiguous runs longer than max_len (same units as s).

    The inscribed-sphere fallback refills ectatic samples from the reference because at
    a junction the sphere sits in the merged lumen (a flare about one branch radius
    long). A run longer than that is an ANEURYSM, and its lumen is real: on VMR 0173
    LAD_prox ran into a giant aneurysm (R_MIS 2 -> 6.8 mm over 11 mm), the refill
    extrapolated the taper through it to a 0.48 mm "throat", and 1D read the whole LAD
    at 0.3-0.6 against 3D 0.55-0.88."""
    out = np.zeros(len(s), bool)
    i = 0
    while i < len(s):
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(s) and mask[j + 1]:
            j += 1
        if s[j] - s[i] > max_len:
            out[i:j + 1] = True
        i = j + 1
    return out


def _solver_profile(s, r_slice, ok, r_mis, cfg, stt):
    """Slice radius -> reference fit -> refill gaps -> throat-preserving smoothing.
    Same recipe and reasons as tools/stl_to_tree.py extract_body().

    Below `cfg.min_slice_fraction` measured, the lumen comes from the inscribed sphere
    instead. Refill extrapolates the reference SHAPE across the gaps, which is right
    for a few junction samples and fabrication for most of a vessel: svCoronaryNormal's
    LM (12 mm between the aortic root and the LAD/LCx split) had 6% of its slices
    measurable, and the other 94% came out as a 3.9 -> 2.1 mm taper -- or, with the
    local reference, a flat 2.8 mm -- where R_MIS says 2.4-2.5 mm. Those few mm of LM
    carry the whole left tree's flow (0.939 vs 0.892 FFR from the fill alone)."""
    from scipy.signal import savgol_filter
    if ok.sum() >= 3 and ok.mean() >= cfg.min_slice_fraction:
        src = "slice"
        fit = ok & ~ectatic_mask(s, np.where(ok, r_slice, np.nan))
        fit = fit if fit.sum() >= 3 else ok
        ref = stt.robust_taper_log(s[fit], r_slice[fit])(s)
        ref = local_reference(s, r_slice, fit, ref)
        r = stt.refill(s, r_slice, ref, ok)
    else:
        # mostly unsliceable (short, between junctions): the inscribed sphere, scaled to
        # the slices where both exist (R_MIS under-reads an oval lumen), with junction
        # flares (ectatic vs the vessel's own trend) refilled from the reference.
        src = "mis_fallback"
        k = 1.0
        both = ok & np.isfinite(r_slice) & (r_mis > 0)
        if both.sum() >= 3:
            k = float(np.clip(np.median(r_slice[both] / r_mis[both]), 1.0, 1.3))
        rm = r_mis * k
        fit = ~ectatic_mask(s, rm)
        fit = fit if fit.sum() >= 3 else np.ones(len(s), bool)
        ref = stt.robust_taper_log(s[fit], rm[fit])(s)
        ref = local_reference(s, rm, fit, ref)
        r = stt.refill(s, rm, ref, fit | _long_runs(s, ~fit, 3.0 * float(np.median(rm))))
    w = max(int(round(cfg.smooth_mm / cfg.ds_mm)) | 1, 5)
    if len(r) > w:
        r = savgol_filter(r, w, polyorder=2, mode="nearest")
    r = np.maximum(r, cfg.min_radius_mm)
    return r, np.maximum(ref, cfg.min_radius_mm), src


def murray_ratio(G, n):
    """r0^3 / sum(r_i^3) at a junction (1.0 = Murray-exact)."""
    parents = list(G.predecessors(n))
    kids = list(G.successors(n))
    if len(parents) != 1 or len(kids) < 2:
        return None
    r0 = G.edges[parents[0], n]["r_dist"]
    return float(r0 ** 3 / sum(G.edges[n, k]["r_prox"] ** 3 for k in kids))


def deflection_deg(G, parent_edge, child_edge):
    a = G.edges[parent_edge]["v_dist"]
    b = G.edges[child_edge]["v_prox"]
    return float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))
