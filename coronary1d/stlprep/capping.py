"""Open a capped (watertight) vessel surface automatically: find every vessel end and cut
it off with a plane perpendicular to the vessel, so it becomes an open boundary loop.

Real STLs arrive closed: SimVascular / VMR models have flat caps, segmentation exports
have rounded or ragged ends. Requiring the user to clip them in third-party software
is not a workflow, so this does it, in two passes:

1. FLAT CAPS. A cap is a planar patch, bounded all round by a sharp rim, whose rim is
   a circle-ish loop and whose area matches pi r^2 of that loop. The disc test is what
   separates caps from the flat staircase patches marching cubes leaves on walls
   (rca44.stl has 1437 of those). Caps are deleted outright: their rim is the exact
   inlet/outlet the model was built with.

2. GEODESIC TIPS, for everything else. A vessel end is a local maximum of geodesic
   distance on the surface. Accepted only if, walking back from it, the geodesic rings
   settle into a TUBE: one connected ring, round, radius constant over >= one radius
   of length. A bulge on a bifurcation's outer wall is also a geodesic maximum, but its
   rings keep widening and then split -- measured on rca44.stl, 19 raw maxima reduce
   to exactly its 3 ends. The end is cut where the tube begins (plateau start, ~1.7 r
   from the tip on a hemispherical end), along the axis measured from the ring centres.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree


def _edge_graph(m):
    e, w = m.edges_unique, m.edges_unique_length
    n = len(m.vertices)
    return coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                      shape=(n, n)).tocsr()


# ---------------------------------------------------------------- flat caps
def flat_caps(m, seed_deg=1.0, grow_deg=5.0, rim_med_deg=65.0, rim_p10_deg=40.0):
    """Planar disc caps: [dict(faces, centroid, radius, area)].

    Grown from pairwise-flat seeds, admitting a face when its normal is within
    `grow_deg` of the PATCH normal. Pairwise flatness alone fails both ways on real
    data: svCoronaryNormal's coronary caps are not exactly planar (face normals spread
    3.6 deg), so 1 deg missed 4 of 9, while 3 deg pairwise let a cap leak into
    near-coplanar wall faces. The wall meets a cap at ~90 deg, so the patch-normal test
    cannot leak.

    Accepted only as a disc with a SHARP rim. Marching-cubes staircase flats are also
    planar and can be perfect discs (rca44: r 0.88 mm, area/(pi r^2) 0.994), but they
    meet their neighbours at exactly 45 or 54.7 deg; real caps meet the wall at ~90.
    """
    import networkx as nx
    import trimesh
    from scipy.sparse import csr_matrix
    adj, ang = m.face_adjacency, m.face_adjacency_angles
    nfc = len(m.faces)
    A = csr_matrix((np.ones(2 * len(adj)), (np.r_[adj[:, 0], adj[:, 1]],
                                             np.r_[adj[:, 1], adj[:, 0]])), shape=(nfc, nfc))
    flat = ang < np.radians(seed_deg)
    g = nx.Graph()
    g.add_edges_from(adj[flat])
    seeds = [np.fromiter(c, int) for c in nx.connected_components(g) if len(c) >= 3]
    seeds.sort(key=lambda f: -m.area_faces[f].sum())
    N, cos_g = m.face_normals, np.cos(np.radians(grow_deg))
    used = np.zeros(nfc, bool)
    caps = []
    for seed in seeds:
        if used[seed].any():
            continue
        n0 = (N[seed] * m.area_faces[seed, None]).sum(0)
        n0 /= np.linalg.norm(n0)
        inp = np.zeros(nfc, bool)
        inp[seed] = True
        front = seed
        while len(front):
            nb = np.unique(A[front].indices)
            nb = nb[~inp[nb] & ~used[nb] & (N[nb] @ n0 > cos_g)]
            inp[nb] = True
            front = nb
        f = np.flatnonzero(inp)
        used[f] = True
        cap = _disc(m, f, adj, ang, inp, rim_med_deg, rim_p10_deg)
        if cap:
            caps.append(cap)
    return caps


def sharp_rim_caps(m, taken=(), rim_deg=60.0, min_faces=6, min_planarity=0.9,
                   rim_med_deg=65.0, rim_p10_deg=40.0):
    """Caps that are not planar: the pieces left when the surface is cut at its sharp
    edges, accepted by the same disc test as flat_caps (one round rim, area of a disc,
    rim meeting the wall at a sharp angle) plus near-planarity.

    FSI results are cycle-averaged DEFORMED walls: on VMR 0173 not one of 15 caps was
    flat to 1 deg (flat_caps: 0), the two aortic caps stayed closed, "aorta absent",
    and the coronary centerlines started inside the aorta (a 0.6 mm "lesion" in a 4 mm
    vessel, 1D FFR 0.47 against 3D 0.97). Cutting at > 60 deg leaves marching-cubes
    staircases (45 / 54.7 deg) uncut, so they cannot form a piece. Faces in `taken`
    (caps already found) are skipped."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    adj, ang = m.face_adjacency, m.face_adjacency_angles
    keep = np.degrees(ang) < rim_deg
    n = len(m.faces)
    G = coo_matrix((np.ones(keep.sum()), (adj[keep, 0], adj[keep, 1])), shape=(n, n))
    _, lab = connected_components(G, directed=False)
    sizes = np.bincount(lab)
    used = np.zeros(n, bool)
    for c in taken:
        used[c["faces"]] = True
    out = []
    for comp in np.argsort(-sizes)[1:]:
        if sizes[comp] < min_faces:
            break
        f = np.flatnonzero(lab == comp)
        if used[f].any():
            continue
        a = m.area_faces[f]
        if np.linalg.norm((m.face_normals[f] * a[:, None]).sum(0)) / a.sum() < min_planarity:
            continue
        inp = np.zeros(n, bool)
        inp[f] = True
        cap = _disc(m, f, adj, ang, inp, rim_med_deg, rim_p10_deg)
        if cap:
            out.append(cap)
    return out


def _disc(m, f, adj, ang, inp, rim_med_deg, rim_p10_deg):
    import networkx as nx
    import trimesh
    sub = m.submesh([f], append=True, repair=False)
    rim = sub.edges_sorted[trimesh.grouping.group_rows(sub.edges_sorted, require_count=1)]
    if len(rim) < 6:
        return None
    gg = nx.Graph()
    gg.add_edges_from(rim)
    if nx.number_connected_components(gg) != 1 or max(dict(gg.degree()).values()) != 2:
        return None
    area = float(m.area_faces[f].sum())
    c = (m.triangles_center[f] * m.area_faces[f, None]).sum(0) / area
    rr = np.linalg.norm(sub.vertices[np.unique(rim)] - c, axis=1)
    r = float(rr.mean())
    if rr.std() / r > 0.2 or not 0.8 < area / (np.pi * r * r) < 1.2:
        return None
    cross = inp[adj[:, 0]] != inp[adj[:, 1]]
    ra = np.degrees(ang[cross])
    if not len(ra) or np.median(ra) < rim_med_deg or np.percentile(ra, 10) < rim_p10_deg:
        return None
    nrm = (m.face_normals[f] * m.area_faces[f, None]).sum(0)
    return dict(faces=f, centroid=c, radius=r, area=area, normal=nrm / np.linalg.norm(nrm))


# ---------------------------------------------------------------- geodesic tips
class _Local:
    """The part of the mesh a walk has reached (finite geodesic distance), so each ring
    costs O(local edges), not O(all edges): the full-mesh version took 143 s on a
    100k-face tree."""

    def __init__(self, m, d):
        e = m.edges_unique
        ok = np.isfinite(d[e]).all(1)
        self.eidx = np.flatnonzero(ok)
        self.e = e[ok]
        remap = -np.ones(len(e), int)
        remap[self.eidx] = np.arange(len(self.eidx))
        fe = remap[m.faces_unique_edges]
        self.fe = fe[(fe >= 0).all(1)]
        self.v = m.vertices
        self.d = d


def _ring(m, d, a):
    """Exact iso-contour of geodesic distance at `a`: (centre, mean radius, radius CV,
    number of separate loops). Crossing points are interpolated along mesh edges, so a
    coarse mesh still gives a clean ring -- sampling a band of VERTICES instead mixed
    axial positions and read vmr0250's 0.6 mm vessels with CV 0.15-0.25 (rejected)."""
    L = d if isinstance(d, _Local) else _Local(m, d)
    e, d = L.e, L.d
    da, db = d[e[:, 0]] - a, d[e[:, 1]] - a
    cross = np.isfinite(da) & np.isfinite(db) & (da * db < 0)
    if cross.sum() < 6:
        return None, np.nan, np.inf, 0
    t = da[cross] / (da[cross] - db[cross])
    V = L.v
    P = V[e[cross, 0]] + t[:, None] * (V[e[cross, 1]] - V[e[cross, 0]])
    # loops: two crossing edges of the same face are consecutive on the contour
    idx = -np.ones(len(e), int)
    idx[cross] = np.arange(cross.sum())
    fe = idx[L.fe]
    two = (fe >= 0).sum(1) == 2
    pairs = np.sort(fe[two], axis=1)[:, 1:]          # rows are [-1, i, j]
    n = len(P)
    from scipy.sparse import coo_matrix as _coo
    Gc = _coo((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, lab = connected_components(Gc, directed=False)
    ncomp = int(np.sum(np.bincount(lab) >= 3))
    # an OPEN contour (it runs into a hole in the surface) is not a tube section:
    # every point of a closed loop has exactly two neighbours on it
    deg = np.bincount(pairs.ravel(), minlength=n) if len(pairs) else np.zeros(n)
    if (deg != 2).any():
        ncomp = max(ncomp, 2)
    seg = np.linalg.norm(P[pairs[:, 0]] - P[pairs[:, 1]], axis=1) if len(pairs) else None
    if seg is not None and seg.sum() > 0:
        mid = 0.5 * (P[pairs[:, 0]] + P[pairs[:, 1]])
        c = (mid * seg[:, None]).sum(0) / seg.sum()
    else:
        c = P.mean(0)
    rr = np.linalg.norm(P - c, axis=1)
    return c, float(rr.mean()), float(rr.std() / max(rr.mean(), 1e-12)), ncomp


def tube_plateau(m, G, tip, h, limit, cv_max=0.15, r_tol=0.15, max_cap=3.5):
    """Walk geodesic rings back from `tip`. Returns dict(a, r, centre, axis, d) at the
    start of a tube plateau, or None if the rings never settle into a tube.

    r_tol 0.15: real ends taper (vmr0250: 1.82 -> 1.48 mm over 4 mm) and sub-mm vessels
    on a 0.42 mm mesh are noisy, so 8% rejected every end of that mesh; a bulge on a
    bifurcation's outer wall grows 50%+ over the same span, so 15% stays safe.
    max_cap 3.5: the plateau must begin within 3.5 r (+ 2 mesh edges) of the tip (a hemispherical end
    gives 1.57 r, measured 1.6-1.9 r). Without it a candidate on VMR 0069 walked 26 mm
    into the aorta, "found" a tube there and cut it.
    """
    reach = min(limit, 30 * h)
    d = dijkstra(G, indices=tip, limit=reach)
    loc = _Local(m, d)
    rings = []
    a = 2 * h
    r_seen = 0.0
    while a < limit:
        if a + 2 * h > reach and reach < limit:          # walk needs more mesh
            reach = min(limit, 2 * reach)
            d = dijkstra(G, indices=tip, limit=reach)
            loc = _Local(m, d)
        rings.append((a,) + _ring(m, loc, a))
        if np.isfinite(rings[-1][2]):
            r_seen = max(r_seen, rings[-1][2])
        # stop once clearly past any possible plateau: split for a while, or far
        tail = rings[-4:]
        if len(rings) > 8 and all(t[4] >= 2 for t in tail):
            break
        # (against the LARGEST ring so far: the first rings at the tip are tiny, and
        # comparing with them stopped the walk at once -- single.stl lost an end)
        # Slack must match the acceptance test below (a plateau may start as late as
        # max_cap * r + 2h and must then run one span): with "a > 4h" alone, a POINTED
        # end on vmr0250 (rings 0.08 -> 0.56 mm over 2.5 mm) was abandoned at 1.68 mm
        if r_seen > 0 and a > (max_cap + 1.5) * r_seen + 4 * h:
            break
        a = max(a * 1.04, a + h)

    for k, (ak, ck, rk, cvk, nk) in enumerate(rings):
        if nk != 1 or not np.isfinite(rk) or cvk > cv_max or ak < 1.2 * rk:
            continue
        if ak > max_cap * rk + 2 * h:
            return None
        # constant over one radius, but at least two mesh edges: on vmr0250 (0.42 mm
        # edges) a 0.25 mm vessel cannot be asked to stay constant over 4 edges = 6.7 r
        span = max(rk, 2 * h)
        win = [t for t in rings[k:] if t[0] <= ak + span]
        # out of mesh only if the WALK ended; a window that merely falls a step short of
        # ak + span is ring spacing (this used to abort the scan at the first such ring
        # and rejected clean tubes on circ.stl and vmr0250.stl)
        if rings[-1][0] < ak + 0.9 * span:
            break
        if all(t[4] == 1 and t[3] <= cv_max and abs(t[2] / rk - 1) < r_tol for t in win):
            axis = ck - win[-1][1]                  # points toward the tip
            n = np.linalg.norm(axis)
            if n == 0:
                return None
            return dict(a=ak, r=rk, centre=ck, axis=axis / n, d=d)
    return None


def _same_tube(T, U):
    """Two accepted ends are one end if either plateau centre lies on the other's axis
    line within its radius. Candidates on the rim of a rounded end walk into the SAME
    tube a few mm further down (synthetic tree: 13 "ends" for 10); a geodesic radius test
    cannot separate those from a genuine fish-tail of two thin branches 1.5 mm apart
    (vmr0250), which this does: those are offset sideways by more than their radius."""
    near = max(T["a"], U["a"]) + 2 * max(T["r"], U["r"])
    for A, B in ((T, U), (U, T)):
        v = B["centre"] - A["centre"]
        along = v @ A["axis"]
        # ...and close ALONG the axis too: both ends of one straight vessel are also on
        # one axis line (ecc.stl lost an end to that), but a vessel length apart
        if np.linalg.norm(v - along * A["axis"]) < A["r"] and abs(along) < near:
            return True
    return False


def find_tips(m, G=None, exclude=(), log=None):
    """Accepted vessel ends: list of dict(tip, a, r, centre, axis, region)."""
    G = _edge_graph(m) if G is None else G
    h = float(np.median(m.edges_unique_length))
    ncomp, lab = connected_components(G, directed=False)
    diag = float(np.linalg.norm(m.extents))
    coo = G.tocoo()
    # ends that are already open (deleted caps, holes in the input) as accepted ends, so
    # a candidate beside such a hole that walks into ITS tube is not cut a second time:
    # on an open synthetic tree one did, next to the AM1 outlet
    from .mesh import MeshValidationError, boundary_loops
    known = [dict(centre=e["centroid"], axis=e["normal"], r=e["radius"], a=0.0)
             for e in exclude]
    try:
        known += [dict(centre=L.centroid, axis=L.normal, r=L.radius, a=0.0)
                  for L in boundary_loops(m)]
    except MeshValidationError:
        pass
    out = []
    for ci in range(ncomp):
        vids = np.flatnonzero(lab == ci)
        if len(vids) < 50:
            continue
        d0 = dijkstra(G, indices=vids[0])
        src = vids[np.argmax(np.where(np.isfinite(d0[vids]), d0[vids], -1))]
        d = dijkstra(G, indices=src)
        notmax = np.zeros(len(m.vertices), bool)
        notmax[coo.row[d[coo.col] > d[coo.row]]] = True
        cand = [src] + sorted((i for i in vids if not notmax[i] and i != src),
                              key=lambda i: -d[i])
        limit = min(0.6 * diag, 80.0)
        n_rej = 0
        import trimesh
        on_rim = set(m.edges_sorted[trimesh.grouping.group_rows(
            m.edges_sorted, require_count=1)].ravel().tolist())
        for t in cand:
            if t in on_rim:
                continue                                 # already an open end
            p = m.vertices[t]
            if any(np.linalg.norm(p - e["centre"]) < 2.0 * e["r"] for e in known):
                continue
            if any(T["d"][t] < T["a"] + 1.5 * T["r"] for T in out):
                continue                                 # same end as an accepted tip
            res = tube_plateau(m, G, t, h, limit)
            if res is None:
                n_rej += 1
                continue
            res["tip"] = int(t)
            if any(_same_tube(e, res) for e in known):
                continue                             # an end that is already open
            same = next((k for k, T in enumerate(out) if _same_tube(T, res)), None)
            if same is None:
                out.append(res)
            elif res["a"] < out[same]["a"]:
                out[same] = res                      # keep the cut nearest the tip
        if log:
            log(f"  body {ci}: {len(cand)} geodesic maxima -> {sum(1 for T in out)} ends "
                f"so far ({n_rej} rejected: no tube behind them)")
    for T in out:
        T["region"] = np.flatnonzero(T["d"] < T["a"] + 1.5 * T["r"])
    return out


# ---------------------------------------------------------------- driver
def open_ends(mesh, log=print):
    """Return (opened copy of mesh, report). Raises nothing; an empty report means no
    end could be found (the caller then raises WatertightMeshError)."""
    import trimesh
    m = mesh.copy()
    rep = dict(flat_caps=[], cut_tips=[])

    caps = flat_caps(m)
    curved = sharp_rim_caps(m, taken=caps)
    caps += curved
    if curved:
        log(f"  {len(curved)} curved (sharp-rimmed, not planar) cap(s)")
    if caps:
        drop = np.zeros(len(m.faces), bool)
        for c in caps:
            drop[c["faces"]] = True
            rep["flat_caps"].append(dict(centroid_mm=np.round(c["centroid"], 3).tolist(),
                                         radius_mm=round(c["radius"], 4)))
        m.update_faces(~drop)
        m.remove_unreferenced_vertices()
        log(f"  removed {len(caps)} flat cap(s)")

    tips = find_tips(m, exclude=caps, log=log)
    # cut sequentially; locate each tip's region in the CURRENT mesh by coordinates,
    # since earlier cuts renumber faces
    orig = m.vertices.copy()
    for T in tips:
        kd = cKDTree(orig[T["region"]])
        tc = m.triangles_center
        near, _ = kd.query(tc, distance_upper_bound=1e-6 + 2 * float(np.median(
            m.edges_unique_length)))
        fi = np.flatnonzero(np.isfinite(near))
        v, f = trimesh.intersections.slice_faces_plane(
            m.vertices, m.faces, plane_normal=-T["axis"], plane_origin=T["centre"],
            face_index=fi)[:2]
        m = trimesh.Trimesh(v, f, process=True)
        rep["cut_tips"].append(dict(centre_mm=np.round(T["centre"], 3).tolist(),
                                    radius_mm=round(T["r"], 4),
                                    cut_back_mm=round(T["a"], 3)))
    if tips:
        log(f"  cut open {len(tips)} closed end(s) at the start of their tube")
    # cutting can leave tiny islands (a stub's far side); keep substantial bodies only
    if tips or caps:
        parts = m.split(only_watertight=False)
        keep = [p for p in parts if len(p.faces) >= 0.01 * len(m.faces)]
        if len(keep) < len(parts):
            m = trimesh.util.concatenate(keep)
    return m, rep
