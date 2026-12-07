"""Stage 2: Voronoi medial graph -> Eikonal minimal paths -> split, snapped branch tree.

This is the VMTK algorithm (Antiga et al.) written against scipy instead of vtkvmtk,
which has no pip build:

1. Sample the wall (mesh vertices, plus discs over each open loop so the Delaunay
   tessellation is closed at the ends) and tetrahedralise it.
2. Each tetrahedron's circumcentre is a Voronoi vertex; its circumradius is the radius of
   an empty sphere touching four wall samples. Keep only those INSIDE the lumen: the
   embedded Voronoi diagram, i.e. the medial axis with its maximal-inscribed-sphere radii.
3. Join face-adjacent inside tetrahedra and weight each join by ds / R. Minimising
   integral(ds / R) along a path is the Eikonal problem VMTK solves (speed = R), so the
   path is pushed to the middle of the lumen and through the widest available route.
   Dijkstra on this graph is its exact discrete solution.
4. Paths from the inlet to every outlet are merged where they run inside each other's
   tube and split where they leave it: that is branch splitting, and every junction is
   a single node the parent ends at and the children start from.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import Delaunay, cKDTree


class CenterlineError(RuntimeError):
    pass


# --------------------------------------------------------------- polyline helpers
def arclength(p):
    if len(p) < 2:
        return np.zeros(len(p))
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])


def resample(p, ds, values=()):
    """Uniform arc-length resampling that keeps both end points EXACTLY.

    Exact ends are what make a parent's last point and its children's first point the
    same coordinate after each edge is resampled independently.
    """
    s = arclength(p)
    n = max(int(np.ceil(s[-1] / ds)) + 1, 3)
    ss = np.linspace(0.0, s[-1], n)
    out = np.column_stack([np.interp(ss, s, p[:, c]) for c in range(3)])
    out[0], out[-1] = p[0], p[-1]
    # report the arc length OF THE RETURNED POINTS: chords cut corners, so `ss` (measured
    # on the input) overstates it by ~0.05% and length_mm would disagree with the
    # exported centerline
    return out, arclength(out), [np.interp(ss, s, v) for v in values]


def smooth_path(p, window_mm, step_mm):
    """Moving-average the COORDINATES (never the radius), ends pinned.

    Voronoi paths zig-zag at the scale of the wall sampling. A window of ~1 mm removes
    that without moving the path off-axis; radius is measured afterwards, at the
    smoothed points, so this cannot blur a stenosis.
    """
    q, _, _ = resample(p, step_mm)
    w = int(round(window_mm / step_mm)) | 1
    if w < 3 or len(q) <= w:
        return q
    k = np.ones(w) / w
    out = np.empty_like(q)
    for c in range(3):
        out[:, c] = np.convolve(np.pad(q[:, c], w // 2, mode="edge"), k, mode="valid")
    out[0], out[-1] = q[0], q[-1]
    return out


# --------------------------------------------------------------- medial graph
def _outward_sign(mesh, vids, loops):
    """+1 if vertex normals point out of the lumen, -1 if in.

    trimesh can only decide this for a closed surface, so close the component virtually
    with a fan over each loop and take the sign of the enclosed volume. Each fan is
    wound against the wall's own directed boundary edge (a wall face holding a->b needs
    a fan triangle holding b->a), which is what makes the closed surface consistent.

    It used to orient each fan from the cap normal instead, and got every fan backwards
    on the VMR 3D surfaces: the "volume" was then dominated by the fans' moments about a
    far origin (these meshes sit ~400 mm from it) -- 31218 mm3 on 0172 whose true volume
    is -9920 -- so the sign was a coin toss. 0171 and 0069 came out right by chance;
    on 0172 the medial axis was built from OUTSIDE the lumen (a 22 mm "diagonal").
    The rule below gives -9918 / -4905 / -21814 against trimesh's -9920 / -4905 / -21814
    for the capped meshes.
    """
    faces = mesh.faces[np.isin(mesh.faces, vids).all(axis=1)]
    v = mesh.vertices
    o = v[vids].mean(axis=0)                       # moments about a near point
    w = v - o
    vol = np.einsum("ij,ij->i", w[faces[:, 0]], np.cross(w[faces[:, 1]], w[faces[:, 2]])).sum()
    directed = set(zip(faces[:, 0].tolist(), faces[:, 1].tolist()))
    directed |= set(zip(faces[:, 1].tolist(), faces[:, 2].tolist()))
    directed |= set(zip(faces[:, 2].tolist(), faces[:, 0].tolist()))
    for L in loops:
        lv = np.asarray(L.vertices)
        a, b = w[lv], w[np.roll(lv, -1)]
        c = L.centroid - o
        fan = np.einsum("ij,ij->i", np.broadcast_to(c, a.shape), np.cross(a, b)).sum()
        vol += -fan if (int(lv[0]), int(lv[1])) in directed else fan
    return 1.0 if vol > 0 else -1.0


def medial_graph(mesh, vids, loops, cap_spacing=None):
    """Inside Voronoi vertices (centres, MIS radii) and their Eikonal-weighted adjacency.

    vids: vertex ids of ONE connected component (tessellating bodies separately keeps
    Voronoi vertices from bridging the gap between two trees).
    """
    v = mesh.vertices[vids]
    nrm = mesh.vertex_normals[vids] * _outward_sign(mesh, vids, loops)
    if cap_spacing is None:
        e = mesh.edges_unique_length
        cap_spacing = float(np.median(e))
    cp, cn = [v], [nrm]
    for L in loops:                     # discs closing each open end
        u = np.cross(L.normal, [1.0, 0, 0])
        if np.linalg.norm(u) < 0.1:
            u = np.cross(L.normal, [0, 1.0, 0])
        u /= np.linalg.norm(u)
        w = np.cross(L.normal, u)
        rim = mesh.vertices[L.vertices]
        rr = np.linalg.norm(rim - L.centroid, axis=1).mean()
        pts = [L.centroid]
        for ring in np.arange(cap_spacing, rr - 0.5 * cap_spacing, cap_spacing):
            n = max(int(2 * np.pi * ring / cap_spacing), 6)
            a = np.linspace(0, 2 * np.pi, n, endpoint=False)
            pts.append(L.centroid + ring * (np.outer(np.cos(a), u) + np.outer(np.sin(a), w)))
        pts = np.vstack([np.atleast_2d(x) for x in pts])
        cp.append(pts)
        cn.append(np.broadcast_to(L.normal, pts.shape))
    P, N = np.vstack(cp), np.vstack(cn)

    tri = Delaunay(P)
    S = tri.simplices
    a = P[S[:, 0]]
    M = P[S[:, 1:]] - a[:, None, :]
    rhs = 0.5 * (M ** 2).sum(-1)
    det = np.linalg.det(M)
    ok = np.abs(det) > 1e-12 * (np.abs(M).max(axis=(1, 2)) ** 3 + 1e-30)
    C = np.full((len(S), 3), np.nan)
    C[ok] = a[ok] + np.linalg.solve(M[ok], rhs[ok][..., None])[..., 0]
    R = np.linalg.norm(C - a, axis=1)

    # inside: the centre lies on the inward side of all four generators' normals
    side = np.einsum("ijk,ijk->ij", C[:, None, :] - P[S], N[S])
    rmax = 2.5 * max(L.radius for L in loops)
    inside = ok & (side < 0).all(axis=1) & (R < rmax)
    if inside.sum() < 10:
        raise CenterlineError("fewer than 10 Voronoi vertices inside the lumen; is the "
                              "surface too coarse or its normals inconsistent?")

    nb = tri.neighbors
    i = np.repeat(np.arange(len(S)), 4)
    j = nb.ravel()
    m = (j > i) & inside[i] & inside[np.where(j >= 0, j, 0)] & (j >= 0)
    i, j = i[m], j[m]
    w = np.linalg.norm(C[i] - C[j], axis=1) / (0.5 * (R[i] + R[j]))
    idx = np.flatnonzero(inside)
    remap = -np.ones(len(S), int)
    remap[idx] = np.arange(len(idx))
    n = len(idx)
    G = coo_matrix((np.maximum(w, 1e-12), (remap[i], remap[j])), shape=(n, n)).tocsr()
    return C[idx], R[idx], G


def _seed(centres, L, allowed=None):
    """Medial vertex just inside an open loop (among `allowed`, if given)."""
    target = L.centroid - L.normal * 0.5 * L.radius
    if allowed is None:
        return int(np.argmin(np.linalg.norm(centres - target, axis=1)))
    idx = np.flatnonzero(allowed)
    return int(idx[np.argmin(np.linalg.norm(centres[idx] - target, axis=1))])


def minimal_paths(centres, radii, G, inlet, outlets):
    """Eikonal (integral ds/R) minimal path from the inlet loop to each outlet loop.

    Returns a list of (outlet_loop, path_xyz) with the loop centroids attached at both
    ends, so every centerline reaches the actual cap.
    """
    # Seeds are taken in the lumen's main medial component. The Voronoi "inside" test
    # also keeps stray isolated vertices (VMR 0172: 3386 components, one of 215,862
    # vertices and the rest mostly singletons), and the plain nearest vertex to two of
    # its caps was such a singleton 1.4-1.9 mm out -- reported as "not connected"
    # although the lumen behind it was. A cap the main component never reaches (a truly
    # pinched vessel) still fails: its nearest main-component vertex is far away.
    _, lab = connected_components(G, directed=False)
    main = lab == np.bincount(lab).argmax()
    src = _seed(centres, inlet, main)
    dist, pred = dijkstra(G, directed=False, indices=src, return_predecessors=True)
    out = []
    for L in outlets:
        t = _seed(centres, L, main)
        far = np.linalg.norm(centres[t] - L.centroid) > 2.0 * L.radius + 1.0
        if far or not np.isfinite(dist[t]):
            raise CenterlineError(
                f"outlet loop {L.index} at {np.round(L.centroid, 1)} mm is not connected to "
                f"the inlet through the lumen's medial graph -- the vessel may be pinched "
                f"shut (a sub-resolution throat) or the surface self-intersects there")
        chain = [t]
        while chain[-1] != src:
            chain.append(pred[chain[-1]])
        chain = chain[::-1]
        out.append((L, np.vstack([inlet.centroid, centres[chain], L.centroid])))
    return out


# --------------------------------------------------------------- branch splitting
class BranchTree:
    """Directed edge list built by merging inlet->outlet paths. Node ids are shared."""

    def __init__(self):
        self.nodes = {}          # id -> dict(xyz, kind, loop)
        self.edges = []          # dict(u, v, pts, r)

    def add_node(self, xyz, kind, loop=None):
        nid = len(self.nodes)
        self.nodes[nid] = dict(xyz=np.asarray(xyz, float).copy(), kind=kind, loop=loop)
        return nid

    def _split(self, ei, j, tol_mm):
        """Return a node at point j of edge ei, splitting the edge or snapping to a
        junction within tol_mm (junction clustering)."""
        e = self.edges[ei]
        s = arclength(e["pts"])
        for end, nid in ((0, e["u"]), (len(s) - 1, e["v"])):
            near = abs(s[j] - s[end]) <= tol_mm
            if (j == end or near) and self.nodes[nid]["kind"] == "junction":
                return nid
        j = int(np.clip(j, 1, len(s) - 2))   # never split onto an inlet/outlet node
        nid = self.add_node(e["pts"][j], "junction")
        tail = dict(u=nid, v=e["v"], pts=e["pts"][j:].copy(), r=e["r"][j:].copy())
        e["v"], e["pts"], e["r"] = nid, e["pts"][:j + 1].copy(), e["r"][:j + 1].copy()
        self.edges.append(tail)
        return nid

    def add_path(self, pts, r, outlet_node, tube=1.0, on_axis=0.25, cluster_frac=1.0,
                 cluster_max_mm=3.0, min_sep_mm=0.5):
        """Merge a path that starts at the (shared) inlet into the existing tree.

        tube:     the path is inside a branch while its distance to that branch's axis
                  is below tube * R there; it leaves for good at the departure point.
        on_axis:  the junction is placed where the path last ran ON the parent's axis
                  (distance < on_axis * R) -- unless that is more than 3 R before the
                  departure (two near-parallel paths), then at the departure itself.
        cluster:  a new junction within clip(cluster_frac * R, min_sep, cluster_max) of
                  an existing one is merged into it (a tri-/n-furcation), so no
                  sub-radius vessel segment is emitted.
        """
        allp = np.vstack([e["pts"] for e in self.edges])
        allr = np.concatenate([e["r"] for e in self.edges])
        owner = np.concatenate([[k] * len(e["pts"]) for k, e in enumerate(self.edges)])
        local = np.concatenate([np.arange(len(e["pts"])) for e in self.edges])
        d, nn = cKDTree(allp).query(pts)
        Rt = allr[nn]
        inside = d < tube * Rt
        if not inside[0]:
            raise CenterlineError("path does not start inside the existing tree")
        k = int(np.flatnonzero(inside)[-1]) + 1
        warn = None
        if k >= len(pts):
            warn = "outlet lies inside an existing branch's lumen; attached at its end"
            k = len(pts) - 1
        onax = np.flatnonzero(d[:k] <= on_axis * Rt[:k])
        m = int(onax[-1]) if len(onax) else 0
        s = arclength(pts)
        if s[k] - s[m] <= 3.0 * Rt[m]:
            anchor, start = m, m + 1
        else:
            anchor, start = k - 1, k
        tol = float(np.clip(cluster_frac * Rt[anchor], min_sep_mm, cluster_max_mm))
        jn = self._split(int(owner[nn[anchor]]), int(local[nn[anchor]]), tol)
        child = np.vstack([self.nodes[jn]["xyz"], pts[start:]])
        rr = np.concatenate([[Rt[anchor]], r[start:]])
        if len(child) < 2:
            child = np.vstack([child, pts[-1]])
            rr = np.append(rr, r[-1])
        self.edges.append(dict(u=jn, v=outlet_node, pts=child, r=rr))
        return warn


def build_branch_tree(paths, radius_fn, inlet_loop, step_mm, inlet_kind="inlet",
                      first_outlet=None, **kw):
    """paths: [(outlet_loop, xyz)] all starting at inlet_loop. Longest first, unless
    `first_outlet` (the aortic outlet) must define the trunk."""
    order = sorted(paths, key=lambda lp: -arclength(lp[1])[-1])
    if first_outlet is not None:
        order.sort(key=lambda lp: lp[0] is not first_outlet)
    T = BranchTree()
    root = T.add_node(inlet_loop.centroid, inlet_kind, inlet_loop.index)
    warnings = []
    for L, p in order:
        kind = "aortic_outlet" if L.role == "aortic_outlet" else "outlet"
        r = radius_fn(p)
        if not T.edges:
            T.edges.append(dict(u=root, v=T.add_node(p[-1], kind, L.index), pts=p, r=r))
            continue
        out = T.add_node(p[-1], kind, L.index)
        w = T.add_path(p, r, out, **kw)
        if w:
            warnings.append(f"loop {L.index}: {w}")
    return T, warnings
