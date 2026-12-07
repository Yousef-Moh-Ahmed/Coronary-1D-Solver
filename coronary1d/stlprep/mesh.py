"""Stage 1: load, clean and validate the surface; find and classify its open boundary loops.

Everything downstream is in millimetres. An STL carries no units, so the caller must
state them (CLAUDE.md: a 10x unit error is silent and fatal through 1/r^4).
"""
from dataclasses import dataclass, field

import numpy as np

TO_MM = {"mm": 1.0, "cm": 10.0, "m": 1000.0}


class MeshValidationError(ValueError):
    """The surface cannot be processed as given."""


class WatertightMeshError(MeshValidationError):
    """A closed surface has no inlet/outlet to seed centerlines from."""


@dataclass
class BoundaryLoop:
    index: int
    vertices: np.ndarray          # ordered vertex ids around the loop
    centroid: np.ndarray          # mm
    normal: np.ndarray            # unit, pointing OUT of the vessel
    area: float                   # mm^2, of the loop's best-fit planar polygon
    component: int                # connected mesh body it belongs to
    role: str = "unknown"         # aortic_inlet | aortic_outlet | inlet | outlet
    tree: int = -1                # coronary tree id (assigned by classify_loops)

    @property
    def radius(self):
        return float(np.sqrt(self.area / np.pi))

    def to_dict(self):
        return dict(index=self.index, role=self.role, component=self.component,
                    tree=self.tree, centroid_mm=self.centroid.round(4).tolist(),
                    normal=self.normal.round(5).tolist(), area_mm2=round(self.area, 5),
                    radius_mm=round(self.radius, 5), n_vertices=int(len(self.vertices)))


@dataclass
class MeshReport:
    n_vertices_in: int = 0
    n_vertices: int = 0
    n_faces: int = 0
    merged_vertices: int = 0
    degenerate_faces_removed: int = 0
    duplicate_faces_removed: int = 0
    non_manifold_edges: int = 0
    components: int = 0
    extent_mm: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    auto_open: dict = field(default_factory=dict)


def load_mesh(path_or_mesh, units, strict=True):
    """Load an STL (or take a trimesh), scale to mm, clean it, check manifoldness.

    Returns (mesh_mm, MeshReport). strict=True raises on non-manifold edges, which make
    boundary loops and cross-sections ambiguous; strict=False records a warning instead.
    """
    import trimesh

    if units not in TO_MM:
        raise ValueError(f"units must be one of {sorted(TO_MM)}, got {units!r}")
    if isinstance(path_or_mesh, trimesh.Trimesh):
        mesh = path_or_mesh.copy()
    else:
        mesh = trimesh.load(path_or_mesh, force="mesh", process=False)
    rep = MeshReport(n_vertices_in=len(mesh.vertices))
    mesh.apply_scale(TO_MM[units])

    mesh.merge_vertices()                         # STL stores every corner separately
    rep.merged_vertices = rep.n_vertices_in - len(mesh.vertices)
    nondeg = mesh.nondegenerate_faces()
    rep.degenerate_faces_removed = int((~nondeg).sum())
    mesh.update_faces(nondeg)
    uniq = mesh.unique_faces()
    rep.duplicate_faces_removed = int((~uniq).sum())
    mesh.update_faces(uniq)
    mesh.remove_unreferenced_vertices()
    if len(mesh.faces) == 0:
        raise MeshValidationError("mesh has no valid faces after cleaning")

    _, counts = np.unique(mesh.edges_sorted, axis=0, return_counts=True)
    rep.non_manifold_edges = int((counts > 2).sum())
    if rep.non_manifold_edges:
        msg = (f"{rep.non_manifold_edges} non-manifold edges (shared by >2 faces); "
               f"repair the surface (e.g. pymeshfix) first")
        if strict:
            raise MeshValidationError(msg)
        rep.warnings.append(msg)
    if not mesh.is_winding_consistent:
        rep.warnings.append("face winding inconsistent; normals were re-oriented")
        trimesh.repair.fix_normals(mesh)

    rep.n_vertices, rep.n_faces = len(mesh.vertices), len(mesh.faces)
    rep.components = int(mesh.body_count)
    ext = mesh.bounds[1] - mesh.bounds[0]
    rep.extent_mm = ext.round(3).tolist()
    if ext.max() < 5 or ext.max() > 400:
        msg = (f"largest extent {ext.max():.1f} mm is implausible for coronary anatomy -- "
               f"are the units really {units!r}?")
        if strict:
            raise MeshValidationError(msg + " (pass strict=False / --no-strict to override)")
        rep.warnings.append(msg)
    return mesh, rep


def face_components(mesh):
    """Connected-body label per face and per vertex."""
    import trimesh
    labels = trimesh.graph.connected_component_labels(mesh.face_adjacency,
                                                      node_count=len(mesh.faces))
    vlab = np.full(len(mesh.vertices), -1)
    vlab[mesh.faces.ravel()] = np.repeat(labels, 3)
    return labels, vlab


def boundary_loops(mesh):
    """Open boundary loops (edges used by exactly one face), ordered, with geometry.

    Raises WatertightMeshError when there are none.
    """
    import trimesh

    single = trimesh.grouping.group_rows(mesh.edges_sorted, require_count=1)
    edges = mesh.edges_sorted[single]
    if len(edges) == 0:
        raise WatertightMeshError(
            "the surface is closed and no vessel end could be found on it (no flat caps, "
            "and no geodesic tip that opens into a tube), so there is no inlet or outlet "
            "to seed centerlines from. Is this a vessel tree? If it is, its ends may be "
            "very irregular: clip them open with a plane and re-run.")

    adj = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    bad = [v for v, n in adj.items() if len(n) != 2]
    if bad:
        raise MeshValidationError(
            f"{len(bad)} boundary vertices are shared by more than one hole (a 'bowtie' "
            f"boundary); loops are ambiguous. Repair the mesh first.")

    _, vlab = face_components(mesh)
    loops, seen = [], set()
    for start in adj:
        if start in seen:
            continue
        order, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = [n for n in adj[cur] if n != prev]
            if not nxt or nxt[0] == start:
                break
            prev, cur = cur, nxt[0]
            if cur in seen:
                break
            order.append(cur)
            seen.add(cur)
        loops.append(_loop_geometry(mesh, np.array(order), vlab, len(loops)))
    return loops


def _loop_geometry(mesh, order, vlab, index):
    p = mesh.vertices[order]
    q = np.roll(p, -1, axis=0)
    newell = 0.5 * np.cross(p, q).sum(axis=0)        # area vector of the polygon
    area = float(np.linalg.norm(newell))
    n = newell / area if area > 0 else np.array([0.0, 0.0, 1.0])
    seg = np.linalg.norm(q - p, axis=1)
    centroid = (((p + q) / 2) * seg[:, None]).sum(0) / max(seg.sum(), 1e-12)
    # outward = away from the wall the loop bounds. The surface lies behind the hole,
    # so its nearby vertices sit on the -n side.
    r = np.sqrt(area / np.pi)
    d = np.linalg.norm(mesh.vertices - centroid, axis=1)
    near = (d < 3 * r) & (d > 0)
    near[order] = False
    if near.any():
        behind = mesh.vertices[near].mean(0) - centroid
        if behind @ n > 0:
            n = -n
    return BoundaryLoop(index=index, vertices=order, centroid=centroid, normal=n,
                        area=area, component=int(vlab[order[0]]))


def classify_loops(loops, aorta="auto", aorta_min_radius_mm=4.0, min_loop_radius_mm=0.15):
    """Assign each loop a role and a coronary tree id. Returns (has_aorta, warnings).

    With an aorta: the two largest loops of the component that holds them are the
    aortic inlet (larger) and outlet; every other loop is a coronary outlet. Without:
    in each connected component the largest loop is the ostial inlet, the rest outlets.

    aorta="auto" decides by calibre: an aorta is present when the second-largest loop
    is at least `aorta_min_radius_mm` in equivalent radius. Coronary ostia are ~1.5-2.5
    mm and the aortic root ~10-15 mm, so 4 mm separates them with margin either side.
    """
    warnings = []
    # A loop narrower than any vessel the solver can use is a HOLE in the surface (a
    # segmentation defect), not a vessel end: VMR-free benchmark Patient 4 (Carson 2019)
    # has an r = 0.04 mm one; taken as an outlet it grew a 0.3 mm "RCA" second tree.
    holes = [L for L in loops if L.radius < min_loop_radius_mm]
    for L in holes:
        L.role, L.tree = "ignored", -1
        warnings.append(f"loop {L.index} (r = {L.radius:.3f} mm) is a hole in the surface, "
                        f"not a vessel end; ignored")
    loops = [L for L in loops if L.radius >= min_loop_radius_mm]
    by_area = sorted(loops, key=lambda L: -L.area)
    if aorta == "auto":
        has_aorta = len(by_area) >= 3 and by_area[1].radius >= aorta_min_radius_mm
    else:
        has_aorta = bool(aorta)

    if has_aorta:
        if len(by_area) < 3:
            raise MeshValidationError("aorta requested but fewer than 3 open loops")
        a_in, a_out = by_area[0], by_area[1]
        if a_in.component != a_out.component:
            raise MeshValidationError("the two largest loops (taken as the aortic ends) lie "
                                      "on different mesh bodies")
        a_in.role, a_out.role = "aortic_inlet", "aortic_outlet"
        a_in.tree = a_out.tree = 0
        for L in by_area[2:]:
            L.role = "outlet"
            L.tree = 0 if L.component == a_in.component else -1
            if L.component != a_in.component:
                warnings.append(f"loop {L.index} is on a body detached from the aorta; "
                                f"it is ignored")
                L.role = "ignored"
        return True, warnings

    comps = sorted({L.component for L in loops})
    for t, c in enumerate(comps):
        mine = sorted((L for L in loops if L.component == c), key=lambda L: -L.area)
        mine[0].role = "inlet"
        for L in mine:
            L.tree = t
        for L in mine[1:]:
            L.role = "outlet"
        if len(mine) == 1:
            warnings.append(f"component {c} has a single open loop (inlet, no outlet); it "
                            f"cannot form a vessel and is ignored")
            mine[0].role = "ignored"
    return False, warnings
