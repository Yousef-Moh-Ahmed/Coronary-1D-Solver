"""STL -> labelled centerline DAG -> solver tree. See stlprep/__init__.py for the stages."""
import os
from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial import cKDTree

from . import centerline as cl
from .capping import open_ends
from .export import write_all
from .mesh import boundary_loops, classify_loops, face_components, load_mesh
from .naming import label_graph
from .topology import assemble, mark_aorta, mark_aortic_stump, measure, mis_function


@dataclass
class Config:
    units: str = "mm"
    coord_system: str = "RAS"           # RAS | LPS | unoriented
    aorta: str = "auto"                 # auto | yes | no
    ds_mm: float = 0.25                 # output centerline / radius sampling
    path_smooth_mm: float = 1.0         # coordinate smoothing window (never radius)
    aorta_min_radius_mm: float = 4.0
    n_coronary_ostia: int = 2           # with aorta: the first N ostia above the valve
    tube: float = 1.0                   # branch splitting: leave parent's tube = R
    cluster_max_mm: float = 3.0         # merge junctions closer than min(R, this)
    junction_margin: float = 1.3        # no slices within this many radii of a junction
    cap_margin: float = 0.8             # ... or of an open end
    overlap_factor: float = 1.0         # ... or where its tube overlaps a neighbour's
    min_radius_mm: float = 0.20         # thinner sections are unresolved, not lesions
    max_slice_to_mis: float = 3.0       # wider sections cut a neighbour, not this lumen
    min_slice_fraction: float = 0.25    # below: lumen from R_MIS, not extrapolated refill
    smooth_mm: float = 0.6              # Savitzky-Golay window on the solver radius
    refine: bool = True                 # tangent-tilt search for the minimum section
    min_margin: float = 0.2             # anatomical decisions below this -> topological
    major_ratio: float = 0.5            # LM ends at the first bifurcation this balanced
    strict: bool = True
    auto_open: bool = True              # find and cut open capped / closed vessel ends
    max_edge_mm: float = 0.5            # split longer triangle edges (0 = never); see run()
    workers: int = 0                    # slicing processes: 0 = cpu_count-1, 1 = serial
                                        # (speed only; the result is the same either way)


@dataclass
class Result:
    graph: object
    loops: list
    mesh_report: object
    has_aorta: bool
    warnings: list
    paths: dict = None


def run(stl, cfg=None, out_dir=None, stem=None, log=print):
    cfg = cfg or Config()
    mesh, rep = load_mesh(stl, cfg.units, strict=cfg.strict)
    log(f"mesh: {rep.n_faces} faces, {rep.components} bodies, extent {rep.extent_mm} mm"
        f" (merged {rep.merged_vertices} duplicate vertices, removed "
        f"{rep.degenerate_faces_removed} degenerate faces)")
    if cfg.auto_open:
        log("opening closed vessel ends:")
        opened, orep = open_ends(mesh, log=lambda s: log("  " + s.strip()))
        rep.auto_open = orep
        if orep["flat_caps"] or orep["cut_tips"]:
            mesh = opened
        else:
            log("  none found (ends already open)")
    if cfg.max_edge_mm and np.median(mesh.edges_unique_length) > 0.5 * cfg.max_edge_mm:
        # AFTER opening the ends: end detection reads geodesic rings off the original
        # triangles, and split first it lost a pointed end on vmr0250 (8 ends -> 6).
        # The medial axis is built from surface VERTICES. A coarse mesh (a 16.7k-face
        # stenosed model: 1.3 mm median edges on 0.6-1.1 mm vessels) has 3-5 vertices
        # around a small vessel, and its stenosis throat had no interior Delaunay
        # centres at all -- "outlet not connected to the inlet". Midpoint splitting adds
        # samples ON the original flat facets, so the surface itself is unchanged
        # (volume to 1e-15) and the slice radii with it.
        import trimesh
        n0 = len(mesh.faces)
        v, f = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces,
                                                max_edge=cfg.max_edge_mm)
        mesh = trimesh.Trimesh(v, f, process=True)
        rep.n_vertices, rep.n_faces = len(mesh.vertices), len(mesh.faces)
        if rep.n_faces > n0:
            log(f"coarse surface: split edges > {cfg.max_edge_mm} mm, {n0} -> "
                f"{rep.n_faces} faces (same surface, more medial-axis samples)")
    loops = boundary_loops(mesh)
    aorta = {"auto": "auto", "yes": True, "no": False}[str(cfg.aorta)]
    has_aorta, warnings = classify_loops(loops, aorta, cfg.aorta_min_radius_mm)
    warnings = rep.warnings + warnings
    log(f"loops: {len(loops)} open; aorta {'present' if has_aorta else 'absent'}; "
        + ", ".join(f"{L.role}(r={L.radius:.2f})" for L in sorted(loops, key=lambda L: -L.area)))

    _, vlab = face_components(mesh)
    kd = cKDTree(mesh.vertices)
    radius_fn = lambda p: kd.query(p)[0]                       # noqa: E731
    trees = []
    for tree_id in sorted({L.tree for L in loops if L.tree >= 0}):
        mine = [L for L in loops if L.tree == tree_id and L.role != "ignored"]
        inlet = next((L for L in mine if L.role in ("inlet", "aortic_inlet")), None)
        outs = [L for L in mine if L.role in ("outlet", "aortic_outlet")]
        if inlet is None or not outs:
            continue
        comp = inlet.component
        allc = [L for L in loops if L.component == comp]
        C, R, Gm = cl.medial_graph(mesh, np.flatnonzero(vlab == comp), allc)
        paths = cl.minimal_paths(C, R, Gm, inlet, outs)
        step = min(cfg.ds_mm, 0.1)
        paths = [(L, cl.smooth_path(p, cfg.path_smooth_mm, step)) for L, p in paths]
        first = next((L for L in outs if L.role == "aortic_outlet"), None)
        T, w = cl.build_branch_tree(
            paths, radius_fn, inlet, cfg.ds_mm,
            inlet_kind="aortic_inlet" if inlet.role == "aortic_inlet" else "inlet",
            first_outlet=first, tube=cfg.tube, cluster_max_mm=cfg.cluster_max_mm,
            min_sep_mm=2 * cfg.ds_mm)
        warnings += w
        log(f"tree {tree_id}: {len(C)} medial vertices, {len(outs)} outlets -> "
            f"{len(T.edges)} segments")
        trees.append((T, tree_id))
    if not trees:
        raise cl.CenterlineError("no inlet/outlet pair found on any mesh body")

    G = assemble(trees, cfg.ds_mm)
    mis = mis_function(mesh)
    axis = None
    if has_aorta:
        ostia = mark_aorta(G, cfg.ds_mm, mis, cfg.n_coronary_ostia)
        log("aorta: ostia at " + ", ".join(
            f"{pos:.1f} mm ({'coronary' if c else 'aortic branch'})" for _, pos, c in ostia))
        extra = [n for n, _, c in ostia if not c]
        if extra:
            warnings.append(f"{len(extra)} aortic branch(es) beyond the first "
                            f"{cfg.n_coronary_ostia} ostia are not coronary; named "
                            f"AorticBranchK and not exported")
        axis = np.vstack([d["pts"] for _, _, d in G.edges(data=True)
                          if d["region"] == "aorta"])
    else:
        big = [L for L in loops if L.role == "inlet" and L.radius >= cfg.aorta_min_radius_mm]
        if big:
            ost = mark_aortic_stump(G, cfg.ds_mm, mis, max(L.radius for L in big),
                                    min_bulb_mm=0.75 * cfg.aorta_min_radius_mm)
            log(f"aortic stump: inlet r {max(L.radius for L in big):.1f} mm is aortic, not "
                f"coronary; {len(ost)} ostium/ostia found, the bulb is not exported")
    measure(G, mesh, cfg, mis, log=log)
    meta = label_graph(G, cfg.coord_system, aorta_axis=axis, min_margin=cfg.min_margin,
                       major_ratio=cfg.major_ratio)
    meta["warnings"] = warnings + meta["warnings"]
    for k in meta["warnings"]:
        log(f"  ! {k}")
    res = Result(G, loops, rep, has_aorta, meta["warnings"])
    if out_dir:
        src = stl if isinstance(stl, str) else "<in-memory mesh>"
        prov = {"_source_stl": os.path.abspath(src) if isinstance(stl, str) else src,
                "_units": cfg.units,
                # workers changes speed, not the result: kept out so outputs are identical
                "_args": {k: v for k, v in asdict(cfg).items() if k != "workers"}}
        stem = stem or os.path.splitext(os.path.basename(src))[0]
        res.paths = write_all(G, loops, rep, prov, out_dir, stem)
        for k, p in res.paths.items():
            log(f"wrote {k}: {p}")
    return res
