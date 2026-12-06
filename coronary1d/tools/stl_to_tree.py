"""STL surface -> branch tree + TRUE cross-sectional area -> tree JSON.  PLAN.md Step 2.

THE ONE THING THAT MATTERS HERE
Radius comes from slicing the mesh with a plane perpendicular to the centerline tangent
and measuring the enclosed polygon area:  r_eff = sqrt(A/pi).  NOT from the maximum
inscribed sphere.

That is measured, not assumed. On an area-preserving eccentric (3:1) test lesion, throat
radius error was:

    perpendicular slicing   +3.3%
    inscribed sphere       -33.9%     <-- reads the minor axis

On a *circular* lesion MISR is actually the better of the two (+3.3% vs +7.7%), so the
advantage is entirely about shape -- and real atherosclerotic plaque is eccentric. The
error direction matters too: under-reading the throat inflates (A_ref/A_min - 1)^2 and
collapses FFR, i.e. systematic false positives.

APPROACH
trimesh + scikit-image rather than VMTK: the full VMTK stack installs here but its
Voronoi centerline algorithm proved fragile on this platform, while voxel skeletonisation
is robust. The perpendicular-slicing requirement is satisfied either way.

    python tools/stl_to_tree.py stl/single.stl --units mm --truth stl/single_truth.json
    python tools/stl_to_tree.py stl/rca.stl --units mm --out trees/rca.json
"""
import argparse
import datetime
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


# ---------------------------------------------------------------- preflight
def preflight(mesh, units, strict=True):
    """The five checks from PLAN.md Step 2a. Each of these otherwise fails silently."""
    issues, notes = [], []

    before = len(mesh.vertices)
    mesh.merge_vertices()                      # classic STL duplicates every vertex
    notes.append(f"vertices {before} -> {len(mesh.vertices)} after merge")

    if not mesh.is_watertight:
        issues.append("not watertight (repair with pymeshfix before trusting areas)")
    if not mesh.is_winding_consistent:
        issues.append("winding inconsistent (normals disagree)")
    notes.append(f"watertight={mesh.is_watertight} euler={mesh.euler_number} "
                 f"faces={len(mesh.faces)} bodies={mesh.body_count}")
    if mesh.body_count > 1:
        notes.append(f"{mesh.body_count} disconnected bodies -> extracted as "
                     f"{mesh.body_count} independent trees (normal for a segmented "
                     f"coronary STL: LAD/LCx/RCA are usually separate components)")

    to_mm = {"mm": 1.0, "cm": 10.0, "m": 1000.0}[units]
    ext_mm = (mesh.bounds[1] - mesh.bounds[0]) * to_mm
    notes.append(f"extent = {np.round(ext_mm, 2)} mm (assuming input in {units})")
    if ext_mm.max() < 5 or ext_mm.max() > 400:
        issues.append(f"largest extent {ext_mm.max():.1f} mm is implausible for a coronary "
                      f"tree -- are the units really {units}?")

    print("preflight:")
    for n in notes:
        print(f"  - {n}")
    for i in issues:
        print(f"  ! {i}")
    if issues and strict:
        raise SystemExit("preflight failed; pass --no-strict to continue anyway")
    return to_mm


# ---------------------------------------------------------------- skeleton graph
def skeleton_graph(mesh, to_mm, pitch_mm, max_lumen_mm=0.0):
    """Voxelise -> EDT -> 3D skeleton -> 26-connected graph. Coordinates in mm.

    max_lumen_mm > 0 deletes voxels whose inscribed radius exceeds it BEFORE
    skeletonising. VMR coronary models often include the aorta, and on a full
    aorta+coronary model (0069) the skeleton is dominated by the aorta: stripping it
    vessel-by-vessel afterwards left just 2 usable coronary vessels out of ~20, because
    the coronaries had already been fragmented into sub-millimetre stubs hanging off an
    aortic trunk. Masking by calibre first means the skeleton only ever covers the
    coronaries, which is what the FFR model is about.
    """
    from scipy import ndimage
    from skimage.morphology import skeletonize
    import networkx as nx

    pitch = pitch_mm / to_mm
    vg = mesh.voxelized(pitch=pitch).fill()
    mask = np.asarray(vg.matrix, dtype=bool)
    # Full resolution, deliberately. Decimating the mask before this EDT was tried and
    # REVERTED: it saved 6 s but a decimated mask's EDT is not the decimated EDT, so the
    # core extent and aorta centroid shifted, the ostium heuristic picked wrong endpoints
    # (local r collapsed to 0.300 mm = one voxel) and the tree lost a branch -- 17 paths
    # and 15 vessels became 16 and 14.
    edt = ndimage.distance_transform_edt(mask) * pitch_mm
    if max_lumen_mm:
        # EDT is the distance to the nearest wall, so it is SMALL near the wall even
        # inside a huge vessel. Thresholding it directly leaves a hollow shell of aorta
        # (measured: removed only 33% of voxels and the aorta survived). Instead find the
        # large-calibre CORE and dilate it by its own radius, which sweeps out the whole
        # aortic cross-section and leaves the coronaries intact.
        core = edt > max_lumen_mm
        if core.any():
            r_vox = float(edt[core].max()) / pitch_mm
            # Dilating by radius R is exactly "within distance R of the core", so one EDT
            # replaces R iterations of binary_dilation -- at 0.3 mm pitch an aortic core of
            # r=13 mm meant 44 full-grid morphological passes.
            #
            # The DILATION may be computed coarse: it only has to swell a ~13 mm structure,
            # so a ~0.6 mm grid moves its boundary by under one coarse voxel. (Decimating
            # the EDT that FINDS the core is a different matter and broke the tree -- see
            # above.) Verified output-identical: 17 branch paths, 15 vessels, ostia
            # r 1.217/2.272 mm, before and after.
            f = max(1, int(round(0.6 / pitch_mm)))
            if f > 1 and core[::f, ::f, ::f].any():
                big_c = (ndimage.distance_transform_edt(~core[::f, ::f, ::f])
                         <= max(r_vox / f, 1.0))
                big_region = np.repeat(np.repeat(np.repeat(big_c, f, 0), f, 1), f, 2)
                big_region = big_region[:mask.shape[0], :mask.shape[1], :mask.shape[2]]
                if big_region.shape != mask.shape:   # decimation dropped a partial voxel
                    pad = [(0, m - b) for m, b in zip(mask.shape, big_region.shape)]
                    big_region = np.pad(big_region, pad, constant_values=False)
            else:
                big_region = ndimage.distance_transform_edt(~core) <= max(r_vox, 1.0)
            keep = mask & ~big_region
        else:
            keep = mask.copy()
        lab, n = ndimage.label(keep)
        nkept = 0
        if n:
            sizes = ndimage.sum(keep, lab, range(1, n + 1))
            big = [i + 1 for i, s in enumerate(sizes) if s >= 500]
            nkept = len(big)
            keep = np.isin(lab, big) if big else np.zeros_like(keep)
        print(f"  calibre mask (core > {max_lumen_mm} mm dilated away): "
              f"{mask.sum()} -> {keep.sum()} voxels, {n} components, {nkept} kept")
        if keep.sum() < 500:
            raise SystemExit("calibre mask removed everything; raise --max-lumen-mm")
        # Remember where the aorta was: each coronary tree's OSTIUM is the end adjacent
        # to it. The default "widest free end" heuristic fails here -- after masking, a
        # coronary's aortic cut face is not necessarily its widest point, and picking
        # wrong orients the whole vessel backwards, so the solver reports FFR at the
        # aortic end and the lesion positions mirror.
        ci = np.argwhere(core)
        aorta_centroid = (vg.indices_to_points(ci).mean(0) * to_mm) if len(ci) else None
        mask = keep
        edt = ndimage.distance_transform_edt(mask) * pitch_mm
    skel = skeletonize(mask)
    idx = np.argwhere(skel)
    if len(idx) < 8:
        raise SystemExit("skeleton too small; lower --pitch-mm")

    G = nx.Graph()
    G.add_nodes_from(range(len(idx)))
    lookup = {tuple(p): i for i, p in enumerate(idx)}
    for i, p in enumerate(idx):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == dy == dz == 0:
                        continue
                    j = lookup.get((p[0] + dx, p[1] + dy, p[2] + dz))
                    if j is not None and j > i:
                        G.add_edge(i, j, weight=float(np.linalg.norm([dx, dy, dz])))
    # Keep ALL components, not just the largest. Stripping the aorta by calibre splits
    # one mesh body into several disconnected coronary trees (3 for 0069), and taking
    # only the biggest silently discarded two of them.
    comps = [c for c in nx.connected_components(G) if len(c) >= 8]
    if not comps:
        raise SystemExit("no skeleton component large enough")
    G = G.subgraph(set().union(*comps)).copy()
    if len(comps) > 1:
        print(f"  skeleton has {len(comps)} disconnected trees "
              f"(sizes {sorted((len(c) for c in comps), reverse=True)})")

    pts_mm = vg.indices_to_points(idx) * to_mm
    r_edt = np.array([edt[tuple(p)] for p in idx])
    globals()["_AORTA_CENTROID"] = aorta_centroid if max_lumen_mm else None
    deg = dict(G.degree())
    print(f"  voxels {mask.sum()}  skeleton {len(idx)}  graph {G.number_of_nodes()}n/"
          f"{G.number_of_edges()}e  endpoints {sum(1 for n in G if deg[n] == 1)}  "
          f"junction nodes {sum(1 for n in G if deg[n] >= 3)}")
    return G, pts_mm, r_edt


def prune_spurs(G, pts_mm, min_len_mm, r_edt=None, r_mult=1.0):
    """Drop short skeleton spurs -- voxel skeletons sprout them at caps and bulges.

    Threshold is SCALE-AWARE on an ASPECT RATIO: a spur goes if it is shorter than
    `r_mult` times its OWN median lumen radius. A tube must be longer than it is wide, so
    a 0.17 mm stub lying inside a 2.1 mm-radius trunk (ratio 0.08) cannot be a vessel,
    while a genuine thin side branch -- 1.2 mm at 0.4 mm radius, ratio 3.0 -- survives.

    Use the spur's OWN radius, not the radius where it ATTACHES. Measured: keying on the
    attachment radius regressed 0250_H_CORO_CAD from 12 vessels / 5 paths to 7 vessels /
    1 path, longest 92.45 -> 192.04 mm -- the whole-tree collapse this function's history
    already warned about. That model carries an aortic stub of 7-9 mm radius, so a genuine
    coronary leaving it faced a ~8 mm threshold and was pruned. By its own radius the same
    coronary scores ~30 mm / ~1.5 mm = 20 and is kept.

    That distinction is why the absolute threshold failed both ways. At the default of 0 it
    pruned nothing, and the stubs did real damage: they are TERMINAL, so decompose()'s
    junction-cluster collapse skipped them (it only contracts stubs whose both ends are
    interior), they then failed the min_vessel_mm check and were dropped -- but the parent
    vessel had already been split at that node and was never rejoined. Measured on
    examples_tree_5/LAD: 3 true vessels became 11 branch paths, one vessel fragmented into
    a chain of 3.84 + 2.13 + 8.85 + 19.20 mm pieces all at the same radius (~2.14 mm),
    separated by 0.17 mm stubs. Conversely an absolute 1.5 mm removed GENUINE side branches
    on real VMR geometry and collapsed a whole tree into one 201 mm path -- because real
    coronary branches can be short and thin at once, which only a scale-free ratio
    separates from an artefact.
    """
    G = G.copy()
    changed = True
    dropped = 0
    while changed:
        changed = False
        deg = dict(G.degree())
        for leaf in [n for n in G if deg.get(n) == 1]:
            if leaf not in G:
                continue                       # removed earlier in this pass
            path = [leaf]
            cur, prev = leaf, None
            while True:
                nbs = [x for x in G.neighbors(cur) if x != prev]
                if len(nbs) != 1 or G.degree(nbs[0]) > 2:
                    break
                prev, cur = cur, nbs[0]
                path.append(cur)
            end = [x for x in G.neighbors(path[-1]) if x not in path]
            if not end:
                continue                       # whole component; keep it
            length = np.linalg.norm(np.diff(pts_mm[path], axis=0), axis=1).sum() \
                if len(path) > 1 else 0.0
            thr = min_len_mm
            if r_edt is not None and r_mult > 0:
                own = float(np.median(r_edt[path]))      # the spur's own calibre
                thr = max(thr, r_mult * own)
            if length < thr:
                G.remove_nodes_from(path)
                dropped += 1
                changed = True
    d2 = dict(G.degree())
    how = f"< {min_len_mm} mm" + (f" or {r_mult:g}x own radius" if r_edt is not None
                                  and r_mult > 0 else "")
    print(f"  after pruning: {dropped} spur(s) {how} removed; "
          f"{G.number_of_nodes()}n/{G.number_of_edges()}e  "
          f"endpoints {sum(1 for n in G if d2[n] == 1)}  "
          f"junctions {sum(1 for n in G if d2[n] >= 3)}")
    return G


def _walk_branches(G, pts_mm):
    deg = dict(G.degree())
    special = [n for n in G if deg[n] != 2]
    if not special:
        raise SystemExit("skeleton is a closed loop; cannot root a tree")

    branches, seen = [], set()
    for s in special:
        for nb in G.neighbors(s):
            if (s, nb) in seen:
                continue
            path = [s, nb]
            seen.add((s, nb))
            seen.add((nb, s))
            prev, cur = s, nb
            while deg[cur] == 2:
                nxt = next(x for x in G.neighbors(cur) if x != prev)
                seen.add((cur, nxt))
                seen.add((nxt, cur))
                path.append(nxt)
                prev, cur = cur, nxt
            branches.append(path)
    return branches, set(special), deg


def decompose(G, pts_mm, min_branch_mm=1.0):
    """Split the graph into branch paths between endpoints / junction nodes.

    Collapses junction CLUSTERS. A voxel skeleton does not produce one clean degree-3
    node at a bifurcation -- the junction region is several voxels across, so it yields
    two or three adjacent degree-3 nodes joined by sub-millimetre stubs. Left alone those
    stubs become separate "vessels" (measured: 0.12-0.21 mm long). Any interior branch
    shorter than min_branch_mm whose both ends are special is therefore contracted, and
    its endpoints are unioned into a single logical junction.
    """
    branches, special, deg = _walk_branches(G, pts_mm)

    parent = {n: n for n in special}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    collapsed = 0
    keep = []
    for b in branches:
        length = np.linalg.norm(np.diff(pts_mm[b], axis=0), axis=1).sum()
        interior = deg[b[0]] >= 3 and deg[b[-1]] >= 3
        if interior and length < min_branch_mm:
            union(b[0], b[-1])
            collapsed += 1
            continue
        keep.append(b)

    if collapsed:
        # each collapsed stub was walked from both ends, so halve the count
        print(f"  collapsed {collapsed // 2 or collapsed} junction-cluster stub(s) "
              f"shorter than {min_branch_mm} mm")

    # dedupe: every surviving branch was walked from both ends
    uniq, seen_key = [], set()
    for b in keep:
        key = tuple(sorted((b[0], b[-1]))) + (len(b),)
        if key in seen_key:
            continue
        seen_key.add(key)
        uniq.append(b)

    node_of = {n: find(n) for n in special}
    return uniq, special, node_of


def valid_window(path, pts_mm, r_edt, deg, s_mm, margin=1.3, cap_margin=0.8):
    """Arclength mask of samples whose cross-section is measurable.

    Returns a mask over `s_mm`, NOT a truncated path. The vessel keeps its full length;
    the excluded span is refilled from the fitted reference instead. Truncating instead
    cost 30% of a short vessel's length (measured: 1.70 -> 1.15 cm), which under-counts
    viscous loss, and it put the lesion on the first retained sample so the solver's
    reference baseline anchored to diseased wall.
    """
    lo = (margin if deg.get(path[0], 1) >= 3 else cap_margin) * max(float(r_edt[path[0]]), 1e-6)
    hi = (margin if deg.get(path[-1], 1) >= 3 else cap_margin) * max(float(r_edt[path[-1]]), 1e-6)
    m = (s_mm >= lo) & (s_mm <= s_mm[-1] - hi)
    if m.sum() < 4:                           # never exclude a branch out of existence
        return np.ones_like(s_mm, dtype=bool)
    return m


def trim_junction_ends(path, pts_mm, r_edt, node_of, deg, margin=1.3, cap_margin=0.8):
    """Drop centerline points too close to a junction (or a capped free end).

    Cross-sectional area is not defined inside a bifurcation: a plane there cuts the
    merged parent+daughter lumen and reports a vastly inflated area. Measured before this
    trim, a daughter branch reported a reference radius of 4.7 mm against a true ~1.8 mm,
    which also dragged the taper fit up and faked a 43% stenosis.

    SimVascular handles this by labelling slices that cross more than one branch as
    "junction" and excluding them (Pfaller et al. 2022). This is the cheap equivalent: a
    margin scaled by the local vessel radius. `cap_margin` likewise drops the rounded end
    caps that voxel+marching-cubes synthesis produces; real STLs with flat open caps need
    less.
    """
    if len(path) < 4:
        return path
    seg = np.linalg.norm(np.diff(pts_mm[path], axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])

    def drop_at(node, frac):
        return frac * max(float(r_edt[node]), 1e-6)

    lo = drop_at(path[0], margin if deg.get(path[0], 1) >= 3 else cap_margin)
    hi = drop_at(path[-1], margin if deg.get(path[-1], 1) >= 3 else cap_margin)
    m = (s >= lo) & (s <= s[-1] - hi)
    if m.sum() < 4:                           # never trim a branch out of existence
        return path
    return [path[i] for i in np.where(m)[0]]


def build_tree(branches, node_of, deg, pts_mm, r_edt, root_hint=None, prefix="root"):
    """Orient branches away from the ostium and assign parent/child names.

    The ostium is the free end with the LARGEST local radius: coronary arteries taper
    distally, so the widest terminal is the inlet. Pass --root-xyz to override.
    """
    def key(n):
        return node_of.get(n, n)

    tips = {}
    for b in branches:
        for t in (b[0], b[-1]):
            tips[key(t)] = tips.get(key(t), 0) + 1
    free = [t for t, c in tips.items() if c == 1] or list(tips)

    aorta = globals().get("_AORTA_CENTROID")
    if root_hint is not None:
        root_node = min(free, key=lambda n: np.linalg.norm(pts_mm[n] - root_hint))
        why = "from --root-xyz"
    elif aorta is not None:
        root_node = min(free, key=lambda n: np.linalg.norm(pts_mm[n] - aorta))
        why = "nearest the masked aorta"
    else:
        root_node = max(free, key=lambda n: r_edt[n])
        why = "widest free end"
    print(f"  ostium at {np.round(pts_mm[root_node], 2)} mm, local r = "
          f"{r_edt[root_node]:.3f} mm ({why})")

    adj = {}
    for k, b in enumerate(branches):
        adj.setdefault(key(b[0]), []).append((k, False))
        adj.setdefault(key(b[-1]), []).append((k, True))

    tree, used = [], set()
    queue = [(root_node, None)]
    while queue:
        node, parent_name = queue.pop(0)
        for k, flip in adj.get(node, []):
            if k in used:
                continue
            used.add(k)
            path = branches[k][::-1] if flip else branches[k]
            if parent_name is None:
                name = prefix
            else:
                sibs = sum(1 for t in tree if t["parent"] == parent_name)
                name = f"{parent_name}_b{sibs + 1}"
            tree.append({"name": name, "parent": parent_name, "path": path})
            queue.append((key(path[-1]), name))
    if len(used) < len(branches):
        print(f"  ! {len(branches) - len(used)} branch(es) unreachable from the ostium "
              f"-- disconnected skeleton?")
    return tree


# ---------------------------------------------------------------- resampling
def smooth_polyline(p, win=9):
    if len(p) < win or win < 3:
        return p
    k = np.ones(win) / win
    out = np.empty_like(p)
    for c in range(3):
        padded = np.pad(p[:, c], win // 2, mode="edge")
        out[:, c] = np.convolve(padded, k, mode="valid")[:len(p)]
    return out


def resample(p, step_mm):
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] <= 0:
        return p, s
    n = max(int(np.floor(s[-1] / step_mm)) + 1, 4)
    ss = np.linspace(0, s[-1], n)
    return np.column_stack([np.interp(ss, s, p[:, c]) for c in range(3)]), ss


def tangents(p):
    t = np.gradient(p, axis=0)
    n = np.linalg.norm(t, axis=1, keepdims=True)
    return t / np.where(n > 0, n, 1.0)


# ---------------------------------------------------------------- the key step
SLICE_STATS = {"none": 0, "nopoly": 0, "outside": 0, "ok": 0, "err": 0}
SLICE_ERRS = {}


_LOCAL = {}


#: Below this face count, sectioning the whole mesh beats a KD-tree query plus submesh
#: construction. MEASURED on examples_tree_1_LAD (65k faces): local 100.9 s vs whole-mesh
#: 67.4 s for identical radii. On svCoronaryNormal (520k faces) it is the other way by
#: 6x (28.9 -> 4.7 ms per section), so the optimisation is size-gated, not universal.
LOCAL_SECTION_MIN_FACES = 150_000


def _local_mesh(mesh_mm, p, radius):
    """Sub-mesh of faces whose centroid lies within `radius` of p.

    A coronary cross-section is a few mm across, but trimesh.section() tests every face:
    measured 28.9 ms per section on a 520k-face mesh, and slicing was 95.5% of a 15-minute
    extraction. Restricting to local faces makes the cost independent of mesh size.

    Keyed on id(mesh) so the KD-tree over face centroids is built once per mesh.
    """
    key = id(mesh_mm)
    tree = _LOCAL.get(key)
    if tree is None:
        from scipy.spatial import cKDTree
        tree = cKDTree(mesh_mm.triangles_center)
        _LOCAL[key] = tree
    idx = tree.query_ball_point(p, radius)
    if not idx:
        return None
    return mesh_mm.submesh([idx], append=True, repair=False)


def _slice_area(mesh_mm, p, t, r_hint=None):
    """Area of the cross-section through p normal to t.

    Sections a LOCAL sub-mesh and grows the neighbourhood until the polygon fits well
    inside it -- a fixed radius would silently clip a wide section and under-report the
    area, which through 1/r^4 is exactly the error this pipeline cannot afford.
    """
    from shapely.geometry import Point
    sec = None
    r0 = max(3.0 * float(r_hint), 2.5) if r_hint else 4.0
    if (len(mesh_mm.faces) < LOCAL_SECTION_MIN_FACES
            or os.environ.get("CORONARY_NO_LOCAL_SECTION") == "1"):
        r0 = float("inf")                 # whole-mesh section: cheaper on small meshes
    for _ in range(4):
        if not np.isfinite(r0):
            break
        sub = _local_mesh(mesh_mm, p, r0)
        if sub is not None:
            sec = sub.section(plane_origin=p, plane_normal=t)
        if sec is not None:
            # reject a clipped section: polygon reaching the edge of the neighbourhood
            d = np.linalg.norm(np.asarray(sec.vertices) - p, axis=1).max()
            if d < 0.8 * r0:
                break
            sec = None
        r0 *= 2.0
        if r0 > 64.0:
            break
    if sec is None:                       # fall back to the whole mesh rather than guess
        sec = mesh_mm.section(plane_origin=p, plane_normal=t)
    if sec is None:
        SLICE_STATS["none"] += 1
        return np.nan
    planar, to_3D = sec.to_2D(normal=t)
    # to_2D returns the 2D -> 3D transform, so invert it to place p in planar coords.
    # Getting this backwards made the containment test fail on 388 of 388 slices, which
    # silently demoted every lookup to the nearest-polygon fallback -- harmless when a
    # plane cuts one lumen, wrong when it cuts a neighbouring branch too.
    q = np.linalg.inv(to_3D) @ np.append(p, 1.0)
    pt = Point(q[0], q[1])
    polys = planar.polygons_full
    if not len(polys):
        SLICE_STATS["nopoly"] += 1
        return np.nan
    SLICE_STATS["ok"] += 1
    if not any(pl.contains(pt) for pl in polys):
        SLICE_STATS["outside"] += 1
    # the polygon CONTAINING the centerline point -- taking the largest would silently
    # grab a neighbouring branch that the same plane happens to cut
    hit = [pl for pl in polys if pl.contains(pt)]
    if not hit:
        hit = [min(polys, key=lambda pl: pl.distance(pt))]
    return float(hit[0].area)


def perpendicular_areas(mesh_mm, pts, tans, refine=True, tilt_deg=6.0, n_tilt=4,
                        r_hint=None):
    """TRUE cross-sectional area at each centerline point (mm^2; NaN where no polygon).

    refine: the truly perpendicular section is the MINIMUM-area one, so search small
    tangent perturbations and keep the smallest.

    MEASURED, and smaller than expected. Throat error with -> without refinement:
    circular lesion +7.74% -> +8.07%, eccentric +3.27% -> +3.69%. So ~0.4 percentage
    points at the throat (~0.002 FFR) for 17x the slicing work. The hypothesis that
    tangent tilt dominated the residual was wrong: the remaining ~3.3% is voxel
    resolution (0.15 mm voxels against a 0.64 mm throat is only ~4 voxels) plus
    centerline smoothing. Default on because the throat is what FFR is most sensitive
    to; --no-refine is a fair trade when iterating.
    """
    areas = np.full(len(pts), np.nan)
    for i, (p, t) in enumerate(zip(pts, tans)):
        rh = None if r_hint is None else float(r_hint[i])
        try:
            best = _slice_area(mesh_mm, p, t, rh)
            if refine and np.isfinite(best):
                a = np.array([0.0, 0.0, 1.0])
                if abs(np.dot(a, t)) > 0.9:
                    a = np.array([1.0, 0.0, 0.0])
                e1 = np.cross(t, a)
                e1 /= np.linalg.norm(e1)
                e2 = np.cross(t, e1)
                for ang in np.linspace(-tilt_deg, tilt_deg, n_tilt * 2 + 1):
                    if abs(ang) < 1e-9:
                        continue
                    rad = np.deg2rad(ang)
                    for e in (e1, e2):
                        tt = t * np.cos(rad) + e * np.sin(rad)
                        tt /= np.linalg.norm(tt)
                        A = _slice_area(mesh_mm, p, tt, rh)
                        if np.isfinite(A) and A < best:
                            best = A
            areas[i] = best
        except Exception as e:
            SLICE_STATS["err"] += 1
            SLICE_ERRS[f"{type(e).__name__}: {str(e)[:70]}"] = \
                SLICE_ERRS.get(f"{type(e).__name__}: {str(e)[:70]}", 0) + 1
            continue
    return areas


# ---------------------------------------------------------------- healthy reference
def robust_taper_log(s, r, iters=6, band=0.02, pct=85.0):
    """Healthy reference as an EXPONENTIAL taper: fit log(r) against s, upper envelope.

    A straight line cannot follow a real coronary. Sub-resolution side branches go
    undetected, so an extracted "branch" often spans several true generations and tapers
    1.3 -> 0.1 mm over 79 mm. A linear reference then reads the natural distal taper as
    disease: on 0250_H_CORO_CAD that produced fake lesions of 76-94% DR dropping 50-84
    mmHg, and FFR values down to 0.061.

    Coronary calibre falls roughly exponentially with distance, so log-linear is both the
    better fit and still monotone. The slope is constrained <= 0 for the same reason as
    the linear version: a reference lumen does not widen distally.
    """
    m = np.isfinite(r) & (r > 0)
    if m.sum() < 3:
        return lambda x: np.full_like(np.asarray(x, float),
                                      float(np.nanmean(r)) if m.any() else 0.0)
    y = np.log(r[m])
    ss = s[m]
    coef = np.polyfit(ss, y, 1)
    for _ in range(iters):
        keep = y >= np.polyval(coef, ss) - band
        if keep.sum() < 3:
            break
        new = np.polyfit(ss[keep], y[keep], 1)
        if np.allclose(new, coef, rtol=1e-6):
            coef = new
            break
        coef = new
    if coef[0] > 0:                                  # must not widen distally
        coef = np.array([0.0, float(np.percentile(y, pct))])
    return lambda x: np.exp(np.polyval(coef, np.asarray(x, float)))


def refill(s, r_eff, ref, ok):
    """Fill unmeasurable sections with the reference SHAPE, anchored to the measured lumen.

    `np.where(ok, r_eff, ref)` -- taking the reference's ABSOLUTE value -- puts a step
    wherever the reference does not pass through the neighbouring measurement, and
    network.py builds the well-balanced taper source from np.gradient(r_prof), so a step
    becomes an enormous spurious dr/dx.

    Measured on generated_tree_5/LCx, whose lumen genuinely widens distally
    (2.711 -> 3.033 mm). robust_taper_log's "must not widen" guard at coef[0] > 0 then
    replaces the fit with a FLAT constant at the 85th percentile (2.975 mm), and the 7
    unmeasurable inlet nodes were refilled at that constant while the adjacent measured
    lumen was 2.710 -- a 0.26 mm step over one cell. Result: |dr/dx| 0.474 against the
    true profile's 0.0085, 56x, and FFR 0.8479 against a true 0.9985. Worse, the error was
    not even stable: it spanned 0.34 to 1.35 depending only on how dr/dx was estimated
    (PLAN.md Step 2 sweep).

    Fix: scale the reference by a factor interpolated from the measured nodes, so the
    refilled profile passes through the measurements and is continuous by construction,
    while keeping the reference's shape across junction gaps (which are wider, not
    stenotic -- the original intent). Outside the measured span the scale is edge-held, so
    the inlet is anchored to the first real section.
    """
    r = np.asarray(r_eff, float)
    ref = np.asarray(ref, float)
    ok = np.asarray(ok, bool)
    if not ok.any():
        return ref.copy()
    out = r.copy()
    idx = np.flatnonzero(ok)
    safe = np.maximum(ref, 1e-9)
    scale = np.interp(s, s[idx], r[idx] / safe[idx])
    out[~ok] = (safe * scale)[~ok]
    return out


def robust_taper(s, r, iters=6, band=0.02, nonincreasing=True, pct=85.0):
    """Fit the healthy reference radius as a line through the UPPER envelope of r(s).

    Replaces geometry.py's linear end-to-end interpolation, which is biased whenever a
    lesion sits near a vessel end (it then anchors the reference to diseased wall).
    Disease only ever *reduces* radius, so the healthy calibre is the upper envelope:
    fit, discard points more than `band` below the fit, refit.

    nonincreasing: a *reference* coronary lumen does not widen distally. Without this
    constraint a lesion sitting immediately after a bifurcation -- where junction
    trimming has removed any healthy proximal wall -- gets read as "naturally narrow
    proximally". Measured on the RCA subtree of tree_44: the unconstrained fit returned a
    reference rising 1.09 -> 2.50 mm, above the largest measured radius, and reported the
    53% lesion as 38.6%. When the fitted slope comes out positive the reference is
    therefore replaced by a constant at the `pct`-th percentile of the measured radii.
    """
    m = np.isfinite(r)
    if m.sum() < 3:
        return np.array([0.0, float(np.nanmean(r)) if m.any() else 0.0])
    coef = np.polyfit(s[m], r[m], 1)
    for _ in range(iters):
        fit = np.polyval(coef, s)
        keep = m & (r >= fit - band * np.maximum(fit, 1e-9))
        if keep.sum() < 3:
            break
        new = np.polyfit(s[keep], r[keep], 1)
        if np.allclose(new, coef, rtol=1e-6):
            coef = new
            break
        coef = new

    if nonincreasing and coef[0] > 0:
        coef = np.array([0.0, float(np.percentile(r[m], pct))])
    # an upper envelope should never sit above the data it envelopes
    rmax = float(np.nanmax(r[m]))
    ends = np.polyval(coef, [s.min(), s.max()])
    if ends.max() > rmax * 1.02:
        coef = np.array([0.0, float(np.percentile(r[m], pct))])
    return coef


def murray_check(out_vessels, exponent=2.5, tol=0.15):
    """Flag children whose proximal reference disagrees with Murray's law.

    r_parent^k = sum(r_child^k) couples the references across a bifurcation, so the
    parent -- usually longer and with more healthy wall -- constrains a child whose own
    reference is lesion-contaminated near the junction. Reported rather than applied:
    enforcing it needs a trustworthy anchor per child, and picking one is exactly the
    ambiguity at issue. Diagnostic for now; see PLAN.md Step 2.
    """
    by_name = {v["name"]: v for v in out_vessels}
    kids = {}
    for v in out_vessels:
        if v["parent"] is not None:
            kids.setdefault(v["parent"], []).append(v["name"])
    rows = []
    for p, ch in kids.items():
        if p not in by_name or len(ch) < 2:
            continue
        rp = by_name[p]["_ref_r1_cm"]
        w = {c: by_name[c]["_ref_r1_cm"] ** exponent for c in ch}
        tot = sum(w.values())
        for c in ch:
            pred = rp * (w[c] / tot) ** (1.0 / exponent)
            got = by_name[c]["_ref_r0_cm"]
            if abs(got / max(pred, 1e-12) - 1) > tol:
                rows.append((c, got * 10, pred * 10))
    if rows:
        print(f"\n  Murray's-law check (k={exponent}): reference disagrees on "
              f"{len(rows)} child branch(es)")
        for c, got, pred in rows:
            print(f"    {c:14s} fitted r_prox {got:.3f} mm vs Murray {pred:.3f} mm "
                  f"({(got / pred - 1) * 100:+.0f}%)")


# ---------------------------------------------------------------- scoring (single vessel)
def score(s_mm, r_eff_mm, r_edt_mm, truth_path):
    truth = json.load(open(truth_path))
    v = truth["vessels"][0]
    s_true = np.asarray(v["s_cm"]) * 10.0
    r_true = np.asarray(v["r_cm"]) * 10.0

    out = []
    for flip in (False, True):
        ss = (s_mm[::-1][0] - s_mm[::-1] if flip else s_mm)
        ss = ss - ss.min()
        m = np.isfinite(r_eff_mm) & (ss >= 1.0) & (ss <= s_true.max() - 1.0)
        if m.sum() < 5:
            continue
        rt = np.interp(ss[m], s_true, r_true)
        rr = (r_eff_mm[::-1] if flip else r_eff_mm)[m]
        re = (r_edt_mm[::-1] if flip else r_edt_mm)[m]
        out.append((np.abs(rr - rt).mean(), flip, ss[m], rt, rr, re))
    if not out:
        print("  (not enough overlap to score)")
        return
    err, flip, ss, rt, rr, re = min(out, key=lambda o: o[0])

    print(f"\nscoring against ground truth "
          f"({'reversed' if flip else 'forward'} alignment, {len(ss)} points)")
    print(f"  true r      : {rt.min():.3f} .. {rt.max():.3f} mm  (throat {rt.min():.3f})")
    print(f"  slice r_eff : {rr.min():.3f} .. {rr.max():.3f} mm  (throat {rr.min():.3f})")
    print(f"  MISR/EDT r  : {re.min():.3f} .. {re.max():.3f} mm  (throat {re.min():.3f})")
    print(f"  mean |dr| slicing {np.abs(rr - rt).mean():.4f} mm "
          f"({np.abs(rr / rt - 1).mean() * 100:.2f}%)   "
          f"EDT {np.abs(re - rt).mean():.4f} mm ({np.abs(re / rt - 1).mean() * 100:.2f}%)")
    k = int(np.argmin(rt))
    print(f"  AT THE THROAT: true {rt[k]:.4f}  slicing {rr[k]:.4f} "
          f"({(rr[k] / rt[k] - 1) * 100:+.2f}%)  EDT {re[k]:.4f} "
          f"({(re[k] / rt[k] - 1) * 100:+.2f}%)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stl")
    ap.add_argument("--units", choices=["mm", "cm", "m"], required=True,
                    help="STL carries no units; you must state them")
    ap.add_argument("--pitch-mm", type=float, default=0.12)
    ap.add_argument("--step-mm", type=float, default=0.25)
    ap.add_argument("--spur-mm", type=float, default=0.0,
                    help="prune skeleton spurs shorter than this. DEFAULT 0 (off): on real "
                         "VMR geometry a 1.5 mm threshold removed genuine side branches and "
                         "collapsed a whole tree into one 201 mm path. Short spurs are "
                         "handled downstream instead -- they become branches, fail the "
                         "length check, and get dropped with their children re-parented")
    ap.add_argument("--spur-r-mult", type=float, default=1.0,
                    help="prune a terminal spur shorter than this multiple of its OWN "
                         "median radius -- an aspect-ratio test, since a tube must be "
                         "longer than it is wide. Removes voxel-skeleton stubs (0.17 mm "
                         "inside a 2.1 mm trunk, ratio 0.08) while keeping genuine thin "
                         "branches (1.2 mm at 0.4 mm, ratio 3). Must NOT key on the "
                         "attachment radius: that pruned real coronaries off 0250's 8 mm "
                         "aortic stub. 0 disables, restoring absolute-only behaviour")
    ap.add_argument("--min-radius-mm", type=float, default=0.20,
                    help="sections thinner than this are treated as unresolved (refilled "
                         "from the reference), not as lesions. Set by MESH resolution: a "
                         "VMR surface has ~0.5 mm triangle edges, so a sub-0.2 mm radius "
                         "is not a measurement. Clinically cheap -- 0.2 mm against a "
                         "1.3 mm reference is already DR 85%%, far past the 0.80 threshold")
    ap.add_argument("--min-vessel-mm", type=float, default=2.0,
                    help="drop vessels shorter than this (children re-parented). It DOES "
                         "reduce solver cost -- dt follows the smallest cell anywhere, and "
                         "svCoronaryNormal's 2.09 mm stub held dt at 15.4 us against 21.0 "
                         "without it, worth 1.4x. But raising the default to 6.0 was TRIED "
                         "AND REVERTED: dropping those stubs re-roots their children and "
                         "took the healthy model from FFR 0.810-1.003 with 0/15 vessels "
                         "below the 0.80 threshold to 0.755-0.965 with 4/13 below it. "
                         "Speed is not worth four false positives on the one real case "
                         "with a known answer")
    ap.add_argument("--max-lumen-mm", type=float, default=0.0,
                    help="drop vessels whose reference radius exceeds this, re-rooting "
                         "their children (0 = off). Use ~3.0 on VMR models to strip the "
                         "aortic root stub, which the solver would otherwise calibrate "
                         "as a coronary")
    ap.add_argument("--min-lumen-mm", type=float, default=0.75,
                    help="truncate a vessel where its reference radius falls below this "
                         "(0.75 mm radius = 1.5 mm diameter). Beyond it the lumen is "
                         "microvasculature, already represented by the RCR outlet")
    ap.add_argument("--linear-reference", action="store_true",
                    help="straight-line healthy reference instead of the exponential one "
                         "(linear cannot follow a branch spanning several generations)")
    ap.add_argument("--min-branch-mm", type=float, default=1.0,
                    help="contract junction-cluster stubs shorter than this")
    ap.add_argument("--junction-margin", type=float, default=1.3,
                    help="exclude slices within this many local radii of a junction")
    ap.add_argument("--smooth-mm", type=float, default=0.6,
                    help="Savitzky-Golay window for the emitted radius profile. Required: "
                         "the solver differentiates this profile. Larger erases short "
                         "lesions, smaller leaves spurious taper gradients")
    ap.add_argument("--root-xyz", type=float, nargs=3,
                    help="ostium location in input units (default: widest free end)")
    ap.add_argument("--truth", help="…_truth.json, to score a single-vessel case")
    ap.add_argument("--out", help="write solver-ready tree JSON here")
    ap.add_argument("--no-strict", action="store_true")
    ap.add_argument("--refine", action="store_true", default=True,
                    help="search tangent tilts for the minimum-area (truly perpendicular) "
                         "section. ON by default")
    ap.add_argument("--no-refine", dest="refine", action="store_false",
                    help="skip the tangent search: 17x fewer sections, ~3x faster "
                         "end-to-end. Turning this on by DEFAULT was tried and reverted "
                         "-- the throat moved only ~1 percentage point, but round-trip "
                         "FFR on examples_tree_1/LAD went 0.3430 -> 0.4685, so the cost "
                         "is not the ~0.002 the docstring claimed. Use it while "
                         "iterating, not for a result you intend to believe")
    a = ap.parse_args()

    import trimesh
    mesh = trimesh.load(a.stl, process=True, force="mesh")
    print(f"loaded {a.stl}: {len(mesh.vertices)} verts, {len(mesh.faces)} faces\n")
    to_mm = preflight(mesh, a.units, strict=not a.no_strict)

    # One tree per connected body. A segmented coronary STL normally has LAD/LCx/RCA as
    # separate components, and each needs its own ostium and its own root name.
    bodies = mesh.split(only_watertight=False) if mesh.body_count > 1 else [mesh]
    bodies = sorted(bodies, key=lambda b: -b.volume)
    all_vessels, r_edt_last, tree_last = [], None, None
    for bi, body in enumerate(bodies):
        prefix = "root" if len(bodies) == 1 else f"t{bi}"
        if len(bodies) > 1:
            print(f"\n=== body {bi + 1}/{len(bodies)}  "
                  f"({len(body.faces)} faces, volume {body.volume:.1f}) -> '{prefix}' ===")
        vs, r_edt_last, tree_last = extract_body(body, to_mm, a, prefix)
        all_vessels += vs

    out_vessels = all_vessels

    if len(out_vessels) > 1:
        murray_check(out_vessels)

    if a.truth and len(out_vessels) == 1:
        v = out_vessels[0]
        s = np.linspace(0, v["length_cm"] * 10, len(v["radius_profile_cm"]))
        score(s, np.asarray(v["radius_profile_cm"]) * 10,
              np.interp(s, np.linspace(0, s[-1], len(r_edt_last[tree_last[0]["path"]])),
                        r_edt_last[tree_last[0]["path"]]), a.truth)

    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        # Record the invocation INSIDE the output. Extraction has ~15 knobs and the
        # result depends on them strongly: the 0069 real-anatomy comparison that produced
        # PLAN.md's 0.0513 could not be reproduced later because the flags were never
        # written down, and re-running with defaults gave 13 aorta-scale vessels instead
        # of 2 coronary ones. A provenance block costs nothing and makes any extracted
        # tree self-describing. Keys are "_"-prefixed, so load_tree ignores them.
        meta = {"_source_stl": os.path.abspath(a.stl),
                "_units": a.units,
                "_args": {k: v for k, v in sorted(vars(a).items())
                          if k not in ("out", "stl") and v is not None},
                "_generated": datetime.datetime.now().isoformat(timespec="seconds")}
        with open(a.out, "w") as f:
            json.dump({**meta, "vessels": out_vessels}, f, indent=1)
        print(f"\nwrote {a.out}  ({len(out_vessels)} vessels, "
              f"{sum(1 for v in out_vessels if v['parent'] is None)} root(s))")
        from coronary1d.geometry import validate_tree
        validate_tree(out_vessels, source=a.out)
        print("  validate_tree: OK (solver can load it)")


def extract_body(mesh, to_mm, a, prefix):
    print("\nskeleton:")
    G, pts_mm, r_edt = skeleton_graph(mesh, to_mm, a.pitch_mm, a.max_lumen_mm)
    G = prune_spurs(G, pts_mm, a.spur_mm, r_edt=r_edt, r_mult=a.spur_r_mult)
    deg = dict(G.degree())
    branches, special, node_of = decompose(G, pts_mm, a.min_branch_mm)
    print(f"  {len(branches)} branch path(s)")

    hint = np.array(a.root_xyz) * to_mm if a.root_xyz else None
    # one tree per disconnected skeleton component, each with its own ostium
    import networkx as nx
    comp_of = {}
    for ci, c in enumerate(nx.connected_components(G)):
        for n in c:
            comp_of[n] = ci
    groups = {}
    for b in branches:
        groups.setdefault(comp_of.get(b[0], 0), []).append(b)
    tree = []
    for ci, bl in sorted(groups.items()):
        pfx = prefix if len(groups) == 1 else f"{prefix}{ci}"
        tree += build_tree(bl, node_of, deg, pts_mm, r_edt, hint, prefix=pfx)

    mesh_mm = mesh.copy()
    mesh_mm.apply_scale(to_mm)

    print(f"\nper-branch extraction (perpendicular slicing"
          f"{', tangent refinement ON' if a.refine else ''}):")
    out_vessels, dropped, truncated = [], {}, set()
    for t in tree:
        # a vessel truncated at the calibre limit is a terminal: everything beyond it is
        # microvasculature, which the RCR outlet already represents
        if t["parent"] in truncated or dropped.get(t["parent"]) == "_TRUNC_":
            dropped[t["name"]] = "_TRUNC_"
            continue
        p = smooth_polyline(pts_mm[t["path"]], win=9)
        pr, s_mm = resample(p, a.step_mm)
        # a dropped vessel must not orphan its children: re-attach them to its parent
        #
        # Worth dropping on its own merits -- a sub-2 mm "vessel" is a junction artifact
        # rather than anatomy.
        #
        # It is NOT, however, the solver-cost fix I first assumed. Removing a 1.25 mm
        # vessel left dt unchanged at 2.8 us / 323,000 steps per cycle. Measured cause:
        # the limiting cell comes from the SEGMENTS geometry.py cuts at each lesion, not
        # from short vessels. With margin = min(3*dx, 0.25*L), a 3.33 mm vessel yields a
        # 0.83 mm segment, and min_cells=6 then forces dxn = 0.139 mm -- compounded by
        # thin vessels carrying a higher wave speed (~28 m/s at r = 0.24 mm against 13.7
        # at 1 mm). Fixing cost means addressing min_cells on short segments, or not
        # emitting lumped lesions in vessels too short to host one.
        if s_mm[-1] < max(2 * a.step_mm, a.min_vessel_mm):
            print(f"  {t['name']:14s} too short ({s_mm[-1]:.2f} mm), dropped")
            dropped[t["name"]] = dropped.get(t["parent"], t["parent"])
            continue

        win = valid_window(t["path"], pts_mm, r_edt, deg, s_mm,
                           margin=a.junction_margin)
        tans_ = tangents(pr)
        areas = np.full(len(pr), np.nan)
        # EDT radius along the resampled path sizes the local neighbourhood each section
        # is cut from, so slicing cost does not scale with mesh size.
        rb = r_edt[t["path"]]
        rh = np.interp(np.linspace(0.0, 1.0, len(pr)),
                       np.linspace(0.0, 1.0, len(rb)), rb)
        areas[win] = perpendicular_areas(mesh_mm, pr[win], tans_[win],
                                         refine=a.refine, r_hint=rh[win])
        r_eff = np.sqrt(areas / np.pi)
        # Reject degenerate sections. A plane grazing a distal cap returns a sliver
        # polygon; on real VMR geometry this produced r_eff = 0.000 mm and maxDR 100%,
        # which would put 1/r^4 ~ 1e16 into the solver. 0.05 mm is below any imaging
        # resolution, so anything under it is an artifact, not a lesion -- and marking it
        # unmeasured means it gets refilled from the reference rather than poisoning the fit.
        r_eff[~(r_eff > a.min_radius_mm)] = np.nan
        ok = np.isfinite(r_eff)
        if ok.sum() < 3:
            print(f"  {t['name']:14s} no usable sections, dropped")
            dropped[t["name"]] = dropped.get(t["parent"], t["parent"])
            continue

        # reference fitted on measurable samples only, then extrapolated over the whole
        # vessel; the junction region is not stenotic, merely unmeasurable, so refill it
        # at reference calibre rather than dropping it and losing vessel length
        if a.linear_reference:
            ref = np.polyval(robust_taper(s_mm[ok], r_eff[ok]), s_mm)
        else:
            ref = robust_taper_log(s_mm[ok], r_eff[ok])(s_mm)
        r_full = refill(s_mm, r_eff, ref, ok)

        # Truncate where the vessel drops below clinically meaningful calibre.
        #
        # Not an optimisation -- a correctness fix. Sub-resolution side branches go
        # undetected, so an extracted path runs on through several true generations and
        # tapers to a point. No reference fit can separate that from a long diffuse
        # stenosis, and on 0250_H_CORO_CAD it manufactured 76-94% "lesions" dropping
        # 50-84 mmHg and FFR down to 0.061. Clinical FFR is only interpreted in vessels
        # of about 2 mm diameter and above (Guo et al. report vessel-specific CT-FFR
        # "at distal vessel with 2 mm diameter"), so the sub-millimetre tail should not
        # be modelled at all -- it belongs to the microvasculature the RCR represents.
        # Key on the MEASURED radius, and only where it stays sub-calibre to the end.
        # Keying on the reference missed the worst case (a vessel whose fitted reference
        # ended at 0.817 mm while the lumen had tapered to 0.050). Requiring it to remain
        # below threshold is what separates "tapers away into microvasculature" from "focal
        # lesion that then recovers" -- a severe focal stenosis dips below calibre and
        # comes back, and must NOT truncate the vessel.
        # Drop over-calibre vessels: VMR coronary models include an aortic root stub,
        # and the solver would calibrate it as a coronary. Children become roots, which
        # is anatomically right -- they are the ostia. Aorta runs 7-9 mm radius against
        # 0.8-1.3 mm for the coronaries, so calibre separates them cleanly.
        # Aortic contamination: the voxel mask keeps the aorta out of the SKELETON, but
        # slicing uses the original mesh, so a centerline running alongside the masked
        # aorta still measures its lumen. On 0069 that gave a branch spanning
        # 0.40-5.00 mm, a fitted reference of 4.70 mm, a fake 91% lesion dropping 626
        # mmHg, and FFR -6.4 with reversed flow. Any vessel whose measured calibre
        # exceeds the mask threshold by half is contaminated rather than anatomical.
        if a.max_lumen_mm and float(np.nanmax(r_full)) > 1.5 * a.max_lumen_mm:
            print(f"  {t['name']:14s} aortic contamination (max measured "
                  f"{float(np.nanmax(r_full)):.2f} mm > 1.5x{a.max_lumen_mm}), dropped")
            dropped[t["name"]] = None
            continue

        if a.max_lumen_mm and float(np.median(ref)) > a.max_lumen_mm:
            print(f"  {t['name']:14s} over-calibre (median ref "
                  f"{float(np.median(ref)):.2f} mm) -- aorta, dropped; children re-rooted")
            dropped[t["name"]] = None
            continue

        above = np.where(r_full >= a.min_lumen_mm)[0]
        cut = (int(above[-1]) + 1) if len(above) and above[-1] + 1 < len(r_full) else None
        if not len(above):
            cut = 0
        if cut is not None and cut >= 4:
            s_mm, r_full, ref, ok = s_mm[:cut], r_full[:cut], ref[:cut], ok[:cut]
            truncated.add(t["name"])
        elif cut is not None:
            print(f"  {t['name']:14s} below {a.min_lumen_mm} mm lumen from the start, dropped")
            dropped[t["name"]] = dropped.get(t["parent"], t["parent"])
            continue

        # MUST smooth before emitting, but with a filter that preserves the throat.
        #
        # Why smoothing is required: network.py builds the well-balanced taper source
        # term from np.gradient(r_prof), so measurement noise on a finely sampled profile
        # becomes a spurious radius gradient. +-3.6% scatter at 0.25 mm spacing gives
        # dr/dx ~ 0.2 against a true taper of ~0.019 -- ten times too large, and
        # oscillating in sign. Measured: a healthy branch whose Poiseuille resistance was
        # actually 8.8% LOWER than ground truth solved to FFR 0.797 vs a true 0.975, with
        # total epicardial loss of only 0.18 mmHg. Smoothing moved it to 0.9758 vs 0.9746.
        #
        # Why NOT a moving average: these lesions are short. The generator draws
        # sigma = 6-10% of vessel length, so ~1.0-1.7 mm here, i.e. FWHM ~3 mm. A 2.25 mm
        # boxcar erased it -- throat radius 1.037 -> 1.617 mm, DR 50.7% -> 23.2%, lesion
        # dP 14.5 -> 0.8 mmHg. Savitzky-Golay fits a local quadratic instead and keeps the
        # dip while still killing the gradient noise.
        #
        # The window is a genuine resolution trade-off, not a tuned constant: noise in
        # dr/dx falls roughly as w^1.5, so ~5 samples buys the needed 10x, while a
        # ~12-sample lesion survives a 5-sample quadratic window.
        from scipy.signal import savgol_filter
        w = max(int(round(a.smooth_mm / a.step_mm)) | 1, 5)   # odd, >= 5
        if len(r_full) > w:
            r_full = savgol_filter(r_full, w, polyorder=2, mode="nearest")
            # Savitzky-Golay fits a local quadratic, so it UNDERSHOOTS at a sharp
            # transition. On real geometry that produced r = 0.018 mm from inputs no
            # smaller than 0.05, i.e. maxDR 97.8%, which would hand the solver
            # 1/r^4 ~ 1e13. Floor at the same validity threshold used above.
            r_full = np.maximum(r_full, a.min_radius_mm)
        dr = 1.0 - r_full / np.maximum(ref, 1e-9)
        edt_b = r_edt[t["path"]]
        print(f"  {t['name']:14s} L={s_mm[-1]:6.2f}mm  measured {ok.sum():3d}/{len(ok):3d}"
              f"  r {r_full.min():.3f}..{r_full.max():.3f}mm"
              f"  ref {ref[0]:.3f}->{ref[-1]:.3f}  maxDR {dr.max() * 100:4.1f}%"
              f"  (MISR r_min {edt_b.min():.3f})")
        out_vessels.append({
            "name": t["name"],
            "parent": dropped.get(t["parent"], t["parent"]),
            "length_cm": float(s_mm[-1] / 10.0),
            "radius_profile_cm": (r_full / 10.0).tolist(),
            "reference_radius_profile_cm": (ref / 10.0).tolist(),
            # kept so extracted FFR can be compared against a 3D reference field at the
            # same physical locations (PLAN.md Step 3); ignored by the solver
            "_centerline_mm": pr[:len(r_full)].tolist(),
            "_ref_r0_cm": float(ref[0] / 10.0),
            "_ref_r1_cm": float(ref[-1] / 10.0),
            "_max_dr": float(dr.max()),
        })

    s = SLICE_STATS
    tot = sum(s.values())
    if tot:
        print(f"  slice outcomes: ok {s['ok']}  no-intersection {s['none']}  "
              f"empty-polygon {s['nopoly']}  exception {s['err']}  "
              f"(centerline outside lumen on {s['outside']} of the ok ones)")
        for msg, n in sorted(SLICE_ERRS.items(), key=lambda kv: -kv[1])[:4]:
            print(f"      {n:5d} x  {msg}")
        for k in s:
            s[k] = 0
        SLICE_ERRS.clear()
    return out_vessels, r_edt, tree


if __name__ == "__main__":
    main()
