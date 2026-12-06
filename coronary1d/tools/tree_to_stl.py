"""Synthesise a surface mesh (STL) from a tree JSON -- the ground truth for Step 2.

WHY THIS EXISTS
There is no STL in this project, so the geometry pipeline has nothing to consume. Real
anatomy from vascularmodel.org is Step 3; for *building* the extractor we want something
better than real anatomy: a surface whose true radius profile we already know exactly.
Then "did extraction work" is a measurable number, not an opinion.

METHOD: voxelise + marching cubes, deliberately -- not CSG boolean union.
  - no boolean backend needed, and unions of tubes at bifurcations are exactly where
    CSG produces non-manifold garbage
  - marching cubes yields a single watertight manifold surface
  - it is also how real STLs are actually made (from segmented voxel masks), so the
    output carries realistic staircase/smoothing artefacts rather than exact tubes

Default 0.15 mm voxels are finer than clinical CT (~0.3-0.5 mm), so the discretisation
is not the dominant error -- but it is present, which is the point.

    python tools/tree_to_stl.py examples/tree_44.json --out stl/tree_44.stl
    python tools/tree_to_stl.py --single --out stl/single.stl   # one tapered vessel + lesion
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def layout(items, root_sep_m=0.0):
    """Assign each vessel a straight 3D centerline. Returns {name: (p0, p1, direction)}.

    Children deviate from the parent direction by +-35 deg, with the branching plane
    rotated per generation so branches do not overlap in space.

    root_sep_m > 0 places the roots that far apart instead of all at the origin, so each
    root's subtree becomes a SEPARATE connected body in the mesh. That is what a real
    coronary STL looks like (LAD/LCx/RCA segmented as distinct components), and with all
    roots at one point they instead fuse into a single blob with a spurious N-way
    junction. 3D placement does not affect the hemodynamics -- the tree JSON carries only
    lengths and radii -- so this changes the mesh topology and nothing else.
    """
    by_name = {it["name"]: it for it in items}
    kids = {n: [] for n in by_name}
    roots = []
    for it in items:
        p = it.get("parent")
        (kids[p].append(it["name"]) if p is not None else roots.append(it["name"]))

    geom = {}
    for i, r in enumerate(roots):
        ang = 2 * np.pi * i / max(len(roots), 1)
        radial = np.array([np.cos(ang), np.sin(ang), 0.0])
        d = unit(radial * 0.55 + np.array([0.0, 0.0, 1.0]))
        geom[r] = (radial * root_sep_m, d, 0)

    order = list(roots)
    while order:
        name = order.pop(0)
        p0, d, gen = geom[name]
        L = by_name[name]["length_cm"] * 1e-2
        p1 = p0 + d * L
        geom[name] = (p0, p1, d)
        ch = kids[name]
        for j, c in enumerate(ch):
            theta = np.deg2rad(35.0) * (1 if j % 2 == 0 else -1)
            # rotation axis alternates with generation
            axis = unit(np.cross(d, [0, 1, 0] if gen % 2 == 0 else [1, 0, 0]))
            if np.linalg.norm(axis) < 1e-9:
                axis = unit(np.cross(d, [0, 0, 1]))
            K = np.array([[0, -axis[2], axis[1]],
                          [axis[2], 0, -axis[0]],
                          [-axis[1], axis[0], 0]])
            R = np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)
            geom[c] = (p1, unit(R @ d), gen + 1)
            order.append(c)
    return {k: (v[0], v[1], v[2]) for k, v in geom.items()}


def radius_profile(it):
    L = it["length_cm"] * 1e-2
    if "radius_profile_cm" in it:
        r = np.asarray(it["radius_profile_cm"], float) * 1e-2
        s = np.linspace(0.0, L, len(r))
    else:
        from coronary1d.geometry import _synthetic_profile
        ra = it["r0_cm"] * 1e-2
        rb = it.get("r_end_cm", it["r0_cm"]) * 1e-2
        s, r = _synthetic_profile(it, L, ra, rb, n=400)
    return s, r


def frame(d):
    """Orthonormal frame with d as the axis."""
    a = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(a, d)) > 0.9:
        a = np.array([1.0, 0.0, 0.0])
    n = unit(np.cross(d, a))
    b = unit(np.cross(d, n))
    return n, b


def voxelise(items, geom, voxel, eccentricity=1.0):
    """Rasterise all vessels into one boolean occupancy grid.

    eccentricity > 1 makes the lumen ELLIPTICAL where it is narrowed, with the semi-axes
    chosen so a*b = r^2 -- area, and therefore the true r_eff = sqrt(ab) = r, is
    preserved. That isolates shape from calibre: MISR then reads the *minor* axis and
    under-reports, while a perpendicular slice still recovers the right area. Real
    atherosclerotic lesions are characteristically eccentric, so this is the case that
    decides whether slicing is worth its tilt error.
    """
    # bounding box from an initial pass
    allpts, allr = [], []
    for it in items:
        p0, p1, _ = geom[it["name"]]
        s, r = radius_profile(it)
        allpts.append(p0)
        allpts.append(p1)
        allr.append(r.max())
    pad = max(allr) + 4 * voxel
    lo = np.min(np.vstack(allpts), axis=0) - pad
    hi = np.max(np.vstack(allpts), axis=0) + pad
    dims = np.ceil((hi - lo) / voxel).astype(int) + 1
    total = int(np.prod(dims))
    print(f"  grid {dims} = {total / 1e6:.1f}M voxels at {voxel * 1e3:.2f} mm")
    if total > 400e6:
        raise SystemExit("grid too large; increase --voxel-mm")

    mask = np.zeros(dims, dtype=bool)
    for it in items:
        p0, p1, _ = geom[it["name"]]
        s, r = radius_profile(it)
        L = np.linalg.norm(p1 - p0)
        d = unit(p1 - p0)
        n_ax, b_ax = frame(d)

        # local aspect ratio: 1 where healthy, `eccentricity` at the deepest narrowing
        r_ref = r[0] + (r[-1] - r[0]) * s / s[-1]
        deficit = np.clip(1.0 - r / np.where(r_ref > 0, r_ref, 1.0), 0.0, 1.0)
        dmax = deficit.max()
        w = deficit / dmax if dmax > 1e-6 else np.zeros_like(deficit)
        aspect = 1.0 + (eccentricity - 1.0) * w
        a_semi = r * np.sqrt(aspect)          # a*b = r^2  ->  area preserved
        b_semi = r / np.sqrt(aspect)

        # work inside this vessel's own bounding box
        rmax = float(a_semi.max())
        c0 = np.minimum(p0, p1) - rmax - 2 * voxel
        c1 = np.maximum(p0, p1) + rmax + 2 * voxel
        i0 = np.maximum(np.floor((c0 - lo) / voxel).astype(int), 0)
        i1 = np.minimum(np.ceil((c1 - lo) / voxel).astype(int), dims - 1)
        gx = np.arange(i0[0], i1[0] + 1) * voxel + lo[0]
        gy = np.arange(i0[1], i1[1] + 1) * voxel + lo[1]
        gz = np.arange(i0[2], i1[2] + 1) * voxel + lo[2]
        X, Y, Z = np.meshgrid(gx, gy, gz, indexing="ij")
        rel = np.stack([X - p0[0], Y - p0[1], Z - p0[2]], axis=-1)

        t_coord = rel @ d
        u = rel @ n_ax
        v = rel @ b_ax
        inside_axial = (t_coord >= 0) & (t_coord <= L)
        tc = np.clip(t_coord, 0, L)
        aa = np.interp(tc, s, a_semi)
        bb = np.interp(tc, s, b_semi)
        ell = (u / aa) ** 2 + (v / bb) ** 2 <= 1.0

        # round the two ends so the surface closes without a sharp rim
        d0 = np.linalg.norm(rel, axis=-1)
        d1 = np.linalg.norm(rel - d[None, None, None, :] * L, axis=-1)
        caps = (d0 <= r[0]) | (d1 <= r[-1])

        sub = mask[i0[0]:i1[0] + 1, i0[1]:i1[1] + 1, i0[2]:i1[2] + 1]
        np.logical_or(sub, (ell & inside_axial) | caps, out=sub)

    print(f"  filled {mask.sum() / 1e6:.2f}M voxels "
          f"({mask.sum() / total * 100:.2f}% of the box)")
    if eccentricity != 1.0:
        print(f"  lesion eccentricity {eccentricity:.2f}:1 (area-preserving)")
    return mask, lo


def to_surface(mask, lo, voxel, units_mm):
    from skimage import measure
    import trimesh

    # pad so marching cubes closes the caps instead of clipping at the array edge
    m = np.pad(mask, 1, mode="constant", constant_values=False)
    verts, faces, _, _ = measure.marching_cubes(m.astype(np.float32), level=0.5)
    verts = (verts - 1.0) * voxel + lo          # -> metres
    scale = 1e3 if units_mm else 1e2            # metres -> mm or cm
    mesh = trimesh.Trimesh(vertices=verts * scale, faces=faces, process=True)
    mesh.remove_duplicate_faces() if hasattr(mesh, "remove_duplicate_faces") else None
    mesh.fix_normals()
    return mesh


def single_vessel_items():
    """One tapered vessel with a 60% cosine lesion mid-shaft. Known profile, no branches."""
    return [dict(name="V", parent=None, length_cm=4.0, r0_cm=0.18, r_end_cm=0.14,
                 stenosis=dict(severity=0.60, position=0.5, length_cm=1.0))]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tree", nargs="?", help="tree JSON (omit with --single)")
    ap.add_argument("--single", action="store_true",
                    help="one tapered vessel + lesion instead of a tree")
    ap.add_argument("--subtree", metavar="NAME",
                    help="keep only NAME and its descendants. Needed because all roots "
                         "start at the origin and would fuse into one blob; a single-root "
                         "subtree gives a clean branching tree to test against")
    ap.add_argument("--out", required=True)
    ap.add_argument("--voxel-mm", type=float, default=0.15)
    ap.add_argument("--root-sep-mm", type=float, default=0.0,
                    help="place roots this far apart so each subtree is a separate mesh "
                         "body, as in a real segmented coronary STL (0 = all at origin, "
                         "which fuses them)")
    ap.add_argument("--eccentricity", type=float, default=1.0,
                    help="lesion major:minor axis ratio (area-preserving). 1 = circular; "
                         "2-3 is typical of real eccentric plaque")
    ap.add_argument("--units", choices=["mm", "cm"], default="mm",
                    help="STL units; STL carries no unit metadata, so record this")
    a = ap.parse_args()

    if a.single:
        items = single_vessel_items()
        label = "single tapered vessel + 60%% lesion"
    else:
        if not a.tree:
            ap.error("give a tree JSON or --single")
        d = json.load(open(a.tree))
        items = d["vessels"] if isinstance(d, dict) else d
        label = os.path.basename(a.tree)
        if a.subtree:
            by_name = {it["name"]: it for it in items}
            if a.subtree not in by_name:
                ap.error(f"--subtree {a.subtree!r} not in {sorted(by_name)}")
            keep, stack = set(), [a.subtree]
            while stack:
                n = stack.pop()
                keep.add(n)
                stack += [it["name"] for it in items if it.get("parent") == n]
            items = [dict(it) for it in items if it["name"] in keep]
            for it in items:                        # the subtree root becomes a root
                if it["name"] == a.subtree:
                    it["parent"] = None
            label += f" [{a.subtree} subtree]"

    print(f"synthesising {label}: {len(items)} vessel(s)")
    geom = layout(items, a.root_sep_mm * 1e-3)
    mask, lo = voxelise(items, geom, a.voxel_mm * 1e-3, a.eccentricity)
    mesh = to_surface(mask, lo, a.voxel_mm * 1e-3, a.units == "mm")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    mesh.export(a.out)

    ext = mesh.bounds[1] - mesh.bounds[0]
    print(f"  mesh: {len(mesh.vertices)} verts, {len(mesh.faces)} faces")
    print(f"  watertight={mesh.is_watertight}  winding_consistent={mesh.is_winding_consistent}")
    print(f"  euler_number={mesh.euler_number}  volume={mesh.volume:.4f} {a.units}^3")
    print(f"  bounds extent = {np.round(ext, 3)} {a.units}")
    print(f"  wrote {a.out}  (units: {a.units})")

    # ground truth for the extractor to be scored against
    truth = {"units": a.units, "voxel_mm": a.voxel_mm, "source": label,
             "eccentricity": a.eccentricity, "vessels": []}
    for it in items:
        s, r = radius_profile(it)
        p0, p1, _ = geom[it["name"]]
        truth["vessels"].append({
            "name": it["name"], "parent": it.get("parent"),
            "length_cm": it["length_cm"],
            "p0": (p0 * (1e3 if a.units == "mm" else 1e2)).tolist(),
            "p1": (p1 * (1e3 if a.units == "mm" else 1e2)).tolist(),
            "s_cm": (s * 1e2).tolist(),
            "r_cm": (r * 1e2).tolist(),
            "r_min_cm": float(r.min() * 1e2),
        })
    tpath = os.path.splitext(a.out)[0] + "_truth.json"
    with open(tpath, "w") as f:
        json.dump(truth, f, indent=1)
    print(f"  wrote {tpath}  (true radius profiles, for scoring extraction)")


if __name__ == "__main__":
    main()
