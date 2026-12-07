"""Synthetic, anatomically oriented coronary surface meshes with OPEN inlets/outlets.

Why not tools/tree_to_stl.py: that one lays vessels out in an arbitrary frame and emits a
watertight surface. The naming stage needs anatomy in a known patient frame (RAS), and
the cap/seed stage needs real open boundary loops, which is what a clipped segmentation
looks like. Ground truth (centerline + radius per vessel) is returned alongside.

Coordinates are RAS millimetres: +x patient right, +y anterior, +z superior.

    python -m stlprep.synthetic --out stl/synth_coronary.stl            # two trees
    python -m stlprep.synthetic --aorta --out stl/synth_aorta.stl       # with aortic root
"""
import argparse
import json

import numpy as np


def _polyline(*pts):
    return np.asarray(pts, float)


def _along(p, frac):
    """Point at fraction `frac` of the arc length of polyline p."""
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = frac * s[-1]
    return np.array([np.interp(t, s, p[:, c]) for c in range(3)])


def _branch(parent, frac, direction, length, bend=None):
    """A side branch leaving `parent` at arc fraction `frac`, heading `direction`."""
    o = _along(parent, frac)
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    if bend is None:
        return _polyline(o, o + d * length)
    b = np.asarray(bend, float)
    b /= np.linalg.norm(b)
    mid = o + d * length * 0.5
    return _polyline(o, mid, mid + b * length * 0.5)


def coronary_layout(aorta=False, stenosis=0.5):
    """Ground-truth vessels: name -> dict(points, r0, r1, parent, sten).

    `sten` = (arc fraction, severity in diameter reduction, length mm) for a cosine
    lesion. LAD carries one so the R_MIS/slice comparison has a throat to measure.
    """
    V = {}
    # left tree: LM leaves the left-posterior sinus heading left
    lm = _polyline((-9.0, -3.0, 0.0), (-16.0, -2.0, -1.0), (-20.0, -1.0, -2.0))
    lad = _polyline(lm[-1], (-26.0, 12.0, -10.0), (-31.0, 24.0, -24.0), (-34.0, 30.0, -42.0))
    lcx = _polyline(lm[-1], (-29.0, -9.0, -6.0), (-35.0, -20.0, -14.0), (-37.0, -30.0, -26.0))
    V["LM"] = dict(points=lm, r0=2.1, r1=2.0, parent=None)
    V["LAD"] = dict(points=lad, r0=1.65, r1=1.05, parent="LM",
                    sten=(0.42, stenosis, 6.0) if stenosis else None)
    V["LCx"] = dict(points=lcx, r0=1.5, r1=1.05, parent="LM")
    V["D1"] = dict(points=_branch(lad, 0.22, (-0.95, 0.1, -0.30), 18.0),
                   r0=0.95, r1=0.8, parent="LAD")
    V["D2"] = dict(points=_branch(lad, 0.62, (-0.95, -0.05, -0.30), 15.0),
                   r0=0.85, r1=0.75, parent="LAD")
    V["OM1"] = dict(points=_branch(lcx, 0.45, (-0.55, 0.15, -0.82), 18.0),
                    r0=0.95, r1=0.8, parent="LCx")

    # right tree: anterior-right sinus, right AV groove, down to the crux
    rca = _polyline((9.0, 5.0, 0.0), (19.0, 12.0, -6.0), (27.0, 11.0, -22.0),
                    (25.0, -2.0, -40.0), (12.0, -16.0, -50.0), (0.0, -22.0, -54.0))
    V["RCA"] = dict(points=rca, r0=1.85, r1=1.25, parent=None)
    V["AM1"] = dict(points=_branch(rca, 0.42, (-0.45, 0.55, -0.70), 16.0),
                    r0=0.85, r1=0.75, parent="RCA")
    # PDA: from the crux along the posterior interventricular groove toward the apex
    V["PDA"] = dict(points=_branch(rca, 0.80, (-0.55, 0.35, -0.76), 20.0),
                    r0=1.0, r1=0.8, parent="RCA")

    if aorta:
        # ostia sit on the aortic wall: start the coronaries a few mm inside it
        ao = _polyline((0.0, 0.0, -28.0), (0.0, 0.0, 40.0))
        V["Aorta"] = dict(points=ao, r0=12.0, r1=12.0, parent=None)
        for k in ("LM", "RCA"):
            p = V[k]["points"]
            d = p[0] - np.array([0.0, 0.0, p[0][2]])
            d /= np.linalg.norm(d)
            start = np.array([0.0, 0.0, p[0][2]]) + d * 8.0
            V[k]["points"] = np.vstack([start, p])
            V[k]["parent"] = "Aorta"
    for v in V.values():
        v.setdefault("sten", None)
    return V


def _radius_at(v, t_frac):
    r = v["r0"] + (v["r1"] - v["r0"]) * t_frac
    if v["sten"]:
        f, sev, L = v["sten"]
        length = _length(v["points"])
        x = (t_frac - f) * length
        if abs(x) < L / 2:
            r = r * (1.0 - sev * 0.5 * (1 + np.cos(2 * np.pi * x / L)))
    return r


def _length(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def _dense(v, step=0.1):
    """Densely sampled centerline with the true radius at each sample."""
    p = v["points"]
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(int(s[-1] / step) + 1, 2)
    ss = np.linspace(0.0, s[-1], n)
    pts = np.column_stack([np.interp(ss, s, p[:, c]) for c in range(3)])
    r = np.array([_radius_at(v, t) for t in ss / s[-1]])
    return pts, r, ss


def build_mesh(V, voxel=0.25, open_ends=True, ends=None):
    """Union of variable-radius tubes -> marching cubes -> ends as requested.

    ends: "open" (clipped holes), "rounded" (closed hemispherical ends, like a
    segmentation export) or "flat" (cut with a plane and closed with a planar cap, like
    SimVascular/VMR). Default follows the older `open_ends` flag.

    Returns (trimesh.Trimesh in mm, truth dict). Field = max over samples of
    (r - distance), evaluated by EDT-free brute force over each tube's bounding box, so
    the lumen is exact to the voxel size.
    """
    import trimesh
    from scipy.spatial import cKDTree
    from skimage.measure import marching_cubes

    samples = {k: _dense(v) for k, v in V.items()}
    allp = np.vstack([p for p, _, _ in samples.values()])
    rmax = max(r.max() for _, r, _ in samples.values())
    lo = allp.min(0) - rmax - 3 * voxel
    hi = allp.max(0) + rmax + 3 * voxel
    shape = np.ceil((hi - lo) / voxel).astype(int) + 1
    field = np.full(shape, -1e3, dtype=np.float32)
    for p, r, _ in samples.values():
        tree = cKDTree(p)
        blo = np.floor((p.min(0) - r.max() - 2 * voxel - lo) / voxel).astype(int).clip(0)
        bhi = np.minimum(np.ceil((p.max(0) + r.max() + 2 * voxel - lo) / voxel).astype(int) + 1,
                         shape)
        ax = [lo[c] + voxel * np.arange(blo[c], bhi[c]) for c in range(3)]
        g = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        # nearest few samples; r varies slowly so k=8 is enough to get max(r - d)
        d, idx = tree.query(g, k=min(8, len(p)))
        val = (r[idx] - d).max(axis=1).reshape(bhi - blo)
        sl = tuple(slice(blo[c], bhi[c]) for c in range(3))
        np.maximum(field[sl], val.astype(np.float32), out=field[sl])

    verts, faces, _, _ = marching_cubes(field, level=0.0, spacing=(voxel,) * 3)
    mesh = trimesh.Trimesh(verts + lo, faces, process=True)
    trimesh.repair.fix_normals(mesh)

    truth = {k: dict(points=p.tolist(), radius=r.tolist(), s=s.tolist(),
                     parent=V[k]["parent"])
             for k, (p, r, s) in samples.items()}
    ends = ends or ("open" if open_ends else "rounded")
    if ends == "open":
        mesh = clip_ends(mesh, V)
    elif ends == "flat":
        mesh = flat_cap_ends(mesh, V)
    elif ends != "rounded":
        raise ValueError(f"ends must be open, rounded or flat, got {ends!r}")
    return mesh, truth


def flat_cap_ends(mesh, V, depth=1.0):
    """Cut every end with a plane `depth`*r inside it and close it with a planar fan."""
    import trimesh
    from .mesh import boundary_loops
    m = mesh
    for p, d, r in _ends(V):
        o = p - d * depth * r
        fi = np.flatnonzero(np.linalg.norm(m.triangles_center - p, axis=1) < 2.0 * r)
        v, f = trimesh.intersections.slice_faces_plane(m.vertices, m.faces, -d, o,
                                                       face_index=fi)[:2]
        m = trimesh.Trimesh(v, f, process=True)
    verts, faces = [m.vertices], [m.faces]
    n = len(m.vertices)
    for L in boundary_loops(m):
        verts.append(L.centroid[None])
        ring = L.vertices
        faces.append(np.column_stack([ring, np.roll(ring, -1), np.full(len(ring), n)]))
        n += 1
    out = trimesh.Trimesh(np.vstack(verts), np.vstack(faces), process=True)
    trimesh.repair.fix_normals(out)
    return out


def _ends(V):
    """(point, outward direction, radius) for every free tube end."""
    kids = {}
    for k, v in V.items():
        if v["parent"]:
            kids.setdefault(v["parent"], []).append(k)
    ends = []
    for k, v in V.items():
        p = v["points"]
        if v["parent"] is None:                     # inlet (ostium or aortic inflow)
            d = p[0] - p[1]
            ends.append((p[0], d / np.linalg.norm(d), _radius_at(v, 0.0)))
        # outlet unless a child continues from the very end (LM -> LAD/LCx); side
        # branches leaving mid-vessel leave the distal end free
        starts = [V[c]["points"][0] for c in kids.get(k, [])]
        if k == "Aorta" or not any(np.allclose(s, p[-1]) for s in starts):
            d = p[-1] - p[-2]
            ends.append((p[-1], d / np.linalg.norm(d), _radius_at(v, 1.0)))
    return ends


def clip_ends(mesh, V, depth=1.0):
    """Remove the rounded cap at every free end so the end becomes an open boundary loop.

    Local removal (faces within 2r of the end AND beyond a plane `depth`*r inside it),
    because a global plane cut would also slice any other branch crossing that plane.
    """
    import trimesh
    c = mesh.triangles_center
    keep = np.ones(len(mesh.faces), bool)
    for p, d, r in _ends(V):
        o = p - d * depth * r
        near = np.linalg.norm(c - p, axis=1) < 1.6 * r
        keep &= ~(near & ((c - o) @ d > 0))
    out = trimesh.Trimesh(mesh.vertices, mesh.faces[keep], process=True)
    out.remove_unreferenced_vertices()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--aorta", action="store_true")
    ap.add_argument("--ends", choices=["open", "rounded", "flat"], default="open",
                    help="open holes, closed rounded ends, or flat planar caps")
    ap.add_argument("--voxel-mm", type=float, default=0.25)
    ap.add_argument("--stenosis", type=float, default=0.5,
                    help="LAD lesion diameter reduction (0 = healthy)")
    a = ap.parse_args()
    mesh, truth = build_mesh(coronary_layout(a.aorta, a.stenosis), a.voxel_mm, ends=a.ends)
    mesh.export(a.out)
    with open(a.out.rsplit(".", 1)[0] + "_truth.json", "w") as f:
        json.dump(truth, f)
    print(f"wrote {a.out}: {len(mesh.faces)} faces, units mm, RAS")


if __name__ == "__main__":
    main()
