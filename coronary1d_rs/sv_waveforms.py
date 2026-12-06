"""Extract per-cap pressure and flow waveforms from a SimVascular 3D result set.

The VMR result archives contain all_results_<step>.vtp -- the surface mesh with `pressure`
and `velocity` at every node, one file per saved timestep -- and the project ships one vtp
per cap under mesh-complete/mesh-surfaces/. Joining them on GlobalNodeID gives, for each
cap and each instant:

    pressure  area-weighted mean over the cap nodes
    flow      integral of v.n over the cap triangles

which is directly comparable to the 1D solver's inlet/outlet waveforms.

UNITS. SimVascular writes CGS: cm, s, dyn/cm^2. So velocity is cm/s, flow comes out in
cm^3/s = mL/s, and pressure/1333.22 is mmHg. Getting this wrong is silent, so the loader
sanity-checks the pressure range and says what it assumed.

    python sv_waveforms.py <results_dir> <project_dir> [--out waves.json] [--plot x.png]
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

DYN_PER_MMHG = 1333.22
RHO_CGS = 1.06  # g/cm^3


def read_vtp(path):
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    r = vtk.vtkXMLPolyDataReader()
    r.SetFileName(path)
    r.Update()
    pd = r.GetOutput()
    pts = vtk_to_numpy(pd.GetPoints().GetData())
    arrays = {}
    for i in range(pd.GetPointData().GetNumberOfArrays()):
        a = pd.GetPointData().GetArray(i)
        arrays[a.GetName()] = vtk_to_numpy(a)
    # triangles
    polys = vtk_to_numpy(pd.GetPolys().GetData())
    tris = []
    i = 0
    while i < len(polys):
        n = polys[i]
        if n == 3:
            tris.append(polys[i + 1:i + 4])
        i += n + 1
    return pts, arrays, (np.asarray(tris) if tris else np.zeros((0, 3), int))


def cap_geometry(path):
    pts, arr, tris = read_vtp(path)
    gid = arr.get("GlobalNodeID")
    if gid is None:
        raise SystemExit(f"{path}: no GlobalNodeID")
    return pts, gid.astype(np.int64), tris


def tri_normals_areas(pts, tris):
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    n = np.cross(b - a, c - a)
    area2 = np.linalg.norm(n, axis=1)
    good = area2 > 0
    unit = np.zeros_like(n)
    unit[good] = n[good] / area2[good, None]
    return unit, 0.5 * area2


def timestep_of(path):
    m = re.search(r"all_results_(\d+)\.vtp$", os.path.basename(path))
    return int(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", help="…_results directory (contains vtp/)")
    ap.add_argument("project", help="project directory (for mesh-surfaces and solver.inp)")
    ap.add_argument("--out", help="write waveforms JSON here")
    ap.add_argument("--plot")
    ap.add_argument("--probe", metavar="TREE",
                    help="also sample pressure at each root OSTIUM of this extracted "
                         "tree. SimVascular's domain is aorta+coronaries with the inlet "
                         "at the aorta; an extracted coronary-only tree has its inlets at "
                         "the ostia, which are INTERIOR points of the 3D model. Their "
                         "inflow BC cannot be transplanted -- the matched condition for "
                         "that domain is the pressure the aorta delivers to each ostium.")
    a = ap.parse_args()

    files = sorted(f for f in glob.glob(os.path.join(a.results, "vtp", "*.vtp"))
                   if timestep_of(f) is not None)
    if not files:
        raise SystemExit(f"no all_results_*.vtp under {a.results}")
    steps = np.array([timestep_of(f) for f in files])

    dt = None
    for p in glob.glob(os.path.join(a.project, "**", "solver.inp"), recursive=True):
        m = re.search(r"Time Step Size\s*:\s*([0-9.eE+-]+)",
                      open(p, errors="ignore").read())
        if m:
            dt = float(m.group(1))
            break
    if dt is None:
        raise SystemExit("could not read 'Time Step Size' from solver.inp")
    t = (steps - steps[0]) * dt

    caps = sorted(glob.glob(os.path.join(
        a.project, "**", "mesh-surfaces", "*.vtp"), recursive=True))
    caps = [c for c in caps if "wall" not in os.path.basename(c).lower()]
    if not caps:
        raise SystemExit("no mesh-surfaces/*.vtp found")
    print(f"{len(files)} timesteps, dt={dt} s, span {t[-1]:.4f} s")
    print(f"{len(caps)} caps: {[os.path.basename(c)[:-4] for c in caps]}")

    # Locate caps GEOMETRICALLY, not by GlobalNodeID. The project's mesh-complete belongs
    # to the rigid simulation while the downloaded results are FSI on a different mesh, so
    # the ids do not correspond -- only ~50% of cap nodes even appear. A cap occupies the
    # same plane in space either way, so select the result triangles lying in that plane,
    # inside the disc, with aligned normals. Recovered area vs the cap's own area is then
    # a free correctness check: it should be 1.00.
    pts0, arr0, tris0 = read_vtp(files[0])
    nrm0, area0 = tri_normals_areas(pts0, tris0)
    cen0 = pts0[tris0].mean(axis=1)
    pmin, pmax = arr0["pressure"].min(), arr0["pressure"].max()
    print(f"pressure range in file: {pmin:.0f}..{pmax:.0f} "
          f"-> {pmin / DYN_PER_MMHG:.1f}..{pmax / DYN_PER_MMHG:.1f} mmHg "
          f"(assuming CGS dyn/cm^2)")
    if not (5 < pmax / DYN_PER_MMHG < 400):
        print("  WARNING: that is not a physiological pressure; units may differ")

    cap_data = {}
    print(f"\n{'cap':16s} {'r [cm]':>8s} {'tris':>6s} {'area found':>11s} "
          f"{'area cap':>10s} {'ratio':>6s}")
    for c in caps:
        name = os.path.basename(c)[:-4]
        pts, _gid, tris = cap_geometry(c)
        if len(tris) == 0:
            continue
        u, ar = tri_normals_areas(pts, tris)
        ctr = pts.mean(0)
        n = u[int(np.argmax(ar))]
        n = n / np.linalg.norm(n)
        rad = float(np.linalg.norm(pts - ctr, axis=1).max())
        rel = cen0 - ctr
        axial = np.abs(rel @ n)
        radial = np.linalg.norm(rel - np.outer(rel @ n, n), axis=1)
        aligned = np.abs(nrm0 @ n) > 0.85
        sel = None
        for tol in (0.05, 0.10, 0.20, 0.40, 0.80):   # widen until the cap is found
            s = (axial < tol * rad + 1e-3) & (radial < 1.15 * rad) & aligned
            if area0[s].sum() > 0.5 * ar.sum():
                sel = s
                break
            sel = s
        found = float(area0[sel].sum())
        ratio = found / max(float(ar.sum()), 1e-12)
        print(f"{name:16s} {rad:8.3f} {int(sel.sum()):6d} {found:11.5f} "
              f"{ar.sum():10.5f} {ratio:6.2f}"
              + ("   <-- POOR MATCH, excluded" if ratio < 0.5 else ""))
        if ratio < 0.5:
            continue
        idx3 = tris0[sel]
        nodal_area = np.zeros(len(pts0))
        for k in range(3):
            np.add.at(nodal_area, idx3[:, k], area0[sel] / 3.0)
        cap_data[name] = dict(tris=idx3, unit=nrm0[sel], area=area0[sel],
                              nodal_area=nodal_area, ratio=ratio)

    # ostium probes: nearest surface nodes to each root's first centerline point
    probes = {}
    if a.probe:
        import json as _json
        tree = _json.load(open(a.probe))["vessels"]
        roots = [v for v in tree if not v.get("parent")]
        for v in roots:
            cl = np.asarray(v["_centerline_mm"], float)
            # tree coords are mm; the result mesh is cm
            p0 = cl[0] / 10.0
            d = np.linalg.norm(pts0 - p0, axis=1)
            k = np.argsort(d)[:40]            # a small patch, not a single node
            probes[v["name"]] = dict(idx=k, dist_mm=float(d[k[0]] * 10.0))
        print("\nostium probes (root -> nearest surface patch):")
        for n, pr in probes.items():
            print(f"  {n:16s} {pr['dist_mm']:6.2f} mm from the 3D surface")

    out = {n: dict(p_mmhg=[], q_ml_s=[]) for n in cap_data}
    for n in probes:
        out[f"ostium::{n}"] = dict(p_mmhg=[], q_ml_s=[])
    for f in files:
        _p, arr, _tr = read_vtp(f)
        pres = arr["pressure"]
        vel = arr["velocity"]
        for n, pr in probes.items():
            out[f"ostium::{n}"]["p_mmhg"].append(
                float(np.mean(pres[pr["idx"]])) / DYN_PER_MMHG)
            out[f"ostium::{n}"]["q_ml_s"].append(0.0)   # no cap here, pressure only
        for n, d in cap_data.items():
            w = d["nodal_area"]
            out[n]["p_mmhg"].append(
                float(np.sum(pres * w) / np.sum(w) / DYN_PER_MMHG))
            vt = vel[d["tris"]].mean(axis=1)              # per-triangle velocity
            q = float(np.sum(np.sum(vt * d["unit"], axis=1) * d["area"]))
            out[n]["q_ml_s"].append(q)

    # orient so that net outflow is positive; the cap normal direction is arbitrary
    for n, d in out.items():
        if np.mean(d["q_ml_s"]) < 0:
            d["q_ml_s"] = [-v for v in d["q_ml_s"]]
            d["flipped"] = True

    print(f"\n{'cap':16s} {'p mean':>8s} {'p min':>8s} {'p max':>8s} "
          f"{'q mean':>9s} {'q peak':>9s}  mmHg / mL/s")
    for n, d in out.items():
        p = np.array(d["p_mmhg"]); q = np.array(d["q_ml_s"])
        print(f"{n:16s} {p.mean():8.2f} {p.min():8.2f} {p.max():8.2f} "
              f"{q.mean():9.4f} {q.max():9.4f}")

    doc = dict(source=os.path.basename(a.results), dt=dt,
               t=t.tolist(), rho_cgs=RHO_CGS, caps=out)
    if a.out:
        json.dump(doc, open(a.out, "w"), indent=1)
        print(f"\nwrote {a.out}")
    if a.plot:
        plot(doc, a.plot)
    return 0


def plot(doc, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.asarray(doc["t"])
    rho = doc["rho_cgs"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), facecolor="#12171d")
    for k, (lab, key, scale) in enumerate(
            (("pressure [mmHg]", "p_mmhg", 1.0),
             ("mass flow [g/s]", "q_ml_s", rho))):
        for i, (n, d) in enumerate(doc["caps"].items()):
            ax[k].plot(t, np.asarray(d[key]) * scale, lw=1.3, label=n)
        ax[k].set_facecolor("#19202a")
        ax[k].set_xlabel("t [s]", color="#8899aa", fontsize=8)
        ax[k].set_ylabel(lab, color="#e8eef5", fontsize=9)
        ax[k].tick_params(colors="#8899aa", labelsize=8)
        ax[k].grid(True, color="#2a3542", lw=0.5)
        ax[k].legend(fontsize=7, facecolor="#1b222b", edgecolor="#2a3542",
                     labelcolor="#e8eef5")
        for sp in ax[k].spines.values():
            sp.set_color("#2a3542")
    fig.suptitle(f"SimVascular 3D — {doc['source']}", color="#e8eef5", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=130, facecolor="#12171d")
    print(f"wrote {path}")


if __name__ == "__main__":
    sys.exit(main())
