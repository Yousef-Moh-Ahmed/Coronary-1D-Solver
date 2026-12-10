"""Cross-section measurement and reference fitting, shared by both extractors.

Perpendicular slicing (r_eff = sqrt(A/pi) of the section polygon), the healthy-reference
taper fit and the refill of excluded samples. Moved here from tools/stl_to_tree.py so the
package (stlprep) no longer imports a tools/ script by path; stl_to_tree.py re-imports
these names, so there is still exactly one copy. The measurements behind the choices are
in that script's docstring (slicing vs inscribed sphere on eccentric lesions).
"""
import os

import numpy as np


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


def _slice_area(mesh_mm, p, t, r_hint=None, _subs=None):
    """Area of the cross-section through p normal to t.

    Sections a LOCAL sub-mesh and grows the neighbourhood until the polygon fits well
    inside it -- a fixed radius would silently clip a wide section and under-report the
    area, which through 1/r^4 is exactly the error this pipeline cannot afford.

    _subs: optional dict {radius: sub-mesh} shared by all cuts through the SAME point p
    (perpendicular_areas' straight + tilted cuts). Each neighbourhood is then built once
    per point instead of once per cut; the sub-mesh for a given radius is the same
    object either way, so the area is identical. Measured on combined_binary.stl (550k
    faces): rebuilding it was 48% of the extraction.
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
        if _subs is None:
            sub = _local_mesh(mesh_mm, p, r0)
        else:
            if r0 not in _subs:
                _subs[r0] = _local_mesh(mesh_mm, p, r0)
            sub = _subs[r0]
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
        subs = {}                         # this point's neighbourhoods, by radius
        try:
            best = _slice_area(mesh_mm, p, t, rh, subs)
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
                        A = _slice_area(mesh_mm, p, tt, rh, subs)
                        if np.isfinite(A) and A < best:
                            best = A
            areas[i] = best
        except Exception as e:
            SLICE_STATS["err"] += 1
            SLICE_ERRS[f"{type(e).__name__}: {str(e)[:70]}"] = \
                SLICE_ERRS.get(f"{type(e).__name__}: {str(e)[:70]}", 0) + 1
            continue
    return areas


# ---------------------------------------------------------------- parallel slicing
#: Below this many points a process pool costs more to start (Windows spawns: each
#: worker re-imports trimesh/scipy/shapely and receives the mesh) than it saves.
PARALLEL_MIN_POINTS = 256
_WORKER_MESH = None


def _pool_init(vertices, faces):
    """Worker initializer: rebuild the mesh ONCE per worker from its exact arrays."""
    global _WORKER_MESH
    import trimesh
    _WORKER_MESH = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def _pool_chunk(task):
    """One chunk of points in a worker -> (areas, SLICE_STATS delta, SLICE_ERRS delta)."""
    pts, tans, refine, r_hint = task
    s0, e0 = dict(SLICE_STATS), dict(SLICE_ERRS)
    areas = perpendicular_areas(_WORKER_MESH, pts, tans, refine=refine, r_hint=r_hint)
    ds = {k: SLICE_STATS[k] - s0.get(k, 0) for k in SLICE_STATS}
    de = {k: v - e0.get(k, 0) for k, v in SLICE_ERRS.items() if v != e0.get(k, 0)}
    return areas, ds, de


def resolve_workers(workers):
    """0 -> cpu_count - 1 (at least 1); otherwise the number given."""
    if workers and workers > 0:
        return int(workers)
    return max(1, (os.cpu_count() or 2) - 1)


def perpendicular_areas_parallel(mesh_mm, pts, tans, refine=True, r_hint=None,
                                 workers=0, log=print):
    """perpendicular_areas over a process pool; same result, in the original order.

    Each point's area depends only on the mesh and that point, so the points split into
    independent chunks. The mesh goes to each worker once (initializer), not per task.
    workers=1, or fewer than PARALLEL_MIN_POINTS points, runs the serial path; a pool
    that fails to start falls back to it too. SLICE_STATS / SLICE_ERRS are summed back
    from the workers so the counts read as they do serially.
    """
    n = len(pts)
    w = resolve_workers(workers)
    if w <= 1 or n < PARALLEL_MIN_POINTS:
        return perpendicular_areas(mesh_mm, pts, tans, refine=refine, r_hint=r_hint)
    from concurrent.futures import ProcessPoolExecutor
    size = max(1, -(-n // (4 * w)))       # ~4 chunks per worker, for load balance
    w = min(w, -(-n // size))
    tasks = [(pts[i:i + size], tans[i:i + size], refine,
              None if r_hint is None else r_hint[i:i + size]) for i in range(0, n, size)]
    try:
        with ProcessPoolExecutor(max_workers=w, initializer=_pool_init,
                                 initargs=(np.asarray(mesh_mm.vertices),
                                           np.asarray(mesh_mm.faces))) as ex:
            results = list(ex.map(_pool_chunk, tasks))
    except Exception as exc:
        log(f"  parallel slicing unavailable ({type(exc).__name__}: {exc}); "
            f"slicing serially")
        return perpendicular_areas(mesh_mm, pts, tans, refine=refine, r_hint=r_hint)
    log(f"  slicing {n} points on {w} worker processes ({len(tasks)} chunks)")
    for _, ds, de in results:             # merged only once every chunk has succeeded
        for k, v in ds.items():
            SLICE_STATS[k] = SLICE_STATS.get(k, 0) + v
        for k, v in de.items():
            SLICE_ERRS[k] = SLICE_ERRS.get(k, 0) + v
    return np.concatenate([a for a, _, _ in results])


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
