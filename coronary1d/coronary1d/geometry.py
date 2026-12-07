"""Tree loading + stenosis detection.

JSON schema (same as the tree_*.json files):
 {"vessels":[{"name","parent"(null for roots),"length_cm","radius_profile_cm":[...]}, ...]}
A stenosis that is already 'carved' into radius_profile_cm is detected automatically and removed
from the PDE geometry (healthy linear taper is used) and represented by a lumped pressure-drop
element instead -- as in Itu et al. 2016 (Appendix, Eq. A6).  Without a profile, give
r0_cm / r_end_cm and optionally "stenosis": {"severity":0.5,"position":0.5,"length_cm":1.0}.
"""
import json
from dataclasses import dataclass, field
import numpy as np


def _trapz(y, x):
    return float(np.trapezoid(y, x) if hasattr(np, "trapezoid") else np.trapz(y, x))


@dataclass
class Stenosis:
    xs: float      # centre (position of min radius) along vessel [m]
    x0: float
    x1: float
    r_ref: float   # healthy radius at xs
    r_min: float
    dr: float      # diameter reduction fraction
    Iv: float      # int (1/r^4 - 1/r_ref^4) dx   [1/m^3]
    Ia: float      # int (1/A - 1/A_ref) dx       [1/m^2]


@dataclass
class Vessel:
    name: str
    parent: str
    length: float
    r_a: float     # healthy proximal radius
    r_b: float     # healthy distal radius
    x_prof: object = None   # healthy reference profile (x [m], r [m])
    r_prof: object = None
    int_r4: float = 0.0     # int dx / r_ref^4   [1/m^3]
    stenoses: list = field(default_factory=list)
    children: list = field(default_factory=list)


def detect_stenoses(x, r, r_ref, thr, min_dr):
    red = 1.0 - r / r_ref
    mask = red > thr
    out, i, n = [], 0, len(x)
    while i < n:
        if not mask[i]:
            i += 1; continue
        j = i
        while j + 1 < n and mask[j + 1]:
            j += 1
        a, b = max(i - 1, 0), min(j + 1, n - 1)
        k = a + int(np.argmax(red[a:b + 1]))
        if red[k] >= min_dr:
            xx, rr, rf = x[a:b + 1], r[a:b + 1], r_ref[a:b + 1]
            Iv = _trapz(1 / rr ** 4 - 1 / rf ** 4, xx)
            Ia = _trapz(1 / (np.pi * rr ** 2) - 1 / (np.pi * rf ** 2), xx)
            out.append(Stenosis(float(x[k]), float(x[a]), float(x[b]), float(r_ref[k]),
                                float(r[k]), float(red[k]), Iv, Ia))
        i = j + 1
    return out


def _keep_aneurysms(r, r_ref, factor=1.5):
    """r_ref, except over each bulge (contiguous r > r_ref) that somewhere reaches
    `factor` x r_ref -- an aneurysm by the clinical criterion -- where the measured r is
    kept. Continuous: r = r_ref where a bulge starts and ends. Smaller bulges (junction
    flares: svCoronaryNormal-type LM 1.38x) stay at the reference, because the PDE would
    recover their pressure in full where the real flow separates (FFR 1.034 on the
    stenosed demo model when every bulge was kept)."""
    out = np.array(r_ref, float)
    up = r > r_ref
    i, n = 0, len(r)
    while i < n:
        if not up[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and up[j + 1]:
            j += 1
        if np.any(r[i:j + 1] >= factor * r_ref[i:j + 1]):
            out[i:j + 1] = r[i:j + 1]
        i = j + 1
    return out


def _merge_close(stenoses, min_sep):
    """Merge lesions whose cut points are closer than `min_sep` into one lumped element.

    The clamp above moves every lesion within `margin` of a vessel end onto the SAME
    point, and two separate dips near an end then cut a zero-length segment between
    them. On an extracted VMR 0171 branch that segment was 3 cells of 0.02 mm: dt fell
    to 0.4 us (2.1 M steps/cycle) and the "converged" solve returned FFR 18146.

    Lumped elements in series with no tube between them combine exactly: the viscous
    (Iv) and inertial (Ia) integrals add, and the expansion term is matched by choosing
    the throat of the merged element so that its kt equals the sum of both kt's
    (exact for the default kt_fun=None; see Solver.__init__).
    """
    if len(stenoses) < 2:
        return stenoses
    out = []
    for st in sorted(stenoses, key=lambda t: t.xs):
        if out and st.xs - out[-1].xs < min_sep:
            a = out[-1]
            R = max(a.r_ref, st.r_ref)
            # kt ~ (Aref/Amin - 1)^2 / Aref^2 per element  ->  one equivalent throat
            g = sum(((t.r_ref / t.r_min) ** 2 - 1) ** 2 / (np.pi * t.r_ref ** 2) ** 2
                    for t in (a, st))
            r_min = R / np.sqrt(1.0 + np.pi * R ** 2 * np.sqrt(g))
            out[-1] = Stenosis(a.xs if a.dr >= st.dr else st.xs, min(a.x0, st.x0),
                               max(a.x1, st.x1), R, float(r_min), float(1 - r_min / R),
                               a.Iv + st.Iv, a.Ia + st.Ia)
        else:
            out.append(st)
    return out


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def validate_tree(items, source="<tree>"):
    """Check tree JSON structure, raising ValueError with a locating message.

    Called from load_tree because an invalid profile otherwise surfaces as an opaque
    numpy error deep inside Network.__init__.  Returns the list of root vessel names.
    """
    if not isinstance(items, list) or not items:
        raise ValueError(f"{source}: expected a non-empty list of vessels")

    names = []
    for k, it in enumerate(items):
        if not isinstance(it, dict):
            raise ValueError(f"{source}: vessel {k} must be an object, got {type(it).__name__}")
        name = it.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{source}: vessel {k} needs a non-empty string 'name'")
        at = f"{source}: vessel {name!r}"
        names.append(name)

        if not _num(it.get("length_cm")) or it["length_cm"] <= 0:
            raise ValueError(f"{at}: 'length_cm' must be a positive number, got {it.get('length_cm')!r}")

        if "radius_profile_cm" in it:
            prof = it["radius_profile_cm"]
            if not isinstance(prof, list) or len(prof) < 2:
                raise ValueError(f"{at}: 'radius_profile_cm' needs >= 2 samples")
            bad = [i for i, r in enumerate(prof) if not _num(r) or r <= 0]
            if bad:
                raise ValueError(f"{at}: 'radius_profile_cm' non-positive/non-numeric at indices {bad[:5]}")
            ref = it.get("reference_radius_profile_cm")
            if ref is not None:
                if not isinstance(ref, list) or len(ref) < 2:
                    raise ValueError(f"{at}: 'reference_radius_profile_cm' needs >= 2 samples")
                bad = [i for i, r in enumerate(ref) if not _num(r) or r <= 0]
                if bad:
                    raise ValueError(f"{at}: 'reference_radius_profile_cm' non-positive/"
                                     f"non-numeric at indices {bad[:5]}")
        elif "r0_cm" in it:
            for key in ("r0_cm", "r_end_cm"):
                if key in it and (not _num(it[key]) or it[key] <= 0):
                    raise ValueError(f"{at}: '{key}' must be a positive number, got {it[key]!r}")
        else:
            raise ValueError(f"{at}: needs either 'radius_profile_cm' or 'r0_cm'")

        # present on generated trees even when a full profile is given (then unused)
        st = it.get("stenosis")
        if st is not None:
            if not isinstance(st, dict):
                raise ValueError(f"{at}: 'stenosis' must be an object or null")
            sev = st.get("severity", 0.0)
            if not _num(sev) or not 0.0 <= sev < 1.0:
                raise ValueError(f"{at}: stenosis 'severity' must be in [0, 1), got {sev!r}")
            pos = st.get("position", 0.5)
            if not _num(pos) or not 0.0 <= pos <= 1.0:
                raise ValueError(f"{at}: stenosis 'position' must be in [0, 1], got {pos!r}")
            if "length_cm" in st and (not _num(st["length_cm"]) or st["length_cm"] <= 0):
                raise ValueError(f"{at}: stenosis 'length_cm' must be positive, got {st['length_cm']!r}")

    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(f"{source}: duplicate vessel names {dupes}")

    parent_of = {it["name"]: it.get("parent") for it in items}
    roots = [n for n, p in parent_of.items() if p is None]
    for n, p in parent_of.items():
        if p is not None and p not in parent_of:
            raise ValueError(f"{source}: vessel {n!r} names parent {p!r}, which is not defined")
    if not roots:
        raise ValueError(f"{source}: no root vessel — every vessel has a parent, so the tree is cyclic")
    for n in names:                     # every vessel must reach a root in finite steps
        seen, m = set(), n
        while m is not None:
            if m in seen:
                raise ValueError(f"{source}: parent cycle involving {sorted(seen)}")
            seen.add(m)
            m = parent_of[m]
    return roots


def _synthetic_profile(it, L, ra, rb, n=200):
    x = np.linspace(0, L, n)
    r = ra + (rb - ra) * x / L
    st = it.get("stenosis")
    if st and st.get("severity", 0) > 0:
        xc = st.get("position", 0.5) * L
        Ls = st.get("length_cm", 1.0) * 1e-2
        w = np.clip((x - (xc - Ls / 2)) / Ls, 0, 1)
        r = r * (1 - st["severity"] * 0.5 * (1 - np.cos(2 * np.pi * w)) * ((w > 0) & (w < 1)))
    return x, r


def load_tree(path, par):
    d = json.load(open(path))
    items = d["vessels"] if isinstance(d, dict) else d
    validate_tree(items, source=path)
    vessels = {}
    for it in items:
        L = it["length_cm"] * 1e-2
        if "radius_profile_cm" in it:
            r = np.asarray(it["radius_profile_cm"], float) * 1e-2
            x = np.linspace(0, L, len(r))
        else:
            ra = it["r0_cm"] * 1e-2; rb = it.get("r_end_cm", it["r0_cm"]) * 1e-2
            x, r = _synthetic_profile(it, L, ra, rb)
        if "reference_radius_profile_cm" in it:
            # explicit healthy reference, when the caller can estimate it better than an
            # end-to-end line can. The linear baseline below is anchored to the profile's
            # endpoints, so it is biased whenever a lesion reaches a vessel end -- which
            # is routine for geometry extracted from a surface mesh, where the junction
            # region has to be excluded and a post-bifurcation lesion then lands on the
            # first retained sample.
            rr = np.asarray(it["reference_radius_profile_cm"], float) * 1e-2
            r_lin = np.interp(x, np.linspace(0.0, L, len(rr)), rr)
        else:
            r_lin = r[0] + (r[-1] - r[0]) * x / x[-1]      # healthy baseline: linear taper
        sten = detect_stenoses(x, r, r_lin, par.sten_extent_thr, par.sten_min_dr)
        r_ref = r_lin if sten else r                        # no stenosis -> keep the true (maybe curved) taper
        if sten and getattr(par, "pde_keep_ectasia", False):
            r_ref = _keep_aneurysms(r, r_lin)    # see Params.pde_keep_ectasia
        if getattr(par, "pde_smooth_len", 0.0) > 0 and len(x) > 3:
            from scipy.ndimage import gaussian_filter1d
            sig = par.pde_smooth_len / max(float(np.median(np.diff(x))), 1e-12)
            r_ref = gaussian_filter1d(np.asarray(r_ref, float), sig, mode="nearest")
        v = Vessel(it["name"], it.get("parent"), L, float(r_ref[0]), float(r_ref[-1]),
                   x_prof=x, r_prof=r_ref, int_r4=_trapz(1 / r_ref ** 4, x))
        v.stenoses = sten
        for st in v.stenoses:       # a lumped element needs a vessel segment on both sides
            # The margin must also stay within the vessel. A fixed 3*dx margin goes
            # negative on any vessel shorter than 6*dx (12 mm at the default dx), which
            # makes Network cut a segment of negative length and the solver compute a
            # negative dt. Never triggered by the synthetic trees (all vessels >= 15 mm);
            # real extracted coronary branches are routinely 1-10 mm.
            margin = min(3 * par.dx, 0.25 * L)
            st.xs = float(min(max(st.xs, margin), L - margin))
        v.stenoses = _merge_close(v.stenoses, 0.5 * par.dx)
        vessels[v.name] = v
    for v in vessels.values():
        if v.parent is not None:
            vessels[v.parent].children.append(v.name)
    return vessels
