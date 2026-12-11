"""Import / Convert helpers with no Qt in them (so tests can import them).

Unit detection is COPIED from stl_viewer.py (Viewer.TO_MM, _autoselect_units,
_plausible) rather than imported, so stl_viewer stays untouched: a whole coronary tree
is 40-300 mm across; a unit that puts the object outside that range is refused unless
the user forces it (CLAUDE.md: a cm mesh read as mm made a 13 mm "heart").

The converter is the same command stl_viewer runs (tools/preprocess_stl.py, the stlprep
extractor), always as a subprocess; only the output folder and stem differ
(trees/gui/<stl name>.json)."""
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # .../coronary1d
TREES_DIR = os.path.join(ROOT, "trees", "gui")

TO_MM = {"mm": 1.0, "cm": 10.0, "m": 1000.0}          # = stl_viewer.Viewer.TO_MM
HEART_MM = (40.0, 300.0)                               # plausible whole-tree size

# converter defaults = stlprep.pipeline.Config (tests/test_gui_tools.py checks they match)
CONVERT_DEFAULTS = {"coord_system": "RAS", "aorta": "auto", "smooth_mm": 0.6,
                    "min_radius_mm": 0.20, "fast": False}
FRAMES = [("RAS", "RAS"), ("LPS", "LPS"), ("Unoriented", "unoriented")]
AORTA = [("Auto", "auto"), ("Yes", "yes"), ("No", "no")]


# ---------------------------------------------------------------- units
def plausible_units(raw_extent):
    """Units that make this object 40-300 mm across (stl_viewer._plausible)."""
    mx = float(np.max(raw_extent))
    return [u for u, k in TO_MM.items() if HEART_MM[0] <= mx * k <= HEART_MM[1]]


def auto_units(raw_extent):
    """First plausible unit, or None (stl_viewer._autoselect_units)."""
    good = plausible_units(raw_extent)
    return good[0] if good else None


def size_mm(raw_extent, units):
    return float(np.max(raw_extent)) * TO_MM[units]


# ---------------------------------------------------------------- mesh check
def inspect_stl(path, progress=None):
    """Load an STL (as stl_viewer does: trimesh, process=True) and describe it.

    Returns a dict: faces, vertices, raw_extent (file units), bodies, watertight,
    winding_consistent, non_manifold_edges, open_ends, end_radii_raw (one per open
    end, equivalent radius from the loop perimeter, file units), and the mesh."""
    import trimesh
    say = progress or (lambda f, t: None)
    say(0.1, "Reading STL")
    mesh = trimesh.load(path, process=True, force="mesh")
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError("the file holds no triangle surface")
    say(0.6, "Checking mesh")
    raw = mesh.bounds[1] - mesh.bounds[0]
    es = mesh.edges_sorted
    _, inv, counts = np.unique(es, axis=0, return_inverse=True, return_counts=True)
    single = es[counts[inv.ravel()] == 1]
    non_manifold = int(np.sum(counts > 2))
    radii = _loop_radii(mesh.vertices, single)
    say(0.9, "Preparing preview")
    return dict(path=os.path.abspath(path), faces=int(len(mesh.faces)),
                vertices=int(len(mesh.vertices)), raw_extent=[float(x) for x in raw],
                bodies=int(mesh.body_count), watertight=bool(mesh.is_watertight),
                winding_consistent=bool(mesh.is_winding_consistent),
                non_manifold_edges=non_manifold, open_ends=len(radii),
                end_radii_raw=sorted(radii, reverse=True), mesh=mesh)


def _loop_radii(verts, edges):
    """Equivalent radius P/(2 pi) of each connected ring of boundary edges."""
    if len(edges) == 0:
        return []
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    ids, e = np.unique(edges, return_inverse=True)
    e = e.reshape(-1, 2)
    n = len(ids)
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    k, lab = connected_components(g, directed=False)
    seglen = np.linalg.norm(verts[edges[:, 0]] - verts[edges[:, 1]], axis=1)
    per = np.bincount(lab[e[:, 0]], weights=seglen, minlength=k)
    return [float(p / (2 * math.pi)) for p in per]


def mesh_check_text(info):
    bits = ["Watertight" if info["watertight"] else "Open surface"]
    bits.append("manifold" if info["non_manifold_edges"] == 0
                else f"{info['non_manifold_edges']} non-manifold edges")
    if not info["winding_consistent"]:
        bits.append("inconsistent winding")
    if info["bodies"] > 1:
        bits.append(f"{info['bodies']} bodies")
    return ", ".join(bits)


def size_check(info, units, forced=False):
    """(level, text) for the Import panel box: level 'info' (plausible) or 'warn'."""
    raw = info["raw_extent"]
    good = plausible_units(raw)
    if units is None:
        return "warn", ("Size check: no unit makes this 40–300 mm across (a whole "
                        "coronary tree). Choose the units and tick Force units "
                        "(e.g. a single-vessel STL).")
    mm = size_mm(raw, units)
    if info["end_radii_raw"]:
        d = 2 * info["end_radii_raw"][0] * TO_MM[units]
        end = f"inlet Ø ≈ {d:.1f} mm" + (" (aorta?)" if d > 8 else "")
    else:
        end = "closed ends (opened during conversion)"
    if units in good:
        return "info", f"Size check: {mm:.0f} mm across · {end} · plausible"
    hint = f" Try {'/'.join(good)}." if good else ""
    if forced:
        return "warn", (f"Size check: {mm:.0f} mm across · {end} · NOT a whole-tree size "
                        f"(40–300 mm). Force units is on.{hint}")
    return "warn", (f"Size check: units {units} make this {mm:.0f} mm across; a whole "
                    f"coronary tree is 40–300 mm.{hint} Tick Force units to convert "
                    f"anyway (e.g. a single-vessel STL).")


def extent_text(info, units):
    k = TO_MM.get(units or "mm", 1.0)
    return " × ".join(f"{x * k:.0f}" for x in info["raw_extent"]) + " mm"


# ---------------------------------------------------------------- converter
def tree_path_for(stl_path, out_dir=TREES_DIR):
    stem = os.path.splitext(os.path.basename(stl_path))[0]
    return os.path.join(out_dir, stem + ".json")


def convert_cmd(stl_path, units, frame="RAS", fast=False, force=False, aorta="auto",
                smooth_mm=0.6, min_radius_mm=0.20, out_dir=TREES_DIR, stem=None,
                python=None):
    """The converter command. Identical to stl_viewer's for the same choices
    (--units, --coord-system, --no-refine for fast preview, --no-strict for forced
    units); --aorta / --smooth-mm / --min-radius-mm are added only when changed from
    the converter's defaults, so a default conversion is the viewer's command."""
    stem = stem or os.path.splitext(os.path.basename(stl_path))[0]
    cmd = [python or sys.executable, os.path.join("tools", "preprocess_stl.py"), stl_path,
           "--units", units, "--coord-system", frame,
           "--out-dir", out_dir, "--stem", stem]
    if fast:
        cmd.append("--no-refine")
    if force:
        cmd.append("--no-strict")
    if aorta != CONVERT_DEFAULTS["aorta"]:
        cmd += ["--aorta", aorta]
    if not math.isclose(smooth_mm, CONVERT_DEFAULTS["smooth_mm"]):
        cmd += ["--smooth-mm", f"{smooth_mm:g}"]
    if not math.isclose(min_radius_mm, CONVERT_DEFAULTS["min_radius_mm"]):
        cmd += ["--min-radius-mm", f"{min_radius_mm:g}"]
    return cmd


class ConvertProgress:
    """Estimated progress from the converter's log lines (it prints stages, not %)."""
    STAGES = [("mesh:", 0.06, "reading mesh"),
              ("opening closed vessel ends", 0.10, "opening closed ends"),
              ("cut open", 0.22, "opening closed ends"),
              ("none found", 0.22, "opening closed ends"),
              ("coarse surface", 0.26, "refining surface"),
              ("loops:", 0.30, "tracing centerlines"),
              ("slicing:", 0.88, "naming branches"),
              ("slicing ", 0.55, "measuring cross-sections"),
              ("aorta:", 0.52, "tracing centerlines"),
              ("wrote tree", 0.94, "writing files"),
              ("wrote vtp", 1.0, "writing files")]

    def __init__(self):
        self.f = 0.0

    def __call__(self, line):
        s = line.strip()
        if s.startswith("tree ") and "segments" in s:
            self.f = min(max(self.f, 0.30) + 0.10, 0.50)
            return self.f, "Converting · tracing centerlines"
        for key, f, text in self.STAGES:
            if s.startswith(key):
                self.f = max(self.f, f)
                return self.f, f"Converting · {text}"
        return None


# ---------------------------------------------------------------- trees
def load_tree(path):
    """Read a converter tree JSON -> (meta dict, segments list).

    Each segment: name, parent, length_mm, r_mean_mm, r_min_mm, centerline (N,3) mm."""
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    segs = []
    for v in d.get("vessels", []):
        r = np.asarray(v.get("radius_profile_cm") or [np.nan], float) * 10.0
        cl = v.get("_centerline_mm")
        segs.append(dict(name=v["name"], parent=v.get("parent"),
                         length_mm=float(v.get("length_cm", np.nan)) * 10.0,
                         r_mean_mm=float(np.nanmean(r)), r_min_mm=float(np.nanmin(r)),
                         centerline=np.asarray(cl, float) if cl else None))
    meta = {k: d[k] for k in d if k != "vessels"}
    return meta, segs


# files written next to a tree that are not trees
SIDE_FILES = ("_graph.json", "_ffr.json", "_inlet.json", "_outlets.json",
              "_outlets_preview.json", "_territories.json")


def saved_trees(out_dir=TREES_DIR):
    """Tree JSONs written by this GUI (newest first), without the _graph side files."""
    if not os.path.isdir(out_dir):
        return []
    out = [os.path.join(out_dir, f) for f in os.listdir(out_dir)
           if f.endswith(".json") and not f.endswith(SIDE_FILES)]
    return sorted(out, key=os.path.getmtime, reverse=True)


def same_file(a, b):
    if not a or not b:
        return False
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def settings_from_args(args):
    """Converter panel values recorded in a tree's _args (its provenance)."""
    a = args or {}
    return dict(units=a.get("units"), coord_system=a.get("coord_system", "RAS"),
                aorta=a.get("aorta", "auto"), smooth_mm=a.get("smooth_mm", 0.6),
                min_radius_mm=a.get("min_radius_mm", 0.20),
                fast=not a.get("refine", True), force=not a.get("strict", True))
