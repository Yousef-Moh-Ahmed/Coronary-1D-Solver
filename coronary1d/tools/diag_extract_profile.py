"""Where do the minutes go in stl_to_tree?  Extraction took 15 min on svCoronaryNormal.

Times each stage by wrapping the real functions, so the breakdown comes from the actual
run rather than a guess. Use a coarse pitch to keep the profiling run itself short --
the RELATIVE split is what decides where to optimise.

    python tools/diag_extract_profile.py [stl] [units] [pitch]
"""
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import stl_to_tree as S

T = {}
N = {}


def timed(name, fn):
    def wrap(*a, **k):
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            T[name] = T.get(name, 0.0) + time.perf_counter() - t0
            N[name] = N.get(name, 0) + 1
    return wrap


def main():
    stl = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "svCoronaryNormal.stl")
    units = sys.argv[2] if len(sys.argv) > 2 else "cm"
    pitch = sys.argv[3] if len(sys.argv) > 3 else "0.3"

    S.skeleton_graph = timed("skeleton_graph (voxelise+EDT+skeletonise)", S.skeleton_graph)
    # inside skeleton_graph: which library call actually costs
    from scipy import ndimage
    import skimage.morphology as skm
    ndimage.distance_transform_edt = timed("  ndimage.distance_transform_edt",
                                           ndimage.distance_transform_edt)
    ndimage.binary_dilation = timed("  ndimage.binary_dilation",
                                    ndimage.binary_dilation)
    ndimage.label = timed("  ndimage.label", ndimage.label)
    skm.skeletonize = timed("  skimage.skeletonize", skm.skeletonize)
    import trimesh
    trimesh.Trimesh.voxelized = timed("  trimesh voxelized", trimesh.Trimesh.voxelized)
    S._slice_area = timed("_slice_area (one mesh.section)", S._slice_area)
    S.perpendicular_areas = timed("perpendicular_areas (total)", S.perpendicular_areas)
    S.decompose = timed("decompose", S.decompose)
    S.prune_spurs = timed("prune_spurs", S.prune_spurs)
    S.robust_taper_log = timed("robust_taper_log", S.robust_taper_log)

    out = os.path.join(ROOT, "stl", "_profile_tree.json")
    argv = [stl, "--units", units, "--pitch-mm", pitch, "--max-lumen-mm", "3.0",
            "--out", out]
    if "--no-refine" in sys.argv:
        argv.append("--no-refine")
    sys.argv = ["stl_to_tree.py"] + argv

    t0 = time.perf_counter()
    try:
        S.main()
    except SystemExit:
        pass
    total = time.perf_counter() - t0

    print("\n" + "=" * 72)
    print(f"TOTAL {total:.1f} s   (pitch {pitch} mm"
          + (", --no-refine" if "--no-refine" in sys.argv else "") + ")")
    print(f"{'stage':44s} {'calls':>8s} {'sec':>8s} {'%':>6s}")
    for k in sorted(T, key=lambda x: -T[x]):
        print(f"{k:44s} {N[k]:8d} {T[k]:8.1f} {100 * T[k] / total:6.1f}")
    slic = T.get("_slice_area (one mesh.section)", 0.0)
    n = N.get("_slice_area (one mesh.section)", 0)
    if n:
        print(f"\nper section: {slic / n * 1e3:.2f} ms over {n} calls")
        print("refine=True issues 17 sections per centerline point (1 + 8 angles x 2 axes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
