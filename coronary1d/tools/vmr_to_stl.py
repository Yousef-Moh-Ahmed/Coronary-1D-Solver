"""Convert a VMR SimVascular project's surface model (.vtp) to STL, and report what
the geometry pipeline will have to cope with.  PLAN.md Step 3.

VMR surfaces are VTK PolyData, and differ from the clean synthetic meshes of Step 2:
far coarser triangulation (~39k triangles for a whole tree vs ~312k synthesised), many
more branches, and real segmentation noise.

Units: MEASURED as **mm** for 0250_H_CORO_CAD (extent 106 x 61 x 86, which is a plausible
coronary tree; cm would make it a metre across). Do not assume -- this prints the extent
in both readings so you can confirm per model. STL carries no units and getting this
wrong by 10x silently destroys FFR through the 1/r^4 dependence.

Note these models came out watertight with closed caps, not open-capped as expected.

    python tools/vmr_to_stl.py vmr/0250_H_CORO_CAD --out stl/vmr0250.stl
"""
import argparse
import glob
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_vtp(project):
    cands = glob.glob(os.path.join(project, "**", "*.vtp"), recursive=True)
    cands = [c for c in cands if os.sep + "Models" + os.sep in c] or cands
    if not cands:
        raise SystemExit(f"no .vtp found under {project}")
    return max(cands, key=os.path.getsize)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vtp", help="explicit .vtp instead of auto-selecting the largest")
    a = ap.parse_args()

    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    import trimesh

    src = a.vtp or find_vtp(a.project)
    print(f"reading {os.path.relpath(src, ROOT)}")

    rd = vtk.vtkXMLPolyDataReader()
    rd.SetFileName(src)
    rd.Update()
    poly = rd.GetOutput()

    tri = vtk.vtkTriangleFilter()
    tri.SetInputData(poly)
    tri.Update()
    poly = tri.GetOutput()

    pts = vtk_to_numpy(poly.GetPoints().GetData())
    faces = vtk_to_numpy(poly.GetPolys().GetData()).reshape(-1, 4)[:, 1:]
    print(f"  {len(pts)} points, {len(faces)} triangles")

    arrs = [poly.GetPointData().GetArrayName(i)
            for i in range(poly.GetPointData().GetNumberOfArrays())]
    if arrs:
        print(f"  point arrays: {arrs}")   # VMR tags caps/walls here

    mesh = trimesh.Trimesh(vertices=pts, faces=faces, process=True)
    ext = mesh.bounds[1] - mesh.bounds[0]
    print(f"\n  extent          {np.round(ext, 3)}")
    print(f"  -> if cm, that is {np.round(ext * 10, 1)} mm "
          f"(a human coronary tree is ~80-150 mm)")
    print(f"  watertight      {mesh.is_watertight}")
    print(f"  winding ok      {mesh.is_winding_consistent}")
    print(f"  euler           {mesh.euler_number}")
    print(f"  bodies          {mesh.body_count}")

    # open boundaries = the cut caps at inlet/outlets; count them, they locate the ostium
    try:
        edges = mesh.edges_sorted
        import collections
        cnt = collections.Counter(map(tuple, edges))
        boundary = [e for e, c in cnt.items() if c == 1]
        print(f"  boundary edges  {len(boundary)} (open caps -> not watertight, expected)")
    except Exception as e:
        print(f"  boundary edges  n/a ({e})")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    mesh.export(a.out)
    print(f"\nwrote {a.out}")
    print("  NOTE: units are whatever the VTP used (VMR coronaries are cm). "
          "Pass --units cm to stl_to_tree.py.")


if __name__ == "__main__":
    sys.exit(main())
