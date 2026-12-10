"""Coronary STL -> Voronoi/Eikonal centerlines -> named branches -> solver tree JSON.

Any STL: open ends are used as they are; CLOSED ends are opened automatically (planar
caps, as SimVascular/VMR export, are deleted; rounded segmentation ends are cut where the
vessel tube starts). No clipping in other software first. A closed surface with no vessel
end on it at all (not a vessel tree) is refused with WatertightMeshError.

    python tools/preprocess_stl.py stl/vmr0250.stl --units mm --out-dir trees/
    python tools/preprocess_stl.py scan.stl --units mm --coord-system LPS --out-dir trees/
    python tools/preprocess_stl.py cad.stl --units mm --coord-system unoriented

Writes <stem>.json (solver tree, load with run_ffr.py / solve_extracted.py),
<stem>_graph.json (nodes, edges, loops, labelling evidence) and
<stem>_centerlines.vtp (open in ParaView, colour by Name).

Solver radius is perpendicular-slice area, R_MIS is exported alongside for comparison
(CLAUDE.md: MISR reads an eccentric throat -33.9%). When solving the result, use
Params(taper_grad_len=2e-3) as for any extracted geometry.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main():
    from stlprep import Config, run

    d = Config()
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stl")
    ap.add_argument("--units", choices=["mm", "cm", "m"], required=True,
                    help="STL carries no units; you must state them")
    ap.add_argument("--coord-system", choices=["RAS", "LPS", "unoriented"],
                    default=d.coord_system)
    ap.add_argument("--aorta", choices=["auto", "yes", "no"], default=d.aorta)
    ap.add_argument("--ds-mm", type=float, default=d.ds_mm,
                    help="centerline / radius sampling along arc length")
    ap.add_argument("--path-smooth-mm", type=float, default=d.path_smooth_mm)
    ap.add_argument("--cluster-max-mm", type=float, default=d.cluster_max_mm,
                    help="junctions closer than min(parent R, this) merge into one")
    ap.add_argument("--min-radius-mm", type=float, default=d.min_radius_mm)
    ap.add_argument("--smooth-mm", type=float, default=d.smooth_mm)
    ap.add_argument("--no-refine", dest="refine", action="store_false",
                    help="skip the tangent-tilt minimum-area search (fast preview only; "
                         "see CLAUDE.md for what it costs in FFR)")
    ap.add_argument("--min-margin", type=float, default=d.min_margin,
                    help="anatomical decisions closer than this fall back to topological "
                         "names")
    ap.add_argument("--no-strict", dest="strict", action="store_false",
                    help="warn instead of failing on non-manifold edges / odd extents")
    ap.add_argument("--no-auto-open", dest="auto_open", action="store_false",
                    help="do not open closed ends (use only the holes already there)")
    ap.add_argument("--workers", type=int, default=d.workers,
                    help="processes for cross-section slicing: 0 = cpu_count-1, "
                         "1 = serial (same result either way)")
    ap.add_argument("--out-dir", default="trees")
    ap.add_argument("--stem", help="output file stem (default: STL file name)")
    a = ap.parse_args()

    cfg = Config(**{k: v for k, v in vars(a).items()
                    if k in Config.__dataclass_fields__})
    from stlprep import CenterlineError, MeshValidationError
    try:
        run(a.stl, cfg, out_dir=a.out_dir, stem=a.stem)
    except (MeshValidationError, CenterlineError) as exc:
        raise SystemExit(f"error: {exc}")


if __name__ == "__main__":
    main()
