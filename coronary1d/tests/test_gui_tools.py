"""GUI Import/Convert logic that has no window in it (gui_app/stl_tools.py).

The unit rule and the converter command must be stl_viewer's: the GUI copies them so
that stl_viewer.py stays untouched, and these tests are what keeps the copies equal."""
import json
import os
import sys

import numpy as np
import pytest

from gui_app import stl_tools as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_converter_defaults_are_stlprep_defaults():
    from stlprep.pipeline import Config
    c = Config()
    d = st.CONVERT_DEFAULTS
    assert (d["coord_system"], d["aorta"], d["smooth_mm"], d["min_radius_mm"]) == \
        (c.coord_system, c.aorta, c.smooth_mm, c.min_radius_mm)
    assert d["fast"] is (not c.refine)


def _viewer_rule(raw):
    """stl_viewer.Viewer._autoselect_units / _plausible, written out here."""
    to_mm = {"mm": 1.0, "cm": 10.0, "m": 1000.0}
    good = [u for u, k in to_mm.items() if 40 <= max(np.asarray(raw) * k) <= 300]
    return (good[0] if good else None), good


@pytest.mark.parametrize("raw", [[118, 96, 74], [5.8, 4, 3], [0.118, 0.1, 0.05],
                                 [20, 5, 5], [350, 10, 10], [40, 1, 1], [300, 1, 1],
                                 [4.0, 1, 1], [30.0, 1, 1]])
def test_units_rule_matches_stl_viewer(raw):
    auto, good = _viewer_rule(raw)
    assert st.auto_units(raw) == auto
    assert st.plausible_units(raw) == good


def test_size_check_wording():
    info = dict(raw_extent=[118, 96, 74], end_radii_raw=[1.9, 1.0])
    lv, text = st.size_check(info, "mm")
    assert lv == "info" and text == "Size check: 118 mm across · inlet Ø ≈ 3.8 mm · plausible"
    lv, text = st.size_check(info, "cm")
    assert lv == "warn" and "1180 mm" in text and "Force units" in text and "Try mm" in text
    lv, _ = st.size_check(info, "cm", forced=True)
    assert lv == "warn"


def test_convert_cmd_default_is_stl_viewers():
    stl = os.path.join(ROOT, "stl", "vmr0250.stl")
    out = os.path.join(ROOT, "trees", "gui")
    # stl_viewer._run_extract_voronoi, with its output folder and stem swapped for ours
    viewer = [sys.executable, os.path.join("tools", "preprocess_stl.py"), stl,
              "--units", "mm", "--coord-system", "RAS", "--out-dir", out,
              "--stem", "vmr0250"]
    assert st.convert_cmd(stl, "mm") == viewer
    assert st.convert_cmd(stl, "mm", fast=True, force=True) == viewer + ["--no-refine",
                                                                       "--no-strict"]


def test_convert_cmd_advanced_flags_only_when_changed():
    c = st.convert_cmd("a.stl", "cm", frame="LPS", aorta="no", smooth_mm=0.8,
                       min_radius_mm=0.25)
    assert c[c.index("--coord-system") + 1] == "LPS"
    assert c[c.index("--aorta") + 1] == "no"
    assert c[c.index("--smooth-mm") + 1] == "0.8"
    assert c[c.index("--min-radius-mm") + 1] == "0.25"
    c = st.convert_cmd("a.stl", "cm", aorta="auto", smooth_mm=0.6, min_radius_mm=0.2)
    assert not {"--aorta", "--smooth-mm", "--min-radius-mm"} & set(c)


def test_converter_accepts_the_advanced_flags():
    """The flags the GUI may add exist in the converter's own command line."""
    src = open(os.path.join(ROOT, "tools", "preprocess_stl.py"), encoding="utf-8").read()
    for flag in ("--units", "--coord-system", "--aorta", "--smooth-mm", "--min-radius-mm",
                 "--no-refine", "--no-strict", "--out-dir", "--stem"):
        assert f'"{flag}"' in src, flag


def test_inspect_committed_closed_stl():
    info = st.inspect_stl(os.path.join(ROOT, "stl", "vmr0250.stl"))
    assert info["faces"] == 39040 and info["watertight"] and info["open_ends"] == 0
    assert info["non_manifold_edges"] == 0 and info["bodies"] == 2
    assert st.auto_units(info["raw_extent"]) == "mm"
    assert round(st.size_mm(info["raw_extent"], "mm")) == 106


def test_inspect_open_tube_finds_both_ends(tmp_path):
    import trimesh
    r = 1.5
    m = trimesh.creation.cylinder(radius=r, height=60, sections=64)
    axial = np.abs(m.face_normals[:, 2]) > 0.99              # the two flat caps
    m.update_faces(~axial)
    m.remove_unreferenced_vertices()
    p = tmp_path / "tube.stl"
    m.export(p)
    info = st.inspect_stl(str(p))
    assert info["open_ends"] == 2 and not info["watertight"]
    # polygon perimeter of a 64-gon: r_eq = r * sin(pi/64) / (pi/64)
    expect = r * np.sin(np.pi / 64) / (np.pi / 64)
    assert np.allclose(info["end_radii_raw"], expect, rtol=1e-6)


LOG = """mesh: 39040 faces, 2 bodies, extent [106.3, 60.756, 86.182] mm (merged 1)
opening closed vessel ends:
  body 0: 8 geodesic maxima -> 2 ends so far (5 rejected: no tube behind them)
  cut open 8 closed end(s) at the start of their tube
coarse surface: split edges > 0.5 mm, 38306 -> 62968 faces
loops: 8 open; aorta absent; inlet(r=2.11), outlet(r=0.92)
tree 0: 55116 medial vertices, 1 outlets -> 1 segments
tree 1: 50217 medial vertices, 5 outlets -> 8 segments
  slicing 1700 points on 31 worker processes (122 chunks)
  slicing: 1700/1700 sections usable
  ! LM has no major bifurcation; LAD/LCx not found
wrote tree: x.json
wrote summary: x_graph.json
wrote vtp: x_centerlines.vtp"""


def test_convert_progress_is_monotone_and_ends_at_one():
    p = st.ConvertProgress()
    fs = [r[0] for r in map(p, LOG.splitlines()) if r]
    assert fs == sorted(fs) and fs[-1] == 1.0 and fs[0] > 0


def test_log_colours_converter_lines():
    pytest.importorskip("PySide6")
    from gui_app.widgets import _classify
    lines = LOG.splitlines()
    assert _classify(lines[2]) == "info"            # "5 rejected" is not an error
    assert _classify(lines[10]) == "warn"           # "! ..." converter warning
    assert _classify("error: no inlet/outlet pair found") == "error"


def test_load_tree_and_settings_from_args(tmp_path):
    d = {"_source_stl": "x.stl", "_units": "mm",
         "_args": {"units": "mm", "coord_system": "LPS", "aorta": "no", "smooth_mm": 0.8,
                   "min_radius_mm": 0.25, "refine": False, "strict": False},
         "vessels": [{"name": "LM", "parent": None, "length_cm": 1.0,
                      "radius_profile_cm": [0.2, 0.1, 0.15],
                      "_centerline_mm": [[0, 0, 0], [5, 0, 0], [10, 0, 0]]}]}
    p = tmp_path / "t.json"
    p.write_text(json.dumps(d))
    meta, segs = st.load_tree(str(p))
    assert segs[0]["length_mm"] == pytest.approx(10.0)
    assert segs[0]["r_mean_mm"] == pytest.approx(1.5)
    assert segs[0]["r_min_mm"] == pytest.approx(1.0)
    assert meta["_units"] == "mm" and "vessels" not in meta
    s = st.settings_from_args(meta["_args"])
    assert s == dict(units="mm", coord_system="LPS", aorta="no", smooth_mm=0.8,
                     min_radius_mm=0.25, fast=True, force=True)
