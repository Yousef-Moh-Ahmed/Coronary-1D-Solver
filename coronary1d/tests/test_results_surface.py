"""FFR in 3D (gui_app/results_tools.py): FFR on the centerline points, FFR on the STL
surface (branch assignment, values, cache, missing STL) and the shared colour scale.

Ground truth: the synthetic STLs in stl/ were voxelised from straight vessels
(tools/tree_to_stl.py): vessel k runs p0 -> p1 with radius r(s) and rounded ends, and
its truth is in <stl>_truth.json. A surface vertex belongs to the tube whose own
surface it lies on (signed distance to each tube; smallest wins). Vertices whose two
smallest tube distances are within one voxel are on a seam between tubes and are not
scored. A made-up FFR field, different on every branch, stands in for a solve.

Pass criteria (fixed before the first run):
  wrong branch <= 1 % of scored vertices overall, <= 5 % within 2 parent radii of a
  junction; |FFR error| <= 0.005 on correctly assigned vertices; < 0.5 % of scored
  vertices left without a branch.
"""
import json
import os

import numpy as np
import pytest

from gui_app import results_tools as rt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STL = os.path.join(ROOT, "stl")
TREES = os.path.join(ROOT, "trees")

MAX_WRONG = 0.01
MAX_WRONG_JUNCTION = 0.05
MAX_FFR_ERR = 0.005
MAX_UNASSIGNED = 0.005


# ---------------------------------------------------------------- truth helpers
def truth_vessels(name):
    d = json.load(open(os.path.join(STL, f"{name}_truth.json")))
    assert d["units"] == "mm"
    out = []
    for v in d["vessels"]:
        p0, p1 = np.asarray(v["p0"], float), np.asarray(v["p1"], float)
        out.append(dict(name=v["name"], parent=v["parent"], p0=p0, p1=p1,
                        L=float(np.linalg.norm(p1 - p0)), d=(p1 - p0) / np.linalg.norm(p1 - p0),
                        s=np.asarray(v["s_cm"]) * 10, r=np.asarray(v["r_cm"]) * 10,
                        length_cm=v["length_cm"]))
    return d, out


def fake_ffr(k, x_mm):
    """Distinct per branch: offset 0.03 k, slope 0.003 / mm."""
    return 1.0 - 0.03 * k - 0.003 * np.asarray(x_mm)


def truth_tree_and_result(name, stl_path):
    """Tree JSON (straight centerlines, truth radii) + result JSON with fake_ffr nodes
    every 1 mm, and a lesion-style duplicated node in the middle of the first vessel."""
    _, tv = truth_vessels(name)
    vessels, cl = [], {}
    for k, v in enumerate(tv):
        n = max(int(v["L"] / 0.25), 2)
        t = np.linspace(0, 1, n)[:, None]
        pts = v["p0"] + t * (v["p1"] - v["p0"])
        rp = np.interp(np.linspace(0, v["L"], 200), v["s"], v["r"])
        vessels.append({"name": v["name"], "parent": v["parent"],
                        "length_cm": v["L"] / 10.0, "radius_profile_cm": (rp / 10).tolist(),
                        "_centerline_mm": pts.tolist()})
        x = np.linspace(0, v["L"], max(int(v["L"]), 2))
        cl[v["name"]] = {"x_cm": (x / 10).tolist(), "ffr": fake_ffr(k, x).tolist()}
    tree = {"_source_stl": stl_path, "_units": "mm", "vessels": vessels}
    result = {"centerline": cl, "pa_mean_mmhg": 90.0, "valid": True, "converged": True,
              "ffr_distal": {n: c["ffr"][-1] for n, c in cl.items()}}
    return tree, result, tv


def truth_labels(V, tv, voxel):
    """(label, ambiguous, s_true, root_inlet_cap) per vertex."""
    f = np.empty((len(V), len(tv)))
    s_all = np.empty((len(V), len(tv)))
    for k, v in enumerate(tv):
        rel = V - v["p0"]
        t = rel @ v["d"]
        tc = np.clip(t, 0, v["L"])
        radial = np.linalg.norm(rel - np.outer(t, v["d"]), axis=1)
        r = np.interp(tc, v["s"], v["r"])
        tube = np.where((t >= 0) & (t <= v["L"]), radial - r, np.inf)
        cap0 = np.linalg.norm(rel, axis=1) - v["r"][0]
        cap1 = np.linalg.norm(V - v["p1"], axis=1) - v["r"][-1]
        f[:, k] = np.minimum(tube, np.minimum(cap0, cap1))
        s_all[:, k] = tc
    o = np.argsort(f, axis=1)
    lab = o[:, 0]
    rows = np.arange(len(V))
    amb = (f[rows, o[:, 1]] - f[rows, o[:, 0]] < voxel) if len(tv) > 1 else np.zeros(len(V), bool)
    s_true = s_all[rows, lab]
    root_cap = np.zeros(len(V), bool)
    for k, v in enumerate(tv):
        if v["parent"] is None:
            root_cap |= (lab == k) & (((V - v["p0"]) @ v["d"]) < 0)
    return lab, amb, s_true, root_cap


def junction_zone(V, tv):
    by = {v["name"]: v for v in tv}
    m = np.zeros(len(V), bool)
    for v in tv:
        if v["parent"]:
            rp = by[v["parent"]]["r"][-1]
            m |= np.linalg.norm(V - v["p0"], axis=1) < 2 * rp
    return m


def map_case(name, tmp_path):
    from stlprep.mesh import load_mesh
    stl = os.path.join(STL, f"{name}.stl")
    if not os.path.exists(stl):
        pytest.skip(f"{stl} is missing; build it with: python tools/tree_to_stl.py "
                    "examples/tree_44.json --root-sep-mm 18 --voxel-mm 0.18 "
                    "--out stl/tree44_full.stl  (DATA.md)")
    truth, _ = truth_vessels(name)
    tree, result, tv = truth_tree_and_result(name, stl)
    mesh, _ = load_mesh(stl, "mm", strict=False)
    V, F = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    cl, warns = rt.centerline_ffr(tree, result)
    assert not warns, warns
    mp = rt.map_surface(V, F, cl)
    arr = rt.surface_values(mp, cl, result["pa_mean_mmhg"])
    lab, amb, s_true, root_cap = truth_labels(V, tv, truth["voxel_mm"])
    return dict(V=V, F=F, tv=tv, mp=mp, arr=arr, lab=lab, amb=amb, s_true=s_true,
                root_cap=root_cap, jz=junction_zone(V, tv), tree=tree, result=result)


def scores(c):
    names = [v["name"] for v in c["tv"]]
    want = np.array([c["mp"]["names"].index(names[k]) for k in c["lab"]])
    scored = ~c["amb"] & ~c["root_cap"]
    seg = c["mp"]["seg"]
    un = scored & (seg < 0)
    wrong = scored & (seg >= 0) & (seg != want)
    right = scored & (seg == want)
    exp = fake_ffr(c["lab"], c["s_true"])
    err = np.abs(c["arr"]["FFR"] - exp)
    jz = scored & c["jz"]
    return dict(n=int(scored.sum()), wrong=wrong.sum() / scored.sum(),
                unassigned=un.sum() / scored.sum(),
                wrong_junction=(wrong & jz).sum() / max(jz.sum(), 1), n_junction=int(jz.sum()),
                ffr_err_max=float(err[right].max()), ffr_err_p99=float(np.percentile(err[right], 99)),
                seams=int(c["amb"].sum()), root_cap=int(c["root_cap"].sum()),
                root_cap_nan=int((c["root_cap"] & (seg < 0)).sum()))


# ---------------------------------------------------------------- colour scale
def test_colour_scale_bands_and_sharp_breaks():
    P = {k: rt._hex_rgb(v) for k, v in rt.FFR_PALETTE.items()}
    assert np.allclose(rt.ffr_rgb(0.90), P["green"]) and np.allclose(rt.ffr_rgb(1.2), P["green"])
    assert np.allclose(rt.ffr_rgb(0.80), P["orange"])
    assert np.allclose(rt.ffr_rgb(0.7999999), P["red"], atol=1e-4)      # never orange
    assert np.allclose(rt.ffr_rgb(0.8999999), P["yellow"], atol=1e-4)   # never green
    assert np.allclose(rt.ffr_rgb(0.60), P["red_dark"])
    assert np.allclose(rt.ffr_rgb(0.30), P["red_dark"])                 # darkest below 0.60
    assert np.allclose(rt.ffr_rgb(0.85), (P["yellow"] + P["orange"]) / 2)
    assert np.allclose(rt.ffr_rgb(0.70), (P["red"] + P["red_dark"]) / 2)
    assert rt.ffr_rgb(None) is None and rt.ffr_rgb(float("nan")) is None
    assert rt.ffr_hex(0.95) == rt.FFR_PALETTE["green"]


def test_colour_table_bins_break_exactly_at_thresholds():
    lo, hi, rgb = rt.ffr_color_table()
    h = (hi - lo) / len(rgb)
    i80, i90 = round((0.80 - lo) / h), round((0.90 - lo) / h)
    assert abs(lo + i80 * h - 0.80) < 1e-12 and abs(lo + i90 * h - 0.90) < 1e-12
    for i, v in ((i80 - 1, 0.7999), (i80, 0.8001), (i90 - 1, 0.8999), (i90, 0.9001)):
        assert np.allclose(rgb[i], rt.ffr_rgb(v), atol=0.02)
    P = {k: rt._hex_rgb(v) for k, v in rt.FFR_PALETTE.items()}
    assert np.linalg.norm(rgb[i80 - 1] - P["red"]) < 0.01           # red side of 0.80
    assert np.linalg.norm(rgb[i90] - P["green"]) < 1e-12


# ---------------------------------------------------------------- centerline FFR
def test_node_values_reproduced_at_the_nodes_and_lesion_cuts():
    x = np.array([0.0, 1.0, 2.0, 2.0, 3.0])          # lesion cut at x = 2
    f = np.array([1.0, 0.98, 0.96, 0.80, 0.79])
    assert np.array_equal(rt.node_ffr_at([0, 1, 3], x, f), [1.0, 0.98, 0.79])
    assert rt.node_ffr_at(2.0, x, f)[0] == 0.80                     # at the cut: distal
    assert rt.node_ffr_at(2.0 - 1e-9, x, f)[0] == pytest.approx(0.96, abs=1e-7)
    assert rt.node_ffr_at(0.5, x, f)[0] == pytest.approx(0.99)
    assert np.array_equal(rt.node_ffr_at([-1, 5], x, f), [1.0, 0.79])  # clamped


def _real_pair():
    t, r = os.path.join(TREES, "_v_vmr0250.json"), os.path.join(TREES, "_v_vmr0250_ffr.json")
    if not (os.path.exists(t) and os.path.exists(r)):
        pytest.skip("trees/_v_vmr0250(.json, _ffr.json) not present")
    return json.load(open(t)), json.load(open(r))


def test_real_result_node_values_on_the_centerline():
    """vmr0250 (committed tree + its native solve): evaluated at the solver's own node
    positions, the centerline FFR is exactly the node FFR; on either side of each
    lesion cut it is the proximal / distal node value."""
    tree, res = _real_pair()
    cl, warns = rt.centerline_ffr(tree, res)
    assert set(cl) == set(res["centerline"])
    assert not warns, warns                      # arc length within 2 % for every vessel
    ncut = 0
    for n, c in cl.items():
        xn, fn = c["x_nodes_mm"], c["f_nodes"]
        cut = np.flatnonzero(np.diff(xn) == 0)
        ncut += len(cut)
        single = np.setdiff1d(np.arange(len(xn)), np.concatenate([cut, cut + 1]))
        assert np.array_equal(rt.node_ffr_at(xn[single], xn, fn), fn[single])
        for i in cut:
            assert rt.node_ffr_at(xn[i], xn, fn)[0] == fn[i + 1]
            assert rt.node_ffr_at(xn[i] - 1e-9, xn, fn)[0] == pytest.approx(fn[i], abs=1e-6)
        assert c["s_mm"][0] == 0 and c["s_mm"][-1] == pytest.approx(c["length_mm"], rel=1e-12)
        assert c["ffr"][0] == fn[0] and c["ffr"][-1] == fn[-1]
    assert ncut > 0                              # the case really has lesion cuts


def test_centerline_points_on_the_nodes_equal_node_values():
    xn = np.array([0.0, 3.0, 5.0, 5.0, 10.0])
    fn = np.array([1.0, 0.97, 0.95, 0.70, 0.68])
    pts = np.column_stack([[0.0, 1.5, 3.0, 4.0, 5.0, 7.5, 10.0], np.zeros(7), np.zeros(7)])
    tree = {"vessels": [{"name": "A", "parent": None, "length_cm": 1.0,
                         "radius_profile_cm": [0.1, 0.1], "_centerline_mm": pts.tolist()}]}
    res = {"centerline": {"A": {"x_cm": (xn / 10).tolist(), "ffr": fn.tolist()}}}
    cl, warns = rt.centerline_ffr(tree, res)
    assert not warns
    assert np.allclose(cl["A"]["ffr"], [1.0, 0.985, 0.97, 0.96, 0.70, 0.69, 0.68], atol=1e-12)
    assert cl["A"]["ffr"][0] == 1.0 and cl["A"]["ffr"][2] == 0.97 and cl["A"]["ffr"][-1] == 0.68


def test_arc_length_mismatch_is_warned():
    pts = [[0, 0, 0], [10.5, 0, 0]]                  # 5 % longer than length_cm
    tree = {"vessels": [{"name": "A", "parent": None, "length_cm": 1.0,
                         "radius_profile_cm": [0.1, 0.1], "_centerline_mm": pts}]}
    res = {"centerline": {"A": {"x_cm": [0, 1.0], "ffr": [1.0, 0.9]}}}
    cl, warns = rt.centerline_ffr(tree, res)
    assert len(warns) == 1 and "5.0 %" in warns[0]
    assert cl["A"]["s_mm"][-1] == pytest.approx(10.0)          # scaled onto length_cm
    tree["vessels"][0]["_centerline_mm"] = [[0, 0, 0], [10.15, 0, 0]]   # 1.5 %: no warning
    assert not rt.centerline_ffr(tree, res)[1]


# ---------------------------------------------------------------- surface mapping
@pytest.mark.parametrize("name", ["single", "rca44", "tree44_full"])
def test_surface_branch_assignment_and_values(name, tmp_path):
    c = map_case(name, tmp_path)
    s = scores(c)
    print(f"\n{name}: {len(c['V'])} vertices, scored {s['n']}, wrong {100 * s['wrong']:.3f} %,"
          f" junction zone wrong {100 * s['wrong_junction']:.2f} % of {s['n_junction']},"
          f" unassigned {100 * s['unassigned']:.3f} %, FFR err max {s['ffr_err_max']:.4f}"
          f" p99 {s['ffr_err_p99']:.4f}, seams {s['seams']},"
          f" root inlet cap {s['root_cap']} ({s['root_cap_nan']} NaN)")
    assert s["wrong"] <= MAX_WRONG
    assert s["wrong_junction"] <= MAX_WRONG_JUNCTION
    assert s["unassigned"] <= MAX_UNASSIGNED
    assert s["ffr_err_max"] <= MAX_FFR_ERR
    p = c["arr"]["pressure_mmHg"]
    ok = np.isfinite(c["arr"]["FFR"])
    assert np.allclose(p[ok], c["arr"]["FFR"][ok] * 90.0)
    assert np.all(np.isnan(p[~ok])) and np.all(c["arr"]["SegmentName"][~ok] == "")


def test_thin_branch_touching_a_thick_wall_does_not_take_it(tmp_path):
    """A thin vessel (r 0.5) running along, and touching, a thick one (r 2): the thick
    vessel's wall facing it must stay the thick vessel's (raw nearest-centerline
    distance gets this wrong)."""
    import trimesh
    thick = trimesh.creation.cylinder(radius=2.0, height=20, sections=64)
    thin = trimesh.creation.cylinder(radius=0.5, height=20, sections=32)
    thin.apply_translation([2.5, 0, 0])
    tree = {"vessels": [
        {"name": "THICK", "parent": None, "length_cm": 2.0, "radius_profile_cm": [0.2, 0.2],
         "_centerline_mm": [[0, 0, -10], [0, 0, 10]]},
        {"name": "THIN", "parent": None, "length_cm": 2.0, "radius_profile_cm": [0.05, 0.05],
         "_centerline_mm": [[2.5, 0, -10], [2.5, 0, 10]]}]}
    res = {"centerline": {"THICK": {"x_cm": [0, 2], "ffr": [0.95, 0.95]},
                          "THIN": {"x_cm": [0, 2], "ffr": [0.70, 0.70]}}}
    cl, _ = rt.centerline_ffr(tree, res)
    for m, want in ((thick, "THICK"), (thin, "THIN")):
        mp = rt.map_surface(m.vertices, m.faces, cl)
        side = np.abs(m.vertices[:, 2]) < 9.0                  # not the end caps
        got = np.array(mp["names"])[mp["seg"][side]]
        assert np.all(got == want), (want, np.unique(got, return_counts=True))
    # raw nearest-centerline distance would give the facing wall of THICK to THIN:
    v = thick.vertices[np.abs(thick.vertices[:, 2]) < 9]
    face = v[v[:, 0] > 1.9]
    assert np.all(np.abs(face[:, 0] - 2.5) < np.hypot(face[:, 0], face[:, 1]))


def test_aorta_behind_a_root_gets_no_branch():
    """A big sphere (aorta) with a coronary root leaving it: sphere vertices behind the
    root's first point are NaN, the vessel wall is assigned."""
    import trimesh
    ao = trimesh.creation.icosphere(subdivisions=4, radius=12.0)
    v = trimesh.creation.cylinder(radius=1.5, height=30, sections=48)
    v.apply_translation([0, 0, 12 + 15 - 1])
    m = trimesh.util.concatenate([ao, v])
    tree = {"vessels": [{"name": "R", "parent": None, "length_cm": 2.9,
                         "radius_profile_cm": [0.15, 0.15],
                         "_centerline_mm": [[0, 0, 12], [0, 0, 41]]}]}
    res = {"centerline": {"R": {"x_cm": [0, 2.9], "ffr": [1.0, 0.9]}}}
    cl, _ = rt.centerline_ffr(tree, res)
    mp = rt.map_surface(m.vertices, m.faces, cl)
    on_ao = np.arange(len(m.vertices)) < len(ao.vertices)
    assert np.all(mp["seg"][on_ao] < 0)
    side = ~on_ao & (m.vertices[:, 2] > 13) & (m.vertices[:, 2] < 40)
    assert np.all(mp["seg"][side] == 0)


# ---------------------------------------------------------------- state and cache
def _write_case(tmp_path, stl):
    tree, result, _ = truth_tree_and_result("rca44", stl)
    tp, rp = str(tmp_path / "case.json"), str(tmp_path / "case_ffr.json")
    json.dump(tree, open(tp, "w"))
    json.dump(result, open(rp, "w"))
    return tp, rp, tree, result


def test_missing_stl_and_no_stl_states(tmp_path):
    tp, rp, tree, result = _write_case(tmp_path, str(tmp_path / "moved_away.stl"))
    s = rt.surface_ffr(tp, rp)
    assert s["state"] == "stl_not_found" and s["stl"].endswith("moved_away.stl")
    assert not os.path.exists(rt.surface_cache_path(rp))
    tree.pop("_source_stl")
    json.dump(tree, open(tp, "w"))
    assert rt.surface_ffr(tp, rp)["state"] == "no_stl"
    # a located STL (override) works although the tree's path is gone
    s = rt.surface_ffr(tp, rp, stl_path=os.path.join(STL, "rca44.stl"))
    assert s["state"] == "ok" and s["stats"]["unassigned_fraction"] < 0.05


def test_cache_written_reused_and_invalidated(tmp_path):
    stl = os.path.join(STL, "rca44.stl")
    tp, rp, _, _ = _write_case(tmp_path, stl)
    a = rt.surface_ffr(tp, rp)
    cache = rt.surface_cache_path(rp)
    assert a["state"] == "ok" and not a["cached"] and cache == str(tmp_path / "case_surface_ffr.vtp")
    b = rt.surface_ffr(tp, rp)
    assert b["cached"]
    for k in ("FFR", "pressure_mmHg", "SegmentId", "distance_mm"):
        assert np.array_equal(a["arrays"][k], b["arrays"][k], equal_nan=True), k
    assert list(a["arrays"]["SegmentName"]) == list(b["arrays"]["SegmentName"])
    assert np.array_equal(a["faces"], b["faces"]) and np.allclose(a["vertices"], b["vertices"])
    assert b["names"] == a["names"]
    # a newer result -> rebuilt
    t = os.path.getmtime(cache)
    os.utime(rp, (t + 5, t + 5))
    assert not rt.surface_ffr(tp, rp)["cached"]
    # the file is a plain VTK XML PolyData with the documented point arrays
    from vtkmodules.vtkIOXML import vtkXMLPolyDataReader
    r = vtkXMLPolyDataReader()
    r.SetFileName(cache)
    r.Update()
    pd = r.GetOutput()
    names = {pd.GetPointData().GetArrayName(i) for i in range(pd.GetPointData().GetNumberOfArrays())}
    assert {"FFR", "pressure_mmHg", "SegmentName", "SegmentId", "distance_mm"} <= names
    assert pd.GetNumberOfPoints() == len(a["vertices"]) and pd.GetNumberOfCells() == len(a["faces"])


# ---------------------------------------------------------------- tree lines (Phase 2)
def test_tree_line_steps_at_a_lesion_cut():
    xn = np.array([0.0, 3.0, 5.0, 5.0, 10.0])
    fn = np.array([1.0, 0.97, 0.95, 0.70, 0.68])
    pts = np.column_stack([[0.0, 2.5, 5.0, 7.5, 10.0], np.zeros(5), np.zeros(5)])
    tree = {"vessels": [{"name": "A", "parent": None, "length_cm": 1.0,
                         "radius_profile_cm": [0.1, 0.1], "_centerline_mm": pts.tolist()}]}
    res = {"centerline": {"A": {"x_cm": (xn / 10).tolist(), "ffr": fn.tolist()}}}
    cl, _ = rt.centerline_ffr(tree, res)
    P, F = rt.line_with_cuts(cl["A"])
    assert len(P) == len(pts) + 2 and len(F) == len(P)
    x = P[:, 0]
    assert np.all(np.diff(x) >= 0)                          # still ordered along the vessel
    at = np.flatnonzero(np.isclose(x, 5.0))
    assert F[at[0]] == 0.95 and F[at[-1]] == 0.70           # proximal then distal at the cut
    assert np.all(F[x < 5.0] > 0.94) and np.all(F[x > 5.0] < 0.71)


def test_tree_lines_real_result_endpoints():
    tree, res = _real_pair()
    lines, warns = rt.tree_lines(os.path.join(TREES, "_v_vmr0250.json"), res)
    assert not warns and set(lines) == set(res["centerline"])
    for n, (P, F) in lines.items():
        fn = res["centerline"][n]["ffr"]
        assert F[0] == fn[0] and F[-1] == fn[-1] and len(P) == len(F)
        ncut = int(np.sum(np.diff(res["centerline"][n]["x_cm"]) == 0))
        v = next(v for v in tree["vessels"] if v["name"] == n)
        assert len(P) == len(v["_centerline_mm"]) + 2 * ncut


def test_legend_uses_the_shared_scale():
    h = rt.ffr_legend_html("Pd/Pa")
    assert h.startswith("Pd/Pa") and "green" in h and "yellow" in h and "red" in h
    for v in (0.95, 0.85, 0.79):
        assert rt.ffr_hex(v) in h


# ---------------------------------------------------------------- surface view helpers (Phase 3)
def test_tree_stl_and_no_stl_option(tmp_path):
    p = tmp_path / "t.json"
    json.dump({"vessels": []}, open(p, "w"))
    assert rt.tree_stl(str(p)) == (None, "mm")          # synthetic tree: option disabled
    json.dump({"_source_stl": "x.stl", "_units": "cm", "vessels": []}, open(p, "w"))
    assert rt.tree_stl(str(p)) == ("x.stl", "cm")
    ex = os.path.join(ROOT, "examples", "tree_1.json")
    assert rt.tree_stl(ex)[0] is None


def test_branch_faces_and_branch_under_a_click():
    F = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4]])
    seg = np.array([0, 0, 1, 1, -1])
    assert np.array_equal(rt.branch_faces(F, seg, 0), [[0, 1, 2]])
    assert np.array_equal(rt.branch_faces(F, seg, 1), [[1, 2, 3], [2, 3, 4]])
    names = ["A", "B"]
    assert rt.branch_at([0, 1, 2], (0.1, 0.1, 0), seg, names) == "A"   # nearest vertex 0
    assert rt.branch_at([0, 1, 2], (0.1, 0.8, 0), seg, names) == "B"   # nearest vertex 2
    assert rt.branch_at([2, 3, 4], (0.1, 0.1, 0), seg, names) == "B"
    assert rt.branch_at([2, 3, 4], (0.1, 0.8, 0), seg, names) is None  # on the aorta


# ---------------------------------------------------------------- hover probe (Phase 4)
def test_probe_point_interpolates_and_never_mixes_branches():
    ffr = np.array([0.90, 0.80, 0.70, np.nan])
    dist = np.array([0.0, 10.0, 20.0, 5.0])
    r = rt.probe_point([0, 1, 2], [0.2, 0.3, 0.5], ffr, dist)
    assert r[0] == pytest.approx(0.2 * 0.9 + 0.3 * 0.8 + 0.5 * 0.7)
    assert r[1] == pytest.approx(0.3 * 10 + 0.5 * 20) and r[2] is None
    assert rt.probe_point([0, 1], [1.0, 0.0], ffr, dist)[0] == 0.90     # at a node: exact
    seg = np.array([0, 0, 1, -1])
    r = rt.probe_point([0, 1, 2], [0.5, 0.3, 0.2], ffr, dist, seg)       # seam: branch 0 only
    assert r[2] == 0 and r[0] == pytest.approx((0.5 * 0.9 + 0.3 * 0.8) / 0.8)
    assert rt.probe_point([2, 3, 0], [0.1, 0.8, 0.1], ffr, dist, seg) is None   # aorta
    assert rt.probe_point([3, 3, 3], [0.3, 0.3, 0.4], ffr, dist) is None        # NaN


def test_probe_text_uses_the_runs_pressure():
    t = rt.probe_text("FFR", 0.8734, 90.556, "LAD_prox", 12.44)
    assert t == "FFR 0.873 · 79.1 mmHg\nLAD_prox · 12.4 mm along"
    assert rt.probe_text("Pd/Pa", 0.95, None, "LM", 1.0).startswith("Pd/Pa 0.950\n")


def test_line_distances_match_the_drawn_points():
    tree, res = _real_pair()
    tp = os.path.join(TREES, "_v_vmr0250.json")
    lines, _ = rt.tree_lines(tp, res)
    dist = rt.tree_line_distances(tp, res)
    for n, (P, F) in lines.items():
        d = dist[n]
        assert len(d) == len(P) and d[0] == 0 and np.all(np.diff(d) >= 0)
        xn = np.asarray(res["centerline"][n]["x_cm"]) * 10
        # every drawn point's FFR is the node FFR at its own distance (cut pairs aside)
        cut = np.isin(np.round(d, 9), np.round(xn[np.flatnonzero(np.diff(xn) == 0)], 9))
        assert np.allclose(rt.node_ffr_at(d[~cut], xn, res["centerline"][n]["ffr"]), F[~cut],
                           atol=1e-12)


def test_probe_reads_the_solver_value_across_a_lesion_cut():
    """A triangle straddling a cut (corners 0.95 proximal, 0.70 distal): the probe
    interpolates distance and reads the node FFR there, never a blend like 0.825."""
    xn = np.array([0.0, 5.0, 5.0, 10.0])
    fn = np.array([1.0, 0.95, 0.70, 0.68])
    ffr = np.array([0.96, 0.70, 0.70])                 # corner values as mapped
    dist = np.array([4.0, 6.0, 6.0])
    hit = rt.probe_point([0, 1, 2], [0.7, 0.2, 0.1], ffr, dist)          # distance 4.6
    assert hit[1] == pytest.approx(4.6)
    v = rt.probe_at_nodes(hit, xn, fn)[0]
    assert v == pytest.approx(1.0 - 0.05 * 4.6 / 5.0)                  # proximal side
    hit = rt.probe_point([0, 1, 2], [0.2, 0.4, 0.4], ffr, dist)          # distance 5.6
    assert rt.probe_at_nodes(hit, xn, fn)[0] == pytest.approx(0.70 - 0.02 * 0.6 / 5.0)
    assert rt.probe_at_nodes(None, xn, fn) is None
    t = rt.node_table({"centerline": {"A": {"x_cm": [0, 0.5], "ffr": [1, 0.9]}}})
    assert np.array_equal(t["A"][0], [0, 5.0]) and np.array_equal(t["A"][1], [1, 0.9])
