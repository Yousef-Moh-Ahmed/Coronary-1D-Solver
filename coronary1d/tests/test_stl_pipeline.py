"""stlprep: STL -> Voronoi/Eikonal centerlines -> named DAG -> solver tree.

The meshes are synthetic but anatomically oriented (RAS) with known ground truth
(stlprep/synthetic.py): a left tree (LM -> LAD with D1, D2 and a 50% lesion; LCx with
OM1) and a right tree (RCA with AM1 and a PDA at the crux), as two separate bodies, and
again joined to an aortic root. Pipelines run with refine=False (no tangent-tilt search)
to keep the module at about a minute; refinement changes radii by ~0.4 percentage
points and touches none of the topology or naming asserted here.

    pytest tests/test_stl_pipeline.py          # or: pytest -m stlprep
"""
import copy
import json

import networkx as nx
import numpy as np
import pytest

from stlprep import Config, WatertightMeshError, run
from stlprep.centerline import arclength
from stlprep.mesh import boundary_loops, load_mesh
from stlprep.naming import label_graph
from stlprep.synthetic import build_mesh, coronary_layout

pytestmark = pytest.mark.stlprep

LEFT = {"LM", "LAD_prox", "LAD_mid", "LAD_dist", "D1", "D2", "LCx_prox", "LCx_dist", "OM1"}
RIGHT = {"RCA_prox", "RCA_mid", "RCA_dist", "AM1", "PDA"}
PRIMARY = ("LM", "LAD", "LCx", "RCA")
N_OUTLETS = 8                    # LAD, D1, D2, LCx, OM1, RCA, AM1, PDA


def _case(tmp_path_factory, aorta, ends="open"):
    tmp = tmp_path_factory.mktemp(f"{'aorta' if aorta else 'trees'}_{ends}")
    mesh, truth = build_mesh(coronary_layout(aorta=aorta), ends=ends)
    stl = str(tmp / "synth.stl")
    mesh.export(stl)
    res = run(stl, Config(units="mm", refine=False), out_dir=str(tmp), stem="synth",
              log=lambda *a: None)
    return res, truth, stl


@pytest.fixture(scope="module")
def trees(tmp_path_factory):
    return _case(tmp_path_factory, aorta=False)


@pytest.fixture(scope="module")
def aorta(tmp_path_factory):
    return _case(tmp_path_factory, aorta=True)


@pytest.fixture(scope="module")
def rounded(tmp_path_factory):
    """Closed, rounded ends (a segmentation export): must be opened automatically."""
    return _case(tmp_path_factory, aorta=False, ends="rounded")


@pytest.fixture(scope="module")
def flat(tmp_path_factory):
    """Closed with planar caps, aorta included (a SimVascular / VMR model)."""
    return _case(tmp_path_factory, aorta=True, ends="flat")


CASES = ["trees", "aorta", "rounded", "flat"]


def _res(request, name):
    return request.getfixturevalue(name)[0]


def coronary(G):
    return [(u, v, d) for u, v, d in G.edges(data=True) if d["region"] == "coronary"]


# ------------------------------------------------------------------ phase 2: mesh
def test_closed_non_vessel_is_refused():
    """A closed surface with no vessel end anywhere (a sphere) is refused, not guessed."""
    import trimesh
    with pytest.raises(WatertightMeshError, match="no vessel end could be found"):
        run(trimesh.creation.icosphere(radius=10.0, subdivisions=4), Config(units="mm"),
            log=lambda *a: None)


@pytest.mark.parametrize("case,caps,cuts", [("trees", 0, 0), ("rounded", 0, 10),
                                            ("flat", 10, 0)])
def test_closed_ends_are_opened_automatically(request, case, caps, cuts):
    """No third-party clipping: flat caps are deleted, rounded ends are cut at the
    start of their tube, and an already-open mesh is left alone."""
    rep = _res(request, case).mesh_report.auto_open
    assert len(rep["flat_caps"]) == caps
    assert len(rep["cut_tips"]) == cuts
    loops = _res(request, case).loops
    assert len(loops) == 2 + N_OUTLETS


def test_flat_caps_keep_their_exact_radius(flat):
    """A deleted cap's rim IS the model's inlet/outlet: radii come back unchanged."""
    got = sorted(round(L.radius, 2) for L in flat[0].loops)
    truth = sorted([0.75, 0.75, 0.8, 0.8, 0.8, 1.05, 1.05, 1.25, 12.0, 12.0])
    assert np.allclose(got, truth, atol=0.03), got


def test_cleaning_merges_stl_duplicates(trees):
    rep = trees[0].mesh_report
    assert rep.merged_vertices > 0                 # an STL repeats every corner
    assert rep.non_manifold_edges == 0


def test_loops_without_aorta(trees):
    loops = trees[0].loops
    assert not trees[0].has_aorta
    assert sorted(L.role for L in loops) == ["inlet"] * 2 + ["outlet"] * N_OUTLETS
    for L in loops:
        same = [M for M in loops if M.component == L.component]
        if L.role == "inlet":                       # largest loop of its own body
            assert L.area == max(M.area for M in same)
        assert np.isclose(np.linalg.norm(L.normal), 1.0)


@pytest.mark.parametrize("case", ["aorta", "flat"])
def test_loops_with_aorta(request, case):
    aorta = (_res(request, case),)
    loops = aorta[0].loops
    assert aorta[0].has_aorta
    roles = sorted(L.role for L in loops)
    assert roles == ["aortic_inlet", "aortic_outlet"] + ["outlet"] * N_OUTLETS
    ao = sorted((L for L in loops if L.role.startswith("aortic")), key=lambda L: -L.area)
    assert ao[0].area >= max(L.area for L in loops)
    assert all(L.radius < 2.0 for L in loops if L.role == "outlet")


def test_loop_normals_point_out_of_the_vessel(trees):
    mesh, _ = load_mesh(trees[2], "mm")
    # 2r into the lumen the nearest wall is ~r away; 2r out past the hole the nearest
    # surface is the rim, ~sqrt(5) r away. A flipped normal swaps the two.
    for L in boundary_loops(mesh):
        d_in = np.linalg.norm(mesh.vertices - (L.centroid - 2 * L.radius * L.normal), axis=1)
        d_out = np.linalg.norm(mesh.vertices - (L.centroid + 2 * L.radius * L.normal), axis=1)
        assert d_out.min() > 1.5 * d_in.min(), L.index


# ------------------------------------------------------------------ profiles
@pytest.mark.parametrize("case", CASES)
def test_arclength_monotonic_and_radii_positive(request, case):
    G = _res(request, case).graph
    for u, v, d in G.edges(data=True):
        s = d["s"]
        assert s[0] == 0.0
        assert np.all(np.diff(s) > 0), d["name"]
        assert np.isclose(s[-1], d["length_mm"])
        assert np.isclose(s[-1], arclength(d["pts"])[-1], rtol=1e-6)
        assert np.all(np.isfinite(d["r_mis"])) and np.all(d["r_mis"] > 0), d["name"]
    for u, v, d in coronary(G):
        for k in ("r_solver", "r_ref"):
            assert np.all(np.isfinite(d[k])) and np.all(d[k] > 0), (d["name"], k)


@pytest.mark.parametrize("case", CASES)
def test_solver_radius_is_slice_based_and_plausible(request, case):
    """Every coronary profile comes from perpendicular slices, and no slice through a
    junction leaks into it (that read side branches as 2.5 mm before the overlap test)."""
    for u, v, d in coronary(_res(request, case).graph):
        if d["name"] != "LM":                      # short trunk: may be mostly junction
            assert d["radius_source"] == "slice", d["name"]
            assert np.isfinite(d["r_slice"]).mean() > 0.4, d["name"]
        assert d["r_solver"].max() < 1.25 * max(d["r_prox"], d["r_dist"]), d["name"]


def test_stenosis_throat_against_truth(trees):
    """50% lesion on the LAD: true throat 0.699 mm (stlprep/synthetic.py)."""
    res, truth, _ = trees
    true_min = min(truth["LAD"]["radius"])
    lad = [d for _, _, d in coronary(res.graph) if d["trunk"] == "LAD"]
    r_min = min(d["r_solver"].min() for d in lad)
    assert abs(r_min / true_min - 1.0) < 0.10, (r_min, true_min)
    # and the throat is a focal dip, not a smoothing artefact spread over the vessel
    mid = next(d for d in lad if d["name"] == "LAD_mid")
    assert np.median(mid["r_solver"]) > 1.5 * mid["r_solver"].min()


# ------------------------------------------------------------------ topology
@pytest.mark.parametrize("case", CASES)
def test_topology_continuity(request, case):
    res = _res(request, case)
    G = res.graph
    assert nx.is_directed_acyclic_graph(G)
    roots = [n for n in G if G.in_degree(n) == 0]
    assert all(G.nodes[n]["kind"] in ("inlet", "aortic_inlet") for n in roots)
    reach = set().union(*(nx.descendants(G, r) | {r} for r in roots))
    assert reach == set(G.nodes), "orphan nodes / edges not reachable from an inlet"

    for n, nd in G.nodes(data=True):
        ins, outs = list(G.in_edges(n)), list(G.out_edges(n))
        if nd["kind"] in ("inlet", "aortic_inlet"):
            assert not ins and len(outs) == 1
        elif nd["kind"] in ("outlet", "aortic_outlet"):
            assert len(ins) == 1 and not outs
        elif nd["kind"] == "junction":
            assert len(ins) == 1 and len(outs) >= 2, (n, len(ins), len(outs))
        elif nd["kind"] == "ostium":
            assert len(ins) == 1 and len(outs) == 1
        else:
            pytest.fail(f"unknown node kind {nd['kind']}")
        # exact node-ID AND coordinate matching at every junction
        for e in ins:
            assert np.array_equal(G.edges[e]["pts"][-1], nd["xyz"])
        for e in outs:
            assert np.array_equal(G.edges[e]["pts"][0], nd["xyz"])

    # every open loop is used exactly once, with a matching boundary tag
    loop_role = {L.index: L.role for L in res.loops}
    used = [nd["loop"] for _, nd in G.nodes(data=True) if nd["loop"] is not None]
    assert sorted(used) == sorted(loop_role)
    for _, nd in G.nodes(data=True):
        if nd["loop"] is not None:
            assert loop_role[nd["loop"]] == nd["kind"]


@pytest.mark.parametrize("case", CASES)
def test_solver_export(request, case):
    from coronary1d import Params, load_tree
    from coronary1d.geometry import validate_tree
    from coronary1d.network import Network

    res = _res(request, case)
    tree = json.load(open(res.paths["tree"]))
    for k in ("_source_stl", "_units", "_args", "_generated"):
        assert k in tree, f"missing provenance {k}"
    V = tree["vessels"]
    roots = validate_tree(V)
    by = {v["name"]: v for v in V}
    assert sorted(roots) == ["LM", "RCA_prox"]         # inlet BC at the two ostia
    assert not any(n.startswith(("Aorta", "Ostium")) for n in by)
    kids = {v["parent"] for v in V}
    assert sum(1 for n in by if n not in kids) == N_OUTLETS   # outlet BC per loop
    for v in V:
        assert len(v["radius_profile_cm"]) == len(v["_centerline_mm"])
        if v["parent"]:
            assert v["_centerline_mm"][0] == by[v["parent"]]["_centerline_mm"][-1]
            assert v["_proximal_node"] == by[v["parent"]]["_distal_node"]
    par = Params(taper_grad_len=2e-3)
    net = Network(load_tree(res.paths["tree"], par), par)
    assert len(net.terminals) == N_OUTLETS
    bif = [j for j in net.junctions if j["kind"] == "bif"]
    assert len(bif) == 6                                # 4 left + 2 right bifurcations


@pytest.mark.parametrize("case", CASES)
def test_vtp_has_labels_and_radii(request, case):
    import vtk
    res = _res(request, case)
    r = vtk.vtkXMLPolyDataReader()
    r.SetFileName(res.paths["vtp"])
    r.Update()
    poly = r.GetOutput()
    assert poly.GetNumberOfCells() == res.graph.number_of_edges()
    for k in ("Radius", "MaximumInscribedSphereRadius", "SliceRadius", "Abscissa"):
        assert poly.GetPointData().GetArray(k) is not None, k
    names = poly.GetCellData().GetAbstractArray("Name")
    got = {names.GetValue(i) for i in range(names.GetNumberOfValues())}
    assert got == {d["name"] for _, _, d in res.graph.edges(data=True)}


# ------------------------------------------------------------------ naming
@pytest.mark.parametrize("case", CASES)
def test_anatomical_names(request, case):
    G = _res(request, case).graph
    names = [d["name"] for _, _, d in coronary(G)]
    assert len(names) == len(set(names)), "duplicate names"
    assert set(names) == LEFT | RIGHT
    meta = G.graph["labels"]
    assert meta["labeling"] == "anatomical"
    assert meta["dominance"] == "Right-Dominant"


@pytest.mark.parametrize("case", CASES)
def test_naming_invariants(request, case):
    G = _res(request, case).graph
    parent = {}
    for u, v, d in coronary(G):
        ps = [G.edges[p, u] for p in G.predecessors(u) if G.edges[p, u]["region"] == "coronary"]
        parent[d["name"]] = ps[0]["name"] if ps else None
    trunk_of = {d["name"]: d["trunk"] for _, _, d in coronary(G)}

    def ancestors(n):
        out = []
        while parent[n]:
            n = parent[n]
            out.append(n)
        return out

    assert parent["LM"] is None and parent["RCA_prox"] is None
    assert parent["LAD_prox"] == "LM" and parent["LCx_prox"] == "LM"   # LM precedes both
    for n in trunk_of:
        if trunk_of[n] in ("LAD", "LCx", "D1", "D2", "OM1"):
            assert "LM" in ancestors(n)
        if trunk_of[n] in ("AM1", "PDA"):
            assert "RCA_prox" in ancestors(n) and "LM" not in ancestors(n)
    for n in ("D1", "D2"):
        assert trunk_of[parent[n]] == "LAD"
    assert trunk_of[parent["OM1"]] == "LCx"
    assert trunk_of[parent["AM1"]] == "RCA" and trunk_of[parent["PDA"]] == "RCA"
    # sequential side branches: D1 proximal of D2
    s = {}
    for n in ("D1", "D2"):
        e = next((u, v) for u, v, d in coronary(G) if d["name"] == n)
        s[n] = nx.shortest_path_length(G.to_undirected(), e[0],
                                       next(x for x in G if G.in_degree(x) == 0
                                            and nx.has_path(G, x, e[0])))
    assert s["D1"] < s["D2"]
    # one trunk per primary vessel: its segments form a single chain
    for t in PRIMARY:
        segs = [(u, v) for u, v, d in coronary(G) if d["trunk"] == t]
        sub = G.edge_subgraph(segs)
        assert nx.is_weakly_connected(sub)
        assert all(sub.out_degree(n) <= 1 for n in sub)


def _transformed(G, fn):
    """Copy of G with every coordinate and direction mapped through fn (linear)."""
    H = copy.deepcopy(G)
    for _, d in H.nodes(data=True):
        d["xyz"] = fn(d["xyz"])
    for _, _, d in H.edges(data=True):
        d["pts"] = fn(d["pts"])
        d["v_prox"], d["v_dist"] = fn(d["v_prox"]), fn(d["v_dist"])
        for k in ("name", "trunk", "role"):
            d.pop(k, None)
    return H


def _names(G):
    return {d["eid"]: d["name"] for _, _, d in G.edges(data=True)}


@pytest.mark.parametrize("case", CASES)
def test_lps_input_gives_the_same_names(request, case):
    res = _res(request, case)
    flip = lambda x: np.asarray(x) * np.array([-1.0, -1.0, 1.0])      # noqa: E731  RAS->LPS
    H = _transformed(res.graph, flip)
    axis = None
    if res.has_aorta:
        axis = np.vstack([d["pts"] for _, _, d in H.edges(data=True) if d["region"] == "aorta"])
    label_graph(H, "LPS", aorta_axis=axis)
    assert _names(H) == _names(res.graph)
    assert H.graph["labels"]["dominance"] == "Right-Dominant"


def test_unoriented_never_uses_anatomical_names(trees):
    rng = np.random.default_rng(7)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    H = _transformed(trees[0].graph, lambda x: np.asarray(x) @ Q.T + 40.0)
    meta = label_graph(H, "unoriented")
    names = [d["name"] for _, _, d in H.edges(data=True)]
    assert all(n.startswith("Tree") for n in names)
    assert len(names) == len(set(names))
    assert {"Tree1_Root", "Tree2_Root", "Tree1_Main1", "Tree1_Branch1"} <= set(names)
    assert meta["labeling"] == "topological" and meta["dominance"] is None
    assert any("NOT anatomical" in w for w in meta["warnings"])
    anatomical = {"LM", "LAD", "LCx", "RCA", "PDA", "D1", "OM1", "AM1"}
    assert not any(n.split("_")[0] in anatomical for n in names)


def test_ambiguous_orientation_withholds_anatomical_names(trees):
    """Squash x and y to nothing: left/right and anterior/posterior become unreadable,
    so RAS labelling must fall back to topological names rather than guess."""
    H = _transformed(trees[0].graph,
                     lambda x: np.asarray(x) * np.array([1e-3, 1e-3, 1.0]))
    meta = label_graph(H, "RAS")
    assert meta["labeling"] == "topological"
    assert any("withheld" in w for w in meta["warnings"])


def test_continuation_prefers_larger_straighter_child(trees):
    """Murray share + alignment: at every LAD/LCx/RCA bifurcation the continuing child
    is the trunk segment, and it is the larger one."""
    G = trees[0].graph
    by_eid = {d["eid"]: (u, v) for u, v, d in G.edges(data=True)}
    for b in G.graph["labels"]["bifurcations"]:
        par = G.edges[by_eid[b["parent_eid"]]]
        if par["trunk"] not in ("LAD", "LCx", "RCA"):
            continue
        cont = G.edges[by_eid[b["continuation_eid"]]]
        assert cont["trunk"] == par["trunk"]
        assert cont["r_prox"] == max(G.edges[by_eid[c]]["r_prox"] for c in b["children_eid"])
        assert b["murray_ratio"] is not None and 0.5 < b["murray_ratio"] < 2.0


# ------------------------------------------------------------------ real anatomy
# Committed VMR / SimVascular meshes, all CAPPED. Each case is what used to need manual
# clipping in third-party software; skipped if the file is absent.
import os  # noqa: E402

REAL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _real(rel):
    p = os.path.join(REAL, rel)
    if not os.path.exists(p):
        pytest.skip(f"{rel} not present")
    return p


def test_real_vmr0069_caps_and_names(tmp_path):
    """Flat SimVascular caps found = the 7 cap files of the 3D model (radii from
    mesh-complete/mesh-surfaces/*.vtp, mm); coronaries named against cap names."""
    res = run(_real("stl/vmr0069.stl"), Config(units="cm", refine=False),
              log=lambda *a: None)
    assert len(res.mesh_report.auto_open["flat_caps"]) == 7
    assert not res.mesh_report.auto_open["cut_tips"]
    got = sorted(L.radius for L in res.loops)
    assert np.allclose(got, [0.54, 0.59, 0.79, 3.68, 4.79, 5.24, 9.44], atol=0.05), got
    names = {d["name"] for _, _, d in coronary(res.graph)}
    assert names == {"LM", "LAD", "LCx", "RCA"}
    # rca_br1 (r 0.59 cm-cap) ends the RCA; lca_br1/2 end the LM's two branches
    G = res.graph
    rca_end = next(v for u, v, d in coronary(G) if d["name"] == "RCA")
    assert abs(next(L for L in res.loops if L.index == G.nodes[rca_end]["loop"]).radius
               - 0.59) < 0.05


def test_real_rca44_rounded_ends():
    """Marching-cubes mesh of a known 3-vessel tree (ground truth: 3 ends): its
    hundreds of flat staircase patches must NOT be taken for caps."""
    res = run(_real("stl/rca44.stl"), Config(units="mm", refine=False),
              log=lambda *a: None)
    assert not res.mesh_report.auto_open["flat_caps"]
    assert len(res.loops) == 3
    assert len(list(coronary(res.graph))) == 3


def test_real_vmr0250_coarse_cad_mesh():
    """0.42 mm edges, sub-mm vessels, pointed CAD ends: every body must open into a
    usable tree (the band-sampled ring test found no end at all here)."""
    res = run(_real("stl/vmr0250.stl"), Config(units="mm", refine=False),
              log=lambda *a: None)
    assert len(res.mesh_report.auto_open["cut_tips"]) >= 7
    assert sorted({L.component for L in res.loops}) == [0, 1]
    assert sum(L.role == "inlet" for L in res.loops) == 2


def test_reference_ignores_aneurysms_but_not_stenoses():
    """Healthy reference = upper envelope, EXCEPT aneurysmal samples (>= 1.5x the median
    trend), which would otherwise turn the vessel's own calibre into a severe lesion
    (VMR 0069, Kawasaki: 66-82% false lesions and an unstable solve)."""
    from stlprep.topology import ectatic_mask, stl_to_tree
    stt = stl_to_tree()
    s = np.linspace(0.0, 40.0, 161)
    base = 1.0 * np.exp(-s / 80.0)
    bump = lambda c, w: np.exp(-0.5 * ((s - c) / w) ** 2)
    aneur = base * (1 + 2.5 * bump(8.0, 2.0) + 1.5 * bump(25.0, 1.5))
    sten = base * (1 - 0.5 * bump(20.0, 1.5))
    m = ectatic_mask(s, aneur)
    assert m[np.argmin(abs(s - 8.0))] and m[np.argmin(abs(s - 25.0))]   # both sacs
    assert not m[(s < 2.0) | (s > 33.0)].any()                         # healthy ends
    ref = stt.robust_taper_log(s[~m], aneur[~m])(s)
    assert np.allclose(ref, base, rtol=0.05), (ref.max(), base.max())
    assert not ectatic_mask(s, sten).any()          # a stenosis is not an aneurysm
    assert not ectatic_mask(s, base).any()


def _arc(Rc, pitch, turns, n=300):
    t = np.linspace(0, 2 * np.pi * turns, n)
    return np.column_stack([Rc * np.cos(t), Rc * np.sin(t), pitch * t / (2 * np.pi)])


@pytest.mark.parametrize("shape", ["uturn_Rc3r", "helix_twisted", "s_curve"])
def test_curved_or_twisted_healthy_vessel_has_no_lesion(shape, tmp_path):
    """A bend or a twist is not a stenosis. Constant-radius tubes, bent tighter than any
    coronary (U-turn at 3r; helix with torsion; S-curve), from a CLOSED mesh: the radius
    must come back flat and the SOLVER's lesion detector must find nothing.
    (Building these, a self-crossing test tube once read 2.6 mm for 1.5 -- the slices cut
    both arms. Keep test paths free of self-intersection.)"""
    from coronary1d.geometry import load_tree
    from coronary1d.params import Params
    r = 1.5
    P = {"uturn_Rc3r": _arc(3 * r, 0.0, 0.5),
         "helix_twisted": _arc(4 * r, 4 * r, 1.4),
         "s_curve": np.column_stack([np.linspace(0, 60, 300),
                                     6.0 * np.sin(2 * np.pi * np.linspace(0, 60, 300) / 25),
                                     np.zeros(300)])}[shape]
    t0 = (P[1] - P[0]) / np.linalg.norm(P[1] - P[0])
    t1 = (P[-1] - P[-2]) / np.linalg.norm(P[-1] - P[-2])
    P = np.vstack([P[0] - t0 * np.linspace(10, 0.5, 8)[:, None], P,
                   P[-1] + t1 * np.linspace(0.5, 10, 8)[:, None]])
    mesh, _ = build_mesh({"V": dict(points=P, r0=r, r1=r, parent=None, sten=None)},
                         voxel=0.25, ends="rounded")
    res = run(mesh, Config(units="mm", coord_system="unoriented", refine=False),
              out_dir=str(tmp_path), stem=shape, log=lambda *a: None)
    tree = json.load(open(res.paths["tree"]))
    assert len(tree["vessels"]) == 1
    rr = np.array(tree["vessels"][0]["radius_profile_cm"]) * 10
    assert np.all(np.abs(rr / r - 1) < 0.05), (rr.min(), rr.max())
    V = load_tree(res.paths["tree"], Params(taper_grad_len=2e-3))
    assert not any(v.stenoses for v in V.values())


def test_seed_ignores_stray_medial_vertex():
    """A stray isolated medial vertex nearer the cap than the lumen's medial line must
    not be taken as the outlet seed (VMR 0172: two caps reported 'not connected'), but a
    cap the main component never reaches still raises."""
    from types import SimpleNamespace as NS
    from scipy.sparse import coo_matrix
    import stlprep.centerline as cl
    line = np.c_[np.zeros(20), np.zeros(20), np.linspace(0.0, 19.0, 20)]
    stray = np.array([[0.1, 0.0, 19.95]])        # 0.11 mm from the seed target, line 1 mm
    C = np.vstack([line, stray])
    R = np.full(len(C), 1.0)
    i = np.arange(19)
    G = coo_matrix((np.ones(19), (i, i + 1)), shape=(len(C), len(C))).tocsr()
    inlet = NS(centroid=np.array([0, 0, -0.5]), normal=np.array([0, 0, -1.0]), radius=1.0,
               index=0)
    out = NS(centroid=np.array([0, 0, 20.5]), normal=np.array([0, 0, 1.0]), radius=1.0,
             index=1)
    (L, pts), = cl.minimal_paths(C, R, G, inlet, [out])
    assert len(pts) == 20 + 2 and not np.any(np.all(pts == stray[0], axis=1))
    lost = NS(centroid=np.array([10.0, 0, 20.5]), normal=np.array([0, 0, 1.0]),
              radius=1.0, index=2)
    with pytest.raises(cl.CenterlineError):
        cl.minimal_paths(C, R, G, inlet, [lost])


@pytest.mark.parametrize("offset", [0.0, 400.0])
@pytest.mark.parametrize("flip", [False, True])
def test_outward_sign_open_tube_far_from_origin(offset, flip):
    """Lumen orientation of an open tube (both ends cut) must not depend on where it sits:
    VMR 3D surfaces lie ~400 mm from the origin, where the old cap-normal fan rule read
    0172's inward normals as outward and built the medial axis outside the lumen."""
    import trimesh
    import stlprep.centerline as cl
    from stlprep.mesh import boundary_loops
    tube = trimesh.creation.cylinder(radius=1.5, height=20.0, sections=48)
    keep = np.abs(tube.face_normals[:, 2]) < 0.5               # drop the two end caps
    tube = trimesh.Trimesh(tube.vertices, tube.faces[keep], process=True)
    tube.apply_translation([offset, -0.7 * offset, 0.5 * offset])
    if flip:
        tube = trimesh.Trimesh(tube.vertices, tube.faces[:, ::-1], process=True)
    loops = boundary_loops(tube)
    assert len(loops) == 2
    s = cl._outward_sign(tube, np.arange(len(tube.vertices)), loops)
    assert s == (-1.0 if flip else 1.0)


def test_long_ectatic_runs_are_aneurysms():
    """Only ectatic runs longer than the limit are kept as measured lumen (a junction
    flare is refilled, an aneurysm is not: VMR 0173 LAD_prox became a 0.48 mm throat)."""
    from stlprep.topology import _long_runs
    s = np.arange(40.0)
    m = np.zeros(40, bool)
    m[2:5] = True        # 2 mm run: flare
    m[20:35] = True      # 14 mm run: aneurysm
    out = _long_runs(s, m, 6.0)
    assert not out[2:5].any() and out[20:35].all() and out.sum() == 15


def test_aortic_stump_inlet_is_cut_at_the_ostium(tmp_path):
    """A left tree fed from a closed aortic-root bulb cut open ONCE (the Carson 2019 FFR
    benchmark surfaces): no aortic outlet, so 'aorta absent', but the inlet loop is
    aortic in calibre. The bulb must not be exported: the tree has to start at the
    ostium with a coronary calibre, as with a full aorta."""
    import json
    from stlprep.synthetic import _polyline
    V = {k: v for k, v in coronary_layout(aorta=False, stenosis=0).items()
         if k in ("LM", "LAD", "LCx", "D1")}
    lm0 = V["LM"]["points"][0]
    V["Bulb"] = dict(points=_polyline(lm0 + (14.0, 0, 0), lm0 + (1.0, 0, 0)),
                     r0=7.0, r1=7.0, parent=None, sten=None)
    V["LM"] = dict(V["LM"], points=np.vstack([lm0 + (1.0, 0, 0), V["LM"]["points"]]),
                   parent="Bulb")
    mesh, _ = build_mesh(V)          # opens the bulb's start and every distal end
    stl = str(tmp_path / "stump.stl")
    mesh.export(stl)
    res = run(stl, Config(units="mm", refine=False), out_dir=str(tmp_path), stem="s",
              log=lambda *a: None)
    assert not res.has_aorta
    items = json.load(open(res.paths["tree"]))["vessels"]
    roots = [v for v in items if not v.get("parent")]
    assert len(roots) == 1
    r = np.asarray(roots[0]["radius_profile_cm"]) * 10
    assert r.max() < 3.0, f"bulb exported as coronary: root r max {r.max():.2f} mm"
    start = np.asarray(roots[0]["_centerline_mm"][0])
    # the ostium is where the LM leaves the 7 mm bulb: ~6-8 mm from the bulb's end
    assert 5.0 < np.linalg.norm(start - (lm0 + (1.0, 0, 0))) < 10.0
