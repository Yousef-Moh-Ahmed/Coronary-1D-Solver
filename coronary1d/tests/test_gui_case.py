"""Case folders and the PDF report (gui_app/case_io.py, gui_app/report.py), without Qt,
on a real native solve of examples/tree_1.json. Skipped when coronary1d_rs is not built."""
import json
import os
import shutil
import subprocess
import sys

import pytest

from gui_app import case_io as ci
from gui_app import results_tools as rt

pypdf = pytest.importorskip("pypdf")
pytest.importorskip("reportlab")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RS = os.path.join(os.path.dirname(ROOT), "coronary1d_rs")
TREE = os.path.join(ROOT, "examples", "tree_1.json")
EXE = os.path.join(RS, "target", "release",
                   "coronary_solve.exe" if os.name == "nt" else "coronary_solve")
ALL = {k for k, _ in ci.ITEMS}


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    if not os.path.exists(EXE):
        pytest.skip("native solver not built")
    d = tmp_path_factory.mktemp("src")
    tree = str(d / "tree_1.json")
    shutil.copyfile(TREE, tree)
    out, outs = str(d / "tree_1_ffr.json"), str(d / "tree_1_outlets.json")
    par = str(d / "tree_1_params.json")
    r = subprocess.run([sys.executable, os.path.join(RS, "solve_native.py"), tree,
                        "--out-json", out, "--outlets-json", outs, "--params-json", par,
                        "--min-cycles", "3",
                        "--max-cycles", "3", "--waves-all-cycles"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode in (0, 3), r.stderr
    stl = str(d / "fake.stl")                       # the case copies it, never reads it
    with open(stl, "w") as f:
        f.write("solid x\nendsolid x\n")
    with open(outs) as f:                           # the outlets file is unchanged
        assert "params" not in json.load(f)
    return dict(tree=tree, result=out, outlets=outs, params=par, stl=stl)


def snap(s, log_entries=()):
    gui = dict(mode="A", inlet="generic", hr=None, bp=None, state="hyperemia", h=0.24,
               rule="default", outlet="coronary", min_cycles=3, max_cycles=3, rho=1060.0,
               mu=3.5e-3, map_user=False)
    return dict(name="tree_1", stl=dict(path=s["stl"], units="mm", auto_units="mm",
                                        forced=False, size_mm=100.0, faces=0),
                converter=dict(units="mm", force=False, coord_system="RAS", fast=False,
                               aorta="auto", smooth_mm=0.6, min_radius_mm=0.2),
                tree_path=s["tree"],
                solve=dict(gui=gui, cmd=["solve_native.py"], solver="native",
                           outlets_path=s["outlets"], params_path=s["params"],
                           result_path=s["result"],
                           bc_used=None),
                images={}, log_text="log", log_entries=list(log_entries),
                steps_done=[True, True, True, False], software="test")


def on_disk(folder):
    return sorted(os.path.relpath(os.path.join(r, f), folder).replace("\\", "/")
                  for r, _, fs in os.walk(folder) for f in fs)


def test_layout_and_index_match_the_files_on_disk(solved, tmp_path):
    F = str(tmp_path / "case")
    case = ci.write_case(F, snap(solved), ALL)
    assert on_disk(F) == sorted(case["files"])
    for rel in ("case.json", "geometry/fake.stl", "geometry/tree.json",
                "settings/converter.json", "settings/solver.json", "bc/outlets_used.json",
                "results/ffr_result.json", "results/ffr_table.csv",
                "results/waveforms.csv", "log.txt"):
        assert rel in case["files"], rel
    # no case-file writer given: no case_bc.json, and the case says why
    assert "bc/case_bc.json" not in case["files"] and "outlets_used.json" in case["bc_note"]
    with open(os.path.join(F, "settings", "solver.json")) as f:
        sj = json.load(f)
    assert sj["params_used"]["outlet_model"] == "coronary" and len(sj["params_used"]) >= 40
    with open(solved["result"]) as f:
        raw = json.load(f)
    assert case["summary"]["min_ffr"] == min(raw["ffr_distal"].values())
    p = ci.case_paths(F, ci.read_case(F))
    assert p["result"] and p["tree"] and p["stl"].endswith("fake.stl")


def test_resave_removes_only_its_own_stale_files(solved, tmp_path):
    F = str(tmp_path / "case")
    ci.write_case(F, snap(solved), ALL)
    mine = os.path.join(F, "results", "my_notes.txt")
    with open(mine, "w") as f:
        f.write("keep me")
    case = ci.write_case(F, snap(solved), ALL - {"waves_csv", "log"})
    assert not os.path.exists(os.path.join(F, "results", "waveforms.csv"))
    assert not os.path.exists(os.path.join(F, "log.txt"))
    assert os.path.exists(mine)
    assert on_disk(F) == sorted(list(case["files"]) + ["results/my_notes.txt"])


def test_resave_from_its_own_files(solved, tmp_path):
    """A reopened case: STL, tree, result and outlets all come from the case folder."""
    F = str(tmp_path / "case")
    ci.write_case(F, snap(solved), ALL)
    p = ci.case_paths(F, ci.read_case(F))
    s2 = dict(solved, stl=p["stl"], tree=p["tree"], result=p["result"],
              outlets=p["outlets"])
    before = {r: open(os.path.join(F, r), "rb").read() for r in on_disk(F)
              if not r.endswith(("case.json", ".csv"))}
    case = ci.write_case(F, snap(s2), ALL)
    for r, b in before.items():
        assert open(os.path.join(F, r), "rb").read() == b, r
    assert case["source_stl"] == solved["stl"]          # the original, not the copy


def test_report_page_numbers_repeated_headers_and_values(solved, tmp_path):
    from gui_app import report
    warns = [(f"12:{i // 60:02d}:{i % 60:02d}", "warn", f"warning number {i}")
             for i in range(120)]
    F = str(tmp_path / "case")
    s = snap(solved, warns)
    case = ci.write_case(F, s, ALL, dict(pdf=True, paper="Letter", waves="last"))
    pdf = os.path.join(F, "report", "tree_1_report.pdf")
    report.make_report(pdf, dict(case=case, folder=F, stl=s["stl"],
                                 converter=s["converter"], tree_path=s["tree_path"],
                                 solve=s["solve"], result_path=solved["result"],
                                 outlets_path=solved["outlets"],
                                 params_path=solved["params"], images={},
                                 warnings=case["warnings"], prepared_by="t",
                                 paper="Letter", waves="last"))
    pages = [pg.extract_text() for pg in pypdf.PdfReader(pdf).pages]
    n = len(pages)
    assert n >= 3
    for i, t in enumerate(pages):
        assert f"Page {i + 1} of {n}" in t
    w, h = (float(x) for x in pypdf.PdfReader(pdf).pages[0].mediabox[2:])
    assert (round(w), round(h)) == (612, 792)                     # Letter
    # the warnings table continues over pages: its header starts each of them
    on = [i for i, t in enumerate(pages) if "warning number" in t]
    assert len(on) >= 2
    for i in on[1:]:
        body = pages[i].lstrip()
        assert body.startswith("Time") and "Message" in body.splitlines()[0], body[:80]
    text = "\n".join(pages)
    res = rt.load_result(solved["result"], solved["tree"])
    for r in res["rows"]:
        assert f"{r['ffr']:.2f}" in text
    assert "The last, converged beat is shown" in text and "1. Summary" in text
    assert "7. Files in this case folder" in text


def test_names_and_layout_preview():
    assert ci.safe_name('a<b>:c"d/e\\f|g?h*') == "a_b__c_d_e_f_g_h_"
    assert ci.safe_name("  .. ") == "case"
    t = ci.layout_text("c1", ALL, True, "x.stl")
    for s in ("c1/", "case.json", "x.stl", "tree_ffr.png", "converter.json",
              "case_bc.json", "ffr_table.csv", "report/     c1_report.pdf", "log.txt"):
        assert s in t, s
    t = ci.layout_text("c1", {"stl"}, False, "x.stl", has_result=False)
    assert "report" not in t and "results" not in t and "log.txt" not in t
