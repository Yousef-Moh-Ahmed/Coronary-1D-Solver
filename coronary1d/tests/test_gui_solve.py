"""Solve tab logic (gui_app/solve_tools.py) and the --outlets-json / --setup-only flags.

The GUI's default solve must be stl_viewer's command plus output-only flags; the preview
must show the outlet values the solve uses. Native checks skip when it is not built."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from gui_app import solve_tools as sv

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RS = os.path.join(os.path.dirname(ROOT), "coronary1d_rs")
TREE = os.path.join(ROOT, "examples", "tree_1.json")
EXE = os.path.join(RS, "target", "release",
                   "coronary_solve.exe" if os.name == "nt" else "coronary_solve")
native = pytest.mark.skipif(not os.path.exists(EXE), reason="native solver not built")


def _a(**kw):
    s = dict(mode="A", inlet="generic", hr=None, bp=None, rule=sv.RULE_DEFAULT,
             state="hyperemia", h=0.24, outlet="coronary", min_cycles=3, max_cycles=10,
             rho=1060.0, mu=3.5e-3)
    s.update(kw)
    return s


def test_defaults_match_params():
    from coronary1d.params import Params
    p = Params()
    assert sv.DEFAULT_CYCLES == (p.min_cycles, p.max_cycles)
    assert (sv.DEFAULT_H, sv.DEFAULT_RHO, sv.DEFAULT_MU) == (p.hyperemia_factor, p.rho,
                                                            p.mu)


def test_kim_flag_table_matches_cli():
    from coronary1d.cli_rules import _KIM_FLAGS
    assert sv.KIM_FLAGS == {v: k for k, v in _KIM_FLAGS.items()}


def test_default_command_is_stl_viewers_plus_output_flags():
    tree, out = "t.json", "t_ffr.json"
    cmd = sv.solve_cmd(tree, _a(), out_json=out, python="py", script="solve.py")
    # stl_viewer._run_ffr with empty HR/BP and calibre flow on
    viewer = ["py", "solve.py", tree, "--out-json", out, "--flow-from-calibre",
              "--min-cycles", "3", "--max-cycles", "10"]
    assert cmd[:len(viewer)] == viewer
    assert cmd[len(viewer):] == ["--progress", "--waves-all-cycles", "--outlets-json",
                                 sv.outlets_path(tree)]


def test_command_carries_every_choice():
    c = sv.solve_cmd("t.json", _a(hr=75.0, bp="130/85", rule=sv.RULE_KIM, state="rest",
                                  h=0.3, kim={"co_l_min": 5.534, "map_pa": 12000.0},
                                  pim_scaling="simvascular", territory_json="tj.json",
                                  rho=1050.0, mu=4e-3), python="py", script="s.py")
    j = " ".join(c)
    for part in ("--hr 75", "--bp 130/85", "--outlet-rule ansys_kim2010",
                 "--co-l-min 5.534", "--map-pa 12000", "--pim-scaling simvascular",
                 "--territory-json tj.json", "--state rest", "--hyperemia-factor 0.3",
                 "--rho 1050", "--mu 0.004"):
        assert part in j, part
    assert "--flow-from-calibre" not in c          # flows come from the rule
    b = sv.solve_cmd("t.json", dict(mode="B", bc_json="bc.json", min_cycles=2,
                                    max_cycles=4), python="py", script="s.py")
    assert "--bc-json" in b and "--state" not in b and "--flow-from-calibre" not in b
    p = sv.solve_cmd("t.json", _a(), setup_only=True, python="py", script="s.py")
    assert "--setup-only" in p and "--out-json" not in p and "--progress" not in p


def test_generic_inlet_is_the_solvers():
    from coronary1d.params import MMHG, Params
    from coronary1d.waveforms import aortic_pressure_fun
    g = sv.generic_inlet()
    _f, T, pm = aortic_pressure_fun(Params(), None)
    assert (g["period_s"], g["mean_mmhg"]) == (T, pm / MMHG)
    assert sv.parse_hr("") is None and sv.parse_bp(" ") is None
    with pytest.raises(ValueError):
        sv.parse_hr("300")
    with pytest.raises(ValueError):
        sv.parse_bp("80/120")


def test_kim_changed_lists_only_differences():
    d = sv.kim_defaults()
    vals = {k: getattr(d, k) for k in sv.KIM_FLAGS}
    assert sv.kim_changed(vals) == {}
    vals["murray_x"] = 3.0
    assert sv.kim_changed(vals) == {"murray_x": 3.0}


def _items():
    """Two-tree synthetic tree with positions (mm) and named branches."""
    def v(name, parent, a, b, r):
        cl = np.linspace(a, b, 21).tolist()
        return {"name": name, "parent": parent, "length_cm": 1.0,
                "radius_profile_cm": [r] * 21, "_centerline_mm": cl}
    return [v("LM", None, [0, 0, 0], [0, 0, 10], 0.2),
            v("LAD", "LM", [0, 0, 10], [10, 0, 20], 0.15),
            v("LCX", "LM", [0, 0, 10], [-10, 0, 20], 0.14),
            v("RCA", None, [40, 0, 0], [40, 30, 0], 0.18)]


def test_case_file_round_trip_pairing_and_edits(tmp_path):
    from coronary1d import outlet_rules as R
    from coronary1d.params import Params
    items = _items()
    _res, vals = R.compute_for_tree(items, R.KimInputs(), "rest", 0.24)
    path = R.export_case_bc(str(tmp_path / "bc"), "synthetic", items, vals, Params(),
                            "rest", dict(kind="generic"), rule_inputs=R.KimInputs())
    bc = sv.load_case(path)
    rows, problem = sv.pair_case(items, bc)
    assert problem is None and {e["vessel"]: e["cap"] for e in rows} == \
        {"LAD": "LAD", "LCX": "LCX", "RCA": "RCA"}
    moved = [dict(it) for it in items]
    moved[3]["_centerline_mm"] = [[0, 0, 0], [140, 30, 0]]    # RCA end 100 mm away
    rows, problem = sv.pair_case(moved, bc)
    assert rows == [] and "pairing refused" in problem
    new = sv.write_edited_case(path, {"LAD": {"Ra": 1.0e9}}, str(tmp_path / "ed"))
    bc2 = sv.load_case(new)                         # the solver's reader accepts it
    lad = next(o for o in bc2["outlets"] if o["cap"] == "LAD")
    assert lad["Ra"] == 1.0e9
    doc = json.load(open(new))
    assert doc["edited_by_hand"] == {"LAD": {"Ra": [vals["LAD"]["Ra"], 1.0e9]}}


def test_fmt_sci():
    assert sv.fmt_sci(1.94e9) == "1.9e9" and sv.fmt_sci(2.6e-11) == "2.6e-11"
    assert sv.fmt_sci(9.96e9) == "1.0e10" and sv.fmt_sci(None) == "–"


def _cli(*args):
    return subprocess.run([sys.executable, os.path.join(RS, "solve_native.py"), TREE,
                           *args], capture_output=True, text=True, cwd=ROOT)


@native
@pytest.mark.parametrize("rule", [[], ["--outlet-rule", "ansys_kim2010"],
                                  ["--state", "rest"], ["--outlet", "rcr"]])
def test_setup_only_preview_equals_the_solves_outlets(tmp_path, rule):
    pre, full = str(tmp_path / "pre.json"), str(tmp_path / "full.json")
    res = str(tmp_path / "res.json")
    r = _cli(*rule, "--setup-only", "--outlets-json", pre, "--out-json", res)
    assert r.returncode == 0, r.stderr
    assert not os.path.exists(res) and "setup only" in r.stdout
    r = _cli(*rule, "--outlets-json", full, "--out-json", res, "--min-cycles", "2",
             "--max-cycles", "2")
    assert r.returncode in (0, 3), r.stderr
    assert json.load(open(pre)) == json.load(open(full))
    d = json.load(open(full))
    assert len(d["outlets"]) == 6 and d["outlet_model"] == ("rcr" if "rcr" in rule
                                                            else "coronary")


@native
def test_outlets_json_does_not_change_the_result(tmp_path):
    a, b = str(tmp_path / "a.json"), str(tmp_path / "b.json")
    r1 = _cli("--out-json", a, "--min-cycles", "2", "--max-cycles", "2")
    r2 = _cli("--out-json", b, "--min-cycles", "2", "--max-cycles", "2",
              "--outlets-json", str(tmp_path / "o.json"))
    assert r1.returncode == r2.returncode
    assert json.load(open(a)) == json.load(open(b))


def test_python_solver_setup_only(tmp_path):
    pre = str(tmp_path / "pre.json")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "solve_extracted.py"),
                        TREE, "--setup-only", "--outlets-json", pre], capture_output=True,
                       text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    nat = str(tmp_path / "nat.json")
    if os.path.exists(EXE):
        assert _cli("--setup-only", "--outlets-json", nat).returncode == 0
        a, b = json.load(open(pre)), json.load(open(nat))
        # same outlets from both drivers (q_total differs only in how it is printed)
        assert a["outlets"].keys() == b["outlets"].keys()
        for n in a["outlets"]:
            for k, v in a["outlets"][n].items():
                if isinstance(v, float):
                    assert v == pytest.approx(b["outlets"][n][k], rel=1e-12), (n, k)


def test_result_state_reads_mode_a_and_case_file_results():
    assert sv.result_state({}) == "hyperemia"
    assert sv.result_state({"state": "rest"}) == "rest"
    assert sv.result_state({"bc_state": "rest"}) == "rest"
    assert sv.result_state({"bc_state": "Hyperemia"}) == "hyperemia"


def test_fmt_val_round_trips_to_4_figures():
    assert sv.fmt_val(2.1457e10) == "2.146e10" and sv.fmt_val(3.6e-10) == "3.6e-10"
    assert sv.fmt_val(1234.0) == "1234"
    assert float(sv.fmt_val(2.1457e10)) == pytest.approx(2.1457e10, rel=5e-4)
