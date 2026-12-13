"""Output-only solver options (keep_all_cycles / progress) and the new CLI flags.

The options must not touch the time loop: p_mean and q_mean are compared with ==, not a
tolerance. Native (coronary1d_rs) checks are skipped when the binary is not built.
"""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RS = os.path.join(os.path.dirname(ROOT), "coronary1d_rs")
TREE = os.path.join(ROOT, "examples", "tree_1.json")
sys.path.insert(0, RS)

from coronary1d import Params, load_tree                      # noqa: E402
from coronary1d.network import Network                         # noqa: E402
from coronary1d.solver import Solver                           # noqa: E402
from coronary1d.waveforms import aortic_pressure_fun           # noqa: E402
from coronary1d.windkessel import calibrate_outlets, hyperemic  # noqa: E402

EXE = os.path.join(RS, "target", "release",
                   "coronary_solve.exe" if os.name == "nt" else "coronary_solve")
native = pytest.mark.skipif(not os.path.exists(EXE), reason="native solver not built")


def _case(outlet="coronary", cycles=2):
    par = Params(outlet_model=outlet, min_cycles=cycles, max_cycles=cycles,
                 taper_grad_len=2e-3)
    V = load_tree(TREE, par)
    pa_fun, T, p_mean = aortic_pressure_fun(par)
    net = Network(V, par)
    wk = hyperemic(calibrate_outlets(net, par, p_mean, 4e-6), par)
    return par, net, wk, pa_fun, T, p_mean


@pytest.fixture(scope="module")
def py_runs():
    par, net, wk, pa_fun, T, p_mean = _case()
    a = Solver(net, par, wk, pa_fun, T, p_mean, verbose=False).run()
    b = Solver(net, par, wk, pa_fun, T, p_mean, verbose=False, keep_all_cycles=True,
               progress=True).run()
    return (par, net, wk, pa_fun, T, p_mean), a, b


def test_python_options_do_not_change_the_solution(py_runs, capsys):
    _c, a, b = py_runs
    assert np.array_equal(a["p_mean"], b["p_mean"])
    assert np.array_equal(a["q_mean"], b["q_mean"])
    assert a["cycles"] == b["cycles"] and "rec_all" not in a


def test_python_rec_all_last_cycle_matches_rec(py_runs):
    (par, net, *_), _a, b = py_runs
    ra, rec = b["rec_all"], b["rec"]
    stride = max(b["nsteps_per_cycle"] // 2000, 1)
    assert len(ra["cycle_start"]) == b["cycles"]
    last = ra["t"] >= ra["cycle_start"][-1] + 0.5 * b["dt"]
    assert np.array_equal(ra["t"][last], rec["t"][::stride])
    assert np.array_equal(ra["pa"][last], rec["pa"][::stride])
    assert np.array_equal(ra["qout"][last], rec["qout"][::stride])
    # boundaries at multiples of the period
    assert np.allclose(np.diff(ra["cycle_start"]), b["nsteps_per_cycle"] * b["dt"])


@native
def test_native_rec_all_matches_python(py_runs):
    from bridge import run_native
    (par, net, wk, pa_fun, T, p_mean), _a, b = py_runs
    n0 = run_native(net, par, wk, pa_fun, T, p_mean, tag="t0", quiet=True)
    n1 = run_native(net, par, wk, pa_fun, T, p_mean, tag="t1", quiet=True,
                    stream=True, progress=True, wave_all_cycles=True)
    assert "rec_all" not in n0
    assert np.array_equal(n0["p_mean"], n1["p_mean"])
    assert np.array_equal(n0["q_mean"], n1["q_mean"])
    ra, rp = n1["rec_all"], b["rec_all"]
    assert ra["t"].shape == rp["t"].shape
    assert np.allclose(ra["t"], rp["t"], rtol=1e-12, atol=0)
    assert np.allclose(ra["cycle_start"], rp["cycle_start"], rtol=1e-12, atol=1e-15)
    for k in ("pa", "pout", "qout", "qin"):
        x, y = np.asarray(ra[k], float), np.asarray(rp[k], float)
        assert x.shape == y.shape, k
        assert np.max(np.abs(x - y)) <= 1e-9 * np.max(np.abs(y)), k


@native
def test_native_progress_lines_stream():
    par, net, wk, pa_fun, T, p_mean = _case(cycles=1)
    from bridge import build_input
    import tempfile
    inp = build_input(net, par, wk, pa_fun, T, p_mean)
    inp["progress"] = True
    d = tempfile.mkdtemp()
    fi, fo = os.path.join(d, "in.json"), os.path.join(d, "out.json")
    json.dump(inp, open(fi, "w"))
    r = subprocess.run([EXE, fi, fo], capture_output=True, text=True)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("PROGRESS")]
    assert r.returncode == 0 and 20 <= len(lines) <= 21
    assert lines[0] == "PROGRESS cycle 1 1 0.000"
    out = json.load(open(fo))
    assert "wave_all_t" not in out        # off unless asked


def _cli(script, *args):
    return subprocess.run([sys.executable, script, TREE, *args], capture_output=True,
                          text=True, cwd=ROOT)


@native
def test_solve_native_kim_rule_and_rest(tmp_path):
    script = os.path.join(RS, "solve_native.py")
    out = str(tmp_path / "kim.json")
    r = _cli(script, "--outlet-rule", "ansys_kim2010", "--max-cycles", "2",
             "--min-cycles", "2", "--waves-all-cycles", "--progress", "--out-json", out)
    assert r.returncode in (0, 3), r.stderr
    d = json.load(open(out))
    assert d["outlet_rule"] == "ansys_kim2010" and d["hyperemia_factor_applied"] == 0.24
    assert set(d["outlet_values"]) == {"LAD_b1", "LAD_b2_d1", "LCx_b1", "LCx_b2_d1",
                                       "RCA_b1_d1", "RCA_b2"}
    for T, t in d["territories"].items():
        R = [o["Ra"] + o["Ram"] + o["Rv"] for o in d["outlet_values"].values()
             if o["territory"] == T]
        assert abs(1 / sum(1 / x for x in R) / (0.24 * t["R_cor"]) - 1) < 1e-12
    w = d["waves_all"]
    assert len(w["cycle_start"]) == 2 and len(w["pout_mmhg"]) == len(w["t"])
    assert "PROGRESS cycle 2 2" in r.stdout
    out2 = str(tmp_path / "rest.json")
    r2 = _cli(script, "--outlet-rule", "ansys_kim2010", "--state", "rest",
              "--max-cycles", "2", "--min-cycles", "2", "--out-json", out2)
    assert r2.returncode in (0, 3), r2.stderr
    d2 = json.load(open(out2))
    assert d2["state"] == "rest" and d2["hyperemia_factor_applied"] is None
    assert "-- rest run" in r2.stdout


@native
def test_cli_refuses_bad_combinations():
    script = os.path.join(RS, "solve_native.py")
    r = _cli(script, "--murray-x", "2.6")
    assert r.returncode == 2 and "need --outlet-rule ansys_kim2010" in r.stderr
    r = _cli(script, "--outlet-rule", "ansys_kim2010", "--outlet", "rcr")
    assert r.returncode == 2 and "coronary" in r.stderr


def test_unknown_territory_refused_by_cli(tmp_path):
    items = json.load(open(TREE))
    items = items["vessels"] if isinstance(items, dict) else items
    for v in items:                       # make every name topological
        v["name"] = "T_" + v["name"]
        if v.get("parent"):
            v["parent"] = "T_" + v["parent"]
    p = tmp_path / "topo.json"
    json.dump({"vessels": items}, open(p, "w"))
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "solve_extracted.py"),
                        str(p), "--outlet-rule", "ansys_kim2010", "--max-cycles", "1"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 2 and "cannot tell the territory" in r.stderr
