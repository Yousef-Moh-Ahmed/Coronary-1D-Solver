"""Results tab logic (gui_app/results_tools.py): the FFR table, colour classes,
waveforms and CSV exports, checked against a real solve's result file. Native solve;
skipped when coronary1d_rs is not built."""
import csv
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from gui_app import results_tools as rt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RS = os.path.join(os.path.dirname(ROOT), "coronary1d_rs")
TREE = os.path.join(ROOT, "examples", "tree_1.json")
EXE = os.path.join(RS, "target", "release",
                   "coronary_solve.exe" if os.name == "nt" else "coronary_solve")
native = pytest.mark.skipif(not os.path.exists(EXE), reason="native solver not built")
CYCLES = 3


def test_ffr_classes_at_the_boundaries():
    assert rt.ffr_class(0.90) == "ffr_green" and rt.ffr_class(0.8999) == "ffr_amber"
    assert rt.ffr_class(0.80) == "ffr_amber" and rt.ffr_class(0.7999) == "ffr_red"
    assert rt.ffr_class(None) is None and rt.ffr_class(float("nan")) is None


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    if not os.path.exists(EXE):
        pytest.skip("native solver not built")
    d = tmp_path_factory.mktemp("res")
    out = str(d / "tree_1_ffr.json")
    r = subprocess.run([sys.executable, os.path.join(RS, "solve_native.py"), TREE,
                        "--out-json", out, "--min-cycles", str(CYCLES), "--max-cycles",
                        str(CYCLES), "--waves-all-cycles"], capture_output=True, text=True,
                       cwd=ROOT)
    assert r.returncode in (0, 3), r.stderr
    assert f"cycles={CYCLES}" in r.stdout
    return out, d


@native
def test_table_comes_straight_from_the_result(solved):
    out, _ = solved
    raw = json.load(open(out))
    res = rt.load_result(out, TREE)
    tree = {v["name"]: v for v in json.load(open(TREE))["vessels"]}
    assert [r["name"] for r in res["rows"]] == list(tree)
    for row in res["rows"]:
        n = row["name"]
        assert row["ffr"] == raw["ffr_distal"][n]
        assert row["lesions"] == raw["n_lesions"][n]
        drs = [x["dr"] for x in raw["lesions"][n]]
        assert row["dr_pct"] == (100 * max(drs) if drs else None)
        assert row["flagged"] == (row["lesions"] > 0 or row["ffr"] < 0.80)
        assert row["length_mm"] == pytest.approx(tree[n]["length_cm"] * 10, rel=1e-12)
        assert row["r_min_mm"] == pytest.approx(min(tree[n]["radius_profile_cm"]) * 10,
                                                rel=1e-12)
        cells = rt.fmt_row(row)
        assert cells[4] == ("–" if row["dr_pct"] is None else f"{row['dr_pct']:.0f}")
    assert res["cycles"] == CYCLES and res["converged"] == raw["converged"]


@native
def test_waveforms_and_beats(solved):
    out, _ = solved
    raw = json.load(open(out))
    w = rt.load_result(out, TREE)["waves"]
    wa = raw["waves_all"]
    assert w["all_beats"] and len(w["cycle_start"]) == CYCLES
    assert len(w["items"]) == 1 + len(wa["roots"]) + 2 * len(wa["terminals"])
    assert all(len(it["y"]) == len(w["t"]) for it in w["items"])
    pa = w["items"][0]
    assert pa["key"] == "pa" and np.array_equal(pa["y"], wa["pa_mmhg"])
    k = wa["terminals"].index(wa["terminals"][-1])
    q = next(it for it in w["items"] if it["key"] == f"qout:{wa['terminals'][-1]}")
    assert np.array_equal(q["y"], np.asarray(wa["qout_ml_s"])[:, k])
    T = raw["inlet"]["period_s"]
    t, y, b = rt.series(w, pa, last_beat=False)
    assert b[:CYCLES] == w["cycle_start"] and b[-1] == pytest.approx(CYCLES * T, rel=1e-9)
    t, y, b = rt.series(w, pa, last_beat=True)
    assert t[0] == pytest.approx(0, abs=1e-4) and t[-1] == pytest.approx(T, rel=1e-9)
    assert b == pytest.approx([0, T])


@native
def test_csv_exports_round_trip(solved):
    out, d = solved
    res = rt.load_result(out, TREE)
    p = rt.write_waveforms_csv(str(d / "w.csv"), res)
    rows = list(csv.reader(open(p, encoding="utf-8")))
    assert rows[0][0] == "Time [s]" and len(rows[0]) == 1 + len(res["waves"]["items"])
    assert rows[0][1] == "Inlet pressure [mmHg]"
    data = np.asarray(rows[1:], float)
    assert len(data) == len(res["waves"]["t"])
    for j, it in enumerate(res["waves"]["items"]):
        assert np.allclose(data[:, j + 1], it["y"], rtol=1e-5, atol=1e-9)
    p = rt.write_ffr_csv(str(d / "t.csv"), res)
    rows = list(csv.reader(open(p, encoding="utf-8")))
    assert rows[0] == ["Segment", "FFR", "L [mm]", "r min [mm]", "DR [%]", "Lesions"]
    for row, r in zip(rows[1:], res["rows"]):
        assert row[0] == r["name"] and float(row[1]) == pytest.approx(r["ffr"], abs=1e-6)
        assert int(row[5]) == r["lesions"]


@native
def test_last_beat_only_results_and_rest_label(solved):
    out, d = solved
    raw = json.load(open(out))
    raw.pop("waves_all")
    raw["state"] = "rest"
    p = str(d / "old.json")
    json.dump(raw, open(p, "w"))
    res = rt.load_result(p, TREE)
    w = res["waves"]
    assert not w["all_beats"] and res["cycles"] is None and res["state"] == "rest"
    k = 1e3 / raw["waves"]["rho"]
    q = next(it for it in w["items"] if it["key"].startswith("qin:"))
    assert np.allclose(q["y"], np.asarray(raw["waves"]["qin_g_s"])[:, 0] * k, rtol=1e-12)
    rows = list(csv.reader(open(rt.write_ffr_csv(str(d / "r.csv"), res), encoding="utf-8")))
    assert rows[0][1] == "Pd/Pa (rest)"
