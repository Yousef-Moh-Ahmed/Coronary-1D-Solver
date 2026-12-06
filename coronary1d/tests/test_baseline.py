"""FFR regression against tests/baseline_ffr.json.

Why this exists: the whole solver moves FFR by only ~0.008 across every numerical
setting (PLAN.md section 1), so a physics change producing a 0.005 shift is
indistinguishable from noise unless there is a recorded reference to compare against.
This test makes the baseline enforced rather than merely written down.

If this fails, the question is *why FFR moved*. Do not run tools/make_baseline.py to
make it pass -- regenerate only when a change is intentional, and commit the new
baseline together with that change.

Tolerance: 2e-3. Above the ~2e-4 run-to-run jitter (the periodicity criterion is 2e-3
on outlet flows, so the stopping cycle varies slightly), and well below the 0.008
numerical floor -- so it catches any physically meaningful shift.
"""
import json
import os

import pytest

from coronary1d import Params, load_tree, run_case, summarize

from conftest import REPO

BASELINE_PATH = os.path.join(REPO, "tests", "baseline_ffr.json")
TOL = 2e-3
NOISE_TOL_MMHG = 0.05

pytestmark = pytest.mark.baseline

if os.path.exists(BASELINE_PATH):
    with open(BASELINE_PATH) as f:
        BASELINE = json.load(f)
    TREES = sorted(BASELINE["trees"])
else:                                    # fail loudly rather than silently skipping
    BASELINE, TREES = None, []


def test_baseline_file_exists():
    assert BASELINE is not None, (
        f"{BASELINE_PATH} is missing — run: python tools/make_baseline.py")


@pytest.fixture(scope="module", params=TREES)
def solved(request):
    """One solve per tree, shared by every assertion below.

    Module-scoped and parametrized so the FFR check and the noise check do not each
    pay for their own ~50 s solve.
    """
    name = request.param
    meta = BASELINE["_meta"]
    par = Params(flow_exponent=meta["flow_exponent"])
    V = load_tree(os.path.join(REPO, "examples", f"{name}.json"), par)
    case = run_case(V, par, q_total=meta["q_total_m3_s"], do_rest=False, verbose=False)
    return name, summarize(case, par, V)


def test_ffr_matches_baseline(solved):
    name, S = solved
    ref = BASELINE["trees"][name]

    assert S["hyperemia_converged"], f"{name}: hyperemia did not converge"

    got = {v: d["ffr_distal"] for v, d in S["vessels"].items()}
    assert set(got) == set(ref["ffr_distal"]), (
        f"{name}: vessel set changed — "
        f"added {sorted(set(got) - set(ref['ffr_distal']))}, "
        f"removed {sorted(set(ref['ffr_distal']) - set(got))}")

    drift = {v: got[v] - ref["ffr_distal"][v]
             for v in got if abs(got[v] - ref["ffr_distal"][v]) > TOL}
    assert not drift, (
        f"{name}: FFR moved beyond {TOL} on "
        + ", ".join(f"{v} {ref['ffr_distal'][v]:.4f}->{got[v]:.4f} ({d:+.4f})"
                    for v, d in sorted(drift.items(), key=lambda kv: -abs(kv[1]))))


def test_numerical_noise_has_not_grown(solved):
    """Ringing must not increase. A time-varying p_ext (PLAN Step 5) adds a new forcing
    term to an explicit scheme, which is exactly the kind of change this would catch."""
    name, S = solved
    ref = BASELINE["trees"][name]
    if "noise_max_mmhg" not in ref:
        pytest.skip("baseline predates the noise field; run tools/make_baseline.py")

    nz = S["numerical_noise"]
    assert nz["max_mmhg"] <= ref["noise_max_mmhg"] + NOISE_TOL_MMHG, (
        f"{name}: ringing grew {ref['noise_max_mmhg']:.3f} -> {nz['max_mmhg']:.3f} mmHg "
        f"(worst at the {nz['end']} end of {nz['vessel']}); lower cfl/dx and compare")
