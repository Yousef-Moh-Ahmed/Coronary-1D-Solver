"""Global sensitivity of FFR by polynomial chaos.  PLAN.md Step 6.

Replaces the one-at-a-time budget in TECHNICAL_REPORT.md section 5, which established a
RANKING but cannot apportion variance or expose interactions.

Implemented directly in numpy: `chaospy` has no Python 3.14 wheel (numpoly fails to
build), and a Legendre-basis PCE with least-squares collocation is ~60 lines anyway,
which also keeps the project free of new dependencies.

Method
  inputs      independent uniform, mapped to [-1, 1]
  basis       tensor Legendre, normalised so <phi_i^2> = 1, total order <= `order`
  fit         least squares on N samples (N >= 2 x number of terms)
  variance    sum of squared non-constant coefficients
  Sobol       main effect  S_i  = terms involving ONLY input i
              total effect S_iT = all terms involving input i
                (S_iT - S_i is input i's share of interactions)

    python tools/uq_pce.py --samples 40
"""
import argparse
import copy
import itertools
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from coronary1d import Params, load_tree, run_case, summarize

TREE = os.path.join(ROOT, "examples", "tree_44.json")
TARGET = "RCA_b2"                      # the decision-boundary lesion, FFR ~0.83
Q_TOTAL = 6.05e-6

# name, low, high  -- ranges are the ones used in the hand-built budget
INPUTS = [
    ("throat_scale",     0.90, 1.10),   # +-10% on the lesion throat radius
    ("hyperemia_factor", 0.20, 0.30),
    ("kt",               1.00, 2.00),
    ("flow_exponent",    2.333, 3.00),
]


# ---------------------------------------------------------------- PCE machinery
def legendre_norm(x, n):
    """Normalised Legendre polynomials on [-1,1]: <phi_n^2> = 1 under uniform measure."""
    P = [np.ones_like(x), x]
    for k in range(1, n):
        P.append(((2 * k + 1) * x * P[k] - k * P[k - 1]) / (k + 1))
    return [P[k] * np.sqrt(2 * k + 1) for k in range(n + 1)]


def multi_indices(dim, order):
    return [m for m in itertools.product(range(order + 1), repeat=dim)
            if sum(m) <= order]


def design(U, order):
    """U: (N, dim) in [-1,1] -> (N, n_terms) basis matrix, and the index list."""
    N, dim = U.shape
    idx = multi_indices(dim, order)
    polys = [legendre_norm(U[:, d], order) for d in range(dim)]
    Phi = np.ones((N, len(idx)))
    for j, m in enumerate(idx):
        for d, p in enumerate(m):
            Phi[:, j] *= polys[d][p]
    return Phi, idx


def sobol(coef, idx):
    var = float(np.sum(coef[1:] ** 2))
    dim = len(idx[0])
    main, total = np.zeros(dim), np.zeros(dim)
    for c, m in zip(coef, idx):
        if sum(m) == 0:
            continue
        involved = [d for d, p in enumerate(m) if p > 0]
        for d in involved:
            total[d] += c ** 2
        if len(involved) == 1:
            main[involved[0]] += c ** 2
    return var, main / var, total / var


# ---------------------------------------------------------------- model
def scale_throat(doc, vessel, delta):
    d = copy.deepcopy(doc)
    for it in d["vessels"]:
        if it["name"] != vessel or "radius_profile_cm" not in it:
            continue
        r = np.asarray(it["radius_profile_cm"], float)
        x = np.linspace(0, 1, len(r))
        rref = r[0] + (r[-1] - r[0]) * x
        k = int(np.argmax(1 - r / rref))
        if rref[k] - r[k] <= 0:
            continue
        s = (rref[k] - r[k] * delta) / (rref[k] - r[k])
        it["radius_profile_cm"] = (rref - (rref - r) * s).tolist()
    return d


def evaluate(doc, x, tmp):
    throat, hyper, kt, fexp = x
    d = scale_throat(doc, TARGET, throat)
    p = os.path.join(tmp, "uq.json")
    json.dump(d, open(p, "w"))
    par = Params(flow_exponent=fexp, hyperemia_factor=hyper, kt=kt)
    V = load_tree(p, par)
    case = run_case(V, par, q_total=Q_TOTAL, do_rest=False, verbose=False)
    S = summarize(case, par, V)
    return float(S["vessels"][TARGET]["ffr_distal"])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--order", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "tests", "uq_pce.json"))
    a = ap.parse_args()

    names = [n for n, _, _ in INPUTS]
    lo = np.array([l for _, l, _ in INPUTS])
    hi = np.array([h for _, _, h in INPUTS])
    dim = len(INPUTS)
    nterms = len(multi_indices(dim, a.order))
    if a.samples < 2 * nterms:
        print(f"  ! {a.samples} samples for {nterms} terms is thin; "
              f"{2 * nterms} recommended")

    rng = np.random.default_rng(a.seed)
    # Latin hypercube in [-1,1]
    U = np.empty((a.samples, dim))
    for d in range(dim):
        cuts = (np.arange(a.samples) + rng.random(a.samples)) / a.samples
        U[:, d] = 2 * rng.permutation(cuts) - 1
    X = lo + (U + 1) / 2 * (hi - lo)

    tmp = os.path.join(ROOT, "stl", "_uq")
    os.makedirs(tmp, exist_ok=True)
    doc = json.load(open(TREE))

    print(f"PCE order {a.order}, {dim} inputs, {nterms} terms, {a.samples} samples")
    for n, l, h in INPUTS:
        print(f"  {n:18s} U({l}, {h})")
    print()
    y, t0 = [], time.time()
    for i, x in enumerate(X):
        v = evaluate(doc, x, tmp)
        y.append(v)
        print(f"  [{i + 1:3d}/{a.samples}] " +
              "  ".join(f"{n}={xx:.4f}" for n, xx in zip(names, x)) +
              f"  -> FFR {v:.4f}   ({time.time() - t0:.0f}s)")
    y = np.asarray(y)

    Phi, idx = design(U, a.order)
    coef, *_ = np.linalg.lstsq(Phi, y, rcond=None)
    pred = Phi @ coef
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    var, main, total = sobol(coef, idx)
    print(f"\nPCE mean {coef[0]:.4f}   std {np.sqrt(var):.4f}   "
          f"fit R^2 {r2:.4f}   (sample mean {y.mean():.4f}, "
          f"range {y.min():.4f}..{y.max():.4f})")
    if r2 < 0.9:
        print("  ! poor fit -- raise --order or --samples before trusting the indices")

    print(f"\n{'input':18s} {'main S_i':>9s} {'total S_iT':>11s} {'interaction':>12s}")
    for n, s, st in sorted(zip(names, main, total), key=lambda t: -t[2]):
        print(f"{n:18s} {s:9.3f} {st:11.3f} {st - s:12.3f}")
    print(f"{'sum of main':18s} {main.sum():9.3f}")

    json.dump({"inputs": [{"name": n, "low": l, "high": h} for n, l, h in INPUTS],
               "target": TARGET, "order": a.order, "samples": a.samples,
               "mean": float(coef[0]), "std": float(np.sqrt(var)), "r2": r2,
               "sobol_main": dict(zip(names, main.tolist())),
               "sobol_total": dict(zip(names, total.tolist()))},
              open(a.out, "w"), indent=1)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    sys.exit(main())
