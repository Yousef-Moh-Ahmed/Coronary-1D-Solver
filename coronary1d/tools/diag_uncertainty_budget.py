"""Uncertainty budget for the borderline lesion in tree_44 (DR 53%, FFR ~0.830).
Which knob actually moves the clinical decision?"""
import os, sys, json, copy, tempfile, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from coronary1d import Params, load_tree, run_case, summarize

TREE = os.path.join(ROOT, "examples", "tree_44.json")
TARGET = "LCx_b2_d1"   # resolved below: the vessel holding the borderline lesion
QTOT = 6.05e-6

raw = json.load(open(TREE))


def scale_throat(doc, vessel, delta):
    """Return a copy of the tree JSON with the throat radius of `vessel` scaled by (1+delta)."""
    d = copy.deepcopy(doc)
    for it in d["vessels"]:
        if it["name"] != vessel:
            continue
        r = np.asarray(it["radius_profile_cm"], float)
        x = np.linspace(0, 1, len(r))
        rref = r[0] + (r[-1] - r[0]) * x          # linear healthy baseline
        k = int(np.argmax(1 - r / rref))          # throat
        if rref[k] - r[k] <= 0:
            continue
        s = (rref[k] - r[k] * (1 + delta)) / (rref[k] - r[k])
        it["radius_profile_cm"] = (rref - (rref - r) * s).tolist()
    return d


def run(doc, **kw):
    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(doc, f); f.close()
    kw = dict({"flow_exponent": 2.7}, **kw)
    par = Params(**kw)
    V = load_tree(f.name, par)
    c = run_case(V, par, q_total=QTOT, do_rest=False, verbose=False)
    S = summarize(c, par, V)
    os.unlink(f.name)
    return {n: d["ffr_distal"] for n, d in S["vessels"].items()}, S


t0 = time.time()
base, S0 = run(raw)
# locate the decision-relevant lesion
cands = [(n, v) for n, v in base.items() if 0.70 < v < 0.92]
print("borderline vessels in tree_44:", {n: round(v, 4) for n, v in cands})
TARGET = min(cands, key=lambda kv: abs(kv[1] - 0.80))[0]
dr = S0["vessels"][TARGET]["stenoses"][0]["diameter_reduction"]
print(f"\ntracking {TARGET}: DR={dr*100:.0f}%  baseline FFR={base[TARGET]:.4f}  ({time.time()-t0:.0f}s/run)\n")

cases = [
    ("Kt = 1.00  (Young&Tsai low / smooth lesion)", dict(kt=1.00), None),
    ("Kt = 2.00  (Young&Tsai high / irregular)",    dict(kt=2.00), None),
    ("hyperemia 0.20 (stronger adenosine)",         dict(hyperemia_factor=0.20), None),
    ("hyperemia 0.30 (weaker response)",            dict(hyperemia_factor=0.30), None),
    ("flow exponent 2.333 (Kassab)",                dict(flow_exponent=2.333), None),
    ("throat radius -10% (segmentation under)",     {}, -0.10),
    ("throat radius +10% (segmentation over)",      {}, +0.10),
]

print(f"{'perturbation':46s} {'FFR':>7s} {'dFFR':>7s}  flips 0.80?")
print("-" * 76)
rows = []
for label, kw, delta in cases:
    doc = raw if delta is None else scale_throat(raw, TARGET, delta)
    f = run(doc, **kw)[0]
    v = f[TARGET]; d = v - base[TARGET]
    flip = "YES" if (v > 0.80) != (base[TARGET] > 0.80) else ""
    rows.append((label, v, d))
    print(f"{label:46s} {v:7.4f} {d:+7.4f}  {flip}")

print("-" * 76)
print(f"{'numerical (dx/cfl/smooth/junction, measured)':46s} {'':7s} {'+-0.008':>7s}")
spread = lambda i, j: abs(rows[i][1] - rows[j][1])
print(f"\nspread from Kt 1.0<->2.0:         {spread(0, 1):.4f} FFR")
print(f"spread from hyperemia 0.20<->0.30: {spread(2, 3):.4f} FFR")
print(f"spread from +-10% throat radius:   {spread(5, 6):.4f} FFR")
print(f"total elapsed {time.time()-t0:.0f}s")
