"""Lesion pressure-drop decomposition + numerical knob sensitivity.

Splits each lumped lesion drop into viscous (linear in q) vs Bernoulli (quadratic)
parts -- the Bernoulli share is what makes FFR hostage to throat area and to Kt.
Then sweeps smooth/cfl/dx/junction form to establish the numerical noise floor.
"""
import os, sys, glob
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from coronary1d import Params, load_tree, run_case, summarize
from coronary1d.params import MMHG
from coronary1d.solver import Solver

# find the tree with the most severe lesion
best = None
for f in sorted(glob.glob(os.path.join(ROOT, "examples", "*.json"))):
    p = Params()
    V = load_tree(f, p)
    for n, v in V.items():
        for st in v.stenoses:
            if best is None or st.dr > best[2]:
                best = (f, n, st.dr)
print("most severe lesion in examples/:", os.path.basename(best[0]), best[1], f"DR={best[2]*100:.0f}%")

tree = best[0]
par = Params(flow_exponent=2.7)
V = load_tree(tree, par)
case = run_case(V, par, q_total=6.05e-6, do_rest=False, verbose=False)
net = case["net"]
S = summarize(case, par, V)

# rebuild the lumped coefficients the solver used, and decompose the mean drop
sol = Solver(net, par, case["wk_hyp"], lambda t: 0.0, case["T"], case["p_mean_aortic"], verbose=False)
rec = case["hyperemia"]["rec"]
print("\n=== lumped stenosis drop: how much is viscous (linear in q) vs Bernoulli (quadratic)? ===")
print(f"{'vessel':12s} {'DR%':>5s} {'<q>mL/s':>8s} {'dP_visc':>8s} {'dP_bern':>8s} {'dP_tot':>7s} {'bern%':>6s}")
rows = []
for k, j in enumerate(net.junctions):
    if j["kind"] != "sten":
        continue
    c = sol.sten[k]
    name = net.segs[j["parent"]].vessel
    ip = net.segs[j["parent"]].i1
    qbar = case["hyperemia"]["q_mean"][ip]
    dpv = c["kv"] * qbar / MMHG
    dpb = c["kt"] * abs(qbar) * qbar / MMHG
    st = j["sten"]
    rows.append((name, st.dr, qbar, dpv, dpb, c))
    print(f"{name:12s} {st.dr*100:5.0f} {qbar*1e6:8.2f} {dpv:8.2f} {dpb:8.2f} {dpv+dpb:7.2f} "
          f"{dpb/(dpv+dpb)*100:6.1f}")

# what would a realistically pulsatile (diastole-dominant) hyperemic waveform do to the
# quadratic term?  <|q|q> = <q>^2 * (1 + CV^2) for a symmetric-ish forward-only waveform.
qin = rec["qin"].sum(1)
cv_model = qin.std() / qin.mean()
print(f"\nmodel hyperemic inflow CV = {cv_model:.3f}  ->  <q^2>/<q>^2 = {1+cv_model**2:.3f}")
print("literature hyperemic LAD velocity CV ~ 0.5-0.7  ->  <q^2>/<q>^2 ~ 1.25-1.50")
for name, dr, qbar, dpv, dpb, c in rows:
    for cv in (0.5, 0.7):
        f = (1 + cv**2) / (1 + cv_model**2)
        new = dpv + dpb * f
        old = dpv + dpb
        ffr_old = S["vessels"][name]["ffr_distal"]
        print(f"  {name:12s} DR={dr*100:3.0f}%  dP {old:5.2f} -> {new:5.2f} mmHg (CV={cv}) "
              f"=> FFR shift {-(new-old)/S['pa_mean_mmhg']:+.3f} (from {ffr_old:.3f})")

# --- numerical knob sensitivity ---
print("\n=== sensitivity of FFR to numerical knobs (same tree) ===")
base = None
for label, kw in [("default (smooth=0.05, total junc)", {}),
                  ("smooth=0.0", dict(smooth=0.0)),
                  ("junction_pressure='static'", dict(junction_pressure="static")),
                  ("cfl=0.15", dict(cfl=0.15)),
                  ("dx=1mm", dict(dx=1.0e-3))]:
    p = Params(flow_exponent=2.7, **kw)
    VV = load_tree(tree, p)
    cc = run_case(VV, p, q_total=6.05e-6, do_rest=False, verbose=False)
    SS = summarize(cc, p, VV)
    f = {n: d["ffr_distal"] for n, d in SS["vessels"].items()}
    if base is None:
        base = f
        print(f"  {label:34s} " + "  ".join(f"{n}={v:.4f}" for n, v in list(f.items())[:4]))
    else:
        dmax = max(abs(f[n] - base[n]) for n in f)
        print(f"  {label:34s} max |dFFR| vs default = {dmax:.4f}")
