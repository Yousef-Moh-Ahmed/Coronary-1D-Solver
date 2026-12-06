"""Hyperemic/rest coronary inflow waveform diagnostic.

Measures the fingerprint of the missing-extravascular-pressure defect: flow CV,
systolic volume share, and the phase of peak flow relative to peak aortic pressure.
See PLAN.md Step 5 for the target values after p_ext(t) is added.
"""
import os, sys, csv
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from coronary1d import Params, load_tree, run_case, summarize
from coronary1d.params import MMHG

# --- 0. what does the supplied inlet.csv waveform look like? ---
rows = [r for r in csv.reader(open(os.path.join(ROOT, "examples", "inlet.csv")))][1:]
t = np.array([float(r[0]) for r in rows]); q = np.array([float(r[1]) for r in rows])
T = t[-1] - t[0]
qmean = np.trapezoid(q, t) / T
# systole ~ first 1/3 of the beat
sysmask = (t - t[0]) < 0.33 * T
qs = np.trapezoid(q[sysmask], t[sysmask])
tot = np.trapezoid(q, t)
print("=== supplied examples/inlet.csv (measured coronary inflow) ===")
print(f"  period {T:.3f}s  mean {qmean:.2f} mL/s  peak {q.max():.2f} at t={t[np.argmax(q)]:.3f}s")
print(f"  systolic (first 33%) share of volume: {qs/tot*100:.1f}%  -> diastolic {100-qs/tot*100:.1f}%")
print(f"  CV of waveform: {q.std()/q.mean():.3f}   <q^2>/<q>^2 = {np.mean(q**2)/np.mean(q)**2:.3f}")

# --- 1. run the solver ---
tree = os.path.join(ROOT, "examples", "tree_1.json")
par = Params(flow_exponent=2.7)
V = load_tree(tree, par)
case = run_case(V, par, q_total=qmean * 1e-6, verbose=False)
net = case["net"]

print("\n=== terminal RCR calibration (rest -> hyperemia) ===")
print(f"{'vessel':12s} {'Zc':>9s} {'R1/Rtot_r':>10s} {'R1/Rtot_h':>10s} {'tau_rest':>9s} {'tau_hyp':>8s}")
for s in net.terminals:
    dr, dh = case["wk_rest"][s], case["wk_hyp"][s]
    i = net.segs[s].i1
    Zc = par.rho * net.c0[i] / net.A0[i]
    print(f"{dr['vessel']:12s} {Zc:9.2e} {dr['R1']/dr['Rtot']:10.3f} {dh['R1']/dh['Rtot']:10.3f} "
          f"{dr['R2']*dr['C']:9.3f} {dh['R2']*dh['C']:8.3f}")

print("\n=== effective hyperemia achieved vs requested (0.24) ===")
rr = np.array([case["wk_rest"][s]["Rtot"] for s in net.terminals])
rh = np.array([case["wk_hyp"][s]["Rtot"] for s in net.terminals])
print(f"  Rtot_hyp/Rtot_rest per terminal: min {(rh/rr).min():.3f} max {(rh/rr).max():.3f}")

# --- 2. computed hyperemic coronary inflow waveform ---
for tag in ("rest", "hyperemia"):
    rec = case[tag]["rec"]
    tt = rec["t"] - rec["t"][0]
    qin = rec["qin"].sum(axis=1) * 1e6
    pa = rec["pa"] / MMHG
    Tc = tt[-1]
    sysm = tt < 0.33 * Tc
    share = np.trapezoid(qin[sysm], tt[sysm]) / np.trapezoid(qin, tt)
    lag = tt[np.argmax(qin)] - tt[np.argmax(pa)]
    print(f"\n=== computed {tag} total coronary inflow ===")
    print(f"  mean {qin.mean():.2f} mL/s  peak {qin.max():.2f} at t={tt[np.argmax(qin)]:.3f}s "
          f"(Pa peak t={tt[np.argmax(pa)]:.3f}s, lag {lag*1000:+.0f} ms)")
    print(f"  systolic (first 33%) share of volume: {share*100:.1f}%  -> diastolic {100-share*100:.1f}%")
    print(f"  CV {qin.std()/qin.mean():.3f}   <q^2>/<q>^2 = {np.mean(qin**2)/np.mean(qin)**2:.3f}")

S = summarize(case, par, V)
print(f"\nmean Pa {S['pa_mean_mmhg']:.1f} mmHg, converged={S['hyperemia_converged']}, cycles={S['cycles']}")
print(f"CFR (hyp/rest inflow) = {case['hyperemia']['rec']['qin'].sum(1).mean()/case['rest']['rec']['qin'].sum(1).mean():.2f}")
