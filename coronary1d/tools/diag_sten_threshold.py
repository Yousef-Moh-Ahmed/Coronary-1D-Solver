"""What detection threshold separates disease from a genuinely wobbly lumen?

`diag_radius_crosscheck.py` showed the +-25% radius variation on svCoronaryNormal is REAL
(slice area and inscribed radius agree, corr 0.68-0.94), so the detector is not being fed
noise -- it is calling every trough of a wobbly vessel a stenosis at `sten_min_dr` = 0.10.

That matters twice over: each lesion cuts a new segment, and dt follows the smallest cell
anywhere, so spurious lesions cost accuracy AND ~7x the solve time.

Scores a threshold sweep on both corpora at once:
  svCoronaryNormal  a model with no significant disease -> want few lesions, large dt
  generated trees   lesions carved to a KNOWN depth     -> must still be detected

    python tools/diag_sten_threshold.py
"""
import glob
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from coronary1d import Network, Params, load_tree

REAL = os.path.join(ROOT, "trees", "_v_svCoronaryNormal.json")
GEN = sorted(glob.glob(os.path.join(ROOT, "examples", "tree_*.json")))
THRESHOLDS = (0.10, 0.20, 0.25, 0.30, 0.40)


def stats(path, thr):
    par = Params(flow_exponent=2.7, sten_min_dr=thr)
    V = load_tree(path, par)
    net = Network(V, par)
    nst = sum(len(v.stenoses) for v in V.values())
    dxn = net.dxn
    dt = par.cfl * np.min(dxn / (net.c0 + par.u_margin))
    return nst, len(net.segs), net.n_nodes, dt, int(np.ceil(par.period / dt))


print("svCoronaryNormal (no significant disease expected)")
print(f"{'sten_min_dr':>12s} {'lesions':>8s} {'segs':>6s} {'nodes':>6s} "
      f"{'dt us':>7s} {'steps/cycle':>12s} {'speedup':>8s}")
base = None
for t in THRESHOLDS:
    n, sg, nd, dt, st = stats(REAL, t)
    if base is None:
        base = st * nd
    print(f"{t:12.2f} {n:8d} {sg:6d} {nd:6d} {dt*1e6:7.1f} {st:12d} "
          f"{base / (st * nd):8.2f}x")

print("\ngenerated trees (carved lesions MUST survive)")
print(f"{'sten_min_dr':>12s} {'lesions':>8s} {'deepest DR%':>12s} {'trees w/ 0':>11s}")
for t in THRESHOLDS:
    tot, deep, zero = 0, [], 0
    for p in GEN:
        par = Params(flow_exponent=2.7, sten_min_dr=t)
        V = load_tree(p, par)
        n = sum(len(v.stenoses) for v in V.values())
        tot += n
        if n == 0:
            zero += 1
        for v in V.values():
            for s in v.stenoses:
                deep.append(s.dr)
    print(f"{t:12.2f} {tot:8d} {max(deep)*100 if deep else 0:12.1f} {zero:11d}")

print("\nA generated tree with ZERO detected lesions means a real stenosis was missed.")
print("Pick the largest threshold that keeps that column at 0.")
