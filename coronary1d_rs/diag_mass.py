"""Does the 3-point filter break mass conservation?

For a periodic solution dA/dt integrates to zero over a cycle, so cycle-mean flow must be
constant along a segment. It is not: on svCoronaryNormal mean flow decays 19% from inlet
to outlets, entirely WITHIN segments (junctions conserve to 0.000%).

Params.smooth applies `qn[I] += eps*(qn[I+1] - 2 qn[I] + qn[I-1])`, which changes the flux
without a matching change to area -- so unlike the filter on (A - A0), it is not
conservative. Sweep it and see.

    python diag_mass.py [tree.json]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.join(os.path.dirname(HERE), "coronary1d")
sys.path.insert(0, HERE)
sys.path.insert(0, PROJ)

from bridge import run_native, setup                 # noqa: E402

TREES = [os.path.join(PROJ, "trees", "_v_svCoronaryNormal.json"),
         os.path.join(PROJ, "examples", "tree_44.json")]
SMOOTH = (0.0, 0.01, 0.02, 0.05, 0.10)


def imbalance(net, qm):
    qin = sum(qm[net.first[s]] for s in net.roots)
    qout = sum(qm[net.last[s]] for s in net.terminals)
    return qin, qout, 100 * abs(qin - qout) / max(abs(qin), 1e-30)


def main():
    trees = [sys.argv[1]] if len(sys.argv) > 1 else TREES
    for tree in trees:
        if not os.path.exists(tree):
            print(f"{tree}: missing"); continue
        print(f"\n=== {os.path.basename(tree)} ===")
        print(f"{'filter':>14s} {'smooth':>7s} {'inlet mL/s':>11s} {'outlet mL/s':>12s} "
              f"{'imbalance':>10s} {'ringing mmHg':>13s} {'min FFR':>9s} {'max FFR':>9s}")
        for cons in (False, True):
            for eps in SMOOTH:
                par, V, net, pa_fun, T, p_mean, wk, q = setup(tree, 0.55, 2.7, 2.0e-3)
                par.smooth = eps
                par.conservative_smooth = cons
                tag = "conservative" if cons else "original"
                try:
                    res = run_native(net, par, wk, pa_fun, T, p_mean, tag="ms", quiet=True)
                except SystemExit as exc:
                    print(f"{tag:>14s} {eps:7.2f}  FAILED: {str(exc)[:46]}")
                    continue
                qin, qout, imb = imbalance(net, res["q_mean"])
                ffr = res["p_mean"] / res["pa_mean"]
                print(f"{tag:>14s} {eps:7.2f} {qin * 1e6:11.4f} {qout * 1e6:12.4f} "
                      f"{imb:9.3f}% {res['noise']['max_mmhg']:13.4f} "
                      f"{ffr.min():9.4f} {ffr.max():9.4f}")
    print("\nsmooth damps 2dx ringing but is applied to q directly, so it is not")
    print("conservative; the trade is mass error against numerical noise.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
