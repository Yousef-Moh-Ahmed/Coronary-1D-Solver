"""Cross-check the 1D solver against svZeroDSolver (SimVascular's 0D solver).

WHY: svZeroDSolver implements the *same* Young-Tsai lesion model with the *same*
Kt = 1.52, written independently by another group. Its BloodVessel element drop is

    dP = R_poiseuille*Q + stenosis_coefficient*|Q|*Q + L*dQ/dt

which is term-for-term our lumped element (kv*q + kt*|q|q + L*dq/dt). So feeding our
coefficients into their solver isolates the *machinery* -- PDE discretisation, junction
Newton solves, RCR implementation, cycle averaging -- from the coefficients themselves.

WHAT THIS DOES AND DOES NOT TEST
  tests     : network assembly, outlet behaviour, lesion drop, cycle-averaged FFR
  does not  : our coefficients (we hand them ours), nor our geometry pipeline

This is also the PLAN.md Step 1 decision experiment: if 0D reproduces 1D FFR within
~0.01 everywhere, resolving each vessel as a PDE buys nothing and svZeroDSolver is the
better engine. If it diverges on diffuse or serial lesions, the 1D resolution is earning
its cost.

    python tools/crosscheck_svzerod.py            # all example trees
    python tools/crosscheck_svzerod.py tree_9     # one tree
"""
import glob
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from coronary1d import Params, load_tree, run_case, summarize
from coronary1d.params import MMHG
from coronary1d.solver import Solver
from coronary1d.waveforms import aortic_pressure_fun

Q_TOTAL = 6.05e-6
FLOW_EXPONENT = 2.7
N_CYCLES = 15
N_PTS = 201


def _trapz(y, x):
    return float(np.trapezoid(y, x) if hasattr(np, "trapezoid") else np.trapz(y, x))


def seg_rlc(vessel, x0, x1, par, with_compliance, n=400):
    """Poiseuille resistance, inertance and compliance of one healthy segment.

    R = 8 mu/pi * int dx/r^4        L = rho/pi * int dx/r^2
    C = 3*l*pi*r^2 / (2*g)          with g = Eh/r0 = k1 exp(k2 r) + k3
    (the 0D compliance of Pfaller et al. Eq. 14, rewritten through our stiffness law)
    """
    x = np.linspace(x0, x1, n)
    r = np.interp(x, vessel.x_prof, vessel.r_prof)
    R = 8 * par.mu / math.pi * _trapz(1.0 / r ** 4, x)
    L = par.rho / math.pi * _trapz(1.0 / r ** 2, x)
    C = 0.0
    if with_compliance:
        g = par.k1 * np.exp(par.k2 * r) + par.k3
        C = 3 * math.pi / 2 * _trapz(r ** 2 / g, x)
    return R, L, C


def build_0d(V, net, par, wk, pa_fun, period, with_compliance):
    """Map our segmented tree onto an svZeroDSolver config.

    Each of our PDE segments becomes one BloodVessel element; each lumped lesion becomes
    its own BloodVessel element carrying only the excess (kv, kt, L_sten). Elements are
    chained by NORMAL_JUNCTIONs, so the 0D topology mirrors the 1D one exactly.
    """
    # the solver owns the lumped lesion coefficients; reuse them rather than re-deriving
    probe = Solver(net, par, wk, pa_fun, period, 0.0, verbose=False)
    sten_of_parent_seg = {}
    for k, j in enumerate(net.junctions):
        if j["kind"] == "sten":
            sten_of_parent_seg[j["parent"]] = (probe.sten[k], j["sten"])

    t = np.linspace(0.0, period, N_PTS)
    p_in = [float(pa_fun(tt)) for tt in t]

    # one PRESSURE bc per ostium rather than a shared one: a shared bc_name makes the
    # three roots a single node, which svZeroDSolver reports as a singular system
    bcs = [{"bc_name": f"INLET_{n}", "bc_type": "PRESSURE",
            "bc_values": {"P": p_in, "t": t.tolist()}}
           for n, v in V.items() if v.parent is None]

    vessels, junctions = [], []
    chain_of_vessel = {}
    next_id = 0

    for name, v in V.items():
        chain = []
        for s in net.seg_of_vessel[name]:
            seg = net.segs[s]
            R, L, C = seg_rlc(v, seg.x_off, seg.x_off + seg.L, par, with_compliance)
            vals = {"R_poiseuille": R, "L": L}
            if with_compliance:
                vals["C"] = C
            vessels.append({"vessel_id": next_id,
                            "vessel_name": f"{name}__seg{seg.idx}",
                            "vessel_length": seg.L,
                            "zero_d_element_type": "BloodVessel",
                            "zero_d_element_values": vals})
            chain.append(next_id)
            next_id += 1

            if s in sten_of_parent_seg:                      # lesion distal to this segment
                coef, st = sten_of_parent_seg[s]
                vessels.append({"vessel_id": next_id,
                                "vessel_name": f"{name}__lesion@{st.xs * 100:.2f}cm",
                                "vessel_length": max(st.x1 - st.x0, 1e-4),
                                "zero_d_element_type": "BloodVessel",
                                "zero_d_element_values": {
                                    "R_poiseuille": coef["kv"],
                                    "stenosis_coefficient": coef["kt"],
                                    "L": coef["L"],
                                    **({"C": 0.0} if with_compliance else {})}})
                chain.append(next_id)
                next_id += 1
        chain_of_vessel[name] = chain

        for a, b in zip(chain, chain[1:]):                   # serial links inside a vessel
            junctions.append({"junction_name": f"J{a}_{b}",
                              "junction_type": "NORMAL_JUNCTION",
                              "inlet_vessels": [a], "outlet_vessels": [b]})

    for name, v in V.items():                                # bifurcations
        if v.children:
            junctions.append({
                "junction_name": f"Jbif_{name}",
                "junction_type": "NORMAL_JUNCTION",
                "inlet_vessels": [chain_of_vessel[name][-1]],
                "outlet_vessels": [chain_of_vessel[c][0] for c in v.children]})

    by_id = {d["vessel_id"]: d for d in vessels}
    for name, v in V.items():
        if v.parent is None:
            by_id[chain_of_vessel[name][0]]["boundary_conditions"] = {"inlet": f"INLET_{name}"}
        if not v.children:
            s = net.seg_of_vessel[name][-1]
            d = wk[s]
            bc = f"RCR_{name}"
            bcs.append({"bc_name": bc, "bc_type": "RCR",
                        "bc_values": {"Rp": d["R1"], "C": d["C"], "Rd": d["R2"],
                                      "Pd": par.p_venous_mmhg * MMHG}})
            tail = by_id[chain_of_vessel[name][-1]]
            tail.setdefault("boundary_conditions", {})["outlet"] = bc

    cfg = {"boundary_conditions": bcs,
           "simulation_parameters": {"number_of_cardiac_cycles": N_CYCLES,
                                     "number_of_time_pts_per_cardiac_cycle": N_PTS,
                                     "absolute_tolerance": 1e-10},
           "vessels": vessels, "junctions": junctions}
    return cfg, chain_of_vessel


def to_cgs(cfg):
    """Rescale an SI config to CGS (cm, g, s, dyn) -- SimVascular's convention.

    REQUIRED, not cosmetic. In SI this model spans ~27 orders of magnitude
    (stenosis_coefficient ~1e15 against RCR C ~1e-12) and svZeroDSolver's linear solve
    either reports a singular system or segfaults. CGS compresses that to ~12 orders.
    FFR is a pressure ratio, so the rescaling cancels out of the result.

      P: x10   Q: x1e6   R,L: x1e-5   C: x1e5   stenosis_coefficient: x1e-11
    """
    import copy
    cfg = copy.deepcopy(cfg)
    for v in cfg["vessels"]:
        z = v["zero_d_element_values"]
        for key, f in (("R_poiseuille", 1e-5), ("L", 1e-5),
                       ("C", 1e5), ("stenosis_coefficient", 1e-11)):
            if key in z:
                z[key] *= f
    for b in cfg["boundary_conditions"]:
        bv = b["bc_values"]
        if b["bc_type"] == "PRESSURE":
            bv["P"] = [p * 10.0 for p in bv["P"]]
        elif b["bc_type"] == "RCR":
            bv["Rp"] *= 1e-5
            bv["Rd"] *= 1e-5
            bv["C"] *= 1e5
            bv["Pd"] *= 10.0
    return cfg


def compare(tree_path, with_compliance):
    name = os.path.splitext(os.path.basename(tree_path))[0]
    par = Params(flow_exponent=FLOW_EXPONENT)
    V = load_tree(tree_path, par)

    case = run_case(V, par, q_total=Q_TOTAL, do_rest=False, verbose=False)
    S = summarize(case, par, V)
    net = case["net"]
    pa_fun, period, _ = aortic_pressure_fun(par, None)

    cfg, chain = build_0d(V, net, par, case["wk_hyp"], pa_fun, period, with_compliance)

    import svzerod
    df = svzerod.simulate(to_cgs(cfg))

    # cycle-average every element, then read off each vessel's distal element
    stats = {}
    for vn, grp in df.groupby("name", sort=False):
        tt = grp["time"].to_numpy()
        span = tt[-1] - tt[0]
        stats[vn] = {
            "p_out": _trapz(grp["pressure_out"].to_numpy(), tt) / span,
            "p_in": _trapz(grp["pressure_in"].to_numpy(), tt) / span,
            "q": _trapz(grp["flow_in"].to_numpy(), tt) / span,
        }
    id2name = {d["vessel_id"]: d["vessel_name"] for d in cfg["vessels"]}
    roots = [n for n, v in V.items() if v.parent is None]
    pa_0d = float(np.mean([stats[id2name[chain[r][0]]]["p_in"] for r in roots]))

    rows = []
    for vname in V:
        ffr_1d = S["vessels"][vname]["ffr_distal"]
        ffr_0d = stats[id2name[chain[vname][-1]]]["p_out"] / pa_0d
        rows.append((vname, ffr_1d, ffr_0d, ffr_0d - ffr_1d,
                     len(V[vname].stenoses)))
    return name, rows, S["pa_mean_mmhg"], pa_0d / 10.0 / MMHG   # /10: CGS dyn/cm2 -> Pa


def main(argv):
    trees = sorted(glob.glob(os.path.join(ROOT, "examples", "*.json")))
    if argv:
        trees = [t for t in trees
                 if os.path.splitext(os.path.basename(t))[0] in argv]
    for with_C in (False, True):
        tag = "with compliance" if with_C else "rigid (C=0)"
        print(f"\n{'=' * 78}\n0D mapping: {tag}\n{'=' * 78}")
        print(f"{'tree':9s} {'vessel':13s} {'les':>3s} {'FFR 1D':>8s} {'FFR 0D':>8s} {'diff':>8s}")
        worst = []
        for tp in trees:
            tname, rows, pa1, pa0 = compare(tp, with_C)
            for vname, f1, f0, d, nles in rows:
                flag = "  <<<" if abs(d) > 0.01 else ""
                print(f"{tname:9s} {vname:13s} {nles:3d} {f1:8.4f} {f0:8.4f} {d:+8.4f}{flag}")
                worst.append((abs(d), tname, vname, f1, f0))
            print(f"{'':9s} {'(mean Pa mmHg)':13s} {'':3s} {pa1:8.2f} {pa0:8.2f}")
        worst.sort(reverse=True)
        print(f"\n  max |diff| = {worst[0][0]:.4f} at {worst[0][1]}/{worst[0][2]} "
              f"(1D {worst[0][3]:.4f} vs 0D {worst[0][4]:.4f})")
        over = [w for w in worst if w[0] > 0.01]
        print(f"  vessels beyond 0.01: {len(over)} / {len(worst)}")


if __name__ == "__main__":
    main(sys.argv[1:])
