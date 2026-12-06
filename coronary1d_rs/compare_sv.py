"""Overlay the 1D solver's outlet waveforms on SimVascular's 3D result, cap by cap.

This is the first waveform-level comparison in the project. Everything before it compared
cycle MEANS (FFR), which hides timing entirely -- a model can get the mean right while
peaking in the wrong half of the beat.

To be a fair test both sides must share the geometry AND the outlet model:
  * geometry   extracted from the same STL the 3D run used
  * outlets    the coronary RCRCR + intramyocardial model, read from the project's
               cort.dat, because that is what the FSI simulation used. Running plain RCR
               here would peak in systole against SimVascular's diastole and the whole
               disagreement would be our own wrong boundary condition.
  * flows      per-terminal resting flow implied by cort.dat's resistances

    python compare_sv.py <tree.json> <project_dir> <sv_waves.json> [--out png]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.join(os.path.dirname(HERE), "coronary1d")
sys.path.insert(0, HERE)
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "tools"))

from bridge import run_native, step_count                       # noqa: E402
from coronary1d import Params, load_tree                        # noqa: E402
from coronary1d.network import Network                          # noqa: E402
from coronary1d.params import MMHG                              # noqa: E402
from coronary1d.waveforms import aortic_pressure_fun            # noqa: E402
from coronary1d.windkessel import calibrate_outlets, hyperemic  # noqa: E402


def _flow_file(project):
    """SimVascular's prescribed inlet waveform: two columns, t [s] and Q [cm^3/s].

    Sign convention: an inflow is written NEGATIVE (into the domain) in SimVascular, so
    flip it if the mean is negative. Returns (t, Q in m^3/s).
    """
    cands = glob.glob(os.path.join(project, "**", "inflow*.flow"), recursive=True)
    cands = [c for c in cands if "1d" not in os.path.basename(c).lower()] or cands
    if not cands:
        raise SystemExit(f"no inflow*.flow under {project}")
    rows = []
    for line in open(cands[0], errors="ignore"):
        p = line.split()
        if len(p) == 2:
            try:
                rows.append((float(p[0]), float(p[1])))
            except ValueError:
                pass
    if not rows:
        raise SystemExit(f"{cands[0]}: no 2-column data")
    arr = np.asarray(rows)
    q = arr[:, 1] * 1e-6                      # cm^3/s -> m^3/s
    if q.mean() < 0:
        q = -q
    print(f"  inflow file: {os.path.basename(cands[0])}, {len(q)} samples")
    return arr[:, 0], q


def _pim_table(cort_path):
    """First coronary entry's Pim table from cort.dat: (t [s], p [barye])."""
    vals = [l.strip() for l in open(cort_path) if l.strip()]
    i = 0
    n = int(float(vals[i].split()[0])); i += 1
    if i < len(vals) and len(vals[i].split()) == 1 and float(vals[i]) == n:
        i += 1
    k = 0
    while i < len(vals) and len(vals[i].split()) == 1 and k < 11:
        i += 1; k += 1
    rows = []
    while i < len(vals) and len(vals[i].split()) == 2 and len(rows) < n:
        t, p = vals[i].split()
        rows.append((float(t), float(p)))
        i += 1
    arr = np.asarray(rows)
    return arr[:, 0], arr[:, 1]


def map_caps(items, project, bc_units, hyperemia_factor, p_venous_mmhg):
    """Terminal vessel -> nearest coronary cap, with the resting flow cort.dat implies."""
    from vmr_bcs import load as load_bcs
    bc = load_bcs(project, bc_units)
    cor = {n: d for n, d in bc["outlets"].items()
           if d["kind"] == "CORONARY" and d.get("centroid_mm") is not None}
    if not cor:
        raise SystemExit("no coronary outlets with centroids in that project")
    pa, pv = 90.0 * MMHG, p_venous_mmhg * MMHG
    tf, used = {}, {}
    for v in items:
        if any(w.get("parent") == v["name"] for w in items):
            continue
        cl = v.get("_centerline_mm")
        if not cl:
            raise SystemExit(f"{v['name']} has no _centerline_mm; re-run stl_to_tree")
        ends = [np.asarray(cl[-1]), np.asarray(cl[0])]
        name, d, dist = min(
            ((n, dd, float(np.linalg.norm(dd["centroid_mm"] - e)))
             for n, dd in cor.items() for e in ends), key=lambda t: t[2])
        # cort.dat holds the resistance for the condition the run used; for a *_HYPER
        # result that is already dilated, and terminal_flows wants RESTING flow
        q = (pa - pv) / d["Rtot_SI"] * hyperemia_factor
        tf[v["name"]] = q
        used[v["name"]] = (name, dist, q)
    return tf, used


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tree")
    ap.add_argument("project")
    ap.add_argument("sv_waves")
    ap.add_argument("--bc-units", default="cm")
    ap.add_argument("--outlet", choices=("coronary", "rcr"), default="coronary")
    ap.add_argument("--sv-flow-inlet", action="store_true",
                    help="drive the inlet with the project's measured inflow.flow "
                         "waveform, which is the boundary condition SimVascular used. "
                         "Implies the SV cycle period")
    ap.add_argument("--sv-ostium", action="store_true",
                    help="drive the inlet with the pressure the 3D result shows AT THE "
                         "OSTIA (needs sv_waveforms.py --probe). This is the matched "
                         "condition for a coronary-only domain")
    ap.add_argument("--sv-pim", action="store_true",
                    help="use the measured Pim(t) from cort.dat instead of the synthetic "
                         "LV half-sine")
    ap.add_argument("--sv-inflow", action="store_true",
                    help="drive the 1D inlet with SimVascular's own measured inflow "
                         "pressure and cycle period instead of the synthetic 120/80. "
                         "Removes the largest known source of disagreement: the "
                         "reference averages 72.6 mmHg over a shorter beat")
    ap.add_argument("--out", default="sv_vs_1d.png")
    ap.add_argument("--show", action="store_true",
                    help="open an interactive window (zoom/pan) as well as saving the png")
    a = ap.parse_args()

    items = json.load(open(a.tree))["vessels"]
    par = Params(flow_exponent=2.7, taper_grad_len=2.0e-3, outlet_model=a.outlet)
    tf, used = map_caps(items, a.project, a.bc_units,
                        par.hyperemia_factor, par.p_venous_mmhg)
    par.terminal_flows = tf
    q_total = sum(tf.values())

    print("terminal -> SimVascular cap:")
    for vn, (cn, dist, q) in used.items():
        flag = "   <-- far, mapping suspect" if dist > 5.0 else ""
        print(f"  {vn:22s} -> {cn:12s} {dist:5.2f} mm   Q_rest {q*1e6:6.3f} mL/s{flag}")
    print(f"  total {q_total*1e6:.3f} mL/s, outlet model = {a.outlet}\n")

    sv = json.load(open(a.sv_waves))

    if a.sv_pim:
        # cort.dat's Pim table is (t [s], p [barye]); all coronary entries in a project
        # share one waveform, scaled per outlet. Use the LEFT one (the larger) as the
        # base and let pim_scale handle the right-sided vessels, which is how the model
        # is parameterised.
        from vmr_bcs import find_sim_dir, parse_cort
        cor_e = parse_cort(os.path.join(find_sim_dir(a.project), "cort.dat"))
        raw = _pim_table(os.path.join(find_sim_dir(a.project), "cort.dat"))
        tp, pp = raw
        Tp = float(tp[-1]) if tp[-1] > 0 else 1.0
        pim_pa = pp * 0.1                       # barye -> Pa
        par.pim_fun = lambda t, _t=tp, _p=pim_pa, _T=Tp: float(
            np.interp(t % _T, _t, _p, period=_T))
        print(f"Pim from cort.dat: period {Tp:.4f} s, "
              f"mean {pim_pa.mean() / MMHG:.2f} mmHg, max {pim_pa.max() / MMHG:.2f}")

    ost = [k for k in sv["caps"] if k.startswith("ostium::")]
    if a.sv_ostium and ost:
        # The matched inlet for a coronary-only domain: the pressure the aorta actually
        # delivers to each ostium in the 3D run. Their inflow BC sits at the AORTIC inlet,
        # which is not a boundary of this model at all -- imposing it here drove 71 mL/s
        # into three coronaries and blew up.
        tsv0 = np.asarray(sv["t"])
        P = np.mean([np.asarray(sv["caps"][k]["p_mmhg"]) for k in ost], axis=0) * MMHG
        T = float(tsv0[-1] + (tsv0[1] - tsv0[0]))
        par.period = T
        p_mean = float(np.mean(P))

        def pa_fun(t, _t=tsv0, _p=P, _T=T):
            return float(np.interp(t % _T, _t, _p, period=_T))

        spread = [float(np.mean(sv["caps"][k]["p_mmhg"])) for k in ost]
        print(f"inlet = mean OSTIAL pressure from the 3D result: period {T:.4f} s, "
              f"mean {p_mean / MMHG:.1f} mmHg")
        print(f"  per-ostium means {np.round(spread, 1).tolist()} mmHg "
              f"(spread {max(spread) - min(spread):.1f}; the solver takes one inlet "
              f"waveform for all roots)")
    elif a.sv_flow_inlet:
        tq, qq = _flow_file(a.project)
        Tq = float(tq[-1])
        par.period = Tq
        par.inlet_flow_fun = lambda t, _t=tq, _q=qq, _T=Tq: float(
            np.interp(t % _T, _t, _q, period=_T))
        # a pressure scale is still needed for calibration and for p_ref
        pin = np.asarray(sv["caps"]["inflow"]["p_mmhg"]) * MMHG
        p_mean = float(np.mean(pin))
        T = Tq

        def pa_fun(t, _m=p_mean):
            return _m

        print(f"inlet FLOW from inflow.flow: period {Tq:.4f} s, "
              f"mean {np.mean(qq) * 1e6:.2f} mL/s, "
              f"peak {np.max(qq) * 1e6:.2f} mL/s")
    elif a.sv_inflow:
        # The snapshots span one beat, so the inflow cap's pressure IS the aortic
        # waveform the 3D run saw. Using it removes the inlet as a free variable.
        tsv0 = np.asarray(sv["t"])
        pin = np.asarray(sv["caps"]["inflow"]["p_mmhg"]) * MMHG
        dt_sv = float(sv["dt"]) * (tsv0[1] - tsv0[0]) / max(float(sv["dt"]), 1e-30)
        T = float(tsv0[-1] + (tsv0[1] - tsv0[0]))      # one sample beyond the last
        par.period = T
        p_mean = float(np.mean(pin))

        def pa_fun(t, _t=tsv0, _p=pin, _T=T):
            return float(np.interp(t % _T, _t, _p, period=_T))

        print(f"inlet from SimVascular: period {T:.4f} s, "
              f"mean {p_mean / MMHG:.1f} mmHg, "
              f"range {pin.min() / MMHG:.1f}-{pin.max() / MMHG:.1f} mmHg")
    else:
        pa_fun, T, p_mean = aortic_pressure_fun(par, None)
        print(f"inlet synthetic: period {T:.3f} s, mean {p_mean / MMHG:.1f} mmHg")

    V = load_tree(a.tree, par)
    net = Network(V, par)
    wk = hyperemic(calibrate_outlets(net, par, p_mean, q_total), par)
    nsteps, dt = step_count(net, par, T)
    print(f"{len(V)} vessels, {net.n_nodes} nodes, dt={dt*1e6:.1f} us, "
          f"{nsteps} steps/cycle")
    res = run_native(net, par, wk, pa_fun, T, p_mean, tag="cmp")
    print(f"  solved in {res['wall']:.1f}s, cycles={res['cycles']}, "
          f"converged={res['converged']}")

    rec = res["rec"]
    term_names = [net.segs[s].vessel for s in net.terminals]
    # pair our terminal with the SV cap it was matched to
    pairs = [(vn, used[vn][0]) for vn in term_names if vn in used]
    pairs = [(v, c) for v, c in pairs
             if c in sv["caps"] and not c.startswith("ostium::")]
    if not pairs:
        raise SystemExit("no terminal matched a cap present in the SV waveforms")

    rho = par.rho
    t1 = rec["t"]
    tsv = np.asarray(sv["t"])
    print(f"\n{'our vessel':22s} {'SV cap':12s} "
          f"{'p mean 1D':>10s} {'p mean SV':>10s} {'q mean 1D':>10s} {'q mean SV':>10s}")
    rows = []
    for vn, cn in pairs:
        i = term_names.index(vn)
        p1 = rec["pout"][:, i] / MMHG
        q1 = rec["qout"][:, i] * 1e6
        psv = np.asarray(sv["caps"][cn]["p_mmhg"])
        qsv = np.asarray(sv["caps"][cn]["q_ml_s"])
        rows.append((vn, cn, t1, p1, q1, tsv, psv, qsv))
        print(f"{vn:22s} {cn:12s} {p1.mean():10.2f} {psv.mean():10.2f} "
              f"{q1.mean():10.4f} {qsv.mean():10.4f}")

    # timing is the point: when does flow peak, relative to peak pressure?
    print(f"\n{'cap':12s} {'peak-flow lag 1D':>18s} {'peak-flow lag SV':>18s}")
    for vn, cn, t1_, p1, q1, ts, ps, qs in rows:
        lag1 = (t1_[int(np.argmax(q1))] - t1_[int(np.argmax(rec['pa']))]) * 1e3
        lagsv = (ts[int(np.argmax(qs))] - ts[int(np.argmax(ps))]) * 1e3
        print(f"{cn:12s} {lag1:15.0f} ms {lagsv:15.0f} ms")

    plot(rows, a.out, rho, a.show)
    return 0


def plot(rows, path, rho, show=False):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(rows)
    fig, ax = plt.subplots(2, n, figsize=(5.4 * n, 7.4), squeeze=False,
                           facecolor="#12171d")
    for j, (vn, cn, t1, p1, q1, ts, ps, qs) in enumerate(rows):
        # Both flows are already in mL/s here, so mass flow is Q * rho in CGS
        # (1.06 g/cm^3). Using the SI density (1060 kg/m^3) on a mL/s number inflates it
        # 1000x -- which it silently did, burying the 1D curve against a 2000 g/s axis.
        for k, (lab, y1, ysv) in enumerate(
                (("pressure [mmHg]", p1, ps),
                 ("mass flow [g/s]", q1 * rho * 1e-3, qs * rho * 1e-3))):
            A = ax[k][j]
            A.plot(t1, y1, color="#5BA8F5", lw=1.6, label="1D solver")
            A.plot(ts, ysv, color="#F0637F", lw=1.6, ls="--", marker="o", ms=3,
                   label="SimVascular 3D")
            A.set_facecolor("#19202a")
            A.set_title(f"{cn}  ({vn})" if k == 0 else "", color="#e8eef5", fontsize=9)
            A.set_xlabel("t [s]", color="#8899aa", fontsize=8)
            A.set_ylabel(lab, color="#e8eef5", fontsize=9)
            A.tick_params(colors="#8899aa", labelsize=7)
            A.grid(True, color="#2a3542", lw=0.5)
            A.legend(fontsize=7, facecolor="#1b222b", edgecolor="#2a3542",
                     labelcolor="#e8eef5")
            for sp in A.spines.values():
                sp.set_color("#2a3542")
    fig.suptitle("1D solver vs SimVascular 3D — coronary outlets, hyperemia",
                 color="#e8eef5", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=130, facecolor="#12171d")
    print(f"\nwrote {os.path.abspath(path)}")
    if show:
        plt.show()


if __name__ == "__main__":
    sys.exit(main())
