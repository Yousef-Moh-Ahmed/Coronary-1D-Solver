"""Drop-in replacement for tools/solve_extracted.py backed by the Rust solver.

Same CLI, same output JSON, ~150x faster. The GUI invokes the solve stage as a
subprocess, so switching is a matter of pointing it at this file.

    python solve_native.py <tree.json> [--out-json ffr.json]

Falls back to the Python solver with a printed warning if the binary is missing, so a
machine without the Rust toolchain still works -- just slowly. Correctness is identical
either way: validate.py checks both paths agree to <1e-9 FFR on every committed tree.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.join(os.path.dirname(HERE), "coronary1d")
sys.path.insert(0, HERE)
sys.path.insert(0, PROJ)

from bridge import EXE, run_native, setup, step_count      # noqa: E402
from coronary1d import summarize                            # noqa: E402
from coronary1d.params import MMHG                          # noqa: E402
from coronary1d.solver import Solver                        # noqa: E402


def _waves(res, net, par):
    """Last cycle's inlet/outlet waveforms, for the GUI panels.

    Mass flow (g/s) alongside volumetric (mL/s): the request was mass flow rate, but
    clinical numbers are quoted volumetrically, so carry both and let the plot pick.
    Empty when the Python solver ran -- it records a different `rec` shape.
    """
    rec = res.get("rec") or {}
    t = np.asarray(rec.get("t", []))
    if t.size == 0 or "pout" not in rec:
        return {}
    rho = par.rho
    return dict(
        t=t.tolist(),
        pa_mmhg=(np.asarray(rec["pa"]) / MMHG).tolist(),
        roots=[net.segs[s].vessel for s in net.roots],
        terminals=[net.segs[s].vessel for s in net.terminals],
        # bridge already returns these as (samples, channels); do NOT transpose again
        qin_g_s=(np.asarray(rec["qin"]) * rho * 1e3).tolist(),
        qout_g_s=(np.asarray(rec["qout"]) * rho * 1e3).tolist(),
        pout_mmhg=(np.asarray(rec["pout"]) / MMHG).tolist(),
        rho=rho,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tree")
    ap.add_argument("--flow-exponent", type=float, default=2.7)
    ap.add_argument("--q-per-terminal", type=float, default=0.55,
                    help="resting flow per terminal, mL/s")
    ap.add_argument("--taper-grad-len-mm", type=float, default=2.0)
    ap.add_argument("--flow-from-calibre", action="store_true",
                    help="total resting flow from the root vessels' calibre "
                         "(van der Giessen 2011) instead of --q-per-terminal x terminals")
    ap.add_argument("--hr", type=float, help="patient heart rate, bpm (default 67)")
    ap.add_argument("--bp", help="patient cuff pressure SYS/DIA mmHg (default 120/80)")
    ap.add_argument("--legacy-numerics", action="store_true",
                    help="Params defaults instead of params.MEASURED_GEOMETRY (the "
                         "3D-validated settings for extracted geometry)")
    ap.add_argument("--outlet", choices=("coronary", "rcr"), default=None,
                    help="outlet model (default params.APP_OUTLET_MODEL = coronary: "
                         "intramyocardial pressure; rcr = plain 3-element Windkessel)")
    ap.add_argument("--min-cycles", type=int, default=None,
                    help="override Params.min_cycles (default 3)")
    ap.add_argument("--max-cycles", type=int, default=None,
                    help="override Params.max_cycles (default 10)")
    ap.add_argument("--out-json")
    ap.add_argument("--python", action="store_true",
                    help="force the reference solver (for comparison)")
    ap.add_argument("--inlet-csv", metavar="PATH",
                    help="measured inlet pressure, CSV time_s,pressure_mmHg (one cycle, "
                         "header row). Replaces the synthetic waveform; --hr/--bp are "
                         "ignored and the period comes from the CSV")
    a = ap.parse_args()

    inlet = None
    if a.inlet_csv:
        from coronary1d.inlet_csv import InletCSVError, validate_inlet_csv
        try:
            inlet = validate_inlet_csv(a.inlet_csv)
        except InletCSVError as e:
            print(f"inlet CSV rejected: {e}", file=sys.stderr)
            return 2
        if a.hr or a.bp:
            print("--hr/--bp ignored: inlet pressure comes from the CSV")

    if a.flow_from_calibre:
        from coronary1d.windkessel import rest_flow_from_calibre
        items = json.load(open(a.tree))["vessels"]
        n_term = sum(1 for v in items if not any(w.get("parent") == v["name"] for w in items))
        q_cal = rest_flow_from_calibre(items)
        a.q_per_terminal = q_cal / max(n_term, 1)
        print(f"rest flow from root calibre: {q_cal:.2f} mL/s over {n_term} terminals")
    from coronary1d.params import MEASURED_GEOMETRY, patient_params
    extra = {} if a.legacy_numerics else dict(MEASURED_GEOMETRY)
    if inlet is None:
        extra.update(patient_params(a.hr, a.bp))
    else:
        from coronary1d.inlet_csv import params_from_csv
        extra.update(params_from_csv(inlet))
    if a.min_cycles is not None:
        extra["min_cycles"] = a.min_cycles
    if a.max_cycles is not None:
        extra["max_cycles"] = a.max_cycles
    from coronary1d.params import APP_OUTLET_MODEL
    from coronary1d.windkessel import pim_scale_by_side
    extra["outlet_model"] = a.outlet or APP_OUTLET_MODEL
    if extra["outlet_model"] == "coronary":
        extra["pim_scale_by_vessel"] = pim_scale_by_side(json.load(open(a.tree))["vessels"])
    par, V, net, pa_fun, T, p_mean, wk, q_total = setup(
        a.tree, a.q_per_terminal, a.flow_exponent, a.taper_grad_len_mm * 1e-3,
        extra=extra, pressure_csv=inlet["path"] if inlet else None)
    print("numerics: " + ("Params defaults (--legacy-numerics)" if a.legacy_numerics else
                          "3D-validated for extracted geometry (params.MEASURED_GEOMETRY)"))
    if inlet:
        from coronary1d.inlet_csv import describe
        print("\n".join(describe(inlet)))
        print(f"LV systolic pressure from inlet CSV: {par.p_lv_sys_mmhg:.2f} mmHg")
    else:
        print(f"aortic pressure: {par.p_sys_mmhg:.0f}/{par.p_dia_mmhg:.0f} mmHg at "
              f"{60.0 / par.period:.0f} bpm" + ("" if (a.hr or a.bp) else
                                             "  (generic: pass --bp SYS/DIA --hr BPM)"))
    print(f"outlets: {par.outlet_model}")
    nsteps, dt = step_count(net, par, T)
    nles = sum(len(v.stenoses) for v in V.values())

    print(f"{os.path.basename(a.tree)}: {len(V)} vessels, "
          f"{sum(1 for v in V.values() if v.parent is None)} root(s), "
          f"{len(net.terminals)} terminal(s)")
    print(f"q_total = {q_total * 1e6:.2f} mL/s at rest "
          f"({a.q_per_terminal} mL/s per terminal)")
    print(f"\ndetected {nles} lumped lesion(s)")
    print(f"  nodes={net.n_nodes}  segments={len(net.segs)}  "
          f"terminals={len(net.terminals)}  junctions={len(net.junctions)}  "
          f"mean Pa={p_mean / MMHG:.1f} mmHg")
    print(f"  -- hyperemia run\n    dt={dt * 1e6:.1f} us, {nsteps} steps/cycle")

    use_native = not a.python and os.path.exists(EXE)
    if not a.python and not use_native:
        print(f"  WARNING: native solver not built ({EXE}); falling back to Python.")
        print("           build it with: cargo build --release")
    t0 = time.perf_counter()
    if use_native:
        res = run_native(net, par, wk, pa_fun, T, p_mean, tag="solve")
    else:
        sol = Solver(net, par, wk, pa_fun, T, p_mean, verbose=True)
        res = sol.run()
        res["pa_mean"] = float(np.mean(res["rec"]["pa"]))
    wall = time.perf_counter() - t0
    print(f"    done in {wall:.1f}s, cycles={res['cycles']}, "
          f"converged={res['converged']}  [{'native' if use_native else 'python'}]")

    # Mass balance. For a periodic solution dA/dt integrates to zero over a cycle, so
    # cycle-mean inlet flow must equal cycle-mean outlet flow. This went unchecked for a
    # long time and was hiding a 19% error on extracted geometry; always look.
    qm = res["q_mean"]
    qin = sum(qm[net.first[s]] for s in net.roots)
    qout = sum(qm[net.last[s]] for s in net.terminals)
    imb = 100 * abs(qin - qout) / max(abs(qin), 1e-30)
    print(f"\nmass balance: inlet {qin * 1e6:.4f}  outlet {qout * 1e6:.4f} mL/s  "
          f"-> {imb:.2f}%" + ("   <-- LARGE, flows are not trustworthy" if imb > 5 else ""))
    from coronary1d.ffr import segment_mass_balance
    seg_mb, seg_lines = segment_mass_balance(res, net)
    print("\n".join(seg_lines))

    nz = res["noise"]
    if nz["max_mmhg"] > par.noise_warn_mmhg:
        print(f"  WARNING: numerical ringing {nz['max_mmhg']:.3f} mmHg at the "
              f"{nz['end']} end of {nz['vessel']}")
    print(f"\nmean Pa {res['pa_mean'] / MMHG:.1f} mmHg   cycles {res['cycles']}   "
          f"converged {res['converged']}   ringing {nz['max_mmhg']:.3f} mmHg "
          f"@ {nz['vessel']}")

    S = summarize(dict(net=net, T=T, p_mean_aortic=p_mean, hyperemia=res), par, V)
    print(f"\n{'vessel':22s} {'FFR':>8s} {'FFR_min':>8s} {'q mL/s':>8s} {'les':>4s}  lesions")
    for n, d in S["vessels"].items():
        les = "; ".join(f"DR{st['diameter_reduction']*100:.0f}% "
                        f"dP{st['pressure_drop_mmhg']:.1f}" for st in d["stenoses"])
        flag = "  <-- FFR<=0.80" if d["ffr_distal"] <= 0.8 else ""
        print(f"{n:22s} {d['ffr_distal']:8.4f} {d['ffr_min']:8.4f} "
              f"{d['mean_flow_ml_s']:8.3f} {len(d['stenoses']):4d}  {les}{flag}")

    f = [d["ffr_distal"] for d in S["vessels"].values()]
    print(f"\nFFR range {min(f):.4f} .. {max(f):.4f}   "
          f"{sum(1 for v in f if v <= 0.80)}/{len(f)} vessels at or below 0.80")
    from coronary1d.ffr import result_problems
    problems = result_problems(S, imb)
    if problems:
        print("\nRESULT INVALID -- these numbers are not FFR:\n  " + "\n  ".join(problems))

    if a.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
        if inlet:                       # keys only exist for a CSV inlet
            from coronary1d.inlet_csv import result_keys
            inlet_keys = result_keys(inlet)
        else:
            inlet_keys = {}
        with open(a.out_json, "w") as fh:
            json.dump({"source": os.path.basename(a.tree), **inlet_keys,
                       "pa_mean_mmhg": S["pa_mean_mmhg"],
                       "converged": bool(S["hyperemia_converged"]),
                       "valid": not problems, "problems": problems,
                       "solver": "native" if use_native else "python",
                       "ffr_distal": {n: d["ffr_distal"] for n, d in S["vessels"].items()},
                       "n_lesions": {n: len(d["stenoses"]) for n, d in S["vessels"].items()},
                       "centerline": {n: {"x_cm": d["centerline"]["x_cm"],
                                          "ffr": d["centerline"]["ffr"]}
                                      for n, d in S["vessels"].items()},
                       "lesions": {n: [{"dr": st["diameter_reduction"],
                                        "r_min_mm": st["r_min_mm"],
                                        "dp_mmhg": st["pressure_drop_mmhg"]}
                                       for st in d["stenoses"]]
                                   for n, d in S["vessels"].items()},
                       "mass_balance": {"inlet_ml_s": qin * 1e6,
                                        "outlet_ml_s": qout * 1e6,
                                        "imbalance_pct": imb,
                                        "segments": seg_mb},
                       # last cycle, for the waveform panels in stl_viewer
                       "waves": _waves(res, net, par)},
                      fh, indent=1)
        print(f"\nwrote {a.out_json}")
    return 3 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
