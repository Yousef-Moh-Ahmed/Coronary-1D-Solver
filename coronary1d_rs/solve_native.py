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
    ap.add_argument("--flow-from-co", type=float, nargs="?", const=5.0, metavar="L_MIN",
                    help="total flow from cardiac output (Blanco 2018): rest = 4.5%% of "
                         "CO (default 5 L/min) times the share of the trees present, "
                         "hyperemic = 2.6 x rest")
    ap.add_argument("--param", action="append", default=[], metavar="NAME=VALUE",
                    help="Params override for experiments, e.g. friction_zeta=2 "
                         "(applied after MEASURED_GEOMETRY and the flow rule)")
    ap.add_argument("--dominance", choices=("right", "left", "co"), default="right",
                    help="coronary dominance for --flow-from-co (default right)")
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
    ap.add_argument("--bc-json", metavar="PATH",
                    help="case boundary conditions (coronary1d.case_bc, format "
                         "coronary1d-case-bc v1): inlet pressure CSV, per-outlet coronary "
                         "Ra/Ram/Rv/Ca/Cim and tabulated Pim, venous pressure. Replaces the "
                         "flow rule, outlet calibration and hyperemia")
    ap.add_argument("--tol", type=float, default=None,
                    help="override Params.tol, the cycle-to-cycle change of the outlet "
                         "cycle-mean flows (relative to the largest) that stops the run")
    from coronary1d import cli_rules            # new flags; every default = old behaviour
    cli_rules.add_arguments(ap)
    a = ap.parse_args()
    msg = cli_rules.check(a, a.bc_json, a.outlet)
    if msg:
        print(msg, file=sys.stderr)
        return 2

    bc = None
    if a.bc_json:
        from coronary1d.case_bc import CaseBCError, load_case_bc
        if a.inlet_csv:
            print("--inlet-csv cannot be combined with --bc-json (the BC file names its "
                  "own inlet CSV)", file=sys.stderr)
            return 2
        if a.outlet == "rcr":
            print("--outlet rcr cannot be combined with --bc-json (case BCs are coronary "
                  "outlets)", file=sys.stderr)
            return 2
        try:
            bc = load_case_bc(a.bc_json)
        except CaseBCError as e:
            print(f"case BC file rejected: {e}", file=sys.stderr)
            return 2
        ign = [f for f, on in (("--hr", a.hr), ("--bp", a.bp),
                               ("--flow-from-calibre", a.flow_from_calibre),
                               ("--flow-from-co", a.flow_from_co)) if on]
        if ign:
            print(f"{', '.join(ign)} ignored: boundary conditions come from the BC file")
        a.hr = a.bp = None
        a.flow_from_calibre = False
        a.flow_from_co = None
        a.inlet_csv = bc["inlet"]["path"]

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

    if a.flow_from_calibre and a.flow_from_co:
        print("--flow-from-calibre and --flow-from-co are two flow rules: give one",
              file=sys.stderr)
        return 2
    if a.flow_from_co and a.outlet_rule == "ansys_kim2010":
        # it would also set hyperemia_factor, silently changing the Kim rule's hyperemia
        print("--flow-from-co cannot be combined with --outlet-rule ansys_kim2010 (that rule "
              "sets its own flow from cardiac output: use --co-l-min)", file=sys.stderr)
        return 2
    if a.flow_from_co:
        from coronary1d.windkessel import rest_flow_from_cardiac_output
        items = json.load(open(a.tree))["vessels"]
        n_term = sum(1 for v in items if not any(w.get("parent") == v["name"] for w in items))
        try:
            q_co, note = rest_flow_from_cardiac_output(items, a.flow_from_co, a.dominance)
        except ValueError as e:
            print(f"--flow-from-co: {e}", file=sys.stderr)
            return 2
        a.q_per_terminal = q_co / max(n_term, 1)
        print(note)
    if a.flow_from_calibre:
        from coronary1d.windkessel import rest_flow_from_calibre
        items = json.load(open(a.tree))["vessels"]
        n_term = sum(1 for v in items if not any(w.get("parent") == v["name"] for w in items))
        q_cal = rest_flow_from_calibre(items)
        a.q_per_terminal = q_cal / max(n_term, 1)
        print(f"rest flow from root calibre: {q_cal:.2f} mL/s over {n_term} terminals")
    from coronary1d.params import MEASURED_GEOMETRY, patient_params
    extra = {} if a.legacy_numerics else dict(MEASURED_GEOMETRY)
    if bc is not None:
        pass                # LV pressure not used: Pim comes from the BC file's tables
    elif inlet is None:
        extra.update(patient_params(a.hr, a.bp))
    else:
        from coronary1d.inlet_csv import params_from_csv
        extra.update(params_from_csv(inlet))
    if a.flow_from_co:
        from coronary1d.windkessel import CO_CFR
        extra["hyperemia_factor"] = 1.0 / CO_CFR
    for kv in a.param:
        k, v = kv.split("=", 1)
        extra[k] = (v == "True") if v in ("True", "False") else float(v)
        print(f"Params override: {k} = {extra[k]}")
    if a.min_cycles is not None:
        extra["min_cycles"] = a.min_cycles
    if a.max_cycles is not None:
        extra["max_cycles"] = a.max_cycles
    if a.tol is not None:
        extra["tol"] = a.tol
    extra.update(cli_rules.params_overrides(a))
    from coronary1d.params import APP_OUTLET_MODEL
    from coronary1d.windkessel import pim_scale_by_side
    bc_rows = None
    if bc is not None:
        from coronary1d import Params
        from coronary1d.case_bc import CaseBCError, build, describe as bc_describe, \
            pairing_lines, params_overrides
        extra.update(params_overrides(bc))
        par = Params(flow_exponent=a.flow_exponent,
                     taper_grad_len=a.taper_grad_len_mm * 1e-3, **extra)
        print("\n".join(bc_describe(bc)))
        try:
            V, net, pa_fun, T, p_mean, wk, bc_rows = build(a.tree, bc, par)
        except CaseBCError as e:
            print(f"case BCs not applied: {e}", file=sys.stderr)
            return 2
        print("outlet pairing (1D terminal end node -> BC cap centroid):")
        print("\n".join(pairing_lines(bc_rows)))
        q_total = None
    else:
        extra["outlet_model"] = a.outlet or APP_OUTLET_MODEL
        if extra["outlet_model"] == "coronary":
            extra["pim_scale_by_vessel"] = pim_scale_by_side(json.load(open(a.tree))["vessels"])
        par, V, net, pa_fun, T, p_mean, wk, q_total = setup(
            a.tree, a.q_per_terminal, a.flow_exponent, a.taper_grad_len_mm * 1e-3,
            extra=extra, pressure_csv=inlet["path"] if inlet else None)
    kim = None
    if bc is None and a.outlet_rule == "ansys_kim2010":
        from coronary1d import outlet_rules
        try:
            inp = cli_rules.kim_inputs(a)
            over = (outlet_rules.read_territory_json(a.territory_json)
                    if a.territory_json else None)
            wk, kres, kvals = outlet_rules.windkessels(
                net, json.load(open(a.tree))["vessels"], par, inp, a.state, over)
        except (ValueError, OSError) as e:
            print(f"outlet rule refused: {e}", file=sys.stderr)
            return 2
        kim = (inp, kres, kvals)
        print("\n".join(outlet_rules.describe(kres, kvals, inp, a.state,
                                              par.hyperemia_factor)))
    elif bc is None and a.state == "rest":
        from coronary1d.windkessel import calibrate_outlets
        wk = calibrate_outlets(net, par, p_mean, q_total)     # resting outlets, unscaled
    cli_rules.write_params(a, par)
    if a.outlets_json:
        cli_rules.write_outlets(a.outlets_json, a, wk, net, par, p_mean, T,
                                None if kim is not None else q_total, bc_rows, kim)
    if a.setup_only:
        print("setup only (--setup-only): stopping before the time loop; no result")
        return 0
    print("numerics: " + ("Params defaults (--legacy-numerics)" if a.legacy_numerics else
                          "3D-validated for extracted geometry (params.MEASURED_GEOMETRY)"))
    if inlet:
        from coronary1d.inlet_csv import describe
        print("\n".join(describe(inlet)))
        if bc is None:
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
    if kim is not None:
        print(f"flows: from the ansys_kim2010 rule (Q_cor "
              f"{kim[1]['Q_cor_m3_s'] * 1e6:.4f} mL/s at rest); --q-per-terminal / "
              f"--flow-from-calibre not used")
    elif bc is None:
        print(f"q_total = {q_total * 1e6:.2f} mL/s at rest "
              f"({a.q_per_terminal} mL/s per terminal)")
    else:
        print(f"flows: from the BC file's resistances (no flow rule); "
              f"venous {par.p_venous_mmhg * MMHG:g} Pa")
    print(f"\ndetected {nles} lumped lesion(s)")
    print(f"  nodes={net.n_nodes}  segments={len(net.segs)}  "
          f"terminals={len(net.terminals)}  junctions={len(net.junctions)}  "
          f"mean Pa={p_mean / MMHG:.1f} mmHg")
    if bc is None and a.state == "rest":
        print(f"  -- rest run (no hyperemic scaling: pressure ratios below are Pd/Pa at "
              f"rest, not FFR)\n    dt={dt * 1e6:.1f} us, {nsteps} steps/cycle")
    elif bc is None:
        print(f"  -- hyperemia run\n    dt={dt * 1e6:.1f} us, {nsteps} steps/cycle")
    elif str(bc["state"]).strip().lower().startswith("hyper"):
        print(f"  -- {bc['state']} run, case BCs: the file's values are already "
              f"hyperemic and are used as written (no further scaling)\n"
              f"    dt={dt * 1e6:.1f} us, {nsteps} steps/cycle")
    else:
        print(f"  -- {bc['state']} run, case BCs, hyperemia OFF (pressure ratios below "
              f"are Pd/Pa at this state, not hyperemic FFR)\n"
              f"    dt={dt * 1e6:.1f} us, {nsteps} steps/cycle")

    use_native = not a.python and os.path.exists(EXE)
    if not a.python and not use_native:
        print(f"  WARNING: native solver not built ({EXE}); falling back to Python.")
        print("           build it with: cargo build --release")
    t0 = time.perf_counter()
    if use_native:
        res = run_native(net, par, wk, pa_fun, T, p_mean, tag="solve",
                         **({"stream": True, "progress": True} if a.progress else {}),
                         **({"wave_all_cycles": True} if a.waves_all_cycles else {}))
    else:
        sol = Solver(net, par, wk, pa_fun, T, p_mean, verbose=True,
                     **({"progress": True} if a.progress else {}),
                     **({"keep_all_cycles": True} if a.waves_all_cycles else {}))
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
    if bc is not None:
        from coronary1d.case_bc import result_keys as bc_result_keys
        print(f"\ncase BCs {bc['case']} ({os.path.basename(bc['path'])}), hyperemia off; "
              f"outlet pairing and cycle-mean results at the 1D terminal end node:")
        print(f"  {'1D outlet':22s} {'cap':14s} {'dist mm':>8s} {'q mL/s':>9s} {'p mmHg':>8s}")
        for e in bc_result_keys(bc, bc_rows, res, net)["bc_pairing"]:
            print(f"  {e['vessel']:22s} {e['cap']:14s} {e['distance_mm']:8.3f} "
                  f"{e['q_mean_ml_s']:9.4f} {e['p_mean_mmhg']:8.2f}")

    if a.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
        if inlet:                       # keys only exist for a CSV inlet
            from coronary1d.inlet_csv import result_keys
            inlet_keys = result_keys(inlet)
        else:
            inlet_keys = {}
        if bc is not None:              # keys only exist with case BCs
            from coronary1d.case_bc import result_keys as bc_result_keys
            inlet_keys.update(bc_result_keys(bc, bc_rows, res, net))
        from coronary1d.inlet_csv import describe_record, inlet_record
        inlet_rec = inlet_record(T, p_mean, par, inlet if bc is None else None, bc)
        print("\n" + describe_record(inlet_rec["inlet"]))
        # written to a temp file and renamed: a solve that dies mid-write can never leave
        # a partial result, and a refused solve (exit 2, above) never reaches this point
        tmp = a.out_json + ".partial"
        with open(tmp, "w") as fh:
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
                       "waves": _waves(res, net, par),
                       # inlet source actually used, its period and mean (always present)
                       **inlet_rec,
                       # only with the new flags (outlet rule, state, blood, all cycles)
                       **cli_rules.result_keys(a, par, kim),
                       **({"waves_all": cli_rules.waves_all(res, net)}
                          if a.waves_all_cycles else {})},
                      fh, indent=1)
        os.replace(tmp, a.out_json)
        print(f"\nwrote {a.out_json}")
    return 3 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
