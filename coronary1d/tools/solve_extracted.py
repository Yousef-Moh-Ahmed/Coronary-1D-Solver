"""Solve a tree extracted from a real surface mesh, with the settings that geometry needs.

    python tools/solve_extracted.py trees/vmr0250.json

Differences from run_ffr.py, both required for measured (as opposed to analytic) geometry:
  * taper_grad_len = 2e-3   -- robust dr/dx; see Params
  * q_total scaled to the number of terminals, so per-terminal flow stays physiological
    rather than inheriting a whole-heart value on a partial tree
  * params.MEASURED_GEOMETRY (profile smoothing, steep-taper refinement, zeta=9
    friction), validated against two VMR 3D results; --legacy-numerics turns it off
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from coronary1d import Params, load_tree, run_case, summarize

Q_PER_TERMINAL = 0.55e-6      # m^3/s at rest; typical resting flow per coronary terminal


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tree")
    ap.add_argument("--flow-exponent", type=float, default=2.7)
    ap.add_argument("--q-per-terminal", type=float, default=Q_PER_TERMINAL * 1e6,
                    help="resting mL/s per terminal (default 0.55)")
    ap.add_argument("--taper-grad-len-mm", type=float, default=2.0)
    ap.add_argument("--flow-from-calibre", action="store_true",
                    help="total resting flow from the root vessels' calibre "
                         "(van der Giessen 2011) instead of --q-per-terminal x terminals")
    ap.add_argument("--flow-from-co", type=float, nargs="?", const=5.0, metavar="L_MIN",
                    help="total flow from cardiac output (Blanco 2018): rest = 4.5%% of "
                         "CO (default 5 L/min) times the share of the trees present, "
                         "hyperemic = 2.6 x rest")
    ap.add_argument("--dominance", choices=("right", "left", "co"), default="right",
                    help="coronary dominance for --flow-from-co (default right)")
    ap.add_argument("--out-json", help="write per-vessel FFR here (the viewer reads it)")
    ap.add_argument("--outlet", choices=("coronary", "rcr"), default=None,
                    help="outlet model (default params.APP_OUTLET_MODEL = coronary)")
    ap.add_argument("--hr", type=float, help="patient heart rate, bpm (default 67)")
    ap.add_argument("--bp", help="patient cuff pressure SYS/DIA mmHg (default 120/80)")
    ap.add_argument("--legacy-numerics", action="store_true",
                    help="Params defaults instead of params.MEASURED_GEOMETRY")
    ap.add_argument("--min-cycles", type=int, default=None,
                    help="override Params.min_cycles (default 3)")
    ap.add_argument("--max-cycles", type=int, default=None,
                    help="override Params.max_cycles (default 10)")
    ap.add_argument("--vmr-bcs", metavar="PROJECT",
                    help="VMR project whose boundary conditions to adopt. Each terminal "
                         "is matched to the nearest coronary cap and given that outlet's "
                         "steady flow Q = (Pa - Pv)/Rtot. Without this the comparison "
                         "against a 3D reference measures the BC mismatch, not geometry")
    ap.add_argument("--bc-units", default="cm", choices=["mm", "cm", "m"])
    ap.add_argument("--bc-condition", default="hyperemic", choices=["hyperemic", "rest"],
                    help="what condition the project's BC resistances represent")
    ap.add_argument("--inlet-csv", metavar="PATH",
                    help="measured inlet pressure, CSV time_s,pressure_mmHg (one cycle, "
                         "header row). Replaces the synthetic waveform; --hr/--bp are "
                         "ignored and the period comes from the CSV")
    ap.add_argument("--bc-json", metavar="PATH",
                    help="case boundary conditions (coronary1d.case_bc, format "
                         "coronary1d-case-bc v1): inlet pressure CSV, per-outlet coronary "
                         "Ra/Ram/Rv/Ca/Cim and tabulated Pim, venous pressure. Replaces the "
                         "flow rule, outlet calibration and hyperemia")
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
        for flag, on in (("--inlet-csv", a.inlet_csv), ("--vmr-bcs", a.vmr_bcs),
                         ("--outlet rcr", a.outlet == "rcr")):
            if on:
                print(f"{flag} cannot be combined with --bc-json", file=sys.stderr)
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

    items = json.load(open(a.tree))["vessels"]
    leaves = [v["name"] for v in items
              if not any(w.get("parent") == v["name"] for w in items)]
    roots = [v["name"] for v in items if v.get("parent") is None]
    if a.flow_from_calibre and a.flow_from_co:
        print("--flow-from-calibre and --flow-from-co are two flow rules: give one",
              file=sys.stderr)
        return 2
    if a.flow_from_co and a.outlet_rule == "ansys_kim2010":
        # it would also set hyperemia_factor, silently changing the Kim rule's hyperemia
        print("--flow-from-co cannot be combined with --outlet-rule ansys_kim2010 (that rule "
              "sets its own flow from cardiac output: use --co-l-min)", file=sys.stderr)
        return 2
    if a.flow_from_calibre:
        from coronary1d.windkessel import rest_flow_from_calibre
        a.q_per_terminal = rest_flow_from_calibre(items) / max(len(leaves), 1)
    if a.flow_from_co:
        from coronary1d.windkessel import rest_flow_from_cardiac_output
        try:
            q_co, note = rest_flow_from_cardiac_output(items, a.flow_from_co, a.dominance)
        except ValueError as e:
            print(f"--flow-from-co: {e}", file=sys.stderr)
            return 2
        a.q_per_terminal = q_co / max(len(leaves), 1)
        print(note)
    qt = a.q_per_terminal * 1e-6 * len(leaves)
    print(f"{os.path.basename(a.tree)}: {len(items)} vessels, {len(roots)} root(s), "
          f"{len(leaves)} terminal(s)")
    if bc is None:
        print(f"q_total = {qt * 1e6:.2f} mL/s at rest "
              f"({a.q_per_terminal:.2f} mL/s per terminal)\n")
    else:
        print("flows: from the BC file's resistances (no flow rule)\n")

    from coronary1d.params import MEASURED_GEOMETRY, patient_params
    if bc is not None:
        pat = {}                        # LV pressure unused: Pim from the BC tables
    elif inlet is None:
        pat = patient_params(a.hr, a.bp)
    else:                               # LV systolic = CSV max, as patient_params does for BP
        from coronary1d.inlet_csv import params_from_csv
        pat = params_from_csv(inlet)
    par = Params(flow_exponent=a.flow_exponent,
                 taper_grad_len=a.taper_grad_len_mm * 1e-3,
                 **({} if a.legacy_numerics else MEASURED_GEOMETRY),
                 **pat)
    from coronary1d.params import APP_OUTLET_MODEL
    par.outlet_model = a.outlet or APP_OUTLET_MODEL
    if a.flow_from_co:
        from coronary1d.windkessel import CO_CFR
        par.hyperemia_factor = 1.0 / CO_CFR
    if a.min_cycles is not None:
        par.min_cycles = a.min_cycles
    if a.max_cycles is not None:
        par.max_cycles = a.max_cycles
    for k, v in cli_rules.params_overrides(a).items():
        setattr(par, k, v)
    if bc is not None:
        from coronary1d.case_bc import params_overrides
        for k, v in params_overrides(bc).items():
            setattr(par, k, v)
    elif par.outlet_model == "coronary":
        from coronary1d.windkessel import pim_scale_by_side
        par.pim_scale_by_vessel = pim_scale_by_side(items)
    print(f"outlets: {par.outlet_model}")
    if inlet:
        from coronary1d.inlet_csv import describe
        print("\n".join(describe(inlet)))
        if bc is None:
            print(f"LV systolic pressure from inlet CSV: {par.p_lv_sys_mmhg:.2f} mmHg")

    if a.vmr_bcs:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from vmr_bcs import load as load_bcs
        bc = load_bcs(a.vmr_bcs, a.bc_units)
        cor = {n: d for n, d in bc["outlets"].items()
               if d["kind"] == "CORONARY" and d.get("centroid_mm") is not None}
        if not cor:
            raise SystemExit("no coronary outlets with centroids in that project")
        pa = 90.0 * 133.322                      # Pa, mean aortic
        pv = par.p_venous_mmhg * 133.322
        tf, used = {}, {}
        for v in items:
            if any(w.get("parent") == v["name"] for w in items):
                continue                         # not a terminal
            cl = v.get("_centerline_mm")
            if not cl:
                raise SystemExit(f"{v['name']} has no _centerline_mm; re-run stl_to_tree")
            # Match on whichever END is nearest a cap. The ostium heuristic ("widest free
            # end") can orient a branch backwards once the aorta has been masked away --
            # measured: root1's outlet cap sat at cl[0], so matching cl[-1] alone put it
            # 22.6 mm from its true cap instead of 0.5 mm.
            ends = [np.asarray(cl[-1]), np.asarray(cl[0])]
            name, d, dist = min(
                ((n, dd, float(np.linalg.norm(dd["centroid_mm"] - e)))
                 for n, dd in cor.items() for e in ends),
                key=lambda t: t[2])
            q = (pa - pv) / d["Rtot_SI"]
            # cort.dat holds the resistance for the condition that simulation was run
            # at. For a *_HYPER result that is the dilated resistance, so the implied
            # flow is already hyperemic -- 5.33 mL/s total here, far above a resting
            # coronary flow. Params.terminal_flows wants RESTING flow, which the solver
            # then divides by hyperemia_factor; passing the hyperemic value straight in
            # inflated flow ~4x and drove every FFR to 0.36-0.53.
            if a.bc_condition == "hyperemic":
                q *= par.hyperemia_factor
            tf[v["name"]] = q
            used[v["name"]] = (name, dist, q)
        par.terminal_flows = tf
        qt = sum(tf.values())
        print("adopting VMR coronary outlet conditions:")
        for vn, (cn, dist, q) in used.items():
            flag = "  <-- far, check mapping" if dist > 5.0 else ""
            print(f"  {vn:16s} -> {cn:12s} ({dist:5.2f} mm away)  "
                  f"Q_rest {q * 1e6:6.3f} mL/s{flag}")
        print(f"  total {qt * 1e6:.3f} mL/s\n")

    V = load_tree(a.tree, par)
    nles = sum(len(v.stenoses) for v in V.values())
    print(f"detected {nles} lumped lesion(s)")
    bc_rows = None
    kim = None
    new_path = (a.outlet_rule != "default" or a.state == "rest" or a.progress
                or a.waves_all_cycles or a.outlets_json or a.setup_only)
    if bc is None and not new_path:
        case = run_case(V, par, pressure_csv=inlet["path"] if inlet else None,
                        q_total=qt, do_rest=False, verbose=True)
    elif bc is None:
        # same calls as run_case(do_rest=False), plus the new options
        from coronary1d import MMHG, Solver
        from coronary1d.network import Network
        from coronary1d.waveforms import aortic_pressure_fun
        from coronary1d.windkessel import calibrate_outlets, hyperemic
        pa_fun, T, p_mean = aortic_pressure_fun(par, inlet["path"] if inlet else None)
        net = Network(V, par)
        if a.outlet_rule == "ansys_kim2010":
            from coronary1d import outlet_rules
            try:
                inp = cli_rules.kim_inputs(a)
                over = (outlet_rules.read_territory_json(a.territory_json)
                        if a.territory_json else None)
                wk, kres, kvals = outlet_rules.windkessels(net, items, par, inp,
                                                           a.state, over)
            except (ValueError, OSError) as e:
                print(f"outlet rule refused: {e}", file=sys.stderr)
                return 2
            kim = (inp, kres, kvals)
            print("\n".join(outlet_rules.describe(kres, kvals, inp, a.state,
                                                  par.hyperemia_factor)))
            print(f"flows: from the ansys_kim2010 rule (Q_cor "
                  f"{kres['Q_cor_m3_s'] * 1e6:.4f} mL/s at rest); the q_total above is "
                  f"not used")
        else:
            wk = calibrate_outlets(net, par, p_mean, qt)
            if a.state == "hyperemia":
                wk = hyperemic(wk, par)
        cli_rules.write_params(a, par)
        if a.outlets_json:
            cli_rules.write_outlets(a.outlets_json, a, wk, net, par, p_mean, T,
                                    None if kim is not None else qt, None, kim)
        if a.setup_only:
            print("setup only (--setup-only): stopping before the time loop; no result")
            return 0
        print(f"  nodes={net.n_nodes}  segments={len(net.segs)}  "
              f"terminals={len(net.terminals)}  junctions={len(net.junctions)}  "
              f"mean Pa={p_mean / MMHG:.1f} mmHg")
        print("  -- hyperemia run" if a.state == "hyperemia" else
              "  -- rest run (no hyperemic scaling: pressure ratios below are Pd/Pa at "
              "rest, not FFR)")
        sol = Solver(net, par, wk, pa_fun, T, p_mean, verbose=True,
                     keep_all_cycles=a.waves_all_cycles, progress=a.progress)
        print(f"    dt={sol.dt * 1e6:.1f} us, {sol.nsteps} steps/cycle")
        res = sol.run()
        res["pa_mean"] = float(np.mean(res["rec"]["pa"]))
        nz = res["noise"]
        if nz["max_mmhg"] > par.noise_warn_mmhg:
            print(f"  WARNING ({a.state}): numerical ringing {nz['max_mmhg']:.2f} mmHg "
                  f"(2nd-diff rms) at the {nz['end']} end of {nz['vessel']}; results for "
                  f"that vessel are unreliable - lower --cfl / --dx-mm and compare.")
        print(f"    done in {res['runtime']:.1f}s, cycles={res['cycles']}, "
              f"converged={res['converged']}")
        case = dict(net=net, T=T, p_mean_aortic=p_mean, hyperemia=res)
    else:
        from coronary1d import MMHG, Solver
        from coronary1d.case_bc import CaseBCError, build, describe as bc_describe, \
            pairing_lines
        print("\n".join(bc_describe(bc)))
        try:
            V, net, pa_fun, T, p_mean, wk, bc_rows = build(a.tree, bc, par)
        except CaseBCError as e:
            print(f"case BCs not applied: {e}", file=sys.stderr)
            return 2
        print("outlet pairing (1D terminal end node -> BC cap centroid):")
        print("\n".join(pairing_lines(bc_rows)))
        cli_rules.write_params(a, par)
        if a.outlets_json:
            cli_rules.write_outlets(a.outlets_json, a, wk, net, par, p_mean, T, None,
                                    bc_rows)
        if a.setup_only:
            print("setup only (--setup-only): stopping before the time loop; no result")
            return 0
        print(f"  nodes={net.n_nodes}  segments={len(net.segs)}  "
              f"terminals={len(net.terminals)}  junctions={len(net.junctions)}  "
              f"mean Pa={p_mean / MMHG:.1f} mmHg")
        if str(bc["state"]).strip().lower().startswith("hyper"):
            print(f"  -- {bc['state']} run, case BCs: the file's values are already "
                  f"hyperemic and are used as written (no further scaling)")
        else:
            print(f"  -- {bc['state']} run, case BCs, hyperemia OFF (pressure ratios "
                  f"below are Pd/Pa at this state, not hyperemic FFR)")
        sol = Solver(net, par, wk, pa_fun, T, p_mean, verbose=True)
        res = sol.run()
        res["pa_mean"] = float(np.mean(res["rec"]["pa"]))
        print(f"    done in {res['runtime']:.1f}s, cycles={res['cycles']}, "
              f"converged={res['converged']}")
        case = dict(net=net, T=T, p_mean_aortic=p_mean, hyperemia=res)
    S = summarize(case, par, V)

    print(f"\nmean Pa {S['pa_mean_mmhg']:.1f} mmHg   cycles {S['cycles']}   "
          f"converged {S['hyperemia_converged']}   "
          f"ringing {S['numerical_noise']['max_mmhg']:.3f} mmHg "
          f"@ {S['numerical_noise']['vessel']}")
    print(f"\n{'vessel':20s} {'FFR':>8s} {'FFR_min':>8s} {'q mL/s':>8s} {'les':>4s}  lesions")
    for n, d in S["vessels"].items():
        les = "; ".join(f"DR{s['diameter_reduction'] * 100:.0f}% dP{s['pressure_drop_mmhg']:.1f}"
                        for s in d["stenoses"])
        flag = "  <-- FFR<=0.80" if d["ffr_distal"] <= 0.8 else ""
        print(f"{n:20s} {d['ffr_distal']:8.4f} {d['ffr_min']:8.4f} "
              f"{d['mean_flow_ml_s']:8.3f} {len(d['stenoses']):4d}  {les}{flag}")

    ffrs = np.array([d["ffr_distal"] for d in S["vessels"].values()])
    print(f"\nFFR range {ffrs.min():.4f} .. {ffrs.max():.4f}   "
          f"{(ffrs <= 0.80).sum()}/{len(ffrs)} vessels at or below 0.80")
    if ffrs.max() > 1.05 or ffrs.min() < 0.05:
        print("  ! implausible FFR -- check the extracted geometry before trusting this")
    from coronary1d.ffr import mass_imbalance_pct, result_problems
    imb = mass_imbalance_pct(case["hyperemia"], case["net"])[0]
    print(f"mass balance: {imb:.2f}% inlet-outlet")
    from coronary1d.ffr import segment_mass_balance
    seg_mb, seg_lines = segment_mass_balance(case["hyperemia"], case["net"])
    print("\n".join(seg_lines))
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
        if bc is not None:              # keys only exist with case BCs
            from coronary1d.case_bc import result_keys as bc_result_keys
            inlet_keys.update(bc_result_keys(bc, bc_rows, case["hyperemia"], case["net"]))
        from coronary1d.inlet_csv import describe_record, inlet_record
        inlet_rec = inlet_record(case["T"], case["p_mean_aortic"], par,
                                 inlet if bc is None else None, bc)
        print("\n" + describe_record(inlet_rec["inlet"]))
        # temp file + rename: never a partial result; a refused solve never gets here
        tmp = a.out_json + ".partial"
        with open(tmp, "w") as f:
            json.dump({"source": os.path.basename(a.tree), **inlet_keys,
                       "pa_mean_mmhg": S["pa_mean_mmhg"],
                       "converged": bool(S["hyperemia_converged"]),
                       "valid": not problems, "problems": problems,
                       "ffr_distal": {n: d["ffr_distal"] for n, d in S["vessels"].items()},
                       "n_lesions": {n: len(d["stenoses"]) for n, d in S["vessels"].items()},
                       # Per-point FFR along each vessel, so a viewer can colour the
                       # centerline as a gradient instead of flat-shading a whole vessel
                       # by its distal value -- which hides WHERE the pressure is lost.
                       "centerline": {n: {"x_cm": d["centerline"]["x_cm"],
                                          "ffr": d["centerline"]["ffr"]}
                                      for n, d in S["vessels"].items()
                                      if "centerline" in d},
                       "lesions": {n: [{"dr": st["diameter_reduction"],
                                        "r_min_mm": st["r_min_mm"],
                                        "dp_mmhg": st["pressure_drop_mmhg"]}
                                       for st in d["stenoses"]]
                                   for n, d in S["vessels"].items()},
                       # new key; solve_native.py writes the same "segments" list
                       "mass_balance": {"imbalance_pct": imb, "segments": seg_mb},
                       # inlet source actually used, its period and mean (always present)
                       **inlet_rec,
                       # only with the new flags (outlet rule, state, blood, all cycles)
                       **cli_rules.result_keys(a, par, kim),
                       **({"waves_all": cli_rules.waves_all(case["hyperemia"],
                                                            case["net"])}
                          if a.waves_all_cycles else {})},
                      f, indent=1)
        os.replace(tmp, a.out_json)
        print(f"\nwrote {a.out_json}")
    return 3 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
