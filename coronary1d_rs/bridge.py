"""Python <-> native bridge, and the A/B that proves the port correct.

Lives HERE, not in the coronary1d package, so the validated Python project is untouched.

Split of responsibility:
  Python  geometry, stenosis detection, Network, Windkessel calibration, summarize
          -- all run once per case, milliseconds, and carry the fiddly logic
  Rust    the time loop -- 85% of a 13.5 minute solve, ~1.4M scalar Newton solves

    python bridge.py <tree.json> [--q-per-terminal 0.55] [--python] [--both]

--both runs the native and the Python solver on the SAME Network and Windkessel objects
and reports the difference node by node. That is the only thing that makes the port
trustworthy: identical inputs, compared outputs.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.join(os.path.dirname(HERE), "coronary1d")
sys.path.insert(0, PROJ)

from coronary1d import Params, load_tree, summarize            # noqa: E402
from coronary1d.network import Network                          # noqa: E402
from coronary1d.params import MMHG                              # noqa: E402
from coronary1d.solver import Solver                            # noqa: E402
from coronary1d.waveforms import aortic_pressure_fun            # noqa: E402
from coronary1d.windkessel import calibrate_outlets, hyperemic  # noqa: E402

EXE = os.path.join(HERE, "target", "release",
                   "coronary_solve.exe" if os.name == "nt" else "coronary_solve")


def step_count(net, par, period):
    """dt exactly as Solver.__init__ computes it, so both paths march identically."""
    dt0 = par.cfl * float(np.min(net.dxn / (net.c0 + par.u_margin)))
    nsteps = int(math.ceil(period / dt0))
    return nsteps, period / nsteps


def build_input(net, par, wk, pa_fun, period, p_mean):
    if par.outlet_model not in ("rcr", "coronary"):
        raise SystemExit(f"native solver supports outlet_model 'rcr' or 'coronary', "
                         f"got '{par.outlet_model}'. Use --python for this case.")
    coronary = par.outlet_model == "coronary"
    nsteps, dt = step_count(net, par, period)
    rho = par.rho

    junctions = []
    for k, j in enumerate(net.junctions):
        kv = kt = ll = 0.0
        if j["kind"] == "sten":
            st = j["sten"]
            aref = math.pi * st.r_ref ** 2
            amin = math.pi * st.r_min ** 2
            kt_c = par.kt * (float(par.kt_fun(st)) if par.kt_fun else 1.0)
            kv = 8 * par.mu * st.Iv / math.pi
            kt = rho * kt_c / (2 * aref ** 2) * (aref / amin - 1) ** 2
            ll = rho * st.Ia
        junctions.append(dict(kind=j["kind"], parent=int(j["parent"]),
                              children=[int(c) for c in j["children"]],
                              kv=kv, kt=kt, l=ll))

    # terminals order fixes the Windkessel order; keep them aligned
    def one_wk(s):
        d = wk[s]
        e = dict(r1=float(d["R1"]), r2=float(d["R2"]), c=float(d["C"]))
        if coronary:
            e.update(ra=float(d["Ra"]), ram=float(d["Ram"]), rv=float(d["Rv"]),
                     ca=float(d["Ca"]), cim=float(d["Cim"]),
                     pim_scale=float(d.get("pim_scale", 1.0)))
            if "pim_curve" in d:        # case BCs: tabulated Pim (coronary1d.case_bc)
                e["pim_curve"] = int(d["pim_curve"])
        return e

    wkl = [one_wk(s) for s in net.terminals]
    plv_step = []
    if coronary:
        # par.pim_fun, when set, is the measured Pim(t) from the project's cort.dat;
        # otherwise fall back to the synthetic LV half-sine.
        pim_fun = getattr(par, "pim_fun", None)
        if pim_fun is None:
            from coronary1d.waveforms import lv_pressure_fun
            pim_fun = lv_pressure_fun(par, period)
        plv_step = [float(pim_fun((k + 1) * dt)) for k in range(nsteps)]
    # case BCs: every tabulated Pim curve sampled per step, plus its value at t = 0
    curve_funs = {int(wk[s]["pim_curve"]): wk[s]["pim_fun"]
                  for s in net.terminals if coronary and "pim_curve" in wk[s]}
    extra_pim = {}
    if curve_funs:
        nc = max(curve_funs) + 1
        zero = lambda t: 0.0                                    # noqa: E731
        funs = [curve_funs.get(c, zero) for c in range(nc)]     # unused slots: zeros
        extra_pim = dict(
            pim_curves=[[float(f((k + 1) * dt)) for k in range(nsteps)] for f in funs],
            pim_curve0=[float(f(0.0)) for f in funs])

    qin_step = []
    if getattr(par, "inlet_flow_fun", None) is not None:
        f = par.inlet_flow_fun
        nroot = len(net.roots)
        qin_step = [[float(f((k + 1) * dt))] * nroot for k in range(nsteps)]

    return dict(
        n_nodes=int(net.n_nodes),
        a0=net.A0.tolist(), beta=net.beta.tolist(), sa0=net.sA0.tolist(),
        c0=net.c0.tolist(), dxn=net.dxn.tolist(), da0=net.dA0.tolist(),
        dbeta=net.dbeta.tolist(),
        first=[int(v) for v in net.first], last=[int(v) for v in net.last],
        interior=[int(v) for v in net.interior],
        roots=[int(v) for v in net.roots], terminals=[int(v) for v in net.terminals],
        junctions=junctions, wk=wkl,
        pa_step=[float(pa_fun((k + 1) * dt)) for k in range(nsteps)],
        rho=float(rho), kr=float(2 * (getattr(par, "friction_zeta", 2.0) + 2) * math.pi * par.mu / rho),
        smooth=float(par.smooth), p_ref=float(p_mean),
        p_ven=float(par.p_venous_mmhg * MMHG),
        period=float(period), dt=float(dt), nsteps=int(nsteps),
        min_cycles=int(par.min_cycles), max_cycles=int(par.max_cycles),
        tol=float(par.tol),
        kin_bif=1.0 if par.junction_pressure == "total" else 0.0,
        inlet_total=(getattr(par, "inlet_pressure", "static") == "total"),
        conservative_smooth=bool(getattr(par, "conservative_smooth", False)),
        end_flux_correction=bool(getattr(par, "end_flux_correction", False)),
        char_source=bool(getattr(par, "char_source", False)),
        coronary=coronary, plv_step=plv_step, qin_step=qin_step,
        **extra_pim,
    )


def run_native(net, par, wk, pa_fun, period, p_mean, tag="run", quiet=False,
               probe_nodes=None, wave_samples=None, stream=False, wave_all_cycles=False,
               progress=False):
    """probe_nodes: global node indices whose p, q, A are recorded over the last cycle
    (returned as rec['probe_p'|'probe_q'|'probe_a'], [probe, sample]).

    Opt-in, all off by default (then the input JSON and behaviour are unchanged):
      stream          print the solver's stdout line by line AS IT RUNS (flushed),
                      instead of all at once when it finishes -- for a live GUI log
      progress        the solver prints "PROGRESS cycle <c> <max> <fraction>" lines
      wave_all_cycles every cycle's waveforms, returned as res['rec_all'] (absolute
                      time, plus 'cycle_start'); FFR and the time loop are unchanged"""
    if not os.path.exists(EXE):
        raise SystemExit(f"native solver not built: {EXE}\n  cargo build --release")
    inp = build_input(net, par, wk, pa_fun, period, p_mean)
    if probe_nodes is not None:
        inp["probe_nodes"] = [int(i) for i in probe_nodes]
    if wave_samples:
        inp["wave_samples"] = int(wave_samples)
    if wave_all_cycles:
        inp["wave_all_cycles"] = True
    if progress:
        inp["progress"] = True
    # A private directory per call: fixed names (_in_<tag>.json next to this file) let
    # two concurrent solves -- two app windows, parallel validation runs -- overwrite
    # each other's input/output; it crashed parallel validate_3d.py runs with "bad
    # input json", and a solve could have read another one's result. CORONARY_KEEP_IO=1
    # keeps the files (path printed) for debugging.
    import shutil
    import tempfile
    tmp = tempfile.mkdtemp(prefix=f"coronary_{tag}_")
    fin, fout = os.path.join(tmp, "in.json"), os.path.join(tmp, "out.json")
    try:
        with open(fin, "w") as f:
            json.dump(inp, f)
        t0 = time.perf_counter()
        if stream:
            p = subprocess.Popen([EXE, fin, fout], stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, text=True, bufsize=1)
            lines = []
            for line in p.stdout:
                lines.append(line)
                if not quiet:
                    print(line.rstrip(), flush=True)
            err = p.stderr.read()
            p.wait()
            r = subprocess.CompletedProcess(p.args, p.returncode, "".join(lines), err)
        else:
            r = subprocess.run([EXE, fin, fout], capture_output=True, text=True)
        wall = time.perf_counter() - t0
        if r.returncode != 0:
            raise SystemExit(f"native solver failed ({r.returncode}):\n{r.stdout}\n{r.stderr}")
        if not quiet and not stream and r.stdout.strip():
            print(r.stdout.rstrip())
        out = json.load(open(fout))
    finally:
        if os.environ.get("CORONARY_KEEP_IO") == "1":
            print(f"native solver I/O kept in {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    ns = len(net.segs)
    k = int(out["noise_index"])
    extra = {}
    if "wave_all_t" in out:     # wave_all_cycles: shaped like Solver's res['rec_all']
        def _t(key):
            return np.asarray(out[key]).T if out[key] else np.zeros((0, 0))
        extra["rec_all"] = dict(t=np.asarray(out["wave_all_t"]),
                                pa=np.asarray(out["wave_all_pa"]),
                                qin=_t("wave_all_qin"), qout=_t("wave_all_qout"),
                                pout=_t("wave_all_pout"),
                                cycle_start=np.asarray(out["wave_all_cycle_start"]))
    return dict(**extra,
        p_mean=np.asarray(out["p_mean"]), q_mean=np.asarray(out["q_mean"]),
        pa_mean=float(out["pa_mean"]), cycles=int(out["cycles"]),
        converged=bool(out["converged"]), runtime=float(out["runtime"]),
        dt=float(out["dt"]), nsteps_per_cycle=int(out["nsteps_per_cycle"]),
        noise=dict(max_mmhg=float(out["noise_max_mmhg"]),
                   vessel=net.segs[k % ns].vessel,
                   end="proximal" if k < ns else "distal"),
        # last cycle's waveforms, decimated; shaped like solver.py's `rec`
        rec=dict(t=np.asarray(out["wave_t"]),
                 pa=np.asarray(out["wave_pa"]),
                 qin=np.asarray(out["wave_qin"]).T if out["wave_qin"] else np.zeros((0, 0)),
                 qout=np.asarray(out["wave_qout"]).T if out["wave_qout"] else np.zeros((0, 0)),
                 pout=np.asarray(out["wave_pout"]).T if out["wave_pout"] else np.zeros((0, 0)),
                 probe_p=np.asarray(out.get("probe_p", [])),
                 probe_q=np.asarray(out.get("probe_q", [])),
                 probe_a=np.asarray(out.get("probe_a", []))),
        wall=wall,
    )


def setup(tree_path, q_per_terminal, flow_exponent, taper, inlet="static", extra=None,
          pressure_csv=None):
    """Build everything the solver needs. q_per_terminal (mL/s) sets the total, which is
    how solve_extracted.py scales flow when no patient measurement is available.
    extra: further Params overrides (e.g. params.MEASURED_GEOMETRY), applied last.
    pressure_csv: measured inlet pressure (time_s,pressure_mmHg; one cycle) instead of
    the synthetic waveform; the period T then comes from the CSV, not par.period."""
    kw = dict(flow_exponent=flow_exponent, taper_grad_len=taper, inlet_pressure=inlet)
    kw.update(extra or {})
    par = Params(**kw)
    V = load_tree(tree_path, par)
    pa_fun, T, p_mean = aortic_pressure_fun(par, pressure_csv)
    net = Network(V, par)
    q_total = q_per_terminal * 1e-6 * len(net.terminals)
    wk_rest = calibrate_outlets(net, par, p_mean, q_total)
    return par, V, net, pa_fun, T, p_mean, hyperemic(wk_rest, par), q_total


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tree")
    ap.add_argument("--q-per-terminal", type=float, default=0.55, help="mL/s at rest")
    ap.add_argument("--flow-exponent", type=float, default=2.7)
    ap.add_argument("--taper-grad-len-mm", type=float, default=2.0)
    ap.add_argument("--python", action="store_true", help="reference solver only")
    ap.add_argument("--both", action="store_true", help="run both and compare")
    ap.add_argument("--inlet", choices=("static", "total"), default="static",
                    help="'total' imposes p + 0.5 rho u^2 = pa at the ostium, which is "
                         "consistent with total-pressure junctions and removes most "
                         "FFR > 1")
    a = ap.parse_args()

    par, V, net, pa_fun, T, p_mean, wk, q_total = setup(
        a.tree, a.q_per_terminal, a.flow_exponent, a.taper_grad_len_mm * 1e-3, a.inlet)

    nsteps, dt = step_count(net, par, T)
    print(f"{os.path.basename(a.tree)}: {len(V)} vessels, {net.n_nodes} nodes, "
          f"{len(net.segs)} segments, {len(net.terminals)} terminals")
    print(f"  dt={dt * 1e6:.1f} us, {nsteps} steps/cycle, "
          f"q_total={q_total * 1e6:.2f} mL/s")

    res = {}
    if a.python or a.both:
        print("\n-- Python reference")
        sol = Solver(net, par, wk, pa_fun, T, p_mean, verbose=True)
        t0 = time.perf_counter()
        rp = sol.run()
        rp["wall"] = time.perf_counter() - t0
        rp["pa_mean"] = float(np.mean(rp["rec"]["pa"]))
        print(f"   {rp['wall']:.1f}s, cycles={rp['cycles']}, converged={rp['converged']}")
        res["python"] = rp
    if not a.python:
        print("\n-- native (Rust)")
        rn = run_native(net, par, wk, pa_fun, T, p_mean)
        print(f"   {rn['wall']:.1f}s, cycles={rn['cycles']}, converged={rn['converged']}")
        res["native"] = rn

    if a.both:
        rp, rn = res["python"], res["native"]
        print("\n=== PYTHON vs NATIVE ===")
        print(f"  speedup            {rp['wall'] / rn['wall']:.1f}x "
              f"({rp['wall']:.1f}s -> {rn['wall']:.1f}s)")
        print(f"  cycles             {rp['cycles']} vs {rn['cycles']}   "
              f"converged {rp['converged']} vs {rn['converged']}")
        for key in ("p_mean", "q_mean"):
            d = np.abs(rp[key] - rn[key])
            scale = max(float(np.max(np.abs(rp[key]))), 1e-30)
            print(f"  {key:8s} max |diff| {d.max():.3e}  rel {d.max() / scale:.3e}")
        pa_d = abs(rp["pa_mean"] - rn["pa_mean"])
        print(f"  pa_mean  diff {pa_d:.3e} Pa")
        # the quantity that actually matters
        fp = rp["p_mean"] / rp["pa_mean"]
        fn = rn["p_mean"] / rn["pa_mean"]
        print(f"  FFR      max |diff| {np.abs(fp - fn).max():.3e}")
        ok = np.abs(fp - fn).max() < 1e-9
        print("  VERDICT:", "identical to 1e-9 FFR" if ok else "DIFFERS — port is wrong")
        return 0 if ok else 1

    r = res.get("native") or res.get("python")
    S = summarize(dict(net=net, T=T, p_mean_aortic=p_mean, hyperemia=r), par, V)
    print(f"\n{'vessel':22s} {'FFR':>8s} {'q mL/s':>9s}")
    for n, d in S["vessels"].items():
        print(f"{n:22s} {d['ffr_distal']:8.4f} {d['mean_flow_ml_s']:9.3f}")
    f = [d["ffr_distal"] for d in S["vessels"].values()]
    print(f"\nFFR range {min(f):.4f} .. {max(f):.4f}   "
          f"{sum(1 for v in f if v <= 0.80)}/{len(f)} at or below 0.80")
    return 0


if __name__ == "__main__":
    sys.exit(main())
