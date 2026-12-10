"""Drives rest + hyperemia runs and turns node-wise mean pressures into FFR."""
import numpy as np
from .params import MMHG
from .windkessel import calibrate_outlets, hyperemic
from .network import Network
from .solver import Solver
from .waveforms import aortic_pressure_fun


def run_case(vessels, par, pressure_csv=None, q_total=None, do_rest=True, verbose=True):
    pa_fun, T, p_mean = aortic_pressure_fun(par, pressure_csv)
    net = Network(vessels, par)
    wk_rest = calibrate_outlets(net, par, p_mean, q_total)
    wk_hyp = hyperemic(wk_rest, par)
    out = dict(net=net, T=T, p_mean_aortic=p_mean, wk_rest=wk_rest, wk_hyp=wk_hyp)
    if verbose:
        print(f"  nodes={net.n_nodes}  segments={len(net.segs)}  terminals={len(net.terminals)}  "
              f"junctions={len(net.junctions)}  mean Pa={p_mean / MMHG:.1f} mmHg")
    for tag, wk in ([("rest", wk_rest)] if do_rest else []) + [("hyperemia", wk_hyp)]:
        if verbose: print(f"  -- {tag} run")
        sol = Solver(net, par, wk, pa_fun, T, p_mean, verbose=verbose)
        if verbose: print(f"    dt={sol.dt * 1e6:.1f} us, {sol.nsteps} steps/cycle")
        res = sol.run()
        res["pa_mean"] = float(np.mean(res["rec"]["pa"]))
        nz = res["noise"]
        if nz["max_mmhg"] > par.noise_warn_mmhg:
            print(f"  WARNING ({tag}): numerical ringing {nz['max_mmhg']:.2f} mmHg (2nd-diff rms) at the {nz['end']} end of "
                  f"{nz['vessel']}; results for that vessel are unreliable - lower --cfl / --dx-mm and compare.")
        out[tag] = res
        if verbose: print(f"    done in {res['runtime']:.1f}s, cycles={res['cycles']}, converged={res['converged']}")
    return out


def summarize(case, par, vessels):
    net = case["net"]; res = case["hyperemia"]; Pa = res["pa_mean"]
    pm = res["p_mean"]; qm = res["q_mean"]
    rows = {}
    for name, v in vessels.items():
        sl = net.seg_of_vessel[name]
        idx = np.concatenate([np.arange(net.segs[s].i0, net.segs[s].i1 + 1) for s in sl])
        x = net.x[idx]; ffr = pm[idx] / Pa
        d = dict(parent=v.parent, length_cm=v.length * 100, r_prox_cm=v.r_a * 100, r_dist_cm=v.r_b * 100,
                 ffr_distal=float(ffr[-1]), ffr_distal_clipped=float(min(ffr[-1], 1.0)), ffr_min=float(ffr.min()),
                 mean_flow_ml_s=float(qm[idx[len(idx) // 2]] * 1e6),
                 stenoses=[], centerline=dict(x_cm=(x * 100).tolist(), ffr=ffr.tolist()))
        if "rest" in case:
            d["mean_flow_rest_ml_s"] = float(case["rest"]["q_mean"][idx[len(idx) // 2]] * 1e6)
            d["pd_pa_rest"] = float(case["rest"]["p_mean"][idx[-1]] / case["rest"]["pa_mean"])
        for st in v.stenoses:
            xt = min(st.xs + 0.02, v.length)
            after = x >= st.xs
            xa, fa = x[after], ffr[after]
            # skip the duplicated node at the cut: take values strictly distal
            f20 = float(np.interp(xt, xa[1:], fa[1:])) if len(xa) > 2 else float(ffr[-1])
            ks = [k for k, j in enumerate(net.junctions) if j["kind"] == "sten" and
                  net.segs[j["parent"]].vessel == name and abs(net.segs[j["parent"]].x_off + net.segs[j["parent"]].L - st.xs) < 1e-9]
            j = net.junctions[ks[0]]
            ip, idn = net.segs[j["parent"]].i1, net.segs[j["children"][0]].i0
            d["stenoses"].append(dict(pos_cm=st.xs * 100, diameter_reduction=st.dr, r_min_mm=st.r_min * 1e3,
                                      ffr_20mm_distal=f20, ffr_proximal=float(pm[ip] / Pa), ffr_distal_of_lesion=float(pm[idn] / Pa),
                                      pressure_drop_mmhg=float((pm[ip] - pm[idn]) / MMHG),
                                      flow_ml_s=float(qm[ip] * 1e6)))
        rows[name] = d
    return dict(pa_mean_mmhg=Pa / MMHG, hyperemia_converged=res["converged"], numerical_noise=res["noise"],
                cycles=res["cycles"], vessels=rows)


def mass_imbalance_pct(res, net):
    """|cycle-mean inlet - outlet flow| / inlet, %. Zero for an exact periodic solution."""
    qm = res["q_mean"]
    qin = sum(qm[net.first[s]] for s in net.roots)
    qout = sum(qm[net.last[s]] for s in net.terminals)
    return 100.0 * abs(qin - qout) / max(abs(qin), 1e-30), qin, qout


def segment_mass_balance(res, net, q_floor_ml_s=1e-9):
    """Per-segment cycle-mean leak, (q_first - q_last) / q_first * 100, at full precision.

    Returns (rows, lines): rows for the JSON (floats in mL/s and %, leak None where
    |q_first| < q_floor_ml_s), lines for the log, values printed with repr() (17
    significant digits) so a round-off-level leak is not shown as 0.00.
    """
    qm = res["q_mean"]
    rows = []
    for s, sg in enumerate(net.segs):
        q0 = float(qm[net.first[s]]) * 1e6
        q1 = float(qm[net.last[s]]) * 1e6
        leak = None if abs(q0) < q_floor_ml_s else (q0 - q1) / q0 * 100.0
        rows.append(dict(vessel=sg.vessel, seg=int(sg.idx), q_first_ml_s=q0,
                         q_last_ml_s=q1, leak_pct=leak))
    w = max((len(r["vessel"]) for r in rows), default=8)
    lines = ["segment mass balance (cycle-mean, hyperemia), "
             "leak = (q_first - q_last) / q_first * 100"]
    for r in rows:
        lk = "n/a" if r["leak_pct"] is None else f"{r['leak_pct']!r} %"
        lines.append(f"  {r['vessel']:{w}s}  seg {r['seg']:<3d} q_first {r['q_first_ml_s']!r} mL/s"
                     f"  q_last {r['q_last_ml_s']!r} mL/s  leak {lk}")
    valid = [r for r in rows if r["leak_pct"] is not None]
    if valid:
        m = max(valid, key=lambda r: abs(r["leak_pct"]))
        lines.append(f"  max |leak| over all segments: {abs(m['leak_pct'])!r} % in "
                     f"{m['vessel']} seg {m['seg']}")
    qin = sum(float(qm[net.first[s]]) for s in net.roots)
    qout = sum(float(qm[net.last[s]]) for s in net.terminals)
    whole = (qin - qout) / qin * 100.0 if abs(qin) > 0 else None
    lines.append(f"  whole tree: {'n/a' if whole is None else repr(whole) + ' %'}"
                 f"  (signed, (inlet - outlet) / inlet)")
    return rows, lines


def result_problems(S, imbalance_pct=None, ffr_lo=0.0, ffr_hi=1.10, max_imbalance=15.0):
    """Reasons a solved case is NOT a result (empty list = plausible).

    A converged run is not necessarily a physical one. VMR 0172 with 0.55 mL/s per
    terminal: past ~16 mL/s hyperemic flow the solve jumped (cycle 6, outlet flow
    +71%) to a periodic state with FFR -5.13 .. +4.68 and 25% mass imbalance, and
    reported converged=True -- and the viewer would have coloured it. Mean pressure
    above aortic by more than kinetic recovery (~5%) or below zero, or flow not
    conserved, means the numbers are not FFR."""
    out = []
    vals = []
    for n, d in S["vessels"].items():
        vals.append((d["ffr_distal"], n))
        vals.append((d["ffr_min"], n))
        vals += [(float(v), n) for v in (d.get("centerline") or {}).get("ffr", [])]
    if vals:
        lo, hi = min(vals), max(vals)
        if lo[0] < ffr_lo:
            out.append(f"pressure ratio {lo[0]:.3f} in {lo[1]} (mean pressure below zero)")
        if hi[0] > ffr_hi:
            out.append(f"pressure ratio {hi[0]:.3f} in {hi[1]} (distal mean pressure "
                       f"{100 * (hi[0] - 1):.0f}% above aortic)")
    if not S.get("pa_mean_mmhg", 1.0) > 0:
        out.append("aortic mean pressure not positive")
    if imbalance_pct is not None and imbalance_pct > max_imbalance:
        out.append(f"mass imbalance {imbalance_pct:.1f}% (> {max_imbalance:.0f}%)")
    return out

