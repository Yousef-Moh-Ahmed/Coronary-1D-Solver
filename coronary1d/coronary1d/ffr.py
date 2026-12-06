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
