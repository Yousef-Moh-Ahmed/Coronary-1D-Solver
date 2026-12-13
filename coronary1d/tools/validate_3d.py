"""Validate the STL -> 1D pipeline against VMR 3D results: one harness, many patients.

Replaces compare_3d.py, compare_3d_full.py and coronary1d_rs/compare_sv.py, which each
matched outlets to 3D caps their own way and compared different things.

For every case (vmr/<MODEL>_3D_FSI_<STATE>_VTP, STATE = HYPER and/or REST) it

  1. reads the 3D result: wall pressure and cap fluxes in every snapshot of one cycle
     (checked: the last snapshot must repeat the first), the aortic-inlet pressure wave;
  2. extracts the 1D tree from the 3D surface itself (exactly the simulated geometry);
  3. maps each 1D outlet to its 3D cap (nearest centroid, must be one-to-one);
  4. solves the 1D tree, recording waveforms along every vessel (probe nodes), in
       matched -- 3D outlet mean flows + 3D inlet pressure wave: tests geometry + 1D
                  physics alone;
       predict -- what the app does from an STL alone (flow rule, generic or patient
                  aortic pressure): tests the whole product;
  5. compares, per vessel and site:
       mean pressure ratio (FFR at hyperemia, Pd/Pa at rest), along-vessel rms,
       pressure WAVEFORMS (3D wall pressure at the section vs 1D p(t)),
       outlet flow waveforms (3D cap flux vs 1D outflow),
       and, if vmr/<MODEL>_3D_FSI_HYPER_VTU exists, section-averaged VELOCITY and flow
       inside the vessels (3D volume field integrated over the cross-section) and the 3D
       section area against the extracted 1D area.

    python tools/validate_3d.py --cases 0171_H_CORO_KD 0069_H_CORO_KD --modes matched
    python tools/validate_3d.py --all --out docs/validation        # every case present
    python tools/validate_3d.py --all --param friction_zeta=2 ...   # an A/B

Surface (VTP) results have velocity only on the wall (wall motion) and caps, so
velocity inside vessels needs the VTU archive: tools/fetch_vmr.py <M> --results
3D_FSI_HYPER_VTU.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RS = os.path.join(os.path.dirname(ROOT), "coronary1d_rs")
sys.path.insert(0, ROOT)
sys.path.insert(0, RS)

MMHG_CGS = 1333.22          # dyn/cm^2 per mmHg (svSolver / svFSI results are CGS)
# coronary outlet caps are < 0.25 x the aortic inlet radius (0.6-1.1 mm against 8.7-9.5
# on 0171/0069); 0.5 also took 0069's 3.7 mm arch branch (14 mL/s) as coronary.
CORONARY_CAP = 0.25
FAR_MM = 5.0                # a 1D outlet with no 3D cap this close was closed in 3D


# ============================================================== case metadata
def find_cases(vmr):
    out = set()
    for d in glob.glob(os.path.join(vmr, "*_3D_FSI_*_VTP")):
        m = re.match(r"(.+)_3D_FSI_(HYPER|REST)_VTP$", os.path.basename(d))
        if m and not os.path.exists(d + ".incomplete"):
            out.add(m.group(1))
    return sorted(out)


def _num(s):
    m = re.search(r"[-+]?\d+(\.\d+)?", s or "")
    return float(m.group(0)) if m else None


def clinical(vmr, model):
    """HR (bpm) and cuff BP (mmHg) from the project's ClinicalData.csv; the column names
    differ between VMR cohorts ('HR (bpm)' / 'Heart Rate (beats/min)', 'BP (mmHg)'
    '106/48' / separate 'P sys SP', 'P sys DP')."""
    f = glob.glob(os.path.join(vmr, model, "*", "*ClinicalData.csv"))
    if not f:
        return {}
    rows = list(csv.reader(open(f[0], encoding="utf-8-sig")))
    h, r = rows[0], next((r for r in rows[1:] if len(r) == len(rows[0])), None)
    if r is None:
        return {}
    d = dict(zip(h, r))
    out = {}
    for k, v in d.items():
        kl = k.lower()
        if kl.startswith("hr") or "heart rate" in kl:
            out["hr"] = _num(v)
        elif kl.startswith("bp") and "/" in v:
            s, di = v.split("/")[:2]
            out["sys"], out["dia"] = _num(s), _num(di)
        elif "sys" in kl and "sp" in kl:
            out["sys"] = _num(v)
        elif "sys" in kl and "dp" in kl:
            out["dia"] = _num(v)
    return {k: v for k, v in out.items() if v}


def period_of(vmr, model, hr=None):
    """Cardiac period of the 3D run: the inflow file it was driven with if the project
    has one, else 60/HR from the clinical data."""
    for f in glob.glob(os.path.join(vmr, model, "*", "Simulations", "*", "inflow.flow")):
        t = np.loadtxt(f)[:, 0]
        if len(t) > 2:
            return float(t[-1] - t[0]), "inflow.flow"
    if hr:
        return 60.0 / hr, "clinical HR"
    return None, None


# ============================================================== 3D reference
def _read(path):
    import vtk
    r = vtk.vtkXMLPolyDataReader() if path.endswith(".vtp") else \
        vtk.vtkXMLUnstructuredGridReader()
    r.SetFileName(path)
    r.Update()
    return r.GetOutput()


def load_surface(rdir, to_mm=10.0):
    """3D surface result of one state: mesh (mm), caps, per-snapshot cap OUTflow (mL/s)
    and wall pressure (mmHg), the aortic-inlet pressure wave, cycle-closure checks."""
    import trimesh
    from vtk.util.numpy_support import vtk_to_numpy as v2n
    from stlprep.capping import flat_caps, sharp_rim_caps

    sub = glob.glob(os.path.join(rdir, "**", "average_result.vtp"), recursive=True)
    if not sub:
        raise RuntimeError(f"no average_result.vtp under {rdir}")
    d = os.path.dirname(sub[0])
    avg = _read(sub[0])
    P = v2n(avg.GetPoints().GetData()) * to_mm
    F = v2n(avg.GetPolys().GetData()).reshape(-1, 4)[:, 1:]
    gid = v2n(avg.GetPointData().GetArray("GlobalNodeID"))
    m = trimesh.Trimesh(P, F, process=False)
    caps = flat_caps(m)
    caps += sharp_rim_caps(m, taken=caps)        # FSI caps are often not planar
    if len(caps) < 3:
        raise RuntimeError(f"only {len(caps)} flat caps on the 3D surface")
    for c in caps:
        f = c["faces"]
        n = (m.face_normals[f] * m.area_faces[f, None]).sum(0)
        c["n"], c["verts"] = n / np.linalg.norm(n), np.unique(m.faces[f])
        c["area_mm2"] = float(m.area_faces[f].sum())
    files = sorted(glob.glob(os.path.join(d, "all_results_*.vtp")))
    if len(files) < 4:
        raise RuntimeError("need the all_results_*.vtp snapshots")
    Q = np.zeros((len(files), len(caps)))
    PW = np.zeros((len(files), len(P)), np.float32)
    for k, f in enumerate(files):
        s = _read(f)
        g = v2n(s.GetPointData().GetArray("GlobalNodeID"))
        o = np.argsort(g)
        idx = o[np.searchsorted(g[o], gid)]
        U = v2n(s.GetPointData().GetArray("velocity"))[idx] * to_mm          # mm/s
        PW[k] = v2n(s.GetPointData().GetArray("pressure"))[idx] / MMHG_CGS
        for j, c in enumerate(caps):
            un = U[m.faces[c["faces"]]].mean(1) @ c["n"]
            Q[k, j] = (un * m.area_faces[c["faces"]]).sum() / 1000.0          # mL/s
    # the inlet carries the most flow (the aortic outlet's plus every coronary's); NOT
    # the widest cap -- on VMR 0177 the descending-aorta outlet (16.1 mm) is wider than
    # the inlet (15.1 mm), every sign flipped and no coronary outlet was found
    inlet = int(np.argmax(np.abs(Q[:-1].mean(0))))
    sign = -np.sign(Q[:-1, inlet].mean())          # make outflow positive at outlets
    Q *= sign
    # the last snapshot must be the first one a period later
    rng = np.ptp(Q[:-1], axis=0).max()
    closure_cycle = float(np.abs(Q[-1] - Q[0]).max() / max(rng, 1e-12))
    Q, PW = Q[:-1], PW[:-1]
    q = Q.mean(0)
    pin = PW[:, caps[inlet]["verts"]].mean(1)
    return dict(mesh=m, caps=caps, Q=Q, q=q, PW=PW, pavg=PW.mean(0), inlet=inlet,
                pa=float(pin.mean()), wave=pin.astype(float).tolist(),
                closure_flux=float(abs(q.sum()) / (0.5 * np.abs(q).sum())),
                closure_cycle=closure_cycle, n_phase=len(Q), dir=d)


def coronary_caps(ref):
    ri = ref["caps"][ref["inlet"]]["radius"]
    return [j for j, c in enumerate(ref["caps"]) if j != ref["inlet"] and ref["q"][j] > 0
            and c["radius"] < CORONARY_CAP * ri]


# ============================================================== geometry
def extract(ref, cache_dir, model):
    """Tree from the 3D surface itself (cached): exactly the simulated geometry. A
    project STL can differ from the simulation mesh (0069: 3 vs 5 coronary outlets)."""
    tree = os.path.join(cache_dir, f"{model}.json")
    if os.path.exists(tree):
        return tree
    from stlprep import Config, run
    stl = os.path.join(cache_dir, f"{model}_surface.stl")
    ref["mesh"].export(stl)
    res = run(stl, Config(units="mm"), out_dir=cache_dir, stem=model, log=lambda s: None)
    return res.paths["tree"]


def leaves_of(items):
    return [v["name"] for v in items if not any(w.get("parent") == v["name"] for w in items)]


def map_outlets(items, ref):
    """leaf -> (cap index, distance mm). Nearest coronary cap; a cap claimed twice or
    a leaf farther than FAR_MM from every cap is reported, not silently used."""
    by = {v["name"]: v for v in items}
    cor = coronary_caps(ref)
    out, far = {}, {}
    for n in leaves_of(items):
        e = np.asarray(by[n]["_centerline_mm"][-1])
        j = min(cor, key=lambda j: np.linalg.norm(ref["caps"][j]["centroid"] - e))
        dist = float(np.linalg.norm(ref["caps"][j]["centroid"] - e))
        (far if dist > FAR_MM else out)[n] = (j, dist)
    seen = {}
    dup = []
    for n, (j, _) in out.items():
        if j in seen:
            dup.append((seen[j], n))
        seen[j] = n
    unmatched = [j for j in cor if j not in seen]
    return out, far, dup, unmatched


def sites(items, fractions=(0.15, 0.5, 0.85)):
    """Comparison sites: a few sections along every vessel."""
    out = []
    for v in items:
        C = np.asarray(v["_centerline_mm"], float)
        if len(C) < 5:
            continue
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
        r = np.asarray(v["radius_profile_cm"], float) * 10
        for f in fractions:
            i = int(round(f * (len(C) - 1)))
            t = C[min(i + 2, len(C) - 1)] - C[max(i - 2, 0)]
            out.append(dict(vessel=v["name"], frac=f, s_mm=float(s[i]), c=C[i],
                            t=t / max(np.linalg.norm(t), 1e-12),
                            r_mm=float(np.interp(f, np.linspace(0, 1, len(r)), r))))
    return out


def wall_pressure_at(ref, c, t, r_mm, slab=0.5):
    """3D wall-pressure series (mmHg, per phase) over the wall ring at a section."""
    from scipy.spatial import cKDTree
    kd = ref.setdefault("_kd", cKDTree(ref["mesh"].vertices))
    V = ref["mesh"].vertices
    ids = np.array(kd.query_ball_point(c, 2.5 * r_mm + 0.5), int)
    if not len(ids):
        return None
    sel = ids[np.abs((V[ids] - c) @ t) < slab]
    return ref["PW"][:, sel].mean(1).astype(float) if len(sel) else None


def along(ref, item):
    """3D mean pressure / aortic mean at every centerline point of one vessel."""
    C = np.asarray(item["_centerline_mm"], float)
    r = np.asarray(item["radius_profile_cm"], float) * 10
    rr = np.interp(np.linspace(0, 1, len(C)), np.linspace(0, 1, len(r)), r)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    out = np.full(len(C), np.nan)
    from scipy.spatial import cKDTree
    kd = ref.setdefault("_kd", cKDTree(ref["mesh"].vertices))
    V, pavg = ref["mesh"].vertices, ref["pavg"]
    for i in range(len(C)):
        t = C[min(i + 1, len(C) - 1)] - C[max(i - 1, 0)]
        t = t / max(np.linalg.norm(t), 1e-12)
        ids = np.array(kd.query_ball_point(C[i], 2.5 * rr[i] + 0.5), int)
        if len(ids):
            sel = ids[np.abs((V[ids] - C[i]) @ t) < 0.5]
            if len(sel):
                out[i] = pavg[sel].mean()
    return s, out / ref["pa"]


# ============================================================== 3D volume (velocity)
def volume_sections(vdir, secs, to_mm=10.0, h_frac=1 / 10.0, log=print):
    """Section-averaged velocity, flow and area of the 3D VOLUME field at each site,
    per phase. A Cartesian grid on the section plane (spacing r/10, out to 1.25 r) is
    located in the mesh ONCE; every snapshot is then a weighted sum of node velocities.
    Grid points outside the lumen (no cell) drop out, so the 3D area is measured, not
    assumed. Points that land in a NEIGHBOURING vessel are excluded by keeping only
    the cells connected to the section centre through located points."""
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy as v2n
    files = sorted(glob.glob(os.path.join(vdir, "**", "all_results_*.vtu"), recursive=True))
    if len(files) < 4:
        return None
    files = files[:-1]
    g0 = _read(files[0])
    gid0 = v2n(g0.GetPointData().GetArray("GlobalNodeID"))
    loc = vtk.vtkStaticCellLocator()
    loc.SetDataSet(g0)
    loc.BuildLocator()
    cell = vtk.vtkGenericCell()
    pc, w = [0.0] * 3, [0.0] * 64
    plans = []
    for sc in secs:
        c = np.asarray(sc["c"]) / to_mm
        t = sc["t"]
        a = np.cross(t, [1, 0, 0] if abs(t[0]) < 0.9 else [0, 1, 0])
        a /= np.linalg.norm(a)
        b = np.cross(t, a)
        R = 1.25 * sc["r_mm"] / to_mm
        h = h_frac * sc["r_mm"] / to_mm
        n = int(np.ceil(R / h))
        ij = [(i, j) for i in range(-n, n + 1) for j in range(-n, n + 1)
              if (i * h) ** 2 + (j * h) ** 2 <= R * R]
        ok = {}
        for (i, j) in ij:
            x = c + i * h * a + j * h * b
            cid = loc.FindCell(x, 1e-9, cell, pc, w)
            if cid >= 0:
                npt = cell.GetNumberOfPoints()
                ok[(i, j)] = ([cell.GetPointId(k) for k in range(npt)], w[:npt])
        # keep the 4-connected component containing the centre (or nearest point)
        if not ok:
            plans.append(None)
            continue
        start = (0, 0) if (0, 0) in ok else min(ok, key=lambda k: k[0] ** 2 + k[1] ** 2)
        comp, stack = {start}, [start]
        while stack:
            i, j = stack.pop()
            for nb in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if nb in ok and nb not in comp:
                    comp.add(nb)
                    stack.append(nb)
        mx = max(len(ok[k][0]) for k in comp)            # tets 4, quadratic tets 10
        ids = np.array([ok[k][0] + [ok[k][0][0]] * (mx - len(ok[k][0])) for k in comp])
        ws = np.array([list(ok[k][1]) + [0.0] * (mx - len(ok[k][1])) for k in comp])
        plans.append(dict(ids=ids, w=ws, dA=h * h, t=t, area_mm2=len(comp) * h * h * 100))
    Qs = np.full((len(files), len(secs)), np.nan)
    Ps = np.full((len(files), len(secs)), np.nan)
    for k, f in enumerate(files):
        g = _read(f)
        gid = v2n(g.GetPointData().GetArray("GlobalNodeID"))
        o = np.argsort(gid)
        idx = o[np.searchsorted(gid[o], gid0)]          # snapshot -> first-file order
        U = v2n(g.GetPointData().GetArray("velocity"))[idx]                  # cm/s
        Pn = v2n(g.GetPointData().GetArray("pressure"))[idx] / MMHG_CGS
        for s, pl in enumerate(plans):
            if pl is None:
                continue
            u = (U[pl["ids"]] * pl["w"][..., None]).sum(1) @ pl["t"]           # cm/s
            Qs[k, s] = u.sum() * pl["dA"]                                       # mL/s
            Ps[k, s] = (Pn[pl["ids"]] * pl["w"]).sum(1).mean()
        log(f"    volume snapshot {k + 1}/{len(files)}")
    area = np.array([pl["area_mm2"] if pl else np.nan for pl in plans])
    # Q mL/s = 1000 mm^3/s over area mm^2 -> mm/s
    return dict(Q=Qs, P=Ps, area_mm2=area, u=Qs * 1000.0 / area[None, :])


# ============================================================== 1D
def solve_1d(tree, ref, state, mode, params, period, probes, rule="calibre",
             tf3=None, scale=None, patient=None, pim=None, log=print):
    """One 1D run. Returns per-vessel (x mm, mean p/pa), probe waveforms, outlet
    waveforms, delivered mean outflow per leaf, imbalance."""
    from bridge import run_native
    from coronary1d.geometry import load_tree
    from coronary1d.network import Network
    from coronary1d.params import Params
    from coronary1d.waveforms import aortic_pressure_fun
    from coronary1d.windkessel import calibrate_outlets, hyperemic, rest_flow_from_calibre

    items = json.load(open(tree))["vessels"]
    leaves = leaves_of(items)
    par = Params(taper_grad_len=2e-3)
    for k, v in params.items():
        if not k.startswith("_"):
            setattr(par, k, v)
    hyper = state == "HYPER"
    if mode == "matched_bc":
        # matched + the 3D run's own outlet physics: coronary outlets driven by the
        # measured Pim(t) from cort.dat (period-normalised onto the 3D beat), right-
        # sided outlets scaled by the project's own right/left Pim ratio.
        tp, pp, right = pim
        Tp = float(tp[-1]) if tp[-1] > 0 else period
        par.outlet_model = "coronary"
        par.pim_fun = lambda t, _t=tp * period / Tp, _p=pp, _T=period: float(
            np.interp(t % _T, _t, _p, period=_T))
        from coronary1d.windkessel import pim_scale_by_side
        par.pim_scale_by_vessel = pim_scale_by_side(items, right=right)
        mode = "matched"
    if par.outlet_model == "coronary" and par.pim_scale_by_vessel is None:
        from coronary1d.windkessel import pim_scale_by_side
        par.pim_scale_by_vessel = pim_scale_by_side(items)
    csvp = None
    inlet3d = mode == "predict" and params.get("_inlet3d")
    if mode == "matched" or inlet3d:
        # the 3D run's own inlet-cap pressure wave (one cycle, closed)
        csvp = os.path.join(os.path.dirname(tree), f"_pa_{state}.csv")
        with open(csvp, "w") as fh:
            fh.write("time_s,pressure_mmHg\n")
            w = ref["wave"]
            for k, p in enumerate(w + [w[0]]):
                fh.write(f"{k * period / len(w):.6f},{p:.5f}\n")
    if mode == "matched":
        f0 = par.hyperemia_factor if hyper else 1.0
        par.terminal_flows = {n: q * 1e-6 * f0 * (scale or {}).get(n, 1.0)
                              for n, (j, q) in tf3.items()}
        qtot = sum(par.terminal_flows.values())
    else:
        if rule == "per_terminal":
            qtot = 0.55e-6 * len(leaves)
        elif rule == "co":
            # cardiac-output rule (windkessel.rest_flow_from_cardiac_output): CFR 2.6
            from coronary1d.windkessel import CO_CFR, rest_flow_from_cardiac_output
            q, _ = rest_flow_from_cardiac_output(
                items, co_l_min=params.get("_co_l_min", 5.0))
            qtot = q * 1e-6
            par.hyperemia_factor = 1.0 / CO_CFR
        else:
            # _calibre_scale REPLACES windkessel.CALIBRE_FLOW_SCALE (leave-one-out runs)
            qtot = rest_flow_from_calibre(
                items, **({"scale": params["_calibre_scale"]}
                          if "_calibre_scale" in params else {})) * 1e-6
        if "outlet_model" not in params:              # the app's outlet (APP_OUTLET_MODEL)
            from coronary1d.params import APP_OUTLET_MODEL
            from coronary1d.windkessel import pim_scale_by_side
            par.outlet_model = APP_OUTLET_MODEL
            if par.outlet_model == "coronary" and par.pim_scale_by_vessel is None:
                par.pim_scale_by_vessel = pim_scale_by_side(items)
        if inlet3d:                      # what the app does with --inlet-csv
            par.p_lv_sys_mmhg = float(max(ref["wave"]))
        elif patient:                    # exactly what the app does with --hr/--bp
            from coronary1d.params import patient_params
            for k, v in patient_params(patient.get("hr"), patient.get("bp")).items():
                setattr(par, k, v)
    V = load_tree(tree, par)
    pa_fun, T, pm = aortic_pressure_fun(par, csvp)
    net = Network(V, par)
    wk = calibrate_outlets(net, par, pm, qtot)
    if hyper:
        wk = hyperemic(wk, par)
    nodes = []
    for p in probes:
        idx = np.concatenate([np.arange(net.segs[s].i0, net.segs[s].i1 + 1)
                              for s in net.seg_of_vessel[p["vessel"]]])
        nodes.append(int(idx[np.argmin(np.abs(net.x[idx] * 1e3 - p["s_mm"]))]))
    r = run_native(net, par, wk, pa_fun, T, pm, tag=f"v3d_{state}_{mode}", quiet=True,
                   probe_nodes=nodes, wave_samples=400)
    qm = r["q_mean"]
    qin = sum(qm[net.first[s]] for s in net.roots)
    qout = sum(qm[net.last[s]] for s in net.terminals)
    per = {}
    for n in V:
        idx = np.concatenate([np.arange(net.segs[s].i0, net.segs[s].i1 + 1)
                              for s in net.seg_of_vessel[n]])
        per[n] = dict(x=net.x[idx] * 1e3, ratio=r["p_mean"][idx] / r["pa_mean"],
                      q=float(qm[idx[-1]] * 1e6))
    term = [net.segs[s].vessel for s in net.terminals]
    rec = r["rec"]
    return dict(per=per, t=rec["t"], T=T, pa_mean=r["pa_mean"],
                probe_p=rec["probe_p"] / 133.322, probe_q=rec["probe_q"] * 1e6,
                probe_a=rec["probe_a"] * 1e6,
                qout={n: rec["qout"][:, i] * 1e6 for i, n in enumerate(term)},
                imbalance=100.0 * abs(qin - qout) / abs(qin), cycles=r["cycles"],
                converged=r["converged"], noise=r["noise"]["max_mmhg"])


def _phase(o, y1, n):
    """1D waveform at the 3D phases k/n of the cycle. Both start at the cycle start;
    in matched mode the 1D inlet IS the 3D inlet wave, so phases line up. A predict run
    may use another period, so time is normalised by each run's own period."""
    tt = np.arange(n) / n * o["T"]
    return np.interp(tt, np.r_[o["t"], o["T"]], np.r_[y1, y1[0]])


def wave_err(y1, y3):
    """mean error, rms of the waveform difference normalised by the 3D swing, corr."""
    rng = max(float(np.ptp(y3)), 1e-9)
    c = float(np.corrcoef(y1, y3)[0, 1]) if np.std(y1) > 0 and np.std(y3) > 0 else np.nan
    return dict(mean_err=float(y1.mean() - y3.mean()),
                nrmse=float(np.sqrt(np.mean((y1 - y3) ** 2)) / rng),
                shape_nrmse=float(np.sqrt(np.mean(((y1 - y1.mean()) - (y3 - y3.mean())) ** 2))
                                  / rng),
                corr=c, amp1=float(np.ptp(y1)), amp3=rng)


# ============================================================== one case
def run_case(model, vmr, cache, modes, params, rules, log=print, tree=None):
    rep = dict(model=model, states={})
    info = clinical(vmr, model)
    T, src = period_of(vmr, model, info.get("hr"))
    from vmr_bcs import pim_waveform                 # None unless the project has cort.dat
    pim = pim_waveform(os.path.join(vmr, model))
    if pim is not None:
        log(f"  cort.dat Pim: period {pim[0][-1]:.3f} s, max {pim[1].max() / 133.322:.1f} "
            f"mmHg, right/left {pim[2]:.2f} -> also runs 'matched_bc'")
    rep.update(clinical=info, period=T, period_source=src)
    if T is None:
        rep["error"] = "no period: no inflow.flow and no HR in the clinical data"
        return rep
    refs = {}
    for st in ("HYPER", "REST"):
        d = os.path.join(vmr, f"{model}_3D_FSI_{st}_VTP")
        if os.path.isdir(d) and not os.path.exists(d + ".incomplete"):
            t0 = time.time()
            refs[st] = load_surface(d)
            log(f"  {st}: {len(refs[st]['caps'])} caps, {refs[st]['n_phase']} phases, "
                f"flux closure {100 * refs[st]['closure_flux']:.2f}%, cycle closure "
                f"{100 * refs[st]['closure_cycle']:.1f}%  ({time.time() - t0:.0f}s)")
    if not refs:
        rep["error"] = "no 3D surface result"
        return rep
    base = refs.get("HYPER") or refs["REST"]
    os.makedirs(cache, exist_ok=True)
    t0 = time.time()
    if tree is None:                     # default: the 3D run's own surface
        tree = extract(base, cache, model)
    else:
        log(f"  tree given: {tree} (must be in mm, in the 3D result's frame)")
    items = json.load(open(tree))["vessels"]
    by = {v["name"]: v for v in items}
    log(f"  tree: {len(items)} vessels, {len(leaves_of(items))} outlets "
        f"({time.time() - t0:.0f}s)")
    probes = sites(items)
    vol = None
    vdir = os.path.join(vmr, f"{model}_3D_FSI_HYPER_VTU")
    if "HYPER" in refs and os.path.isdir(vdir) and not os.path.exists(vdir + ".incomplete"):
        t0 = time.time()
        vol = volume_sections(vdir, probes, log=lambda s: None)
        log(f"  volume sections: {len(probes)} sites ({time.time() - t0:.0f}s)")
    for st, ref in refs.items():
        tf, far, dup, unmatched = map_outlets(items, ref)
        tf3 = {n: (j, float(ref["q"][j])) for n, (j, d) in tf.items()}
        for n in far:                    # opened in extraction, closed in 3D: ~no flow
            tf3[n] = (-1, 1e-3)
        S = dict(far=list(far), duplicate=dup, unmatched_caps=unmatched,
                 q3d_total=float(sum(ref["q"][j] for j in coronary_caps(ref))),
                 closure_flux=ref["closure_flux"], closure_cycle=ref["closure_cycle"],
                 runs={})
        al = {n: along(ref, by[n]) for n in by}
        w3 = [wall_pressure_at(ref, p["c"], p["t"], p["r_mm"]) for p in probes]
        patient = None                   # predict = what the app does with --hr/--bp
        if not params.get("_generic_patient"):
            patient = dict(hr=60.0 / T,
                           bp=f"{info['sys']}/{info['dia']}" if info.get("sys") else None)
        jobs = [("matched", None)] if "matched" in modes else []
        if "matched" in modes and pim is not None:
            jobs.append(("matched_bc", None))
        if "predict" in modes:
            jobs += [("predict", r) for r in rules]
        for mode, rule in jobs:
            key = mode if rule is None else f"predict_{rule}"
            o = solve_1d(tree, ref, st, mode, params, T, probes, rule, tf3,
                         patient=patient, pim=pim)
            if mode.startswith("matched"):         # one pass so the DELIVERED flows match
                sc = {n: tf3[n][1] / max(o["per"][n]["q"], 1e-9) for n in tf3}
                o = solve_1d(tree, ref, st, mode, params, T, probes, rule, tf3, sc,
                             pim=pim)
            S["runs"][key] = score(o, ref, by, al, probes, w3, tf3, far, vol, st, T)
            m = S["runs"][key]["summary"]
            log(f"  {st:5s} {key:22s} ratio |e| {m['ratio_mean_abs_err']:.3f} "
                f"(max {m['ratio_max_abs_err']:.3f}, calls {m.get('calls', '-')})  "
                f"P-wave nrmse {m['pwave_nrmse']:.2f}  Q-out mean err "
                f"{m['qout_mean_pct_err']:+.0f}% nrmse {m['qout_nrmse']:.2f}"
                + (f"  u-vol nrmse {m['u_nrmse']:.2f} area 1D/3D {m['area_ratio']:.2f}"
                   if "u_nrmse" in m else "")
                + f"  imb {o['imbalance']:.1f}%"
                + ("" if m["valid"] else "  INVALID (" + ", ".join(m["problems"]) +
                   "; the app refuses this result)"))
        rep["states"][st] = S
    rep["tree"] = tree
    return rep


def score(o, ref, by, al, probes, w3, tf3, far, vol, st, T):
    rows = []
    for n in by:
        s3, f3 = al[n]
        ok = np.isfinite(f3)
        if not ok.any() or n in far:
            continue
        k = np.flatnonzero(ok)[-max(1, ok.sum() // 20):]
        f1 = np.interp(s3, o["per"][n]["x"], o["per"][n]["ratio"])
        rows.append(dict(vessel=n, r3=float(f3[k].mean()), r1=float(f1[k].mean()),
                         along_rms=float(np.sqrt(np.mean((f1 - f3)[ok] ** 2)))))
    e = np.array([r["r1"] - r["r3"] for r in rows])
    summ = dict(ratio_mean_err=float(e.mean()), ratio_mean_abs_err=float(np.abs(e).mean()),
                ratio_max_abs_err=float(np.abs(e).max()),
                along_rms=float(np.sqrt(np.mean([r["along_rms"] ** 2 for r in rows]))),
                max_ratio_1d=float(max(np.max(v["ratio"]) for v in o["per"].values())),
                imbalance=o["imbalance"], noise_mmhg=o["noise"], cycles=o["cycles"])
    # the app's own validity test (coronary1d.ffr.result_problems), on the same numbers
    lo = min(float(np.min(v["ratio"])) for v in o["per"].values())
    probs = []
    if lo < 0.0:
        probs.append(f"ratio {lo:.2f}")
    if summ["max_ratio_1d"] > 1.10:
        probs.append(f"ratio {summ['max_ratio_1d']:.2f}")
    if o["imbalance"] > 15.0:
        probs.append(f"imbalance {o['imbalance']:.0f}%")
    summ["valid"], summ["problems"] = not probs, probs
    if st == "HYPER":
        summ["calls"] = f"{sum((r['r1'] <= 0.8) == (r['r3'] <= 0.8) for r in rows)}/{len(rows)}"
    n3 = ref["n_phase"]
    pw = []
    for p, y3, k in zip(probes, w3, range(len(probes))):
        if y3 is None or p["vessel"] in far:
            continue
        y1 = _phase(o, o["probe_p"][k], n3)
        pw.append(dict(vessel=p["vessel"], frac=p["frac"], **wave_err(y1, y3),
                       y1=y1.tolist(), y3=y3.tolist()))
    qw = []
    for n, (j, q) in tf3.items():
        if j < 0 or n not in o["qout"]:
            continue
        y1 = _phase(o, o["qout"][n], n3)
        y3 = ref["Q"][:, j]
        qw.append(dict(vessel=n, **wave_err(y1, y3), pct_err=float(100 * (y1.mean() / y3.mean() - 1)),
                       y1=y1.tolist(), y3=y3.tolist()))
    summ.update(pwave_nrmse=float(np.median([x["nrmse"] for x in pw])) if pw else np.nan,
                pwave_corr=float(np.median([x["corr"] for x in pw])) if pw else np.nan,
                qout_nrmse=float(np.median([x["nrmse"] for x in qw])) if qw else np.nan,
                qout_corr=float(np.median([x["corr"] for x in qw])) if qw else np.nan,
                qout_mean_pct_err=float(np.mean([x["pct_err"] for x in qw])) if qw else np.nan)
    vw = []
    if vol is not None and st == "HYPER":
        for k, p in enumerate(probes):
            if p["vessel"] in far or not np.isfinite(vol["area_mm2"][k]):
                continue
            a1 = _phase(o, o["probe_a"][k], n3)
            q1 = _phase(o, o["probe_q"][k], n3)
            u1 = q1 / a1 * 1000.0                                  # mm/s
            vw.append(dict(vessel=p["vessel"], frac=p["frac"],
                           area_ratio=float(a1.mean() / vol["area_mm2"][k]),
                           q=wave_err(q1, vol["Q"][:, k]), u=wave_err(u1, vol["u"][:, k]),
                           q1=q1.tolist(), q3=vol["Q"][:, k].tolist(),
                           u1=u1.tolist(), u3=vol["u"][:, k].tolist()))
        if vw:
            summ.update(u_nrmse=float(np.median([x["u"]["nrmse"] for x in vw])),
                        u_mean_pct_err=float(np.median([100 * x["u"]["mean_err"] /
                                                        np.mean(x["u3"]) for x in vw])),
                        qsec_mean_pct_err=float(np.median([100 * x["q"]["mean_err"] /
                                                           np.mean(x["q3"]) for x in vw])),
                        area_ratio=float(np.median([x["area_ratio"] for x in vw])))
    return dict(summary=summ, vessels=rows, pressure_waves=pw, outlet_waves=qw,
                volume_sites=vw)


# ============================================================== report
def plot_case(rep, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for st, S in rep["states"].items():
        runs = S["runs"]
        key = "matched" if "matched" in runs else next(iter(runs))
        R = runs[key]
        fig, ax = plt.subplots(2, 4, figsize=(18, 7))
        ax[0, 0].scatter([v["r3"] for v in R["vessels"]], [v["r1"] for v in R["vessels"]], s=14)
        ax[0, 0].plot([0, 1.05], [0, 1.05], "k:", lw=0.8)
        ax[0, 0].set(xlabel="3D mean p / Pa", ylabel="1D", title=f"{st} distal ratio ({key})")
        pws = sorted(R["pressure_waves"], key=lambda x: -x["nrmse"])
        picks = pws[:2] + pws[len(pws) // 2:len(pws) // 2 + 1] + pws[-1:]   # worst, median, best
        for x, a in zip(picks, (ax[0, 1], ax[0, 2], ax[0, 3], ax[1, 0])):
            a.plot(x["y3"], "k-", label="3D")
            a.plot(x["y1"], "r--", label="1D")
            a.set(title=f"p {x['vessel']} @{x['frac']:.2f} nrmse {x['nrmse']:.2f}",
                  xlabel="phase", ylabel="mmHg")
        for x in R["outlet_waves"][:4]:
            l, = ax[1, 1].plot(x["y3"], "-")
            ax[1, 1].plot(x["y1"], "--", color=l.get_color())
        ax[1, 1].set(title="outlet flow (solid 3D, dashed 1D)", xlabel="phase", ylabel="mL/s")
        if R["volume_sites"]:
            for x in R["volume_sites"][:4]:
                l, = ax[1, 2].plot(x["u3"], "-")
                ax[1, 2].plot(x["u1"], "--", color=l.get_color())
            ax[1, 2].set(title="section-mean velocity (solid 3D)", xlabel="phase", ylabel="mm/s")
            ax[1, 3].scatter([x["area_ratio"] for x in R["volume_sites"]],
                             [x["u"]["nrmse"] for x in R["volume_sites"]], s=12)
            ax[1, 3].set(xlabel="1D area / 3D area", ylabel="velocity nrmse",
                         title="sections: area vs velocity error")
        else:
            ax[1, 2].axis("off")
            ax[1, 3].axis("off")
        fig.suptitle(f"{rep['model']} {st}")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"{rep['model']}_{st}.png"), dpi=90)
        plt.close(fig)


def summary_table(reps):
    keys = ("ratio_mean_abs_err", "ratio_max_abs_err", "calls", "max_ratio_1d",
            "pwave_nrmse", "pwave_corr", "qout_mean_pct_err", "qout_nrmse", "qout_corr",
            "u_nrmse", "u_mean_pct_err", "area_ratio", "imbalance")
    lines = ["| case | state | run | " + " | ".join(keys) + " |",
             "|" + "---|" * (len(keys) + 3)]
    agg = {}
    for rep in reps:
        for st, S in rep.get("states", {}).items():
            for run, R in S["runs"].items():
                m = R["summary"]
                if m.get("valid") is False:       # the app shows nothing: not averaged in
                    lines.append(f"| {rep['model']} | {st} | {run} | INVALID: "
                                 + ", ".join(m["problems"]) + " |")
                    agg.setdefault((st, run, "_invalid"), []).append(1)
                    continue
                cells = []
                for k in keys:
                    v = m.get(k, "")
                    cells.append(v if isinstance(v, str) else f"{v:.3g}")
                    if not isinstance(v, str) and v != "":
                        agg.setdefault((st, run, k), []).append(v)
                lines.append(f"| {rep['model']} | {st} | {run} | " + " | ".join(cells) + " |")
    lines += ["", "| state | run | n | " + " | ".join(f"median {k}" for k in keys
                                                       if k != "calls") + " |",
              "|" + "---|" * (len(keys) + 2)]
    for st, run in sorted({(a, b) for a, b, _ in agg}):
        n = len(agg.get((st, run, "ratio_mean_abs_err"), []))
        bad = len(agg.get((st, run, "_invalid"), []))
        cells = []
        for k in keys:
            if k == "calls":
                continue
            v = agg.get((st, run, k))
            cells.append(f"{np.median(v):.3g}" if v else "")
        lines.append(f"| {st} | {run} | {n}" + (f" (+{bad} invalid)" if bad else "")
                     + " | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vmr", default=os.path.join(ROOT, "vmr"))
    ap.add_argument("--cases", nargs="*", default=[])
    ap.add_argument("--all", action="store_true", help="every case with a 3D result")
    ap.add_argument("--modes", default="matched,predict")
    ap.add_argument("--rules", default="per_terminal,calibre",
                    help="flow rules tried in predict mode")
    ap.add_argument("--legacy-numerics", action="store_true",
                    help="Params defaults instead of params.MEASURED_GEOMETRY")
    ap.add_argument("--param", action="append", default=[],
                    help="Params override, e.g. friction_zeta=2; '_calibre_scale=1.5'")
    ap.add_argument("--predict-inlet-3d", action="store_true",
                    help="predict mode: drive the inlet with the 3D run's own inlet "
                         "pressure wave (as --inlet-csv would) instead of HR/BP")
    ap.add_argument("--generic-patient", action="store_true",
                    help="predict at the app's defaults (120/80 mmHg, 67 bpm) instead "
                         "of the patient's clinical HR and cuff BP")
    ap.add_argument("--out", default=os.path.join(ROOT, "validation"))
    ap.add_argument("--cache", default=None, help="extracted trees (default <out>/trees)")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--tree", action="append", default=[], metavar="MODEL=PATH",
                    help="score this pre-extracted tree (e.g. from the project STL, as a "
                         "user would drop it in the app) instead of extracting the 3D "
                         "surface; its _centerline_mm must be in the 3D result's frame")
    a = ap.parse_args()

    params = {}
    if not a.legacy_numerics:
        from coronary1d.params import MEASURED_GEOMETRY
        params.update(MEASURED_GEOMETRY)
    for kv in a.param:
        k, v = kv.split("=", 1)
        if v in ("True", "False"):
            params[k] = v == "True"
        else:
            try:
                params[k] = float(v)
            except ValueError:
                params[k] = v
    if a.generic_patient:
        params["_generic_patient"] = True
    if a.predict_inlet_3d:
        params["_inlet3d"] = True
    trees = dict(t.split("=", 1) for t in a.tree)
    cases = find_cases(a.vmr) if a.all else a.cases
    if not cases:
        ap.error("no cases (give --cases or --all)")
    os.makedirs(a.out, exist_ok=True)
    cache = a.cache or os.path.join(a.out, "trees")
    reps = []
    for model in cases:
        print(f"\n=== {model}")
        t0 = time.time()
        try:
            rep = run_case(model, a.vmr, cache, a.modes.split(","), params,
                           a.rules.split(","), tree=trees.get(model))
        except Exception as e:                   # one broken case must not stop the rest
            import traceback
            traceback.print_exc()
            rep = dict(model=model, error=f"{type(e).__name__}: {e}")
        rep["seconds"] = time.time() - t0
        if rep.get("error"):
            print(f"  SKIPPED: {rep['error']}")
        reps.append(rep)
        json.dump(rep, open(os.path.join(a.out, f"{model}.json"), "w"), default=float)
        if not a.no_plots and rep.get("states"):
            plot_case(rep, a.out)
    tab = summary_table(reps)
    hdr = (f"params: {json.dumps(params)}\nmodes: {a.modes}  rules: {a.rules}\n"
           f"skipped: {[r['model'] + ': ' + r['error'] for r in reps if r.get('error')]}\n\n")
    open(os.path.join(a.out, "summary.md"), "w").write(hdr + tab + "\n")
    print("\n" + tab)


if __name__ == "__main__":
    main()
