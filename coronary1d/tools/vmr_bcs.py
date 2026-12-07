"""Read a VMR SimVascular project's boundary conditions.  PLAN.md Step 3.

WHY: comparing extracted 1D FFR against a VMR 3D result is meaningless unless both use
the same outlet conditions. Solving with a generic Murray split against a patient-tuned
3D simulation gave correlation 0.30 and 53% agreement on the 0.80 call -- a measurement
of the BC mismatch, not of the geometry pipeline.

Files, all CGS (solver.inp states density 1.06 g/cm^3, viscosity 0.04 poise):
  solver.inp   lists which surface IDs are RCR and which are CORONARY
  <case>.svpre maps surface ID -> cap .vtp name
  rcrt.dat     RCR outlets: Rp, C, Rd per surface
  cort.dat     coronary outlets as a rational transfer function P(s)/Q(s) =
               (q0 + q1 s + q2 s^2)/(p0 + p1 s + p2 s^2), followed by the
               time-varying intramyocardial pressure Pim(t).
               Steady-state resistance is the DC gain, q0/p0.

    python tools/vmr_bcs.py vmr/0069_H_CORO_KD
"""
import argparse
import glob
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# CGS -> SI. R: dyn*s/cm^5 -> Pa*s/m^3
R_CGS_TO_SI = 1e5
MMHG_PER_BARYE = 1.0 / 1333.22


def find_sim_dir(project):
    cands = glob.glob(os.path.join(project, "**", "solver.inp"), recursive=True)
    if not cands:
        raise SystemExit(f"no solver.inp under {project}")
    return os.path.dirname(cands[0])


def parse_solver_inp(path):
    txt = open(path).read()

    def ids(key):
        m = re.search(rf"List of {key} Surfaces:\s*([\d\s]+)", txt)
        return [int(x) for x in m.group(1).split()] if m else []

    return {"rcr": ids("RCR"), "cor": ids("COR"),
            "period": None}


def parse_svpre(sim_dir):
    """surface id -> cap name"""
    out = {}
    for f in glob.glob(os.path.join(sim_dir, "*.svpre")):
        for line in open(f):
            m = re.match(r"set_surface_id_vtp\s+(\S+)\s+(\d+)", line.strip())
            if m:
                out[int(m.group(2))] = os.path.splitext(os.path.basename(m.group(1)))[0]
        m = re.search(r"bct_period\s+([\d.]+)", open(f).read())
        if m:
            out["_period"] = float(m.group(1))
    return out


def parse_rcrt(path):
    """-> list of dicts, in the order solver.inp lists the RCR surfaces"""
    vals = [l.strip() for l in open(path) if l.strip()]
    i = 1                                  # first line is the global 'numDataRCR' flag
    out = []
    while i < len(vals):
        n = int(float(vals[i])); i += 1    # points in the distal-pressure table
        Rp, C, Rd = (float(vals[i]), float(vals[i + 1]), float(vals[i + 2])); i += 3
        i += n                             # skip the (t, Pd) table
        out.append({"Rp": Rp, "C": C, "Rd": Rd, "Rtot": Rp + Rd})
    return out


def parse_cort(path):
    """-> list of dicts with the transfer-function coefficients and Pim(t)."""
    vals = [l.strip() for l in open(path) if l.strip()]
    out, i = [], 0
    while i < len(vals):
        n = int(float(vals[i].split()[0])); i += 1
        if i < len(vals) and len(vals[i].split()) == 1 and float(vals[i]) == n:
            i += 1                         # the count is repeated
        nums = []
        while i < len(vals) and len(vals[i].split()) == 1 and len(nums) < 11:
            nums.append(float(vals[i])); i += 1
        q0, q1, q2, p0, p1, p2 = nums[:6]
        pim = []
        while i < len(vals) and len(vals[i].split()) == 2 and len(pim) < n:
            t, p = vals[i].split(); pim.append((float(t), float(p))); i += 1
        pim = np.asarray(pim) if pim else np.zeros((1, 2))
        out.append({"q0": q0, "q1": q1, "q2": q2, "p0": p0, "p1": p1, "p2": p2,
                    "Rtot": q0 / p0 if p0 else float("nan"),
                    "Pim_mean_mmHg": float(pim[:, 1].mean()) * MMHG_PER_BARYE,
                    "Pim_max_mmHg": float(pim[:, 1].max()) * MMHG_PER_BARYE,
                    "n_pim": len(pim), "pim": pim})
    return out


def pim_waveform(project):
    """The project's measured intramyocardial pressure, or None without a cort.dat.

    -> (t [s], Pim [Pa], right/left amplitude ratio). All coronary outlets of a project
    share one Pim shape, scaled per outlet; the largest is the left ventricle's, which
    is how Params parameterises it (pim_scale 1.0 left, pim_scale_by_side for right)."""
    cands = glob.glob(os.path.join(project, "**", "cort.dat"), recursive=True)
    if not cands:
        return None
    ent = [e for e in parse_cort(cands[0]) if e["n_pim"] > 2]
    if not ent:
        return None
    left = max(ent, key=lambda e: e["Pim_max_mmHg"])
    lo = min(e["Pim_max_mmHg"] for e in ent)
    return (left["pim"][:, 0], left["pim"][:, 1] * 0.1,         # barye -> Pa
            lo / left["Pim_max_mmHg"])


def cap_centroids(sim_dir, units_to_mm):
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    out = {}
    for f in glob.glob(os.path.join(sim_dir, "**", "mesh-surfaces", "*.vtp"),
                       recursive=True):
        rd = vtk.vtkXMLPolyDataReader(); rd.SetFileName(f); rd.Update()
        pts = vtk_to_numpy(rd.GetOutput().GetPoints().GetData())
        out[os.path.splitext(os.path.basename(f))[0]] = pts.mean(0) * units_to_mm
    return out


def load(project, units="cm"):
    sim = find_sim_dir(project)
    inp = parse_solver_inp(os.path.join(sim, "solver.inp"))
    ids = parse_svpre(sim)
    to_mm = {"mm": 1.0, "cm": 10.0, "m": 1000.0}[units]

    rcr = parse_rcrt(os.path.join(sim, "rcrt.dat")) if \
        os.path.exists(os.path.join(sim, "rcrt.dat")) else []
    cor = parse_cort(os.path.join(sim, "cort.dat")) if \
        os.path.exists(os.path.join(sim, "cort.dat")) else []

    outlets = {}
    for k, sid in enumerate(inp["rcr"]):
        if k < len(rcr):
            outlets[ids.get(sid, f"surf{sid}")] = dict(rcr[k], kind="RCR", sid=sid)
    for k, sid in enumerate(inp["cor"]):
        if k < len(cor):
            outlets[ids.get(sid, f"surf{sid}")] = dict(cor[k], kind="CORONARY", sid=sid)

    caps = cap_centroids(sim, to_mm)
    for name, d in outlets.items():
        d["centroid_mm"] = caps.get(name)
        d["Rtot_SI"] = d["Rtot"] * R_CGS_TO_SI
    return {"sim_dir": sim, "period": ids.get("_period"), "outlets": outlets}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project")
    ap.add_argument("--units", default="cm", choices=["mm", "cm", "m"])
    a = ap.parse_args()

    bc = load(a.project, a.units)
    print(f"simulation dir: {os.path.relpath(bc['sim_dir'], ROOT)}")
    print(f"period: {bc['period']} s\n")
    print(f"{'cap':16s} {'kind':9s} {'Rtot CGS':>12s} {'Rtot SI':>11s} "
          f"{'Pim mean':>9s} {'centroid mm':>26s}")
    for n, d in sorted(bc["outlets"].items(), key=lambda kv: kv[1]["sid"]):
        c = d.get("centroid_mm")
        pim = f"{d['Pim_mean_mmHg']:9.2f}" if "Pim_mean_mmHg" in d else " " * 9
        print(f"{n:16s} {d['kind']:9s} {d['Rtot']:12.1f} {d['Rtot_SI']:11.3e} {pim} "
              f"{np.round(c, 1) if c is not None else '-'}")

    cor = [d for d in bc["outlets"].values() if d["kind"] == "CORONARY"]
    if cor:
        pa = 90.0 * 1333.22                         # mean aortic, barye
        print(f"\nimplied steady coronary flows at {pa * MMHG_PER_BARYE:.0f} mmHg:")
        tot = 0.0
        for n, d in sorted(bc["outlets"].items()):
            if d["kind"] != "CORONARY":
                continue
            q = pa / d["Rtot"]                       # cm^3/s
            tot += q
            print(f"  {n:16s} {q:7.3f} mL/s")
        print(f"  {'total':16s} {tot:7.3f} mL/s")


if __name__ == "__main__":
    sys.exit(main())
