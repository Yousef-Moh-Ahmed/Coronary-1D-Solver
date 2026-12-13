"""Outlet RCR calibration: Murray's-law flow split + allometric total flow,
R_total from mean pressure, epicardial (healthy Poiseuille) drop subtracted,
R1 = characteristic impedance (capped), C from the resting time constant."""
import math
import numpy as np
from .geometry import _trapz


def _int_r4(ra, rb, n=64):
    r = np.linspace(ra, rb, n); x = np.linspace(0, 1, n)
    return _trapz(1 / r ** 4, x)   # times L


# Calibration of the calibre rule, TRIED AND REJECTED (kept at 1.0). Against the 14 VMR
# Kawasaki FSI simulations the law delivers a median 0.70x the 3D hyperemic flow (scale
# needed 1.43, IQR 1.15-1.63; leave-one-out 1.42-1.45). Applied with leave-one-out in
# predict mode it did NOT improve FFR: hyperemia median |e| 0.059 -> 0.055 but mean
# 0.073 -> 0.085, rest 0.032 -> 0.037; it made 6/16 vessels of the healthy
# svCoronaryNormal read <= 0.80 (0/16 at 1.0); on the Carson 2019 invasive-FFR benchmark
# MAD 0.094 -> 0.087 only. The per-patient need spans 0.55-2.34x: the calibre law's
# error is patient-specific, so a global factor fixes the median flow and hurts the
# patients already over-flowed. A better flow model (not a scale) is the open item.
CALIBRE_FLOW_SCALE = 1.0


def rest_flow_from_calibre(items, scale=CALIBRE_FLOW_SCALE):
    """Total resting coronary flow (mL/s) from the calibre of each root vessel, times
    `scale` (CALIBRE_FLOW_SCALE, 1.0: see the note above it).

    Q = 1.43 d^2.55 mL/min, d in mm (van der Giessen et al. 2011, J Biomech, measured
    in human coronaries); d is the median diameter over the root's proximal third, so an
    ostial flare does not count. The alternative -- a fixed flow per terminal -- grows
    with the number of outlets an extractor finds, not with the anatomy: on
    svCoronaryNormal it put 12-15 mL/s of hyperemic flow through a 2.7 mm LM and read
    a normal model down to FFR 0.79.
    """
    q = 0.0
    for it in items:
        if it.get("parent") is None:
            r = np.asarray(it["radius_profile_cm"], float) * 10.0
            d = 2.0 * float(np.median(r[: max(3, len(r) // 3)]))
            q += 1.43 * d ** 2.55 / 60.0
    return q * scale


# Flow from cardiac output (Blanco et al. 2018, Sci Rep 8:17275; Bulant et al. 2017,
# J Biomech 51:65): resting coronary flow = 4.5% of cardiac output, hyperemic = CFR 2.6
# times rest, shared between the major arteries by dominance (their Table 3, no ramus),
# Murray's law below that. The total does not depend on the segmented calibre, which is
# where the calibre rule's per-patient error comes from.
CO_FRACTION = 0.045
CO_CFR = 2.6
CO_DEFAULT_L_MIN = 5.0
CO_SHARE = {"right": {"left": 0.82, "right": 0.18},     # LAD+LCx, RCA
            "left": {"left": 0.90, "right": 0.10},
            "co": {"left": 0.84, "right": 0.16}}


def root_side(name):
    """'left' (LM/LAD/LCx), 'right' (RCA), or None when the tree is not anatomically
    named (topological Tree1/Tree2 in an unoriented frame)."""
    u = name.upper()
    if u.startswith(("LM", "LAD", "LCX", "LCA")):
        return "left"
    if u.startswith("RCA"):
        return "right"
    return None


def rest_flow_from_cardiac_output(items, co_l_min=CO_DEFAULT_L_MIN, dominance="right"):
    """(total resting coronary flow in mL/s for the trees in `items`, description).

    0.045*CO for the whole heart, times the share of the trees present: both trees (or
    two or more unnamed roots, taken as both) get all of it; a lone left or right tree
    its dominance share. A lone unnamed root cannot be sided and raises ValueError.
    Pair with hyperemia_factor = 1/CO_CFR so the hyperemic flow is CFR times rest."""
    roots = [v["name"] for v in items if v.get("parent") is None]
    sides = {root_side(n) for n in roots}
    share = CO_SHARE[dominance]
    if {"left", "right"} <= sides or (None in sides and len(roots) >= 2):
        f, what = 1.0, "both trees"
    elif sides == {"left"}:
        f, what = share["left"], f"left tree only ({dominance}-dominant share)"
    elif sides == {"right"}:
        f, what = share["right"], f"right tree only ({dominance}-dominant share)"
    else:
        raise ValueError(f"cannot tell which coronary tree {roots} is (unnamed root); "
                         "extract with the right --coord-system so it is named")
    q = CO_FRACTION * co_l_min * 1000.0 / 60.0 * f
    return q, (f"rest flow from cardiac output {co_l_min:g} L/min: {CO_FRACTION:g} x CO "
               f"x {f:.2f} ({what}) = {q:.2f} mL/s; hyperemic = {CO_CFR:g} x rest")


RIGHT_SIDED = ("RCA", "AM", "PDA", "PL", "RV")


def pim_scale_by_side(items, right=0.30):
    """{vessel: pim_scale} for the coronary outlet: right-sided vessels (RCA lineage, by
    anatomical name) sit in the RV wall and feel ~0.30 of LV pressure (cort.dat of VMR
    0069: 9.96/33.17 = 0.300); everything else 1.0. Trees with only topological names
    (Tree1, Tree2: frame unknown) cannot be sided and stay at 1.0."""
    by = {v["name"]: v for v in items}
    out = {}
    for v in items:
        m, sc = v["name"], 1.0
        while m is not None:
            if m.upper().startswith(RIGHT_SIDED):
                sc = right
                break
            m = by[m].get("parent")
        out[v["name"]] = sc
    return out


def calibrate_outlets(net, par, p_mean, q_total=None):
    """Returns dict terminal-seg-index -> dict(R1,R2rest,Rtot_rest,C,Q_rest)."""
    q_total = par.q_rest_total if q_total is None else q_total
    V = net.vessels
    leaves = [n for n, v in V.items() if not v.children]
    fixed = {k: v for k, v in (par.terminal_flows or {}).items() if k in leaves}
    bad = [k for k in (par.terminal_flows or {}) if k not in leaves]
    if bad:
        raise ValueError(f"terminal_flows names that are not terminal vessels: {bad}; terminals are {leaves}")
    free = [n for n in leaves if n not in fixed]
    Qleaf = dict(fixed)
    if free:
        left = q_total - sum(fixed.values())
        if left <= 0:
            raise ValueError("terminal_flows already exceed the total resting flow; raise --q-rest-ml-s")
        w = {n: V[n].r_b ** par.flow_exponent for n in free}
        sw = sum(w.values())
        Qleaf.update({n: left * w[n] / sw for n in free})
    q_total = sum(Qleaf.values())
    Qv = {}
    def flow(n):
        if n in Qv: return Qv[n]
        Qv[n] = Qleaf[n] if not V[n].children else sum(flow(c) for c in V[n].children)
        return Qv[n]
    for n in V: flow(n)
    p_ven = par.p_venous_mmhg * 133.322
    out = {}
    for n in leaves:
        dp, m = 0.0, n
        while m is not None:
            v = V[m]
            dp += 8 * par.mu * v.int_r4 / math.pi * Qv[m]
            m = v.parent
        Rtot = max((p_mean - p_ven - dp) / Qleaf[n], 0.3 * (p_mean - p_ven) / Qleaf[n])
        s = net.seg_of_vessel[n][-1]; i = net.segs[s].i1
        Zc = par.rho * net.c0[i] / net.A0[i]
        # Cap R1 against the HYPEREMIC total, not the resting one. R1 is not scaled at
        # hyperemia, so capping it at r1_cap*Rtot_rest can leave it larger than the whole
        # hyperemic budget (0.24*Rtot), forcing the R2 floor and silently weakening the
        # flow reserve. Measured on real anatomy: every terminal clamped, achieving 0.312
        # instead of the requested 0.240 -- about a quarter of the reserve lost.
        # R1 = Zc minimises wave reflection, but FFR is a cycle mean and wave effects do
        # not reach it (measured: compliance changes FFR by 1e-4), so the resistance
        # budget is what matters here.
        R1 = min(Zc, par.r1_cap * par.hyperemia_factor * Rtot)
        R2 = Rtot - R1
        C = par.tau_rest / R2
        d = dict(vessel=n, R1=R1, R2=R2, Rtot=Rtot, C=C, Q_rest=Qleaf[n])
        if par.outlet_model == 'coronary':
            # Split the same totals across the intramyocardial-pump element so the
            # STEADY behaviour is unchanged (Ra+Ram+Rv = Rtot): switching models must not
            # silently re-calibrate the mean flow, only add the pulsatile mechanism.
            # Ra and Rv do not dilate, so they are fractions of the HYPEREMIC total, not
            # the resting one. Taken against the resting total they came to
            # (0.32+0.16) = 0.48*Rtot, which alone exceeds the whole hyperemic budget of
            # 0.24*Rtot -- Ram was then forced to its floor and CFR collapsed from 4.01
            # to 2.01 (measured). Scaling by hyperemia_factor leaves Ram doing the
            # dilating, which is the physiology: the microvasculature is what responds.
            d.update(Ra=par.cor_ra_frac * par.hyperemia_factor * Rtot,
                     Ram=Rtot - (par.cor_ra_frac + par.cor_rv_frac)
                         * par.hyperemia_factor * Rtot,
                     Rv=par.cor_rv_frac * par.hyperemia_factor * Rtot,
                     Ca=par.cor_ca_frac * C,
                     Cim=par.cor_cim_frac * C,
                     pim_scale=(par.pim_scale_by_vessel or {}).get(n, par.pim_scale))
        out[s] = d
    return out


def hyperemic(wk, par):
    """Vasodilated outlets: Rtot scaled by par.hyperemia_factor, R1 and C unchanged.

    R1 = min(Zc, r1_cap*Rtot) is not scaled, so on terminals where R1 approaches the
    target total the R2 floor binds and the achieved reduction is weaker than requested.
    Each outlet records 'hyperemia_achieved' so this is visible rather than silent.
    """
    out, clamped = {}, []
    for s, d in wk.items():
        Rt = par.hyperemia_factor * d["Rtot"]
        R1 = d["R1"]
        R2 = max(Rt - R1, 0.05 * Rt)
        achieved = (R1 + R2) / d["Rtot"]
        new = dict(d, R2=R2, Rtot=R1 + R2, hyperemia_achieved=achieved)
        if par.outlet_model == 'coronary':
            # Vasodilation acts on the MICROvasculature (Ram), not on the proximal
            # arterial resistance Ra or the venous Rv. Scaling everything uniformly would
            # dilate the wrong compartments.
            Rtot_new = R1 + R2
            fixed = d["Ra"] + d["Rv"]
            new.update(Ram=max(Rtot_new - fixed, 0.05 * Rtot_new))
        out[s] = new
        if achieved > par.hyperemia_factor * 1.01:
            clamped.append((d["vessel"], achieved))
    if clamped:
        print("  WARNING: R2 floor clamped the hyperemic resistance on "
              + ", ".join(f"{v} ({a:.3f} vs requested {par.hyperemia_factor:.3f})" for v, a in clamped)
              + "; coronary flow reserve will fall short. Lower par.r1_cap to leave room for R2.")
    return out
