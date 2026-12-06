"""All tunable parameters in SI units (m, kg, s, Pa)."""
from dataclasses import dataclass

MMHG = 133.322


@dataclass
class Params:
    # ---- blood ----
    rho: float = 1060.0          # kg/m^3
    mu: float = 3.5e-3           # Pa s
    # ---- aortic pressure (used if no CSV is given) ----
    p_sys_mmhg: float = 120.0
    p_dia_mmhg: float = 80.0
    period: float = 0.9          # s (overridden by pressure CSV period)
    p_venous_mmhg: float = 5.0   # outlet reference pressure of the RCR
    # ---- vessel wall:  Eh/r0 = k1*exp(k2*r0)+k3   (Olufsen et al. 2000, SI) ----
    k1: float = 2.0e6            # Pa
    k2: float = -2253.0          # 1/m
    k3: float = 8.65e4           # Pa
    # ---- numerics ----
    dx: float = 2.0e-3           # target cell size (m)
    min_cells: int = 6
    cfl: float = 0.3
    # 3-point filter strength (0 = off). NOT MASS CONSERVING -- see below.
    #
    # `qn[I] += eps*(qn[I+1] - 2 qn[I] + qn[I-1])` changes the flux without a matching
    # change to area, and it is applied to INTERIOR nodes only while the segment ends are
    # pinned by the junction/BC Newton solves, so the diffusive flux leaks at both ends.
    # The filter on (A - A0) has the same problem. Net effect: cycle-mean flow is not
    # constant along a segment, when for a periodic solution it must be.
    #
    # Measured 2026-12-05 (tools/../coronary1d_rs/diag_mass.py), inlet vs outlet mean flow:
    #   svCoronaryNormal   smooth 0.00 UNSTABLE   0.01 7.1%   0.02 11.0%   0.05 19.2%   0.10 29.6%
    #   generated tree_44  smooth 0.00  1.18%     0.01 1.20%  0.02  1.22%  0.05  1.34%  0.10 1.64%
    # Junctions conserve exactly (0.000%); the entire loss is within segments. Outlet flow
    # is unaffected (~18.3 mL/s at every setting) -- it is the INLET that inflates, i.e.
    # the filter destroys flow in transit and the ostium over-supplies to compensate.
    #
    # Why it was never caught: on the synthetic trees the error is ~1.2%, inside every
    # tolerance in the suite. It only becomes serious on extracted geometry, where short
    # segments put far more nodes next to a pinned boundary. It surfaced only when inlet
    # flow was first plotted.
    #
    # Consequences: proximal flows are overestimated by up to 19%, which feeds the
    # Bernoulli |q|q term, so proximal lesion pressure drops are overestimated too. FFR
    # moves less than the flow does (min FFR 0.8367 at 0.01 against 0.8162 at 0.05) but it
    # is not negligible. Left at 0.05 because svCoronaryNormal is UNSTABLE without it and
    # lowering it trades one error for another; a real fix needs a conservative
    # stabilisation (flux-form artificial viscosity that also corrects the pinned ends).
    smooth: float = 0.05
    # Apply the filter in FLUX form, with zero flux on the interfaces touching a pinned
    # segment end, so it cannot leak mass. Measured on svCoronaryNormal at smooth=0.05:
    # inlet/outlet imbalance 19.227% -> 2.607%, inlet flow 22.58 -> 18.97 mL/s, ringing
    # unchanged at 0.0005 mmHg. It also stops the inlet inflating with smooth (18.87-18.97
    # across 0.01-0.10, against 19.8-26.0 before), which is the signature of conservation.
    #
    # The residual 2.6% (1.2% on generated trees) is NOT this filter and NOT imperfect
    # periodicity -- it is identical at tol 2e-3 and 1e-8 over 12 cycles. It is a
    # scheme-level defect at the pinned segment ends, still open.
    #
    # Opt-in: it shifts FFR by ~0.03 and the committed baseline predates it.
    conservative_smooth: bool = False
    # Window for estimating dr/dx by local least-squares rather than a 2-point difference.
    # 0 = plain np.gradient, which is the default: on the analytic example profiles a 2 mm
    # window is too wide and over-smooths genuine taper (measured: tree_10 moved 0.021 FFR,
    # past the 2e-3 baseline tolerance), so this must stay opt-in rather than global.
    #
    # SET IT (~2e-3) WHEN SOLVING GEOMETRY EXTRACTED FROM A SURFACE MESH. A0 must keep the
    # local throat, but dA0/dx and dbeta/dx are well-balancing terms for *gradual* taper,
    # so the two want different resolutions. With 2-point differencing a measured
    # profile's sampling noise becomes a spurious taper gradient: +-3.6% scatter at 0.25 mm
    # spacing gives dr/dx ~ 0.2 against a true taper of 0.019, which solved a healthy
    # branch to FFR 0.797 against a true 0.975 -- while its Poiseuille resistance was
    # actually 8.8% LOWER than ground truth and total epicardial loss was 0.18 mmHg.
    # Pre-smoothing the profile instead only trades that against erasing the lesion
    # (measured: no window fixes both; the best compromise was still 0.08 FFR out).
    taper_grad_len: float = 0.0      # m
    u_margin: float = 1.5        # m/s added to c when sizing dt
    noise_warn_mmhg: float = 0.1   # warn if outlet-pressure 2nd-difference rms exceeds this
    min_cycles: int = 3
    max_cycles: int = 10
    tol: float = 2.0e-3          # periodicity tolerance (relative, outlet flows)
    # ---- stenosis lumped model (Young & Tsai) ----
    # Bifurcation coupling: 'total' conserves total pressure (no junction loss); 'static'
    # instead assumes the kinetic-energy difference fully dissipates. Real bifurcations
    # lose only ~10-50% of it, so 'total' is the closer approximation, and it matches how
    # stenosis junctions are already coupled (total pressure + an explicit Delta_p term)
    # rather than mixing conventions. That consistency argument is the whole basis for the
    # 2026-12-03 change from 'static'.
    #
    # It is NOT justified by fixing FFR > 1, which was the original motivation and did not
    # survive measurement: 'static' gave one vessel above 1.0 (tree_10/LCx_b1, 1.0020) and
    # 'total' gives two (tree_1/LAD_b2 1.0065, tree_5/LCx_b1 1.0003). The real cause is a
    # convention mismatch at the INLET, not the junctions -- the inlet imposes pa as
    # *static* pressure while 'total' junctions conserve static + kinetic, so any net
    # deceleration from ostium to terminal converts kinetic head back into static pressure
    # and can read above pa. Arguably not even an error: real vessels do recover pressure
    # as they widen, and measured FFR occasionally exceeds 1. Use ffr_distal_clipped if a
    # hard cap is wanted; a principled fix would impose pa as total pressure, or add
    # junction losses.
    #
    # Effect of the switch, measured over 70 vessels: mean |dFFR| 0.0029, max 0.0214, and
    # only 3 vessels beyond 0.01 -- all of them lesion-free. The decision-relevant lesions
    # barely moved (tree_44/RCA_b2 +0.0002). Second-order either way. To be settled
    # empirically against the 3D references in PLAN.md Step 3.
    junction_pressure: str = 'total'     # 'total' or 'static'
    # How the inlet imposes the aortic pressure: 'static' sets p = pa, 'total' sets
    # p + 0.5*rho*u^2 = pa.
    #
    # 'static' is the historical behaviour and the source of FFR > 1. With
    # junction_pressure='total' the junctions conserve static + kinetic, but the inlet
    # pins STATIC pressure to pa, so kinetic head at the ostium is free energy: any net
    # deceleration from ostium to terminal converts it back to static and reads above pa.
    # Measured on an extracted tree whose ostial stub is NARROWER than its own children
    # (model.stl, root1_b1_b1 r 1.80-1.86 mm feeding children at 1.90-1.97): FFR reached
    # 1.0899, and 0.0899 * 90.6 mmHg = 8.1 mmHg is exactly 0.5*rho*u^2 at u = 1.4 m/s,
    # a plausible hyperemic ostial velocity.
    #
    # 'total' removes the inconsistency by making the inlet agree with the junctions.
    # MEASURED (same tree, same flow, Python and native agree to 1.8e-14):
    #   model.stl          static  FFR 0.1269..1.0899, 5 vessels > 1, centerline max 1.1055
    #                      total   FFR 0.1269..1.0211, 1 vessel  > 1, centerline max 1.0353
    #   svCoronaryNormal   static  FFR 0.8162..0.9991, 0 vessels > 1
    #                      total   FFR 0.8087..0.9854, 0 vessels > 1
    # So it removes ~77% of the excess and costs nothing on a tree that never had the
    # problem. It does NOT eliminate it: the residual 1.0211 comes from the SAME kinetic
    # recovery at bifurcations, where children wider than the parent decelerate the flow
    # and total-pressure junctions convert that head back to static. Fixing the rest needs
    # junction losses (real bifurcations dissipate ~10-50% of the kinetic difference),
    # which is not implemented.
    #
    # Kept OPT-IN because it shifts every FFR slightly (svCoronaryNormal moved ~0.008-0.014
    # downward) and the committed baseline was recorded with 'static'.
    inlet_pressure: str = 'static'       # 'static' or 'total'
    # Prescribe FLOW at the inlet instead of pressure: callable(t) -> m^3/s per root, or
    # None for the pressure inlet. SimVascular drives these models with a measured inflow
    # waveform (inflow.flow), so comparing against one of its results while imposing
    # pressure is comparing a different boundary condition, not just different numbers.
    inlet_flow_fun: object = None
    kt: float = 1.52
    # Optional per-lesion multiplier on kt: callable(Stenosis) -> float, or None for the
    # single constant. Kt = 1.52 comes from Young & Tsai's 1973 experiments on smooth,
    # axisymmetric, rigid tubes, yet it carries 83-88% of the lesion pressure drop and
    # Step 6 attributes 19% of FFR variance to it. Real lesions differ in length,
    # entrance/exit asymmetry and eccentricity, so the coefficient should be a function
    # of shape. Calibrating that function needs 3D references on STENOTIC coronaries
    # under hyperemia, which the VMR does not contain (see PLAN.md Step 7) -- so this is
    # the hook, deliberately defaulting to a no-op rather than to an invented formula.
    kt_fun: object = None
    sten_extent_thr: float = 0.02   # detection: radius deficit > 2 % of reference
    # Ignore deficits below this (the paper's detection cut-off).
    #
    # RAISING THIS TO 0.30 WAS TRIED AND REVERTED on 2026-12-04, and the reasoning is worth
    # keeping because it looked airtight. A real coronary lumen WOBBLES: on svCoronaryNormal
    # the radius varies +-25% over a ~10 mm wavelength, and that is genuine geometry, not
    # measurement noise -- perpendicular slice area and inscribed distance-to-surface, which
    # share no machinery, agree on the wobbly vessels with correlation 0.68-0.94
    # (tools/diag_radius_crosscheck.py). At 0.10 every trough becomes a lumped lesion: 23 on
    # a model with no significant disease, each cutting a segment and so dragging dt down.
    # Raising to 0.30 cut lesions 23 -> 4, left all 16 carved synthetic lesions detected
    # (they are all >= 30% DR), kept the committed FFR baseline unchanged (61 tests), and
    # made the solve 4.9x faster.
    #
    # It still made the ANSWER worse. Measured on the same extracted geometry:
    #   thr 0.10   FFR 0.755..0.965, 4/13 at or below 0.80, none above 1.0
    #   thr 0.30   FFR 0.578..1.066, 3/13 at or below 0.80, one above 1.0
    # Raising the threshold does not remove a narrowing, it moves it out of the lumped
    # Young-Tsai element and into the PDE mesh, which then resolves the real 1/r^4 loss
    # directly and reports MORE pressure drop -- plus an unphysical FFR > 1 from kinetic
    # recovery through the converging-diverging section. The wobble is real and costs
    # pressure either way; the only question is which model charges for it, and the lumped
    # one is better behaved.
    sten_min_dr: float = 0.10
    # ---- microvasculature ----
    q_rest_total: float = 4.0e-6    # m^3/s total resting coronary flow (4 mL/s)
    flow_exponent: float = 3.0      # terminal flow share ~ r_distal**exponent (3 = Murray, 7/3 = Kassab scaling)
    terminal_flows: object = None   # optional {vessel: resting flow in m^3/s} overrides
    hyperemia_factor: float = 0.24  # microvascular resistance multiplier (adenosine)
    # ---- coronary outlet with intramyocardial pressure (PLAN.md Step 5) ----
    # 'rcr'      : three-element Windkessel to a constant venous pressure (original)
    # 'coronary' : Ra - Ca - Ra_micro - Cim(Pim) - Rv, i.e. the intramyocardial pump.
    #              Cim sits at the time-varying intramyocardial pressure, so systolic
    #              myocardial compression impedes flow -- the mechanism that makes real
    #              coronary flow diastole-dominant and which 'rcr' cannot represent.
    outlet_model: str = 'rcr'
    # Resistance/compliance split of the coronary element, as fractions of the terminal
    # totals (Kim et al. 2010 coronary BC, commonly used values).
    cor_ra_frac: float = 0.32
    cor_ram_frac: float = 0.52        # unused: Ram takes whatever Ra and Rv leave
    # CALIBRATED, not from literature. Pim drives current through Cim, which can escape
    # venously through Rv or back up through Ram into the artery; only the latter
    # modulates coronary inflow, in roughly the ratio Rv/(Ram+Rv). At Kim's 0.16 the
    # pump barely reaches the artery and peak flow stayed in systole (lag -22 ms).
    # Measured sweep, hyperemic peak-flow lag vs peak aortic pressure / CFR:
    #   0.16 -> -22 ms, CFR 4.00    0.35 -> +194 ms, CFR 4.00
    #   0.55 -> +216 ms, CFR 4.00   0.75 -> +215 ms, CFR 3.59 (reserve starts to break)
    # 0.55 is the most diastolic point that still preserves the flow reserve.
    cor_rv_frac: float = 0.55
    cor_ca_frac: float = 0.11
    cor_cim_frac: float = 0.89
    # Left-ventricular pressure driving Pim. These defaults are VALIDATED, not assumed:
    # they give a mean Pim of 32.96 mmHg against 33.17 measured in the VMR project file
    # for 0069_H_CORO_KD (cort.dat), i.e. within 0.6%.
    p_lv_sys_mmhg: float = 120.0
    p_lv_dia_mmhg: float = 8.0
    systolic_fraction: float = 0.35
    # Pim = pim_scale * p_lv. 1.0 for left-sided vessels (LV wall), ~0.30 for right-sided
    # (RV wall). That 0.30 is also measured: cort.dat gives 9.96/33.17 = 0.300 exactly.
    pim_scale: float = 1.0
    pim_scale_by_vessel: object = None   # optional {vessel_name: scale} override
    tau_rest: float = 0.5           # R2*C time constant at rest (s)
    r1_cap: float = 0.3             # R1 = min(Zc, r1_cap * R_total)
