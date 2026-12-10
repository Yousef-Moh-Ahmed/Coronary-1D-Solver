"""All tunable parameters in SI units (m, kg, s, Pa)."""
from dataclasses import dataclass

MMHG = 133.322


@dataclass
class Params:
    # ---- blood ----
    rho: float = 1060.0          # kg/m^3
    mu: float = 3.5e-3           # Pa s
    # Wall-friction velocity profile u ~ (1 - (r/R)^zeta): friction -2(zeta+2) pi nu q/A.
    # 2 = Poiseuille (8 pi nu, the historical default); 9 = the flatter profile most
    # arterial 1D codes use (22 pi nu; Smith 2002, Alastruey/Boileau 2015 benchmark).
    friction_zeta: float = 2.0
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
    # Make each segment's END half-cells obey continuity ("Part B", D4 of the 2026
    # coronary1d_sv diagnosis). The interior MacCormack update is conservative in its own
    # face fluxes, but the end nodes are overwritten by the junction/outlet Newton solves,
    # so the volume between the end node's flow and the first/last face flux is created
    # or destroyed there. True: after the boundary solves, the first/last interior node
    # receives dt/dx*(q_end_step_avg - face_flux), so a segment's interior volume changes
    # by exactly dt*(q_in - q_out) of the end nodes. Needs >= 1 interior node per segment.
    # Opt-in: the committed baseline predates it. Measurements: MEASURED_GEOMETRY note.
    end_flux_correction: bool = False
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
    # Gaussian smoothing length (m) of the radius profile the PDE is built on (0 = off).
    # Lesions are detected on the UNsmoothed profile and stay lumped, so this only
    # removes sub-threshold ripple from A0. Opt-in for extracted geometry: on VMR 0171 a
    # measured profile's +-10% node-to-node ripple drove standing pressure oscillations
    # and FFR up to 1.16 (VMR 0171, 3D-matched flows); flattening one vessel removed them.
    pde_smooth_len: float = 0.0      # m
    # Refine steep tapers (0 = off): a segment whose PDE radius changes by more than this
    # fraction per cell gets finer cells (down to dx/16) until it does not. See
    # network._slope for the measurements and the two rejected alternatives.
    taper_step: float = 0.0
    # Integrate the source terms (friction, taper, stiffness gradient) along the outgoing
    # characteristic that feeds every segment end, instead of carrying W = u +- 4(c-c0)
    # as if the vessel were uniform and frictionless (False = the historical scheme).
    # See Solver._wsrc and the measurements in the MEASURED_GEOMETRY note.
    char_source: bool = False
    # With a lumped lesion in a vessel, the PDE takes the healthy reference for the WHOLE
    # vessel. True: the measured lumen over each ANEURYSM (a bulge reaching 1.5x the
    # reference; geometry._keep_aneurysms), the reference elsewhere. The reference excludes aneurysms by design, so on VMR 0173
    # a mild 11% dip in LAD_prox made the PDE a 0.54 mm tube through a 7.8 mm giant
    # aneurysm (1D FFR 0.12 there against 3D 0.95).
    # NOT in MEASURED_GEOMETRY: on the 11-patient VMR cohort (matched, hyperemia) it took
    # 0173 0.192 -> 0.070 but 0069 0.017 -> 0.032 (9/9 -> 8/9 calls), the rest +-0.005,
    # and 0173 at rest is invalid either way (34-67% mass imbalance inside a 27x-area
    # aneurysm: beyond what a 1D model represents).
    pde_keep_ectasia: bool = False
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


# Numerics for MEASURED (extracted-from-STL) geometry, validated against 3D. Applied by
# tools/solve_extracted.py and coronary1d_rs/solve_native.py (the viewer's FFR button);
# --legacy-numerics there turns it off. NOT the Params defaults, which the committed
# synthetic-tree baselines were recorded with.
#
# Measured 2026-12-07 with tools/compare_3d_full.py (now tools/validate_3d.py), outlet flows and inlet
# pressure taken from the 3D run ("matched3d", so this isolates geometry + 1D physics
# from the flow guess), on two VMR hyperemic FSI results, both Kawasaki-disease patients.
# Mean |FFR error| / worst vessel / vessels on the right side of 0.80 / highest 1D FFR:
#
#                         VMR 0171 (18 vessels)            VMR 0069 (9 vessels)
#   Params defaults       0.125  0.391  13/18  1.158       0.088  0.185  6/9  1.013
#   this preset           0.050  0.127  16/18  1.011       0.022  0.054  8/9  1.005
#   ... pde_smooth_len=0  0.102  0.292  13/18  1.090       0.039  0.104  8/9  1.013
#   ... taper_step=0      0.047  0.109  14/18  1.003       0.069  0.145  8/9  1.005
#   ... friction_zeta=2   0.073  0.187  11/18  1.003       0.053  0.127  5/9  1.005
#
#   pde_smooth_len  -- a measured profile's +-10% node-to-node ripple drove standing
#                      pressure waves and FFR up to 1.16 on 0171. 1 mm: 0.066/0.030,
#                      4 mm: 0.040/0.026, so not tuned to a sharp optimum.
#   taper_step      -- an aneurysm outflow (0069 LAD, r 4.9 -> 1.1 mm) is too steep for
#                      the taper term at 2 mm cells (see network._slope: pressure ROSE
#                      23 mmHg along a narrowing test vessel). Chosen on the analytic
#                      test, not on 3D: 0.1 is converged there and cheaper than 0.05.
#   friction_zeta 9 -- the flat-profile friction most arterial 1D codes use (Smith 2002;
#                      Boileau 2015 benchmark). A literature value, not fitted here.
# Rejected, measured: inlet_pressure='total' (0.047/0.023 vs 0.050/0.022 but 14/18 calls
# against 16/18 -- no support either way, so not added); conservative_smooth (0171
# better, 0069 imbalance 1% -> 11% in an earlier variant); junction_pressure='static'
# (mixed); flat (untapered) segment-end cells -- balanced mass to 0.2% but added a false
# 5 mmHg drop on a mildly tapered analytic vessel.
#
# char_source (added later the same day, measured with tools/validate_3d.py, matched):
# the 12-19% inlet-vs-outlet mean-flow imbalance was the characteristic extrapolation
# that feeds every segment end carrying W = u +- 4(c - c0) as if the vessel were uniform
# and frictionless (Solver._wsrc). Integrating the source along it:
#                         0171 |e| / calls / imbalance     0069 |e| / calls / imbalance
#   without               0.051  15/18  11.9%              0.021  8/9  18.7%
#   char_source           0.044  14/18   2.5%              0.013  9/9   4.9%
# and on the analytic mild taper: imbalance 2.44% -> 0.02%, dp 0.57 -> 0.46 (exact 0.47).
#
# KNOWN LIMIT -- the 3D agreement is partly discretisation error. Refining further
# (taper_step 0.05, 0.025) moves 1D AWAY from 3D: mean signed FFR error +0.029 -> +0.060
# (0171), -0.008 -> +0.056 (0069). The grid-converged 1D model under-predicts the 3D
# hyperemic pressure drop by ~0.06 (FFR reads high = misses disease); the coarse grid's
# extra numerical loss at steep tapers currently stands in for the separation and
# expansion losses 1D does not model. zeta=9 was chosen together with taper_step 0.1, so
# do not change one without re-measuring the pair on the full VMR cohort.
#
# Flow is NOT part of this: with the 3D flows replaced by the rules the viewer offers,
# per-terminal 0.55 mL/s gave 2.3-3.6x the 3D hyperemic coronary flow and calibre
# 0.57-0.83x; no single factor fits both patients, and the 3D flows are themselves VMR's
# tuned boundary conditions, not measurements.
#
# conservative_smooth: the 3-point filter (Params.smooth) must stay on for stability, but
# its plain form corrects interior nodes while the segment ends are pinned, so mean flow
# leaks inside segments (see Params.smooth). char_source targets the segment-END part of
# the imbalance and conservative_smooth (flux form) the INTERIOR part. Params defaults
# unchanged so the synthetic baseline stays valid.
# Re-tested 2026-12-10 WITH char_source on (the "Rejected" note above predates it),
# solve_native.py defaults (0.55 mL/s per terminal, exponent 2.7, coronary outlets,
# 120/80 @ 67 bpm), inlet/outlet mean-flow imbalance without -> with:
#   _v_svCoronaryNormal   0.33% -> 0.00%   FFR min 0.7549 -> 0.7583, 6/16 <= 0.80 both
#   _v_vmr0069            0.02% -> 3.75%   WORSE;  min 0.8446 -> 0.8507, 0/3 both
#   _v_vmr0171            5.76% -> 1.71%   min 0.5517 -> 0.5416, 8/12 both
# Mixed, so still unproven. The 3D-cohort check (tools/validate_3d.py --all) has NOT
# been done yet.
#
# end_flux_correction (Params.end_flux_correction, "Part B" / D4 of coronary1d_sv):
# diagnosis 2026-12-10 on _v_combined_binary.json (app settings, smooth 0.05) with the
# scheme's own face fluxes: the interior is exactly conservative (residual 1e-13 mL/s per
# segment) and 100% of the 3.563% leak was the gap between each end node's flow and the
# adjacent face flux -- the end half-cells obey no continuity. Refining (taper_step 0.05 /
# 0.025, dx 1 mm) did not converge it to zero (+3.56 -> -1.01 -> -2.70%). With it, app
# settings (solve_native.py --flow-from-calibre; char_source + conservative_smooth on):
#   _v_combined_binary   3.563% -> 3.9e-13%   segment leaks +0.369/-0.168 -> +3e-13/-3e-13
#                        mL/s; FFR min 0.7837 -> 0.7823, 1/45 <= 0.80 both; ringing
#                        0.0041 -> 0.0241 mmHg
#   _v_svCoronaryNormal  -0.030% -> -8.8e-13%  (the -0.03% was cancellation: +0.100/-0.104
#                        -> +3e-13/-4e-13 mL/s); FFR min 0.8339 -> 0.8334, 0/16 both
# The 3D-cohort check (tools/validate_3d.py --all) has NOT been done with it yet.
MEASURED_GEOMETRY = dict(pde_smooth_len=2e-3, taper_step=0.1, friction_zeta=9.0,
                         char_source=True, conservative_smooth=True,
                         end_flux_correction=True)

# Outlet model of the app (solve_native.py / solve_extracted.py --outlet). 'coronary'
# (intramyocardial pressure on the distal compliance) against 'rcr', predict mode with
# calibre flow on the 14-patient VMR cohort: FFR unchanged (median |e| 0.059 -> 0.059
# hyperemia, 0.032 -> 0.032 rest), outlet-flow WAVEFORM error lower in all 27 runs
# (e.g. rest nrmse 0.90 -> 0.40 on 0068). Params.outlet_model stays 'rcr' so the
# synthetic baselines are unchanged.
APP_OUTLET_MODEL = "coronary"


def patient_params(hr=None, bp=None):
    """Params overrides for a patient's heart rate (bpm) and cuff pressure 'SYS/DIA'.

    The synthetic aortic waveform is rescaled to them (period = 60/HR); LV systolic
    pressure, which drives the coronary outlet's intramyocardial pressure, is set to the
    cuff systolic (equal without aortic-valve disease). Without these the app solves
    every patient at 120/80 and 67 bpm."""
    out = {}
    if hr:
        out["period"] = 60.0 / float(hr)
    if bp:
        s, d = (float(x) for x in str(bp).replace(" ", "").split("/"))
        if not 40 <= d < s <= 260:
            raise ValueError(f"blood pressure {bp!r} is not SYS/DIA in mmHg")
        out.update(p_sys_mmhg=s, p_dia_mmhg=d, p_lv_sys_mmhg=s)
    return out

