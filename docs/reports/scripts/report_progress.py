"""Project progress report for the supervisor: all work from the start to 2026-12-13."""
import os
import sys

from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, KeepTogether

from replib import (P, PageBreak, Spacer, W, bullets, build, caption, cm, fig_image, np, plt,
                    table)

OUT = sys.argv[1]
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))


def png(path, width=W):
    iw, ih = ImageReader(path).getSize()
    return Image(path, width=width, height=width * ih / iw)


S = []
# ====================================================================== title page
S += [Spacer(1, 3.2 * cm),
      P("Coronary 1D FFR Solver", "title"),
      P("Progress report — all work to date", "title"),
      Spacer(1, 0.4 * cm),
      P("Non-invasive Fractional Flow Reserve from coronary anatomy: a 1D blood-flow solver, "
        "a pipeline from CT surface meshes to solver input, validation against 3D CFD and "
        "invasive FFR, and desktop applications", "sub"),
      Spacer(1, 1.0 * cm),
      table([["Project", "coronary1d (Python) + coronary1d_rs (Rust native core)"],
             ["Period covered", "3 December – 13 December 2026"],
             ["Contributors", "Youssef Mohamed Ahmed; Jana (GitHub: janajino2004-dot)"],
             ["Repository", "github.com/Yousef-Moh-Ahmed/Coronary-1D-Solver, branch "
                            "validation-and-benchmark"],
             ["Report date", "13 December 2026"]],
            col_w=[3.5 * cm, 12.5 * cm], header_rows=0, zebra=False, font=9.5),
      Spacer(1, 1.2 * cm),
      P("<b>Research code.</b> No output of this software is a clinical result.", "small"),
      PageBreak()]

# ====================================================================== contents
S += [P("Contents", "h1")]
S += bullets([
    "1. Executive summary",
    "2. What the project is and how it works",
    "3. Timeline of the work",
    "4. Work done, area by area: solver core · physics and boundary conditions · geometry "
    "pipeline · performance · validation · applications · robustness · analysis tools",
    "5. Results: how accurate is it today",
    "6. Decisions taken, and options tested and rejected",
    "7. Open problems and next steps",
    "Appendix A — every commit · Appendix B — test suite · Appendix C — reports and data",
])
S += [PageBreak()]

# ====================================================================== 1 summary
S += [P("1. Executive summary", "h1"), P(
    "The goal is to compute FFR — the pressure ratio across a coronary narrowing that "
    "cardiologists measure with a pressure wire to decide on stenting (FFR ≤ 0.80 = "
    "significant) — from anatomy alone, quickly enough for routine use. The approach is a "
    "<b>1D reduced Navier–Stokes model</b> of the coronary tree (after Itu et al. 2016), fed "
    "by a centerline-and-radius tree extracted from a surface mesh of the patient's "
    "arteries.", "body")]
S += [P(
    "<b>Where the project stands (13 Dec 2026)</b><br/>"
    "• <b>Complete pipeline</b>: STL surface → centerline tree (own extractor) → 1D solve "
    "→ FFR along every vessel, in a desktop application.<br/>"
    "• <b>Solver verified</b> by 185 automated tests, including closed-form solutions, and "
    "<b>107× faster</b> through a native Rust core with identical results (|ΔFFR| ~1e-13).<br/>"
    "• <b>Accuracy vs 3D CFD</b> (14 patients): median error <b>0.030</b> when the 3D flows "
    "are imposed (the 1D model itself), <b>0.047–0.054</b> in the app's fully predictive "
    "mode.<br/>"
    "• <b>Accuracy vs invasive FFR</b> (Carson 2019 benchmark, 14 lesions): mean absolute "
    "error <b>0.090</b> with the new cardiac-output flow rule — better than the published "
    "3D method (0.106) — and <b>both significant lesions found</b> (previously 0 of 2).<br/>"
    "• <b>Main open problem</b>: the blood-flow estimate. It is the largest error source "
    "and causes over-calling of borderline lesions (6 of 12 false positives).", "box")]

fig, ax = plt.subplots(1, 2, figsize=(13, 3.9))
labs = ["First real case\n(0069, 2 vessels,\nBCs matched, 3 Dec)", "3D flows imposed,\nbefore numerics\nfixes (0171)",
        "3D flows imposed,\nafter fixes\n(cohort median)", "Predictive,\nvessel-size flow", "Predictive,\ncardiac-output flow"]
vals = [0.0513, 0.125, 0.030, 0.054, 0.047]
cols = ["#bbb", "#bbb", "#2e7d32", "C0", "C3"]
ax[0].bar(range(len(vals)), vals, color=cols)
for i, v in enumerate(vals):
    ax[0].text(i, v + 0.003, f"{v:.3f}", ha="center", fontsize=8)
ax[0].set_xticks(range(len(vals)), labs, fontsize=7)
ax[0].set(ylabel="mean |FFR error| vs 3D CFD", title="Agreement with 3D CFD")
names = ["vessel size\n(before)", "cardiac output\n(new)", "M1 (1D)", "M2 (3D)", "M3 (1D)", "M4 (1D)"]
mad = [0.100, 0.090, 0.065, 0.106, 0.098, 0.290]
pos = ["0/2", "2/2", "1/2", "1/2", "0/2", "2/2"]
neg = ["12/12", "6/12", "9/12", "7/12", "8/12", "1/12"]
ax[1].bar(range(6), mad, color=["C0", "C3"] + ["#999"] * 4)
for i in range(6):
    ax[1].text(i, mad[i] + 0.006, f"{mad[i]:.3f}\nlesions {pos[i]}\nhealthy {neg[i]}",
               ha="center", fontsize=7)
ax[1].set_xticks(range(6), names, fontsize=7.5)
ax[1].set(ylim=(0, 0.37), ylabel="mean |FFR error| vs invasive",
          title="Against invasive FFR (14 sites): ours vs published methods")
fig.tight_layout()
S += [fig_image(fig), caption(
    "Left: error against 3D CFD at successive stages (first case was one patient, two "
    "vessels; later values are medians over the cohort). Right: the invasive benchmark; "
    "M1–M4 are the four methods published with the benchmark (Carson et al. 2019).")]
S += [PageBreak()]

# ====================================================================== 2 overview
S += [P("2. What the project is and how it works", "h1")]
S += [P("2.1 The pipeline", "h2")]
rows = [["stage", "what it does", "main code"],
        ["1. Surface mesh", "Patient's coronary lumen as an STL (from CT segmentation or "
                            "the Vascular Model Repository)", "input"],
        ["2. Extraction", "Centerlines (Voronoi medial axis + Eikonal shortest paths), "
                          "true perpendicular cross-section radii, branch topology, "
                          "anatomical names (LM/LAD/LCx/RCA...), lesion detection",
         "stlprep/, tools/preprocess_stl.py"],
        ["3. Boundary conditions", "Inlet aortic pressure (generic from HR/BP, or a measured "
                                   "CSV); 5-element coronary outlets from a flow rule or a "
                                   "patient-specific case file", "windkessel.py, case_bc.py, "
                                                               "outlet_rules.py"],
        ["4. 1D solve", "Reduced Navier–Stokes (area, flow) on every vessel, MacCormack "
                        "scheme, implicit junctions and lumped stenosis elements; rest and "
                        "hyperemia", "coronary1d/solver.py; coronary1d_rs (Rust)"],
        ["5. FFR", "Cycle-mean pressure / aortic pressure along every centerline; virtual "
                   "pull-back curves, waveforms", "ffr.py"],
        ["6. Applications", "Tk viewer (stl_viewer.py) and the new Qt desktop app "
                            "(gui_app): import, convert, solve, results, case save, PDF report",
         "stl_viewer.py, gui_app/"]]
S += [table(rows, col_w=[2.8 * cm, 9.2 * cm, 4.5 * cm])]
S += [P("2.2 Why a 1D model", "h2"), P(
    "A 3D CFD simulation of a coronary tree takes hours on a cluster; the 1D model solves the "
    "same tree in seconds to minutes on a laptop (≈1 s to 1 min with the native core) while "
    "keeping the pulsatile physics. The price is that 3D effects (flow separation behind a "
    "lesion, curvature) must be represented by calibrated loss terms — which is why "
    "validation against 3D and against invasive FFR is the core of the work.", "body")]
if True:
    S += [png(f"{ROOT}/docs/figures/_viewer_ffr.png", width=W * 0.62),
          caption("The viewer: extracted centerline over the lumen, coloured by FFR "
                  "(green 1.00 → amber 0.80 → red ≤ 0.70).")]
S += [PageBreak()]

# ====================================================================== 3 timeline
S += [P("3. Timeline of the work", "h1")]
rows = [["date", "who", "milestone"],
        ["3 Dec", "Youssef", "Solver audit and plan; tests ported to pytest with analytic checks; "
                             "FFR baseline frozen; first STL → tree extractor (voxel) with round-"
                             "trip test (max |ΔFFR| 0.040); coronary outlet with intramyocardial "
                             "pressure; uncertainty quantification (PCE); lesion-shape study; "
                             "profiling (JAX rejected); first real-anatomy result (VMR 0069)"],
        ["4 Dec", "Youssef", "Healthy reference mesh (svCoronaryNormal) studied: radius "
                             "‘wobble’ shown to be real geometry, not a measurement error"],
        ["5 Dec", "Youssef", "Native Rust time loop (107×), coronary outlet ported; mass-"
                             "conservation defect found; first waveform comparison with 3D CFD"],
        ["6 Dec", "Youssef", "<b>Commit d91e32a</b>: handoff snapshot — solver, pipeline, Rust core; "
                             "extraction 6× faster (1122 s → 184 s, identical output)"],
        ["7–8 Dec", "Youssef", "Second extractor (stlprep: Voronoi + Eikonal, any capped/open STL, "
                             "anatomical naming); MEASURED_GEOMETRY numerics (error vs 3D "
                             "0.125 → 0.044); 14-patient 3D cohort and invasive benchmark harnesses"],
        ["8 Dec", "Youssef", "<b>Commit 4767b5f</b>: validation against 3D CFD and invasive FFR; app "
                             "boundary conditions; extractor fixes"],
        ["10 Dec", "Jana", "Cardiac-cycle boxes; <b>end-flux correction</b> (segment mass leak → ~0); "
                           "extraction 2.7× faster (parallel slicing); waveform CSV export; "
                           "custom inlet pressure from CSV"],
        ["11 Dec", "Jana", "Patient-specific <b>case BC files</b>; stale-result safety fix; ANSYS/Kim "
                           "2010 outlet rule; <b>new Qt desktop app</b> (Phases 1–6: import, "
                           "convert, solve, results, save/reopen, PDF report)"],
        ["11 Dec", "Youssef", "Review and merge of Jana's first commits (0f8cac8); Blanco 2018 paper "
                              "review"],
        ["11–13 Dec", "Youssef", "<b>Cardiac-output flow rule</b> (finds both benchmark lesions); "
                                 "three validation reports (Tests 1–3); merge of Jana's GUI "
                                 "work with a conflict fix; GUI fixes for macOS"]]
S += [table(rows, col_w=[1.6 * cm, 1.6 * cm, 13.3 * cm])]
S += [PageBreak()]

# ====================================================================== 4 work by area
S += [P("4. Work done, area by area", "h1")]

S += [P("4.1 Solver core and verification", "h2")]
S += bullets([
    "<b>Audit of the inherited solver</b> (3 Dec). The conservation form and the "
    "well-balanced taper source term were re-derived by hand and match the code term for "
    "term; the tube law (Olufsen) differs from Itu's by 0.14 mmHg at physiological strain; "
    "the lesion model (Young–Tsai, Kt = 1.52) is identical to svZeroDSolver's. Numerics vary "
    "FFR by only ±0.008 across all settings.",
    "<b>Tests against algebra, not snapshots</b>: steady Poiseuille + RCR outlet, mass "
    "conservation, steady stenosis vs the analytic Young–Tsai root, FFR monotonic in "
    "severity, coronary flow reserve, Murray split, grid convergence, tree-schema "
    "validation, and the junction Jacobian checked against finite differences.",
    "<b>Frozen FFR baseline</b> (tests/baseline_ffr.json) so any later shift can be "
    "attributed — necessary because the whole solver moves FFR by only ~0.008 across "
    "numerical settings.",
    "<b>Measured-geometry numerics</b> (MEASURED_GEOMETRY preset, 7 Dec), found by "
    "comparing with 3D pressure and flow: Gaussian smoothing of the radius for the PDE "
    "(lesions stay lumped), refinement of steep tapers (a narrowing analytic vessel showed "
    "pressure rising 23 mmHg), wall friction ζ = 9, and source terms integrated along the "
    "characteristics at segment ends. Error vs 3D with 3D flows imposed: <b>0171 0.125 → "
    "0.044, 0069 0.088 → 0.017</b>; mass imbalance 14–42% → 2.5–5.7%.",
    "<b>End-flux correction</b> (Jana, 10 Dec): the remaining leak was traced to segment-end "
    "half-cells; corrected in Python and Rust (parity < 5e-14). Imbalance 3.56% → 4e-13%; "
    "cohort error 0.0386 → 0.0354.",
])

S += [P("4.2 Physics and boundary conditions", "h2")]
S += bullets([
    "<b>Coronary (5-element) outlet with intramyocardial pressure</b> (3 Dec): Ra–Ca–Ram–"
    "Cim(Pim)–Rv, the model SimVascular uses. Peak coronary flow moved from systole (−22 ms) "
    "to diastole (+216 ms) as in real coronaries; Pim anchored to patient data (mean 32.96 vs "
    "33.17 mmHg measured). Made the app default after it improved outlet-flow waveforms in "
    "27/27 runs with FFR unchanged.",
    "<b>Flow rules</b> — how much blood each outlet receives, the dominant error source:<br/>"
    "– per-terminal 0.55 mL/s (original): 2.3–3.6× the 3D flow; made one case diverge;<br/>"
    "– <b>vessel size</b> (van der Giessen 2011, Q = 1.43·d<sup>2.55</sup>): became the "
    "default; median 0.70× the 3D flow;<br/>"
    "– <b>cardiac output</b> (Blanco et al. 2018, this session): 4.5% of cardiac output, "
    "hyperemia = 2.6× rest, dominance share for a lone tree; 0.95× the 3D flow with a "
    "tighter spread; available in the viewer and command line.",
    "<b>Patient-specific inputs</b> (Jana): measured inlet pressure from CSV; complete case "
    "boundary-condition files (per-outlet values, tabulated Pim curves, automatic outlet "
    "pairing); shown to reduce exactly to SimVascular's coronary BC (0074: outlet flow "
    "within 0.2% of SimVascular's periodic solution).",
    "<b>ANSYS / Kim 2010 outlet rule</b> (Jana): an alternative textbook rule, territory "
    "split by branch names; reproduces the ANSYS reference panel to 4e-5.",
    "<b>Rest state</b>, adjustable hyperemia factor and blood properties (Jana).",
])

S += [P("4.3 Geometry pipeline (STL → tree)", "h2")]
S += bullets([
    "<b>First extractor</b> (voxel skeleton, 3 Dec), validated by round trip: synthesise a "
    "mesh from a known tree, extract, solve, compare FFR — max |ΔFFR| 0.040. Key measured "
    "choice: radius from <b>perpendicular slice area</b>, not the inscribed sphere (eccentric "
    "lesion throat error +4.5% vs −33.9%).",
    "<b>Second extractor, stlprep</b> (7–8 Dec, now the app's only one): Voronoi medial axis "
    "and Eikonal paths — the VMTK algorithm re-implemented on scipy because VMTK has no "
    "build for this Python. Opens capped meshes automatically, names branches "
    "(LM/LAD/LCx/RCA, diagonals, marginals) in RAS or LPS frames and refuses to guess in an "
    "unoriented one. Round trip from a capped STL: <b>max |ΔFFR| 0.0225</b>.",
    "<b>Real-anatomy fixes</b>, each from a failing case: aneurysms kept as lumen, not "
    "‘lesion’ (Kawasaki disease); aortic-root bulbs cut at the ostium (CT benchmark); local "
    "healthy reference; curved caps; lumen orientation from wall edges (a case built its "
    "axis outside the vessel); memory-safe inscribed-sphere queries (MemoryError on 0074).",
    "<b>Speed</b>: 1121.9 s → 184.2 s on the 520k-face healthy mesh with identical output "
    "(local sectioning, Euclidean distance transforms); then parallel slicing and sub-mesh "
    "reuse by Jana: 93.5 s → 31.2 s, bit-identical.",
    "<b>Healthy-mesh study</b>: the healthy reference mesh reads FFR down to 0.81 with 22 "
    "detected narrowings. Shown by an independent measurement to be real ±25% radius "
    "variation in that mesh, and mostly a flow effect: with vessel-size flow it reads "
    "0/16 vessels ≤ 0.80.",
])

S += [P("4.4 Performance", "h2")]
S += bullets([
    "<b>Profiling first</b>: 88% of the time was scalar junction Newton solves, 5% the "
    "vectorised interior — so a JAX/GPU port (which speeds up array work) was rejected.",
    "<b>Native Rust time loop</b>: all 17 committed trees 1752.8 s → 16.4 s (<b>107×</b>), "
    "worst |ΔFFR| 1.1e-13 — the same algorithm compiled, not an approximation. The healthy "
    "mesh: 967 s → 6.2 s. Both outlet types ported.",
])
fig, ax = plt.subplots(1, 2, figsize=(12, 2.9))
for a, (title, b, c, unit) in zip(ax, [("Solver, all 17 trees", 1752.8, 16.4, "s"),
                                       ("Extraction, healthy mesh (520k faces)", 1121.9, 184.2, "s")]):
    a.barh(["before", "after"], [b, c], color=["#bbb", "#2e7d32"])
    a.set_xscale("log")
    for y, v in enumerate([b, c]):
        a.text(v * 1.08, y, f"{v:g} {unit}", va="center", fontsize=8)
    a.set(title=f"{title}: {b / c:.0f}× faster", xlim=(5, 8000))
fig.tight_layout()
S += [fig_image(fig, width=W * 0.95), caption(
    "Speed-ups with identical results (log scale). Extraction was further reduced by "
    "parallel slicing (separately measured 93.5 s → 31.2 s).")]
S += [PageBreak()]

S += [P("4.5 Validation", "h2"), P(
    "Two independent references were built into reproducible tools, so every change can be "
    "judged on both:", "body")]
S += bullets([
    "<b>Against 3D CFD</b> (tools/validate_3d.py): 14 patients from the Vascular Model "
    "Repository with published 3D fluid–structure simulations (rest and hyperemia). Modes: "
    "<i>matched</i> (3D inlet and flows imposed: tests geometry + 1D physics), "
    "<i>matched_bc</i> (+ measured Pim), <i>predict</i> (what the app does for a new "
    "patient). It integrates 3D velocity over every outlet, samples 3D wall pressure along "
    "each centerline and compares waveforms.",
    "<b>Against invasive FFR</b> (tools/benchmark_ffr.py): the public benchmark of Carson et "
    "al. 2019 — 10 patients, 14 lesions measured with a pressure wire, plus four published "
    "methods' results on the same sites — run through the app's own path.",
    "<b>Three detailed test reports</b> (this session, docs/reports): Test 1 — VMR cases "
    "with boundary-condition files (finding: the shipped files are not the published "
    "hyperemic runs' BCs — three of four are closest to rest; with matched flows the error "
    "is 0.018–0.042); Test 2 — 10 VMR cases "
    "with the 3D inlet and the two flow rules; Test 3 — the invasive benchmark with full "
    "statistics (bias, limits of agreement, sensitivity/specificity with confidence "
    "intervals, AUC).",
])

S += [P("4.6 Applications", "h2")]
S += bullets([
    "<b>stl_viewer.py</b> (Tk): drag-and-drop STL, extract, solve, 3D FFR colouring per "
    "point, tree panel, waveform view, HR/BP, inlet CSV, case BC import, flow-rule choice "
    "(vessel size / cardiac output / per terminal), CSV export. Guards: refuses implausible "
    "units, cached results checked against the tree, unknown vessels drawn grey (never "
    "green).",
    "<b>gui_app</b> (Qt, Jana, 11 Dec): step tabs Import → Convert → Solve → Results; "
    "computed or case-file BCs with outlet preview; live progress; FFR-coloured tree, FFR "
    "table, waveforms of every beat; case folders with save/reopen; PDF report.",
    "<b>macOS fixes this session</b>: the 3D view redrew itself ~2000×/s so the window never "
    "appeared (fixed: 4 redraws in 5 s); STL loading crashed with a stack overflow in the "
    "worker thread (fixed: 16 MB thread stack); the Python environment moved out of iCloud, "
    "which kept hiding Qt's files.",
])

S += [P("4.7 Robustness and safety", "h2")]
S += bullets([
    "A converged run is not automatically a result: runs with pressure ratio < 0 or > 1.10, "
    "or gross mass imbalance, are marked invalid and refused by the viewer (found when a "
    "case ‘converged’ to FFR −5.1 to +4.7).",
    "Concurrent solves overwrote each other's files → private temporary folders.",
    "A refused solve left the previous result on screen and exportable → fixed; every result "
    "records the inlet actually used (Jana).",
    "Incompatible option combinations refused with clear messages (two flow rules; "
    "cardiac-output rule with the Kim rule).",
    "Every extracted tree carries its extraction command — introduced after an early result "
    "(0.0513) could not be reproduced because its flags were not recorded.",
])

S += [P("4.8 Analysis tools", "h2")]
S += bullets([
    "<b>Uncertainty quantification</b>: polynomial chaos written in numpy (verified on four "
    "analytic cases). Throat radius explains 47% of FFR variance on a test lesion.",
    "<b>Lesion-shape study</b>: lesion length moves FFR by up to 0.124 — more than the whole "
    "plausible range of the loss constant Kt (0.072). Kt left uncalibrated: no data to fit "
    "it against.",
    "Diagnostics for waveform shape, lesion loss split, Jacobian, profiling, mass balance, "
    "radius cross-check.",
])
S += [PageBreak()]

# ====================================================================== 5 results
S += [P("5. Results: how accurate is it today", "h1")]
S += [P("5.1 Against 3D CFD — 14 patients", "h2")]
rows = [["mode (hyperemia, the FFR state)", "median |error|", "mean |error|",
         "vessels on correct side of 0.80"],
        ["3D flows imposed (tests the 1D model itself)", "0.030", "0.039", "219/252"],
        ["predictive, vessel-size flow (app default)", "0.054", "0.057", "204/252"],
        ["predictive, cardiac-output flow (new)", "0.047", "0.051", "211/252"],
        ["predictive, per-terminal flow (original)", "0.150", "–", "2 runs invalid"]]
S += [table(rows, col_w=[7.5 * cm, 2.6 * cm, 2.4 * cm, 4.0 * cm], highlight={3: "#fbe9e7"}),
      caption("Same 12 patients in the first three rows (two excluded where some variant "
              "was invalid); per-terminal row from the earlier 14-patient run. Error = 1D − 3D "
              "distal pressure ratio per vessel.")]
S += [P("5.2 Against invasive FFR — 14 lesions", "h2")]
rows = [["method", "bias", "MAD", "significant found", "healthy right", "correlation r"],
        ["ours, vessel-size flow", "+0.100", "0.100", "0/2", "12/12", "−0.13"],
        ["ours, cardiac-output flow", "−0.067", "0.090", "2/2", "6/12", "0.69"],
        ["M1 (published 1D)", "+0.018", "0.065", "1/2", "9/12", "0.35"],
        ["M2 (published 3D)", "+0.013", "0.106", "1/2", "7/12", "0.38"],
        ["M3 (published 1D)", "−0.002", "0.098", "0/2", "8/12", "0.11"],
        ["M4 (published 1D)", "−0.290", "0.290", "2/2", "1/12", "0.19"]]
S += [table(rows, col_w=[4.5 * cm, 1.8 * cm, 1.6 * cm, 2.9 * cm, 2.6 * cm, 2.4 * cm],
            highlight={2: "#fbe9e7"}),
      caption("With only 2 significant lesions every sensitivity has a very wide confidence "
              "interval (see Test 3 report). The benchmark is used to test, not to tune.")]
S += [P("5.3 What the numbers say", "h2")]
S += bullets([
    "When the 1D model is given the correct flow, it reproduces 3D to ~0.03 — comparable "
    "to published 1D-vs-3D studies. The model itself is sound.",
    "In predictive use the error comes mostly from the flow estimate. Better flow "
    "(cardiac output) found both invasive lesions and has the best ranking of all six "
    "methods (r 0.69), but reads ~0.07 low, so borderline healthy sites (0.81–0.84) are "
    "called significant.",
    "The patients are limited: the 3D cohort is Kawasaki disease (aneurysms, often children) "
    "and the invasive benchmark has only 14 sites. More data with real stenoses is needed "
    "before any calibration.",
])
S += [PageBreak()]

# ====================================================================== 6 decisions
S += [P("6. Decisions taken, and options tested and rejected", "h1"), P(
    "Every change was measured on the 3D cohort, the healthy mesh and (later) the invasive "
    "benchmark before being kept. Rejected options are recorded so they are not retried.",
    "body")]
rows = [["question", "decision", "evidence"],
        ["Radius measurement", "perpendicular slice area", "eccentric lesion: +4.5% vs −33.9% "
                                                         "for inscribed sphere"],
        ["Outlet model in the app", "5-element coronary", "FFR unchanged, flow waveforms "
                                                          "better in 27/27 runs"],
        ["Global flow scale for vessel-size rule", "rejected (1.0)", "per-patient need "
                                                                     "0.55–2.34×; made the "
                                                                     "cohort worse; 6/16 false "
                                                                     "lesions on healthy mesh"],
        ["Wall friction ζ", "kept at 9", "ζ 2 wins the benchmark only by cancelling errors: "
                                         "doubles the error with 3D flows (0.030 → 0.070)"],
        ["Lesion threshold sten_min_dr", "kept at 0.10", "0.15 / 0.20 no better; one case "
                                                         "invalid; benchmark bias unchanged"],
        ["Keep aneurysm lumen in the PDE", "off", "helps one case (0.192 → 0.070), costs "
                                                  "another (0.017 → 0.032)"],
        ["Cardiac output from heart rate", "rejected; fixed 5 L/min", "worse spread on the "
                                                                      "cohort (0.49 vs 0.32)"],
        ["Cardiac-output rule as default", "not yet", "over-reads borderline negatives; "
                                                      "open item 1"],
        ["JAX / GPU port", "rejected", "would accelerate 5% of the runtime"],
        ["Decimating before distance transform", "reverted", "changed the output (lost a "
                                                             "branch)"],
        ["‘--no-refine’ as default", "reverted", "one case FFR 0.343 → 0.469"]]
S += [table(rows, col_w=[4.6 * cm, 3.6 * cm, 8.3 * cm])]
S += [PageBreak()]

# ====================================================================== 7 open
S += [P("7. Open problems and next steps", "h1")]
rows = [["#", "item", "why it matters"],
        ["1", "Over-reading of borderline lesions at realistic flow (cardiac-output rule)",
         "6/12 false positives on the benchmark. Candidates: lower flow reserve in diseased "
         "patients; friction on long thin CT vessels. Judge on the 3D cohort first."],
        ["2", "Choose the app's default flow rule (vessel size vs cardiac output vs Kim)",
         "The three rules give different flow and therefore different FFR on the same "
         "patient; one must be chosen or all clearly labelled."],
        ["3", "Geometry-based validity check",
         "The mass-balance check can no longer fire after the end-flux fix; a broken geometry "
         "(benchmark P4) now gives FFR 0.995 vs invasive 0.82 without warning."],
        ["4", "More validation data with real stenoses",
         "Current 3D cohort is Kawasaki disease; the invasive benchmark has 2 positive "
         "lesions. Needed before calibrating the lesion constant."],
        ["5", "Tests for Jana's first features and a reproducible SimVascular case",
         "Case BC, inlet CSV and parallel slicing have no dedicated tests yet."],
        ["6", "Add the cardiac-output rule to the new desktop app",
         "Currently only in the Tk viewer and command line."],
        ["7", "Commit and share this session's macOS GUI fixes with Jana",
         "Both bugs likely affect every Mac."]]
S += [table(rows, col_w=[0.7 * cm, 6.3 * cm, 9.5 * cm])]

# ====================================================================== appendices
S += [PageBreak(), P("Appendix A — every commit", "h1")]
rows = [["commit", "date", "author", "change", "size"],
        ["d91e32a", "06 Dec", "Youssef", "Python solver, STL pipeline, native Rust core (handoff snapshot)", "146 files"],
        ["4767b5f", "08 Dec", "Youssef", "Validate against 3D CFD and invasive FFR; app BCs; extractor fixes", "49 files"],
        ["b19e1ca", "10 Dec", "Jana", "Min/max cardiac-cycle boxes in the viewer", "3 files"],
        ["306913a", "10 Dec", "Jana", "Fix mass leak at segment ends (end-flux correction)", "7 files"],
        ["8bb19aa", "10 Dec", "Jana", "STL extraction ~2.7× faster, output unchanged", "4 files"],
        ["a8fd6a1", "10 Dec", "Jana", "Waveform CSV export", "2 files"],
        ["0c262f8", "10 Dec", "Jana", "Custom inlet pressure from CSV", "6 files"],
        ["efdedca", "11 Dec", "Jana", "Case boundary conditions from JSON", "9 files"],
        ["4b542c9", "11 Dec", "Jana", "Never show a stale result; record the inlet used", "4 files"],
        ["0f8cac8", "11 Dec", "Youssef", "Review of the merged Jana commits and follow-ups", "PLAN"],
        ["a9c225e", "11 Dec", "Jana", "ANSYS/Kim 2010 outlet rule, case-BC export, rest state, progress", "9 files"],
        ["e524e11", "11 Dec", "Jana", "Desktop GUI skeleton (gui_app)", "12 files"],
        ["c2b0d2b", "11 Dec", "Jana", "GUI Phase 3: Import and Convert tabs", "9 files"],
        ["0c706bb", "11 Dec", "Jana", "GUI Phase 4: Solve tab", "11 files"],
        ["003dec4", "11 Dec", "Jana", "GUI Phase 5: Results tab", "8 files"],
        ["bde92e9", "11 Dec", "Jana", "GUI Phase 6: save/reopen cases, PDF report", "12 files"],
        ["b95e418", "13 Dec", "Youssef", "Cardiac-output flow rule; three validation reports", "11 files"],
        ["7872e30", "13 Dec", "Youssef", "Merge Jana's GUI work into validation-and-benchmark", "merge"],
        ["0f6f268", "13 Dec", "Youssef", "Post-merge fix: refuse conflicting flow rules; GUI dependencies", "4 files"],
        ["(pending)", "13 Dec", "Youssef", "macOS GUI fixes (3D-view redraw loop, worker-thread stack)", "3 files"]]
S += [table(rows, col_w=[1.7 * cm, 1.4 * cm, 1.7 * cm, 10.0 * cm, 1.7 * cm])]
S += [P("The last row is not yet committed. Commits from 7872e30 on are local and not yet "
        "pushed to GitHub. Development used Claude Code (an AI coding assistant); Youssef's "
        "commits carry a Co-Authored-By line for it.", "small")]

S += [P("Appendix B — test suite (13 Dec 2026)", "h1")]
rows = [["set", "result", "covers"],
        ["fast suite (not slow, not baseline)", "185 passed, 2 skipped*",
         "analytic solutions, Jacobian, schema, extractor, 3D harness, flow and outlet "
         "rules, solver outputs"],
        ["FFR baseline regression", "15 passed", "per-tree FFR and numerical ringing vs the "
                                                 "frozen baseline"],
        ["desktop GUI and outlet rules", "64 passed", "GUI tabs, case save/open, results, "
                                                      "Kim rule, output options"],
        ["after-merge regression", "identical", "benchmark P3, P7, P10 re-solved: |ΔFFR| = 0"]]
S += [table(rows, col_w=[5.0 * cm, 3.4 * cm, 8.1 * cm]),
      P("* skipped only for packages not installed at the time (PySide6, pypdf); the GUI "
        "tests were then run and passed.", "small")]

S += [P("Appendix C — reports and data", "h1")]
S += bullets([
    "docs/reports/Test1_VMR_with_BC.pdf — VMR cases with boundary-condition files.",
    "docs/reports/Test2_VMR_without_BC.pdf — VMR cases, 3D inlet + flow rules.",
    "docs/reports/Test3_Carson_invasive_FFR.pdf — invasive-FFR benchmark, full statistics.",
    "coronary1d/PLAN.md — the running plan with every measurement; coronary1d/"
    "TECHNICAL_REPORT.md; DATA.md — provenance of every data file.",
    "Data: Vascular Model Repository (3D CFD cohort, licence shipped); Carson et al. 2019 "
    "benchmark (kept local, no licence stated); SimVascular healthy coronary mesh.",
    "Key references: Itu et al. 2016 (J Appl Physiol 121:42); Blanco et al. 2018 (Sci Rep "
    "8:17275); Carson et al. 2019 (Int J Numer Meth Biomed Eng); van der Giessen et al. "
    "2011; Kim et al. 2010.",
])
build(OUT, S, "Coronary 1D FFR Solver — progress report")
print("wrote", OUT)
