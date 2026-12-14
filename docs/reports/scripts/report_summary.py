"""Plain-language progress report (a readable summary of Project_Progress_Report.pdf)."""
import sys

from replib import ST, P, Spacer, W, bullets, build, cm, table

ST["body"].spaceAfter = 3.5
OUT = sys.argv[1]
B = lambda t, s: f"<b>{t}:</b> {s}"
why = lambda s: f"<i>Why it matters:</i> {s}"

S = [
    P("Coronary 1D FFR Solver: Progress Report", "title"),
    P("Summary for review, 14 December 2026", "sub"),
    Spacer(1, 10),

    # ------------------------------------------------------------------ 1
    P("Executive Summary", "h1"),
    P("The goal of the project is to estimate <b>FFR</b> (Fractional Flow Reserve) without "
      "a catheter. FFR is the pressure after a narrowing divided by the pressure before it, "
      "measured during maximum blood flow; doctors treat a narrowing when FFR is 0.80 or "
      "lower. Today it needs a pressure wire inside the artery. Our software instead "
      "computes it from the shape of the patient's arteries, using a fast 1D blood-flow "
      "model.", "body"),
    P("The project began as a research solver that only worked on artificial (synthetic) "
      "artery trees. It is now a desktop app that takes a real patient's 3D artery mesh "
      "(STL file) and produces FFR along every vessel in seconds. It has been tested "
      "against full 3D simulations of 14 patients and against real wire measurements of "
      "14 lesions. When it is given the correct blood flow, it matches 3D simulations to "
      "within about 0.03 FFR. The main open problem is predicting how much blood flows at "
      "maximum dilation (hyperemia).", "box"),

    # ------------------------------------------------------------------ 2
    P("Key Features &amp; Changes Completed", "h1"),

    P("Core Logic (the solver)", "h2"),
    P("The solver treats each artery as a flexible tube and calculates how pressure and "
      "flow travel along it during each heartbeat. A 1D model is used because a full 3D "
      "simulation takes hours on a computer cluster, while the 1D model takes seconds on a "
      "laptop."),
    *bullets([
        B("Checked against known answers", "the inherited solver was audited line by line. "
          "Its equations were re-derived by hand, and about 185 automated tests now check it "
          "against cases with exact mathematical solutions (steady flow, mass conservation, "
          "a single narrowing). " + why("any future change that breaks the physics is "
          "caught immediately.")),
        B("Faster native solver", "the time-stepping loop, where almost all of the "
          "computing time is spent, was rewritten in Rust. Solving all 17 test trees went "
          "from 29 minutes to 16 seconds (107× faster), with identical results "
          "(difference about 1e-13). " + why("a patient case now solves in about 1 second to "
          "1 minute, fast enough for interactive use.")),
        B("Realistic coronary outlets", "each vessel end now models the small vessels in "
          "the heart muscle, including the muscle squeezing them during each beat. Peak "
          "coronary flow moved from systole to diastole (when the heart relaxes), as in "
          "real patients. " + why("flow waveforms became closer to 3D in 27 of 27 test "
          "runs.")),
        B("Tuned for real patient anatomy", "real vessels are bumpy and taper unevenly, "
          "which the original settings could not handle. Vessel size is now smoothed before "
          "solving, steep narrowings get finer calculation cells, and wall friction was "
          "raised to match 3D. " + why("error against 3D fell from 0.125 to 0.044 on one "
          "patient and from 0.088 to 0.017 on another.")),
        B("No more lost blood", "a small error in the calculation made blood slowly "
          "\"disappear\" inside vessels (inlet and outlet flow differed by up to 42%). It was "
          "first reduced to 2.5–5.7%, then removed completely by jana's end-of-segment "
          "correction."),
        B("Safety check", "a calculation can finish and still be wrong. Results with "
          "impossible values (FFR below 0 or above 1.10) are now marked invalid and refused "
          "instead of shown."),
    ]),

    P("Blood-Flow Estimates (boundary conditions)", "h2"),
    P("FFR depends strongly on how much blood flows through each vessel, but flow is not "
      "visible on a CT scan; it has to be estimated. This turned out to be the largest "
      "source of error, so several rules were built and compared:"),
    table([
        ["Rule", "How it estimates flow", "Result vs 3D flow"],
        ["Fixed flow per outlet (original)", "Same 0.55 mL/s for every vessel end",
         "2.3–3.6× too much; one case failed"],
        ["Vessel size (current default)", "Bigger vessels get more flow "
         "(van der Giessen 2011)", "About 0.70× of 3D; error vs 3D 0.054"],
        ["Cardiac output (new, optional)", "4.5% of the heart's output goes to the coronaries, "
         "×2.6 at hyperemia (Blanco 2018)", "About 0.95× of 3D, less spread; error vs 3D "
         "0.047"],
        ["Kim 2010 (jana)", "Textbook rule, split by heart territory", "Matches the ANSYS "
         "reference values"],
    ], col_w=[4.2 * cm, 6.4 * cm, W - 10.6 * cm], font=8.3),
    Spacer(1, 5),
    *bullets([
        B("Patient-specific inputs (jana)", "users can enter heart rate and blood pressure, "
          "a measured inlet pressure curve (CSV), or a complete case file (JSON) with values "
          "for every outlet. On one patient these reproduce the SimVascular 3D result to "
          "within 0.2%."),
        B("Conflict guard", "option combinations that would silently change results, such "
          "as the cardiac-output rule together with the Kim rule, are refused with a clear "
          "message."),
    ]),

    P("Input: reading the STL", "h2"),
    P("The solver needs a simple \"tree\": the centerline of every vessel, its radius along "
      "the length, its name, and where the narrowings are. The extractor builds this tree "
      "from the patient's 3D surface mesh."),
    *bullets([
        B("New extractor (stlprep)", "finds the centre of each vessel directly from the mesh "
          "surface, using the same method as the standard VMTK tool, re-written because "
          "VMTK does not install on current Python. It opens closed vessel ends by itself "
          "and names the branches (LM, LAD, LCx, RCA, diagonals, marginals). "
          + why("tested on a mesh with known true values, FFR came back within 0.0225.")),
        B("Fixes from real patient meshes", "each failing case led to a fix, for example:"),
    ]),
    *[P("&nbsp;&nbsp;&nbsp;&nbsp;– " + t, "small") for t in [
        "wrong units (mm vs cm) are detected, and the app refuses sizes that are not "
        "heart-sized",
        "the aorta is detected and skipped, instead of being traced as coronary vessels",
        "aneurysms (swollen vessels in Kawasaki disease) no longer make normal vessels look "
        "70–80% blocked",
        "CT-scan meshes use a different left/right convention; an option keeps left and "
        "right correct",
        "tiny holes in the surface no longer grow fake vessels; very large meshes no longer "
        "run out of memory",
    ]],
    *bullets([
        B("Speed", "extraction of a large mesh went from about 19 minutes to about 3 minutes "
          "with identical output, and then 2.7× faster again with jana's parallel slicing."),
        B("Reproducible", "every tree records the exact command and settings used to make "
          "it, so any result can be recreated."),
    ]),

    P("The Desktop App (gui_app, built by jana)", "h2"),
    *bullets([
        B("Step-by-step tabs", "<b>Import</b> (open an STL and choose units) → "
          "<b>Convert</b> (build the vessel tree) → <b>Solve</b> (a flow rule or a case "
          "file, with live progress) → <b>Results</b> (3D tree coloured by FFR, an FFR table "
          "and pressure/flow waveforms for every heartbeat)."),
        B("Saving and sharing", "cases are saved in their own folders and can be reopened; "
          "results export to CSV, and a PDF report is produced."),
        B("Reliability", "a refused or failed solve can no longer leave an old result on "
          "screen; two solves at the same time no longer overwrite each other's files. "
          "Problems that stopped the app opening on Mac were also fixed."),
        B("Windows package", "a 19 MB copy with one-click setup, run and fast-solver build "
          "scripts was prepared for Windows."),
    ]),

    P("Validation &amp; Documentation", "h2"),
    P("Two independent references were turned into tools that can be re-run after every "
      "change:"),
    P("<b>1. Against 3D simulations</b> (14 patients from the Vascular Model Repository, "
      "Kawasaki disease). Error is the difference in FFR per vessel:", "body"),
    table([
        ["Mode", "Median error", "Vessels on the correct side of 0.80"],
        ["3D flow given to the model (tests the 1D physics itself)", "0.030", "219 of 252"],
        ["Predicting flow from vessel size (app default)", "0.054", "204 of 252"],
        ["Predicting flow from cardiac output (new)", "0.047", "211 of 252"],
    ], col_w=[8.6 * cm, 2.6 * cm, W - 11.2 * cm], font=8.3),
    Spacer(1, 6),
    P("<b>2. Against real wire measurements</b> (Carson et al. 2019: 10 patients, 14 "
      "lesions, and the results of 4 published methods on the same lesions):", "body"),
    table([
        ["Method", "Average error", "Significant lesions found", "Healthy sites correct"],
        ["Ours, vessel-size flow", "0.100", "0 of 2", "12 of 12"],
        ["Ours, cardiac-output flow", "0.090", "2 of 2", "6 of 12"],
        ["Best published 1D method", "0.065", "1 of 2", "9 of 12"],
        ["Published 3D method", "0.106", "1 of 2", "7 of 12"],
    ], col_w=[5.4 * cm, 3.0 * cm, 4.2 * cm, W - 12.6 * cm], font=8.3),
    Spacer(1, 6),
    *bullets([
        B("Reports", "three detailed test reports (VMR with boundary files, VMR without, "
          "and the invasive benchmark), a full progress report, and a short summary of "
          "errors and fixes, all in <i>docs/reports/</i>."),
        B("Bug fixes", "about 40 problems were found and fixed along the way; the full list "
          "is in <i>Errors_and_Fixes_Summary.pdf</i>."),
    ]),

    # ------------------------------------------------------------------ 3
    P("Architecture &amp; Workflow (How It Works)", "h1"),
    table([
        ["Step", "What happens", "Main part of the code"],
        ["1. Import", "The user opens an STL mesh of the coronary arteries (from a CT "
         "segmentation) and chooses its units. The app checks the size is heart-sized.",
         "gui_app"],
        ["2. Convert", "Closed vessel ends are opened and the aorta is skipped. The centre "
         "line of each vessel is traced and its radius measured along the length. Branches "
         "are named and narrowings marked. The result is a tree file (JSON) that also "
         "records how it was made.", "stlprep, tools/preprocess_stl.py"],
        ["3. Boundary conditions", "The inlet pressure (from the aorta) and the resistance "
         "of every outlet are set, either from a flow rule or from a patient case file.",
         "coronary1d (windkessel, case_bc, outlet_rules)"],
        ["4. Solve", "The 1D blood-flow equations are stepped through heartbeats until the "
         "result repeats from beat to beat. The fast Rust solver is used when it is built; "
         "otherwise the Python solver, with the same answer.",
         "coronary1d_rs, or coronary1d/solver.py"],
        ["5. Check", "Results with impossible values are refused.", "coronary1d/ffr.py"],
        ["6. Results", "FFR (pressure along each vessel divided by the inlet pressure) is "
         "shown on the 3D tree and in a table, with pressure and flow waveforms. Results "
         "can be exported to CSV and saved with a PDF report.", "gui_app"],
    ], col_w=[3.1 * cm, W - 7.9 * cm, 4.8 * cm], font=8.3),

    # ------------------------------------------------------------------ 4
    P("Current Limitations &amp; Next Steps", "h1"),
    P("Main limitation: blood flow at maximum dilation (hyperemia)", "h2"),
    P("FFR is measured when the arteries are fully dilated with a drug, so blood flow is at "
      "its maximum. The size of that flow cannot be seen on a CT scan and differs a lot "
      "between patients. The model's FFR is very sensitive to it: more flow means a larger "
      "pressure drop across a narrowing and therefore a lower FFR."),
    *bullets([
        B("The model itself is sound", "when the correct flow is given, it matches 3D "
          "simulations to about 0.03. Almost all of the remaining error comes from the flow "
          "estimate."),
        B("Vessel-size rule: too little flow", "it gives about 70% of the 3D flow. On the "
          "real wire measurements, readings were too high by 0.100 on average, and both "
          "truly significant lesions looked healthy (0.75 read as 0.98, 0.72 as 0.93)."),
        B("Cardiac-output rule: better, but over-reads", "it finds both significant lesions "
          "and ranks lesions best of all six methods (correlation 0.69). But it reads about "
          "0.07 too low, so 6 of the 12 healthy borderline sites (true FFR 0.81–0.84) are "
          "called significant."),
        B("One correction factor does not work", "patients need anywhere from 0.55× to "
          "2.34× the estimated flow. Scaling everyone by one factor made the 3D results "
          "worse and created 6 false lesions on a healthy model, so it was rejected."),
    ]),
    P("Next steps", "h2"),
    *[P(f"{i}. {t}") for i, t in enumerate([
        "Reduce over-reading by the cardiac-output rule. Candidates: a lower flow reserve "
        "in diseased patients, and checking friction in long, thin vessels. Each change is "
        "judged on the 3D cohort first, then on the wire measurements.",
        "Choose the app's default flow rule (vessel size, cardiac output or Kim 2010), or "
        "show clearly which one produced each result.",
        "Add the cardiac-output rule to the new desktop app (it is currently in the command "
        "line and the older viewer).",
        "Collect more validation data with real narrowings: the 3D cohort is Kawasaki "
        "disease (mostly aneurysms) and the wire benchmark has only 2 significant lesions.",
    ], 1)],
]
build(OUT, S, "Coronary 1D FFR Solver: Progress Report (summary)")
