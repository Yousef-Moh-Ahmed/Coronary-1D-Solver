"""Test 1 PDF: VMR cases WITH their own boundary-condition files (0068, 0069, 0070, 0074)."""
import json
import os
import sys

from replib import (P, PageBreak, Spacer, W, bullets, build, caption, cm, f3, fig_image, np,
                    plt, scatter_ratio, table)

S = sys.argv[1]
OUT = sys.argv[2]
CASES = ["0068", "0069", "0070", "0074"]
STATES = ["HYPER", "REST"]
SN = {"HYPER": "hyperemia", "REST": "rest"}


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


B = {c: load(f"{S}/test1/{c}_H_CORO_KD.json") for c in CASES}
A = {(c, s): load(f"{S}/test1A/{c}_{s}_cmp.json") for c in CASES for s in STATES}
BC = {(c, s): load(f"{S}/bc/{c}_{s}/bc.json") for c in CASES for s in STATES}
R3 = {(c, s): load(f"{S}/bc/{c}_{s}/ref3d.json") for c in CASES for s in STATES}


def implied(c, s):
    """Mean flow each BC outlet would pass at the 3D cap pressure: p3d / (Ra+Ram+Rv)."""
    b, r = BC[(c, s)], R3[(c, s)]
    rows = []
    for o in b["outlets"]:
        q = r["ref3d"][o["cap"]]
        R = o["Ra"] + o["Ram"] + o["Rv"]
        rows.append(dict(cap=o["cap"], dist=q["cap_dist_mm"], q3=q["q3d"],
                         qi=q["p3d"] * 133.322 / R * 1e6))
    return rows


def err_stats(vs):
    e = np.array([v["r1"] - v["r3"] for v in vs])
    calls = sum((v["r1"] <= 0.8) == (v["r3"] <= 0.8) for v in vs)
    return np.abs(e).mean(), np.abs(e).max(), e.mean(), calls, len(vs)


story = []
story += [Spacer(1, 1.2 * cm),
          P("Test 1 — 1D solver against 3D CFD with each case's own boundary conditions", "title"),
          P("VMR Kawasaki-disease cases that ship a SimVascular boundary-condition file: "
            "0068, 0069, 0070, 0074", "sub"),
          P("coronary1d validation report · generated 2026-12-11", "sub"), Spacer(1, 0.6 * cm)]

# ------------------------------------------------------------------ summary
story += [P("Summary", "h1")]
story += [P(
    "<b>Goal.</b> Run the 1D solver on the four Vascular Model Repository (VMR) cases that "
    "come with their own outlet boundary-condition file (<font face='Courier'>cort.dat</font>: "
    "the 5-element coronary outlet Ra, Ram, Rv, Ca, Cim and the intramyocardial pressure "
    "Pim(t)), using the same boundary conditions and the same inlet pressure as the 3D "
    "simulation, and compare with the published 3D results.", "body")]
story += [P(
    "<b>Main finding.</b> The boundary-condition files inside the VMR projects are <b>not</b> "
    "the ones the published 3D results were computed with. Run exactly as shipped (Part A), "
    "three of them (0068, 0070, 0074) are closest to the 3D <b>rest</b> state (0068: 1D "
    "coronary flow 3.57 vs 3D 3.52 mL/s, |FFR-ratio error| 0.029) and deliver only 23-30% of "
    "the 3D <b>hyperemic</b> flow, so hyperemic pressure drops come out too small; 0069's file "
    "belongs to an older model that cannot be matched to the published geometry. To test the solver itself, Part B keeps the "
    "same inlet pressure and the same Pim curves from the file and sets the outlet resistances "
    "so that each outlet carries the 3D flow: the 1D distal pressure ratio then agrees with 3D "
    "to a mean 0.018-0.042 per case in hyperemia.", "box")]

rows = [["case", "state", "Part A: own BC file<br/>mean |e| / max |e|",
         "Part A: coronary flow<br/>1D / 3D (mL/s)",
         "Part B: same inlet + Pim,<br/>3D flows · mean |e| / max |e|", "Part B: correct side<br/>of 0.80"]]
for c in CASES:
    for s in STATES:
        a = A[(c, s)]
        b = B[c]["states"].get(s, {}).get("runs", {}).get("matched_bc") if B[c] else None
        if a:
            ea = err_stats(a["vessels"])
            ca, fa = f"{ea[0]:.3f} / {ea[1]:.3f}", f"{a['q1d_total']:.2f} / {a['q3d_cor_total']:.2f}"
        else:
            ca, fa = "not runnable (see case)", "–"
        if b:
            m = b["summary"]
            cb = f"{m['ratio_mean_abs_err']:.3f} / {m['ratio_max_abs_err']:.3f}"
            cl = m.get("calls", "–") if s == "HYPER" else "(rest)"
        else:
            cb, cl = "–", "–"
        rows.append([c, SN[s], ca, fa, cb, cl])
story += [table(rows, col_w=[1.2 * cm, 1.7 * cm, 3.6 * cm, 3.4 * cm, 4.3 * cm, 2.4 * cm]),
          caption("|e| = |1D − 3D| of the distal pressure ratio p/Pa (the FFR definition) per "
                  "vessel; 'correct side of 0.80' counts vessels where 1D and 3D agree on "
                  "FFR ≤ 0.80 vs > 0.80. Part B rest has no FFR decision (FFR is a hyperemic "
                  "index).")]

story += [P("What this means in plain words", "h2")]
story += bullets([
    "When the 1D solver is given the <b>same</b> inlet pressure and outlets that carry the "
    "<b>same</b> flow as the 3D simulation (Part B), its pressure results agree well with 3D: "
    "a typical error of 0.02-0.04 in the FFR ratio, and the same side of the 0.80 threshold in "
    "most vessels.",
    "The boundary-condition files shipped with three of these projects are closest to the "
    "patient at <b>rest</b>, not during hyperemia. Used for a hyperemic comparison, the 1D model "
    "gets about a quarter of the 3D flow and therefore too little pressure drop. This is a property of the "
    "data files, not of the solver: the same files reproduce the 3D rest flow of 0068 within 2%.",
    "0069 could not be run with its own file at all: the project contains a simpler, older "
    "model (3 coronary outlets) than the published 3D result (6 outlets), and no wall surface to "
    "rebuild it from.",
])
story += [PageBreak()]

# ------------------------------------------------------------------ method
story += [P("1. Method", "h1")]
story += [P("1.1 Data", "h2"), P(
    "Each VMR case has (i) a SimVascular project with the model, mesh and one simulation set-up "
    "(<font face='Courier'>solver.inp</font>, <font face='Courier'>cort.dat</font>, "
    "<font face='Courier'>rcrt.dat</font>), and (ii) published 3D fluid-structure (FSI) "
    "results at rest and hyperemia: wall pressure and velocity on the surface over one cardiac "
    "cycle. From the 3D results we take the inlet (aortic) pressure wave, the flow through every "
    "outlet cap, and the wall pressure sampled along each 1D centreline.")]
story += [P("1.2 The boundary-condition file", "h2"), P(
    "<font face='Courier'>cort.dat</font> stores, per coronary outlet, the transfer-function "
    "coefficients SimVascular uses (q0, q1, q2, p0, p1, p2, b0, b1) and the Pim(t) curve. They "
    "were inverted to the circuit values Ra, Ram, Rv, Ca, Cim with the SimVascular formulas "
    "(q0 = Ra+Ram+Rv, q1 = Ra·Ca(Ram+Rv) + Cim(Ra+Ram)Rv, q2 = Ca·Cim·Ra·Ram·Rv, "
    "p1 = Ram·Ca + Rv(Ca+Cim), p2 = Ca·Cim·Ram·Rv); the inversion residual was below 1e-15 for "
    "every outlet of every case, i.e. the 1D outlet is exactly SimVascular's. These values, the "
    "Pim curves and the 3D inlet pressure (resampled to 201 points per cycle) were written to the "
    "app's case-BC JSON format and passed with <font face='Courier'>--bc-json</font>.")]
story += [P("1.3 The two runs", "h2")]
story += bullets([
    "<b>Part A — the file as shipped.</b> 1D tree, inlet = 3D inlet pressure, outlets = the "
    "file's Ra, Ram, Rv, Ca, Cim and Pim, no hyperemia scaling (the app's case-BC mode). Every 1D "
    "outlet must pair with one BC cap (within max(2 mm, 3 × cap radius)); the app refuses the "
    "run otherwise. The same file is used against both 3D states, because each project holds a "
    "single set-up.",
    "<b>Part B — same inlet and Pim, 3D outlet flows.</b> Inlet = 3D inlet pressure; coronary "
    "outlets with the file's Pim(t) curve (right-sided outlets scaled by the file's own "
    "right/left ratio); outlet resistances calibrated so each 1D outlet carries the mean flow "
    "the 3D run puts through its cap (one correction pass so the <i>delivered</i> flows match). "
    "This is the fairest available test of the solver, since the BCs of the published runs are "
    "not in the data. (Shown alongside: 'matched', the same without Pim.)",
])
story += [P("1.4 What is compared", "h2")]
story += bullets([
    "<b>Distal pressure ratio</b> p/Pa at the end of every vessel (mean over the last 5% of "
    "the vessel), 1D vs 3D: this is FFR's definition. Mean and max |error|, and agreement on "
    "the 0.80 threshold.",
    "<b>Outlet flow</b>: cycle-mean flow per outlet and total coronary flow, and the flow "
    "waveform over the cycle.",
    "<b>Pressure waveforms</b> at sites along the vessels (Part B): normalised RMS error "
    "(nrmse = RMS(1D − 3D) / 3D peak-to-peak).",
])
story += [P("1.5 Solver settings", "h2"), P(
    "Native (Rust) solver, numerics <font face='Courier'>params.MEASURED_GEOMETRY</font> "
    "(wall friction ζ = 9, 2 mm PDE smoothing, taper refinement, characteristic source terms, "
    "end-flux correction), coronary 5-element outlets. Trees were extracted from the 3D-result "
    "surface itself (Part B, Part A for 0070 and 0074) or from the project's own simulation "
    "surface (Part A for 0068), with the app's extractor (stlprep).")]
story += [PageBreak()]

# ------------------------------------------------------------------ BC file vs 3D
story += [P("2. Are the projects' BC files the 3D runs' BCs?", "h1"), P(
    "Before solving anything: at the 3D cap pressure, how much flow would each file outlet pass "
    "(p<sub>3D</sub> / (Ra+Ram+Rv))? If the file were the one used for a 3D state, this "
    "'implied' flow would be close to that state's 3D cap flow. Only file outlets lying on an "
    "outlet of the published 3D surface (within 2 mm) can be compared; when few do, the "
    "published 3D model is a different version of the geometry.")]
rows = [["case", "file<br/>outlets", "on a 3D cap<br/>(within 2 mm)",
         "implied / 3D flow per outlet,<br/>rest: median (range)",
         "implied / 3D flow per outlet,<br/>hyperemia: median (range)",
         "coronary flow the file delivers<br/>in 1D (Part A) / 3D, rest · hyper",
         "closest to"]]
verdict = {"0068": "rest", "0069": "hyperemia (1 outlet only)", "0070": "rest",
           "0074": "below rest"}
for c in CASES:
    cells = []
    for s in ("REST", "HYPER"):
        im = [x for x in implied(c, s) if x["dist"] <= 2.0]
        r = [x["qi"] / x["q3"] for x in im]
        cells.append(f"{np.median(r):.2f}x ({min(r):.2f}-{max(r):.2f})" if r else "–")
    tot = []
    for s in ("REST", "HYPER"):
        a = A[(c, s)]
        tot.append(f"{a['q1d_total']:.2f} / {a['q3d_cor_total']:.2f}" if a else "–")
    im = implied(c, "HYPER")
    rows.append([c, str(len(im)), f"{sum(x['dist'] <= 2 for x in im)}", cells[0], cells[1],
                 " · ".join(tot), verdict[c]])
story += [table(rows, col_w=[1.0 * cm, 1.2 * cm, 1.7 * cm, 3.3 * cm, 3.3 * cm, 4.2 * cm,
                             2.7 * cm]),
          caption("'Implied' flow = 3D cap pressure / (Ra+Ram+Rv) of the file outlet, compared "
                  "with the 3D flow through the same cap; only file outlets lying on a 3D cap "
                  "(within 2 mm) can be compared. 1.00x would mean the file is that state's "
                  "BC. Flows in mL/s.")]
fig, ax = plt.subplots(1, 4, figsize=(14, 3.3))
for k, c in enumerate(CASES):
    for s, col in (("REST", "C0"), ("HYPER", "C3")):
        if R3[(c, s)] is None:
            continue
        im = [x for x in implied(c, s) if x["dist"] <= 2.0]
        if not im:
            continue
        ax[k].scatter([x["q3"] for x in im], [x["qi"] for x in im], color=col, s=20,
                      label=SN[s])
    hi = 2.2
    ax[k].plot([0, hi], [0, hi], "k:", lw=0.8)
    ax[k].set(xlim=(0, hi), ylim=(0, hi), title=c, xlabel="3D cap flow (mL/s)",
              ylabel="implied by BC file (mL/s)" if k == 0 else "")
    ax[k].legend(fontsize=7)
story += [fig_image(fig), caption(
    "Per outlet (only outlets within 2 mm of a 3D cap): flow implied by the file vs the 3D flow. "
    "On the dotted line the file would reproduce that 3D state. Rest (blue) lies nearest to it "
    "for 0068, 0070 and the left side of 0074; hyperemia (red) is far below, except 0069's one "
    "comparable outlet.")]
story += [PageBreak()]

# ------------------------------------------------------------------ Part A
story += [P("3. Part A — each project's BC file, run as shipped", "h1")]
rows = [["case", "state", "tree", "vessels<br/>compared", "mean |e|", "max |e|",
         "mean signed e", "coronary flow<br/>1D / 3D (mL/s)", "1D FFR range"]]
for c in CASES:
    for s in STATES:
        a = A[(c, s)]
        if not a:
            rows.append([c, SN[s], "–", "–", "–", "–", "–", "–", "not runnable"])
            continue
        m = err_stats(a["vessels"])
        src = "project surface" if "project" in a["tree"] else "3D surface"
        rows.append([c, SN[s], f"{src}, {a['n_vessels']} vessels, {a['n_outlets_1d']} outlets",
                     str(m[4]), f3(m[0]), f3(m[1]), f"{m[2]:+.3f}",
                     f"{a['q1d_total']:.2f} / {a['q3d_cor_total']:.2f}",
                     f"{a['ffr_range'][0]:.3f}-{a['ffr_range'][1]:.3f}"])
story += [table(rows, col_w=[1.1 * cm, 1.6 * cm, 4.3 * cm, 1.5 * cm, 1.3 * cm, 1.3 * cm,
                             1.6 * cm, 2.4 * cm, 2.2 * cm])]
story += [P(
    "Signed error = 1D − 3D: positive means the 1D ratio is higher (less pressure loss) than "
    "3D. In hyperemia it is positive in every case, as expected from the 3-4× too low flow; at "
    "rest, where the file's flows are close to 3D, the errors are 0.029-0.036.", "body")]

for c in CASES:
    story += [P(f"Case {c}", "h2")]
    if not A[(c, "HYPER")]:
        story += [P(
            "Not runnable. The VMR project of 0069 contains a simulation with only 3 coronary "
            "outlets (lca_br1, lca_br2, rca_br1) and only its cap surfaces — no vessel wall — so "
            "its geometry cannot be rebuilt. The published 3D result is a later model with 6 "
            "coronary outlets, 30-41 mm from the file's caps; the app's outlet pairing refuses "
            "to attach 3 BC outlets to a 6-outlet tree (it never guesses). See Part B.", "body")]
        continue
    fig, ax = plt.subplots(2, 3, figsize=(14, 8.2))
    for i, s in enumerate(STATES):
        a = A[(c, s)]
        scatter_ratio(ax[i, 0], [v["r3"] for v in a["vessels"]], [v["r1"] for v in a["vessels"]],
                      f"{SN[s]}: distal p/Pa per vessel")
        oo = sorted(a["outlets"], key=lambda o: o["cap"])
        x = np.arange(len(oo))
        ax[i, 1].bar(x - 0.2, [o["q3"] for o in oo], 0.4, label="3D", color="#555555")
        ax[i, 1].bar(x + 0.2, [o["q1"] for o in oo], 0.4, label="1D (own BC file)", color="C3")
        ax[i, 1].set_xticks(x, [o["cap"] + ("*" if o["cap3d_dist_mm"] > 2 else "") for o in oo],
                            rotation=90, fontsize=6)
        ax[i, 1].set(ylabel="mean outlet flow (mL/s)", title=f"{SN[s]}: outlet flows")
        ax[i, 1].legend(fontsize=7)
        big = max((o for o in oo if o["cap3d_dist_mm"] <= 2), key=lambda o: o["q3"], default=oo[0])
        ph = np.arange(len(big["q3w"])) / len(big["q3w"])
        ax[i, 2].plot(ph, big["q3w"], "k-", label="3D")
        ax[i, 2].plot(ph, big["q1w"], "C3--", label="1D")
        ax[i, 2].set(xlabel="phase of cycle", ylabel="flow (mL/s)",
                     title=f"{SN[s]}: flow waveform at {big['cap']}")
        ax[i, 2].legend(fontsize=7)
    fig.tight_layout()
    a = A[(c, "HYPER")]
    near = sum(o["cap3d_dist_mm"] <= 2 for o in a["outlets"])
    desc = {
        "0068": "The project's simulation files are internally labelled 0172_0001 and its surface "
                "differs from the published 3D surface (file caps 0.3-21 mm from the 3D caps; "
                "the 3D-result tree has 13 outlets against the file's 10), so the tree was "
                "extracted from the project's own simulation surface. Its rest flow matches 3D "
                "rest almost exactly.",
        "0070": "25 coronary outlets — the largest tree (48 vessels). Tree from the 3D-result "
                "surface; every 1D outlet paired with a file outlet. The file passes 2.5 mL/s, "
                "far below even the 3D rest flow (8.4 mL/s), so neither 3D state used it.",
        "0074": "9 coronary outlets; 8 of them coincide with the 3D caps to 0.04 mm (same "
                "geometry). Left-side outlets are close to 3D rest; the right coronary outlets "
                "pass only 11-15% of the 3D hyperemic flow.",
    }[c]
    hr = B[c]["clinical"] if B[c] else {}
    story += [P(f"Heart rate {hr.get('hr', '–'):g} bpm, cuff pressure "
                f"{hr.get('sys', 0):g}/{hr.get('dia', 0):g} mmHg, cycle {B[c]['period']:.3f} s. "
                + desc + f" Outlets within 2 mm of a 3D cap: {near} of {len(a['outlets'])} "
                "(outlets marked * are farther; their 3D flow is the nearest cap's).", "body"),
              fig_image(fig), caption(
                  f"{c}, Part A. Left: distal pressure ratio per vessel (green = both above "
                  "0.80, red = both at or below). Middle: mean flow per outlet. Right: flow "
                  "waveform at the largest outlet.")]
story += [PageBreak()]

# ------------------------------------------------------------------ Part B
story += [P("4. Part B — same inlet and Pim, outlets carrying the 3D flows", "h1")]
rows = [["case", "state", "run", "vessels", "mean |e|", "max |e|", "mean signed e",
         "correct side<br/>of 0.80", "pressure-wave<br/>nrmse (median)",
         "outlet-flow<br/>nrmse (median)", "max 1D ratio"]]
for c in CASES:
    for s in STATES:
        runs = B[c]["states"].get(s, {}).get("runs", {})
        for run in ("matched_bc", "matched"):
            if run not in runs:
                continue
            m = runs[run]["summary"]
            rows.append([c, SN[s], "inlet + Pim + 3D flows" if run == "matched_bc" else
                         "inlet + 3D flows (no Pim)", str(len(runs[run]["vessels"])),
                         f3(m["ratio_mean_abs_err"]), f3(m["ratio_max_abs_err"]),
                         f"{m['ratio_mean_err']:+.3f}", m.get("calls", "–"),
                         f3(m["pwave_nrmse"], 2), f3(m["qout_nrmse"], 2),
                         f3(m["max_ratio_1d"])])
story += [table(rows, col_w=[1.0 * cm, 1.5 * cm, 3.4 * cm, 1.2 * cm, 1.2 * cm, 1.2 * cm,
                             1.4 * cm, 1.6 * cm, 1.8 * cm, 1.7 * cm, 1.4 * cm])]
e_bc = [B[c]["states"]["HYPER"]["runs"]["matched_bc"]["summary"]["ratio_mean_abs_err"]
        for c in CASES]
story += [P(
    f"In hyperemia the per-case mean error is {min(e_bc):.3f}-{max(e_bc):.3f} (median "
    f"{np.median(e_bc):.3f}). Adding the measured Pim changes FFR little but improves the "
    "outlet-flow waveform clearly (median nrmse lower), because Pim is what makes coronary flow "
    "fall in systole. The remaining FFR error is geometric and 1D-physics error (see the 14-case "
    "cohort study in PLAN.md: 0.030 median with 3D flows imposed).", "body")]

for c in CASES:
    runs = {s: B[c]["states"][s]["runs"]["matched_bc"] for s in STATES if s in B[c]["states"]}
    fig, ax = plt.subplots(len(runs), 3, figsize=(14, 4.1 * len(runs)), squeeze=False)
    for i, (s, R) in enumerate(runs.items()):
        scatter_ratio(ax[i, 0], [v["r3"] for v in R["vessels"]], [v["r1"] for v in R["vessels"]],
                      f"{SN[s]}: distal p/Pa per vessel")
        pw = sorted(R["pressure_waves"], key=lambda x: x["nrmse"])
        for x, ls in ((pw[len(pw) // 2], "-"), (pw[-1], "-")):
            ph = np.arange(len(x["y3"])) / len(x["y3"])
            l, = ax[i, 1].plot(ph, x["y3"], ls, lw=1.4,
                               label=f"3D {x['vessel']} (nrmse {x['nrmse']:.2f})")
            ax[i, 1].plot(ph, x["y1"], "--", color=l.get_color(), lw=1.2)
        ax[i, 1].set(xlabel="phase of cycle", ylabel="pressure (mmHg)",
                     title=f"{SN[s]}: pressure, median and worst site (dashed 1D)")
        ax[i, 1].legend(fontsize=6.5)
        ow = sorted(R["outlet_waves"], key=lambda x: -np.mean(x["y3"]))[:3]
        for x in ow:
            ph = np.arange(len(x["y3"])) / len(x["y3"])
            l, = ax[i, 2].plot(ph, x["y3"], "-", lw=1.4, label=f"{x['vessel']}")
            ax[i, 2].plot(ph, x["y1"], "--", color=l.get_color(), lw=1.2)
        ax[i, 2].set(xlabel="phase of cycle", ylabel="flow (mL/s)",
                     title=f"{SN[s]}: 3 largest outlets (solid 3D, dashed 1D)")
        ax[i, 2].legend(fontsize=6.5)
    fig.tight_layout()
    hr = B[c]["clinical"]
    nv = len(runs["HYPER"]["vessels"])
    story += [P(f"Case {c}", "h2"),
              P(f"Tree extracted from the published 3D surface; {nv} vessels scored. Heart rate "
                f"{hr.get('hr', 0):g} bpm, cuff {hr.get('sys', 0):g}/{hr.get('dia', 0):g} mmHg. "
                f"3D total coronary flow: hyperemia "
                f"{B[c]['states']['HYPER']['q3d_total']:.2f} mL/s"
                + (f", rest {B[c]['states']['REST']['q3d_total']:.2f} mL/s."
                   if "REST" in B[c]["states"] else "."), "body"),
              fig_image(fig), caption(
                  f"{c}, Part B (inlet + Pim + 3D outlet flows). Left: distal ratio per vessel. "
                  "Middle: pressure waveform at the median and the worst probe site. Right: "
                  "outlet flow waveforms of the three largest outlets.")]

# ------------------------------------------------------------------ conclusions
story += [PageBreak(), P("5. Conclusions", "h1")]
story += bullets([
    "<b>The solver reproduces 3D when it is given the 3D boundary conditions.</b> With the 3D "
    f"inlet pressure, the file's Pim and the 3D outlet flows, hyperemic distal pressure ratios "
    f"agree to a mean {min(e_bc):.3f}-{max(e_bc):.3f} per case, and outlet flow waveforms follow "
    "3D (systolic dip included).",
    "<b>The BC files shipped in these VMR projects are not the published hyperemic runs' "
    "BCs.</b> Three are closest to rest; run as shipped they give rest-level coronary flow "
    "(2.5-3.6 mL/s) in both states; 0068 reproduces its 3D rest flow within 2% and its rest "
    "ratios to 0.029. 0069's single comparable outlet matches hyperemia (1.09x), but its "
    "model is not the published one.",
    "Two projects contain a different model version than the published result (0068, 0069); "
    "0069 cannot be run with its own file at all.",
    "<b>Consequence for the app:</b> a case-BC file is only as good as its origin. For "
    "hyperemic FFR it must hold hyperemic resistances; a rest file needs the hyperemia step the "
    "app applies to its own flow rules (the case-BC mode deliberately does not).",
])
story += [P("Reproduce", "h2"), P(
    "<font face='Courier' size='7.5'>python tools/validate_3d.py --cases 0068_H_CORO_KD "
    "0069_H_CORO_KD 0070_H_CORO_KD 0074_H_CORO_KD --modes matched</font> (Part B); Part A: the "
    "case-BC files built from each project's cort.dat with the converter described in 1.2, then "
    "<font face='Courier' size='7.5'>coronary1d_rs/solve_native.py &lt;tree&gt; --bc-json "
    "&lt;bc.json&gt;</font>.", "small")]

build(OUT, story, "Test 1 — VMR cases with their own boundary conditions")
print("wrote", OUT)
