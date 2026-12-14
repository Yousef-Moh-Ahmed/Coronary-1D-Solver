"""Test 2 PDF: VMR cases WITHOUT a boundary-condition file - 3D inlet pressure + flow rule."""
import glob
import json
import os
import sys

from replib import (P, PageBreak, Spacer, bullets, build, caption, cm, f3, fig_image, np, plt,
                    scatter_ratio, table)

S = sys.argv[1]
OUT = sys.argv[2]
SN = {"HYPER": "hyperemia", "REST": "rest"}
RULES = [("predict_calibre", "vessel size", "C0"), ("predict_co", "cardiac output", "C3")]
REP = {os.path.basename(f)[:4]: json.load(open(f))
       for f in sorted(glob.glob(f"{S}/test2/*_H_CORO_KD.json"))}
CASES = sorted(REP)


def run(c, st, r):
    return REP[c]["states"].get(st, {}).get("runs", {}).get(r)


def flows(R):
    ow = R["outlet_waves"]
    return sum(np.mean(x["y1"]) for x in ow), sum(np.mean(x["y3"]) for x in ow)


def med(st, r, key):
    v = [run(c, st, r)["summary"][key] for c in CASES if run(c, st, r)]
    return float(np.median(v)), float(np.mean(v))


def calls(r):
    a = b = 0
    for c in CASES:
        x = run(c, "HYPER", r)["summary"]["calls"].split("/")
        a, b = a + int(x[0]), b + int(x[1])
    return a, b


NOTES = {
    "0169": "Both trees anatomically named (LM, RCA).",
    "0170": "Both trees anatomically named.",
    "0171": "Unoriented frame: the trees are named topologically (Tree1, Tree2), so the "
            "right-side Pim scaling cannot be applied; the 3D run puts 9 of 18 vessels at or "
            "below 0.80, the most 'diseased' 3D picture in the cohort.",
    "0172": "No rest 3D run. One 1D outlet has no 3D cap within 5 mm (closed in 3D) and is "
            "given ~no flow.",
    "0173": "Giant (7.8 mm) aneurysm in LAD_prox: expansion losses there are not captured by "
            "the 1D model - the cohort's worst case for every method.",
    "0174": "Both trees named; the 3D model has caps the extracted tree does not reach (3D "
            "total 14.8 mL/s, of which 9.5 mL/s through the caps matched to 1D outlets).",
    "0175": "Both trees named.",
    "0176": "Previously refused by the app (ratio 1.11 > 1.10) with the synthetic inlet; with "
            "the 3D inlet it is valid. Matched outlets carry 5.5 of the 3D 11.4 mL/s.",
    "0177": "The descending-aorta outlet is wider than the inlet; the inlet is identified by "
            "flow.",
    "0178": "Unoriented frame (Tree1, Tree2). Tree2 contains a 97 mm, ~1 mm diffuse vessel "
            "that loses about twice the 1D friction in 3D (open item in PLAN.md).",
}

story = [Spacer(1, 1.2 * cm),
         P("Test 2 — 1D solver against 3D CFD with flow-rule boundary conditions", "title"),
         P("VMR Kawasaki-disease cases without a boundary-condition file: 0169-0178 (10 cases)",
           "sub"),
         P("coronary1d validation report · generated 2026-12-11", "sub"), Spacer(1, 0.6 * cm)]

h_cal, h_co = med("HYPER", "predict_calibre", "ratio_mean_abs_err"), \
    med("HYPER", "predict_co", "ratio_mean_abs_err")
r_cal, r_co = med("REST", "predict_calibre", "ratio_mean_abs_err"), \
    med("REST", "predict_co", "ratio_mean_abs_err")
c_cal, c_co = calls("predict_calibre"), calls("predict_co")
story += [P("Summary", "h1"), P(
    "<b>Goal.</b> Run the 1D solver the way the app runs a new patient — outlet boundary "
    "conditions built by a flow rule, not taken from a file — on the 10 VMR cases that have a "
    "published 3D result but no boundary-condition file, and compare with 3D. Every case has a "
    "3D inlet pressure wave, so the inlet uses it (the default synthetic waveform was not "
    "needed). Both flow rules of the app were run: <b>vessel size</b> (the current default) and "
    "<b>cardiac output</b> (new, Blanco et al. 2018).")]
story += [P(
    f"<b>Result (hyperemia, the FFR state).</b> Median over the 10 cases of the per-case mean "
    f"|error| of the distal pressure ratio: <b>vessel size {h_cal[0]:.3f}</b>, "
    f"<b>cardiac output {h_co[0]:.3f}</b> (means {h_cal[1]:.3f} / {h_co[1]:.3f}). Vessels on "
    f"the same side of 0.80 as 3D: {c_cal[0]}/{c_cal[1]} and {c_co[0]}/{c_co[1]}. At rest "
    f"(not used for FFR) vessel size is better: {r_cal[0]:.3f} vs {r_co[0]:.3f}. All 20 "
    "hyperemic runs passed the app's validity check.", "box")]

rows = [["case", "state", "rule", "mean |e|", "max |e|", "signed e", "correct side<br/>of 0.80",
         "outlet flow 1D / 3D<br/>(matched outlets, mL/s)", "pressure-wave<br/>nrmse",
         "outlet-flow<br/>nrmse"]]
hl = {}
for c in CASES:
    for st in ("HYPER", "REST"):
        for r, lab, _ in RULES:
            R = run(c, st, r)
            if not R:
                continue
            m = R["summary"]
            q1, q3 = flows(R)
            rows.append([c, SN[st], lab, f3(m["ratio_mean_abs_err"]), f3(m["ratio_max_abs_err"]),
                         f"{m['ratio_mean_err']:+.3f}", m.get("calls", "–"),
                         f"{q1:.2f} / {q3:.2f}", f3(m["pwave_nrmse"], 2), f3(m["qout_nrmse"], 2)])
            if st == "HYPER":
                hl[len(rows) - 1] = "#fff8e5"
story += [P("All results", "h2"),
          table(rows, col_w=[1.0 * cm, 1.6 * cm, 2.2 * cm, 1.3 * cm, 1.3 * cm, 1.3 * cm,
                             1.6 * cm, 3.0 * cm, 1.7 * cm, 1.6 * cm], highlight=hl),
          caption("e = 1D − 3D distal pressure ratio p/Pa per vessel (FFR's definition; "
                  "hyperemic rows shaded). Positive = 1D reads too healthy. nrmse = RMS(1D − 3D) "
                  "/ 3D peak-to-peak over the cycle (median over sites/outlets).")]
story += [PageBreak()]

# ------------------------------------------------------------------ method
story += [P("1. Method", "h1")]
story += bullets([
    "<b>Geometry.</b> The 1D tree is extracted from the published 3D surface with the app's "
    "extractor (stlprep), so 1D and 3D describe the same lumen.",
    "<b>Inlet.</b> The 3D run's own aortic-inlet pressure over one cycle, given to the solver "
    "exactly as the app's <font face='Courier'>--inlet-csv</font> would (the 3D period, LV "
    "systolic pressure = the wave's maximum). The 3D inlet existed for all 10 cases.",
    "<b>Outlets.</b> The app's 5-element coronary outlet (Ra, Ca, Ram, Cim, Rv with "
    "intramyocardial pressure from the LV pressure; right-sided outlets at 0.30 of it). Its "
    "values are built from a <b>flow rule</b>: a total resting coronary flow, split between "
    "outlets by Murray's law (outlet radius<sup>2.7</sup>), each outlet's resistance = "
    "(mean pressure − venous − healthy epicardial drop) / its flow, split into Ra, Ram, Rv by "
    "fixed fractions; capacitances from a resting time constant.",
    "<b>Rule 1 — vessel size</b> (app default): rest flow from the root diameters "
    "(Q = 1.43·d<sup>2.55</sup> mL/min, van der Giessen 2011); hyperemia = microvascular "
    "resistance × 0.24.",
    "<b>Rule 2 — cardiac output</b> (Blanco et al. 2018): rest flow = 4.5% of a 5 L/min cardiac "
    "output (3.75 mL/s for both trees); hyperemia = 2.6 × rest (coronary flow reserve 2.6).",
    "<b>Solver.</b> Native (Rust), params.MEASURED_GEOMETRY numerics (ζ = 9 friction, "
    "2 mm smoothing, taper refinement, characteristic sources, end-flux correction).",
    "<b>Scored</b> exactly as tools/validate_3d.py scores the cohort: per vessel the distal "
    "pressure ratio (mean over the last 5% of the vessel, where 3D wall pressure is sampled), "
    "pressure waveforms at probe sites, flow waveforms at each outlet matched to a 3D cap.",
])

# ------------------------------------------------------------------ overview figures
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
x = np.arange(len(CASES))
for k, (r, lab, col) in enumerate(RULES):
    ax[0].bar(x + (k - 0.5) * 0.38, [run(c, "HYPER", r)["summary"]["ratio_mean_abs_err"]
                                     for c in CASES], 0.38, color=col, label=lab)
ax[0].set_xticks(x, CASES, rotation=45)
ax[0].set(ylabel="mean |1D − 3D| per vessel", title="hyperemia: error per case")
ax[0].legend(fontsize=8)
for r, lab, col in RULES:
    r3 = [v["r3"] for c in CASES for v in run(c, "HYPER", r)["vessels"]]
    r1 = [v["r1"] for c in CASES for v in run(c, "HYPER", r)["vessels"]]
    ax[1].scatter(r3, r1, s=9, color=col, label=lab, alpha=0.75)
lo = 0.25
ax[1].plot([lo, 1.05], [lo, 1.05], "k:", lw=0.8)
ax[1].axhline(0.8, color="#999", lw=0.6)
ax[1].axvline(0.8, color="#999", lw=0.6)
ax[1].set(xlim=(lo, 1.05), ylim=(lo, 1.05), xlabel="3D distal p/Pa", ylabel="1D",
          title="hyperemia: every vessel, all 10 cases")
ax[1].set_aspect("equal")
ax[1].legend(fontsize=8)
for k, (r, lab, col) in enumerate(RULES):
    ax[2].bar(x + (k - 0.5) * 0.38, [flows(run(c, "HYPER", r))[0] / flows(run(c, "HYPER", r))[1]
                                     for c in CASES], 0.38, color=col, label=lab)
ax[2].axhline(1, color="k", lw=0.8, ls=":")
ax[2].set_xticks(x, CASES, rotation=45)
ax[2].set(ylabel="1D / 3D outlet flow", title="hyperemia: flow delivered vs 3D")
ax[2].legend(fontsize=8)
fig.tight_layout()
story += [P("2. Overview", "h1"), fig_image(fig), caption(
    "Left: per-case mean error. Middle: 1D against 3D distal ratio for every vessel (on the "
    "dotted line = perfect). Right: flow delivered through the matched outlets, 1D / 3D "
    "(1 = same flow).")]
story += [P(
    "Vessel size under-delivers flow in 9 of 10 cases (as in the earlier cohort study: the "
    "calibre law gives ~0.7× the 3D flow), and its hyperemic error is positive (1D too healthy) "
    "in 6 of 10. Cardiac output gives a flow nearer to 3D in 7 of 10 cases and roughly halves the "
    "error where vessel size was worst (0171, 0175, 0176); it is slightly worse where vessel "
    "size already matched the 3D flow (0172, 0174, 0177). Neither rule fixes 0173 (aneurysm) or "
    "0178 (diffuse vessel): those errors are geometric/physical, not flow.", "body")]
story += [PageBreak()]

# ------------------------------------------------------------------ per case
story += [P("3. Case by case", "h1")]
for c in CASES:
    d = REP[c]
    hr = d["clinical"]
    items = json.load(open(d["tree"]))["vessels"]
    nleaf = sum(1 for v in items if not any(w.get("parent") == v["name"] for w in items))
    sts = [s for s in ("HYPER", "REST") if s in d["states"]]
    fig, ax = plt.subplots(len(sts), 3, figsize=(15, 4.2 * len(sts)), squeeze=False)
    for i, st in enumerate(sts):
        lo = min(min(v["r3"], v["r1"]) for r, _, _ in RULES for v in run(c, st, r)["vessels"])
        lo = min(0.7, lo - 0.03)
        for r, lab, col in RULES:
            R = run(c, st, r)
            scatter_ratio(ax[i, 0], [v["r3"] for v in R["vessels"]],
                          [v["r1"] for v in R["vessels"]],
                          f"{SN[st]}: distal p/Pa per vessel", color=col, label=lab,
                          lim=(lo, 1.05))
        ax[i, 0].legend(fontsize=7, loc="upper left")
        R0 = run(c, st, RULES[0][0])
        pw = sorted(range(len(R0["pressure_waves"])), key=lambda k: R0["pressure_waves"][k]["nrmse"])
        k = pw[len(pw) // 2]
        x3 = R0["pressure_waves"][k]
        ph = np.arange(len(x3["y3"])) / len(x3["y3"])
        ax[i, 1].plot(ph, x3["y3"], "k-", lw=1.6, label="3D")
        for r, lab, col in RULES:
            y = run(c, st, r)["pressure_waves"][k]["y1"]
            ax[i, 1].plot(ph, y, "--", color=col, lw=1.2, label=f"1D {lab}")
        ax[i, 1].set(xlabel="phase of cycle", ylabel="pressure (mmHg)",
                     title=f"{SN[st]}: pressure at {x3['vessel']} ({x3['frac']:.0%} along)")
        ax[i, 1].legend(fontsize=7)
        ow0 = R0["outlet_waves"]
        j = int(np.argmax([np.mean(o["y3"]) for o in ow0]))
        ph = np.arange(len(ow0[j]["y3"])) / len(ow0[j]["y3"])
        ax[i, 2].plot(ph, ow0[j]["y3"], "k-", lw=1.6, label="3D")
        for r, lab, col in RULES:
            ax[i, 2].plot(ph, run(c, st, r)["outlet_waves"][j]["y1"], "--", color=col, lw=1.2,
                          label=f"1D {lab}")
        ax[i, 2].set(xlabel="phase of cycle", ylabel="flow (mL/s)",
                     title=f"{SN[st]}: flow at outlet {ow0[j]['vessel']} (largest)")
        ax[i, 2].legend(fontsize=7)
    fig.tight_layout()
    rows = [["state", "rule", "mean |e|", "max |e|", "signed e", "correct side", "flow 1D / 3D"]]
    for st in sts:
        for r, lab, _ in RULES:
            m = run(c, st, r)["summary"]
            q1, q3 = flows(run(c, st, r))
            rows.append([SN[st], lab, f3(m["ratio_mean_abs_err"]), f3(m["ratio_max_abs_err"]),
                         f"{m['ratio_mean_err']:+.3f}", m.get("calls", "–"),
                         f"{q1:.2f} / {q3:.2f}"])
    story += [P(f"Case {c}", "h2"), P(
        f"Heart rate {hr.get('hr', 0):g} bpm, cuff {hr.get('sys', 0):g}/{hr.get('dia', 0):g} "
        f"mmHg, cycle {d['period']:.3f} s. Tree: {len(items)} vessels, {nleaf} outlets. 3D total "
        f"coronary flow: hyperemia {d['states']['HYPER']['q3d_total']:.2f} mL/s"
        + (f", rest {d['states']['REST']['q3d_total']:.2f} mL/s. " if "REST" in d["states"]
           else ". ") + NOTES[c], "body"),
        table(rows, col_w=[1.8 * cm, 2.4 * cm, 1.5 * cm, 1.5 * cm, 1.5 * cm, 2.0 * cm, 2.6 * cm]),
        Spacer(1, 4), fig_image(fig), caption(
            f"{c}. Left: distal pressure ratio per vessel, both rules (shaded: both sides agree on "
            "0.80). Middle: pressure waveform at the median-error probe site. Right: flow waveform "
            "at the largest outlet. Black = 3D."), PageBreak()]

# ------------------------------------------------------------------ conclusions
story += [P("4. Conclusions", "h1")]
story += bullets([
    f"With only the inlet pressure known (as for a real patient), the 1D solver reproduces the "
    f"3D hyperemic pressure ratios to a median per-case error of {h_co[0]:.3f} with the "
    f"cardiac-output rule and {h_cal[0]:.3f} with the vessel-size rule.",
    "The flow rule is the largest single source of error: where a rule's flow is close to the "
    "3D flow, the error is close to the 1D model's own floor (0.02-0.03, Test 1 Part B).",
    "Cardiac output has the lower hyperemic error on 5 of 10 cases, but by larger margins "
    "(0.10 to 0.03 on 0171), so it wins on the median and the mean; vessel size is better at "
    "rest. Neither helps the two cases whose error is not flow (0173 aneurysm, 0178 "
    "diffuse vessel).",
    "These are Kawasaki-disease patients (many of them children); a fixed adult 5 L/min cardiac "
    "output is a population value, not their own. Test 3 shows the same rule on adults with "
    "invasive FFR.",
])
story += [P("Reproduce", "h2"), P(
    "<font face='Courier' size='7.5'>python tools/validate_3d.py --cases 0169_H_CORO_KD ... "
    "0178_H_CORO_KD --modes predict --rules calibre,co --predict-inlet-3d</font>", "small")]
build(OUT, story, "Test 2 — VMR cases without BC files: 3D inlet + flow rule")
print("wrote", OUT)
