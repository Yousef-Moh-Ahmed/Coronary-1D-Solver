"""Test 3 PDF: Carson et al. 2019 invasive-FFR benchmark through the app's path."""
import json
import math
import os
import re
import sys

from replib import (P, PageBreak, Spacer, bullets, build, caption, cm, f3, fig_image, np, plt,
                    table)

S = sys.argv[1]
OUT = sys.argv[2]
RULES = [("calibre", "vessel size", "C0"), ("co", "cardiac output", "C3")]
PUB = ["M1 (1D)", "M2 (3D)", "M3 (1D)", "M4 (1D)"]
PATIENT = {1: (67, "174/76"), 2: (80, "104/65"), 3: (72, "187/83"), 4: (88, "130/66"),
           5: (73, "138/74"), 6: (48, "142/70"), 7: (48, "140/73"), 8: (85, "133/86"),
           9: (75, "111/76"), 10: (58, "130/60")}

B = {r: json.load(open(f"{S}/test3_{r}/benchmark.json")) for r, _, _ in RULES}
ROWS = B["calibre"]["rows"]
INV = np.array([r["inv"] for r in ROWS])
PRED = {lab: np.array([r["ffr"] for r in B[k]["rows"]]) for k, lab, _ in RULES}
for k, m in enumerate(PUB):
    PRED[m] = np.array([r["pub"][k] for r in ROWS])
SITE = [f"P{r['p']} {r['site'].replace('_prox', ' prox').replace('DIAG', 'D1')}" for r in ROWS]


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def metrics(pred, inv=INV, thr=0.80):
    d = pred - inv
    pos, cpos = inv <= thr, pred <= thr
    tp, fn = int(np.sum(pos & cpos)), int(np.sum(pos & ~cpos))
    tn, fp = int(np.sum(~pos & ~cpos)), int(np.sum(~pos & cpos))
    # AUC: probability a positive site reads lower than a negative one (ties = 1/2)
    pp, nn = pred[pos], pred[~pos]
    auc = np.mean([(1.0 if a < b else 0.5 if a == b else 0.0) for a in pp for b in nn]) \
        if len(pp) and len(nn) else float("nan")
    sd = float(np.std(d, ddof=1))
    return dict(n=len(d), bias=float(d.mean()), sd=sd, loa=(d.mean() - 1.96 * sd,
                                                             d.mean() + 1.96 * sd),
                mad=float(np.abs(d).mean()), rmse=float(np.sqrt(np.mean(d ** 2))),
                maxe=float(np.abs(d).max()), r=float(np.corrcoef(pred, inv)[0, 1]),
                tp=tp, fn=fn, tn=tn, fp=fp, sens=wilson(tp, tp + fn), spec=wilson(tn, tn + fp),
                ppv=wilson(tp, tp + fp), npv=wilson(tn, tn + fn),
                acc=wilson(tp + tn, len(d)), auc=float(auc),
                within05=int(np.sum(np.abs(d) <= 0.05)), within10=int(np.sum(np.abs(d) <= 0.10)))


M = {k: metrics(v) for k, v in PRED.items()}


def pct(w):
    return "–" if not np.isfinite(w[0]) else f"{100 * w[0]:.0f}% ({100 * w[1]:.0f}-{100 * w[2]:.0f})"


def logval(rule, k, pat):
    t = open(f"{S}/test3_{rule}/P{k}_solve.log").read()
    m = re.search(pat, t)
    return m.group(1) if m else None


story = [Spacer(1, 1.2 * cm),
         P("Test 3 — 1D FFR against invasive FFR (Carson et al. 2019 benchmark)", "title"),
         P("10 patients, 14 lesions with catheter-measured FFR · run exactly as the app runs a "
           "new patient", "sub"),
         P("coronary1d validation report · generated 2026-12-11", "sub"), Spacer(1, 0.6 * cm)]

a, b = M["vessel size"], M["cardiac output"]
story += [P("Summary", "h1"), P(
    "<b>Goal.</b> Measure the accuracy of the 1D FFR against the clinical gold standard — FFR "
    "measured with a pressure wire in the patient — on the public benchmark of Carson et al. "
    "(Int J Numer Meth Biomed Eng 2019): CT surfaces of 10 patients and 14 interrogated "
    "lesions, with heart rate and blood pressure, and the published results of four other "
    "methods (three 1D, one 3D) on the same sites. No boundary-condition file or inlet "
    "waveform exists for these patients, so the inlet is the app's default waveform scaled to "
    "each patient's heart rate and blood pressure, and the outlets come from a flow rule — "
    "both rules were run.")]
story += [P(
    f"<b>Vessel size</b> (current default): bias {a['bias']:+.3f}, mean absolute error "
    f"{a['mad']:.3f}; it reads every site as healthy, so it finds <b>{a['tp']} of "
    f"{a['tp'] + a['fn']}</b> significant lesions (specificity {a['tn']}/{a['tn'] + a['fp']}). "
    f"<br/><b>Cardiac output</b> (new): bias {b['bias']:+.3f}, mean absolute error "
    f"{b['mad']:.3f}; it finds <b>{b['tp']} of {b['tp'] + b['fn']}</b> significant lesions but "
    f"calls {b['fp']} of {b['tn'] + b['fp']} non-significant sites significant. "
    f"<br/>The published methods: M1 (1D) MAD {M['M1 (1D)']['mad']:.3f}, M2 (3D) "
    f"{M['M2 (3D)']['mad']:.3f}; each found 1 of 2. Cardiac output ranks the sites best of "
    f"all six methods (AUC {b['auc']:.2f}, correlation r = {b['r']:.2f}): it orders the lesions "
    "correctly and is offset low. With only 2 positive lesions, sensitivity figures carry very "
    "wide confidence intervals (given below).", "box")]

rows = [["method", "bias<br/>(mean 1D − invasive)", "MAD", "RMSE", "max |e|", "r",
         "within ±0.05", "within ±0.10", "sensitivity", "specificity", "accuracy"]]
for k, m in M.items():
    rows.append([("<b>" + k + "</b>") if k in ("vessel size", "cardiac output") else k,
                 f"{m['bias']:+.3f}", f3(m["mad"]), f3(m["rmse"]), f3(m["maxe"]), f3(m["r"], 2),
                 f"{m['within05']}/14", f"{m['within10']}/14", f"{m['tp']}/{m['tp'] + m['fn']}",
                 f"{m['tn']}/{m['tn'] + m['fp']}", f"{m['tp'] + m['tn']}/14"])
story += [table(rows, col_w=[2.5 * cm, 2.2 * cm, 1.2 * cm, 1.2 * cm, 1.3 * cm, 1.0 * cm,
                             1.6 * cm, 1.6 * cm, 1.7 * cm, 1.7 * cm, 1.5 * cm],
                highlight={1: "#e6f0fa", 2: "#fbe9e7"}),
          caption("Threshold 0.80 (FFR ≤ 0.80 = significant). 14 sites, 2 significant by "
                  "invasive FFR (P7 LAD 0.75, P10 LAD 0.72). Published values: Carson et al. "
                  "2019, Table 5.")]
story += [P("In plain words", "h2")]
story += bullets([
    "With the old flow rule the model gives too little blood flow to these patients, so "
    "narrowings barely lower the pressure: every site reads healthy (FFR about 0.1 too high) and "
    "both real lesions are missed.",
    "With the cardiac-output rule the flow is realistic (similar to the best published 1D "
    "method, M1) and both real lesions are found. But the model now reads about 0.07 too low on "
    "average, so half of the healthy sites — most of them just above 0.80 (0.81-0.84) — "
    "are wrongly called significant.",
    "Average error is similar to the published methods (cardiac output MAD 0.090 vs 3D 0.106, "
    "1D 0.065-0.290); no method on this benchmark finds both lesions without false alarms.",
])
story += [PageBreak()]

# ------------------------------------------------------------------ method
story += [P("1. Data and method", "h1")]
story += bullets([
    "<b>Data</b> (figshare 10.6084/m9.figshare.8047742, no licence stated — kept local): per "
    "patient a CT lumen surface (polydataSurface.stl, DICOM LPS frame) and the benchmark's own "
    "centerlines; heart rate and blood pressure (paper Table 1); invasive FFR and the four "
    "methods' FFR per lesion (Table 5).",
    "<b>Geometry</b>: the app's extractor (tools/preprocess_stl.py --units mm --coord-system "
    "LPS) on each surface: centerline, perpendicular-slice radius, anatomical naming, "
    "automatic lesion detection.",
    "<b>Inlet</b>: no measured pressure waveform exists, so the app's default aortic waveform, "
    "scaled to the patient's systolic/diastolic pressure and period 60/HR.",
    "<b>Outlets</b>: 5-element coronary outlets built by the flow rule. <b>Vessel size</b>: rest "
    "flow 1.43·d<sup>2.55</sup> mL/min from the root diameter, hyperemia = microvascular "
    "resistance × 0.24. <b>Cardiac output</b>: rest = 4.5% of 5 L/min × the tree's share "
    "(right-dominant: left tree 82%, right 18%), hyperemia = 2.6 × rest.",
    "<b>Solver</b>: native, params.MEASURED_GEOMETRY numerics; FFR = cycle-mean pressure / "
    "cycle-mean aortic pressure in hyperemia.",
    "<b>Measurement site</b>: the paper gives sites only as physicians' sketches, so a fixed "
    "rule is used — the distal end of the named vessel (LAD: deepest LAD_* vessel; LCx: deepest "
    "LCx_*; RCA: deepest RCA_*; the diagonal: D1; 'LAD prox': LAD_prox). Because the automatic "
    "labeller can swap the LAD with a long diagonal, each site also lists the range over all "
    "leaves of that trunk.",
    "<b>Statistics</b>: bias and SD of 1D − invasive, Bland-Altman limits (bias ± 1.96 SD), "
    "MAD, RMSE, Pearson r; classification at 0.80 with Wilson 95% confidence intervals; AUC = "
    "probability that a significant site reads lower than a non-significant one.",
])

# ------------------------------------------------------------------ accuracy detail
story += [P("2. Accuracy in detail", "h1")]
rows = [["method", "TP", "FN", "TN", "FP", "sensitivity (95% CI)", "specificity (95% CI)",
         "PPV (95% CI)", "NPV (95% CI)", "AUC"]]
for k, m in M.items():
    rows.append([k, str(m["tp"]), str(m["fn"]), str(m["tn"]), str(m["fp"]), pct(m["sens"]),
                 pct(m["spec"]), pct(m["ppv"]), pct(m["npv"]), f3(m["auc"], 2)])
story += [table(rows, col_w=[2.4 * cm, 0.8 * cm, 0.8 * cm, 0.8 * cm, 0.8 * cm, 2.6 * cm,
                             2.6 * cm, 2.3 * cm, 2.3 * cm, 1.1 * cm],
                highlight={1: "#e6f0fa", 2: "#fbe9e7"}),
          caption("TP/FN: significant sites called significant / not; TN/FP: non-significant "
                  "sites called non-significant / significant. With 2 positives the "
                  "sensitivity interval spans most of 0-100% for every method.")]
rows = [["method", "bias", "SD", "Bland-Altman 95% limits", "Pearson r"]]
for k, m in M.items():
    rows.append([k, f"{m['bias']:+.3f}", f3(m["sd"]), f"{m['loa'][0]:+.3f} to {m['loa'][1]:+.3f}",
                 f3(m["r"], 2)])
story += [table(rows, col_w=[3.0 * cm, 2.0 * cm, 2.0 * cm, 4.5 * cm, 2.0 * cm])]

fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
lo = 0.45
for k, lab, col in RULES:
    ax[0].scatter(INV, PRED[lab], s=34, color=col, label=f"1D {lab}", zorder=3,
                  edgecolor="white")
ax[0].scatter(INV, PRED["M1 (1D)"], s=18, marker="^", color="#888", label="M1 (1D)", zorder=2)
ax[0].scatter(INV, PRED["M2 (3D)"], s=18, marker="s", color="#bbb", label="M2 (3D)", zorder=2)
ax[0].fill_between([lo, 0.8], lo, 0.8, color="#f3d6d6", alpha=0.5, lw=0)
ax[0].fill_between([0.8, 1.05], 0.8, 1.05, color="#d8efd8", alpha=0.5, lw=0)
ax[0].plot([lo, 1.05], [lo, 1.05], "k:", lw=0.8)
ax[0].axhline(0.8, color="#999", lw=0.6)
ax[0].axvline(0.8, color="#999", lw=0.6)
ax[0].set(xlim=(0.68, 0.94), ylim=(lo, 1.03), xlabel="invasive FFR", ylabel="computed FFR",
          title="computed vs invasive (14 sites)")
ax[0].legend(fontsize=7, loc="lower right")
for k, lab, col in RULES:
    d = PRED[lab] - INV
    mm = (PRED[lab] + INV) / 2
    ax[1].scatter(mm, d, s=30, color=col, label=lab)
    ax[1].axhline(M[lab]["bias"], color=col, lw=1)
    for y in M[lab]["loa"]:
        ax[1].axhline(y, color=col, lw=0.8, ls="--")
ax[1].axhline(0, color="k", lw=0.6)
ax[1].set(xlabel="mean of computed and invasive", ylabel="computed − invasive",
          title="Bland-Altman (solid = bias, dashed = 95% limits)")
ax[1].legend(fontsize=7)
names = list(M)
x = np.arange(len(names))
ax[2].bar(x, [M[n]["mad"] for n in names], color=["C0", "C3"] + ["#999"] * 4)
for i, n in enumerate(names):
    ax[2].text(i, M[n]["mad"] + 0.005, f"{M[n]['tp']}/2 · {M[n]['tn']}/12", ha="center",
               fontsize=7)
ax[2].set_xticks(x, [n.replace(" (", "\n(") for n in names], fontsize=7)
ax[2].set(ylabel="mean absolute error", title="MAD; labels: positives found · negatives right")
fig.tight_layout()
story += [fig_image(fig), caption(
    "Left: each site, 1D both rules and two published methods. Shaded: agreement on the 0.80 "
    "decision (red = both significant, green = both not). Middle: Bland-Altman. Right: mean "
    "absolute error with the classification counts.")]
story += [PageBreak()]

# ------------------------------------------------------------------ per site
story += [P("3. Site by site", "h1")]
rows = [["site", "invasive", "vessel used", "vessel size", "cardiac output", "leaf range<br/>(cardiac output)",
         "M1", "M2", "M3", "M4"]]
hl = {}
for i, r in enumerate(ROWS):
    rc = B["co"]["rows"][i]
    vs, co = PRED["vessel size"][i], PRED["cardiac output"][i]

    def mark(v):
        s = f"{v:.3f}"
        return f"<font color='#b00020'><b>{s}</b></font>" if (v <= 0.8) != (r["inv"] <= 0.8) else s
    rows.append([SITE[i], f"<b>{r['inv']:.2f}</b>", r["vessel"], mark(vs), mark(co),
                 f"{rc['rng'][0]:.3f}-{rc['rng'][1]:.3f}"] + [f"{v:.2f}" for v in r["pub"]])
    if r["inv"] <= 0.8:
        hl[i + 1] = "#fde8e8"
story += [table(rows, col_w=[1.9 * cm, 1.4 * cm, 1.9 * cm, 1.7 * cm, 1.9 * cm, 2.3 * cm,
                             1.0 * cm, 1.0 * cm, 1.0 * cm, 1.0 * cm], highlight=hl),
          caption("Red numbers: wrong side of 0.80 relative to invasive FFR. Shaded rows: "
                  "significant lesions (invasive ≤ 0.80).")]
fig, ax = plt.subplots(figsize=(15, 4.2))
x = np.arange(len(ROWS))
ax.scatter(x, INV, marker="_", s=600, color="k", lw=2.5, label="invasive", zorder=4)
for j, (k, lab, col) in enumerate(RULES):
    ax.scatter(x + (j - 0.5) * 0.18, PRED[lab], s=40, color=col, label=f"1D {lab}", zorder=3)
for j, m in enumerate(PUB):
    ax.scatter(x + 0.3, PRED[m], s=10, color="#999", marker="ox^s"[j], zorder=2,
               label=m if True else None)
ax.axhline(0.8, color="#b00020", lw=0.8, ls="--")
ax.set_xticks(x, SITE, rotation=45, fontsize=8)
ax.set(ylabel="FFR", title="every site: invasive (black bar), 1D both rules, published methods (grey)",
       ylim=(0.2, 1.05))
ax.legend(fontsize=7, ncol=4, loc="lower left")
fig.tight_layout()
story += [fig_image(fig)]

# flows
qrows = [["patient", "HR / BP", "trees", "lesions<br/>detected", "hyperemic inflow,<br/>vessel size (mL/min)",
          "hyperemic inflow,<br/>cardiac output (mL/min)"]]
QIN = {}
for k in range(1, 11):
    qs = []
    for r, _, _ in RULES:
        q = float(logval(r, k, r"mass balance: inlet ([\d.]+)")) * 60
        qs.append(q)
    QIN[k] = qs
    tr = json.load(open(f"{S}/test3_co/P{k}.json"))["vessels"]
    roots = [v["name"] for v in tr if v.get("parent") is None]
    qrows.append([f"P{k}", f"{PATIENT[k][0]} bpm · {PATIENT[k][1]}", ", ".join(roots),
                  logval("co", k, r"detected (\d+) lumped"), f"{qs[0]:.0f}", f"{qs[1]:.0f}"])
story += [P("Flow delivered to each patient", "h2"), table(
    qrows, col_w=[1.4 * cm, 3.3 * cm, 2.6 * cm, 1.7 * cm, 3.3 * cm, 3.6 * cm]), caption(
    "Hyperemic inflow at the coronary ostium (cycle mean). The best published 1D method (M1) "
    "used 325-454 mL/min. Vessel size gives 35-309 mL/min, cardiac output 288-498 mL/min for "
    "left trees (P3 is an isolated RCA: 18% share).")]
story += [PageBreak()]

# ------------------------------------------------------------------ per patient
story += [P("4. Patient by patient", "h1"), P(
    "Each figure shows the virtual pressure-wire pull-back: FFR along the path from the "
    "ostium to the vessel used for each measured site, for both flow rules, with the invasive "
    "value at the end. Steps are lumped lesions; slopes are friction along the vessel.")]

NOTE = {
    1: "Left tree. The labeller may call a long diagonal LAD_dist's sibling; the leaf range is "
       "wide (0.756-0.876 with cardiac output).",
    2: "Left and right trees present; LAD site.",
    3: "Isolated right coronary; the RCA site. Cardiac output gives it the right-dominant 18% "
       "share (96 mL/min).",
    4: "LM only 1.9 mm across; the junction zones overlap. Previously refused by the mass-"
       "balance validity check; that check can no longer fire (see PLAN.md), so the result is "
       "scored here.",
    5: "Left tree; LAD site.",
    6: "Three sites: LAD prox (0.90), LAD (0.82), first diagonal (0.81).",
    7: "Two sites: LAD (0.75, significant) and LCx (0.84). A 60% LAD_prox narrowing dominates.",
    8: "Two sites: LAD (0.88) and LCx (0.89); 32 detected narrowings, the most of any patient.",
    9: "LAD site (0.83). Small, long distal vessels (r ≈ 1 mm over 76 mm): friction dominates.",
    10: "LAD site (0.72, significant). The labeller can swap the LAD with a long diagonal.",
}
for k in range(1, 11):
    sites = [i for i, r in enumerate(ROWS) if r["p"] == k]
    tree = json.load(open(f"{S}/test3_co/P{k}.json"))["vessels"]
    par = {v["name"]: v.get("parent") for v in tree}
    fig, axs = plt.subplots(1, len(sites), figsize=(5.0 * len(sites) + 1, 3.4), squeeze=False)
    for ax, i in zip(axs[0], sites):
        r = ROWS[i]
        path = [r["vessel"]]
        while par.get(path[0]):
            path.insert(0, par[path[0]])
        for rule, lab, col in RULES:
            R = json.load(open(f"{S}/test3_{rule}/P{k}_ffr.json"))
            off = 0.0
            for n in path:
                cl = R["centerline"][n]
                xs = np.asarray(cl["x_cm"]) * 10 + off
                ax.plot(xs, cl["ffr"], color=col, lw=1.5, label=lab if n == path[0] else None)
                off = xs[-1]
            ax.scatter([off], [R["ffr_distal"][r["vessel"]]], color=col, s=25, zorder=3)
        ax.scatter([off], [r["inv"]], marker="*", s=160, color="k", zorder=4,
                   label=f"invasive {r['inv']:.2f}")
        ax.axhline(0.8, color="#b00020", lw=0.8, ls="--")
        ax.set(xlabel="distance from ostium (mm)", ylabel="FFR", ylim=(0.45, 1.02),
               title=f"{SITE[i]}: " + " > ".join(path))
        ax.title.set_fontsize(8)
        ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    les = json.load(open(f"{S}/test3_co/P{k}_ffr.json"))["lesions"]
    nles = sum(len(v) for v in les.values())
    big = sorted(((n, x) for n, v in les.items() for x in v), key=lambda t: -t[1]["dp_mmhg"])[:3]
    bigt = "; ".join(f"{n} {100 * x['dr']:.0f}% ({x['dp_mmhg']:.1f} mmHg)" for n, x in big)
    res = "; ".join(f"{SITE[i]}: invasive {ROWS[i]['inv']:.2f}, vessel size "
                    f"{PRED['vessel size'][i]:.3f}, cardiac output {PRED['cardiac output'][i]:.3f}"
                    for i in sites)
    story += [P(f"Patient {k}", "h2"), P(
        f"Heart rate {PATIENT[k][0]} bpm, blood pressure {PATIENT[k][1]} mmHg. Tree: {len(tree)} "
        f"vessels; {nles} narrowings detected (largest pressure drops with cardiac output: "
        f"{bigt}). Hyperemic inflow {QIN[k][0]:.0f} mL/min (vessel size) vs {QIN[k][1]:.0f} "
        f"mL/min (cardiac output). {NOTE[k]} <b>Results</b> — {res}.", "body"),
        fig_image(fig, width=min(1.0, 0.36 * len(sites) + 0.3) * (21 - 3.6) * cm)]
    if k % 2 == 0:
        story += [PageBreak()]

# ------------------------------------------------------------------ conclusions
story += [P("5. Conclusions", "h1")]
story += bullets([
    "<b>Vessel size</b> (current default) is safe but blind on this benchmark: 12/12 "
    "non-significant sites right, 0/2 significant lesions found, bias +0.100. The cause is flow: "
    "35-309 mL/min against the 325-454 mL/min a validated 1D method used.",
    "<b>Cardiac output</b> fixes the flow and finds both significant lesions (2/2), with MAD "
    "0.090 (published 3D: 0.106). It over-reads by 0.067 on average, so 6/12 non-significant "
    "sites are called significant — mostly grey-zone sites (invasive 0.81-0.84).",
    "Investigated causes of the over-reading (PLAN.md §0): not the extracted radius (ours are "
    "11% wider than the benchmark's own centerline radii), not the many mild detected "
    "narrowings (ignoring them changed the bias by 0.001). Lower wall friction would remove "
    "it but doubles the error against 3D (Test 2 cohort), so it was rejected. Open: a lower "
    "flow reserve for diseased patients.",
    "Cardiac output has the highest correlation with invasive FFR (r = 0.69; the others "
    "-0.13 to 0.38) and the highest AUC (0.88): its error is mostly a uniform offset, which is "
    "what a single physiological correction (e.g. the flow reserve) could remove.",
    "<b>Caution</b>: 14 sites and 2 significant lesions are far too few to set parameters on; "
    "the confidence intervals above span most of the range. The benchmark is used to test, "
    "not to tune.",
])
story += [P("Reproduce", "h2"), P(
    "<font face='Courier' size='7.5'>python tools/benchmark_ffr.py --data "
    "\"../ffr_benchmark/data/1D Meshes\" --work &lt;dir&gt; --flow-rule calibre</font> and "
    "<font face='Courier' size='7.5'>--flow-rule co</font>.", "small")]
build(OUT, story, "Test 3 — invasive FFR benchmark (Carson 2019)")
print("wrote", OUT)
