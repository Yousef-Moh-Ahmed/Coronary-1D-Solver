# PLAN — coronary1d

**This supersedes every earlier plan version discussed in conversation.** Where this
document and `TECHNICAL_REPORT.md` §7 disagree, this document is current: the report's
recommendation order was written before two papers corrected the priority of the
pulsatility fix (see §3, *Intuition 3*).

---

## 0. Where to pick up — handoff, updated 2026-12-14

**Read this section first.** It is the current state. Sections 1–6 below are the
history that got here; their "Status" tables were written 2026-12-03 and several rows
have since been closed (geometry extraction, real-anatomy runs, coronary outlet, speed).

### CHECKPOINT 2026-12-14 — start here (tag `checkpoint-2026-12-14`)

**State.** Everything below is merged on `validation-and-benchmark`: the cardiac-output
flow rule (12-11 c), jana's commits up to the Qt desktop app `gui_app` (Phases 1-6), and
the follow-up guard (`--flow-from-co` refused with `--outlet-rule ansys_kim2010`). Full
suite at this checkpoint: **202 passed, 1 skipped** (`pypdf` not installed), 7 min.

**Added at this checkpoint:**
- **macOS fixes for `gui_app`** (both reproduced, both would hit every Mac):
  `view3d.py` turns off `WA_PaintOnScreen` on darwin (with it, every VTK `Render()` in
  `paintEvent` posted a new paint: ~2000 paints/s, the window never appeared; off: 4
  paints in 5 s). `jobs.py` gives worker `QThread`s a 16 MiB stack (macOS default is
  512 kB; Python 3.14 raised "RecursionError: Stack overflow" importing trimesh, so no
  STL could be opened).
- **Reports** in `../docs/reports/` (PDFs + `scripts/`, see its README): three test
  reports (VMR with BC files, VMR without, Carson invasive), the full progress report,
  a plain-language summary, and an errors-and-fixes summary.
- `.gitignore`: `.venv*` (a moved-aside `.venv.old` must not be committed),
  `.DS_Store`, and the desktop app's working folder `trees/gui/`.

**Environment note (macOS + iCloud Desktop).** iCloud re-applies the hidden flag to
files inside dot-folders ~20 s after it is cleared, and Qt skips hidden plugin files
("Could not find the Qt platform plugin cocoa"). Keep the venv OUTSIDE iCloud and
symlink it: `coronary1d/.venv -> ~/venvs/coronary1d`.

**Windows hand-out package** (built outside the repo, 19 MB): only what the app needs --
`coronary1d/{coronary1d,gui_app,stlprep,run_gui.py}`, `coronary1d/tools/{preprocess_stl,
solve_extracted}.py`, `coronary1d/stl/{vmr0171,vmr0250,rca44}.stl` (+ rca44_truth.json,
VMR-LICENSE), `coronary1d_rs/{src,Cargo.toml,Cargo.lock,bridge.py,solve_native.py}` (no
`target/`: built on the laptop by `build_solver.bat`; without it the app falls back to
the Python solver, same FFR), the PDFs, pinned `requirements.txt`, `setup.bat`,
`run_app.bat` (refuses to run from inside a ZIP: Windows unpacks to Temp and the venv is
lost), `README.txt`. Checked on macOS from the copy: convert rca44, Python and native
solve agree to 1e-14, app starts. **Not yet run on Windows.**

**Open, in order** (details in 12-11 c and the jana follow-ups below):
1. **Hyperemic flow** -- the dominant error. Calibre flow misses both invasive positives
   (bias +0.100); CO finds 2/2 but over-reads 6/12 grey-zone negatives (bias -0.067).
   Candidates: CFR < 2.6 in diseased patients; friction on long ~1 mm CT vessels. Judge on
   the 3D cohort first, then the benchmark; never tune on 14 sites.
2. Choose the app default flow rule (calibre / CO / Kim), and add CO to `gui_app`
   (today only in `stl_viewer.py` and the CLI).
3. Geometry-based validity check: the mass guard cannot fire after the end-flux fix
   (benchmark P4 reads 0.995 vs invasive 0.82 with no warning).
4. Tests for jana's case-BC / inlet-CSV / parallel slicing; a reproducible SimVascular
   case (the local 0066 case JSONs lack their CSVs).
5. Run the Windows package on a real Windows machine.

### Session 2026-12-11 (c) — flow from cardiac output (Blanco et al. 2018)

Tests open item 1 below ("hyperemic flow is the dominant error") with the flow rule of
Blanco et al. 2018 (Sci Rep 8:17275; Bulant 2017 J Biomech 51:65): rest = 4.5% of
cardiac output, hyperemic = CFR 2.6 x rest, a lone tree gets its dominance share (right-
dominant: left 82%, RCA 18%), Murray below. CO fixed at 5 L/min: the papers' CO formula
(de Simone 1999) is paywalled, and CO = HR x 70 mL was WORSE on the cohort (log spread
0.49 vs 0.32; children with high HR). Code: `windkessel.rest_flow_from_cardiac_output`,
`--flow-from-co [L/min]` / `--dominance` in solve_native.py and solve_extracted.py,
`--rules co` in validate_3d.py, `--flow-rule co` in benchmark_ffr.py, a "flow" choice in
the viewer (default still "vessel size"). Native == Python 4.8e-14 (benchmark P3).
Also new, for experiments: `--param NAME=VALUE` in solve_native.py and benchmark_ffr.py.

3D total hyperemic flow vs each rule (14 patients): calibre median 0.91x, log-sd 0.49,
range 0.45-2.56x; CO 5 L/min 0.95x, log-sd 0.32, range 0.66-2.14x.

**3D cohort, hyperemic median / mean |FFR error|, the SAME 12 patients for every row**
(0173 and 0176 excluded: invalid in some variants):

| variant | median | mean | calls right |
|---|---|---|---|
| matched (3D flows), zeta 9 | 0.030 | 0.039 | 219/252 |
| matched, zeta 6 | 0.035 | 0.044 | 213/252 |
| matched, zeta 2 | 0.070 | 0.075 | 178/252 |
| predict calibre, zeta 9 (app default) | 0.054 | 0.057 | 204/252 |
| **predict CO, zeta 9** | **0.047** | **0.051** | **211/252** |
| predict CO, zeta 6 | 0.037 | 0.049 | 210/252 |
| predict CO, zeta 2 | 0.052 | 0.062 | 199/252 |

Rest (not used for FFR) is worse with CO: 0.041 vs 0.030 (CO over-flows rest +13%).

**svCoronaryNormal** (healthy, must stay 0/16 <= 0.80): calibre min 0.833, CO 0.873
(zeta 9), 0.933 (zeta 2). Passes.

**Invasive benchmark, 14 sites** (same trees for every row; P4 is now scored because the
mass guard can no longer fire, see the jana follow-ups):

| variant | mean diff | MAD | correct side | positives | negatives right |
|---|---|---|---|---|---|
| calibre, zeta 9 (app default) | +0.100 | 0.100 | 12/14 | 0/2 | 12/12 |
| **CO, zeta 9** | -0.067 | 0.090 | 8/14 | **2/2** | 6/12 |
| CO, zeta 6 | -0.047 | 0.078 | 9/14 | 2/2 | 7/12 |
| CO, zeta 2 | -0.017 | 0.067 | 11/14 | 2/2 | 9/12 |
| paper M1 (1D) / M2 (3D) | +0.018 / +0.013 | 0.065 / 0.106 | 10 / 8 | 1/2 / 1/2 | 9 / 7 |

Delivered hyperemic inflow on the benchmark: calibre 35-309 mL/min, CO 288-498 on the
left trees and 96 on P3's lone RCA (M1 used 325-454). **Flow was the reason no lesion was found**: with realistic flow both
positives (P7 0.75, P10 0.72) read positive.

**Decisions:**
- **zeta stays 9.** zeta 2 wins the benchmark only by cancelling errors: with the 3D flows
  imposed it doubles the error (0.030 -> 0.070). The paper's friction term is
  2*varpi*pi*mu*U/rho, so its varpi 11 IS our zeta 9; its 3D-fitted 0.74*11 is zeta ~6, which
  here is slightly worse with matched flows (0.035) and made 0173 invalid.
- CO is NOT yet the viewer default: it reads the benchmark's grey-zone negatives
  (invasive 0.81-0.84) 0.05-0.2 too low. Not extraction: our radii are 1.11x the
  benchmark's own centerline radii (P1-P10), i.e. wider, not narrower. ~60% of each
  drop is distributed (friction + taper), the rest lumped lesions (11-32 detected per
  patient on these CT surfaces). P7 LAD reads 0.51 (invasive 0.75, 3D M2 0.91).

**Open, in order:**
1. Benchmark over-reading at realistic flow. NOT the lumped mild "lesions": CO with
   sten_min_dr 0.20 gave mean diff -0.068 (vs -0.067) -- a narrowing below threshold
   still loses its pressure through PDE friction. Remaining candidates: diseased-patient
   CFR below 2.6 (microvascular disease), and friction on long ~1 mm CT vessels. Judge
   on the cohort first, then the benchmark; do not tune on 14 sites.
2. Then decide the viewer default (CO vs vessel size).

### Session 2026-12-07 (b) — 14-patient 3D cohort, invasive FFR, consolidation

**Validation in two tiers, both reproducible:**
- `tools/validate_3d.py --all`: every downloaded VMR 3D result (14 Kawasaki FSI
  patients 0068-0074, 0169-0178; 13 with rest too). Modes: matched (3D flows + inlet
  imposed: geometry + 1D physics), matched_bc (+ measured Pim), predict (the app).
- `tools/benchmark_ffr.py`: **invasive FFR** (Carson et al. 2019, 10 patients, 14
  lesions; surfaces + HR/BP), through the app's own path.

Median over patients of the per-patient mean |FFR error| (all vessels):

| mode | hyperemia | rest |
|---|---|---|
| matched (3D flows + inlet imposed) | 0.039 (n=14) | 0.029 (n=13) |
| matched_bc (+ measured Pim; 0068-0074 only) | 0.024 (n=4) | 0.022 (n=4) |
| predict, calibre flow (the app) | 0.059 (n=14) | 0.032 (n=13) |
| predict, 0.55 mL/s per terminal | 0.150 (n=12, +2 invalid) | 0.093 (n=13) |

Invasive benchmark (13/14 sites scored; P4 refused by the validity guard): mean diff
**+0.094**, MAD **0.094** -- the paper's 3D method 0.096, its 1D methods 0.068 / 0.104 /
0.269. **0/2 positive lesions found** (P7 LAD 0.75 -> 0.977, P10 LAD 0.72 -> 0.929).

**Decisions, each measured on the cohort (numbers beside the code):**
- outlet model **coronary** in the app (`params.APP_OUTLET_MODEL`): FFR unchanged,
  flow waveforms better in 27/27 runs.
- calibre-flow scale **rejected** (`windkessel.CALIBRE_FLOW_SCALE` = 1.0): LOO 1.43x made
  the cohort mean worse and invented 6/16 lesions on svCoronaryNormal.
- `sten_min_dr` **kept at 0.10** (0.15 / 0.20 no better, 0173 invalid).
- `pde_keep_ectasia` **off** (helps 0173 only, costs 0069).

**Fixed this session** (each with a test or a cohort re-run): curved caps on VMR
surfaces (`capping.sharp_rim_caps`); aneurysm lumen kept by the inscribed-sphere refill
(0173); R_MIS MemoryError on big meshes (0074); 3D inlet chosen by flow not width
(0177); **concurrent native solves overwrote each other's I/O files** (bridge now uses a
private temp dir -- parallel runs crashed, and could have read another run's result);
aortic-stump inlets cut at the ostium; sub-0.15 mm loops treated as holes. Slicing code
moved to `stlprep/sections.py`; the viewer has one extractor.

**Open, in order:**
1. **Hyperemic flow is the dominant error.** Calibre flow is 0.70x 3D on the cohort
   (spread 0.55-2.34x per patient) and 36-310 mL/min on the benchmark (the paper's M1
   used 325-454). A global scale does not fix a per-patient error: the next model has to
   explain that spread (myocardial-mass / total-tree-volume scaling is the candidate).
   Judge it on BOTH tiers and on svCoronaryNormal (must stay 0/16 <= 0.80; min is 0.803).
2. Benchmark P4: LM 1.9 mm, LAD_prox 2.8 mm -- junction zones overlap and the children
   start at 2.8-3.2 mm flares (17.7% mass imbalance, refused).
3. The labeler can call a long diagonal LAD_dist's sibling (benchmark P1, P10);
   `benchmark_ffr.py` reports the leaf range so it is visible.
4. 0178 Tree2: 3D loses ~2x the 1D friction along a 97 mm, ~1 mm diffuse vessel with
   matched flow (radii agree slice/MIS/caps; curvature not unusual). Not explained.

### Review of the `jana` commits, merged 2026-12-11 (b19e1ca..4b542c9) -- follow-ups

Merged as is. Checked on merge: 134 tests pass; native == Python (3.6e-14, and
8e-13 mL/s with case BCs); viewer smoke test passes.
- **End-flux correction** (`Params.end_flux_correction`, in MEASURED_GEOMETRY):
  segment-end mass leak is gone (imbalance ~1e-11 %). Same 14-patient cohort and trees
  as above: matched hyper median 0.0386 -> 0.0354, predict_calibre hyper 0.0553 ->
  0.0543, rest 0.0319 -> 0.0295 (same patients both sides). Invasive benchmark
  unchanged: MAD on the same 13 sites 0.0938 -> 0.0941, no site moved > 0.009.
- **Case BCs** (`--bc-json`, `coronary1d/case_bc.py`): the outlet IS SimVascular's
  coronary BC -- the circuit reduces to SV's (q, p, b) coefficients with b1 = Cim*Rv,
  matching cort.dat (0068: 1.05581, 0074: 1.46189); on 0074 the 1D outlet flow follows
  SV's exact periodic solution within 0.2% nrmse at all 9 outlets.
- **Parallel slicing**: output bit-identical (svCoronaryNormal, VMR 0068, benchmark P1);
  svCoronaryNormal 93.5 s -> 31.2 s (interleaved, 2 runs each); peak memory 2.7 ->
  4.5 GB with 9 workers.

**To do, in order:**
1. **Replace the mass-imbalance validity check -- REQUIRED before trusting results.**
   `ffr.result_problems` refused a run over 15% imbalance, and that was what caught
   broken geometry (flared, overlapping junctions). With end_flux_correction the
   imbalance is ~0 by construction, so the check can never fire: benchmark P4 (LM 1.9
   mm), refused before, now shows FFR **0.995 against invasive 0.82** with no warning.
   Needs a geometry-based check (junction flare / child radius vs parent, segment
   shorter than its junction zones) that refuses P4 and passes the 14 VMR patients and
   svCoronaryNormal. Also: VMR 0176 predict now trips the 1.10 ratio limit (1.11; its
   error is unchanged, 0.183 -> 0.182) -- look at it with the new check.
2. **Tests for the four new features** -- none were added: case_bc (loader errors,
   pairing refusal, Pim curve), inlet_csv, end_flux_correction (segment conserves mass
   on an analytic tree; Python == Rust), parallel slicing (== serial on a small mesh;
   the serial fallback has never run).
3. **Make the SimVascular comparison reproducible**: commit the SV -> case-BC converter
   and one complete case. The test case (`cases/0066`) is not in the repo. The VMR
   project BC files cannot stand in: their implied mean flows (p/Rtot) differ up to
   2.6x from the published 3D results, so those results were run with other BCs.
4. Cap the slicing workers by memory, not only by cores (8 GB machines).

### Session 2026-12-07 (a) — solver checked against 3D pressure + flow

`tools/compare_3d_full.py` compares the pipeline with a VMR 3D result: it integrates
3D velocity over every outlet cap (true flow split, closes to <1%), samples the 3D wall
pressure along each extracted centreline, and solves the 1D tree with the 3D flows and
inlet pressure imposed ("matched3d"). Two cases: 0171 and 0069 hyperemic FSI (both
Kawasaki disease; `--stl result` extracts the 3D mesh itself -- 0069's project STL has
fewer outlets than its simulation mesh).

- **Fixed for extracted geometry** (`params.MEASURED_GEOMETRY`, used by the viewer's
  FFR, Params defaults unchanged): mean |FFR error| 0.125 -> 0.050 (0171), 0.088 ->
  0.022 (0069); FFR > 1 from 1.158 to 1.011. Causes found: measured-profile ripple ->
  standing pressure waves; steep aneurysm outflows under-resolved at 2 mm cells
  (pressure ROSE 23 mmHg along a narrowing analytic vessel; now refined); Poiseuille
  friction too low (zeta=9 used). Details and ablations in `params.py`.
- **Flow rule is the dominant remaining error**: per-terminal 0.55 mL/s gave 2.3-3.6x
  the 3D hyperemic coronary flow, calibre 0.57-0.83x. Not calibrated: two patients
  disagree, and VMR's flows are tuned BCs, not measurements. A normal-calibre patient
  (0171) reads 0.73-0.96 in 3D with 9/18 vessels <= 0.80, so "a normal tree reads ~1.0"
  is NOT a valid acceptance criterion.
- **Kt not recalibrated**: with flows matched the residual bias is +0.010 / -0.023,
  nothing for Kt to absorb; these trees have no severe stenosis to constrain it.
- **Mass imbalance still 12-19%** on these trees. Tried and rejected (each measured):
  `conservative_smooth`, a staircase of flat segments, refining only the steep stretch,
  flat segment-end cells (balanced mass to 0.2% but added a false 5 mmHg drop). The
  remaining fix is a source-term-aware characteristic update at segment ends.

Next: more VMR 3D cases (non-KD, with real stenoses) in the error table before any flow
or Kt calibration; then the segment-end characteristic update.

### State in one paragraph

The solver is verified against algebra (`pytest`) and runs ~100x faster through the
native Rust time loop (`../coronary1d_rs`). An STL → tree pipeline exists and is
round-trip-tested. Real anatomy from the Vascular Model Repository (VMR) extracts and
solves. **The open question is accuracy on real anatomy**, and the first waveform-level
comparison against a 3D SimVascular result (2026-12-05, below) says it is not there yet.

### What was done in the last session (2026-12-05) — not yet written up elsewhere

1. **Coronary outlet ported to the native solver.** `outlet_model='coronary'` (RCRCR +
   intramyocardial pressure, Step 5) now runs in Rust as well as Python
   (`coronary1d_rs/src/main.rs`, `bridge.py`). Parity with the Python path:
   **identical**: max |ΔFFR| 2.3e-14 on `examples/tree_44.json` at hyperemia, same cycle
   count, 51.5 s → 0.6 s (checked 2026-12-05 during the handoff).
2. **Mass-conservation defect found in the 3-point filter** (`Params.smooth`). Full
   numbers in the comment in `coronary1d/params.py` (search "NOT MASS CONSERVING").
   Short version: mean flow should be constant along a segment and is not. Inlet vs
   outlet mean flow differs by **19.2%** on `svCoronaryNormal` at the default
   `smooth=0.05`, but only ~1.2% on synthetic trees, which is why no test caught it.
   Junctions conserve exactly; the loss is inside segments, at nodes next to the pinned
   segment ends. It is **not fixed**: `smooth=0` is unstable on real geometry. Diagnostic:
   `coronary1d_rs/diag_mass.py`.
3. **First waveform comparison against 3D CFD** — `coronary1d_rs/compare_sv.py` on VMR
   `0069_H_CORO_KD` (SimVascular FSI, hyperemia). Both sides used the same STL and the
   same coronary outlet parameters (read from the project's `cort.dat`). Result
   (`../docs/figures/_sv_vs_1d_matched.png`):
   - **LCA (`lca_br1`)**: systolic pressure peak ~84 vs 94 mmHg; diastolic decay matches.
     Flow peaks at about the right time, but ~35% too high (2.9 vs 2.1 g/s).
   - **RCA (`rca_br1`)**: systolic pressure matches, but the 1D model drops to ~45 mmHg
     in early diastole where 3D holds ~60. **Flow is ~3x too high across the whole
     cycle** (peak 3.6 vs 1.1 g/s).
   - An earlier run (`_sv_vs_1d_inflow.png`) also showed a deep dicrotic dip at 0.2 s that
     3D does not have. The matched run reduced it but did not remove it.
4. `stl_viewer.py` gained a "waveforms" view mode (`docs/figures/_ui_waves.png`), and
   `vmr0069`, `vmr0171` and `vmr0250` were re-extracted and solved through it
   (`trees/_v_*.json`, each carrying its extraction `_args`).

**Not recorded:** the exact `compare_sv.py` command and flags behind
`_sv_vs_1d_matched.png`. The tree was most likely `trees/vmr0069_cmp.json`, but that is
inferred, not recorded. Re-derive it, and record the command this time:
```
cd coronary1d_rs
python compare_sv.py ../coronary1d/trees/vmr0069_cmp.json \
    ../coronary1d/vmr/0069_H_CORO_KD sv0069_waves.json --sv-pim --sv-inflow --out cmp.png
```
(`--sv-flow-inlet`, `--sv-ostium`, `--sv-pim` and `--sv-inflow` are the matching
knobs. `--sv-ostium` needs `sv_waveforms.py --probe`, which needs the full 3D results
archive. Fetch it with `tools/fetch_vmr.py 0069_H_CORO_KD --results 3D_FSI_HYPER_VTP`.)

### Next actions, in order (2026-12-05 -- SUPERSEDED by "Open, in order" above)

1. **Explain the RCA 3x flow excess.** A uniform 3x across the cycle is a flow-split /
   resistance problem, not a wave-propagation one. Check in this order: (a) the
   per-terminal resting flow `compare_sv.py:map_caps` derives from `cort.dat` against the
   mean flow 3D actually delivers to each cap (`sv0069_waves.json`); (b) the cap→terminal
   mapping (nearest centroid, so a wrong match is silent); (c) `pim_scale` for right-sided
   vessels (0.30) and the hyperemia factor applied to `cort.dat` resistances that may
   already be hyperemic (see the comment near `compare_sv.py:106`).
2. **Then the early-diastolic pressure dip** in both branches. Likely candidates are the
   `cor_rv_frac=0.55` calibration (see `params.py`; it was tuned for peak-flow lag, not
   pressure shape) and the inlet waveform.
3. **Conservative stabilisation** to replace `Params.smooth` (flux-form artificial
   viscosity that also corrects the pinned ends), then re-measure with `diag_mass.py`.
   Required before trusting proximal flows on extracted geometry. Regenerate
   `tests/baseline_ffr.json` only if it moves, and say why.
4. **False lesions on healthy anatomy** (§3d/§3e below) are still unresolved:
   `svCoronaryNormal` (true FFR ≈ 1.0) reads down to 0.81 with 22 invented lesions.
5. Only then: Step 7 (calibrate `Kt` against 3D) and an error table over several VMR
   cases. That table is "Step 3 done".

### Data not included in the handoff (re-downloadable)

- Full VMR archives (~600 MB). `tools/fetch_vmr.py` fetches them; no login is needed.
  The handoff keeps only the 0069 boundary-condition files `compare_sv.py` reads, under
  `vmr/0069_H_CORO_KD/`, and the extracted 3D waveforms in `coronary1d_rs/sv0069_waves.json`.
- Sweep/A-B scratch outputs and old figures (`stl/_sweep`, `trees/_sweep`, `_ab_*`).
- Synthetic STLs that `tools/tree_to_stl.py` regenerates (e.g. `stl/tree44_full.stl`).
  Its ground-truth JSON is kept.
- Tree JSONs keep an absolute `_source_stl` path from the original machine. That is
  provenance, not a dependency. The STLs themselves are in `stl/` (plus
  `svCoronaryNormal.stl` in the project root).

---

## 1. Status: what works, what doesn't

### ✅ Working — verified, leave alone

| component | evidence |
|---|---|
| **PDE core & conservation form** | well-balanced taper source term rederived by hand, matches `solver.py:51-55` term for term including the −2/3 coefficient. This is the piece most hand-rolled 1D codes get wrong. |
| **Tube law** | Olufsen law; same material model svOneDSolver uses (`cvOneDMaterialOlufsen`). Differs in form from Itu Eq. A5 but by only **0.14 mmHg** at physiological strain (ε ≈ 1.3%). Immaterial. |
| **Lesion pressure-drop model** | Young–Tsai, `Kt = 1.52` — *identical* to svZeroDSolver's expansion resistance. Plus an **integral** excess-loss formulation (`∫(1/r⁴ − 1/r_ref⁴)dx`) that is better posed than both Itu's tuned constants and SimVascular's single area-pair sampling. |
| **Excess-loss bookkeeping** | PDE keeps the healthy taper through the lesion; lumped element adds only the excess. No double counting. Verified. |
| **Numerics** | ±0.008 FFR across `smooth`, `cfl`, `dx`, junction form. Converged on every tree tested, 3 cycles. |
| **Calibration chain** | Murray split + resistance from mean pressure + 0.24 hyperemia → **CFR 4.02** (target 4.17). Matches the recipe in the deployed system from Guo et al. 2024. |
| **Lesion spatial resolution** | Full 200-point radius profile, serial lesions native, continuous pullback curves. **Better than every open-source solver surveyed.** |
| **Verification methodology** | `tests/validate.py` asserts against closed-form solutions, not regression snapshots. Correct approach. |
| **Tree generator** | Faithfully implements Itu et al. Table 1 generation ranges. |

### ❌ Not working — ranked by measured impact on FFR

| rank | gap | measured cost |
|---|---|---|
| **1** | **No geometry extraction.** No code turns a 3D surface into centerline + areas. | ±10% throat radius = **0.114 FFR spread**, flips the clinical call |
| **2** | **No real-anatomy validation.** Only synthetic trees you generated yourself. | unquantified — that *is* the problem |
| **3** | **No external/intramyocardial pressure.** `p_ref` is constant; no `p_ext(t)` exists. | hyperemic CV 0.167 vs ~0.5 real; peak flow 22 ms *before* peak Pa (phase-inverted) |
| 4 | Lesion constant `Kt` fixed at a 1973 axisymmetric rigid-tube value | `Kt` 1.0↔2.0 = **0.072 FFR spread**, flips the call |
| 5 | `C` not recalibrated at hyperemia → τ collapses 0.50 s → 0.058 s | outlet degenerates to a pure resistor |
| 6 | Total coronary flow is a manual input | Guo et al. derive it from **ventricular wall volume** — free from the same CT |
| 7 | `inlet.csv` waveform shape discarded (`run_ffr.py:30-33`); file is 51.9% systolic, atypical | the discarded shape is what would fix gap 3 |
| 8 | `r1_cap` can clamp silently, altering achieved hyperemia ratio | latent; didn't bind on tree_1 |
| 9 | No JSON schema; CLI/GUI config logic duplicated and already drifted | maintenance |
| 10 | `validate.py` is a script, not pytest — can't run one check | workflow |

---

## 2. The plan

Each step states **why it exists** and **what "done" means**. The order is not preference —
it follows the measured impact table above, and each step creates the justification for the
next.

### Step 0 — Freeze the baseline
**Why:** Steps 4–5 change the pressure field. Without a frozen reference you cannot attribute
a later FFR shift to the right cause — and with a ±0.008 noise floor, small shifts are
ambiguous by default.

Record FFR for every tree in `examples/`. Port `validate.py` to pytest keeping the analytic
assertions. Add the `r1_cap` clamping assertion (gap 8). Add JSON schema validation (gap 9).

**Done when:** pytest green, baseline FFR table committed.

### Step 1 — Verify the solver against svZeroDSolver
**Why:** Two reasons. (a) It closes the "is my solver correct?" question with evidence
independent of my analysis — svZeroDSolver implements *the same lesion model with the same
constant*, written by another team. Two independent implementations agreeing is real
verification. (b) **It is also the decision experiment for "should I just use theirs."** If
it reproduces your FFR within ~0.01 including diffuse and serial lesions, your extra
resolution is illusory and you should switch. If it diverges there, you've empirically
earned the right to keep your solver.

**Done when:** a table of your FFR vs theirs across all example trees, with the diffuse and
serial-lesion cases called out separately.

### Step 2 — Build the geometry pipeline, entry point = STL

**The input contract is a surface mesh (STL / VTP), not a CT volume.** If a segmented surface
already exists, consume it directly — no DICOM handling, no segmentation network, no U-Net.
This is a deliberate scope cut and it costs nothing: the Vascular Model Repository ships
surfaces, so **Step 3's validation data arrives in exactly the format Step 2 consumes.**
Segmentation stays out of scope until there is a reason to add it.

**Why this step:** Rank-1 error source, and it does not exist. The cost is mechanistic, not
bad luck: viscous loss scales as `1/r⁴` and `kt ∝ (A_ref/A_min − 1)²`, so a 10% throat error
propagates to roughly 60% in the dominant pressure-drop term. Also: most of this is already
built by SimVascular, so you're integrating, not inventing.

#### 2a — STL preflight (do not skip; these fail *silently*)

An STL is unstructured triangle soup with no metadata. Five checks, each of which can destroy
FFR without raising an error:

1. **Units.** STL carries no units. It may be mm, cm or m; your tree JSON is cm. Require an
   explicit unit flag, then *verify it physically*: a coronary root radius must land in
   **1.5–3.5 mm**. If you compute 0.15 mm or 15 mm, the units are wrong by 10×. Assert this —
   a silent 10× scale error would propagate through `1/r⁴` and produce confident nonsense.
2. **Vertex merge.** Classic STL duplicates every vertex per triangle, so the mesh has no
   topology. Merge coincident vertices (`trimesh` with `process=True`) *before* anything
   topological — skeletonisation and slicing both need real connectivity.
3. **Watertight / manifold.** Coronary surfaces are typically non-manifold at bifurcations,
   which breaks every skeletoniser. Repair with `pymeshfix`; assert `is_watertight` after.
4. **Cap and root detection.** A raw STL does not say which opening is the ostium. Find the
   planar boundary loops (the caps), then identify the inlet — either by a seed point you
   supply or by picking the largest cap. VMTK centerline extraction needs explicit
   source/target points, so this is a prerequisite, not a nicety.
5. **Resolution at the throat.** If the surface was decimated or smoothed, the lesion may have
   been smoothed away. Per *Intuition 1*, throat accuracy **is** FFR accuracy — so triangle
   edge length at the narrowest point is a first-class quality gate, not a cosmetic concern.
   Reject or flag meshes too coarse to resolve the lesion.

#### 2b — Surface → tree JSON

`trimesh` + `pymeshfix` (preflight above) → VMTK centerlines + branch/junction graph →
**perpendicular plane slicing for area** → robust taper regression (quantile/RANSAC per
branch, Murray-regularised across bifurcations) replacing the current linear end-to-end
baseline → your tree JSON.

**Non-negotiable:** `r_eff = √(A_perp/π)` from slicing. **Never** maximal-inscribed-sphere
radius. SimVascular measured MISR underestimating area *by more than a factor of two* at a
cap, and it is only a lower bound in non-circular vessels — worst exactly at eccentric
lesions, where the error is quadratically amplified.

**On naming:** an STL yields an unlabelled graph, not `LAD`/`LCx`/`RCA`. That is fine —
nothing in the solver requires anatomical names. `geometry.py`, `network.py` and `ffr.py`
treat `name`/`parent` as arbitrary strings, so auto-generated IDs (`root`, `root_b1`,
`root_b1_d1`) work unchanged. Anatomical labelling is a separate, harder problem; defer it
until a clinician needs to read the output. Only `par.terminal_flows` overrides and
`plots.py` legends care about the names cosmetically.

**Done when:** an STL round-trips to an FFR number with all five preflight assertions passing,
and the ±10% radius sensitivity becomes a measured error bar on real anatomy rather than a
synthetic probe.

#### 2c — Status as of 2026-12-03

**Working and validated.** `tools/tree_to_stl.py` synthesises a mesh plus ground truth;
`tools/stl_to_tree.py` extracts; `tools/roundtrip_test.py` scores the whole chain. On the
RCA subtree of tree_44 the round trip gives **max |ΔFFR| 0.040** (geometry: throat 1.069 vs
0.979 mm, DR 49.3% vs 53.1%), with the residual dominated by throat resolution at 0.15 mm
voxels — exactly the sensitivity §5 identified as rank 1.

Settled on the way, each measured rather than argued:
- perpendicular slicing beats MISR **only for eccentric lesions** (+4.5% vs −33.9%); on a
  circular lesion MISR is better, so the case rests entirely on plaque being eccentric
- the solver needs `taper_grad_len=2e-3` for measured profiles, and pre-smoothing the
  profile instead cannot work (no window fixes both healthy vessels and the lesion)
- `geometry.py` now accepts `reference_radius_profile_cm`, because its linear end-to-end
  baseline is unusable once junction trimming puts a lesion on the first sample
- junction regions must be excluded and then **refilled from the reference**, not dropped
  (dropping cost 30% of vessel length)
- the healthy reference must be constrained non-increasing

**Still open.**
- *Multi-body:* implemented (one tree per connected component, as in a real segmented
  STL). Mechanically correct — 3 bodies → 3 roots, passes `validate_tree`. But the
  3-root *synthetic* mesh has branches that collide and fuse at 0.18 mm voxels, giving a
  67 mm vessel and a spuriously split RCA. That is a `layout()` limitation in the test
  fixture, not an extraction bug; it needs collision-aware branch placement before the
  full-tree round trip means anything.
- *Spur threshold:* spurs of 1.5–3 mm survive pruning, become branches, then get dropped
  for having no measurable sections — leaving a spurious 1-to-1 chain that splits a real
  vessel in two. Needs a radius-scaled threshold rather than the fixed 1.5 mm.
- *Murray regularisation:* `murray_check()` reports disagreement but does not apply it.
  Applying it needs a trustworthy per-child anchor, which is the ambiguity itself.
- *`--refine`:* the minimum-area tangent search is untested on branching geometry.
- *Real anatomy:* everything above is synthetic. Step 3.

### Step 3 — Validate on real anatomy
**Why:** You cannot improve what you cannot measure, and today you have no idea how accurate
this is on a real heart. This step also **hands you the 3D oracle for Step 7** — the Vascular
Model Repository releases 3D solutions alongside the geometries, so you never need to run 3D
CFD yourself.

Pull coronary models from vascularmodel.org (real geometry, boundary conditions tuned to
in-vivo measurements, coronary RCRCR + Pim outlets, 3D results included).

**Also settle `junction_pressure` here.** Changed `'static'` → `'total'` on 2026-12-03 on
physical grounds: `'static'` assumes the junction kinetic-energy difference fully
dissipates, real bifurcations lose only ~10–50% of it, and stenosis junctions were already
coupled by total pressure — so `'static'` left the model mixing two conventions. **That
consistency argument is the entire basis for the change.**

The original motivation — that it would fix the unphysical FFR > 1 — **was measured and
failed.** `'static'` gave one vessel above 1.0; `'total'` gives two, and the worst case got
worse (1.0020 → 1.0065). The cause is a mismatch at the *inlet*, not the junctions: `pa` is
imposed as static pressure while `'total'` junctions conserve static + kinetic, so net
deceleration from ostium to terminal converts kinetic head back to static. A principled fix
is to impose `pa` as total pressure, or to add junction losses — not to pick a junction
convention. And FFR slightly above 1 may not be an error at all: widening vessels do recover
pressure, and measured FFR occasionally exceeds 1.

Measured effect of the switch across 70 vessels: mean |ΔFFR| 0.0029, max 0.0214, 3 vessels
beyond 0.01 — **all lesion-free**; the decision-relevant lesions moved by ≤0.0002.
Second-order either way.

**So the choice remains reasoned, not proven**, and SimVascular chose the opposite. Run both
conventions against the 3D references and let the data decide.

**Done when:** you can state an error distribution against 3D on real coronary anatomy, and
`junction_pressure` is settled by measurement rather than argument.

#### 3a — Progress 2026-12-03

**Data access solved.** No login needed:
`https://www.vascularmodel.com/svprojects/<NAME>.zip`, indexed from
`SimVascular/vascularmodel` on GitHub (`dataset/dataset-svprojects.csv`). 633 models, **87
coronary** — 22 CAD, 24 healthy, 27 Kawasaki, 14 vein-graft disease. Small ones are ~0.5 MB
(geometry only), large ones ~350 MB (with images). Tools: `fetch_vmr.py`, `vmr_to_stl.py`.

**Units are mm, not cm** for 0250_H_CORO_CAD (extent 106 x 61 x 86). Confirmed by printing
rather than assuming — cm would make the tree a metre across.

**Five defects found by real data that 17 synthetic trees never exposed:**

1. **`geometry.py` produced a negative stenosis position** — the margin was a fixed `3*dx`,
   which goes negative on any vessel shorter than `6*dx` (12 mm). That gave a segment of
   negative length and a **negative solver time step**. Synthetic vessels are all >= 15 mm;
   real extracted branches are routinely 1-10 mm. Fixed, plus `Solver` now raises a located
   error instead of marching with `dt < 0`.
2. **`to_2D` transform inverted** — the containment test failed on **388 of 388** slices, so
   every lookup silently fell back to nearest-polygon. Harmless on single-lumen sections,
   wrong wherever a plane also cuts a neighbouring branch.
3. **Missing `rtree`** — an optional trimesh dependency, absent, so `polygons_full` raised
   on multi-polygon sections. A bare `except` hid it as a silent 50-85% slice failure rate.
   Slice success went 132/878 -> 878/878 once installed.
4. **Spur pruning destroyed real branches** — a 1.5 mm threshold collapsed an entire tree
   into one 201 mm path. Default is now 0 (off); short branches are instead dropped
   downstream with their children re-parented.
5. **Savitzky-Golay undershoot** produced r = 0.018 mm from inputs no smaller than 0.05,
   i.e. a fake 97.8% lesion. Now floored at the validity threshold.

**3D reference solutions are obtainable too** — a nested path, unlike the flat projects:
`https://www.vascularmodel.com/svresults/<MODEL>/<MODEL>_<SIM>.zip`. 99 coronary result
rows. Most are 0.5–6 GB, but several hyperemic surface results are tractable
(`0171_H_CORO_KD_3D_FSI_HYPER_VTP` is 32 MB). Each archive carries
**`average_result.vtp`** — already cycle-averaged, which is the quantity FFR is defined
on — with a `pressure_avg_mmHg` field. `tools/compare_3d.py` reads it.

**Reference FFR measured on a real patient** (0171_H_CORO_KD, hyperemic FSI):
`FFR_3D` ranges **0.723–0.971**, 6 of 20 vessels at or below 0.80, decreasing
monotonically with generation depth. Physiologically sensible — the oracle works.

**Reference taper fixed three ways**, each needed:
exponential (log-space) reference instead of a straight line; truncation at clinical
calibre (0.75 mm radius, keyed on the *measured* profile and only where it stays
sub-calibre, so a focal lesion that recovers is preserved); and a resolution floor at
0.2 mm set by mesh triangle size. Together these took the worst fake lesion from
93.9% DR down to 78.1% and the tree's FFR from an absurd 0.061 into a plausible range.

**Units vary between models** — 0250 is in mm, 0171 in cm. Always confirm via the
preflight extent print; never assume.

**A real patient solves cleanly end to end.** 0250_H_CORO_CAD, 12 vessels, hyperemia:
converged in 3 cycles, 17 min, ringing 0.001 mmHg, **FFR 0.294–0.991 with 6 of 12 vessels
at or below 0.80**. Compare the first attempt before the geometry fixes: 0.061–0.9996 with
9 of 15 below threshold. So the pipeline runs, converges and gives a largely sensible
answer on real anatomy — but see the caveat below, it is not yet trustworthy.

#### 3a-ter — RESULT with matched boundary conditions (2026-12-03)

0069_H_CORO_KD carries its own BC files, so the 1D side can adopt the exact outlet
conditions the 3D FSI simulation used (`tools/vmr_bcs.py` parses `solver.inp`, the
`.svpre` surface map, `rcrt.dat` and `cort.dat`; `solve_extracted.py --vmr-bcs` maps each
terminal to its nearest cap and prescribes that outlet's flow).

```
root0 (lca_br1)   FFR_3D 0.8430   FFR_1D 0.8789   +0.0359
root2 (rca_br1)   FFR_3D 0.9166   FFR_1D 0.8499   -0.0667

mean |error| 0.0513   max 0.0667   rms 0.0535   agreement on the 0.80 call 2/2
```

**~0.05 FFR against a 3D reference on real patient anatomy.** For scale, a commercial
CT-FFR system reports R = 0.68 and 82% accuracy against invasive FFR (Guo et al. 2024).

**Caveats, which are large.** n = 2 vessels on one patient; Kawasaki disease rather than
atherosclerotic CAD; the third coronary tree was dropped for aortic contamination; and
the `rca_br1` cap mapped 7.4 mm from the vessel end. This demonstrates the pipeline is
sound end to end — it does not establish an accuracy figure.

**NOT REPRODUCIBLE (found 2026-12-04).** The extraction flags behind this result were
never recorded. Re-running `stl_to_tree.py stl/vmr0069.stl --units cm` with defaults gives
**13 vessels at aorta scale** (radii 5–9 mm, one reaching 111 mm) instead of the 2
coronary-scale vessels in `trees/vmr0069.json` (`root0` 32.17 mm, `root2` 26.40 mm,
radii 0.68–2.10 mm). Adding `--max-lumen-mm 2.5` recovers `root0` closely (32.42 mm,
r 0.769–2.094) but yields a 12.88 mm second vessel rather than 26.40 mm, and the body
indices are not stable across runs. So **0.0513 cannot currently be re-derived**, and it
should be treated as unverified until the geometry is regenerated from a recorded command.
Guessing threshold values until the old number reappears would be manufacturing agreement,
not reproducing it.

**Fixed at source:** `stl_to_tree.py` now writes `_source_stl`, `_units`, `_args` and
`_generated` into every tree JSON (`_`-prefixed, so `load_tree` ignores them). Extraction
has ~15 knobs and the result depends on them strongly; an extracted tree must be
self-describing.

**`cort.dat` also supplies real intramyocardial pressure** — mean 33.17 mmHg on the left
coronaries against 9.96 mmHg on the right. That asymmetry (LV wall vs RV wall) is exactly
what Step 5 needs, and it is patient-specific rather than assumed.

#### 3a-bis — The earlier unmatched-BC run, for contrast

Measured on 0171_H_CORO_KD, aorta stripped, 15 coronary vessels, both sides from the
same mesh so there is no registration error:

```
mean error +0.0346   mean |error| 0.0904   max 0.2136   rms 0.1131
correlation 0.302    agreement on the 0.80 call: 8/15 (53%)
```

**Bad — and the error structure says it is not geometry.** The two worst vessels are both
*negative* on *proximal, high-flow* branches (−0.214 at 6.87 mL/s, −0.160 at 4.33 mL/s):
too much pressure drop, which is what misallocated flow looks like, not what wrong radii
look like.

**The run is confounded by boundary conditions.** The 3D reference is an FSI simulation
with patient-tuned RCRCR + intramyocardial-pressure outlets. The 1D side used generic
assumptions — Murray split, 0.55 mL/s per terminal (a guess), `hyperemia_factor` 0.24
which `r1_cap` then clamped to 0.312 on all 8 terminals. So this compares *generic BCs
against patient-specific BCs*, and mostly measures that difference.

**To make it a real test of the geometry pipeline**, the 1D side must inherit the 3D
simulation's own outlet parameters. Those live in the SimVascular project
(`svZeroD_interface`/BC files) — not in the 0171 project zip, which was empty of
geometry, so a model whose *project* carries the BCs is needed. Until then this number
bounds nothing about geometry accuracy.

#### 3c — svCoronaryNormal.stl: the first real-anatomy case with a KNOWN answer (2026-12-04)

A SimVascular healthy-coronary mesh (user-supplied, repo root). It is the best-quality
input tested: watertight, 520k faces, **36,669 slices with 0 failures**, and — crucially —
its name states the ground truth, **FFR should be ~1.0 everywhere**. Neither VMR patient
offered that.

`--units cm --pitch-mm 0.2 --max-lumen-mm 3.0` (units are cm: extent 104.8 x 93.3 x
130.5 mm; mm would have given a 10.5 mm "heart", silently 10,000x in resistance).

Masking matters enormously here — the mesh includes an aortic root at r 13.2–14.0 mm:

```
                      no masking            --max-lumen-mm 3.0
worst fitted ref        393.4 mm               2.48 mm
Murray disagreement     +4616%                 +16%..+77%
vessels            16, two garbage        15, all 0.68-2.18 mm, TWO coronary trees
```

**Result: 0/15 vessels at or below 0.80 — no false positive on the clinical call.**
Converged in 3 cycles / 548 s, ringing 0.003 mmHg.

**But the false-lesion defect is now quantified on real anatomy.** 22 lumped lesions were
detected in a healthy model, and FFR against the expected ~1.0:

```
mean |error| ~0.073   max 0.190 (root0_b1_b2, FFR 0.8103)
worst detected "lesions": DR 51%, 40%, 30%, 30% -- none of which should exist
```

The worst vessel sits **0.01 from a false positive**, so passing the threshold here is
marginal, not safe. Two contributions cannot be separated without patient data:
1. **False lesions from the reference-taper fit** — the known failure where a vessel
   spanning several true generations tapers naturally and the fitted reference reads it as
   disease. This is the same mechanism that produced FFR 0.061 on 0250.
2. **A generic flow assumption** — 0.55 mL/s per terminal x 9 terminals = 4.95 mL/s at
   rest, not patient-specific. Too much flow inflates every pressure drop.

**This supersedes the unverified 0.0513 as the most meaningful real-anatomy number**, since
it rests on a stated ground truth and a reproducible command rather than on lost flags.

#### 3d — False lesions on a healthy mesh: THREE hypotheses tested, none fixes it (2026-12-04)

`svCoronaryNormal.stl` reports 22 lesions up to DR 51% where the truth is zero. Diagnosed
with `tools/diag_false_lesions.py` and `tools/diag_reference_fit.py`:

**The shape of the defect.** The fitted reference sits above the lumen over *half* each
vessel — `ref/meas` median up to **1.211**, max **2.028**. A genuine focal lesion would
have `ref/meas ≈ 1` nearly everywhere with a spike at the throat. So the baseline is
wrong, not the measurement. Only 6 of 22 sit near a vessel end (junction-refill
artefacts); the other 16 are mid-vessel.

**Hypothesis 1 — the reference fit is too tight.** `robust_taper_log` rejects points more
than `band=0.02` (±2% in log space) below the line and refits, pinning the fit to the
widest proximal wall. Tested five strategies offline against both failure directions:

```
strategy            false lesions   maxDR%     synthetic maxDR% (sensitivity)
global (current)         24          50.6             74.1
global band=0.12         16          48.0             73.7
running w=8              17          46.7             65.1   <- erodes real lesions
running w=12             25          53.2             70.2
running w=20             29          56.8             74.6
```
**Rejected:** max DR stays 47–57% under every strategy, and the only variant that reduces
false DR also blunts real ones.

**Hypothesis 2 — require RECOVERY (a stenosis narrows then widens; taper does not).**
Measured separation is real but incomplete: healthy dips median recovery **0.22**,
lesion-bearing **0.70**. At a 0.50 threshold it removes 10 of 13 false dips.
**Rejected as a blanket rule:** a stenosis at a vessel's *distal end* cannot recover within
its own vessel, so this trades false positives for false NEGATIVES — the worse error
clinically. Worth revisiting as a *weighting*, not a gate.

**Hypothesis 3 — undetected side branches merge generations, so natural step-downs read as
one long decline.** Re-extracted with `--min-lumen-mm 0.4 --min-vessel-mm 1.0`:
**17 branch paths, identical to before**, and maxDR unchanged (50.7, 40.3, 30.3…). The
missing branches are not being filtered downstream — **they are absent from the skeleton**,
so this is a voxel-resolution or source-mesh limitation, not a threshold.
**Rejected.**

**They also cost 7x the solve time, which makes this a performance bug too.** `geometry.py`
cuts a segment at every lesion, and `dt` is set by the smallest cell anywhere (CFL), so
false lesions fragment the mesh and tax the whole run:

```
                     lesions  segments  min seg   dxn min    dt       steps/cycle  nodes
extracted svCoronary    23       38     2.09 mm  0.523 mm  13.7 us     65,827       384
generated tree_44        2       12     8.46 mm  1.410 mm  36.3 us     24,819       145
```

2.7x the steps on 2.6x the nodes — that is the 548 s solve against ~70 s for a generated
tree, and it is why the GUI feels broken rather than slow. Fixing lesion detection would
make the solve ~7x faster *and* more accurate, so the two complaints share one root cause.

#### 3e — The wobble is REAL, and every speed knob costs accuracy (2026-12-04)

**The premise behind "false lesions" was wrong.** It rested on the filename saying
*Normal*. `tools/diag_radius_crosscheck.py` measures the radius a second, independent way
-- inscribed distance from the centerline to the surface, which uses no tangent and no
sectioning -- and on exactly the vessels reporting lesions the two agree:

```
root0_b1_b2 corr 0.94   root1_b1_b1_b2 0.93   root1_b1_b2 0.90
root0_b1_b1      0.88   root2_b2       0.74   root2_b3    0.68
```

So the +-25% radius oscillation is **genuine geometry in the mesh**, not a slicing
artefact, and the extraction reports it faithfully. Hypotheses 1-3 above were all chasing
a measurement error that does not exist.

Also ruled out: the narrowings do **not** sit at bifurcations (21 of 23 are on TERMINAL
vessels with no child branch; median distance to a junction 26.3 mm against 23.8 mm for
random positions), so the "step-down after a side branch" explanation fails too.

**Three speed knobs were tried and all three REVERTED**, each because it degraded the one
real case with a known answer (healthy ⇒ expect FFR ≈ 1.0, 0 vessels below 0.80):

```
pitch 0.2, min-vessel 2, thr 0.10   FFR 0.816..0.999   0/16 below 0.80   <- kept
pitch 0.3, min-vessel 2, thr 0.10   FFR 0.755..0.974   6/15 below 0.80
pitch 0.3, min-vessel 6, thr 0.10   FFR 0.755..0.965   4/13 below 0.80
pitch 0.3, min-vessel 6, thr 0.30   FFR 0.578..1.066   3/13 below 0.80, one ABOVE 1.0
```

- **pitch 0.3** (3.4x cheaper): at 0.3 mm a 0.7 mm-radius distal vessel is ~2 voxels across
  its radius. Six false positives.
- **min-vessel 6 mm** (1.4x): dropping the 2.09 mm stub that pins dt also re-roots its
  children. Four false positives.
- **sten_min_dr 0.30** (4.9x, and it kept all 16 carved synthetic lesions and left the
  committed baseline untouched across 61 tests): raising the threshold does not remove a
  narrowing, it moves it out of the lumped Young-Tsai element into the PDE mesh, which
  resolves the real 1/r^4 loss and charges MORE -- plus an unphysical FFR > 1 from kinetic
  recovery through the converging-diverging section.

**The lesson: on this geometry, solver cost and accuracy are the same dial.** Every
cheapening either coarsens the throat or moves loss between models. The extraction
speedups (local sectioning, Euclidean dilation) were free because they are numerically
exact; none of the solver-side ones are.

**Status: unresolved, and deliberately not papered over.** Three plausible causes are now
ruled out with measurements, which narrows the search, but no fix ships. The remaining
candidates are (a) the perpendicular-slice area itself being biased on curved distal
vessels, and (b) these tapers being genuine, in which case the *detector's* premise — that
a healthy coronary follows one log-linear envelope per extracted segment — is simply wrong
for vessels spanning this length.

`svCoronaryNormal.stl` should stay the regression case: every lesion it reports is false by
construction, so any future fix has an unambiguous score.

#### 3b — What is NOT done

- **The actual comparison.** `FFR_3D` is measured and `FFR_1D` is computable, but they
  have not been put side by side, so the error distribution that defines "Step 3 done"
  does not exist yet. Two obstacles: (a) VMR coronary models include an **aortic root
  stub** (radii 7–8.8 mm in 0171), which the solver would treat as a coronary and
  mis-calibrate; the coronary subtree must be isolated first. (b) Solves on real trees
  are slow — see below.
- **Cost: halved, still ~7x the synthetic trees.** Was ~323,000 steps per cycle against
  ~23,000; now 161,730 after capping `min_cells` on short segments (`network.py`,
  baseline-verified unchanged).

  Cause measured rather than guessed, and two of my guesses were wrong. Dropping the
  shortest *vessel* changed `dt` by nothing — the limiter is the **segments
  `geometry.py` cuts at each lesion**: `margin = min(3*dx, 0.25*L)` turns a 3.33 mm
  vessel into a 0.83 mm segment. And wave speed plays no part: `c0` at the limiting cell
  is 13.5 m/s, the same as the synthetic tree's 13.1, not the ~28 m/s I assumed for thin
  vessels.

  What remains is inherent to a 0.83 mm segment existing at all (`dxn` 0.277 mm vs
  1.76 mm synthetic). Closing the rest means not emitting a lumped lesion in a vessel too
  short to host one.
- **`r1_cap` clamps on every real terminal** (achieved hyperemia 0.312 vs 0.240 requested)
  because thin distal vessels have high `Zc`. The Step 0 guard caught it. Needs `R1`
  capped against the *hyperemic* total rather than the resting one.
- **Murray disagreement** up to +171% at some junctions.
- **At least one spurious severe lesion survives.** In 0250, `t0_b2_b2` still reports
  DR 78% dropping 46.8 mmHg and FFR 0.294, on a 79 mm path that spans several true
  generations. The exponential reference and calibre truncation improved it (93.9% -> 78%)
  but did not remove it, and it distorts the whole flow split — that branch carries
  0.5 mL/s against the other root's 8.2. **Until this is resolved the extracted FFRs
  should not be believed**, which is why no accuracy claim is made above.
- **Two patients, neither ideal**: 0250 (CAD, no 3D reference available) and 0171
  (Kawasaki with aneurysms and an aortic stub, 3D reference available). No single case
  yet has both good geometry and a reference.

### Step 4 — Cheap calibration fixes
**Why:** Small, independent, and doing them before Step 5 means Step 5's effect isn't
confounded by them. **Scope shrank on inspection — two of the three original items were
based on wrong or unachievable premises.**

**4a. `r1_cap` against the hyperemic total — DONE.** `R1 = min(Zc, r1_cap*Rtot_rest)` can
exceed the entire hyperemic budget (`0.24*Rtot`), forcing the R2 floor and quietly losing
reserve. Measured on real anatomy: *every* terminal clamped at 0.312 against 0.240
requested — about a quarter of the flow reserve. Now capped against
`r1_cap * hyperemia_factor * Rtot`. `R1 = Zc` minimises wave reflection, but FFR is a
cycle mean and wave effects do not reach it (compliance moves FFR by 1e-4, measured in
Step 1), so the resistance budget is the right thing to protect.

**4b. Recalibrate `C` at hyperemia — DROPPED, the premise was wrong.** I flagged τ
collapsing 0.50 s → 0.058 s as a defect. It is not: compliance is a wall property,
adenosine dilates arterioles and cuts R₂ ~4x, so τ = R₂C genuinely shortens. Holding C
fixed is the correct physics.

**4c. Total flow from ventricular wall volume — NOT ACHIEVABLE here.** Guo et al. scale
total coronary flow to myocardial mass. A VMR arterial surface carries no myocardium, so
this needs image data the models do not ship. Deferred, not skipped.

**4d. Use the `inlet.csv` waveform shape — LOW VALUE.** Choi et al. found detailed
pulsatile inflow has limited influence on cycle-averaged FFR, and that file is itself
51.9% systolic by volume, which is atypical for coronary inflow. Importing a questionable
shape to fix a second-order effect is a poor trade. Resolve the file's provenance first.

**Done when:** achieved hyperemia ratio equals the requested value on real anatomy, and
pytest green (re-baselining if 4a shifts FFR).

### Step 5 — `p_ext(t)` and a coronary outlet
**Why:** Real physics, and Choi et al. 2026 found myocardial compression the **single largest
contributor to FFR variability** across 17 stochastic parameters. But it comes *after*
geometry because it moves the **uncertainty band**, not the **central estimate** — see
Intuition 3. Treat it as a band project.

Make the outlet pluggable first (CRIMSON's Netlist *concept*: declare the lumped circuit,
don't hard-code it), so swapping RCR ↔ coronary RCRCR+Pim is config. Then `p_ext(t)` into the
tube law with per-terminal transmural weighting. **Use the published Kim et al. formulation —
do not improvise it.**

#### Step 5 — DONE 2026-12-03

Implemented as `Params(outlet_model='coronary')`: an Ra–Ca–Ram–Cim(Pim)–Rv element with
Cim referenced to a time-varying intramyocardial pressure. Default stays `'rcr'`, so the
baseline is untouched and this is opt-in. `tools/diag_step5.py` is the acceptance test.

```
peak flow lag vs peak Pa    -22 ms  ->  +216 ms   (systolic -> DIASTOLIC)
hyperemic inflow CV          0.218  ->   0.230
systolic volume share        39.9%  ->   34.8%
CFR                           4.01  ->    4.00
FFR on tree_1 lesions        -0.0001, -0.0014
```

**Pim is anchored to patient data, not assumed.** The LV waveform defaults (120/8 mmHg,
35% systolic) give a mean Pim of 32.96 mmHg against **33.17 measured** in 0069's
`cort.dat`; the right-sided scale of 0.30 is likewise measured (9.96/33.17 = 0.300).

**Two corrections made during the work.**
1. *Resistance budget.* Kim's Ra/Rv fractions taken against the resting total give
   Ra+Rv = 0.48·Rtot, which alone exceeds the whole hyperemic budget of 0.24·Rtot. Ram
   hit its floor and **CFR collapsed to 2.01**. They must be fractions of the hyperemic
   total — the microvasculature is what dilates.
2. *Acceptance criteria.* The original targets (CV 0.4–0.6, systolic share 20–30%) were
   my own characterisation of Doppler waveforms, not a cited measurement, and this
   element cannot reach them: sweeping Rv over 0.16–0.75 moved CV only 0.134 → 0.302.
   What it fixes decisively is the **phase**, which was the qualitative defect. `Rv`'s
   default of 0.55 is calibrated from that sweep, not taken from literature.

**The FFR shift of ~0.001 vindicates the earlier demotion of this step.** The physics was
genuinely wrong and is now right, but it does not move cycle-averaged FFR — consistent
with Choi et al. and with Guo et al.'s deployed system ignoring compression entirely.
Its value is in the uncertainty band, as Step 6 should quantify.

### Step 6 — Formal uncertainty quantification
**Why:** The budget in `TECHNICAL_REPORT.md` §5 is one lesion, one-parameter-at-a-time. That
was enough to establish the *ranking*, not to allocate effort. Polynomial chaos gives variance
decomposition across all parameters at a fraction of Monte Carlo's sample cost, and tells you
where remaining work actually pays.

Use `chaospy` directly; take the method from the STARFiSh/Hellevik line and the 17-parameter
structure from Choi et al. as a template.

#### Step 6 — DONE 2026-12-03

`chaospy` has no Python 3.14 wheel (numpoly will not build), so the PCE is implemented
directly in numpy — Legendre basis, least-squares collocation, Sobol indices from the
coefficients. `tools/uq_pce.py`. **Verified exactly against four analytic cases** first
(orthonormality, additive, pure-interaction, mixed), reproducing known Sobol indices to
four decimals, because a wrong PCE would have produced plausible-looking nonsense.

tree_44 / RCA_b2, 40 samples, order 2:

```
PCE mean 0.8373   std 0.0455   fit R^2 0.9999   FFR range 0.711 .. 0.901

input               main S_i  total S_iT  interaction
throat_scale           0.470       0.480        0.009
hyperemia_factor       0.313       0.320        0.007
kt                     0.193       0.198        0.006
flow_exponent          0.013       0.013        0.000
sum of main            0.989
```

**Interactions are negligible, which retroactively validates the one-at-a-time budget in
`TECHNICAL_REPORT.md` section 5.** One-at-a-time analysis is only sound on a near-additive
response, and `sum of main = 0.989` establishes that this one is — something the hand-built
budget could not have told us. The apportionment also matches it: converting the old
spreads to variance shares gives 0.486 / 0.304 / 0.194 / 0.004 against 0.470 / 0.313 /
0.193 / 0.013 here.

**σ = 0.0455 FFR** is the deliverable the plan was after. For a lesion estimated at 0.837,
that puts roughly a **21% probability on its true FFR being at or below 0.80** — a band
rather than a point estimate, which given Intuition 4 is the honest form of the answer.

**Done when:** a variance decomposition replaces the hand-built budget. ✅

### Step 7 — Lesion-model calibration
**Why:** The accuracy ceiling. `Kt = 1.52` carries 83–88% of the lesion drop and comes from a
1973 experiment on smooth rigid axisymmetric tubes. Nothing else you do can make FFR better
than this constant. Solver-agnostic, so it survives any later migration.

Two routes, in order of ambition:
- **Interpretable:** `Kt` as a function of eccentricity, length, entrance/exit angle, Reynolds.
- **Modern:** the Guo et al. architecture — a VAE encoding lesion *shape* plus POD modes of the
  CFD flow field, with a network predicting POD coefficients. This *learns* the morphology
  embedding instead of hand-crafting it, and is strictly more informative. Prefer it if Step 3
  yields enough 3D cases.

#### Step 7 — BLOCKED ON DATA, confirmed 2026-12-03

**The oracle this step assumed does not exist in the VMR.** `Kt` is the turbulent loss
coefficient across a *stenosis*, so calibrating it needs 3D references on **stenotic**
coronaries under **hyperemia**. What the repository actually holds:

```
group  condition   file      models   disease
H      -           Surface        1   Healthy
KD     Hyperemic   Surface       14   Kawasaki Disease
KD     Resting     Surface       13   Kawasaki Disease
SVGD   -           Surface       13   Saphenous Vein Graft Disease
```

Every hyperemic surface result is Kawasaki, and **Kawasaki causes aneurysmal dilation
rather than focal stenosis** — it cannot calibrate a stenosis loss coefficient. There are
**no CAD 3D results at all**, and the vein-graft results are resting-condition only, which
FFR cannot use. This is a data-level blocker, not an engineering one.

**An oracle would have to come from elsewhere:** running 3D CFD on the CAD geometries that
VMR does supply (0250, 0249, 0258 and 19 others have surfaces but no solutions), or
published phantom/benchtop stenosis data.

**What is achievable without it**, and worth doing because it tells you what to calibrate:
make `Kt` per-lesion with morphology inputs, then measure which morphology features FFR is
actually sensitive to. Step 6's variance decomposition already fixes `Kt`'s share of the
total; the remaining question is which *shape* features move it.

**Original done-when, retained for when an oracle exists:** `Kt` (or its learned
replacement) is fitted against a stenotic hyperemic 3D reference and the error
distribution improves.

#### Step 7 (scoped) — DONE 2026-12-03

`Params.kt_fun` is now an optional `callable(Stenosis) -> multiplier`, defaulting to
`None` so the constant is unchanged. `tools/diag_kt_morphology.py` measures which shape
features FFR responds to, over the 8 lesions in tree_44 / tree_5 / tree_9.

```
feature   coefficient sweep        max |dFFR|
L/D       0 -> 0.2 -> 0.5              0.1236
asym      0 -> 0.5 -> 1.0              0.0022
```

**Lesion length is the shape feature that matters.** A plausible length coefficient moves
FFR by up to 0.124 — more than the *entire* Kt 1.0↔2.0 range of 0.072, and 15x the
numerical floor. The effect tracks L/D: the longest lesion (tree_9/RCA_b1, L/D 4.97) moves
most, 0.5489 → 0.4252. **Caveat: that coefficient is arbitrary, not calibrated**, so this
establishes sensitivity, not the existence of an effect of that size.

**Asymmetry cannot be assessed with this corpus, and that is itself the finding.**
Measured across all 8 lesions, `asym = (exit-entrance)/(exit+entrance)` spans only
−0.011 to +0.020 — effectively zero, because `coronary_tree_generator_v2.py` carves
symmetric cosine/Gaussian dips. Young & Tsai found an abrupt exit dissipates more than a
gradual one, so **the generator must be extended to produce asymmetric lesions before
asymmetry can be studied at all.** Eccentricity is absent for a different reason: a 1D
radius profile cannot express it, so it needs the 3D lumen (and Step 2 already measured
that MISR under-reads an eccentric throat by 34%).

**Priority this implies for a future oracle:** resolve lesion *length* dependence first —
it is both measurable from a 1D profile and the largest effect. Asymmetry needs a
generator change; eccentricity needs 3D.

#### Step 2 — SWEEP RESULT over all committed trees (2026-12-03)

`tools/roundtrip_sweep.py` runs the Step 2 round trip over all **15 distinct** committed
trees (the repo's "17 trees" is 17 files; `tree_9` and `tree_10` are byte-identical in
`examples/` and `generated_trees/`) x 3 coronary roots = **45 cases, 139 vessels, 0
crashes**.

```
topology recovered (right vessel count)      28/45 cases  (62%)
well-matched vessels (n=80)   mean |dFFR| 0.0311   median 0.0106   p90 0.0953
  with a true lesion (n=16)   mean |dFFR| 0.0348   median 0.0091   p90 0.0298
0.80-threshold agreement                     77/80  (96%)
throat radius on lesion vessels    mean +7.0%, mean |err| 9.2%
```

**Do not read 0.0311 as the pipeline's accuracy.** Three separate things are mixed in,
and the investigation that separated them is the actual result of this step:

1. **An uncontrolled taper-gradient term — the dominant error, and it breaks a headline
   claim of this plan.** `stl_to_tree.py` pads each vessel's inlet with a constant radius
   (6 identical nodes, 1.76 mm, on `generated_tree_5/LCx`) then steps down to the true
   value, giving `|dr/dx|` **0.474 against the true profile's 0.0085 — 56x**. On that one
   healthy vessel, with geometry essentially exact (Poiseuille proxy 559.6 vs 560.3, throat
   2.710 vs 2.711 mm), FFR is:

   | handling of `dr/dx` | FFR | error |
   |---|---|---|
   | true reference | 0.9985 | — |
   | as-is, `taper_grad_len=2e-3` | 0.8479 | 0.151 |
   | as-is, `taper_grad_len=0` | 0.3388 | 0.660 |
   | inlet plateau trimmed, `2e-3` | **1.3537** | 0.389 |

   **FFR spans 0.34–1.35 on identical geometry**, and trimming flips the gradient's sign so
   pressure rises above aortic. This is the mechanism `params.py` already documented
   (spurious `dr/dx ~ 0.2` solving a healthy branch to 0.797 against a true 0.975) — now
   shown to be the *leading* error term at scale, not an edge case.

   **Consequence: "all numerics = ±0.008 FFR" holds only for smooth analytic profiles.**
   On extracted geometry a numerical choice moves FFR by ~1.0. The claim that geometry
   beats numerics by 14x (Intuition 1) was measured on analytic trees and **does not
   transfer to the extraction path.** Fix the padding and pin down `dr/dx` before any
   extraction accuracy figure means anything.

2. **A missed severe lesion — a real clinical false negative.** `examples_tree_10/RCA_b1`:
   true throat 0.330 mm read as **0.752 mm (+128%)**, 1 true lesion detected as 0, FFR
   **0.4358 -> 0.8298**. Lengths agree to 10%, so this is not a pairing artefact: a
   flow-limiting lesion was reported as healthy.

3. **Harness error, not pipeline error.** Matching extracted to true vessels by length
   crosses branches: on `examples_tree_10/RCA` the matcher reported 0.9522->0.4426 and
   0.4358->0.8298 when the correct pairing is 0.4358<->0.4426 and 0.9522<->0.8298. That
   single case manufactured the 0.5096 maximum and 2 of 4 threshold miscalls. Vessels whose
   paired lengths disagree by >20% average |dFFR| **0.2381** against **0.0311** for the
   rest — a 7.7x separation, which is why they are reported separately rather than pooled.
   A correct test needs structural matching, not length matching.

**Measured cost per case** (median): tree->STL 3.3 s, **STL->tree 50.2 s**, two solves
41.5 s. One FFR result = extraction + one solve, so **extraction is the larger half** on
small trees — the opposite of the 12-vessel real-anatomy case where the solve dominated.

#### Step 2 — AFTER the two fixes (2026-12-03, same 45 cases)

**Fix 1, pipeline:** `stl_to_tree.refill()` replaces `np.where(ok, r_eff, ref)`. Refilling
unmeasurable sections with the reference's *absolute* value put a step at the inlet; the
refill is now the reference *shape* scaled to pass through the measured nodes, continuous
by construction. On the diagnostic vessel `|dr/dx|` 0.474 -> 0.0198 (true 0.0085) and
FFR 0.8479 -> 0.9985 against a true 0.9985.

**Fix 2, harness:** `roundtrip_sweep.spatial_match()` pairs vessels by 3D position
(`p0`/`p1` from the truth file vs `_centerline_mm`), globally optimal over permutations,
replacing length matching. Length matching produced **three** false findings — the 0.5096
maximum, 2 of 4 threshold miscalls, and a reported "missed severe lesion" that was
nothing of the kind: extraction had found that throat to 0.319 mm against a true 0.330
(-3%, DR 74.1 vs 73.2%) and merely placed it in a differently-named branch. Extraction
compresses vessels non-uniformly, so **length agreement is not evidence of identity.**

```
                              BEFORE      AFTER
well-matched (n=80)
  mean |dFFR|                 0.0311     0.0115
  median                      0.0106     0.0080
  p90                         0.0953     0.0232
  max                         0.3940     0.0914
WITH a true lesion (n=16)
  mean |dFFR|                 0.0348     0.0084   <- at the 0.008 numerical floor
  max                         0.3940     0.0289
0.80 agreement                77/80      79/80  (99%)
throat radius, mean |err|      9.2%       1.4%
throat radius, range    -6.3..+127.9%  -6.3..+1.3%
pairing                       length    spatial, median 0.047 mm
```

**Read this correctly: 0.0115 is accuracy CONDITIONAL on extraction reproducing the
anatomy, which happens in 28/45 cases (62%).** It is not the pipeline's unconditional
accuracy. Two consequences:

1. **Where the anatomy is recovered, geometry is essentially solved.** Lesion vessels agree
   to mean 0.0084 / max 0.0289 — at or below the ±0.008 numerical floor — and throat radius
   to 1.4%. The dominant term in the uncertainty budget (throat ±10% = 0.114 FFR) is simply
   not being exercised at this accuracy.
2. **The remaining defect is branch detection, not radius accuracy.** Topology is recovered
   in only 62% of cases, unchanged by these fixes because neither touched it. With spatial
   matching now reliable (median 0.047 mm), the 7 "pairing suspect" vessels at mean 0.1693
   and the 54 topology-mismatched ones are no longer harness artefacts — they are **real
   extraction failures** where a branch was dropped or merged. That is where the next
   accuracy gain lives.

The single remaining threshold miscall is `generated_tree_6/RCA_b2`, true 0.8080 -> 0.7912:
a genuine near-threshold flip 0.008 from the cut-off, not a failure mode.

**Partially retracted:** the pre-fix entry above called the taper gradient "the leading
error term" and said numerics move FFR by ~1.0 on extracted geometry. The *sensitivity* was
real and is now removed at source, but with the step gone the surviving numerical spread is
0.0115 mean — so "±0.008 for all numerics" is close to intact for *continuous* extracted
profiles. The lesson is narrower than first stated: a **discontinuity** in the radius
profile, not extraction per se, is what breaks the taper source term.

#### Step 2 — BRANCH DETECTION fix (2026-12-03, same 45 cases)

**Root cause.** Voxel skeletons sprout terminal stubs — often *zero-length*, a degree-1
node hanging directly off a junction. `decompose()`'s junction-cluster collapse skips them
because it only contracts stubs whose **both** ends are interior; they then fail the
`min_vessel_mm` check and are dropped — **but the parent vessel was already split at that
node and was never rejoined.** Measured on `examples_tree_5/LAD`: 3 true vessels became
**11 branch paths**, one vessel fragmented into a chain of 3.84 + 2.13 + 8.85 + 19.20 mm
pieces all at the same radius (~2.14 mm), separated by 0.17 mm stubs.

**Fix.** `prune_spurs()` is now scale-aware on an **aspect ratio**: a terminal spur goes if
it is shorter than `--spur-r-mult` (default 1.0) times its **own** median lumen radius. A
tube must be longer than it is wide, so a 0.17 mm stub inside a 2.1 mm-radius trunk
(ratio 0.08) is an artefact while a genuine thin branch (1.2 mm at 0.4 mm, ratio 3)
survives. `examples_tree_5/LAD`: 11 paths -> 3, the fragments rejoined into one 37.22 mm
vessel at a single radius.

**Must use the spur's OWN radius, not the attachment radius.** Keying on the attachment
radius would prune genuine coronaries leaving 0250_H_CORO_CAD's 7–9 mm aortic stub, which
would face a ~8 mm threshold. By its own radius that coronary scores ~30/1.5 = 20.

```
                              v2        v3 (branch fix)
topology recovered        28/45 (62%)   34/45 (76%)
  invented branches           11             0
  dropped branches             6            11
vessels validly compared      80           100
well-matched mean |dFFR|  0.0115        0.0113
  median                  0.0080        0.0080
  max                     0.0914        0.0914
WITH a lesion (n)         16            22
  mean |dFFR|             0.0084        0.0079
pairing suspect (n)        7             3
```

**Honest reading: accuracy per vessel is unchanged; what improved is how much of the
anatomy is recovered at all.** 25% more vessels and 38% more lesion vessels are now validly
comparable, at the same error.

**The remaining 11 "drops" were a METRIC error, not a pipeline one — final: 44/45.**
Pruning left 11 cases at 4 true -> 3 extracted. Sweeping `--spur-r-mult` showed the count
never recovers at any threshold (0.25 behaves exactly like 1.0), which ruled out tuning.
The structural audit explains why: **all 11 contain a vessel with exactly ONE child** (the
generator's `*_d1` segments, e.g. `LAD:2, LAD_b1:0, LAD_b2:1, LAD_b2_d1:0`). A one-child
vessel is a *continuation, not a bifurcation* — the geometry has no branch point and the
STL is one continuous tube, so **no extraction algorithm can recover that split**, and
scoring against it measured the generator's serialisation convention.

Worse, before spur pruning some of those cases scored 4/4 — but only because spurious
stubs happened to cut the conduit near the modelled split. **The old metric was rewarding
an artefact**, which is why enabling correct pruning appeared to be a regression. It was
not; I called it one twice before checking the structure.

`roundtrip_sweep.logical_true()` now collapses one-child chains before comparing, taking
FFR at the chain's **tail** (where the extracted vessel actually ends) and pooling its
geometry.

```
                          v2        v3 (spurs)   v4 (+logical)
topology recovered    28/45 (62%)  34/45 (76%)   44/45 (98%)
  invented branches       11            0             0
vessels compared          80          100           130
lesion vessels            16           22            25
well-matched mean     0.0115       0.0113        0.0118
  median              0.0080       0.0080        0.0078
  p90                 0.0232       0.0234        0.0247
  max                 0.0914       0.0914        0.0914
lesion mean           0.0084       0.0079        0.0105
pairing suspect (n)        7            3             2
max pairing dist       5.42 mm      5.42 mm       1.93 mm
```

**Honest reading: per-vessel accuracy did not improve — coverage did.** Vessels validly
compared rose 80 -> 130 (+63%) and lesion vessels 16 -> 25 (+56%) at the same error, so the
0.0118 now rests on a 63% larger sample including harder cases. The lesion mean rising
0.0084 -> 0.0105 is that broader sample, not a regression: 9 previously-unscoreable lesion
vessels entered the pool.

**Also corrected:** an earlier note here said the scale-aware rule "regressed" 0250 from 12
vessels to 7 with a 192 mm path. That reading was wrong. 0250's body 1 skeleton is a single
line carrying two junk stubs (lengths 0.00 and 0.29 mm); pruning them correctly merges two
paths of 90.93 + 108.50 mm. The old 12-vessel output was **inflated by artefact-driven
splits**, not a better decomposition. The 192 mm path is the separate, pre-existing defect
of undetected sub-resolution side branches.

**Cost:** merging fragments makes vessels longer, so solves got slower — median case time
96 s -> ~150 s.

### Step 8 — Speed *(gated)*
**Why:** Only once Step 7 demands 10³–10⁴ solves. Current cost 49–78 s per tree per state —
a few hundred fits is ~8 hours sequential, which is tolerable. **Not an accuracy project:**
the ceiling there is 0.008 FFR.

Port to JAX. The real prize is autodiff — it makes the solver *invertible*, so you fit
microvascular resistances, `Kt` and `hyperemia_factor` instead of guessing them. Keep the
numpy version as the reference oracle.

#### Step 8 (scoped) — DONE 2026-12-03. **The JAX premise does not survive profiling.**

The gate is not met — Step 7 found no oracle, so the 10³–10⁴ solves never materialised and
a port would be speed nobody needs. But *before* ever committing to one, the cost
breakdown is worth having, because it decides whether a rewrite is even the right tool.
`tools/diag_profile.py` on a hyperemic tree_44:

```
_boundaries   cumtime  90.3 s  of 102.5     88%   <- scalar Python, per timestep
 _solve_jn    cumtime  79.8 s               78%   446,742 calls
  _jn_eval    tottime  26.6 s                     3,616,809 calls = 8.1 per solve
_interior     cumtime   5.5 s                5%   <- the vectorised array work
```

**The vectorised interior is 5% of the runtime.** JAX accelerates array work, so it would
attack that 5% and plausibly make the other 88% *worse* — tracing overhead on 2×2 and 3×3
scalar Newton systems. Helping at all would need the whole time loop inside `lax.scan`,
which is a rewrite, not a port. **Step 8 as written is the wrong project.**

What the profile did expose is a genuine algorithmic waste, now fixed: `_solve_jn` built
its Jacobian by **finite differences**, costing `1 + n` residual evaluations per Newton
iteration against only ~2 iterations — the cost was derivatives, not iterations.
`Solver._jn_jac` supplies them analytically instead (the outlet Newton at
`solver.py:254` already did this, which independently confirms `dq/dA = u − c`).

- **Correctness:** `tools/diag_jacobian.py` compares analytic vs finite-difference on 4000
  junction states captured from a real solve (n=2 and n=3, 1333 of them stenosis
  junctions): max relative deviation **1.2e-7**, which is the `h=1e-7` difference scheme's
  own error, not a disagreement. A wrong derivative here would not raise — it would
  silently move Newton's root and still return a plausible FFR — so this check is the
  whole basis for the swap. It is now also a permanent guard, `tests/test_jacobian.py`,
  which rebuilds junction states without time marching and so costs 0.05 s.
- **Result-preserving to floating point, not merely within tolerance:** max |ΔFFR| over
  tree_44/tree_5/tree_9 is **1.2e-15**, i.e. 6e-13 of the 2e-3 baseline budget. Expected
  in hindsight — Newton converges on `X` to rel < 1e-9 either way, so the root it lands on
  does not depend on how the Jacobian was obtained.
- **A retracted claim, kept here as the cautionary case.** This plan briefly cited "the
  full suite went 870 s → 748 s (−14%), independently reproducing the speedup." That was
  not evidence: a third run of the same code plus two 0.05 s tests took **1071 s**, i.e.
  43% *slower* than the 748 s run. Suite wall time on this machine drifts by ~40%, so the
  870/748 pair was two separate runs — the exact comparison the lesson below forbids, made
  while writing the lesson. The interleaved same-process median (27.51 → 23.55 s) is the
  only defensible speed number here.
- **Speed:** `_jn_eval` calls fell 3.6M → 1.35M (2.7×), wall time **27.51 → 23.55 s,
  1.17×**. Measured by `tools/diag_jac_speed.py`, which A/Bs the two **interleaved in one
  process**; separate profiler runs were useless because `_boundaries` tottime moved 49%
  between them on *identical* code (machine drift + cProfile's per-call bias).
- **Why only 1.17× for 2.7× fewer evals:** `_jn_eval` was just 26% of runtime, and
  `_jn_jac` costs about as much per call as the eval it saves.

**The real conclusion:** after removing the single biggest algorithmic inefficiency, there
is no hotspot left. The remaining cost is spread thin across per-timestep Python
orchestration — `_boundaries`, `_chars`, `_fs`, `_solve_jn`'s own loop — over ~23,000
timesteps. There is no 10× available without restructuring the time loop itself, and the
Step 2 evidence says the accuracy ceiling (0.008 FFR) would not move either way. So
further speed work should stay parked until something actually demands mass solves.

### Step 9 — Surrogate *(gated)*
**Why:** Last, always. Training a surrogate on a model with a known systematic bias encodes
that bias permanently and ships it faster. Hard gate on Steps 2–7.

---

## 3. The intuition

Five ideas. If you understand these, every decision above follows.

### Intuition 1 — FFR accuracy *is* throat-area accuracy
Measured: the Bernoulli `|q|q` term carries **83–88%** of the lesion pressure drop. Its
coefficient is `(A_ref/A_min − 1)²`, and viscous loss scales as `1/r⁴`. So a small error in
the narrowest radius is amplified twice over before it reaches FFR.

This is why geometry beat the solver by 8× in the budget. That ordering is not an accident of
this codebase — it is the structure of the physics, and it would hold for a 3D solver too.

### Intuition 2 — Cycle-averaging destroys most of what the solver computes
You take ~23,000 timesteps per beat to resolve pressure waves travelling at 13.7 m/s. Transit
across a 4 cm vessel is 3 ms. Then you average over a 917 ms beat. **The waves do not survive
the averaging.**

Four independent observations are all the same fact: 0D reproduces 1D/3D FFR to within
0.01–0.02 (SimVascular's own finding, and they recommend 0D over their 1D solver); steady
assumptions are defensible (Choi et al. 2026); a commercial product using steady resistances
hits state-of-the-art accuracy (Guo et al. 2024); and every numerical knob in your code moves
FFR by ≤0.008 (measured here).

Consequence: **don't buy accuracy with numerics.** It isn't for sale there.

### Intuition 3 — But the nonlinearity means pulsatility doesn't *fully* cancel
`⟨|q|q⟩ ≠ ⟨q⟩²` whenever flow is pulsatile. So waveform shape does reach the cycle mean — via
the quadratic term, at second order.

**This is where I was wrong twice and corrected twice.** I originally called the missing
myocardial compression *the* headline defect and estimated up to 0.1–0.2 FFR. Then: Choi et al.
found detailed pulsatile inflow has limited influence on cycle-averaged FFR, and Guo et al.'s
deployed system ignores compression entirely while achieving the field's best accuracy.

The reconciliation: compression dominates the **spread**, calibration gets the **mean** right,
and FFR is robust near the threshold. So `p_ext(t)` is real and worth having — as Step 5, as a
band project, not as the fix.

### Intuition 4 — Part of the error is permanently irreducible
Individual microvascular response to adenosine is **not inferable from anatomy**. Measured
locally: varying `hyperemia_factor` 0.20↔0.30 moves FFR by 0.091 and flips the call.

That is an information limit, not a bug. It's why anatomy-only CT-FFR caps around 75–85%, and
why Guo et al. report **R = 0.68** with 10,000+ training samples and a commercial team. Target
**0.82 accuracy / AUC 0.82**. If you were expecting 95%, the physics says it isn't available.

### Intuition 5 — Keep the core, buy everything around it
After surveying six open-source solvers: **not one has both a working lesion pressure-drop
model and a coronary boundary condition.** openBF, VaMpy and STARFiSh have no lesion model at
all; svOneDSolver disabled its own because it diverged; CRIMSON has no 1D solver; only
svZeroDSolver has the lesion model, and it collapses each branch to one lumped segment.

Your ~400 lines are genuinely unusual, specifically for this problem. But the geometry tooling,
validation data, UQ machinery, BC formulations and surrogate architecture are all excellent and
all takeable.

**So: keep the engine. Buy the chassis, the instruments, and the test track.**

---

## 4. The final workflow

```
CT / CTA volume                          ░ out of scope — no DICOM, no segmentation net
  ╎  (segmentation, if ever needed)      ░ add only when there's a reason
  ▼
STL / VTP surface  ◄══════════════════════ PRIMARY ENTRY POINT
  │                                        VMR ships surfaces → validation data
  │                                        arrives in exactly this format
  │  ── preflight (silent killers) ──
  │  units check .................... explicit flag + assert root r ∈ 1.5-3.5 mm
  │  vertex merge ................... STL has no topology until coincident verts merge
  │  pymeshfix ...................... watertight; non-manifold bifurcations break VMTK
  │  cap / root detection ........... planar boundary loops; VMTK needs seed points
  │  throat resolution gate ......... decimated mesh = smoothed-away lesion
  │
  │  ── extraction ──
  │  VMTK ........................... centerlines + branch/junction graph
  │  perpendicular slicing .......... TRUE area A(x);  r_eff = √(A/π)
  │  robust regression .............. healthy reference taper per branch
  ▼
tree JSON  ◄── your existing format, schema-validated, auto-generated branch IDs
  │  geometry.py .................... lesion detection vs reference baseline
  │  windkessel.py .................. flow from LV wall volume → Murray split
  │                                   → R from mean pressure → coronary RCRCR + Pim
  │  solver.py ...................... 1D PDE + lumped lesions + pluggable outlets
  ▼
FFR field along every centerline  +  virtual pullback curves
  │
  ├─ cross-check ................... svZeroDSolver (independent implementation)
  ├─ validate ...................... VMR real anatomy vs 3D reference
  └─ quantify ...................... chaospy polynomial chaos
  ▼
FFR  +  uncertainty band        ← the actual deliverable, not a point estimate
  │
  └─ later ......................... VAE + POD surrogate for instant inference
```

**Two things to notice about the end state.**

The solver sits in the middle and barely changes. Almost every box added is *around* it —
upstream geometry, downstream validation, sideways uncertainty. That is the whole thesis of
this plan.

And the output is **FFR with an error bar**, not a number. Given Intuition 4, a point estimate
at 0.79 is not actually a decision. A band is.

---

## 5. What we are not doing

| | why |
|---|---|
| Rewriting the solver for accuracy | measured ceiling 0.008 FFR |
| Migrating to svOneDSolver | its own authors recommend 0D over it; stenosis model disabled; collapses lesions to one linear taper |
| openBF | open bug destroys vessel tapering; no lesion model; explicitly "not for localized geometric detail" |
| VaMpy | dormant since 2017; a teaching implementation |
| STARFiSh as a solver | gives you nothing; take only its UQ method |
| CRIMSON | no 1D solver at all; GPL/AGPL **+ Commons Clause** blocks commercial use |
| 3D CFD as the production engine | correct role is Step 7's calibration oracle, which Step 3 supplies free |
| Junction loss models | SimVascular tested these and found no significant improvement |
| Any surrogate before Step 7 | would encode a known bias permanently |

---

## 6. Decision gates

**After Step 1:** does svZeroDSolver agree with you? If yes everywhere, switch to it and stop
maintaining numerics. If it diverges on diffuse or serial lesions, keep yours — you'll know
exactly which cases justify it.

**After Step 3:** what is your real error against 3D? Inside 1–10% means Step 7 is worth it.
Worse means something upstream is broken and `Kt` is not your problem.

**After Step 6:** does the variance decomposition agree with the hand-built ranking in
`TECHNICAL_REPORT.md` §5? If geometry still dominates, keep investing there. If it has dropped
below the lesion model, move to Step 7 and stop refining geometry.
