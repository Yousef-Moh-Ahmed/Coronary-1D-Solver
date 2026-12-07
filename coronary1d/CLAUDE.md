# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A 1D reduced Navier-Stokes solver for computing FFR (Fractional Flow Reserve) on coronary artery
trees. Given a tree of vessels (JSON geometry: lengths, radius profiles, branching) plus an aortic
pressure/flow waveform, it simulates pulsatile blood flow through the tree (with RCR Windkessel
outlets modeling the downstream microvasculature) and reports pressure ratios distal to any
stenoses — the clinical FFR metric used to decide whether a coronary lesion is flow-limiting
(FFR <= 0.80 is the standard positive-ischemia threshold).

Dependencies are listed in `../requirements.txt`. The solver core needs only
`numpy` (+ `matplotlib` for plots; GUIs use stdlib `tkinter`); the STL pipeline adds trimesh/scipy/etc. It is a git
repository (github.com/youssefmohmedoo4-ai/Coronary-1D-Solver); data provenance is in `../DATA.md`.

## Commands

Run the solver on a tree:
```
python run_ffr.py generated_trees/tree_1.json --flow-csv examples/inlet.csv --flow-exponent 2.7
python run_ffr.py examples/tree_1.json --q-rest-ml-s 4.0 --plot
```
Key flags: `--pressure-csv` (time_s,pressure_mmHg) or defaults to a synthetic waveform from
`--psys`/`--pdia`/`--period`; `--flow-csv` (time_s,flow_cm3_s, mean sets total resting flow) or
`--q-rest-ml-s` directly; `--terminal-flows` (JSON path) to pin specific terminal vessel flows;
`--hyperemia` microvascular resistance multiplier (default 0.24, adenosine-induced); `--dx-mm`/
`--cfl` numerics (lower cfl = more robust/slower); `--flow-exponent` for Murray's law flow split
(3.0 = Murray, 2.333 = Kassab) among terminals without a fixed flow. Output: `<out>/<tree>_ffr.json`
(summary + per-vessel centerline FFR) and `<out>/<tree>_centerline_ffr.csv`.

Generate synthetic trees:
```
python coronary_tree_generator_v2.py --count 25 --output my_trees
python coronary_tree_generator_v2.py --count 50 --disease-mode healthy --output healthy_trees
python coronary_tree_generator_v2.py --count 30 --disease-mode mild --output mild_trees
python coronary_tree_generator_v2.py --count 30 --disease-mode severe --output severe_trees
```

Run tests (pytest; config in `pytest.ini`). Every solve is a real time-marching run, so
the suite is minutes, not seconds — the marker selections matter:
```
pytest -m "not slow and not baseline"   # physics checks vs analytic solutions, ~3 min
pytest -m baseline                      # FFR regression vs tests/baseline_ffr.json, ~7 min
pytest -m slow                          # grid convergence, dx 3->2->1 mm
pytest                                  # everything
pytest tests/test_analytic.py::test_steady_poiseuille_with_rcr   # a single check
```

| file | what it asserts |
|---|---|
| `tests/test_analytic.py` | closed-form checks: steady Poiseuille + RCR, mass conservation, steady stenosis vs the analytic Young–Tsai quadratic root, FFR monotonic in severity |
| `tests/test_tree.py` | on `examples/tree_1.json`: mass balance (rest + hyperemia), Murray split reproduction, coronary flow reserve, achieved-vs-requested hyperemia factor, grid convergence (slow) |
| `tests/test_tree_schema.py` | `validate_tree` accepts all 17 committed trees and rejects malformed input |
| `tests/test_jacobian.py` | `Solver._jn_jac` vs finite differences at stenosis (n=2) and bifurcation (n=3) junctions, both `junction_pressure` conventions. Builds junction states without time marching, so it runs in 0.05 s |
| `tests/test_baseline.py` | per-tree FFR and numerical-ringing regression against the recorded baseline |
| `tests/test_measured_numerics.py` | `params.MEASURED_GEOMETRY`: preset valid and off by default; zeta friction scales vessel resistance by (zeta+2)/4; steep-taper refinement adds cells not segments, and turns a +34% steady-flow error into agreement with the analytic value; `char_source` balances inlet/outlet flow (2.4% -> <0.2%); `pde_keep_ectasia` keeps an aneurysm's lumen but not a junction flare |
| `tests/test_validate_3d.py` | the 3D harness itself on synthetic data: VTU section integration of a Poiseuille tube (flow, area, velocity, pressure), both clinical-CSV formats, waveform metrics, phase resampling; curved (sharp-rimmed) caps found by `sharp_rim_caps` |
| `tests/test_stl_pipeline.py` | `stlprep` on synthetic RAS meshes (two trees; aorta + coronaries): loop classification, monotone `s`, positive radii, exact junction node/coordinate matching, loop↔boundary tags, solver export loads into `Network`, anatomical names + invariants, LPS ≡ RAS, unoriented → topological names, ambiguous frame → names withheld, LAD throat within 10% of truth; CLOSED meshes (rounded ends, flat caps) opened automatically; aneurysm-aware reference; committed VMR/rca44 meshes; stray medial vertices never taken as path seeds; lumen orientation right for either winding 400 mm from the origin; an ectatic run longer than 3 median radii is kept (aneurysm), a short one refilled (flare); an AORTIC-calibre inlet with no aortic outlet (closed root bulb cut once) is cut at the ostium. Marker `stlprep`, ~2 min |

These compare against **algebra**, not against a previous run — the point is to catch a
wrong discretisation, not merely a changed one. **Do not loosen a tolerance to make a
change pass.**

`tests/baseline_ffr.json` is the recorded FFR reference. Regenerate it *only* for an
intentional change, with `python tools/make_baseline.py`, and commit it alongside the
change that justified it. It exists because the entire solver moves FFR by only ~0.008
across every numerical setting, so an unrecorded 0.005 shift is indistinguishable from
noise.

`tests/validate.py` (the pre-pytest standalone script) was removed on 2026-12-03 after
confirming it still passed all 9 checks and that every one of its assertions and
tolerances had been carried into `tests/test_analytic.py` and `tests/test_tree.py`.

Diagnostics in `tools/` (see `.claude/skills/coronary1d/SKILL.md` for expected output):
```
python tools/diag_waveform.py             # flow CV, systolic share, peak-flow phase
python tools/diag_lesion_decomp.py        # viscous vs Bernoulli split; noise-floor sweep
python tools/diag_uncertainty_budget.py   # decision-boundary sensitivity table
python tools/diag_kt_morphology.py        # which lesion shape features FFR responds to
python tools/diag_profile.py [tree_44]    # cost breakdown of one hyperemic solve
python tools/diag_jacobian.py             # analytic vs finite-difference junction Jacobian
python tools/diag_jac_speed.py            # interleaved A/B timing of the two
python tools/extract_pdf.py ../docs/papers/itu2016.pdf   # PDFs not committed; see ../docs/papers/REFERENCES.md
```

Three measurement habits this repo enforces, all learned the hard way:
- **Record the extraction command with the geometry.** `stl_to_tree.py` has ~15 knobs and
  the result swings on them: the real-anatomy result in `PLAN.md` Step 3 (0.0513) could not
  be re-derived later because its flags were never written down — defaults give 13
  aorta-scale vessels where the saved tree has 2 coronary ones. Extracted trees now carry
  `_source_stl`/`_units`/`_args`/`_generated`; never hand-edit a tree JSON without them.
- **Never A/B two separate timing runs.** This machine drifts ~40–50% between runs on
  *identical* code: `_boundaries` tottime moved 49%, and the full suite has measured 748 s
  and 1071 s for the same tests. Interleave variants in one process and compare medians
  (`diag_jac_speed.py`), which is reproducible to ±0.1 s; cProfile additionally biases
  against whichever variant makes more calls. Suite wall time is **not** a speed metric.
- **A wrong derivative does not raise.** It moves Newton's root and still returns a
  plausible FFR, inside the range the baseline suite tolerates. `tests/test_jacobian.py`
  guards `_jn_jac` directly and costs 0.05 s; `diag_jacobian.py` is the heavier version
  that captures states mid-solve and also re-checks FFR equivalence.

Geometry pipeline (PLAN.md Step 2) — surface mesh in, solver-ready tree out:
```
# synthesise a test mesh from a known tree, with ground truth alongside
python tools/tree_to_stl.py examples/tree_44.json --subtree RCA --out stl/rca.stl
python tools/tree_to_stl.py --single --eccentricity 3 --out stl/ecc.stl
python tools/tree_to_stl.py examples/tree_44.json --root-sep-mm 18 --out stl/full.stl

# STL -> centerline -> TRUE perpendicular cross-sections -> tree JSON
python tools/stl_to_tree.py stl/rca.stl --units mm --out trees/rca.json
python tools/stl_to_tree.py stl/ecc.stl --units mm --truth stl/ecc_truth.json

# end-to-end acceptance test: compare FFR through the pipeline vs the original tree
python tools/roundtrip_test.py --tree examples/tree_44.json --subtree RCA \
    --extracted trees/rca.json
```

**Extraction cost — profile before optimising (`tools/diag_extract_profile.py`).** On
`svCoronaryNormal.stl` (520k faces, pitch 0.3) extraction took **1121.9 s**, and 95.5% of
it was `mesh.section()` — not voxelisation, which is the intuitive guess. Now **184.2 s
for identical output** (17 branch paths, 15 vessels), from two changes:

- **Local sectioning.** A coronary cross-section is a few mm across, but `trimesh.section()`
  tests every face. Sectioning a KD-tree neighbourhood instead took 28.9 → 4.0 ms per
  section. The neighbourhood grows adaptively until the polygon fits well inside it, so it
  can never silently clip and under-report area. **Size-gated at
  `LOCAL_SECTION_MIN_FACES`**: on a 65k-face mesh the KD query plus submesh costs *more*
  than sectioning the whole thing (measured 100.9 s vs 67.4 s for identical radii).
- **Euclidean dilation.** Masking the aorta dilated the large-calibre core by its own
  radius — at 0.3 mm pitch that was 44 full-grid `binary_dilation` passes. "Within distance
  R" is one EDT.

Two things were tried and **reverted**, both recorded because the reasoning looked sound:
- *Decimating the mask before the first EDT.* Saved 6 s, but a decimated mask's EDT is not
  the decimated EDT: the core extent and aorta centroid shifted, the ostium heuristic
  picked wrong endpoints (local r collapsed to one voxel) and the tree lost a branch.
- *Defaulting `--no-refine` on.* The docstring claimed the tangent search buys ~0.002 FFR
  for 17x the sections. Round-trip said otherwise: `examples_tree_1/LAD` went
  **0.3430 → 0.4685**. It is a "fast preview" toggle, not a default.

Two non-negotiables there, both measured rather than assumed:

- **Radius comes from perpendicular slice area** (`r_eff = √(A/π)`), never the maximum
  inscribed sphere. On an area-preserving eccentric (3:1) lesion, throat error was
  **+4.5% by slicing vs −33.9% by MISR**. On a *circular* lesion MISR is the better of
  the two, so the advantage is purely about shape — and real plaque is eccentric.
- **Set `Params(taper_grad_len=2e-3)` when solving extracted geometry.** See
  `params.py`; the default of 0 is correct for the analytic example trees but makes a
  measured profile's sampling noise into a spurious taper gradient.

Round-trip accuracy on the RCA subtree of tree_44: **max |ΔFFR| 0.040**, residual
dominated by the throat reading +9% high at 0.15 mm voxels.

**Second extractor: `stlprep/` (Voronoi + Eikonal, no voxels), any STL, capped or open.**
Same algorithm as VMTK's centerlines, written on scipy because `vtkvmtk` has no pip
build: Delaunay circumcentres inside the lumen = medial axis with inscribed-sphere
radii; Dijkstra on `ds/R` = the discrete Eikonal minimal path; paths merged where they
run inside each other's tube, split where they leave it, junctions snapped to one node.
It also **names** the branches (LM/LAD/LCx/RCA, D/OM/AM, PDA, dominance) in RAS or LPS,
and refuses to guess in an unoriented frame.
```
python tools/preprocess_stl.py scan.stl --units mm --out-dir trees/       # RAS default
python tools/preprocess_stl.py scan.stl --units mm --coord-system LPS --out-dir trees/
python -m stlprep.synthetic --aorta --out stl/synth_aorta.stl             # test mesh
```
Writes `<stem>.json` (solver tree, with `_args` provenance), `<stem>_graph.json`
(nodes, edges, loops, the evidence behind each naming decision) and
`<stem>_centerlines.vtp` (ParaView: colour by `Name`). It is the viewer's default.
- **Closed ends are opened automatically** (`stlprep/capping.py`, `--no-auto-open` to
  skip). Pass 1 deletes *flat caps*: near-coplanar patches grown from a seed face,
  accepted only as a round disc with a sharp rim (median >=65 deg, 10th pct >=40) --
  the rim test is what stops marching-cubes staircases (45/54.7 deg) being taken for
  caps; rca44 has hundreds of such patches. Pass 2 cuts *rounded / pointed ends*: local
  maxima of surface geodesic distance, accepted only if the geodesic iso-contour rings
  behind them settle into ONE closed, round, constant-radius tube; cut there with a
  plane. Every committed `stl/*.stl` is capped and all of them now extract: vmr0069
  gives exactly its 7 SimVascular caps, rca44 its 3 true ends, synthetic trees 10/10.
  Candidates on the rim of a rounded end walk into the same tube and are deduped by
  axis (`_same_tube`); ends already open count as found.
- **Round trip from a CAPPED STL** (rca44, auto-opened, refine on): throat 0.979/0.979
  mm, **max |dFFR| 0.0225** vs truth (the voxel extractor: 0.040).
- **The healthy reference ignores aneurysms** (`topology.ectatic_mask`): samples >=1.5x
  the vessel's Theil-Sen median trend, grown over the whole bulge down to 1.05x, are
  left out of the upper-envelope fit. VMR 0069 is Kawasaki: anchored on 2-4 mm
  aneurysms, the reference made the vessels' own 0.6-1 mm calibre into 66-82% lesions,
  an 80x LAD area taper, and an unstable solve (area negative at 0.3 s).
  A sample is flagged only if it is also >= the vessel's median calibre, or >= 1.5x
  the LOCAL median (+-15 mm, the clinical "adjacent normal segment"): on VMR 0172 a
  steep aneurysm outflow (LAD_prox 2.7 -> 1.1 mm) tilted the trend so far that the
  NORMAL distal lumen was flagged instead of the aneurysm, the reference kept the
  aneurysm, and the outflow became a 32% "lesion" (FFR 0.754 vs 3D 0.970).
- **Lumen orientation comes from the wall's own boundary edges**
  (`centerline._outward_sign`). It used to orient the closing fans from the cap normal,
  got all of them backwards on the VMR 3D surfaces (~400 mm from the origin), and
  decided the sign by chance: right on 0069/0171, wrong on 0172, whose medial axis was
  then built OUTSIDE the lumen (a 22 mm "diagonal"). Now the closed volume equals
  trimesh's to <0.1% on all three. Path seeds are taken in the main medial component
  (0172 had 3386 components, mostly stray single vertices next to its caps).
- **Reference is local** (`topology.local_reference`): min(global exponential fit,
  85th percentile within +-15 mm). One curve over a 121 mm LAD_dist made its stepwise
  taper a 74 mm "30% lesion". Focal lesions shorter than ~30 mm still see healthy
  lumen on both sides; longer diffuse disease is absorbed (known cost).
- **Mostly unsliceable vessels use R_MIS** (`Config.min_slice_fraction` 0.25). LM on
  svCoronaryNormal had 6% of its slices measurable; the other 94% was refill
  extrapolation (3.9 -> 2.1 mm) where R_MIS reads 2.4-2.5 mm.
- **Curvature and twist do not make lesions** -- tested, not assumed
  (`test_curved_or_twisted_healthy_vessel_has_no_lesion`): constant-radius tubes in a
  U-turn at bend radius 1.3r, a 90 deg bend at 2r, a twisted helix and an S-curve,
  from closed meshes, all read 1.50-1.52 mm for 1.50 and zero solver lesions. The ~24
  lesions on svCoronaryNormal sit at bend radii 8-50 r; they are its real +-25% lumen
  wobble (see `sten_min_dr` in `params.py`), with exit wall angles 0-13 deg against
  35 deg for rca44's true 53% stenosis. A shape-weighted expansion loss (`kt_fun`)
  would separate them but needs 3D calibration the repo does not have.
- **What made svCoronaryNormal read diseased is mostly FLOW**, not geometry: the UI
  driver gives 0.55 mL/s per terminal regardless of calibre. Rest flow from root
  calibre (van der Giessen 2011, Q = 1.43 d^2.55 mL/min) on the same tree gives FFR
  0.85-1.00, 0/16 at or below 0.80 (vs 0.79-1.00, 2/16). **But that premise was wrong:**
  in 3D, VMR 0171 (normal-calibre coronaries, hyperemic FSI) reads FFR 0.73-0.96 with
  9/18 vessels at or below 0.80, and its cap fluxes give 6.36 mL/s of coronary flow --
  per-terminal gives 2.1x that, calibre 0.5x. **Calibre flow is now the viewer default**
  ("flow from vessel size", `--flow-from-calibre`): it beat per-terminal on every
  patient in `tools/validate_3d.py` predict mode (see PLAN.md §0 for the table), and
  per-terminal flow made VMR 0172 diverge (below). Patient inputs: `--hr`, `--bp SYS/DIA`
  (viewer: HR / BP boxes, `params.patient_params`); empty = 120/80 at 67 bpm.
  **Calibre flow is ~0.70x the 3D flow** (median over 14 patients) but a global scale
  was tried and REJECTED (`windkessel.CALIBRE_FLOW_SCALE` = 1.0, evidence beside it):
  the per-patient need spans 0.55-2.34x, leave-one-out 1.43x made the cohort mean worse
  and 6/16 vessels of the healthy svCoronaryNormal read <= 0.80.
- **Outlets: coronary in the app** (`params.APP_OUTLET_MODEL`, `--outlet`): FFR identical
  to RCR in predict mode on all 14 patients, outlet-flow waveforms better in all 27 runs.
  `Params.outlet_model` stays 'rcr' (baselines).
- **`sten_min_dr` stays 0.10**: 0.15 and 0.20 left the cohort median unchanged, worsened
  0069 and rest, and made 0173 invalid.
- **Extracted trees are solved with `params.MEASURED_GEOMETRY`** (solve_native.py,
  solve_extracted.py, so the viewer too; `--legacy-numerics` turns it off): Gaussian
  smoothing of the PDE radius (`pde_smooth_len` 2 mm; lesions are detected before it and
  stay lumped), refinement of steep-taper segments (`taper_step` 0.1, see
  `network._slope`), zeta=9 wall friction (`friction_zeta`), and the source terms
  integrated along the characteristics that feed segment ends (`char_source`,
  `Solver._wsrc`). With the 3D flows imposed: mean |FFR error| 0.125 -> 0.044 (0171),
  0.088 -> 0.017 (0069), 0.020 (0172). Each piece's contribution and what was rejected
  is in the comment above it in `params.py`. The `Params` defaults are unchanged.
  **Known limit:** refining further moves 1D AWAY from 3D (converged 1D under-reads the
  3D hyperemic drop by ~0.06); zeta and taper_step were chosen together -- re-measure
  the pair on the whole cohort before changing either.
- **A converged run is not necessarily a result** (`ffr.result_problems`): pressure
  ratio < 0 or > 1.10 anywhere, or mass imbalance > 15%, and solve_native /
  solve_extracted print RESULT INVALID, write `"valid": false`, exit 3; the viewer
  refuses to colour it. VMR 0172 at 0.55 mL/s per terminal jumped at cycle 6 to FFR
  -5.13..+4.68 and reported converged=True (it stays sane up to 0.50).
- **Coarse meshes are split to 0.5 mm edges** after auto-open (`Config.max_edge_mm`):
  the medial axis is built from surface vertices, and a 16.7k-face stenosed model
  (1.3 mm edges) had no interior Delaunay centre in its throat ("outlet not
  connected"). Splitting before auto-open lost a pointed end on vmr0250.
- Mass imbalance on extracted trees was 12-19% with the preset (14-42% without): the
  characteristics feeding each segment end were extrapolated as if the vessel were
  uniform and frictionless. With `char_source` it is 2.5-5.7% (analytic mild taper:
  2.44% -> 0.02%).
- Solver radius is still **perpendicular-slice area**. The slicing, reference-fit and
  refill functions live in `stlprep/sections.py` (one copy; `tools/stl_to_tree.py`
  re-exports them). R_MIS is exported beside it as `_r_mis_cm` /
  `MaximumInscribedSphereRadius`; it is queried in chunks of 64 points (`mis_function`):
  trimesh gathers every point's candidate faces at once and a path through VMR 0074's
  aorta needed 45.8 M of them (MemoryError).
- **ONE extractor in the app.** The viewer always runs `stlprep` (`preprocess_stl.py`);
  the voxel extractor (`tools/stl_to_tree.py`) and its pitch/max-lumen/spur/min-vessel
  knobs are command-line only.
- **Aneurysms (Kawasaki) are lumen, not lesion context.** In the inscribed-sphere
  fallback an ectatic run longer than 3 median radii is kept as measured
  (`topology._long_runs`): VMR 0173's LAD_prox runs into a 7.8 mm giant aneurysm and the
  refill extrapolated the taper through it to a 0.48 mm "throat". The solver side
  (`Params.pde_keep_ectasia`: PDE follows the lumen over bulges reaching 1.5x the
  reference) took 0173 from |e| 0.192 to 0.070 but cost 0069 0.017 -> 0.032, so it is
  OFF in MEASURED_GEOMETRY; 0173 stays the cohort's worst case (and is invalid at rest:
  34-67% mass imbalance inside a 27x-area aneurysm).
- **A closed aortic-root bulb cut open once** (no aortic outlet: the Carson 2019 FFR
  benchmark surfaces) used to start the coronary inside the 13-17 mm bulb. An inlet
  loop of aortic calibre (>= `Config.aorta_min_radius_mm`) now goes through
  `topology.mark_aortic_stump`: the vessel starts where it leaves the union of the
  bulb's inscribed spheres, exactly like `mark_aorta`. Loops under 0.15 mm radius are
  surface holes, not vessel ends (a 0.04 mm one grew a 0.3 mm "RCA").
- **CT exports are in DICOM LPS.** With the default RAS the left tree was named RCA;
  pass `--coord-system LPS` (viewer: frame) when the STL comes from CT coordinates.
- Slices are skipped wherever a vessel's tube still overlaps a neighbour's at a junction
  (`_overlap_zone`). A fixed 1.3 R margin was not enough: side branches of r ≈ 0.8 mm
  read up to 2.5 mm through the merged lumen.
- **With an aorta, the coronary ostia are the first N (=2) branches above the valve**,
  not the two widest. On VMR 0069 (caps removed using its SimVascular cap surfaces) the
  arch branches (r 4.7, 3.4 mm) out-ranked both coronaries and were named RCA/LM. By
  position, RCA/LM come out right (checked against the `rca_br1`/`lca_br*` cap names).
- **LM ends at its first bifurcation whose children are comparable by MEDIAN calibre.**
  0069 is a Kawasaki case: an aneurysm put one child's proximal radius at 4.35 mm
  against 0.96, so the proximal-radius test read the true LAD/LCx split as minor.
- The spec this was built from wrote RCA at "−X" in RAS. In RAS +X is patient
  **right**, so RCA is +X; `naming.py` uses the standard frames.

Real anatomy from the Vascular Model Repository (PLAN.md Step 3) — no login required:
```
python tools/fetch_vmr.py --list-coronary              # 87 coronary models
python tools/fetch_vmr.py --smallest-cad 3 --out vmr   # geometry only, ~0.5 MB each
python tools/fetch_vmr.py 0171_H_CORO_KD --results 3D_FSI_HYPER_VTP --out vmr
python tools/vmr_to_stl.py vmr/0250_H_CORO_CAD --out stl/vmr0250.stl
python tools/stl_to_tree.py stl/vmr0250.stl --units mm --out trees/vmr0250.json
python tools/solve_extracted.py trees/vmr0250.json
# THE accuracy check for solver/extractor changes: every downloaded 3D result
python tools/fetch_vmr.py 0171_H_CORO_KD --results 3D_FSI_HYPER_VTP,3D_FSI_REST_VTP --out vmr
python tools/validate_3d.py --all                         # -> validation/summary.md
python tools/validate_3d.py --cases 0069_H_CORO_KD --modes matched --param friction_zeta=2
python tools/validate_3d.py --cases 0171_H_CORO_KD --tree 0171_H_CORO_KD=trees/x.json
```
`validate_3d.py` extracts each 3D run's own surface (cached), maps leaves to 3D caps,
and runs **matched** (3D inlet pressure + 3D cap flows: geometry and 1D physics only),
**matched_bc** (plus the run's measured Pim(t) from cort.dat; 0068-0074 only),
**predict_calibre / predict_per_terminal** (what the app does: the patient's clinical
HR/BP and the app's outlet model; `--param _calibre_scale=X` REPLACES the flow scale).
The aortic inlet is the cap with the most flow, not the widest (0177's descending-aorta
outlet is wider than its inlet). It scores FFR per vessel, pressure along vessels, pressure waveforms
at probe sites, outlet flow waveforms, and with a `*_VTU` download, section velocity.
Its own integration is tested on synthetic data (`tests/test_validate_3d.py`).

**Against INVASIVE FFR** (Carson et al. 2019: 10 patients, 14 lesions; data and site
rule in the script's docstring; `../ffr_benchmark/`, see `../DATA.md`):
```
python tools/benchmark_ffr.py --data "../ffr_benchmark/data/1D Meshes" --work /tmp/bench
```
Result (app path, 2026-12-07): 13/14 sites scored (P4 refused: 17.7% imbalance at a
1.9 mm LM), mean diff +0.094, MAD 0.094 -- the paper's 3D method M2 0.096, 1D M1 0.068,
M3 0.104, M4 0.269. **It never calls a lesion positive** (0/2 found; P7 LAD 0.75 -> 0.977,
P10 0.72 -> 0.929): 1D under-reads the drop everywhere, as calibre flow (36-310 mL/min
hyperemic here, vs M1's 325-454) predicts. This is the open problem.

Things real data forces that synthetic data does not:

- **Units vary per model** — 0250 is mm, 0171 is cm. Confirm with the preflight extent
  print; a 10x error is silent and fatal through `1/r⁴`.
- **`rtree` must be installed.** Without it trimesh raises on multi-polygon sections and
  85% of slices fail silently.
- **Use `--pitch-mm ~0.12` and leave `--spur-mm 0`.** A 1.5 mm spur threshold collapsed a
  whole tree into one 201 mm path.
- **Reference taper is exponential, not linear**, with truncation at clinical calibre —
  a straight-line reference reads natural distal tapering as a 94% lesion.
- **Real solves are slow**: 1.25 mm vessels against `min_cells=6` give ~323k steps/cycle
  versus ~23k for synthetic trees.

## Native solver (`../coronary1d_rs`)

The time loop is ported to Rust in a **sibling directory**; this project is unchanged
except that `stl_viewer.py` prefers the native solver when it is built.

```
cd ../coronary1d_rs && cargo build --release
python solve_native.py <tree.json> --out-json <ffr.json>   # drop-in for solve_extracted.py
python validate.py                                         # both solvers, whole corpus
```

**Measured over all 17 committed trees: 1752.8 s -> 16.4 s, 107x, worst |ΔFFR| 1.12e-13.**
On `svCoronaryNormal` 967.4 s -> 6.2 s (155x), same cycle count, same convergence
residuals. It is the same algorithm compiled, not an approximation — unlike every
parameter knob tried for speed, which all cost false positives.

Only the time loop is ported, because that is where the cost is: `_boundaries`/junction
Newton is ~85% of a solve in scalar Python, while `_interior` is ~7% and already numpy.
Geometry, stenosis detection, `Network`, Windkessel calibration and `summarize` stay in
Python — milliseconds per case, and they carry the fiddly logic. (Same measurement is why
JAX was rejected: it accelerates the 7%.)

**The native path implements both outlets**: RCR and, since 2026-12-05,
`outlet_model='coronary'` (RCRCR + intramyocardial pressure). Coronary parity with Python
on `examples/tree_44.json`: max |ΔFFR| 2.3e-14, 51.5 s → 0.6 s. Any other outlet model
raises rather than silently marching the wrong outlet.

**Current state and next actions are in `PLAN.md` §0** (handoff note, 2026-12-05).

Desktop GUIs (tkinter):
```
python coronary_gui.py              # solves a tree JSON, colour-coded FFR
python stl_viewer.py [file.stl]     # STL + extracted centerline, GEOMETRY ONLY
```

`stl_viewer.py`: drag an `.stl` onto the window (needs `tkinterdnd2`; the Open… button
works without it), then **1. Extract tree** → **2. Solve FFR**. Both stages run as
subprocesses on a worker thread with live log streaming; results cache to
`trees/_v_<stem>.json` and `trees/_v_<stem>_ffr.json` and reload instantly on the next
drop, which matters because a solve is ~9 minutes.

The 3D panel draws the lumen as a point cloud with the centerline on top, coloured either
per vessel or **per point by FFR** (green 1.00 → amber 0.80 → red ≤0.70), so *where*
pressure is lost is visible rather than just the per-vessel total.

The side panel shows the JSON tree **as a tree** — each vessel nested under its parent,
with length, `r_min`, max DR, FFR and lesion count. A flat list hid the one thing that
matters about an extraction, its branching structure; nested, a merged or missing branch
is obvious, as are the short segments that dominate solve time (`root1` at 2.1 mm).

**A slow solve usually means false lesions, not a slow solver.** `geometry.py` cuts a
segment at every lesion and `dt` follows the smallest cell anywhere (CFL), so spurious
lesions fragment the mesh: svCoronaryNormal's 23 false lesions gave 38 segments with a
2.09 mm minimum, `dt` 13.7 µs and 65,827 steps/cycle against a generated tree's 12
segments, 36.3 µs and 24,819 — 7x the work, 548 s versus ~70 s. Check the lesion count
before blaming the solver.

It will not guess two things silently:
- **Units — and it now REFUSES an implausible choice.** Preselecting the right one was not
  enough: a real run with `--units mm` on the cm `svCoronaryNormal` mesh made a **13 mm
  "heart"**, so `min_lumen_mm`/`min_vessel_mm` annihilated the tree and left **one 1.29 mm
  fragment** after minutes of voxelising. Extraction is now blocked unless the chosen unit
  puts the object in 40–300 mm, with a "force units" override for genuine small parts
  (a single-vessel STL). 0250 is mm; 0171 and svCoronaryNormal are cm.
  That diagnosis took seconds *only because the tree carries `_args`* — always keep
  provenance.
- **Aorta masking.** `--max-lumen-mm` is on the toolbar. Without it `svCoronaryNormal.stl`
  fits a reference radius of **393 mm**, and `vmr0069.stl` traces the **aortic arch** —
  13 vessels at 5–9 mm, one reaching 111 mm. The viewer renders that failure recognisably
  in one glance, which is the whole reason to look at geometry before believing FFR.

**A cached FFR is checked against the tree on screen.** A result from a broken 1-vessel
run was once drawn over a 15-vessel tree with *zero* names in common: every vessel fell
through to a default of 1.0 and rendered green, claiming "FFR 1.239" — a value that cannot
exist. Now a result whose names don't match at least half the tree is refused, a vessel
with no result is drawn **grey rather than green** (unknown must not look healthy), and any
FFR above 1.05 is flagged.

**The lumen point cloud follows the tree.** Sampling the mesh uniformly is useless here —
a coronary mesh's surface area is dominated by the aortic root, so a few thousand uniform
points leave the coronaries bare and you cannot see whether the centerline sits inside the
vessel, which is the only reason to look. Once a tree exists the budget goes to vertices
within 6 mm of it.

**The colours are not a clinical result.** On `svCoronaryNormal.stl`, where the true answer
is FFR ≈ 1.0 everywhere, the pipeline still invents 22 lesions and reads down to 0.81
(mean error ~0.073). Cross-check the lesion list against the geometry before believing any
of it.

Dropped paths here contain spaces and parentheses (`New folder (5)`), and `tkinterdnd2`
only braces them sometimes — `_on_drop` handles both the braced and bare forms.

**Rendering rule — do not undo this.** The tree is drawn as a **single
`Line3DCollection`**, not one artist per segment. The first version called `ax.plot()` per
segment: ~7500 artists for a 15-vessel tree, and rotation was unusable. Measured after the
change: **2 collections, 27 ms rotate-only, 44–67 ms full redraw**. Centerlines are
decimated to `MAX_SEG` segments (the FFR gradient does not need 500), the lumen is a
`MAX_MESH_PTS` point cloud that can be hidden, and the view frames on the *tree* when one
exists — framing on the whole mesh lets a tall aortic root push the coronaries into the
lower third.

## Architecture

The package `coronary1d/` is a pipeline, wired together in `coronary1d/__init__.py`:

1. **`geometry.py`** (`load_tree`) — parses a tree JSON into `Vessel` dataclasses (one per named
   segment, linked by `parent`/`children` name strings). Each vessel carries a radius profile.
   Stenoses are detected automatically by comparing the actual radius profile against a *linear
   end-to-end taper baseline* (`detect_stenoses`): any dip exceeding `sten_extent_thr`/`sten_min_dr`
   is pulled out as a `Stenosis` object (position, reference/min radius, `Iv`/`Ia` integrals for the
   lumped-loss model) and the PDE geometry uses the healthy baseline there instead — the stenosis's
   hemodynamic effect is applied as a lumped pressure-drop junction, not resolved by the PDE mesh
   (see Itu et al. 2016, Eq. A6). Lesions whose cut points end up closer than dx/2 (the end-margin clamp
   stacks every dip near a vessel end onto one point) are merged into one element by
   `_merge_close`, exactly: Iv and Ia add, and the throat is chosen so kt equals the sum.
   Before that, a 0.02 mm segment between them set dt = 0.4 us and an extracted VMR 0171
   tree "converged" to FFR 18146. Vessels can also be specified parametrically via `r0_cm`/`r_end_cm`
   + an explicit `"stenosis": {severity, position, length_cm}` block instead of a full profile.

2. **`network.py`** (`Network`) — the key structural idea: every vessel is cut into segments at
   stenosis boundaries, and **all segments across the whole tree share one flat set of numpy node
   arrays** (`x`, `A0`, `beta`, `c0`, etc.), so the interior PDE update is a handful of vectorized
   numpy ops over the entire tree at once rather than per-vessel loops. `Network` also builds the
   connectivity: `roots` (inlets), `terminals` (leaf outlets), and `junctions` — a list of dicts of
   kind `"bif"` (n-way bifurcation, mass + pressure continuity) or `"sten"` (lumped stenosis element
   between two segments of the same vessel).

3. **`windkessel.py`** (`calibrate_outlets`, `hyperemic`) — assigns each terminal vessel an RCR
   (R1-C-R2) Windkessel. Terminal resting flows are split either by explicit `terminal_flows`
   overrides or by Murray's-law-style allometric scaling (`r_distal ** flow_exponent`) among the
   rest, matched to a target total resting flow. `R1` is capped at the vessel's characteristic
   impedance; `R2` is sized from a target rest time-constant `tau_rest`. `hyperemic()` derives the
   vasodilated (low-resistance) state from the resting one via `hyperemia_factor`.

4. **`waveforms.py`** (`aortic_pressure_fun`) — builds the periodic inlet pressure function, either
   from a CSV or a synthetic systolic-upstroke + diastolic-decay + dicrotic-notch shape.

5. **`solver.py`** (`Solver`) — explicit 2nd-order MacCormack time-marching of the reduced
   Navier-Stokes system (`A_t + q_x = 0`, momentum with a `beta*A^1.5` elastic pressure closure) over
   the shared node arrays, alternating forward/backward sweeps each step for symmetry. Boundaries and
   internal junctions (bifurcations, stenoses, RCR outlets, the pressure inlet) are solved implicitly
   each step via Newton iteration on characteristic variables (`_solve_jn`, `_boundaries`). Runs
   cycles until outlet-flow periodicity converges (`par.tol`, between `min_cycles` and `max_cycles`),
   and tracks a numerical-noise diagnostic (2nd-difference RMS at segment ends) to flag under-resolved
   runs.

6. **`ffr.py`** (`run_case`, `summarize`) — orchestrates a **rest** run followed by a **hyperemia**
   run (same tree, swapped Windkessel resistances) via `run_case`, then `summarize` converts
   time-averaged nodal pressures from the hyperemia run into per-vessel FFR (`p_mean / p_aortic_mean`)
   along each vessel's centerline, plus per-stenosis pressure-drop/FFR-jump detail.

`run_ffr.py` is the CLI entry point stitching these together; `coronary_gui.py` is a tkinter desktop
front-end that calls the exact same `coronary1d` functions in-process (see `run_simulation` in that
file) and adds live plotting/color-coded FFR visualization. `coronary1d/plots.py` provides a
matplotlib 3-panel summary (outlet pressures, outlet flows, virtual pull-back FFR curves) used by
both the CLI (`--plot`) and the GUI.

`coronary_tree_generator_v2.py` is a separate, independent tool (not imported by the solver) that
synthesizes random trees in the same JSON schema the solver consumes, with configurable
`--disease-mode` (healthy/mild/severe/mixed) controlling injected stenosis severity — used to produce
batches of synthetic test cases (see `generated_trees/`, `examples/`).

## Units and conventions

- All internal computation in `coronary1d/` is **SI units** (m, kg, s, Pa) — see `params.py`.
- Tree JSON files and most CLI flags use **clinical units** (cm, mmHg, mL/s) and are converted at
  the boundary (e.g. `run_ffr.py` multiplies `--q-rest-ml-s` by `1e-6`).
- `Params` (`coronary1d/params.py`) is the single source of truth for every tunable constant
  (blood rheology, wall elasticity law, numerics, stenosis detection thresholds, microvasculature
  calibration) — check there before threading a new magic number through the call stack.
