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

Real anatomy from the Vascular Model Repository (PLAN.md Step 3) — no login required:
```
python tools/fetch_vmr.py --list-coronary              # 87 coronary models
python tools/fetch_vmr.py --smallest-cad 3 --out vmr   # geometry only, ~0.5 MB each
python tools/fetch_vmr.py 0171_H_CORO_KD --results 3D_FSI_HYPER_VTP --out vmr
python tools/vmr_to_stl.py vmr/0250_H_CORO_CAD --out stl/vmr0250.stl
python tools/stl_to_tree.py stl/vmr0250.stl --units mm --out trees/vmr0250.json
python tools/solve_extracted.py trees/vmr0250.json
python tools/compare_3d.py --result vmr/0171_H_CORO_KD_results \
    --extracted trees/vmr0171.json --units cm
```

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
   (see Itu et al. 2016, Eq. A6). Vessels can also be specified parametrically via `r0_cm`/`r_end_cm`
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
