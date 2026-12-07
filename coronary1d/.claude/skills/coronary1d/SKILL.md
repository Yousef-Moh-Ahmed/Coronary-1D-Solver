---
name: coronary1d
description: Operational guide for running, experimenting on, and validating the coronary1d 1D FFR solver in this repository. Use whenever running run_ffr.py, tests/validate.py, coronary_tree_generator_v2.py or coronary_gui.py; writing a diagnostic or sensitivity script against the solver; extracting text from the PDFs in this directory; or changing the physics (tube law, boundary conditions, lesion model) and needing baseline numbers to compare against. Carries measured reference results, the numerical noise floor, and the list of known defects.
---

# coronary1d — operational guide

Architecture and file layout are in `CLAUDE.md`. This skill covers **how to actually run
things here** and **what the numbers should be**.

## 1. Python interpreter — read this first

Use any CPython ≥ 3.10 with the packages in `../requirements.txt`. The project was
developed on CPython 3.14.6 and its numbers were originally recorded under 3.10; the
package is pure numpy and gives identical results on both.

On the **original** development machine `python` on PATH was a broken Microsoft Store
alias stub. If `python --version` prints "Python was not found" on a new Windows machine,
that is the same problem — install Python from python.org or point at the real
interpreter, don't debug the code.

Two rules that save time:

- **Write scripts to a file, then run them.** Passing multi-line Python inline via a
  PowerShell here-string mangles the quoting (`r"..."` becomes `rC:\...`). Use the Write
  tool, then execute the file.
- Reference FFRs below are reproducible to 4 decimals; if yours differ by more than the
  ±0.008 noise floor (§3), suspect the environment before the physics.

## 2. Reference results (re-measured 2026-12-03, `junction_pressure='total'`)

Compare against these after any physics change. All with `flow_exponent=2.7`,
`q_total=6.05e-6` (the mean of `examples/inlet.csv`). Regenerate with the `tools/`
scripts in §4. The authoritative machine-readable copy is `tests/baseline_ffr.json`,
enforced by `pytest -m baseline`.

**`examples/tree_1.json`** — global calibration
```
mean aortic pressure   90.6 mmHg      cycles 3, converged
CFR (hyperemic/rest)   4.01           (target 1/0.24 = 4.17)
Rtot_hyp/Rtot_rest     0.240 on every terminal (r1_cap did not clamp)
```

Hyperemic total coronary inflow — **the fingerprint of the missing-p_ext defect**:
```
mean 24.20 mL/s   CV 0.168   <q^2>/<q>^2 1.028
peak at t=0.085s, i.e. 23 ms BEFORE peak aortic pressure (systole — phase-inverted)
systolic volume share 39.0%     (rest: mean 6.04 mL/s, CV 0.702, systolic 51.8%)
tau: 0.500 s at rest  ->  0.056-0.061 s at hyperemia
R1/Rtot: 0.135-0.143 at rest  ->  0.563-0.598 at hyperemia
```

**`examples/tree_9.json`** — severe lesions
```
LAD_b1   FFR 0.3921  (DR 76%)     LAD  0.9941
LCx_b2   FFR 0.5202  (DR 75%)     LCx  0.9975
RCA_b1   FFR 0.5489  (DR 70%)     RCA  0.9978
```
Bernoulli (|q|q) share of the lumped lesion drop: **87.8% / 86.4% / 83.0%**.
FFR is dominated by the quadratic term and therefore by `par.kt`.

**`examples/tree_44.json`** — the decision-boundary case, use this for sensitivity work
```
RCA_b2   FFR 0.8305  (DR 53%)   threshold is 0.80
```

| perturbation | FFR | flips the call? |
|---|---|---|
| throat radius −10% | 0.7657 | **yes** |
| throat radius +10% | 0.8795 | |
| `hyperemia_factor` 0.20 | 0.7860 | **yes** |
| `hyperemia_factor` 0.30 | 0.8759 | |
| `kt` 1.00 | 0.8711 | |
| `kt` 2.00 | 0.7991 | **yes** |
| `flow_exponent` 2.333 | 0.8412 | no |

Spreads: throat ±10% **0.1138**, hyperemia **0.0900**, `kt` **0.0720** — against ±0.008
for every numerical setting combined. Geometry dominates by ~14x.

## 3. Numerical noise floor — ±0.008 FFR

Measured on tree_9, max |ΔFFR| across all vessels vs default:

```
smooth = 0.0                 0.0053
junction_pressure='static'   0.0067      (non-default since 2026-12-03)
cfl = 0.15                   0.0043
dx = 1 mm                    0.0084
```

**Treat any FFR change below ~0.01 as numerical.** Note `dx` is the largest contributor
and the `--slow` grid-convergence test asserts 0.005 on tree_1 — a thin margin.

## 3b. Solving geometry extracted from a mesh

Set **`taper_grad_len=2e-3`** in `Params`. Default is 0 (plain `np.gradient`), which is
right for the analytic example profiles but fails on measured ones: `network.py` builds
the well-balanced taper source term from `d r/dx`, and sampling noise on a measured
profile becomes a spurious gradient ten times the true taper. Measured consequence — a
healthy branch whose Poiseuille resistance was 8.8% *lower* than ground truth solved to
FFR 0.797 against a true 0.975, with total epicardial loss of 0.18 mmHg.

Round-trip accuracy of the Step 2 pipeline (tree JSON → STL → extraction → FFR), on the
RCA subtree of tree_44: **max |ΔFFR| 0.040**, residual dominated by throat radius read
+9% high (1.069 vs 0.979 mm) at 0.15 mm voxels. See `tools/roundtrip_test.py`.

**Treat any FFR change below ~0.01 as numerical, not physical.** Discretisation error at
the default `dx = 2 mm` is the largest contributor. Do not attribute sub-0.01 shifts to a
physics edit.

Runtime: **49–78 s** per tree per state. Use `do_rest=False` to halve it when only
hyperemia matters.

## 3c. Real anatomy (Vascular Model Repository)

No login. Projects are flat, results are nested — the paths differ:
```
https://www.vascularmodel.com/svprojects/<MODEL>.zip
https://www.vascularmodel.com/svresults/<MODEL>/<MODEL>_<SIM>.zip
```
Index: `SimVascular/vascularmodel` on GitHub, `dataset/dataset-svprojects.csv` and
`dataset/file_sizes.csv`. 87 coronary models (22 CAD, 24 healthy, 27 Kawasaki, 14 vein
graft). Tools: `fetch_vmr.py`, `vmr_to_stl.py`, `validate_3d.py` (1D vs every downloaded
3D result: FFR, pressure/flow waveforms, rest + hyperemia).

**The 3D oracle:** hyperemic result archives contain `average_result.vtp` with a
`pressure_avg_mmHg` field — already cycle-averaged, which is what FFR is defined on, so
no time integration is needed. Note the time-resolved files name the field `pressure`
instead. Most results are 0.5–6 GB; `0171_H_CORO_KD_3D_FSI_HYPER_VTP` is 32 MB.
Measured on it: **FFR_3D 0.723–0.971**, 6 of 20 vessels at or below 0.80.

**Reference numbers (2026-12-07; re-measure after any solver/extractor/BC change):**
`validate_3d.py --all` on 14 Kawasaki patients, median per-patient mean |FFR error|:
matched 0.039 hyper / 0.029 rest; predict (calibre flow, the app) 0.059 / 0.032;
per-terminal 0.150 / 0.093. `benchmark_ffr.py` (Carson 2019, invasive FFR): 13/14 sites,
mean diff +0.094, MAD 0.094, positives found 0/2. svCoronaryNormal through the app:
FFR 0.803-0.987, 0/16 at or below 0.80 -- the margin is 0.003, so any change that adds
flow or loss will show up here first.

**Traps that only real data exposes:**

| trap | symptom |
|---|---|
| units differ per model (0250 mm, 0171 cm) | silent 10x error through `1/r⁴` |
| `rtree` not installed | 85% of slices fail silently behind a bare `except` |
| `--spur-mm 1.5` | a whole tree collapses into one 201 mm path; use 0 |
| linear reference taper | natural distal taper read as a 94% lesion, FFR 0.061 |
| models include an **aortic root stub** | 7–8.8 mm "coronary" radii; isolate the subtree |
| short vessels | `geometry.py` gave a negative stenosis position → negative `dt` |

**Settings for extracted geometry:** `--pitch-mm 0.12`, `--spur-mm 0` (default), and
`Params(taper_grad_len=2e-3)` when solving. Cost is ~162k steps/cycle versus ~25k
synthetic, so expect tens of minutes per solve.

## 4. Diagnostics

**The scripts that produced every number in §2 and §3 live in `tools/`.** Run these rather
than rewriting them:

| script | produces |
|---|---|
| `tools/diag_waveform.py` | §2 waveform table — flow CV, systolic share, peak-flow phase, τ, R1/Rtot. **This is the acceptance test for `PLAN.md` Step 5.** |
| `tools/diag_lesion_decomp.py` | §2 viscous-vs-Bernoulli split, and the §3 numerical noise floor sweep |
| `tools/diag_uncertainty_budget.py` | the tree_44 decision-boundary sensitivity table |
| `tools/diag_kt_morphology.py` | `PLAN.md` Step 7: which lesion shape features FFR responds to. L/D worst 0.1236; asym worst 0.0022 **because the generator makes only symmetric lesions** (asym spans −0.011…+0.020), not because asymmetry is harmless |
| `tools/diag_profile.py` | `PLAN.md` Step 8 cost breakdown. `_boundaries` 88% of runtime, `_interior` 5% — this is why the JAX port was rejected |
| `tools/diag_jacobian.py` | analytic vs finite-difference junction Jacobian (max rel. dev. 1.2e-7 over 4000 captured states), then FFR equivalence of the swap |
| `tools/diag_jac_speed.py` | interleaved same-process A/B of the two Jacobians: 27.51 → 23.55 s, 1.17× |
| `tools/extract_pdf.py` | `python tools/extract_pdf.py "<file>.pdf"` → text beside it |

They derive the repo root from `__file__`, so run them from anywhere. Expect 50–80 s per
solve; the budget script does several.

### Writing a new one

Pattern that works (the solver is importable and cheap to drive directly):

```python
import sys
sys.path.insert(0, "path/to/coronary1d")   # the project root, not the package
from coronary1d import Params, load_tree, run_case, summarize
from coronary1d.params import MMHG

par = Params(flow_exponent=2.7)          # any Params field is overridable here
V = load_tree("examples/tree_44.json", par)
case = run_case(V, par, q_total=6.05e-6, do_rest=False, verbose=False)
S = summarize(case, par, V)
```

Useful internals:
- `case["hyperemia"]["rec"]` — per-timestep records: `t`, `pa`, `qin`, `qout`, `pends`
- `case["hyperemia"]["q_mean"]` / `["p_mean"]` — cycle-averaged nodal fields
- `case["wk_rest"]` / `["wk_hyp"]` — per-terminal `R1`, `R2`, `C`, `Rtot`, `Q_rest`
- `Solver(net, par, wk, ...).sten[k]` — the lumped `kv`, `kt`, `L` coefficients per lesion,
  for decomposing a pressure drop into viscous vs Bernoulli vs inertial parts
- `net.seg_of_vessel[name]`, `net.segs[s].i0/.i1` — map a vessel to its global node indices

To perturb a lesion throat by a target fraction, scale the radius *deficit* against the
linear baseline rather than scaling radii directly:
`s = (r_ref[k] - r[k]*(1+delta)) / (r_ref[k] - r[k])`, then `r_new = r_ref - (r_ref - r)*s`.

## 5. Known defects — do not rediscover these

1. **No `p_ext(t)` in the tube law.** Still literally true — `p_ref` is a constant scalar
   (`solver.py:27`), so the wall equation has no extravascular pressure.
   **But the old consequence attached to this entry — "hyperemic flow is near-steady and
   systole-peaked" — is now WRONG.** Step 5 added `Params(outlet_model='coronary')`, which
   puts time-varying intramyocardial pressure on `Cim` in the *outlet BC* rather than the
   tube law, and that is sufficient: peak-flow lag moved −22 ms → **+216 ms** (diastolic),
   CFR held at 4.00. Adding `p_ext(t)` to the tube law is now an unquantified refinement,
   not the fix for a known symptom.
2. ~~**`C` is not recalibrated at hyperemia**~~ — **premise falsified, do not "fix".** The
   short hyperemic time constant is not a calibration error: τ = R₂C and R₂ genuinely falls
   under vasodilation, so τ shortening is the physiology. The `R1 = Zc` share is real and is
   capped by `r1_cap` (see defect 4).
3. **`examples/inlet.csv` shape is discarded** — `run_ffr.py:30-33` keeps only its mean. The
   file is also 51.9% systolic by volume, which is atypical for coronary inflow; treat its
   provenance as unverified.
4. **`r1_cap = 0.3` can clamp silently** on thin terminals with high `Zc`, changing the
   achieved hyperemia ratio away from the requested value. Assert it.
5. **`alpha` appears only in the `solver.py` docstring** — the code uses `alpha = 1`. Not
   configurable despite appearances.

Verified *correct*, do not "fix": the well-balanced taper source term in `_fs`, and the
excess-loss bookkeeping that keeps the lumped lesion element from double-counting the
healthy baseline.

## 6. PDFs (not committed: copyrighted. Citations + filenames in `../docs/papers/REFERENCES.md`)

Download them yourself and save them in `../docs/papers/`:

- `itu2016.pdf` — **Itu et al. 2016**, *J Appl Physiol*
  121:42–52. The solver's reference. Reduced-order equations are in the **Appendix, Eqs.
  A1–A6**; Table 1 holds the synthetic-tree generation ranges that
  `coronary_tree_generator_v2.py` implements.
- `guo2024.pdf` — **not a solver paper.** Guo et al. 2024, *Science Bulletin*
  69:1472–1485: clinical validation of a commercial AI CT-FFR product. No equations. Its
  value is the benchmark in §7 and its VAE + POD surrogate design.

Extract text with `pypdf` (available; no PyMuPDF). Page rendering via `pdftoppm` is **not**
installed, so the Read tool cannot open PDFs here — always go through pypdf.

## 7. Accuracy target

Guo et al. 2024, 600 vessels against invasive FFR, per-vessel:

```
accuracy 0.82   AUC 0.82   Pearson R 0.68
sensitivity 0.80   specificity 0.83   PPV 0.74   NPV 0.87
```

That is the deployed state of the art. Anatomy-only CT-FFR does not exceed ~85% because
individual microvascular response to adenosine is not inferable from a scan — the
`hyperemia_factor` sensitivity in §2 is that limit showing up locally.
