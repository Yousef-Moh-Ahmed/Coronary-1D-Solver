# Technical Assessment — `coronary1d` 1D Coronary FFR Solver

**Subject:** Verification, physiological fidelity, and uncertainty budget of the
reduced-order FFR solver in this repository, assessed against its reference
publication.

**Reference:** Itu L, Rapaka S, Passerini T, Georgescu B, Schwemmer C,
Schoebinger M, Flohr T, Sharma P, Comaniciu D. *A machine-learning approach for
computation of fractional flow reserve from coronary computed tomography.*
J Appl Physiol 121: 42–52, 2016. doi:10.1152/japplphysiol.00752.2015.
Reduced-order model equations are in that paper's Appendix (Eqs. A1–A6).

**Code assessed:** `coronary1d/` (params, geometry, network, windkessel,
waveforms, solver, ffr, plots), `run_ffr.py`, `tests/validate.py`.

**Status of conclusions:** All quantitative findings below were produced by
running the code in this repository. Reproduction details are in Appendix C.

---

## 1. Executive summary

The solver is a faithful and competently implemented member of the correct model
class. Verification against closed-form solutions passes, and the total
numerical sensitivity of computed FFR across all discretisation and scheme
options is **±0.008**.

Two findings dominate the assessment:

1. **One confirmed physics defect.** The model contains no intramyocardial
   (extravascular) pressure and no myocardial-compression term in the outlet
   model. Computed hyperemic coronary flow is therefore near-steady (CV = 0.167)
   and systole-peaked, where physiological hyperemic coronary flow is strongly
   diastole-dominant (CV ≈ 0.5–0.7). Because 83–88% of the lesion pressure drop
   is carried by a term in |q|q, this biases FFR **high** — the false-negative
   direction.

2. **The solver is not the accuracy bottleneck.** On a decision-boundary lesion
   (FFR 0.830, threshold 0.80), a ±10% throat-radius error moves FFR by 0.114,
   microvascular response uncertainty by 0.091, and the lesion-model constant
   `K_t` by 0.072 — each independently flipping the clinical call. All numerical
   choices combined move it by 0.008.

**Recommendation:** retain and extend the solver; do not re-architect it.
Prioritise (i) adding external pressure, (ii) building a geometry-extraction
pipeline with true perpendicular cross-sections, (iii) morphology-dependent
`K_t` calibration. Performance re-engineering is justified only once (iii)
creates demand for high-volume solves.

---

## 2. The implemented model

### 2.1 Governing equations

Implemented in `coronary1d/solver.py` (`_fs`, `_interior`), in conservative form
over a single flat node array spanning the whole tree:

```
∂A/∂t + ∂q/∂x = 0

∂q/∂t + ∂/∂x [ q²/A + βA^(3/2)/(3ρ) ] = S₂

S₂ = (1/ρ)(dβ/dx)[ A√A₀ − (2/3)A^(3/2) ]        ← stiffness gradient
   + (βA / 2ρ√A₀)(dA₀/dx)                        ← taper / geometry gradient
   − 8πν · q/A                                   ← Poiseuille wall friction
```

This corresponds to paper Eqs. A2 and A4.

**Verified:** `S₂` is the algebraically exact well-balanced decomposition of
`(A/ρ)∂p/∂x` into a flux divergence plus residual source terms. I rederived it
by hand and it matches `solver.py:51-55` term for term, including the −2/3
coefficient. This is the component most often implemented incorrectly in
hand-rolled 1D haemodynamics codes; a wrong version produces spurious pressure
gradients in tapered vessels, which would be indistinguishable from real lesion
drops. It is correct here.

**Deviation — momentum flux correction.** The paper carries a coefficient `α`
on the convective term. The code uses `α = 1` (flat velocity profile) while
simultaneously applying Poiseuille (parabolic-profile) friction of `8πν·q/A`.
This is internally inconsistent but is the near-universal convention in 1D
haemodynamics. `α` appears **only** in the `solver.py` module docstring and
never in executable code — worth noting so a future reader does not assume it is
configurable.

### 2.2 Tube law

| | functional form |
|---|---|
| Paper, Eq. A5 | `p = p₀ + (4/3)(Eh/r₀)·[ 1 − √(A₀/A) ]` |
| Code (`network.py:57`, `solver.py:198`) | `p = p_ref + β·[ √A − √A₀ ]` |

with

```
β      = (4/3)·(Eh/r₀) / (√π · r₀)  =  (4/3)Eh / (√π r₀²)
Eh/r₀  = k₁·exp(k₂·r₀) + k₃          (Olufsen et al. 2000)
k₁ = 2.0 MPa,  k₂ = −2253 m⁻¹,  k₃ = 86.5 kPa
c      = √(β√A  / 2ρ),   c₀ = √(β√A₀ / 2ρ)
```

The code uses the Sherwin/Formaggia β-form rather than the paper's hyperbolic
form. The two agree to first order in area strain and diverge at O(ε²).

**Quantified as immaterial.** At r₀ = 1 mm the code gives c₀ ≈ 13.7 m/s
(physiological). A ±20 mmHg pressure excursion produces area strain ε ≈ 1.3%,
at which the two tube laws differ by **≈ 0.14 mmHg**. Coronary distensibility is
low enough that this choice is irrelevant to FFR. No action required.

**Deviation of consequence:** `p_ref` is a **constant**. See §4.1.

### 2.3 Numerical scheme

| property | value |
|---|---|
| interior scheme | MacCormack predictor–corrector, sweep direction alternating each step |
| relation to paper | MacCormack *is* the predictor–corrector form of Lax–Wendroff — faithful |
| time step | explicit, CFL 0.3 → dt ≈ 3.9×10⁻⁵ s at dx = 2 mm |
| steps per beat | ≈ 23,000 |
| stabilisation | 3-point filter, `smooth = 0.05`, on (A − A₀) and on q |
| periodicity criterion | max relative change in outlet mean flow < 2×10⁻³, 3–10 beats |

### 2.4 Lesion model

Lesions are detected geometrically in `geometry.py:detect_stenoses` as radius
deficits against a **linear end-to-end taper baseline**, with thresholds
`sten_extent_thr = 0.02` (2% deficit defines extent) and `sten_min_dr = 0.10`
(10% minimum to register). The 10% cut-off matches the paper's detection rule.

Detected lesions are **removed from the PDE mesh** — the healthy taper is used
there — and replaced by a lumped element at a segment junction, following paper
Eq. A6:

```
Δp_s = k_v·q  +  k_t·|q|q  +  L·dq/dt
```

| term | code (`solver.py:46-48`) | paper Eq. A6 |
|---|---|---|
| viscous | `k_v = (8μ/π)·∫(1/r⁴ − 1/r_ref⁴)dx` | `μK_v / 2πr₀³` |
| turbulent | `k_t = (ρK_t/2A_ref²)(A_ref/A_min − 1)²`, `K_t = 1.52` | identical in form |
| inertance | `L = ρ·∫(1/A − 1/A_ref)dx` | `ρK_uL_s/A₀` |

**Assessment: an improvement on the reference.** The paper's `K_v` and `K_u` are
fitted scalar coefficients. The code instead integrates the *actual* excess
Poiseuille resistance and excess inertance of the segmented lumen relative to its
healthy reference. This is better-posed — it derives from measured geometry
rather than a tuned constant — and requires no calibration.

**Correct bookkeeping (verified).** Because the PDE retains the healthy taper
through the lesion, the lumped element must supply only the *excess* loss. Both
`k_v` and `L` are integrals of a *difference* against the reference, so no
double-counting occurs. `K_t` is a pure excess term by construction. This is
easy to get wrong and is right here.

`dq/dt` is evaluated by first-order backward difference on the junction flow
stored from the previous step (`self.q_sten`).

### 2.5 Boundary conditions

All closed using characteristic variables `W± = u ± 4(c − c₀)`, extrapolated
from the interior with CFL-weighted upwinding (`solver.py:_chars`).

| boundary | implementation | paper |
|---|---|---|
| **Inlet** (each ostium) | prescribed `p_a(t)` from CSV or synthetic waveform; A from tube law, u from incoming backward characteristic | closed-loop time-varying-elastance heart + systemic circulation |
| **Bifurcation** | n-way Newton: mass conservation + pressure continuity. **Static** pressure by default (`junction_pressure='static'`, `kin=0`); total pressure optional | total pressure continuity |
| **Lesion junction** | 2-unknown Newton: mass + total pressure including `Δp_s` | total pressure + flow continuity |
| **Outlet** | 3-element RCR (R1–C–R2) to constant `p_ven` = 5 mmHg; implicit Newton on A, capacitor by backward Euler | coronary microvascular model accounting for myocardial contraction (their ref. 29) |

**Inlet choice is sound and arguably superior for this application.** FFR's
denominator is cycle-averaged aortic pressure. Prescribing it directly removes a
large error source relative to predicting it from a lumped heart model. Coronary
flow is ~5% of cardiac output, so omitting aorta↔coronary coupling is
negligible. The cost — no inter-ostial coupling, no coronary steal — does not
affect single-territory FFR.

**Junction pressure default deviates from the paper.** Measured cost: 0.0067 FFR
(§3.3). Static-pressure continuity is defensible (it avoids spurious kinetic
energy recovery at bifurcations) but the deviation should be documented since the
reference specifies total pressure.

### 2.6 Outlet calibration

`windkessel.py:calibrate_outlets`:

1. Total resting flow `Q_total` from the mean of the supplied flow CSV (or
   `--q-rest-ml-s`).
2. Distributed across terminals ∝ `r_dist^k` (Murray's law; `k = 3` default,
   `k = 2.7` in the documented invocation; `k = 7/3` Kassab available).
3. Per-outlet `R_tot` from mean pressure minus the epicardial Poiseuille drop
   integrated back along the path to the ostium — i.e. the microvascular
   resistance absorbs only what the epicardial tree does not.
4. `R1 = min(Z_c, 0.3·R_tot)` where `Z_c = ρc₀/A₀`; `R2 = R_tot − R1`;
   `C = τ_rest/R2` with `τ_rest = 0.5 s`.
5. Hyperemia: `R_tot ← 0.24·R_tot`, with `R1` and `C` **unchanged**.

This chain reproduces the paper's methodology (allometric total flow → Murray
split → resistance from mean pressure → resistance reduction for adenosine).

FFR is then computed in `ffr.py:summarize` as cycle-averaged nodal pressure over
cycle-averaged aortic pressure from the hyperemia run — matching the paper's
definition exactly.

---

## 3. Verification results

### 3.1 Analytic verification (`tests/validate.py`)

The existing suite checks against closed-form solutions rather than regression
snapshots — the methodologically correct choice. It covers: steady Poiseuille
flow with an RCR termination; steady lesion drop against the analytic
Young–Tsai quadratic root; FFR monotonicity in severity; tree-wide mass balance;
Murray split reproduction; hyperemic flow-reserve ratio; and optionally grid
convergence. All pass.

### 3.2 Global calibration check

Measured on `examples/tree_1.json`, `q_total` = 6.05 mL/s, `flow_exponent` 2.7:

```
mean aortic pressure      90.6 mmHg
periodicity               converged, 3 cycles
coronary flow reserve     4.02×   (target 1/0.24 = 4.17)
R_tot,hyp / R_tot,rest    0.240 on every terminal (no clamping)
```

Note on a latent trap: `r1_cap = 0.3` did **not** bind here (`Z_c/R_tot` ≈ 0.14),
but on thin distal terminals with high `Z_c` it would, silently altering the
achieved hyperemia ratio away from the requested 0.24. Worth an assertion.

### 3.3 Numerical sensitivity

`examples/tree_9.json`, each variant re-solved from scratch, max |ΔFFR| across
all vessels relative to default:

| variant | max \|ΔFFR\| |
|---|---|
| `smooth = 0.0` (filter disabled) | 0.0053 |
| `junction_pressure = 'total'` | 0.0067 |
| `cfl = 0.15` | 0.0043 |
| `dx = 1 mm` | 0.0084 |

**Conclusion: the numerical floor is ±0.008 FFR.** The 3-point filter — which I
had flagged a priori as potentially over-dissipative, estimating a diffusion
length comparable to a vessel length per beat — costs only 0.005 in practice.
That prior concern is withdrawn. Grid error at the default `dx = 2 mm` is the
largest single numerical contributor and sits marginally above the 0.005
tolerance asserted by the `--slow` convergence check in `validate.py`.

---

## 4. Physiological fidelity

### 4.1 Confirmed defect: no extravascular pressure

**Finding.** `p_ref` in the tube law is a constant (`solver.py:27, 198`). A
repository-wide search for any external-pressure, intramyocardial, myocardial, or
elastance term returns **only the module docstring** — no implementation exists.

**Why this is wrong.** Coronary arteries are embedded in contracting myocardium.
The correct constitutive relation is `p − p_ext(t) = Φ(A)` with `p_ext` tracking
left-ventricular pressure (reaching ~80–120 mmHg subendocardially in systole).
Systolic compression of the intramural microvasculature is what makes coronary
flow **diastole-dominant** — the single most characteristic feature of the
coronary circulation, and uniquely inverted relative to every other vascular
bed. The paper's outlet model explicitly accounts for it; this implementation's
constant-parameter RCR does not.

**Measured consequence** (`examples/tree_1.json`, total coronary inflow):

| | rest | hyperemia | physiological (hyperemia) |
|---|---|---|---|
| mean flow | 6.04 mL/s | 24.29 mL/s | — |
| peak flow timing | t = 0.083 s | t = 0.085 s | mid-**diastole** |
| phase vs. peak Pa | −25 ms | **−22 ms** | strongly lagging |
| systolic volume share | 51.8% | 39.0% | ~20–30% |
| coefficient of variation | 0.704 | **0.167** | ~0.5–0.7 |
| ⟨q²⟩/⟨q⟩² | 1.495 | **1.029** | ~1.25–1.50 |

Peak hyperemic flow occurs 22 ms *before* peak aortic pressure — i.e. during
systole, phase-inverted relative to physiology.

**Compounding mechanism.** `C` is not recalibrated for hyperemia while `R_tot`
falls 4×, so `R1 = Z_c` grows from 13.5–14.3% of terminal resistance at rest to
**56.3–59.8%** at hyperemia, and the outlet time constant collapses:

```
τ_rest = 0.500 s   →   τ_hyp = 0.056–0.061 s
```

At τ ≈ 58 ms against a 917 ms beat, the terminal is effectively a pure resistor.
Flow simply tracks instantaneous aortic pressure, which is why CV falls to 0.167.
The residual 61% diastolic volume share is duty-cycle arithmetic (diastole is
two-thirds of the beat), **not** the physiological mechanism.

### 4.2 Why it matters for FFR specifically

Lumped-drop decomposition, `examples/tree_9.json` at hyperemia:

| vessel | DR | ⟨q⟩ mL/s | Δp viscous | Δp Bernoulli | Δp total | Bernoulli share |
|---|---|---|---|---|---|---|
| LAD_b1 | 76% | 1.75 | 6.65 | 47.37 | 54.02 mmHg | **87.7%** |
| LCx_b2 | 75% | 1.22 | 5.73 | 36.27 | 42.00 mmHg | **86.3%** |
| RCA_b1 | 70% | 1.77 | 6.73 | 32.99 | 39.72 mmHg | **83.1%** |

The dominant term responds to ⟨|q|q⟩, not ⟨q⟩². The model evaluates it at
⟨q²⟩/⟨q⟩² = 1.029 — essentially at the mean flow. Realistic pulsatility
(CV 0.5–0.7) gives 1.25–1.50.

First-order estimate holding mean flow fixed:

| vessel | Δp as computed | Δp at CV 0.5 | Δp at CV 0.7 | implied FFR shift |
|---|---|---|---|---|
| LAD_b1 (76%) | 54.02 | 64.25 | 75.31 | −0.113 to −0.235 |
| LCx_b2 (75%) | 42.00 | 49.84 | 58.30 | −0.087 to −0.180 |
| RCA_b1 (70%) | 39.72 | 46.84 | 54.54 | −0.079 to −0.164 |

**Honest caveat:** these are **upper bounds**. The estimate holds mean flow
fixed, but in a self-consistent solve the extra pressure drop reduces flow, which
reduces the drop — negative feedback that would shrink the true shift materially.
The **sign is robust**: FFR is biased high (optimistic), the false-negative
direction, and the bias grows with lesion severity.

### 4.3 Unused input data

`run_ffr.py:30-33` reads `examples/inlet.csv` — a complete flow waveform — and
retains only its time-average, discarding the shape. Given §4.2, waveform shape
is precisely the information required to correct the dominant error.

Separately, the supplied `inlet.csv` is itself 51.9% systolic by volume
(CV 0.778, peak at t = 0.163 s), which is atypical for coronary inflow and closer
to an aortic or RCA-like profile. **This warrants provenance review** before it
is used as a phase constraint.

### 4.4 Other simplifications (all standard, none urgent)

- No viscoelasticity in the wall law.
- No curvature/tortuosity losses.
- No flow extraction along a segment — flow leaves only at terminals.
- No collateral circulation.
- No autoregulation. Harmless for FFR (hyperemia abolishes it), but it makes the
  "rest" run physiologically uninterpretable; treat rest output as a calibration
  artefact, not a prediction.
- `%DR` is computed as deficit against the linear taper at the lesion centre;
  the paper uses `1 − r_sten/((r_prox+r_dist)/2)`. Near-equivalent, arguably
  better localised. The linear end-to-end baseline is however biased whenever a
  lesion sits near a vessel terminus — see §6.2.

---

## 5. Uncertainty budget

**Test case:** `examples/tree_44.json`, vessel `RCA_b2`, DR 53%, baseline
FFR **0.8303** against a 0.80 threshold — a genuine decision-boundary lesion.
Each row is an independent full re-solve. Baseline reproduces the committed
result in `results/tree_44_ffr.json` (0.8304) to 4 decimal places.

| rank | perturbation | FFR | ΔFFR | flips call? |
|---|---|---|---|---|
| 1 | throat radius −10% | 0.7652 | **−0.0651** | **YES** |
| 1 | throat radius +10% | 0.8796 | +0.0493 | |
| | *spread* | | **0.1144** | |
| 2 | hyperemia factor 0.20 | 0.7853 | **−0.0450** | **YES** |
| 2 | hyperemia factor 0.30 | 0.8760 | +0.0457 | |
| | *spread* | | **0.0907** | |
| 3 | `K_t` = 1.00 | 0.8711 | +0.0408 | |
| 3 | `K_t` = 2.00 | 0.7987 | **−0.0316** | **YES** |
| | *spread* | | **0.0724** | |
| 4 | flow exponent 2.333 vs 3.0 | 0.8407 | +0.0104 | no |
| 5 | **all numerical choices combined** | | **±0.008** | **no** |
| — | missing pulsatility (§4.2, est.) | | sign-certain, magnitude < 0.1 here | likely |

### 5.1 Interpretation

**The solver's numerical contribution is 8–14× smaller than any of the top three
physical/geometric inputs, and is the only entry that does not flip the clinical
decision.**

The radius sensitivity is mechanistically expected, not anomalous. Viscous loss
scales as `1/r⁴`, and `k_t ∝ (A_ref/A_min − 1)²` squares an area ratio on top.
A 10% throat-radius error therefore propagates to roughly a 60% error in the
dominant pressure-drop term. **Throat radius is the highest-leverage quantity in
the entire pipeline, and the code to measure it does not yet exist.**

### 5.2 Irreducible component

The hyperemia-factor spread (0.0907) is **not** a modelling defect. Individual
microvascular response to adenosine is not inferable from anatomy. This is a
hard information-theoretic limit on anatomy-only FFR, and it is the primary
reason the reference publication — and every CE-marked or FDA-cleared CT-FFR
product — reports diagnostic accuracy in the 75–85% band. The budget above is
that figure reproduced in miniature. **Ambition should be calibrated against it:
no solver improvement removes this term.**

---

## 6. Strategic assessment

### 6.1 Is the 1D reduced-order approach still appropriate in 2026?

**Yes, and it remains the production standard.** Reduced-order haemodynamics
underpins the angiography- and CT-derived FFR products in clinical use; the model
class is clinically validated, not legacy.

**Moving to 3D CFD would not address any of the top three error sources.** This
is counterintuitive and worth stating plainly:

- The §4.1 defect is a **boundary-condition** defect. A 3D Navier–Stokes solve of
  the same lumen with the same constant-pressure RCR outlet exhibits the identical
  phase error. Dimensionality is orthogonal to this bug.
- Geometry error is **upstream** of the solver and is inherited unchanged.
- `K_t` disappears in 3D, but is replaced by throat mesh resolution,
  laminar-vs-transitional modelling (post-stenotic Re reaches several hundred at
  hyperemia), and rigid-vs-compliant wall treatment — sensitivities of broadly
  comparable magnitude at ~10³× the cost.

**The sharper critique runs the opposite way: 1D is more than this application
needs.** The solver expends ~23,000 steps per beat resolving pressure waves at
c ≈ 13.7 m/s — a 3 ms transit across a 4 cm vessel — then reports a 917 ms
cycle average. Wave propagation is near-irrelevant to a cycle-averaged pressure
ratio, and §4.1 shows the model is already *behaving* as a resistance network
(CV 0.167). A 0D lumped network reproduces 1D/3D FFR to within ~0.01–0.02 for
exactly this reason.

**But note the dependency:** adding `p_ext(t)` restores genuine pulsatility and
therefore requires a *time-resolved* solve — though still not a *wave-resolved*
one. The proportionate 2026 architecture for this goal is 0D-with-time-varying-
external-pressure. That is a rewrite which buys **throughput, not accuracy**.

> **Gating rule:** migrate to 0D/JAX when the requirement becomes
> *"I need 10³–10⁴ solves"* (parameter fitting, surrogate corpus generation) —
> **not** when the requirement is *"I want more accurate FFR."*

### 6.2 Is the existing code a sound foundation?

**Yes.** The components that are difficult to implement correctly are correct:
the well-balanced taper source term (§2.1), the excess-loss bookkeeping (§2.4),
the characteristic boundary closure (§2.5), and an analytic — not regression —
verification suite (§3.1). Every required change is **additive** (an external
pressure array; a different outlet element) rather than structural.

Maintenance observations, non-blocking:

- `run_ffr.py` and `coronary_gui.py:run_simulation` duplicate parameter-assembly
  logic and have already drifted (the GUI omits `--cfl` and `--terminal-flows`).
  Extract one shared config builder.
- The tree JSON schema has three producers and two consumers with no validation.
  Add a schema check; a malformed `radius_profile_cm` currently fails deep inside
  `Network.__init__` with an opaque error.
- `tests/validate.py` is a standalone script; individual checks cannot be run in
  isolation. Port to `pytest` while preserving the analytic assertions.
- Add an assertion that the achieved `R_tot,hyp/R_tot,rest` equals the requested
  `hyperemia_factor`, to surface `r1_cap` clamping (§3.2).

### 6.3 What is genuinely dated

**The surrogate design — which has not been written.** The reference paper's
28 hand-engineered local/upstream/downstream features feeding a four-hidden-layer
(256/64/16/4) sigmoid MLP with autoencoder pretraining and Xavier initialisation
is 2015-era practice. The vessel tree is natively a graph; a GNN over segments
supplies the correct inductive bias and learns the upstream/downstream
aggregation that the paper hand-crafts. The obsolete version can simply be
skipped.

`coronary_tree_generator_v2.py` already implements the paper's Table 1 generation
ranges (root radius 0.15–0.35 cm, Murray exponent 2.1–2.7, length 1.5–4 cm,
taper −20/+5%), so the training-corpus generator exists and is faithful.

---

## 7. Recommendations

> ### ⚠️ SUPERSEDED — see `PLAN.md`
>
> **The ordering in this section is obsolete.** It was written before two publications
> corrected the priority of the extravascular-pressure fix:
>
> - **Choi et al. 2026** (*Ann Biomed Eng*, polynomial-chaos UQ over 17 physiological
>   parameters) found myocardial compression to be the dominant contributor to FFR
>   **variability** — but also reported that *"the limited influence of detailed pulsatile
>   inflow information on cycle-averaged FFR supports the practical use of steady or
>   quasi-steady assumptions."*
> - **Guo et al. 2024** (*Science Bulletin*) describes a deployed commercial CT-FFR system
>   using **steady flow resistances** — no compliance, no pulsatility, no intramyocardial
>   pressure — achieving accuracy 0.82 / AUC 0.82 on 600 vessels against invasive FFR.
>
> **Reconciliation:** compression dominates the uncertainty *band*; well-calibrated
> resistances get the *central estimate* right. So `p_ext(t)` is a band project, not an
> accuracy project, and it belongs **after** the geometry pipeline — which the §5 budget
> already identified as the rank-1 error source by a factor of eight.
>
> The §4.2 FFR-shift estimates (−0.08 to −0.24) were flagged as upper bounds at the time;
> the true effect is **materially smaller**. The *direction* and the *mechanism* still hold.
>
> Everything in §1–§6 of this report stands. Only this section's ordering changed.
> **Current plan: `PLAN.md` §2.** Mapping: Priority 1 below → PLAN Step 5; Priority 2 →
> Step 2 (now the first substantive step); Priority 3 → Step 7; Priority 4 → Step 8;
> Priority 5 → Step 9. PLAN additionally adds Step 0 (baseline freeze), Step 1
> (svZeroDSolver cross-check), Step 3 (real-anatomy validation) and Step 6 (formal UQ),
> none of which appear below.

Ordered so that each step establishes the justification for the next.

### Priority 1 — Add extravascular pressure `p_ext(t)`

*Addresses §4.1. Effort: ~30 lines.*
*→ Reprioritised to `PLAN.md` Step 5. See the notice above.*

Introduce a time-varying external pressure entering the tube law as
`p − p_ext(t) = β(√A − √A₀)` and propagating into the recorded pressure field.
Drive it from a scaled LV pressure waveform with a per-terminal transmural
weighting (subendocardial territories see near-LV pressure; subepicardial see
much less). Pair with an intramyocardial-pump outlet element in place of the
constant-parameter RCR.

Sequence this **before** Priority 3: it restores the pulsatility that makes `K_t`
sensitivity physically meaningful, and it will *increase* the measured `K_t`
leverage.

### Priority 2 — Build geometry extraction with true cross-sectional area

*Addresses the rank-1 budget entry. No code currently exists.*

Pipeline: surface conditioning (`trimesh` + `pymeshfix`; coronary STLs are
typically non-manifold at bifurcations, which breaks every skeletoniser) →
centreline and branch graph (**VMTK** `vmtkcenterlines`/`vmtkbranchextractor` as
the reference path; **PyGEL3D** local-separator skeletonisation as a lighter
mesh-native alternative; EDT + `skimage.skeletonize_3d` + `skan` as fallback) →
`networkx` tree rooted at the ostium.

**Mandatory requirement:** derive `A₀(x)` from **true perpendicular
cross-sections** (`vmtkcenterlinesections`, or plane-slicing via
`trimesh.intersections.mesh_plane`), taking `r_eff = √(A_perp/π)`. Do **not** use
maximal-inscribed-sphere radius. Coronary lesions are characteristically
eccentric; an inscribed sphere contacts only the minor axis and under-reads
exactly at the throat, where §5.1 shows the error is quadratically amplified.

Also replace the linear end-to-end healthy-reference taper with a robust fit
(quantile or RANSAC regression per branch), regularised across bifurcations by
Murray's law. The current baseline is biased whenever a lesion sits near a vessel
terminus (§4.4).

### Priority 3 — Make `K_t` morphology-dependent

*Addresses the rank-3 budget entry and the model's accuracy ceiling.*

`K_t = 1.52` derives from Young & Tsai's 1973 experiments on axisymmetric rigid
stenosis models. It currently carries 83–88% of the lesion pressure drop (§4.2)
for severe disease. Replace the scalar with a function of lesion morphology —
eccentricity, length, entrance/exit angle, Reynolds number — fitted against a few
hundred 3D reference solves or phantom measurements.

This is the highest accuracy-per-effort item available and it is
**solver-agnostic**: the calibration transfers unchanged to a 0D or JAX
reimplementation.

### Priority 4 — Performance re-engineering

*Gated on Priority 3 creating demand for 10³–10⁴ solves. Current cost:
49–78 s per tree per state.*

Port to JAX (`jax.numpy` + `diffrax`). The spatial discretisation is already
fully vectorised over flat node arrays, so the port is largely mechanical; the
Newton junction solves need `lax.custom_root` or implicit-function-theorem
gradients. The decisive benefit is **autodiff**: it converts the solver into an
invertible model, enabling gradient-based fitting of microvascular resistances,
`K_t`, and the hyperemia factor against measured FFR instead of manual tuning.

Alternative if owning the numerics is undesirable: adopt `svZeroDSolver`
(purpose-built, stenosis elements, Python API, millisecond solves) or Nektar++
for a higher-order 1D DG scheme. **Retain the present numpy implementation as the
reference oracle for cross-validation in either case.**

### Priority 5 — GNN surrogate

*Gated on Priorities 1–3.*

Train a graph neural network (PyTorch Geometric) over vessel segments using the
existing synthetic-tree generator as the corpus. **Do not begin before
Priorities 1–3 are complete:** training a surrogate on a model with a known
systematic bias (§4.2) encodes that bias permanently and accelerates its
delivery.

### Not recommended

- Rewriting the solver core for accuracy. Measured benefit ceiling: 0.008 FFR.
- Migrating to 3D CFD as the production engine (§6.1). 3D is appropriate as a
  *calibration oracle* for Priority 3, not as the pipeline.
- Any surrogate work before Priority 1.

---

## Appendix A — Parameter reference

From `coronary1d/params.py`, SI units throughout. Clinical units are converted at
the CLI/JSON boundary only.

| group | parameter | value |
|---|---|---|
| blood | ρ, μ | 1060 kg/m³, 3.5 mPa·s |
| wall | k₁, k₂, k₃ | 2.0 MPa, −2253 m⁻¹, 86.5 kPa |
| numerics | dx, min_cells, cfl, smooth | 2 mm, 6, 0.3, 0.05 |
| convergence | min/max cycles, tol | 3 / 10, 2×10⁻³ |
| lesion | `kt`, extent thr, min DR | 1.52, 0.02, 0.10 |
| junction | `junction_pressure` | `'static'` |
| micro | q_rest_total, flow_exponent | 4 mL/s, 3.0 |
| micro | hyperemia_factor, τ_rest, r1_cap | 0.24, 0.5 s, 0.3 |
| micro | p_venous | 5 mmHg |

---

## Appendix B — Finding index

| § | finding | severity | status |
|---|---|---|---|
| 5.1 | FFR dominated by throat-radius accuracy; extraction code absent | **high** | measured |
| 4.1 | no extravascular/intramyocardial pressure; hyperemic flow phase-inverted and near-steady | medium ⚠️ | measured |
| 4.2 | Bernoulli term is 83–88% of lesion drop, evaluated at ⟨q⟩² not ⟨\|q\|q⟩ → FFR biased high | medium ⚠️ | measured, **magnitude revised down** |
| 4.1 | `C` not recalibrated at hyperemia → τ collapses 0.50 s → 0.058 s, R1 reaches 60% of R_tot | medium | measured |
| 6.3 | `K_t` = 1.52 fixed from 1973 axisymmetric rigid-tube data | medium | assessed |
| 4.3 | `inlet.csv` waveform shape discarded; file provenance also questionable | medium | measured |
| 3.2 | `r1_cap` can silently alter achieved hyperemia ratio | low | latent |
| 2.1 | `α` = 1 with Poiseuille friction; `α` documented but not implemented | low | conventional |
| 2.5 | bifurcations use static not total pressure (0.0067 FFR) | low | measured |
| 6.2 | CLI/GUI config duplication, already drifted; no JSON schema validation | low | code health |
| 2.2 | tube law form differs from paper Eq. A5 (≈0.14 mmHg) | **none** | dismissed |
| 2.1 | well-balanced taper source term | **none** | verified correct |
| 2.4 | excess-loss bookkeeping avoids double counting | **none** | verified correct |
| 3.3 | total numerical sensitivity ±0.008 FFR | **none** | verified |

---

## Appendix C — Reproduction

**Environment caveat.** The committed `__pycache__` is CPython 3.10. All results
here were produced with CPython 3.14.6 (numpy present), the only interpreter
available on this machine — `python` on `PATH` resolves to a Microsoft Store
stub. The code is pure numpy and ran without modification; the baseline
reproduced `results/tree_44_ffr.json` to 4 decimals, so no version effect was
observed. Re-verify under 3.10 before citing externally.

**Source PDF.** Text extracted with `pypdf` (11 pages) to compare Appendix
Eqs. A1–A6 against the implementation.

**Baseline invocation.**

```bash
python run_ffr.py examples/tree_44.json --flow-csv examples/inlet.csv --flow-exponent 2.7
python tests/validate.py --slow
```

**Analysis scripts** (written for this assessment; in the session scratchpad, not
committed):

| script | produces |
|---|---|
| `extract.py` | paper text → `itu2016.txt` |
| `diag.py` | §3.2 calibration, §4.1 waveform table, `inlet.csv` characterisation |
| `diag2.py` | §4.2 lumped-drop decomposition, §3.3 numerical sensitivity |
| `budget.py` | §5 uncertainty budget (throat perturbation scales the radius deficit to hit an exact target `r_min`) |

Runtime ≈ 50–80 s per tree per state; the §5 budget is ~200 s for three variants.

**Literature values used as comparators,** flagged for independent verification:
hyperemic coronary flow CV ≈ 0.5–0.7 and systolic volume share ≈ 20–30% are
taken from typical Doppler flow-wire waveform characteristics, not from a
specific cited measurement series. The §4.2 FFR-shift estimates are first-order
upper bounds (mean flow held fixed; see the caveat in that section).
