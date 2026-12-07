# coronary1d — handoff package

Non-invasive **FFR (Fractional Flow Reserve)** from coronary anatomy alone: a 1D reduced
Navier–Stokes solver on coronary trees, plus a pipeline from a CT-derived surface mesh
(STL) to a solver-ready tree. It reimplements the reduced-order model of Itu et al. 2016
(*J Appl Physiol* 121:42–52; citations in `docs/papers/REFERENCES.md`).

FFR ≤ 0.80 is the clinical threshold for a flow-limiting lesion. **This is a research
code and its output is not a clinical result.** Against invasive FFR (10 patients, 14
lesions) it reads high by 0.09 on average and found neither of the 2 significant
lesions (see `coronary1d/PLAN.md` §0).

## Layout

```
coronary1d_handoff/
├── README.md              ← you are here
├── CLAUDE.md              ← short pointer for Claude Code
├── requirements.txt
├── DATA.md                ← provenance + regeneration of EVERY data file; what to download
├── coronary1d/            ← MAIN PROJECT (Python). Start here.
│   ├── PLAN.md            ← §0 "Where to pick up" = current state + next actions
│   ├── CLAUDE.md          ← full working guide: commands, architecture, hard-won rules
│   ├── TECHNICAL_REPORT.md   professional write-up
│   ├── EXPLAIN_SIMPLE.md     the same, for a non-specialist
│   ├── coronary1d/        ← the solver package (geometry, network, windkessel, solver, ffr)
│   ├── tests/             ← pytest: analytic checks, Jacobian, schema, FFR baseline
│   ├── stlprep/           ← STL→tree extractor (Voronoi + Eikonal): the app's only one
│   ├── tools/             ← validate_3d.py (vs 3D CFD), benchmark_ffr.py (vs invasive
│   │                        FFR), preprocess_stl.py, VMR fetch, diagnostics
│   ├── examples/, generated_trees/   17 synthetic test trees
│   ├── trees/             ← trees extracted from real meshes (carry their extraction args)
│   ├── stl/               ← VMR meshes 0069/0171/0250 + small synthetic meshes with truth
│   ├── vmr/0069_H_CORO_KD/   boundary-condition files from the 3D CFD case (trimmed)
│   ├── svCoronaryNormal.stl  healthy reference mesh (true FFR ≈ 1.0 everywhere)
│   ├── run_ffr.py, coronary_gui.py, stl_viewer.py, coronary_tree_generator_v2.py
│   └── .claude/skills/coronary1d/SKILL.md   reference numbers + known defects
├── coronary1d_rs/         ← native (Rust) time loop, ~100x faster, same results
│   └── diag_mass.py, plot_waves.py   experiments
└── docs/
    ├── figures/           ← latest results (1D vs 3D waveforms, viewer screenshots)
    └── papers/REFERENCES.md  ← citations + DOIs (PDFs are copyrighted, not committed)
```

`coronary1d/` and `coronary1d_rs/` must stay **siblings**: the Rust bridge imports the
Python package from `../coronary1d`.

## Setup

```
python -m venv .venv && .venv\Scripts\activate      # (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt

# optional but strongly recommended — real-anatomy solves take minutes in pure Python
# Rust toolchain from https://rustup.rs, then:
cd coronary1d_rs && cargo build --release
```

Developed on Windows 11 and CPython 3.14; nothing is OS-specific (the native binary is
`coronary_solve.exe` on Windows, `coronary_solve` elsewhere, picked automatically).

## Check it works (about 5 minutes)

```
cd coronary1d
pytest tests/test_jacobian.py tests/test_tree_schema.py       # < 1 s
pytest -m "not slow and not baseline"                        # ~3 min, physics vs closed form
python run_ffr.py examples/tree_44.json --flow-exponent 2.7  # one FFR solve
cd ../coronary1d_rs && python validate.py --quick            # native == Python
```

## Where to continue

Read **`coronary1d/PLAN.md` §0**. In short: with the 3D flows imposed, the 1D model
matches 14 VMR 3D CFD patients to a median 0.039 in FFR; predicting the flow itself
(what the app has to do) doubles that, and on invasive FFR (`tools/benchmark_ffr.py`)
the model under-reads every pressure drop. **Hyperemic flow is the open problem:** a
better flow model, judged on both the 3D cohort and the invasive benchmark.

Rules this project enforces, all learned the hard way (details in `coronary1d/CLAUDE.md`):
tests compare against algebra, so **never loosen a tolerance to make a change pass**;
**record the exact extraction or comparison command** next to any result; and don't A/B
two separate timing runs on a laptop.
