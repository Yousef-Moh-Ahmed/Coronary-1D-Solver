# coronary1d_rs — native time-marching core

A Rust port of the 1D solver's time loop. **Deliberately separate from the Python
project**: `../coronary1d` is untouched except for one opt-in line in `stl_viewer.py`
that prefers this solver when it is built.

## Why only the time loop

Profiling the Python solver (`tools/diag_profile.py`) found the cost is not where it
looks:

```
_boundaries / junction Newton   ~85%   scalar Python, ~1.4M calls per solve
_interior (MacCormack)           ~7%   numpy — already compiled
```

So geometry parsing, stenosis detection, `Network`, Windkessel calibration and
`summarize` stay in Python: they run once per case, cost milliseconds, and carry the
fiddly logic. Only the 85% is ported. (This is also why JAX was rejected earlier — it
accelerates array work, which is the 7%.)

## Measured

| case | nodes | steps/cycle | Python | native | speedup |
|---|---|---|---|---|---|
| `tree_44` (generated) | 145 | 24,819 | 78.8 s | 0.8 s | **105x** |
| `svCoronaryNormal` (extracted) | 396 | 118,532 | 967.4 s | 6.2 s | **155x** |

End-to-end on the real mesh: FFR 0.8162–0.9991, 0/16 vessels at or below 0.80 — the
same numbers the Python solver produced in 967 s.

**Agreement: max |ΔFFR| 7e-14** — machine precision, same cycle count, same convergence
residuals. Verified by `validate.py` across every committed tree.

## Architecture

A standalone executable, not a Python extension. `solve_extracted.py` was already invoked
as a subprocess, so a binary reading JSON and writing JSON drops into the same slot — no
PyO3/pybind11, no Python ABI, no build-system coupling, and the Python solver remains
runnable side by side as the reference oracle.

```
Python  tree.json -> geometry -> Network -> Windkessel -> solver input JSON
Rust    solver input JSON -> time loop -> p_mean/q_mean JSON
Python  -> summarize -> FFR
```

## Build

```
cargo build --release
```

Needs a Rust toolchain. Installed here with the GNU backend, which is user-scoped and
needs no Visual Studio and no admin:

```
rustup-init.exe -y --default-toolchain stable-x86_64-pc-windows-gnu --profile minimal
```

## Use

```
python solve_native.py <tree.json> --out-json <ffr.json>   # drop-in for solve_extracted.py
python bridge.py <tree.json> --both                        # A/B against Python, same inputs
python validate.py                                         # whole corpus, both solvers
```

`solve_native.py` falls back to the Python solver with a printed warning if the binary is
missing, so a machine without the toolchain still works — just slowly.

## Porting notes — the details that had to match

- Alternating forward/backward MacCormack sweeps (`step % 2`).
- The 3-point filter is applied to the deviation from rest, and numpy fancy indexing
  evaluates its RHS from the **pre-update** arrays for all interior nodes at once — the
  increments are staged before being applied, or the result drifts.
- Aortic pressure is passed as one value per step rather than interpolated: Python calls
  `pa_fun(t+dt)` at step *k* and `nsteps*dt == period` exactly, so sampling at those
  points is exact and removes interpolation as a source of disagreement.
- The analytic junction Jacobian is ported as-is; with `c = sqrt(beta/2rho)*A^(1/4)`,
  `dq/dA = u - sg*c` and `dP/dA = beta/(2 sqrt A) - kin*rho*u*sg*c/A`.
- `dt` is recomputed identically (`cfl * min(dxn/(c0+u_margin))`, then
  `nsteps = ceil(period/dt0)`, `dt = period/nsteps`) so both march the same grid.

## Coronary outlet — ported 2026-12-05

`outlet_model='coronary'` (RCRCR + intramyocardial pressure, PLAN.md Step 5) runs
natively: `build_input` passes `coronary=true`, per-step `Plv`, and each terminal's
`pim_scale`, and the two capacitor nodes are eliminated into the outlet Newton solve.
**Parity on `examples/tree_44.json` (hyperemia): max |ΔFFR| 2.3e-14**, same 3 cycles,
51.5 s → 0.6 s.

`solve_native.py` uses the coronary outlet by default (`--outlet coronary`, from
`params.APP_OUTLET_MODEL`; `--outlet rcr` for the plain Windkessel): on 14 VMR 3D
patients FFR is unchanged and outlet-flow waveforms are closer to 3D in every run.
`validate.py` still uses the default RCR outlet (the baselines). The 1D-vs-3D
waveform comparison that used the coronary outlet (`compare_sv.py`) is now the
`matched_bc` mode of `coronary1d/tools/validate_3d.py`.

## Scratch files

`bridge.run_native` writes its input/output JSON to a private temporary directory per
call and deletes it afterwards, so concurrent solves (two app windows, parallel
validation runs) cannot overwrite each other. `CORONARY_KEEP_IO=1` keeps the directory
and prints its path. (Older versions wrote `_in_<tag>.json` / `_out_<tag>.json` here;
leftovers are disposable.)
