# Data in this repository: what each file is, where it came from, how to regenerate it

Every result in `coronary1d/PLAN.md` can be reproduced from what is here, plus the
downloads listed at the end.

## Synthetic (created by this project, no restrictions)

| path | what | regenerate |
|---|---|---|
| `coronary1d/examples/tree_*.json` (7), `coronary1d/generated_trees/tree_*.json` (10) | the 17 synthetic coronary trees the test suite and the FFR baseline run on | `python coronary_tree_generator_v2.py` (random, so it gives *new* trees; keep these 17 as the fixed corpus) |
| `coronary1d/examples/inlet.csv` | inlet flow waveform (time_s, flow_cm3_s); only its mean is used | — (provenance unverified, see SKILL.md §5) |
| `coronary1d/tests/baseline_ffr.json` | recorded FFR reference for `pytest -m baseline` | `python tools/make_baseline.py`, **only** for an intentional physics change |
| `coronary1d/tests/uq_pce.json` | uncertainty-quantification result (PLAN Step 6) | `python tools/uq_pce.py` |
| `coronary1d/stl/{circ,ecc,single,rca44}.stl` + `*_truth.json` | meshes synthesised from known trees, with their ground truth, for testing extraction | `python tools/tree_to_stl.py ...` (commands in `coronary1d/CLAUDE.md`) |
| `coronary1d/stl/tree44_full_truth.json` | ground truth for `tree44_full.stl`, which is **not** committed (15 MB) | `python tools/tree_to_stl.py examples/tree_44.json --root-sep-mm 18 --out stl/tree44_full.stl` |
| `coronary1d/trees/{rca44,single,tree44_full}_extracted.json` | those meshes run back through the STL pipeline | `tools/stl_to_tree.py` |

## Real anatomy: Vascular Model Repository (research use; keep `VMR-LICENSE` with it)

VMR data is redistributable for research and development **provided the copyright notice
is included with any portion of it**. That is why `VMR-LICENSE` sits beside every
directory that holds VMR-derived files.

| path | VMR model | what |
|---|---|---|
| `coronary1d/stl/vmr0069.stl` | 0069_H_CORO_KD (Kawasaki, has 3D FSI results) | surface mesh, **units cm** |
| `coronary1d/stl/vmr0171.stl` | 0171_H_CORO_KD (Kawasaki, aneurysms, aortic stub, has 3D results) | surface mesh, **units cm** |
| `coronary1d/stl/vmr0250.stl` | 0250_H_CORO_CAD (CAD, no 3D reference) | surface mesh, **units mm** |
| `coronary1d/trees/_v_vmr*.json`, `vmr0069_cmp.json` | extracted trees. Each carries `_args` (the exact extraction flags), `_units` and `_source_stl`. `_source_stl` is an absolute path on the original machine: provenance, not a dependency. | `tools/stl_to_tree.py` with the flags in `_args` |
| `coronary1d/trees/vmr0069.json`, `vmr0171.json`, `vmr0250.json` | **older** extractions **without** provenance, kept because PLAN Step 3 cites them. Prefer the `_v_` versions. | not re-derivable exactly |
| `coronary1d/trees/*_ffr.json` | cached solver results that `stl_viewer.py` reloads instantly | `stl_viewer.py` → 2. Solve FFR, or `coronary1d_rs/solve_native.py` |
| `coronary1d/vmr/0069_H_CORO_KD/` | **trimmed**: only the boundary-condition files (`solver.inp`, `cort.dat`, `rcrt.dat`, `*.svpre`, `inflow.flow`, cap surfaces); `tools/vmr_bcs.py` reads them | full project via `fetch_vmr.py`, below |

## Real anatomy: other

| path | what |
|---|---|
| `coronary1d/svCoronaryNormal.stl` | SimVascular healthy coronary model, user-supplied. **Units cm.** The only real case with a known answer (FFR ≈ 1.0 everywhere). Exact upstream source not recorded: confirm its licence before using it outside research. |
| `coronary1d/trees/_v_svCoronaryNormal.json`, `svnorm.json`, `_svnorm_fine.json` | extractions of it at different settings, each with `_args` |

## Invasive FFR: Carson et al. 2019 benchmark (not committed; ~941 MB)

The only public set found with **invasive FFR** and segmented coronary surfaces: 10
patients, 14 lesions, surface STLs in CT (DICOM LPS) mm coordinates, HR/BP, physicians'
sketches of the measurement sites. Carson J.M. et al., Int J Numer Meth Biomed Eng 2019
(PMC6851543); data https://doi.org/10.6084/m9.figshare.8047742.v2. The figshare record
states **no licence**: keep it local and cite the paper.

```
mkdir ffr_benchmark && cd ffr_benchmark
curl -L -C - -o data_files.zip https://ndownloader.figshare.com/files/14994971
unzip -q data_files.zip "Supplementary Material/1D Meshes/*" "Supplementary Material/Clinical_Data/*"
mv "Supplementary Material" data
cd ../coronary1d && python tools/benchmark_ffr.py --data "../ffr_benchmark/data/1D Meshes" --work /tmp/bench
```
(The zip's `3D Meshes/*.vtk` volume meshes, 2 GB unpacked, are not needed.)

## Not committed: download when needed (~600 MB)

```
cd coronary1d
python tools/fetch_vmr.py --list-coronary                              # 87 models
python tools/fetch_vmr.py 0069_H_CORO_KD --results 3D_FSI_HYPER_VTP,3D_FSI_REST_VTP --out vmr
python tools/fetch_vmr.py 0171_H_CORO_KD --results 3D_FSI_HYPER_VTP,3D_FSI_REST_VTP --out vmr
python tools/fetch_vmr.py 0250_H_CORO_CAD --out vmr
```

`vmr/` is git-ignored except for the trimmed 0069 boundary-condition bundle. Results go
to `vmr/<MODEL>_<SIM>/` and are what `tools/validate_3d.py` scores against: 14 Kawasaki
models have hyperemic FSI results (0068-0070, 0074, 0169-0178), 13 also rest (not 0172).
`*_VTP` (surface, 60-310 MB) gives pressure and cap flows; `*_VTU` (volume, 0.3-6 GB) is
needed only for section velocity. Downloads resume after a dropped connection.

Also not committed: sweep
directories, and the Rust build (`coronary1d_rs/target/`).
