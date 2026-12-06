# Reference papers

The PDFs are **not in this repository**: they are copyrighted by their publishers. Get
them through the DOI or a library, then save them in this folder under the filenames
below (`*.pdf` here is git-ignored). `tools/extract_pdf.py` reads them through `pypdf`.

| suggested filename | paper | role in this project |
|---|---|---|
| `itu2016.pdf` | L. Itu, S. Rapaka, T. Passerini, et al., "A machine-learning approach for computation of fractional flow reserve from coronary computed tomography", *J Appl Physiol* **121**:42–52 (2016). doi:[10.1152/japplphysiol.00752.2015](https://doi.org/10.1152/japplphysiol.00752.2015) | **The solver's reference.** The reduced-order equations are in its Appendix, Eqs. A1–A6. Table 1 gives the synthetic-tree generation ranges that `coronary_tree_generator_v2.py` implements. |
| `guo2024.pdf` | Guo et al., *Science Bulletin* **69**:1472–1485 (2024) | **Not a solver paper.** It is the clinical validation of a commercial AI CT-FFR product and has no equations. It is used for the accuracy benchmark (SKILL.md §7), its VAE + POD surrogate design, and its flow-from-ventricular-mass calibration recipe. |

Data sources used, which also need citing in any publication:

- **Vascular Model Repository**: N.M. Wilson, A.K. Ortiz, A.B. Johnson, "The Vascular
  Model Repository: A Public Resource of Medical Imaging Data and Blood Flow Simulation
  Results", *J. Med. Devices* 7(4):040923 (2013), doi:10.1115/1.4025983. See `VMR-LICENSE`
  beside the data files for the required acknowledgement.
- **SimVascular / svZeroDSolver**: the Young–Tsai stenosis coefficient (`Kt = 1.52`) is
  cross-checked against svZeroDSolver (`tools/crosscheck_svzerod.py`).
