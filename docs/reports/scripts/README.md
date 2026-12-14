# Report scripts

Build the PDFs in `docs/reports/` (reportlab + matplotlib; run with `coronary1d/.venv`).
Shared styles and helpers are in `replib.py`.

| PDF | Command | Input |
|---|---|---|
| `Project_Progress_Report.pdf` | `python report_progress.py ../Project_Progress_Report.pdf` | repo only (figures in `docs/figures/`) |
| `Progress_Report_Summary.pdf` | `python report_summary.py ../Progress_Report_Summary.pdf` | none (text) |
| `Errors_and_Fixes_Summary.pdf` | `python report_bugs_summary.py ../Errors_and_Fixes_Summary.pdf` | none (text) |
| `Test1_VMR_with_BC.pdf` | `python report_test1.py DATA ../Test1_VMR_with_BC.pdf` | DATA = run folder (below) |
| `Test2_VMR_without_BC.pdf` | `python report_test2.py DATA ../Test2_VMR_without_BC.pdf` | DATA = run folder |
| `Test3_Carson_invasive_FFR.pdf` | `python report_test3.py DATA ../Test3_Carson_invasive_FFR.pdf` | DATA = run folder |

The test reports read the JSON/log outputs of `tools/validate_3d.py` (Test 1, 2) and
`tools/benchmark_ffr.py` (Test 3), written into one run folder (`DATA/test1`, `DATA/test1A`,
`DATA/bc`, `DATA/test2`, `DATA/test3_<rule>`). Those outputs are not committed: they are
large and the invasive benchmark data has no licence (`ffr_benchmark/`, see DATA.md).
Numbers in the text-only reports were copied from those runs and from `coronary1d/PLAN.md`.
