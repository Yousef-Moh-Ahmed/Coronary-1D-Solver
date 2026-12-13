"""Case folders: one folder per case, holding everything needed to reopen it and a
report. Qt-free: the window gathers a snapshot of its state, this module writes and reads.

    <case>/
      case.json        index: files and what they hold, software version, date, state
      geometry/        <name>.stl (copy) · tree.json · stl.png · tree_ffr.png
      settings/        converter.json · solver.json   (every setting, defaults included)
      bc/              case_bc.json (the BCs used, hand edits included) · inlet.csv ·
                       pim_*.csv · outlets_used.json (the solver's own record)
      results/         ffr_table.csv · waveforms.csv · ffr_result.json (to reopen)
      report/          <name>_report.pdf
      log.txt
"""
import datetime
import json
import os
import shutil
import subprocess

from . import results_tools as rt
from .stl_tools import CONVERT_DEFAULTS, ROOT

FORMAT = "coronary1d-gui-case"
VERSION = 1

# checklist of the Save as dialog: key -> label (all on by default)
ITEMS = [("stl", "STL geometry (copy)"), ("tree", "Tree"), ("settings", "All settings"),
         ("bc", "Boundary conditions"), ("ffr_csv", "FFR table (CSV)"),
         ("waves_csv", "All waveforms (CSV)"), ("log", "Log"),
         ("images", "3D view images (PNG)")]

DESCRIBE = {
    "case.json": "Index of the case and its files",
    "geometry/": "STL copy, tree, STL and tree images",
    "settings/": "Converter and solver settings, including defaults",
    "bc/": "Boundary conditions used, inlet and Pim curves",
    "results/": "FFR table and all waveforms (CSV); the solver result (JSON)",
    "report/": "This report (PDF)",
    "log.txt": "Full process log",
}


def software_version():
    """'<branch> @ <commit>' (+ ', uncommitted changes'), or 'unknown'."""
    repo = os.path.dirname(ROOT)
    try:
        run = lambda *a: subprocess.run(["git", "-C", repo, *a], capture_output=True,   # noqa: E731
                                        text=True, timeout=10,
                                        creationflags=getattr(subprocess,
                                                              "CREATE_NO_WINDOW", 0))
        head = run("rev-parse", "--short", "HEAD").stdout.strip()
        if not head:
            return "unknown"
        br = run("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
        dirty = bool(run("status", "--porcelain", "--untracked-files=no").stdout.strip())
        return f"{br} @ {head}" + (", uncommitted changes" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def default_location():
    return os.path.join(os.path.expanduser("~"), "Documents", "Coronary1D cases")


def safe_name(name):
    bad = '<>:"/\\|?*'
    out = "".join("_" if c in bad or ord(c) < 32 else c for c in name).strip(" .")
    return out or "case"


def layout_text(name, items, pdf, stl_name="geometry.stl", has_result=True):
    """The folder-layout preview shown in the Save as dialog."""
    g = [stl_name if "stl" in items else None, "tree.json" if "tree" in items else None]
    if "images" in items:
        g += ["stl.png", "tree_ffr.png" if has_result else "tree.png"]
    rows = [f"{name}/", "  case.json"]
    g = [x for x in g if x]
    if g:
        rows.append("  geometry/   " + " · ".join(g))
    if "settings" in items:
        rows.append("  settings/   converter.json · solver.json")
    if "bc" in items and has_result:
        rows.append("  bc/         case_bc.json · inlet.csv · pim_*.csv")
    r = [x for k, x in (("ffr_csv", "ffr_table.csv"), ("waves_csv", "waveforms.csv"))
         if k in items and has_result]
    if has_result:
        rows.append("  results/    " + " · ".join(r + ["ffr_result.json"]))
    if pdf:
        rows.append(f"  report/     {name}_report.pdf")
    if "log" in items:
        rows.append("  log.txt")
    return "\n".join(rows)


def copy_case_bc(bc_path, out_dir):
    """Copy a case file and the CSVs it names, unchanged, as out_dir/case_bc.json."""
    with open(bc_path) as f:
        doc = json.load(f)
    src = os.path.dirname(os.path.abspath(bc_path))
    os.makedirs(out_dir, exist_ok=True)
    names = []
    for rel in [doc["inlet_pressure_csv"], *doc["pim_curves"].values()]:
        dst = os.path.join(out_dir, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        _copy(os.path.join(src, rel), dst)
        names.append(rel.replace("\\", "/"))
    _copy(bc_path, os.path.join(out_dir, "case_bc.json"))
    return names


def _copy(a, b):
    """copyfile, except onto itself (re-saving a reopened case into its own folder)."""
    if os.path.exists(b) and os.path.samefile(a, b):
        return
    shutil.copyfile(a, b)


# ---------------------------------------------------------------- writing
def write_case(folder, snap, items, pdf_opts=None, bc_writer=None):
    """Write the case folder (except the PDF). Returns case.json's dict.

    snap: dict from MainWindow.snapshot() --
      name, stl (path, units, auto_units, forced, size_mm, faces) or None,
      converter (gui settings) or None, tree_path or None,
      solve (gui settings, cmd, solver, outlets_path, params_path, result_path,
      bc_used) or None,
      images {key: png path} (already rendered), log_text, log_entries [(ts, lv, msg)].
    items: set of ITEMS keys to save. bc_writer(out_dir) -> list of file names, for
    computed BCs (mode A); a case file (mode B) is copied as used."""
    folder = os.path.abspath(folder)
    os.makedirs(folder, exist_ok=True)
    old = read_case(folder, quiet=True)
    files = {}

    def put(rel, desc):
        files[rel] = desc
        return os.path.join(folder, *rel.split("/"))

    def mk(rel):
        os.makedirs(os.path.join(folder, rel), exist_ok=True)

    name = snap["name"]
    stl, tree, solve = snap.get("stl"), snap.get("tree_path"), snap.get("solve")
    stl_file = stl and stl["path"]                 # the file to copy
    if stl and old and _inside(stl["path"], folder) and old.get("source_stl"):
        # a reopened case: the STL on screen is this folder's copy; keep the original
        stl = dict(stl, path=old["source_stl"])
    result = solve.get("result_path") if solve else None
    if result and not os.path.exists(result):
        result = None

    # geometry
    if stl and "stl" in items and os.path.exists(stl_file):
        mk("geometry")
        _copy(stl_file, put(f"geometry/{os.path.basename(stl_file)}",
                                         "STL surface (copy of the imported file)"))
    if tree and "tree" in items:
        mk("geometry")
        _copy(tree, put("geometry/tree.json", "Extracted tree (solver input)"))
    if "images" in items:
        for key, (rel, desc) in {"stl": ("geometry/stl.png", "STL surface image"),
                                 "tree_ffr": ("geometry/tree_ffr.png",
                                              "Tree coloured by FFR"),
                                 "tree": ("geometry/tree.png", "Extracted tree")}.items():
            src = (snap.get("images") or {}).get(key)
            if src and os.path.exists(src):
                mk("geometry")
                _copy(src, put(rel, desc))

    # settings: every value, the defaults beside them
    if "settings" in items:
        mk("settings")
        if snap.get("converter") is not None:
            meta = {}
            if tree:
                with open(tree) as f:
                    meta = {k: v for k, v in json.load(f).items() if k.startswith("_")}
            conv = dict(gui=snap["converter"], gui_defaults=CONVERT_DEFAULTS,
                        stl=stl, converter_args=meta.get("_args"),
                        pipeline=meta.get("_pipeline"), generated=meta.get("_generated"),
                        source_stl=meta.get("_source_stl"), labels=meta.get("_labels"))
            _dump(put("settings/converter.json", "Converter settings (all, with defaults)"),
                  conv)
        if solve is not None:
            pp = solve.get("params_path")
            params = load_json(pp) if result and pp and os.path.exists(pp) else None
            doc = dict(gui=solve.get("gui"), command=solve.get("cmd"),
                       solver=solve.get("solver"), solved=bool(result),
                       params_used=params,
                       note="params_used: every solver parameter of the solve, as the "
                            "solver recorded it (defaults, MEASURED_GEOMETRY preset, "
                            "overrides); gui: the Solve tab's settings")
            _dump(put("settings/solver.json", "Solver settings (all, with defaults)"), doc)

    # boundary conditions actually used (only meaningful with a result)
    bc_note = None
    if "bc" in items and result:
        mk("bc")
        bc_dir = os.path.join(folder, "bc")
        used_bc = solve.get("bc_used")
        names = []
        try:
            if used_bc:
                names = copy_case_bc(used_bc, bc_dir)
            elif bc_writer is not None:
                names = bc_writer(bc_dir) or []
        except (OSError, ValueError, KeyError) as e:
            bc_note = f"case_bc.json not written: {e}"
        if os.path.exists(os.path.join(bc_dir, "case_bc.json")):
            files["bc/case_bc.json"] = "Boundary conditions used (coronary1d-case-bc v1)"
            for n in names:
                files[f"bc/{n}"] = ("Inlet pressure curve" if "inlet" in n
                                    else "Intramyocardial pressure curve")
        elif bc_note is None:
            bc_note = ("RCR outlets: not expressible as a case file (coronary outlets only)"
                       if (solve.get("gui") or {}).get("outlet") == "rcr" else
                       "case_bc.json not written: no case-file writer for these outlets "
                       "(their values are in bc/outlets_used.json)")
        op = solve.get("outlets_path")
        if op and os.path.exists(op):
            _copy(op, put("bc/outlets_used.json",
                                    "Outlet values the solver used (its own record)"))

    # results
    res = None
    if result:
        mk("results")
        _copy(result, put("results/ffr_result.json",
                                    "Solver result (JSON), used to reopen the case"))
        if tree:
            res = rt.load_result(result, tree)
            if "ffr_csv" in items:
                rt.write_ffr_csv(put("results/ffr_table.csv", "FFR table"), res)
            if "waves_csv" in items and res["waves"]["items"]:
                rt.write_waveforms_csv(put("results/waveforms.csv",
                                           "All inlet/outlet waveforms, every beat"), res)

    if "log" in items:
        with open(put("log.txt", "Full process log"), "w", encoding="utf-8") as f:
            f.write(snap.get("log_text", "") + "\n")

    pdf = bool(pdf_opts and pdf_opts.get("pdf"))
    if pdf:
        mk("report")
        files[f"report/{name}_report.pdf"] = "PDF report"

    lows = [r for r in (res["rows"] if res else []) if r["low"]]
    ffrs = [r["ffr"] for r in (res["rows"] if res else []) if r["ffr"] is not None]
    case = dict(format=FORMAT, version=VERSION, name=name,
                saved=datetime.datetime.now().isoformat(timespec="seconds"),
                software=snap.get("software") or software_version(),
                source_stl=stl["path"] if stl else None,
                steps_done=snap.get("steps_done"),
                bc_mode=(solve.get("gui") or {}).get("mode") if solve else None,
                state=res["state"] if res else None,
                summary=dict(min_ffr=min(ffrs) if ffrs else None, n_low=len(lows),
                             converged=res["converged"] if res else None,
                             valid=res["valid"] if res else None),
                items=sorted(items), pdf=pdf_opts or {}, bc_note=bc_note,
                warnings=[list(e) for e in snap.get("log_entries", [])
                          if e[1] in ("warn", "error")],
                files=dict(sorted(files.items())))
    files["case.json"] = DESCRIBE["case.json"]
    case["files"] = dict(sorted(files.items()))
    _dump(os.path.join(folder, "case.json"), case)
    # files this case wrote last time and not now: remove (never anything else)
    if old:
        for rel in set(old.get("files", {})) - set(files):
            p = os.path.join(folder, *rel.split("/"))
            if os.path.isfile(p):
                os.remove(p)
    return case


def _inside(path, folder):
    a = os.path.normcase(os.path.abspath(path))
    b = os.path.normcase(os.path.abspath(folder)) + os.sep
    return a.startswith(b)


def _dump(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


# ---------------------------------------------------------------- reading
def read_case(folder, quiet=False):
    p = os.path.join(folder, "case.json")
    try:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("format") != FORMAT:
            raise ValueError(f"{p} is not a coronary1d GUI case")
        return d
    except (OSError, ValueError) as e:
        if quiet:
            return None
        raise ValueError(str(e))


def case_paths(folder, case):
    """Absolute paths of what a case holds (None when absent)."""
    f = case.get("files", {})

    def ab(rel):
        return os.path.join(folder, *rel.split("/")) if rel in f else None
    stl = next((ab(r) for r in f if r.startswith("geometry/") and r.lower().endswith(".stl")),
               None)
    out = dict(stl=stl, tree=ab("geometry/tree.json"),
               converter=ab("settings/converter.json"), solver=ab("settings/solver.json"),
               case_bc=ab("bc/case_bc.json"), outlets=ab("bc/outlets_used.json"),
               result=ab("results/ffr_result.json"), log=ab("log.txt"),
               stl_png=ab("geometry/stl.png"),
               tree_png=ab("geometry/tree_ffr.png") or ab("geometry/tree.png"),
               inlet_csv=ab("bc/inlet.csv"))
    pdf = [r for r in f if r.startswith("report/") and r.endswith(".pdf")]
    out["pdf"] = ab(pdf[0]) if pdf else None
    return out


def load_json(path):
    if not path:
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)
