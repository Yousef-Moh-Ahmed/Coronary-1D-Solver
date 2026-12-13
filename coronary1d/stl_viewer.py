"""Drag an STL in, see the lumen, the extracted tree, and FFR along it.

    python stl_viewer.py [file.stl]

    STL  ->  centerline + radii  ->  1D solve  ->  FFR along every vessel

WHAT THE COLOURS ARE NOT. FFR here is not a clinical measurement. On svCoronaryNormal.stl,
a HEALTHY model where the true answer is ~1.0 everywhere, this pipeline still invents 22
lesions and reads down to 0.81 (mean error ~0.073). Read the colours as "where does the
model think pressure is lost", and check the lesion list against the geometry first.

Two things it will not guess silently:
  * UNITS. 0250_H_CORO_CAD is mm; 0171 and svCoronaryNormal are cm. A 10x slip is 10,000x
    in resistance through 1/r^4 and nothing crashes. All three readings stay on screen.
  * AORTA MASKING. Coronary meshes carry an aortic root (r 7-14 mm) the solver would
    calibrate as a coronary. Without --max-lumen-mm, svCoronaryNormal fits a reference
    radius of 393 mm and vmr0069 traces the aortic arch.

RENDERING. The tree is ONE Line3DCollection, not one artist per segment: the first version
issued ~7500 separate ax.plot calls for a 15-vessel tree and was unusable to rotate. The
mesh is a decimated point cloud that can be dimmed or hidden, since it is only context --
the tree is the subject.
"""
import json
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, ttk

import numpy as np

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    BASE, HAVE_DND = TkinterDnD.Tk, True
except Exception:
    BASE, HAVE_DND = tk.Tk, False

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

BG      = "#12171d"      # figure / canvas
PANEL   = "#1b222b"      # side panels
INK     = "#e8eef5"
MUTED   = "#8899aa"
ACCENT  = "#4ea8de"
MESH    = "#4a6075"
WARN    = "#e8a33d"
BAD     = "#e05a5a"

MAX_MESH_PTS = 4000      # whole-mesh fallback, before a tree exists
MAX_NEAR_PTS = 20000     # once restricted to vessel surface, afford a real lumen
MAX_SEG      = 48        # centerline segments drawn per vessel
VESSEL_COLS  = ["#5BA8F5", "#F08A4B", "#5FBF6A", "#C77DD4", "#E3C84A",
                "#4CD0C3", "#F0637F", "#9B8CE8", "#9BC24A", "#D4A24C"]


def ffr_color(v):
    """Green 1.00 -> amber 0.80 (ischaemia threshold) -> red <=0.70."""
    stops = [(0.70, (0.88, 0.25, 0.25)), (0.80, (0.94, 0.64, 0.24)),
             (0.90, (0.90, 0.86, 0.33)), (1.00, (0.36, 0.80, 0.47))]
    if v <= stops[0][0]:
        return stops[0][1]
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if v <= b:
            t = (v - a) / (b - a)
            return tuple(ca[i] + (cb[i] - ca[i]) * t for i in range(3))
    return stops[-1][1]


def decimate(a, n):
    return a if len(a) <= n else a[np.linspace(0, len(a) - 1, n).astype(int)]



# Flow rule for "Solve FFR" (ignored with case BCs, which carry their own resistances).
FLOW_RULES = ("vessel size", "cardiac output", "per terminal")
FLOW_ARGS = {"vessel size": ["--flow-from-calibre"], "cardiac output": ["--flow-from-co"],
             "per terminal": []}

class Viewer(BASE):
    TO_MM = {"mm": 1.0, "cm": 10.0, "m": 1000.0}

    def __init__(self, initial=None):
        super().__init__()
        self.title("Coronary STL → tree → FFR")
        self.geometry("1460x910")
        self.configure(bg=BG)
        self.q = queue.Queue()
        self.mesh = self.tree = self.ffr = None
        self.busy = False
        self.stl_path = tk.StringVar()
        self.units = tk.StringVar()
        self.colour_mode = tk.StringVar(value="ffr")
        self.show_mesh = tk.BooleanVar(value=True)
        self.force_units = tk.BooleanVar(value=False)
        self.fast = tk.BooleanVar(value=False)
        # resting flow from the root vessels' calibre (van der Giessen 2011) instead of
        # 0.55 mL/s per terminal. ON by default: per-terminal flow scales with how many
        # branches the extractor cuts, not with the anatomy, and gave 2.3-3.6x the 3D
        # coronary flow on VMR 0171/0069 (calibre 0.57-0.83x); with the 3D-matched
        # friction that over-flow read normal distal vessels as diseased
        # (tools/validate_3d.py has the multi-patient numbers).
        # "cardiac output" (Blanco 2018): total = 4.5% of a 5 L/min cardiac output times
        # the share of the trees present, hyperemia CFR 2.6. On the 14-patient 3D cohort
        # it beat vessel size (hyperemic median |e| 0.054 -> 0.047, same 12 patients) and
        # found both invasive positives on the Carson benchmark (0/2 before), but called
        # 6 of 12 negatives positive there; see PLAN.md before making it the default.
        self.flow_rule = tk.StringVar(value=FLOW_RULES[0])
        # patient inputs; empty = generic 120/80 mmHg at 67 bpm
        self.hr = tk.StringVar(value="")
        self.bp = tk.StringVar(value="")
        # measured inlet pressure (coronary1d.inlet_csv summary dict) or None = generic
        # HR/BP waveform; remembered per tree in trees/_v_<stem>_inlet.json
        self.inlet = None
        # case boundary conditions (coronary1d.case_bc dict) or None = normal mode;
        # remembered per tree in the same sidecar, key "bc_json"
        self.case_bc = None
        # cardiac cycles per solve, prefilled from the Params defaults (min_cycles /
        # max_cycles): the solver stops at the first cycle >= min whose outlet-flow
        # change is below Params.tol, or at max regardless (then converged=False)
        from coronary1d.params import Params
        self.min_cycles = tk.StringVar(value=str(Params.min_cycles))
        self.max_cycles = tk.StringVar(value=str(Params.max_cycles))
        # ONE extractor: stlprep (Voronoi medial axis + Eikonal paths; any STL, opens
        # capped ends itself, names the branches). The voxel extractor
        # (tools/stl_to_tree.py) stays a command-line tool only.
        self.frame = tk.StringVar(value="RAS")
        self.view_mode = tk.StringVar(value="3d")
        self._style()
        self._build()
        self.after(120, self._poll)
        if HAVE_DND:
            self.drop_target_register(DND_FILES)
            self.dnd_bind("<<Drop>>", self._on_drop)
        if initial:
            self._load_mesh(initial)

    # ------------------------------------------------------------------ chrome
    def _style(self):
        s = ttk.Style(self)
        try:
            s.theme_use("clam")
        except tk.TclError:
            pass
        s.configure(".", background=PANEL, foreground=INK,
                    fieldbackground="#232c37", bordercolor="#2c3845")
        s.configure("TFrame", background=PANEL)
        s.configure("Card.TFrame", background=PANEL, relief="flat")
        s.configure("TLabel", background=PANEL, foreground=INK,
                    font=("Segoe UI", 9))
        s.configure("Muted.TLabel", foreground=MUTED, font=("Segoe UI", 8))
        s.configure("Head.TLabel", foreground=INK, font=("Segoe UI Semibold", 10))
        s.configure("Status.TLabel", foreground=ACCENT,
                    font=("Segoe UI Semibold", 10))
        s.configure("TButton", background="#2b3744", foreground=INK,
                    font=("Segoe UI", 9), borderwidth=0, padding=(12, 6))
        s.map("TButton", background=[("active", "#38485a"),
                                     ("disabled", "#222a33")],
              foreground=[("disabled", "#55626f")])
        s.configure("Go.TButton", background=ACCENT, foreground="#0c1118",
                    font=("Segoe UI Semibold", 9))
        s.map("Go.TButton", background=[("active", "#6ebcef"),
                                        ("disabled", "#222a33")])
        s.configure("TEntry", foreground=INK, insertcolor=INK, padding=4)
        s.configure("TCombobox", foreground=INK, padding=3)
        s.configure("TCheckbutton", background=PANEL, foreground=INK)
        s.configure("TRadiobutton", background=PANEL, foreground=INK)
        s.configure("Treeview", background="#19202a", fieldbackground="#19202a",
                    foreground=INK, borderwidth=0, rowheight=21,
                    font=("Segoe UI", 9))
        s.configure("Treeview.Heading", background="#232d39", foreground=MUTED,
                    font=("Segoe UI Semibold", 8), borderwidth=0)
        s.map("Treeview", background=[("selected", "#2d4a63")])

    def _build(self):
        pad = dict(padx=10, pady=(8, 0))

        top = ttk.Frame(self); top.pack(fill="x", **pad)
        ttk.Button(top, text="Open STL…", command=self._browse).pack(side="left")
        ttk.Entry(top, textvariable=self.stl_path).pack(
            side="left", padx=8, fill="x", expand=True)
        ttk.Label(top, style="Muted.TLabel",
                  text=("drop an .stl anywhere" if HAVE_DND
                        else "pip install tkinterdnd2 for drag-and-drop")).pack(side="left")

        ctl = ttk.Frame(self); ctl.pack(fill="x", **pad)
        ttk.Label(ctl, text="units").pack(side="left")
        self.unit_box = ttk.Combobox(ctl, textvariable=self.units, width=4,
                                     state="readonly", values=("mm", "cm", "m"))
        self.unit_box.pack(side="left", padx=(4, 14))
        self.unit_box.bind("<<ComboboxSelected>>", lambda _e: self._show_extent())
        self.force_box = ttk.Checkbutton(ctl, text="force units",
                                         variable=self.force_units)
        self.force_box.pack(side="left", padx=(0, 8))
        self.force_box.state(["disabled"])
        # ~3x faster by skipping the 17-sections-per-point tangent search. Off by default:
        # it moved round-trip FFR on examples_tree_1/LAD from 0.3430 to 0.4685.
        ttk.Checkbutton(ctl, text="fast preview", variable=self.fast).pack(side="left")
        ttk.Label(ctl, text="flow").pack(side="left", padx=(8, 2))
        ttk.Combobox(ctl, textvariable=self.flow_rule, values=FLOW_RULES, width=14,
                     state="readonly").pack(side="left")
        ttk.Label(ctl, text="HR").pack(side="left", padx=(8, 2))
        self.hr_entry = ttk.Entry(ctl, textvariable=self.hr, width=4)
        self.hr_entry.pack(side="left")
        ttk.Label(ctl, text="BP").pack(side="left", padx=(6, 2))
        self.bp_entry = ttk.Entry(ctl, textvariable=self.bp, width=7)
        self.bp_entry.pack(side="left")
        ttk.Label(ctl, text="cycles min").pack(side="left", padx=(6, 2))
        ttk.Entry(ctl, textvariable=self.min_cycles, width=3).pack(side="left")
        ttk.Label(ctl, text="max").pack(side="left", padx=(4, 2))
        ttk.Entry(ctl, textvariable=self.max_cycles, width=3).pack(side="left")
        self.btn_ext = ttk.Button(ctl, text="1 · Extract tree", style="Go.TButton",
                                  command=self._run_extract, state="disabled")
        self.btn_ext.pack(side="left", padx=(6, 4))
        self.btn_ffr = ttk.Button(ctl, text="2 · Solve FFR", style="Go.TButton",
                                  command=self._run_ffr, state="disabled")
        self.btn_ffr.pack(side="left", padx=4)

        # inlet pressure source, directly under the HR/BP boxes it replaces
        inl = ttk.Frame(self); inl.pack(fill="x", **pad)
        ttk.Label(inl, text="inlet pressure", style="Muted.TLabel").pack(side="left")
        self.btn_inlet = ttk.Button(inl, text="Import inlet pressure (CSV)…",
                                    command=self._import_inlet)
        self.btn_inlet.pack(side="left", padx=(6, 4))
        self.btn_generic = ttk.Button(inl, text="Use generic inlet",
                                      command=self._use_generic_inlet, state="disabled")
        self.btn_generic.pack(side="left", padx=4)
        self.inlet_note = ttk.Label(inl, text="generic HR/BP waveform",
                                    style="Muted.TLabel")
        self.inlet_note.pack(side="left", padx=8)

        # case boundary conditions: inlet + every outlet + Pim from one JSON file
        cbc = ttk.Frame(self); cbc.pack(fill="x", **pad)
        ttk.Label(cbc, text="case BCs", style="Muted.TLabel").pack(side="left")
        ttk.Button(cbc, text="Import case boundary conditions (JSON)…",
                   command=self._import_bc).pack(side="left", padx=(6, 4))
        self.btn_clear_bc = ttk.Button(cbc, text="Clear case BCs",
                                       command=self._clear_bc, state="disabled")
        self.btn_clear_bc.pack(side="left", padx=4)
        self.bc_note = ttk.Label(cbc, text="none (flow rule + HR/BP or inlet CSV)",
                                 style="Muted.TLabel")
        self.bc_note.pack(side="left", padx=8)

        ext = ttk.Frame(self); ext.pack(fill="x", **pad)
        ttk.Label(ext, text="frame", style="Muted.TLabel").pack(side="left")
        ttk.Combobox(ext, textvariable=self.frame, width=10, state="readonly",
                     values=("RAS", "LPS", "unoriented")).pack(side="left", padx=(3, 10))
        ttk.Label(ext, style="Muted.TLabel",
                  text=("anatomical frame of the STL, used to name the branches "
                        "(LAD, LCx, RCA ...); capped or closed ends are opened automatically")
                  ).pack(side="left")

        view = ttk.Frame(self); view.pack(fill="x", **pad)
        ttk.Radiobutton(view, text="colour by FFR", value="ffr",
                        variable=self.colour_mode, command=self._draw).pack(side="left")
        ttk.Radiobutton(view, text="colour by vessel", value="vessel",
                        variable=self.colour_mode,
                        command=self._draw).pack(side="left", padx=(10, 0))
        ttk.Checkbutton(view, text="show lumen", variable=self.show_mesh,
                        command=self._draw).pack(side="left", padx=(18, 0))
        ttk.Radiobutton(view, text="3D tree", value="3d", variable=self.view_mode,
                        command=self._draw).pack(side="left", padx=(18, 0))
        ttk.Radiobutton(view, text="waveforms", value="waves", variable=self.view_mode,
                        command=self._draw).pack(side="left", padx=(8, 0))
        self.btn_csv = ttk.Button(view, text="Export waveforms (CSV)",
                                  command=self._export_waves, state="disabled")
        self.btn_csv.pack(side="left", padx=(8, 0))
        self.extent = ttk.Label(view, text="drop an STL to begin",
                                style="Muted.TLabel")
        self.extent.pack(side="left", padx=16)

        self.status = ttk.Label(self, text="", style="Status.TLabel")
        self.status.pack(fill="x", padx=10, pady=(6, 2))

        pane = ttk.PanedWindow(self, orient="horizontal")
        pane.pack(fill="both", expand=True, padx=10, pady=(4, 10))

        left = ttk.Frame(pane, style="Card.TFrame"); pane.add(left, weight=3)
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure
        from mpl_toolkits.mplot3d import Axes3D          # noqa: F401  (projection reg.)
        globals()["Axes3D"] = Axes3D
        self.fig = Figure(figsize=(8, 7), dpi=100, facecolor=BG)
        self.ax = self.fig.add_axes([0, 0, 1, 1], projection="3d", facecolor=BG)
        self.ax.set_axis_off()
        self.canvas = FigureCanvasTkAgg(self.fig, master=left)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        right = ttk.Frame(pane, style="Card.TFrame"); pane.add(right, weight=2)
        ttk.Label(right, text="VESSELS", style="Head.TLabel").pack(
            anchor="w", padx=8, pady=(6, 4))
        # show="tree headings": the indent column is what makes the hierarchy visible
        cols = ("name", "L", "rmin", "DR", "FFR", "les")
        self.table = ttk.Treeview(right, columns=cols, show="tree headings", height=16)
        self.table.heading("#0", text="tree")
        self.table.column("#0", width=150, stretch=False)
        for c, w, a in zip(cols, (0, 52, 56, 50, 60, 38),
                           ("w", "e", "e", "e", "e", "e")):
            self.table.heading(c, text="" if c == "name" else c)
            self.table.column(c, width=w, anchor=a, stretch=(c != "name"))
        self.table.tag_configure("pos", background="#4a1f1f", foreground="#ffd4d4")
        self.table.tag_configure("warn", foreground=WARN)
        self.table.pack(fill="both", expand=True, padx=8)
        ttk.Label(right, text="LOG", style="Head.TLabel").pack(
            anchor="w", padx=8, pady=(8, 4))
        self.log = tk.Text(right, height=13, wrap="none", font=("Consolas", 8),
                           bg="#10151b", fg="#9fb3c6", insertbackground=INK,
                           relief="flat", padx=8, pady=6)
        self.log.pack(fill="both", expand=True, padx=8, pady=(0, 8))

    # ----------------------------------------------------------------- loading
    def _on_drop(self, event):
        """Paths here contain spaces and parentheses ("New folder (5)") and tkinterdnd2
        only braces them sometimes; splitlist() shreds an unbraced one."""
        raw = (event.data or "").strip()
        try:
            paths = list(self.tk.splitlist(raw))
        except Exception:
            paths = []
        stl = next((p for p in paths
                    if p.lower().endswith(".stl") and os.path.exists(p)), None)
        if stl is None:
            cand = raw.strip("{}")
            if cand.lower().endswith(".stl") and os.path.exists(cand):
                stl = cand
        if stl:
            self._load_mesh(stl)
        else:
            self._say(f"ignored drop (need an existing .stl): {raw[:160]}")

    def _browse(self):
        p = filedialog.askopenfilename(filetypes=[("STL", "*.stl"), ("all", "*.*")])
        if p:
            self._load_mesh(p)

    def _load_mesh(self, path):
        if self.busy:
            self._say("busy — wait for the current stage"); return
        self.stl_path.set(path)
        self.tree = self.ffr = None
        self.table.delete(*self.table.get_children())
        self._set_status(f"loading {os.path.basename(path)} …")
        try:
            import trimesh
            self.mesh = trimesh.load(path, process=True, force="mesh")
        except Exception as exc:
            self.mesh = None
            self._set_status(f"failed to load: {exc}")
            return
        self._say(f"\n=== {os.path.basename(path)} ===")
        self._say(f"  {len(self.mesh.vertices)} verts, {len(self.mesh.faces)} faces, "
                  f"{self.mesh.body_count} body(ies), watertight={self.mesh.is_watertight}")
        self._cloud = self._cloud_key = None
        self._autoselect_extractor()
        self._autoselect_units()
        self._show_extent()
        self._offer_cached()
        self._load_inlet_sidecar()
        self._draw()
        self._set_status("ready — confirm units, then Extract tree")

    def _autoselect_extractor(self):
        """Voronoi for every STL: it opens capped / closed ends itself (flat caps are
        deleted, rounded ends cut where the tube starts), so no clipping beforehand."""
        self._say("  extractor Voronoi" + (" — closed surface: its vessel ends will be "
                                          "found and opened automatically"
                                          if self.mesh.is_watertight else ""))

    def _autoselect_units(self):
        raw = self.mesh.bounds[1] - self.mesh.bounds[0]
        self.units.set("")
        for u, k in self.TO_MM.items():
            if 40 <= max(raw * k) <= 300:
                self.units.set(u); return

    def _plausible(self):
        """Which unit readings give a heart-sized object, and is the current one among
        them? Returns (ok_for_current, [plausible units])."""
        raw = self.mesh.bounds[1] - self.mesh.bounds[0]
        good = [u for u, k in self.TO_MM.items() if 40 <= max(raw * k) <= 300]
        return (self.units.get() in good), good

    def _show_extent(self):
        if self.mesh is None:
            return
        raw = self.mesh.bounds[1] - self.mesh.bounds[0]
        bits = []
        for u, k in self.TO_MM.items():
            e = raw * k
            bits.append(f"{u} {np.round(e, 0)}" + ("←heart" if 40 <= max(e) <= 300 else ""))
        u = self.units.get()
        ok, good = self._plausible() if u else (False, [])
        if not u:
            head, col = "CHOOSE UNITS  ·  ", WARN
        elif ok:
            head, col = f"units {u}  ·  ", MUTED
        else:
            head, col = (f"⚠ units {u} give a {max(raw * self.TO_MM[u]):.0f} mm object"
                         + (f" — try {'/'.join(good)}  ·  " if good else "  ·  ")), BAD
        self.extent.config(text=head + "  ".join(bits), foreground=col)
        self.btn_ext.config(state=("normal" if u and not self.busy else "disabled"))

    def _stem(self):
        return os.path.splitext(os.path.basename(self.stl_path.get()))[0]

    def _offer_cached(self):
        """Load a previous run if one exists, and SAY SO.

        Without this being explicit the tool looks like it computes FFR instantly on drop
        and then takes minutes to do the (apparently prior) extraction step -- which is
        backwards and was genuinely confusing. Nothing is computed on drop; both stages
        are read from disk.
        """
        self.cached = False
        t = os.path.join(ROOT, "trees", f"_v_{self._stem()}.json")
        f = os.path.join(ROOT, "trees", f"_v_{self._stem()}_ffr.json")
        if os.path.exists(t):
            self._load_tree(t)
            self.cached = True
            self._say(f"  CACHED tree  {os.path.basename(t)}  (not recomputed)")
            if os.path.exists(f):
                self._load_ffr(f)
                self._say(f"  CACHED FFR   {os.path.basename(f)}  (not recomputed)")
        self._relabel()

    def _relabel(self):
        """Make it obvious that Extract DISCARDS the cached tree and costs minutes."""
        if getattr(self, "cached", False):
            self.btn_ext.config(text="1 · Re-extract (slow)")
            self.btn_ffr.config(text="2 · Re-solve FFR (slow)")
        else:
            self.btn_ext.config(text="1 · Extract tree")
            self.btn_ffr.config(text="2 · Solve FFR")

    # ------------------------------------------------------------------ stages
    def _tick(self):
        """Voxelising prints nothing for minutes, so without a clock it looks hung."""
        if not self.busy:
            return
        el = int(time.time() - self._t0)
        self.status.config(text=f"{self._stage}   ·   {el // 60}:{el % 60:02d} elapsed")
        self.after(500, self._tick)

    def _spawn(self, cmd, tag, stage=""):
        self.busy = True
        self._t0 = time.time()
        self._stage = stage
        self._tick()
        for b in (self.btn_ext, self.btn_ffr):
            b.config(state="disabled")
        self._say("\n$ " + " ".join(os.path.basename(c) if c.endswith(".py") else c
                                    for c in cmd[1:]))

        self._last_rc, self._last_lines = None, []

        def work():
            try:
                # unbuffered child: otherwise its stderr (the error) reaches the log
                # BEFORE the stdout lines printed ahead of it
                p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, bufsize=1,
                                     env=dict(os.environ, PYTHONUNBUFFERED="1"))
                for line in p.stdout:
                    self._last_lines = (self._last_lines + [line.rstrip()])[-60:]
                    self.q.put(("log", line.rstrip()))
                p.wait()
                self._last_rc = p.returncode
                self.q.put((tag, p.returncode == 0))
            except Exception as exc:
                self.q.put(("log", f"ERROR {exc}")); self.q.put((tag, False))

        threading.Thread(target=work, daemon=True).start()

    def _run_extract(self):
        # Refuse an implausible unit choice. Preselecting the right one was not enough:
        # a run with --units mm on this cm mesh made a 13 mm "heart", so min_lumen_mm and
        # min_vessel_mm annihilated the tree and left ONE 1.29 mm fragment -- after
        # minutes of voxelising. The 10x slip is the single most costly silent error here.
        ok, good = self._plausible()
        if not ok and not self.force_units.get():
            mx = max((self.mesh.bounds[1] - self.mesh.bounds[0])
                     * self.TO_MM[self.units.get()])
            self._say(f"  ⚠ REFUSED: units {self.units.get()} make this {mx:.0f} mm across."
                      + (f" Try {'/'.join(good)}." if good else ""))
            self._say("    A whole coronary tree is 40–300 mm. Tick 'force units' to "
                      "override (e.g. a single-vessel STL).")
            self._set_status(f"⚠ units {self.units.get()} give a {mx:.0f} mm object — "
                             f"refusing. {'Try ' + '/'.join(good) if good else ''}")
            self.force_box.state(["!disabled"])
            return
        self._run_extract_voronoi()

    def _run_extract_voronoi(self):
        self.ffr = None
        self._refresh_table(); self._draw()
        cmd = [PY, os.path.join("tools", "preprocess_stl.py"), self.stl_path.get(),
               "--units", self.units.get(), "--coord-system", self.frame.get(),
               "--out-dir", os.path.join(ROOT, "trees"), "--stem", f"_v_{self._stem()}"]
        if self.fast.get():
            cmd.append("--no-refine")
            self._say("  fast preview: tangent refinement OFF (throat less accurate)")
        if self.force_units.get():
            cmd.append("--no-strict")
        self._spawn(cmd, "extracted", "extracting centerline (Voronoi + Eikonal)")

    def _solver_script(self):
        """Prefer the native solver when it is built.

        Same equations, same results -- validate.py checks both agree to <1e-9 FFR on
        every committed tree -- but the time loop runs compiled instead of interpreted:
        measured 967 s -> 6.2 s on svCoronaryNormal, 155x. Falls back silently to the
        Python solver when the binary is absent, so the tool works without a toolchain.
        """
        native = os.path.join(os.path.dirname(ROOT), "coronary1d_rs", "solve_native.py")
        exe = os.path.join(os.path.dirname(ROOT), "coronary1d_rs",
                           "target", "release",
                           "coronary_solve.exe" if os.name == "nt" else "coronary_solve")
        if os.path.exists(native) and os.path.exists(exe):
            return native, "native"
        return os.path.join("tools", "solve_extracted.py"), "python"

    # ------------------------------------------------------------ inlet pressure
    def _inlet_sidecar(self):
        """trees/_v_<stem>_inlet.json: the CSV chosen for this tree, or None (no STL)."""
        if not self.stl_path.get():
            return None
        return os.path.join(ROOT, "trees", f"_v_{self._stem()}_inlet.json")

    def _apply_inlet_state(self):
        """Grey out HR/BP while a CSV supplies the inlet; they would be ignored. Case BCs
        replace HR/BP and the inlet CSV alike, so they grey out all of it."""
        self._check_shown_inlet()
        on = self.inlet is not None
        bc = self.case_bc is not None
        for e in (self.hr_entry, self.bp_entry):
            e.state(["disabled"] if (on or bc) else ["!disabled"])
        self.btn_generic.state(["!disabled"] if (on and not bc) else ["disabled"])
        self.btn_inlet.state(["disabled"] if bc else ["!disabled"])
        self.btn_clear_bc.state(["!disabled"] if bc else ["disabled"])
        if bc:
            self.inlet_note.config(
                text=f"BCs from {os.path.basename(self.case_bc['path'])}  "
                     f"(HR/BP and inlet CSV ignored)", foreground=ACCENT)
            self.bc_note.config(
                text=f"BCs from {os.path.basename(self.case_bc['path'])}: case "
                     f"{self.case_bc['case']}, {len(self.case_bc['outlets'])} outlets, "
                     f"hyperemia off", foreground=ACCENT)
            return
        self.bc_note.config(text="none (flow rule + HR/BP or inlet CSV)", foreground=MUTED)
        self.inlet_note.config(
            text=(f"inlet from CSV: {os.path.basename(self.inlet['path'])}  "
                  f"(HR/BP ignored)") if on else "generic HR/BP waveform",
            foreground=ACCENT if on else MUTED)

    # ------------------------------------------------------- case boundary conditions
    def _sidecar_update(self, **kw):
        """Set (value) or drop (None) keys of this tree's sidecar, keeping the others;
        an empty sidecar is deleted. Returns a message for the log."""
        side = self._inlet_sidecar()
        if not side:
            return "no STL open: applies to this session only"
        d = {}
        if os.path.exists(side):
            try:
                d = json.load(open(side)) or {}
            except (OSError, ValueError):
                d = {}
        for k, v in kw.items():
            if v is None:
                d.pop(k, None)
            else:
                d[k] = v
        try:
            if d:
                with open(side, "w") as fh:
                    json.dump(d, fh, indent=1)
            elif os.path.exists(side):
                os.remove(side)
        except OSError as e:
            return f"⚠ could not save {side}: {e} (applies to this session only)"
        return f"remembered for this tree in {os.path.basename(side)}"

    def _say_bc(self, bc):
        from coronary1d.case_bc import describe
        for line in describe(bc):
            self._say("  " + line)

    def _import_bc(self):
        p = filedialog.askopenfilename(
            title="Case boundary conditions (coronary1d-case-bc JSON)",
            filetypes=[("JSON", "*.json"), ("all", "*.*")])
        if not p:
            return
        from coronary1d.case_bc import CaseBCError, load_case_bc
        try:
            bc = load_case_bc(p)
        except CaseBCError as e:
            self._say(f"\n  ⚠ case BC file rejected ({os.path.basename(p)}): {e}")
            self._say("    case BCs unchanged: " + (os.path.basename(self.case_bc["path"])
                                                    if self.case_bc else "none"))
            return
        self.case_bc = bc
        self._say("\n  case boundary conditions set (outlets are paired at solve time)")
        self._say_bc(bc)
        self._say("  " + self._sidecar_update(bc_json=bc["path"]))
        self._apply_inlet_state()

    def _clear_bc(self):
        self.case_bc = None
        msg = self._sidecar_update(bc_json=None)
        self._say("\n  case BCs cleared: back to "
                  + (f"inlet CSV {os.path.basename(self.inlet['path'])}" if self.inlet
                     else "generic HR/BP") + " and the flow rule")
        if msg.startswith("⚠"):
            self._say("  " + msg)
        self._apply_inlet_state()

    def _say_inlet(self, info):
        from coronary1d.inlet_csv import describe
        for line in describe(info):
            self._say("  " + line)

    def _import_inlet(self):
        p = filedialog.askopenfilename(
            title="Inlet pressure CSV (time_s, pressure_mmHg)",
            filetypes=[("CSV", "*.csv"), ("all", "*.*")])
        if not p:
            return
        from coronary1d.inlet_csv import InletCSVError, validate_inlet_csv
        try:
            info = validate_inlet_csv(p)
        except InletCSVError as e:
            self._say(f"\n  ⚠ inlet CSV rejected ({os.path.basename(p)}): {e}")
            self._say("    inlet unchanged: " + (os.path.basename(self.inlet["path"])
                                                 if self.inlet else "generic HR/BP"))
            return
        self.inlet = info
        self._say("\n  inlet pressure set")
        self._say_inlet(info)
        side = self._inlet_sidecar()
        if side:
            try:
                with open(side, "w") as fh:
                    json.dump({"inlet_csv": info["path"]}, fh, indent=1)
                self._say(f"  remembered for this tree in {os.path.basename(side)}")
            except OSError as e:
                self._say(f"  ⚠ could not save {side}: {e} (applies to this session only)")
        else:
            self._say("  no STL open: applies to this session only")
        self._apply_inlet_state()

    def _use_generic_inlet(self):
        self.inlet = None
        side = self._inlet_sidecar()
        if side and os.path.exists(side):
            os.remove(side)                      # absent sidecar = generic
        self._say("\n  inlet pressure: generic HR/BP waveform")
        self._apply_inlet_state()

    def _load_inlet_sidecar(self):
        """Restore this tree's inlet choice. Always resets first, so one tree's CSV can
        never carry over to the next STL. A moved or now-invalid file falls back to the
        generic inlet with a warning; the sidecar is left as is."""
        self.inlet = None
        self.case_bc = None
        side = self._inlet_sidecar()
        if side and os.path.exists(side):
            try:
                p = json.load(open(side)).get("inlet_csv")
                pbc = json.load(open(side)).get("bc_json")
            except (OSError, ValueError, AttributeError) as e:
                p = pbc = None
                self._say(f"  ⚠ unreadable {os.path.basename(side)} ({e}); generic inlet")
            if p:
                from coronary1d.inlet_csv import InletCSVError, validate_inlet_csv
                try:
                    self.inlet = validate_inlet_csv(p)
                    self._say(f"  inlet CSV remembered for this tree "
                              f"({os.path.basename(side)})")
                    self._say_inlet(self.inlet)
                except InletCSVError as e:
                    self._say(f"  ⚠ remembered inlet CSV unusable: {e}")
                    self._say("    falling back to the generic HR/BP inlet "
                              "(Import it again, or Use generic inlet to forget it)")
            if pbc:
                from coronary1d.case_bc import CaseBCError, load_case_bc
                try:
                    self.case_bc = load_case_bc(pbc)
                    self._say(f"  case BCs remembered for this tree "
                              f"({os.path.basename(side)})")
                    self._say_bc(self.case_bc)
                except CaseBCError as e:
                    self._say(f"  ⚠ remembered case BC file unusable: {e}")
                    self._say("    normal mode (Import it again, or Clear case BCs to "
                              "forget it)")
        self._apply_inlet_state()

    def _patient_args(self):
        """--hr / --bp from the entry boxes (or --inlet-csv when a CSV is loaded);
        None (and a message) if one is invalid."""
        out = []
        hr, bp = self.hr.get().strip(), self.bp.get().strip()
        if self.case_bc is not None:
            hr = bp = ""                         # greyed out; the BC file replaces them
            out += ["--bc-json", self.case_bc["path"]]
        elif self.inlet is not None:
            hr = bp = ""                         # greyed out; the CSV replaces them
            out += ["--inlet-csv", self.inlet["path"]]
        try:
            if hr:
                if not 30 <= float(hr) <= 220:
                    raise ValueError
                out += ["--hr", hr]
        except ValueError:
            self._say(f"  ! heart rate {hr!r} is not a number of bpm (30-220)")
            return None
        if bp:
            from coronary1d.params import patient_params
            try:
                patient_params(None, bp)
            except ValueError:
                self._say(f"  ! blood pressure {bp!r} is not SYS/DIA in mmHg, e.g. 120/80")
                return None
            out += ["--bp", bp]
        lo, hi = self.min_cycles.get().strip(), self.max_cycles.get().strip()
        try:
            if not (1 <= int(lo) <= int(hi)):
                raise ValueError
        except ValueError:
            self._say(f"  ! cycles min {lo!r} / max {hi!r} must be whole numbers "
                      f"with 1 <= min <= max")
            return None
        out += ["--min-cycles", lo, "--max-cycles", hi]
        return out

    def _run_ffr(self):
        pat = self._patient_args()
        if pat is None:
            return
        script, kind = self._solver_script()
        if kind == "native":
            self._say("  using the native (Rust) solver — ~150x the Python time loop")
        else:
            self._say("  using the Python solver (native binary not built: "
                      "cargo build --release in coronary1d_rs)")
        out = os.path.join(ROOT, "trees", f"_v_{self._stem()}_ffr.json")
        cmd = ([PY, script, os.path.join(ROOT, "trees", f"_v_{self._stem()}.json"),
                "--out-json", out]
               + (FLOW_ARGS[self.flow_rule.get()] if self.case_bc is None else [])
               + pat)
        # Never solve with an inlet other than the one loaded: check the command itself.
        want = self._inlet_request()
        flags = {"bc_json": "--bc-json", "inlet_csv": "--inlet-csv"}
        got = [(src, cmd[cmd.index(f) + 1]) for src, f in flags.items() if f in cmd]
        if got != ([want] if want[0] != "generic" else []) or (
                got and not self._same_inlet(got[0], want)):
            self._say(f"\n  ⚠ NOT SOLVING: the solver command does not carry the loaded "
                      f"inlet ({self._inlet_text(*want)}); command inlet args: {got}")
            self._set_status("⚠ not solved — inlet mismatch, see log")
            return
        if want[0] == "bc_json" and self.inlet is not None:
            self._say(f"  note: inlet CSV {os.path.basename(self.inlet['path'])} is NOT "
                      f"used — the case BC file supplies the inlet "
                      f"({os.path.basename(self.case_bc['inlet']['path'])})")
        self._say(f"  inlet for this solve: {self._inlet_text(*want)}")
        self._solve_req = want
        self._solve_out = (out, self._file_stamp(out))
        self._spawn(cmd, "solved", f"solving 1D pulsatile flow ({kind})")

    def _poll(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "log":
                    self._say(payload)
                    t = payload.strip()
                    if t.startswith(("cycle ", "dt=")):
                        self._set_status("solving — " + t)
                    continue
                self.busy = False
                self._show_extent()
                if kind == "extracted":
                    if payload:
                        self._load_tree(os.path.join(
                            ROOT, "trees", f"_v_{self._stem()}.json"))
                        self.cached = False; self._relabel()
                        self._set_status(
                            f"tree extracted in {int(time.time() - self._t0)}s — "
                            f"inspect it, then Solve FFR")
                    else:
                        self._set_status("extraction FAILED — see log")
                elif kind == "solved":
                    self._after_solve(payload)
        except queue.Empty:
            pass
        self.after(120, self._poll)

    # ------------------------------------------- inlet of a result vs the selection
    def _inlet_request(self):
        """(source, path) the next solve must use: whatever is loaded in the GUI. Case
        BCs win over an inlet CSV (the BC file names its own inlet)."""
        if self.case_bc is not None:
            return ("bc_json", self.case_bc["path"])
        if self.inlet is not None:
            return ("inlet_csv", self.inlet["path"])
        return ("generic", None)

    @staticmethod
    def _result_inlet(r):
        """(source, path, recorded) for a result. Results written before the "inlet"
        key existed are inferred from bc_json / inlet_csv, else generic."""
        r = r or {}
        rec = r.get("inlet")
        if rec:
            return rec.get("source"), rec.get("path"), True
        if r.get("bc_json"):
            return "bc_json", r["bc_json"], False
        if r.get("inlet_csv"):
            return "inlet_csv", r["inlet_csv"], False
        return "generic", None, False

    @staticmethod
    def _same_inlet(a, b):
        norm = lambda p: os.path.normcase(os.path.abspath(p)) if p else None  # noqa: E731
        return a[0] == b[0] and norm(a[1]) == norm(b[1])

    @staticmethod
    def _inlet_text(src, path):
        return ({"bc_json": "case BC JSON", "inlet_csv": "inlet CSV",
                 "generic": "generic HR/BP"}.get(src, str(src))
                + (f" {os.path.basename(path)}" if path else ""))

    @staticmethod
    def _file_stamp(path):
        try:
            st = os.stat(path)
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _check_shown_inlet(self):
        """Say so when the result on screen was solved with a different inlet than the
        one now loaded (a cached result, or BCs imported after solving)."""
        if not self.ffr:
            return
        src, path, rec = self._result_inlet(self.ffr)
        want = self._inlet_request()
        if not self._same_inlet((src, path), want):
            self._say(f"  ⚠ the result on screen was solved with "
                      f"{self._inlet_text(src, path)}"
                      + ("" if rec else " (inferred: this result predates inlet recording)")
                      + f", but {self._inlet_text(*want)} is loaded now — Re-solve FFR "
                        f"to use it")

    def _after_solve(self, ok):
        """A finished solve. A failed one must never leave the previous result on screen:
        it was once exported as if it were the new solve (generic inlet shown and
        exported while case BCs were loaded and the solve had been refused)."""
        out, before = self._solve_out
        after = self._file_stamp(out)
        rc = self._last_rc
        name = os.path.basename(out)
        if not ok:
            self.ffr = None
            self._refresh_table(); self._draw()
            if rc == 3 and after != before:
                self._say(f"\n  ⚠ SOLVE RESULT INVALID (exit 3), written to {name}:")
                self._load_ffr(out)              # refuses it and lists the problems
            else:
                why = next((ln for ln in self._last_lines if ln.startswith(
                    ("case BCs not applied", "case BC file rejected", "inlet CSV rejected",
                     "error:", "Traceback")) or "cannot be combined" in ln), None)
                self._say(f"\n  ⚠ SOLVE FAILED (exit {rc}) — nothing was written: "
                          + (f"{name} unchanged" if after == before else
                             f"⚠ {name} CHANGED although the solve failed"))
                if why:
                    self._say(f"    reason: {why}")
            self._say("    the previous result is no longer shown (cannot be exported as "
                      "this solve); the file on disk is unchanged unless stated")
            self._set_status("⚠ solve FAILED — nothing written, see log")
            return
        if after is None or after == before:
            self.ffr = None
            self._refresh_table(); self._draw()
            self._say(f"\n  ⚠ the solver exited 0 but did not write {name}; nothing shown")
            self._set_status("⚠ solve wrote no result — see log")
            return
        self._load_ffr(out)
        if self.ffr is None:                     # _load_ffr refused it and said why
            return
        src, path, rec = self._result_inlet(self.ffr)
        if not rec or not self._same_inlet((src, path), self._solve_req):
            self.ffr = None
            self._refresh_table(); self._draw()
            self._say(f"  ⚠ RESULT REFUSED: it records "
                      + (self._inlet_text(src, path) if rec else "no inlet source")
                      + f", but this solve asked for {self._inlet_text(*self._solve_req)}")
            self._set_status("⚠ result inlet does not match the request — see log")
            return
        from coronary1d.inlet_csv import describe_record
        self._say("  " + describe_record(self.ffr["inlet"]))
        self._say_pairing()
        self._set_status("FFR solved — not a clinical result")

    def _say_pairing(self):
        """After a solve with case BCs: the outlet pairing it used, from the result."""
        r = self.ffr or {}
        rows = r.get("bc_pairing")
        if not rows:
            return
        self._say(f"\n  case BCs {r.get('bc_case', '?')} "
                  f"({os.path.basename(r.get('bc_json', '?'))}), hyperemia off — "
                  f"outlet pairing:")
        self._say(f"    {'1D outlet':18s} {'cap':12s} {'dist mm':>8s} {'q mL/s':>8s} "
                  f"{'p mmHg':>7s}")
        for e in rows:
            self._say(f"    {e['vessel']:18s} {e['cap']:12s} {e['distance_mm']:8.3f} "
                      f"{e.get('q_mean_ml_s', float('nan')):8.4f} "
                      f"{e.get('p_mean_mmhg', float('nan')):7.2f}")

    # -------------------------------------------------------------------- data
    def _load_tree(self, path):
        d = json.load(open(path))
        self.tree = d["vessels"]
        self.ffr = None
        if "_args" in d:
            self._say("  provenance: " + json.dumps(d["_args"]))
        lab = d.get("_labels")
        if lab:
            self._say(f"  labels: {lab.get('labeling')} ({lab.get('coord_system')}), "
                      f"dominance {lab.get('dominance')}")
            for w in lab.get("warnings") or []:
                self._say(f"  ! {w}")
        self.btn_ffr.config(state="normal")
        self._cloud = self._cloud_key = None     # re-sample the lumen around this tree
        self._refresh_table(); self._draw()
        self._sanity()

    def _sanity(self):
        """Call out an extraction that is obviously wrong rather than just drawing it.

        The aorta failure is recognisable from the numbers alone: a coronary is ~0.5-3 mm
        in radius, so anything above ~4 mm means the aortic root was traced as a vessel.
        Without masking, svCoronaryNormal yields one merged tree with a 13 mm 'vessel' and
        a fitted reference of 393 mm; vmr0069 traces the aortic arch.
        """
        if not self.tree:
            return
        rmax = max(float(np.max(np.asarray(v["radius_profile_cm"], float))) * 10
                   for v in self.tree)
        roots = [v for v in self.tree if not v.get("parent")]
        notes = []
        if rmax > 4.0:
            notes.append(f"largest radius {rmax:.1f} mm — too wide for a coronary; "
                         f"the aortic root is probably still in the tree. "
                         f"Check that the STL includes the aortic root and re-extract.")
        if len(self.tree) <= 2:
            notes.append(f"only {len(self.tree)} vessel(s) extracted — expect ~10-20 for "
                         f"a coronary tree. Check the units.")
        if len(roots) == 1 and rmax > 4.0:
            notes.append("one merged tree: with the aorta masked the left and right "
                         "systems usually separate into root0_* and root1_*.")
        for n in notes:
            self._say("  ⚠ " + n)
        if notes:
            self._set_status("⚠ extraction looks wrong — see log")

    def _load_ffr(self, path):
        """Load an FFR result, but only if it belongs to the tree on screen.

        A stale file is not a cosmetic problem: vessels missing from it fell through to a
        default of 1.0 and rendered GREEN. A cached result from a broken 1-vessel
        extraction was drawn over a 15-vessel tree with zero names in common, showing a
        uniformly healthy coronary tree at FFR 1.239 -- a value that cannot exist.
        """
        cand = json.load(open(path))
        f = cand.get("ffr_distal") or {}
        names = {v["name"] for v in (self.tree or [])}
        hit = len(names & set(f)) if names else 0
        if names and hit < max(1, len(names) // 2):
            self.ffr = None
            self._say(f"\n  ⚠ IGNORED {os.path.basename(path)}: it names "
                      f"{sorted(f)[:3]}… but this tree has {sorted(names)[:3]}… "
                      f"({hit}/{len(names)} match). Re-solve FFR for this tree.")
            self._set_status("⚠ cached FFR belongs to a different tree — re-solve")
            self._refresh_table(); self._draw()
            return
        if cand.get("valid") is False:          # see coronary1d.ffr.result_problems
            self.ffr = None
            self._say("\n  ⚠ SOLVE RESULT INVALID — not shown:\n    "
                      + "\n    ".join(cand.get("problems") or ["(no reason recorded)"]))
            self._set_status("⚠ solve produced non-physical pressures — see log")
            self._refresh_table(); self._draw()
            return
        self.ffr = cand
        pos = sum(1 for v in f.values() if v <= 0.80)
        hi = [n for n, v in f.items() if v > 1.05]
        self._say(f"\n  FFR {min(f.values()):.4f} .. {max(f.values()):.4f}   "
                  f"{pos}/{len(f)} at or below 0.80   "
                  f"converged={self.ffr.get('converged')}")
        if hi:
            self._say(f"  ⚠ FFR above 1.05 on {len(hi)} vessel(s) {hi[:4]} — "
                      f"distal pressure cannot exceed aortic; treat as a defect")
        self._refresh_table(); self._draw()

    def _refresh_table(self):
        """Show the JSON tree AS a tree: each vessel nested under its parent.

        A flat list hides the thing that actually matters about an extraction -- the
        branching structure. Nesting makes a merged or missing branch obvious at a glance,
        and mirrors the parent/child fields the solver reads.
        """
        self.table.delete(*self.table.get_children())
        if not self.tree:
            return
        by = {v["name"]: v for v in self.tree}
        kids = {}
        for v in self.tree:
            kids.setdefault(v.get("parent"), []).append(v["name"])

        def row(name, parent_id):
            v = by[name]
            r = np.asarray(v["radius_profile_cm"], float) * 10.0
            ref = np.asarray(v.get("reference_radius_profile_cm",
                                   v["radius_profile_cm"]), float) * 10.0
            dr = float(np.max(1.0 - r / np.maximum(ref, 1e-9))) * 100
            fv = self.ffr["ffr_distal"].get(name) if self.ffr else None
            nl = self.ffr["n_lesions"].get(name, "") if self.ffr else ""
            tag = ("pos",) if (fv is not None and fv <= 0.80) else (
                  ("warn",) if dr >= 30 else ())
            # leaf name only: the hierarchy already carries the lineage
            short = name.split("_")[-1] if parent_id else name
            iid = self.table.insert(
                parent_id, "end", text=short, open=True, tags=tag,
                values=(short, f"{v['length_cm'] * 10:.1f}", f"{r.min():.2f}",
                        f"{dr:.0f}%", f"{fv:.3f}" if fv is not None else "·", nl))
            for c in sorted(kids.get(name, []),
                            key=lambda n: -by[n]["length_cm"]):
                row(c, iid)

        for rname in sorted(kids.get(None, []), key=lambda n: -by[n]["length_cm"]):
            row(rname, "")

    # ----------------------------------------------------------------- drawing
    def _draw(self):
        self.btn_csv.state(["!disabled" if ((self.ffr or {}).get("waves") or {}).get("t")
                            else "disabled"])
        if self.view_mode.get() == "waves":
            self._draw_waves()
            return
        if not isinstance(self.ax, Axes3D):      # coming back from the waveform view
            self.fig.clf()
            self.ax = self.fig.add_axes([0, 0, 1, 1], projection="3d", facecolor=BG)
        ax = self.ax
        ax.clear(); ax.set_axis_off(); ax.set_facecolor(BG)
        if self.mesh is None:
            self.canvas.draw_idle(); return
        k = self.TO_MM.get(self.units.get(), 1.0)

        V = self._cloud_pts(k)
        if self.show_mesh.get():
            dense = len(V) > MAX_MESH_PTS     # vessel-surface sampling: smaller dots read
            ax.scatter(V[:, 0], V[:, 1], V[:, 2],
                       s=1.0 if dense else 2.2, c=MESH,
                       alpha=0.30 if dense else 0.45,
                       linewidths=0, depthshade=False)

        segs, cols, pts = [], [], []
        by_ffr = self.colour_mode.get() == "ffr" and self.ffr is not None
        for i, v in enumerate(self.tree or []):
            cl = np.asarray(v.get("_centerline_mm", []), float)
            if cl.size == 0:
                continue
            pts.append(cl)
            cl = decimate(cl, MAX_SEG + 1)
            if by_ffr:
                fv = self._ffr_along(v["name"], len(cl))
                if fv is None:                      # no result: grey, not green
                    cols += ["#55646f"] * (len(cl) - 1)
                else:
                    cols += [ffr_color(float(x)) for x in fv[:-1]]
            else:
                cols += [VESSEL_COLS[i % len(VESSEL_COLS)]] * (len(cl) - 1)
            segs += [cl[a:a + 2] for a in range(len(cl) - 1)]

        if segs:
            # ONE artist for the whole tree. Per-segment ax.plot() was ~7500 artists
            # on a 15-vessel tree and made rotation unusable.
            from mpl_toolkits.mplot3d.art3d import Line3DCollection
            lc = Line3DCollection(segs, colors=cols, linewidths=4.0,
                                  capstyle="round", zorder=6)
            ax.add_collection3d(lc)

        # Frame on the TREE when there is one: centring on the whole mesh lets a tall
        # aortic root push the coronaries into the lower third with dead space above.
        P = np.vstack(pts) if pts else V
        ctr = (P.max(0) + P.min(0)) / 2
        rad = float((P.max(0) - P.min(0)).max()) / 2 * (0.62 if pts else 0.56) or 1.0
        ax.set_xlim(ctr[0] - rad, ctr[0] + rad)
        ax.set_ylim(ctr[1] - rad, ctr[1] + rad)
        ax.set_zlim(ctr[2] - rad, ctr[2] + rad)
        try:
            ax.set_box_aspect((1, 1, 1))     # equal aspect: never distort anatomy
        except Exception:
            pass
        ax.view_init(elev=16, azim=-62)
        self._overlay(by_ffr)
        self.canvas.draw_idle()

    def _draw_waves(self):
        """Inlet pressure and mass flow, and pressure and mass flow at every outlet.

        Cycle means are what FFR is defined on, but the waveforms are what show why --
        diastolic dominance, outlet compliance, ringing. Mass flow in g/s as asked, with
        volumetric mL/s on the right axis since clinical numbers are quoted that way.
        """
        w = (self.ffr or {}).get("waves") or {}
        self.fig.clf()
        if not w.get("t"):
            ax = self.fig.add_subplot(111, facecolor=BG)
            ax.set_axis_off()
            msg = ("Solve FFR to see waveforms" if self.tree is not None
                   else "Drop an STL, extract, then solve")
            if self.ffr and not w:
                msg = ("This FFR result predates waveform output.\n"
                       "Re-solve to record them.")
            ax.text(0.5, 0.5, msg, color=MUTED, fontsize=11,
                    ha="center", va="center", transform=ax.transAxes)
            self.ax = ax
            self.canvas.draw_idle()
            return

        t = np.asarray(w["t"])
        rho = float(w.get("rho", 1060.0))
        axs = self.fig.subplots(2, 2)
        self.fig.patch.set_facecolor(BG)
        self.ax = axs[0][0]

        def style(ax, title, ylabel):
            ax.set_facecolor("#19202a")
            ax.set_title(title, color=INK, fontsize=9, pad=6)
            ax.set_xlabel("t [s]", color=MUTED, fontsize=7)
            ax.set_ylabel(ylabel, color=INK, fontsize=8)
            ax.tick_params(colors=MUTED, labelsize=7)
            ax.grid(True, color="#2a3542", lw=0.5, alpha=0.7)
            for sp in ax.spines.values():
                sp.set_color("#2a3542")

        def vol_axis(ax):
            sec = ax.secondary_yaxis(
                "right", functions=(lambda g: g / rho, lambda m: m * rho))
            sec.set_ylabel("mL/s", color=MUTED, fontsize=7)
            sec.tick_params(colors=MUTED, labelsize=6)

        pa = np.asarray(w["pa_mmhg"])
        # source of THIS result (solve wrote inlet_csv), not the current selection
        src = (self.ffr or {}).get("inlet_csv")
        bcf = (self.ffr or {}).get("bc_json")
        style(axs[0][0], "Inlet pressure (aortic) — "
              + (f"BCs: {self.ffr.get('bc_case', '?')} ({os.path.basename(bcf)})" if bcf
                 else f"CSV {os.path.basename(src)}" if src else "generic HR/BP"),
              "p [mmHg]")
        axs[0][0].plot(t, pa, color=INK, lw=1.5)
        axs[0][0].axhline(pa.mean(), color=MUTED, ls="--", lw=0.7)
        axs[0][0].text(t[-1], pa.mean(), f" mean {pa.mean():.1f}", color=MUTED,
                       fontsize=6, va="center", ha="right")

        style(axs[0][1], "Inlet mass flow", "g/s")
        qin = np.asarray(w["qin_g_s"])
        for i, n in enumerate(w["roots"]):
            axs[0][1].plot(t, qin[:, i], lw=1.2, color=VESSEL_COLS[i % len(VESSEL_COLS)],
                           label=n[:18])
        axs[0][1].plot(t, qin.sum(axis=1), color=INK, lw=1.6, ls="--", label="total")
        axs[0][1].legend(fontsize=6, ncol=2, facecolor=PANEL, edgecolor="#2a3542",
                         labelcolor=INK)
        vol_axis(axs[0][1])

        style(axs[1][0], "Outlet pressure", "p [mmHg]")
        pout = np.asarray(w["pout_mmhg"])
        for i, n in enumerate(w["terminals"]):
            axs[1][0].plot(t, pout[:, i], lw=1.0,
                           color=VESSEL_COLS[i % len(VESSEL_COLS)], label=n[:18])
        axs[1][0].legend(fontsize=5, ncol=3, facecolor=PANEL, edgecolor="#2a3542",
                         labelcolor=INK)

        style(axs[1][1], "Outlet mass flow", "g/s")
        qout = np.asarray(w["qout_g_s"])
        for i, n in enumerate(w["terminals"]):
            axs[1][1].plot(t, qout[:, i], lw=1.0,
                           color=VESSEL_COLS[i % len(VESSEL_COLS)], label=n[:18])
        axs[1][1].legend(fontsize=5, ncol=3, facecolor=PANEL, edgecolor="#2a3542",
                         labelcolor=INK)
        vol_axis(axs[1][1])

        mb = (self.ffr or {}).get("mass_balance") or {}
        sub = (f"inlet {np.mean(qin.sum(axis=1)):.2f} g/s   "
               f"outlet {np.mean(qout.sum(axis=1)):.2f} g/s")
        if mb:
            sub += f"   imbalance {mb['imbalance_pct']:.1f}%"
        state = ("hyperemia" if (self.ffr or {}).get("hyperemia", True)
                 else f"{self.ffr.get('bc_state', 'rest')} (case BCs, no hyperemia)")
        self.fig.suptitle(f"{os.path.basename(self.stl_path.get())} — {state}, "
                          f"last cycle\n{sub}", color=INK, fontsize=10)
        self.fig.tight_layout(rect=(0, 0, 1, 0.93))
        self.canvas.draw_idle()

    def _export_waves(self):
        """Same code as tools/export_waves.py, for the result currently shown."""
        sys.path.insert(0, os.path.join(ROOT, "tools"))
        from export_waves import NoWaves, default_out, export_waves
        src = os.path.join(ROOT, "trees", f"_v_{self._stem()}_ffr.json")
        if not ((self.ffr or {}).get("waves") or {}).get("t"):
            self._say("\n  no waveforms to export — solve FFR (native solver) first")
            return
        dflt = default_out(src)
        out = filedialog.asksaveasfilename(
            initialdir=os.path.dirname(dflt), initialfile=os.path.basename(dflt),
            defaultextension=".csv", filetypes=[("CSV", "*.csv"), ("all", "*.*")])
        if not out:
            return
        try:
            n, cols, _ = export_waves(self.ffr, out, src)
        except (NoWaves, OSError) as e:
            self._say(f"\n  ⚠ waveform export failed: {e}")
            return
        self._say(f"\n  waveforms → {out}  ({n} rows x {len(cols)} columns)")

    def _cloud_pts(self, k):
        """Lumen points to draw, in mm.

        Sampling the mesh uniformly is useless here: a coronary mesh's surface area is
        dominated by the aortic root, so a few thousand uniform points leave the
        coronaries almost bare -- and checking that the centerline sits inside the lumen
        is the entire reason to look at this. Once a tree exists, spend the point budget
        only on vertices near it.
        """
        key = (len(self.tree) if self.tree else 0, self.show_mesh.get())
        if getattr(self, "_cloud_key", None) == key and self._cloud is not None:
            return self._cloud * k
        V = np.asarray(self.mesh.vertices, float)
        cls = [np.asarray(v["_centerline_mm"], float) / max(k, 1e-9)
               for v in (self.tree or []) if v.get("_centerline_mm")]
        budget = MAX_MESH_PTS
        if cls:
            from scipy.spatial import cKDTree
            C = np.vstack(cls)
            near = cKDTree(C).query(V, distance_upper_bound=6.0 / max(k, 1e-9))[0]
            sel = np.isfinite(near)
            if sel.sum() >= 50:
                V = V[sel]
                budget = MAX_NEAR_PTS        # denser: far fewer points to cover now
        if len(V) > budget:
            V = V[np.random.default_rng(0).choice(len(V), budget, False)]
        self._cloud, self._cloud_key = V, key
        return V * k

    def _ffr_along(self, name, n):
        """Per-point FFR, or None when this vessel has no result.

        Returning 1.0 for an unknown vessel paints it green, i.e. 'healthy' -- the most
        dangerous possible default. Unknown must look unknown.
        """
        cen = (self.ffr.get("centerline") or {}).get(name)
        if cen:
            x = np.asarray(cen["x_cm"], float); f = np.asarray(cen["ffr"], float)
            return np.interp(np.linspace(x[0], x[-1], n), x, f)
        v = self.ffr["ffr_distal"].get(name)
        return None if v is None else np.full(n, v)

    def _overlay(self, by_ffr):
        """Title and FFR scale drawn in figure coords — cheap, and never rotates."""
        f = self.fig
        for t in list(f.texts):
            t.remove()
        for a in [a for a in f.axes if a is not self.ax]:
            a.remove()
        name = os.path.basename(self.stl_path.get()) or "—"
        n = len(self.tree) if self.tree else 0
        f.text(0.025, 0.965, name, color=INK, fontsize=12, weight="bold")
        sub = f"{n} vessels" if n else "mesh only — not yet extracted"
        if by_ffr:
            d = self.ffr["ffr_distal"]
            pos = sum(1 for v in d.values() if v <= 0.80)
            sub += f"   ·   FFR {min(d.values()):.3f}–{max(d.values()):.3f}" \
                   f"   ·   {pos} at/below 0.80"
        f.text(0.025, 0.935, sub, color=MUTED, fontsize=9)
        if not by_ffr:
            return
        cax = f.add_axes([0.025, 0.06, 0.016, 0.26])
        grad = np.linspace(1.0, 0.65, 160)
        cax.imshow(np.array([[ffr_color(v) for v in grad]]).transpose(1, 0, 2),
                   aspect="auto", origin="upper", extent=(0, 1, 0.65, 1.0))
        cax.set_xticks([]); cax.yaxis.tick_right()
        cax.set_yticks([0.70, 0.80, 0.90, 1.00])
        cax.set_yticklabels(["0.70", "0.80", "0.90", "1.00"],
                            color=MUTED, fontsize=8)
        cax.tick_params(length=0); cax.set_facecolor(BG)
        for sp in cax.spines.values():
            sp.set_visible(False)
        cax.axhline(0.80, color=INK, lw=1.1)
        f.text(0.025, 0.345, "FFR", color=MUTED, fontsize=8)

    # -------------------------------------------------------------------- misc
    def _set_status(self, s):
        self.status.config(text=s); self.update_idletasks()

    def _say(self, s):
        self.log.insert("end", s + "\n"); self.log.see("end")


if __name__ == "__main__":
    Viewer(sys.argv[1] if len(sys.argv) > 1 else None).mainloop()
