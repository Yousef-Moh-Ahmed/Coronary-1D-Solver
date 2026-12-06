#!/usr/bin/env python3
"""Cozy Coronary Lab - a warm, heart-themed desktop UI for the 1D coronary FFR solver.

Put this file next to run_ffr.py (the folder that contains the `coronary1d` package) and run:
    python coronary_gui.py
Pure tkinter: no extra packages needed.
"""
import contextlib, csv, json, math, os, queue, re, sys, threading, time, traceback
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

HERE = os.path.dirname(os.path.abspath(sys.argv[0] if getattr(sys, "frozen", False) else __file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

# ---------------------------------------------------------------- palette
CREAM, CARD, BLUSH, LINE = "#FBF3EA", "#FFF9F2", "#F6E3DA", "#E9D3C6"
INK, SOFT = "#4A2C2A", "#8A6B63"
HEART, CORAL, HONEY, SAGE, DEEP = "#C8434B", "#E8836B", "#E3A94B", "#7FA37A", "#8E2B3A"
SERIF = ("Georgia", 11)
SANS = "Segoe UI"


def font(size=10, weight="normal", fam=SANS):
    return (fam, size, weight)


def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def hex2rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


STOPS = [(1.0, hex2rgb(SAGE)), (0.88, hex2rgb(HONEY)), (0.75, hex2rgb(HEART)), (0.5, hex2rgb(DEEP))]


def ffr_color(v):
    if v >= STOPS[0][0]:
        c = STOPS[0][1]
    elif v <= STOPS[-1][0]:
        c = STOPS[-1][1]
    else:
        for (v0, c0), (v1, c1) in zip(STOPS, STOPS[1:]):
            if v1 <= v <= v0:
                c = lerp(c0, c1, (v0 - v) / (v0 - v1)); break
    return "#%02x%02x%02x" % c


def heart_pts(cx, cy, s, n=90):
    pts = []
    for i in range(n):
        t = 2 * math.pi * i / n
        x = 16 * math.sin(t) ** 3
        y = 13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)
        pts += [cx + x * s, cy - y * s]
    return pts


# ---------------------------------------------------------------- solver wrapper
class QueueWriter:
    def __init__(self, q): self.q = q
    def write(self, s):
        if s: self.q.put(("log", s))
    def flush(self): pass


def run_simulation(cfg, q):
    """Same logic as run_ffr.py, run in-process; returns normalised result dict."""
    import numpy as np
    from coronary1d import Params, load_tree, run_case, summarize
    par = Params(p_sys_mmhg=cfg["psys"], p_dia_mmhg=cfg["pdia"], period=cfg["period"],
                 hyperemia_factor=cfg["hyper"], dx=cfg["dx"] * 1e-3, flow_exponent=cfg["exp"])
    qtot = cfg["qrest"] * 1e-6 if cfg["qrest"] else None
    if not qtot and cfg["flow_csv"]:
        rows = [r for r in csv.reader(open(cfg["flow_csv"]))][1:]
        t = np.array([float(r[0]) for r in rows]); qq = np.array([float(r[1]) for r in rows])
        tr = getattr(np, "trapezoid", None) or np.trapz
        qtot = float(tr(qq, t) / (t[-1] - t[0])) * 1e-6
    if qtot: print(f"total resting coronary flow target: {qtot * 1e6:.2f} mL/s")
    V = load_tree(cfg["tree"], par)
    print(f"{os.path.basename(cfg['tree'])}: {len(V)} vessels")
    case = run_case(V, par, None, qtot, do_rest=not cfg["no_rest"])
    S = summarize(case, par, V)
    out = cfg["out"]; os.makedirs(out, exist_ok=True)
    base = os.path.splitext(os.path.basename(cfg["tree"]))[0]
    slim = json.loads(json.dumps(S))
    for d in slim["vessels"].values(): d.pop("centerline")
    json.dump(slim, open(os.path.join(out, f"{base}_ffr.json"), "w"), indent=2)
    with open(os.path.join(out, f"{base}_centerline_ffr.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["vessel", "x_cm", "ffr"])
        for n, d in S["vessels"].items():
            for x, y in zip(d["centerline"]["x_cm"], d["centerline"]["ffr"]):
                w.writerow([n, f"{x:.4f}", f"{min(y, 1.0):.5f}"])
    return normalise(S, base)


def normalise(S, name):
    vs = {}
    for n, d in S["vessels"].items():
        cl = d.get("centerline") or {}
        vs[n] = dict(d, x=list(cl.get("x_cm", [])), f=[min(y, 1.0) for y in cl.get("ffr", [])])
    return dict(name=name, pa=S["pa_mean_mmhg"], cycles=S.get("cycles"),
                conv=S.get("hyperemia_converged"), vessels=vs)


def load_results(json_path):
    S = json.load(open(json_path))
    base = json_path[:-len("_ffr.json")] if json_path.endswith("_ffr.json") else os.path.splitext(json_path)[0]
    csvp = base + "_centerline_ffr.csv"
    if os.path.exists(csvp):
        for r in csv.DictReader(open(csvp)):
            d = S["vessels"].get(r["vessel"])
            if d is not None:
                d.setdefault("centerline", {"x_cm": [], "ffr": []})
                d["centerline"]["x_cm"].append(float(r["x_cm"])); d["centerline"]["ffr"].append(float(r["ffr"]))
    return normalise(S, os.path.basename(base))


# ---------------------------------------------------------------- app
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Cozy Coronary Lab  \u2665  1D FFR")
        self.geometry("1240x800"); self.minsize(1100, 720)
        self.configure(bg=CREAM)
        self.q = queue.Queue(); self.res = None; self.running = False
        self.phase = 0.0; self.beat = 1.0
        self.v = {k: tk.StringVar(value=val) for k, val in dict(
            tree="", flow_csv="", qrest="", exp="2.7", hyper="0.24", psys="120", pdia="80",
            period="0.9", dx="2.0", out="results").items()}
        self.no_rest = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value="Pick a coronary tree and press start.")
        self._style(); self._build()
        self.after(40, self._tick); self.after(100, self._poll)
        d = os.path.join(HERE, "examples")
        if os.path.isdir(d):
            t = os.path.join(d, "tree_5.json"); c = os.path.join(d, "inlet.csv")
            if os.path.exists(t): self.v["tree"].set(t)
            if os.path.exists(c): self.v["flow_csv"].set(c)

    # ---- styling
    def _style(self):
        s = ttk.Style(self); s.theme_use("clam")
        s.configure("Treeview", background=CARD, fieldbackground=CARD, foreground=INK, rowheight=34,
                    borderwidth=0, font=font(11))
        s.configure("Treeview.Heading", background=BLUSH, foreground=INK, font=font(10, "bold"),
                    relief="flat", padding=8)
        s.map("Treeview", background=[("selected", BLUSH)], foreground=[("selected", INK)])
        s.configure("Cozy.Horizontal.TProgressbar", troughcolor=BLUSH, background=HEART, borderwidth=0,
                    lightcolor=HEART, darkcolor=HEART)
        s.configure("TCheckbutton", background=CARD, foreground=INK, font=font(10))
        s.map("TCheckbutton", background=[("active", CARD)])

    def card(self, parent, **kw):
        return tk.Frame(parent, bg=CARD, highlightbackground=LINE, highlightthickness=1, **kw)

    def button(self, parent, text, cmd, primary=False):
        b = tk.Button(parent, text=text, command=cmd, relief="flat", bd=0, cursor="hand2",
                      bg=HEART if primary else BLUSH, fg="white" if primary else INK,
                      activebackground=DEEP if primary else LINE, activeforeground="white" if primary else INK,
                      font=font(11 if primary else 10, "bold"), padx=14, pady=10 if primary else 5)
        return b

    # ---- layout
    def _build(self):
        # header
        self.head = tk.Canvas(self, height=118, bg=CREAM, highlightthickness=0)
        self.head.pack(fill="x", padx=24, pady=(14, 4))
        body = tk.Frame(self, bg=CREAM); body.pack(fill="both", expand=True, padx=24, pady=(0, 14))
        left = self.card(body, width=340); left.pack(side="left", fill="y", padx=(0, 16)); left.pack_propagate(False)
        right = tk.Frame(body, bg=CREAM); right.pack(side="left", fill="both", expand=True)
        self._build_left(left); self._build_right(right)

    def _field(self, parent, label, key, browse=None, w=None, hint=None):
        f = tk.Frame(parent, bg=CARD); f.pack(fill="x", padx=18, pady=(7, 0))
        tk.Label(f, text=label, bg=CARD, fg=SOFT, font=font(9, "bold")).pack(anchor="w")
        row = tk.Frame(f, bg=CARD); row.pack(fill="x", pady=(2, 0))
        e = tk.Entry(row, textvariable=self.v[key], relief="flat", bg=CREAM, fg=INK, font=font(10),
                     highlightthickness=1, highlightbackground=LINE, highlightcolor=CORAL, insertbackground=INK)
        e.pack(side="left", fill="x", expand=True, ipady=5)
        if browse:
            tk.Button(row, text="\U0001F4C2", command=browse, relief="flat", bg=BLUSH, bd=0, cursor="hand2",
                      font=font(10)).pack(side="left", padx=(6, 0), ipady=1)
        return e

    def _build_left(self, p):
        tk.Label(p, text="Today's recipe", bg=CARD, fg=INK, font=("Georgia", 17, "bold")).pack(anchor="w", padx=18, pady=(16, 0))
        tk.Label(p, text="gentle settings for a 1D heartbeat", bg=CARD, fg=SOFT, font=("Georgia", 10, "italic")).pack(anchor="w", padx=18)
        self._field(p, "CORONARY TREE (.json)", "tree", self.pick_tree)
        self._field(p, "INLET FLOW (.csv, optional)", "flow_csv", self.pick_csv)
        grid = tk.Frame(p, bg=CARD); grid.pack(fill="x", padx=18, pady=(8, 0))
        items = [("Flow exponent", "exp"), ("Hyperemia \u00d7", "hyper"), ("P systolic", "psys"), ("P diastolic", "pdia"),
                 ("Beat period s", "period"), ("dx mm", "dx"), ("Rest flow mL/s", "qrest")]
        for i, (lab, key) in enumerate(items):
            c = tk.Frame(grid, bg=CARD); c.grid(row=i // 2, column=i % 2, sticky="ew", padx=(0, 8) if i % 2 == 0 else 0, pady=3)
            tk.Label(c, text=lab, bg=CARD, fg=SOFT, font=font(9, "bold")).pack(anchor="w")
            tk.Entry(c, textvariable=self.v[key], relief="flat", bg=CREAM, fg=INK, font=font(10), width=11,
                     highlightthickness=1, highlightbackground=LINE, highlightcolor=CORAL).pack(fill="x", ipady=4)
        grid.columnconfigure(0, weight=1); grid.columnconfigure(1, weight=1)
        ttk.Checkbutton(p, text="Skip the resting run (faster)", variable=self.no_rest).pack(anchor="w", padx=18, pady=(10, 0))
        self.run_btn = self.button(p, "\u2665  Start the simulation", self.start, primary=True)
        self.run_btn.pack(fill="x", padx=18, pady=(14, 6))
        row = tk.Frame(p, bg=CARD); row.pack(fill="x", padx=18)
        self.button(p, "Open earlier results\u2026", self.open_results).pack(fill="x", padx=18, pady=(4, 0))
        self.bar = ttk.Progressbar(p, mode="indeterminate", style="Cozy.Horizontal.TProgressbar")
        self.bar.pack(fill="x", padx=18, pady=(14, 4))
        tk.Label(p, textvariable=self.status, bg=CARD, fg=SOFT, font=("Georgia", 10, "italic"), wraplength=300,
                 justify="left").pack(anchor="w", padx=18, pady=(0, 8))
        tk.Label(p, text="Research tool \u2013 not for clinical decisions.", bg=CARD, fg=SOFT,
                 font=font(8)).pack(side="bottom", pady=10)

    def _build_right(self, p):
        self.chips = tk.Frame(p, bg=CREAM); self.chips.pack(fill="x", pady=(0, 10))
        tabs = tk.Frame(p, bg=CREAM); tabs.pack(fill="x")
        self.pages, self.tabbtn = {}, {}
        holder = self.card(p); holder.pack(fill="both", expand=True)
        for key, label in (("tree", "\U0001FAC0 Coronary tree"), ("pull", "\u3030 Pull-back curves"),
                           ("table", "\u2630 Vessel table"), ("log", "\u270E Solver log")):
            b = tk.Button(tabs, text=label, relief="flat", bd=0, cursor="hand2", font=font(10, "bold"), padx=16, pady=8,
                          command=lambda k=key: self.show(k))
            b.pack(side="left", padx=(0, 4)); self.tabbtn[key] = b
            self.pages[key] = tk.Frame(holder, bg=CARD)
        self.tree_cv = tk.Canvas(self.pages["tree"], bg=CARD, highlightthickness=0); self.tree_cv.pack(fill="both", expand=True)
        self.tree_cv.bind("<Configure>", lambda e: self.draw_tree())
        self.pull_cv = tk.Canvas(self.pages["pull"], bg=CARD, highlightthickness=0); self.pull_cv.pack(fill="both", expand=True)
        self.pull_cv.bind("<Configure>", lambda e: self.draw_pull())
        cols = ("vessel", "ffr", "min", "les", "dp", "flow")
        self.table = ttk.Treeview(self.pages["table"], columns=cols, show="headings", selectmode="browse")
        for c, t, w in zip(cols, ("Vessel", "FFR distal", "FFR min", "Lesion (DR%)", "\u0394P mmHg", "Flow mL/s"), (150, 100, 100, 160, 100, 110)):
            self.table.heading(c, text=t); self.table.column(c, width=w, anchor="center" if c != "vessel" else "w")
        self.table.pack(fill="both", expand=True, padx=8, pady=8)
        self.table.tag_configure("bad", background="#F7D6D3"); self.table.tag_configure("mid", background="#FAEBCB")
        self.log = tk.Text(self.pages["log"], bg=CARD, fg=INK, relief="flat", font=("Consolas", 10), padx=14, pady=10, wrap="word")
        self.log.pack(fill="both", expand=True)
        self.show("tree")

    def show(self, key):
        for k, f in self.pages.items(): f.pack_forget()
        self.pages[key].pack(fill="both", expand=True)
        for k, b in self.tabbtn.items():
            b.configure(bg=HEART if k == key else BLUSH, fg="white" if k == key else INK)
        self.cur = key

    # ---- file pickers
    def pick_tree(self):
        p = filedialog.askopenfilename(title="Choose a coronary tree", filetypes=[("JSON", "*.json")], initialdir=HERE)
        if p: self.v["tree"].set(p)

    def pick_csv(self):
        p = filedialog.askopenfilename(title="Choose an inlet flow CSV", filetypes=[("CSV", "*.csv")], initialdir=HERE)
        if p: self.v["flow_csv"].set(p)

    def open_results(self):
        p = filedialog.askopenfilename(title="Open a *_ffr.json result", filetypes=[("FFR results", "*_ffr.json"), ("JSON", "*.json")],
                                       initialdir=os.path.join(HERE, "results"))
        if p:
            try: self.set_result(load_results(p))
            except Exception as e: messagebox.showerror("Could not open", str(e))

    # ---- running
    def start(self):
        if self.running: return
        try:
            cfg = dict(tree=self.v["tree"].get().strip(), flow_csv=self.v["flow_csv"].get().strip() or None,
                       qrest=float(self.v["qrest"].get()) if self.v["qrest"].get().strip() else None,
                       exp=float(self.v["exp"].get()), hyper=float(self.v["hyper"].get()), psys=float(self.v["psys"].get()),
                       pdia=float(self.v["pdia"].get()), period=float(self.v["period"].get()), dx=float(self.v["dx"].get()),
                       out=os.path.join(HERE, self.v["out"].get()), no_rest=self.no_rest.get())
        except ValueError:
            return messagebox.showwarning("Hmm", "One of the numbers doesn't look like a number.")
        if not os.path.isfile(cfg["tree"]):
            return messagebox.showwarning("Hmm", "Please choose a coronary tree .json first.")
        self.running = True; self.run_btn.configure(state="disabled", text="\u2665  Simmering\u2026")
        self.log.delete("1.0", "end"); self.bar.start(12); self.status.set("Warming up the heart\u2026")

        def work():
            w = QueueWriter(self.q)
            try:
                with contextlib.redirect_stdout(w), contextlib.redirect_stderr(w):
                    r = run_simulation(cfg, self.q)
                self.q.put(("done", r))
            except Exception:
                self.q.put(("err", traceback.format_exc()))
        threading.Thread(target=work, daemon=True).start()

    def _poll(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "log":
                    self.log.insert("end", val); self.log.see("end")
                    for line in val.splitlines():
                        if "rest run" in line: self.status.set("Resting heartbeat\u2026 \u2665")
                        elif "hyperemia run" in line: self.status.set("Adenosine hyperemia\u2026 \u2665\u2665")
                        m = re.search(r"cycle (\d+)", line)
                        if m: self.status.set(self.status.get().split(" \u00b7")[0] + f" \u00b7 beat {m.group(1)}")
                elif kind == "done":
                    self.finish(); self.set_result(val)
                    self.status.set("All done \u2013 results saved to the results folder.")
                elif kind == "err":
                    self.finish(); self.status.set("Something went wrong \u2013 see the log tab.")
                    self.log.insert("end", val); self.show("log")
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def finish(self):
        self.running = False; self.bar.stop(); self.run_btn.configure(state="normal", text="\u2665  Start the simulation")

    # ---- results
    def set_result(self, r):
        self.res = r
        for w in self.chips.winfo_children(): w.destroy()
        vs = r["vessels"]
        lesions = [(n, s) for n, d in vs.items() for s in d.get("stenoses", [])]
        sig = [n for n, d in vs.items() if d["ffr_distal"] <= 0.8]
        minf = min(d["ffr_min"] for d in vs.values())
        chips = [("Aortic mean", f"{r['pa']:.1f} mmHg", INK),
                 ("Lesions found", str(len(lesions)), INK),
                 ("FFR \u2264 0.80", f"{len(sig)} vessel{'s' if len(sig) != 1 else ''}", HEART if sig else SAGE),
                 ("Lowest FFR", f"{minf:.3f}", ffr_color(minf)),
                 ("Beats", f"{r['cycles']}  {'converged' if r['conv'] else 'not converged'}", INK if r["conv"] else HEART)]
        for lab, val, col in chips:
            c = tk.Frame(self.chips, bg=CARD, highlightbackground=LINE, highlightthickness=1)
            c.pack(side="left", padx=(0, 10), ipadx=10, ipady=4)
            tk.Label(c, text=lab.upper(), bg=CARD, fg=SOFT, font=font(8, "bold")).pack(anchor="w", padx=8, pady=(4, 0))
            tk.Label(c, text=val, bg=CARD, fg=col, font=("Georgia", 15, "bold")).pack(anchor="w", padx=8, pady=(0, 4))
        self.table.delete(*self.table.get_children())
        for n, d in vs.items():
            les = "  ".join(f"{s['diameter_reduction'] * 100:.0f}%" for s in d.get("stenoses", [])) or "\u2013"
            dp = "  ".join(f"{s['pressure_drop_mmhg']:.1f}" for s in d.get("stenoses", [])) or "\u2013"
            tag = "bad" if d["ffr_distal"] <= 0.8 else "mid" if d["ffr_distal"] <= 0.9 else ""
            self.table.insert("", "end", values=(n, f"{d['ffr_distal']:.3f}", f"{d['ffr_min']:.3f}", les, dp, f"{d['mean_flow_ml_s']:.2f}"), tags=(tag,))
        self.draw_tree(); self.draw_pull()

    # ---- tree drawing
    def draw_tree(self):
        cv = self.tree_cv; cv.delete("all")
        W, H = cv.winfo_width(), cv.winfo_height()
        if W < 50: return
        cv.create_polygon(heart_pts(W * 0.46, H * 0.47, min(W, H) / 38), fill="#FBEDE5", outline="", smooth=True)
        if not self.res:
            cv.create_text(W / 2, H / 2 - 10, text="\u2665", fill=HEART, font=("Georgia", 46))
            cv.create_text(W / 2, H / 2 + 44, text="Your coronary tree will bloom here", fill=SOFT, font=("Georgia", 15, "italic"))
            return
        vs = self.res["vessels"]
        kids = {n: [] for n in vs}; roots = []
        for n, d in vs.items():
            (kids[d["parent"]] if d.get("parent") in vs else roots).append(n)
        order = {}                                   # leaf rows
        def rows(n):
            if not kids[n]: order[n] = len(order); return
            for c in kids[n]: rows(c)
        for r in roots: rows(r)
        nleaf = max(1, len(order))
        ypos = {}
        def ycalc(n):
            ypos[n] = float(order[n]) if not kids[n] else sum(ycalc(c) for c in kids[n]) / len(kids[n])
            return ypos[n]
        for r in roots: ycalc(r)
        xs = {}; xe = {}
        def xcalc(n, x0):
            xs[n] = x0; xe[n] = x0 + vs[n]["length_cm"]
            for c in kids[n]: xcalc(c, xe[n])
        for r in roots: xcalc(r, 0.0)
        xmax = max(xe.values()); L, R, T, B = 110, 70, 50, 70
        sx = (W - L - R) / xmax; sy = (H - T - B) / max(1, nleaf - 1) if nleaf > 1 else 0
        px = lambda x: L + x * sx
        py = lambda y: (H / 2) if nleaf == 1 else T + y * sy
        cv.create_text(24, 24, anchor="w", text=f"{self.res['name']}", fill=INK, font=("Georgia", 14, "bold"))
        # ostium hearts
        for r in roots:
            cv.create_text(px(0) - 34, py(ypos[r]), text="\u2665", fill=HEART, font=("Georgia", 16))
            cv.create_text(px(0) - 34, py(ypos[r]) - 20, text=r, fill=SOFT, font=font(9, "bold"))
        def ribbon(n):
            d = vs[n]; x0, x1 = px(xs[n]), px(xe[n]); y = py(ypos[n])
            r0, r1 = d["r_prox_cm"], d["r_dist_cm"]
            xx, ff = d.get("x") or [0, d["length_cm"]], d.get("f") or [1, d["ffr_distal"]]
            N = 40
            for i in range(N):
                t0, t1 = i / N, (i + 1) / N
                xc = (t0 + t1) / 2 * d["length_cm"]
                f = ff[min(range(len(xx)), key=lambda k: abs(xx[k] - xc))]
                w = 4 + (r0 + (r1 - r0) * (t0 + t1) / 2) * 38
                for s in d.get("stenoses", []):           # visible pinch at lesion
                    g = math.exp(-((xc - s["pos_cm"]) / 0.22) ** 2)
                    w *= 1 - 0.65 * s["diameter_reduction"] * g
                cv.create_line(x0 + (x1 - x0) * t0, y, x0 + (x1 - x0) * t1 + 0.6, y, width=max(2, w), fill=ffr_color(f), capstyle="round")
            for s in d.get("stenoses", []):
                sxp = x0 + (x1 - x0) * s["pos_cm"] / d["length_cm"]
                cv.create_oval(sxp - 5, y - 5, sxp + 5, y + 5, fill=CARD, outline=INK, width=2)
                cv.create_text(sxp, y - 28, text=f"{s['diameter_reduction'] * 100:.0f}% \u00b7 FFR {s['ffr_20mm_distal']:.2f}",
                               fill=INK, font=font(9, "bold"))
            cv.create_text(x1 + 6, y + 22 if kids[n] else y, anchor="n" if kids[n] else "w", text="" if kids[n] else f"  {d['ffr_distal']:.2f}",
                           fill=ffr_color(d["ffr_distal"]), font=("Georgia", 13, "bold"))
            cv.create_text((x0 + x1) / 2, y + 24, text=n, fill=SOFT, font=font(8))
            for c in kids[n]:
                yc = py(ypos[c]); cv.create_line(x1, y, x1, yc, px(xs[c]), yc, smooth=True, width=3, fill=LINE)
                ribbon(c)
        for r in roots: ribbon(r)
        # legend
        lx = W - 250
        for i, (lab, v) in enumerate((("FFR \u2265 0.90", 0.95), ("0.80 \u2013 0.90", 0.85), ("\u2264 0.80", 0.7))):
            cv.create_oval(lx + i * 80, H - 30, lx + i * 80 + 12, H - 18, fill=ffr_color(v), outline="")
            cv.create_text(lx + i * 80 + 16, H - 24, anchor="w", text=lab, fill=SOFT, font=font(8))

    def draw_pull(self):
        cv = self.pull_cv; cv.delete("all")
        W, H = cv.winfo_width(), cv.winfo_height()
        if W < 50: return
        L, R, T, B = 70, 40, 110, 60
        cv.create_text(24, 20, anchor="w", text="Virtual pull-back, ostium \u2192 each branch tip", fill=INK, font=("Georgia", 14, "bold"))
        if not self.res:
            cv.create_text(W / 2, H / 2, text="Run a simulation to see the pull-back curves", fill=SOFT, font=("Georgia", 14, "italic")); return
        vs = self.res["vessels"]
        paths = []
        for leaf in [n for n in vs if not any(d.get("parent") == n for d in vs.values())]:
            chain, m = [], leaf
            while m in vs: chain.append(m); m = vs[m].get("parent")
            xs, fs, off = [], [], 0.0
            for m in reversed(chain):
                d = vs[m]; xs += [off + x for x in d["x"]]; fs += d["f"]; off += d["length_cm"]
            paths.append((leaf, xs, fs))
        xmax = max((max(p[1]) for p in paths if p[1]), default=1)
        lo = min((min(p[2]) for p in paths if p[2]), default=1.0)
        ymin, ymax = min(0.7, math.floor(lo * 10) / 10 - 0.1), 1.02
        px = lambda x: L + x / xmax * (W - L - R); py = lambda y: T + (ymax - y) / (ymax - ymin) * (H - T - B)
        cv.create_rectangle(L, py(0.8), W - R, py(ymin), fill="#FBE6E2", outline="")
        for v in [round(ymin + 0.1 * k, 1) for k in range(int((1.0 - ymin) / 0.1 + 1.5))]:
            cv.create_line(L, py(v), W - R, py(v), fill=LINE); cv.create_text(L - 10, py(v), anchor="e", text=f"{v:.1f}", fill=SOFT, font=font(9))
        cv.create_line(L, py(0.8), W - R, py(0.8), fill=HEART, dash=(6, 4), width=2)
        cv.create_text(W - R - 4, py(0.8) + 12, anchor="e", text="ischaemic threshold 0.80", fill=HEART, font=font(9, "italic"))
        cv.create_text(W / 2, H - 18, text="distance from ostium [cm]", fill=SOFT, font=font(9))
        pal = [HEART, SAGE, HONEY, "#6C8EBF", "#B07AA1", CORAL, "#5B8E7D", DEEP]
        for i, (leaf, xs, fs) in enumerate(paths):
            col = pal[i % len(pal)]
            pts = [c for x, f in zip(xs, fs) for c in (px(x), py(max(ymin, f)))]
            if len(pts) >= 4: cv.create_line(*pts, fill=col, width=3, smooth=True, capstyle="round")
            cv.create_line(L + 10 + 120 * (i % 5), 52 + 20 * (i // 5), L + 28 + 120 * (i % 5), 52 + 20 * (i // 5), fill=col, width=3)
            cv.create_text(L + 34 + 120 * (i % 5), 52 + 20 * (i // 5), anchor="w", text=leaf, fill=INK, font=font(9))

    # ---- animation (heartbeat + ecg)
    def _tick(self):
        speed = 0.16 if self.running else 0.07
        self.phase += speed; cv = self.head; cv.delete("all")
        W = max(cv.winfo_width(), 800)
        beat = 1 + 0.10 * max(0, math.sin(self.phase * 3)) ** 6 * (2.2 if self.running else 1.2)
        cv.create_polygon(heart_pts(62, 62, 2.7 * beat), fill=HEART, outline=DEEP, width=2, smooth=True)
        cv.create_polygon(heart_pts(62, 62, 2.7 * beat * 0.82), fill="", outline="#E26A70", width=1, smooth=True)
        for pts in (((40, 48), (52, 58), (50, 76)), ((84, 46), (74, 62), (80, 80)), ((62, 40), (60, 62), (66, 86))):
            cv.create_line(*[c for p in pts for c in p], smooth=True, fill="#F5B5AE", width=2)
        cv.create_text(128, 40, anchor="w", text="Cozy Coronary Lab", fill=INK, font=("Georgia", 26, "bold"))
        cv.create_text(130, 78, anchor="w", text="a warm little place for 1D hemodynamics & FFR", fill=SOFT, font=("Georgia", 12, "italic"))
        # ecg strip
        x0, x1, y0 = 560, W - 20, 62
        pts = []
        for x in range(x0, x1, 3):
            t = ((x - self.phase * 120) % 220) / 220
            if t < 0.10: y = -4 * math.sin(t / 0.10 * math.pi)
            elif 0.2 < t < 0.24: y = 7 * (t - 0.2) / 0.04
            elif 0.24 <= t < 0.28: y = 7 - 52 * (t - 0.24) / 0.04
            elif 0.28 <= t < 0.32: y = -45 + 60 * (t - 0.28) / 0.04
            elif 0.32 <= t < 0.36: y = 15 - 15 * (t - 0.32) / 0.04
            elif 0.5 < t < 0.65: y = -8 * math.sin((t - 0.5) / 0.15 * math.pi)
            else: y = 0
            pts += [x, y0 + y]
        cv.create_line(*pts, fill=CORAL, width=3, smooth=True)
        cv.create_line(x0, y0 + 44, x1, y0 + 44, fill=LINE)
        self.after(40, self._tick)


if __name__ == "__main__":
    App().mainloop()
