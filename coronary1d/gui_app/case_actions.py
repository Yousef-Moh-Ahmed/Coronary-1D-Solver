"""Save, Save as..., Saved cases and reopening a case: the window side of case_io.

Reopening copies the case's tree and result into a working folder
(trees/gui/opened/<case>_<id>/), so a new solve never writes into the case folder; the
case folder changes only on Save."""
import hashlib
import json
import os
import shutil
import tempfile

from PySide6.QtWidgets import QDialog, QMessageBox

from . import case_io as ci
from . import solve_tools as sv
from . import stl_tools as st
from .case_dialogs import SaveAsDialog, SavedCasesDialog, _exec_dimmed

MAX_RECENT = 20


class CaseManager:
    def __init__(self, win):
        self.win = win
        win.case_folder = None
        self.last_opts = None

    # ---------------------------------------------------------------- state
    def _tabs(self):
        return self.win.tabs

    def result_ok(self):
        s = self._tabs()[2]
        p = getattr(s, "result", None)
        return bool(self.win.step_done[2] and p and os.path.exists(p))

    def available(self):
        imp, cv = self._tabs()[0], self._tabs()[1]
        res = self.result_ok()
        need = "solve first"
        return dict(stl=(imp.info is not None, "no STL"),
                    tree=(cv.tree_path is not None, "convert first"),
                    settings=(imp.info is not None, "no STL"),
                    bc=(res, need), ffr_csv=(res, need), waves_csv=(res, need),
                    log=(True, ""), images=(imp.info is not None, "no STL"))

    def snapshot(self):
        imp, cv, s = self._tabs()[0], self._tabs()[1], self._tabs()[2]
        stl = None
        if imp.info:
            u = imp.unit_box.currentData()
            stl = dict(path=imp.info["path"], units=u, auto_units=getattr(imp, "auto", None),
                       forced=imp.force, faces=imp.info["faces"],
                       size_mm=st.size_mm(imp.info["raw_extent"], u))
        solve = None
        tree = cv.tree_path
        if tree:
            ok = self.result_ok()
            gui = s.gui_snapshot()
            bc_used = None
            if ok and gui.get("mode") == "B":
                import json
                with open(s.result) as f:
                    bc_used = json.load(f).get("bc_json")
                if not (bc_used and os.path.exists(bc_used)) and s.bc is not None:
                    bc_used = s.bc["path"]
            solve = dict(gui=gui, cmd=getattr(s, "last_cmd", None) if ok else None,
                         solver=getattr(s, "solve_kind", None) or sv.solver_script()[1],
                         outlets_path=sv.outlets_path(tree) if ok else None,
                         params_path=sv.params_path(tree) if ok else None,
                         result_path=s.result if ok else None, bc_used=bc_used)
        return dict(name=self.win.case_name, stl=stl,
                    converter=cv.settings_dict() if imp.info else None, tree_path=tree,
                    solve=solve, images={}, log_text=self.win.log.plain_text(),
                    log_entries=list(self.win.log.entries),
                    steps_done=list(self.win.step_done), software=ci.software_version())

    def render_images(self, out_dir):
        """PNGs of the STL and of the tree (by FFR when solved), on a white background
        for print. The view is put back exactly as it was."""
        from vtkmodules.vtkRenderingCore import vtkCamera
        v = self.win.view
        cam = v.ren.GetActiveCamera()
        saved = vtkCamera()
        saved.DeepCopy(cam)
        page = v.stack.currentWidget()
        v.show_page(None)
        sel = v.selected
        v.highlight(None)
        out = {}

        def only(role):
            for d in v.actors.values():
                d["actor"].SetVisibility(d["role"] == role)

        def shot(key, role):
            only(role)
            v.reset_camera()
            p = os.path.join(out_dir, f"{key}.png")
            v.screenshot(p, scale=1, background=(1.0, 1.0, 1.0))
            out[key] = p
        try:
            if v.has_role("surface"):
                v.set_opacity("surface", 1.0)
                shot("stl", "surface")
            if self.result_ok():
                rs = self._tabs()[3]
                rs.load()
                rs._draw()
                if v.has_role("ffr"):
                    shot("tree_ffr", "ffr")
            elif v.has_role("tree"):
                shot("tree", "tree")
        finally:
            cam.DeepCopy(saved)
            for d in v.actors.values():
                d["actor"].SetVisibility(False)
            self._tabs()[self.win.current].activate()     # each tab sets its own scene
            if sel:
                v.highlight(sel)
            if page is not v.vtk and self.win.current == 3:
                v.show_page(page)
            v.render()
        return out

    # ---------------------------------------------------------------- save
    def save(self):
        f = self.win.case_folder
        if f and self.last_opts and os.path.isdir(f):
            return self.save_to(f, self.last_opts)        # overwrite, no questions
        return self.save_as()

    def save_as(self, opts=None):
        """opts: skip the dialog (tests)."""
        w = self.win
        if w.busy():
            w.log.add("Busy: wait for the current job or Cancel it first.", "warn")
            return False
        if self._tabs()[0].info is None:
            w.log.add("Nothing to save yet: open an STL first.", "warn")
            return False
        if opts is None:
            imp = self._tabs()[0]
            dlg = SaveAsDialog(w, w.case_name,
                               w.settings.get("case_location") or ci.default_location(),
                               self.available(), w.settings.get("prepared_by", ""),
                               os.path.basename(imp.info["path"]), self.result_ok())
            if _exec_dimmed(dlg, w) != QDialog.Accepted:
                return False
            opts = dlg.options()
            folder = os.path.join(opts["location"], opts["name"])
            if ci.read_case(folder, quiet=True) and not _same(folder, w.case_folder):
                r = QMessageBox.question(w, "Replace case",
                                         f"A saved case is already in\n{folder}\n\n"
                                         "Replace it?")
                if r != QMessageBox.Yes:
                    return False
            w.settings.set("case_location", opts["location"])
            w.settings.set("prepared_by", opts["prepared_by"])
        return self.save_to(os.path.join(opts["location"], opts["name"]), opts)

    def save_to(self, folder, opts):
        w = self.win
        if w.busy():
            w.log.add("Busy: wait for the current job or Cancel it first.", "warn")
            return False
        avail = {k for k, (on, _) in self.available().items() if on}
        items = set(opts["items"]) & avail
        w.set_case_name(opts["name"])
        snap = self.snapshot()
        tmp = tempfile.mkdtemp(prefix="cor1d_case_")
        try:
            if "images" in items or opts.get("pdf"):
                snap["images"] = self.render_images(tmp)
            writer = self._tabs()[2].bc_writer(opts["name"]) if snap.get("solve") else None
            case = ci.write_case(folder, snap, items, dict(
                pdf=bool(opts.get("pdf")), paper=opts.get("paper", "A4"),
                waves=opts.get("waves", "all"), prepared_by=opts.get("prepared_by", "")),
                bc_writer=writer)
        except Exception as e:
            shutil.rmtree(tmp, ignore_errors=True)
            w.log.add(f"Save failed: {e}", "error")
            return False
        w.case_folder = os.path.abspath(folder)
        self.last_opts = dict(opts)
        self._remember(case, folder)
        w.log.add(f"Saved case to {folder}{os.sep} ({len(case['files'])} files)")
        if case.get("bc_note"):
            w.log.add("Boundary conditions: " + case["bc_note"], "warn")
        if not opts.get("pdf"):
            shutil.rmtree(tmp, ignore_errors=True)
            return True
        from . import report
        paths = ci.case_paths(folder, case)
        solve = snap.get("solve") or {}
        ctx = dict(case=case, folder=os.path.abspath(folder) + os.sep, stl=snap["stl"],
                   converter=snap["converter"], tree_path=snap["tree_path"], solve=solve,
                   result_path=solve.get("result_path"),
                   outlets_path=solve.get("outlets_path"),
                   params_path=solve.get("params_path"),
                   images=snap["images"], warnings=case["warnings"],
                   prepared_by=opts.get("prepared_by", ""), paper=opts.get("paper", "A4"),
                   waves=opts.get("waves", "all"))
        pdf = paths["pdf"]

        def work(job):
            job.progress.emit(0.2, "Writing the PDF report")
            return report.make_report(pdf, ctx)

        def done(value, err, cancelled):
            shutil.rmtree(tmp, ignore_errors=True)
            if value and not err:
                w.log.add(f"Report: {value}")
                self.report_done = value
        self.report_done = None
        return w.run_thread(work, "Writing the PDF report", done)

    def _remember(self, case, folder):
        rec = [c for c in self.win.settings.get("recent_cases", [])
               if not _same(c.get("folder"), folder)]
        rec.insert(0, dict(folder=os.path.abspath(folder), name=case["name"],
                           saved=case["saved"], min_ffr=case["summary"]["min_ffr"]))
        self.win.settings.set("recent_cases", rec[:MAX_RECENT])
        try:
            self.win.settings.save()
        except OSError:
            pass

    # ---------------------------------------------------------------- open
    def saved_cases(self):
        w = self.win
        dlg = SavedCasesDialog(w, w.settings.get("recent_cases", []))
        ok = _exec_dimmed(dlg, w) == QDialog.Accepted
        if dlg.removed:
            w.settings.set("recent_cases", [c for c in w.settings.get("recent_cases", [])
                                            if c["folder"] not in dlg.removed])
        if ok and dlg.choice:
            self.open_case(dlg.choice)

    def open_case(self, folder, then=None):
        w = self.win
        if w.busy():
            w.log.add("Busy: wait for the current job or Cancel it first.", "warn")
            return False
        try:
            case = ci.read_case(folder)
        except ValueError as e:
            w.log.add(f"Not a case folder: {e}", "error")
            return False
        p = ci.case_paths(folder, case)
        stl = p["stl"] or (case.get("source_stl") if case.get("source_stl") and
                           os.path.exists(case["source_stl"]) else None)
        if not stl:
            w.log.add("This case has no STL (neither a copy nor the original).", "error")
            return False
        conv, solver = ci.load_json(p["converter"]), ci.load_json(p["solver"])
        work = os.path.join(st.TREES_DIR, "opened", ci.safe_name(case["name"]) + "_" +
                            hashlib.md5(os.path.normcase(os.path.abspath(folder))
                                        .encode()).hexdigest()[:8])
        os.makedirs(work, exist_ok=True)
        tree = res = None
        if p["tree"]:
            tree = os.path.join(work, ci.safe_name(case["name"]) + ".json")
            shutil.copyfile(p["tree"], tree)
            for side in (sv.result_path(tree), sv.outlets_path(tree), sv.params_path(tree)):
                if os.path.exists(side):
                    os.remove(side)
            if p["result"]:
                res = sv.result_path(tree)
                shutil.copyfile(p["result"], res)
                if p["outlets"]:
                    shutil.copyfile(p["outlets"], sv.outlets_path(tree))
                if (solver or {}).get("params_used"):          # so a re-save keeps them
                    with open(sv.params_path(tree), "w") as f:
                        json.dump(solver["params_used"], f, indent=1)
        w.log.add(f"Opening case {case['name']} (saved {case.get('saved', '?')}) "
                  f"from {folder}")

        def after_stl():
            imp, cv, s = self._tabs()[0], self._tabs()[1], self._tabs()[2]
            if conv and conv.get("stl"):
                imp.set_units(conv["stl"]["units"], conv["stl"].get("forced"))
            if conv and conv.get("gui"):
                cv.apply_settings(conv["gui"])
            if tree:
                cv.show_tree(tree, cached=True)
                s.tree_changed()
            gui = (solver or {}).get("gui") or {}
            if tree and gui and "invalid" not in gui:
                s.apply_settings(gui, case_bc=p["case_bc"], inlet_csv=p["inlet_csv"])
            if res:
                g = {k: v for k, v in gui.items() if k != "map_user"}
                s.result, s.solve_settings = res, g
                s.last_cmd, s.solve_kind = solver.get("command"), solver.get("solver")
                w.mark_done(2, True)
            w.case_folder = os.path.abspath(folder)
            pdf = case.get("pdf") or {}
            self.last_opts = dict(location=os.path.dirname(os.path.abspath(folder)),
                                  name=case["name"], items=case.get("items") or
                                  [k for k, _ in ci.ITEMS], pdf=bool(pdf.get("pdf")),
                                  paper=pdf.get("paper", "A4"), waves=pdf.get("waves", "all"),
                                  prepared_by=pdf.get("prepared_by", ""))
            w.set_case_name(case["name"])
            self._remember(case, folder)
            w.log.add(f"Case {case['name']} restored: "
                      + ", ".join(x for x, ok in (("geometry", True), ("tree", tree),
                                                  ("settings", conv or solver),
                                                  ("result", res)) if ok))
            w.set_tab(3 if res else 2 if tree else 1 if conv else 0)
            if then:
                then()
        self._tabs()[0].load(stl, then=after_stl)
        return True


def _same(a, b):
    if not a or not b:
        return False
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))
