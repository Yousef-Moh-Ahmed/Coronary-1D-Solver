"""The shared centre view: header (title · hint · Reset view · Expand view), a VTK 3D
scene or another page (waveform plots, Phase 5), and a one-line footer.

Mouse: left-drag rotates, wheel zooms, right-drag pans (middle-drag pans too). A left
click without dragging picks the object under the cursor and emits picked(name).
Hover: over an actor with a probe (set_probe), the value under the cursor is shown in a
tooltip. Mouse moves only record the position; one pick runs at most every HOVER_MS,
never while a button is held, through a cell locator built once per surface."""
import numpy as np
from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QPushButton, QStackedWidget,
                               QVBoxLayout, QWidget)

import vtkmodules.vtkInteractionStyle  # noqa: F401  (registers interactor styles)
import vtkmodules.vtkRenderingOpenGL2  # noqa: F401  (OpenGL backend)
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData, vtkPolyLine
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
from vtkmodules.vtkRenderingCore import (vtkActor, vtkCellPicker, vtkPolyDataMapper,
                                         vtkRenderer)

CLICK_PX = 4          # a press-release closer than this is a click, not a drag
HOVER_MS = 30         # hover probe: at most one pick per this many ms
HOVER_TOL = 0.0025    # hover pick tolerance, fraction of the window diagonal
HIGHLIGHT_COLOR = "#ff4fd8"   # every highlighted tree line, whatever its own colour (purple)


class _Style(vtkInteractorStyleTrackballCamera):
    """Trackball camera with right-drag = pan, and click detection."""

    def __init__(self, on_click, on_move=None):
        super().__init__()
        self._on_click = on_click
        self._on_move = on_move or (lambda x, y, busy: None)
        self._down = None
        self._buttons = 0             # buttons held (rotating / panning): no hover probe
        self.AddObserver("RightButtonPressEvent", self._rdown)
        self.AddObserver("RightButtonReleaseEvent", self._rup)
        self.AddObserver("MiddleButtonPressEvent", self._mdown)
        self.AddObserver("MiddleButtonReleaseEvent", self._mup)
        self.AddObserver("LeftButtonPressEvent", self._ldown)
        self.AddObserver("LeftButtonReleaseEvent", self._lup)
        self.AddObserver("MouseMoveEvent", self._move)
        self.AddObserver("MouseWheelForwardEvent", self._wheel_f)
        self.AddObserver("MouseWheelBackwardEvent", self._wheel_b)
        self.AddObserver("LeaveEvent", lambda o, e: self._on_move(-1, -1, True))

    def _press(self):
        self._buttons += 1
        self._on_move(-1, -1, True)

    def _release(self):
        self._buttons = max(self._buttons - 1, 0)

    def _rdown(self, _o, _e):
        self._press()
        self.OnMiddleButtonDown()

    def _rup(self, _o, _e):
        self.OnMiddleButtonUp()
        self._release()

    def _mdown(self, _o, _e):
        self._press()
        self.OnMiddleButtonDown()

    def _mup(self, _o, _e):
        self.OnMiddleButtonUp()
        self._release()

    def _move(self, _o, _e):
        self.OnMouseMove()
        self._on_move(*self.GetInteractor().GetEventPosition(), self._buttons > 0)

    def _wheel_f(self, _o, _e):
        self.OnMouseWheelForward()
        self._on_move(*self.GetInteractor().GetEventPosition(), False)

    def _wheel_b(self, _o, _e):
        self.OnMouseWheelBackward()
        self._on_move(*self.GetInteractor().GetEventPosition(), False)

    def _ldown(self, _o, _e):
        self._down = self.GetInteractor().GetEventPosition()
        self._press()
        self.OnLeftButtonDown()

    def _lup(self, _o, _e):
        self.OnLeftButtonUp()
        self._release()
        up = self.GetInteractor().GetEventPosition()
        if self._down is not None and abs(up[0] - self._down[0]) <= CLICK_PX \
                and abs(up[1] - self._down[1]) <= CLICK_PX:
            self._on_click(*up)
        self._down = None


class View3D(QFrame):
    picked = Signal(str)              # object name ('' = background)
    expand_toggled = Signal()

    def __init__(self, theme, parent=None):
        super().__init__(parent)
        self.theme = theme
        self.setObjectName("viewCard")
        self.setAttribute(Qt.WA_StyledBackground, True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(6)
        head = QHBoxLayout()
        self.title = QLabel("STL preview")
        self.title.setObjectName("viewTitle")
        self.hint = QLabel("drag to rotate · scroll to zoom · right-drag to pan")
        self.hint.setObjectName("viewHint")
        self.reset_btn = QPushButton("Reset view")
        self.reset_btn.setObjectName("viewBtn")
        self.reset_btn.clicked.connect(self.reset_camera)
        self.expand_btn = QPushButton("Restore panels")
        self.expand_btn.setObjectName("viewBtn")
        self.expand_btn.setMinimumWidth(self.expand_btn.sizeHint().width() + 16)
        self.expand_btn.setText("Expand view")
        self.expand_btn.clicked.connect(self.expand_toggled.emit)
        head.addWidget(self.title)
        head.addStretch(1)
        head.addWidget(self.hint)
        head.addSpacing(6)
        head.addWidget(self.reset_btn)
        head.addWidget(self.expand_btn)
        lay.addLayout(head)
        self.stack = QStackedWidget()
        self.vtk = QVTKRenderWindowInteractor(self)
        self.ren = vtkRenderer()
        self.vtk.GetRenderWindow().AddRenderer(self.ren)
        self.iren = self.vtk.GetRenderWindow().GetInteractor()
        self._style = _Style(self._click, self._on_move)
        self.iren.SetInteractorStyle(self._style)
        self.picker = vtkCellPicker()
        self.picker.SetTolerance(0.006)
        self.hover_picker = vtkCellPicker()
        # tighter than a click (0.006): within the tolerance VTK takes the line piece
        # nearest the camera, so 0.006 (~8 px) read tree lines up to 2 mm off; 0.0025 is
        # about the drawn line's half-width
        self.hover_picker.SetTolerance(HOVER_TOL)
        self.hover_picker.PickFromListOn()      # only actors with a probe
        self.probes = {}              # actor name -> fn(point_ids, weights) -> text | None
        self._locators = {}           # actor name -> vtkStaticCellLocator (surfaces)
        self._hover_pos = None
        self._hover_done = None       # (pos, camera) of the last pick: skip repeats
        self.probe_text = ""          # what the probe shows now ('' = nothing)
        self._hover_timer = QTimer(self)
        self._hover_timer.setSingleShot(True)
        self._hover_timer.setInterval(HOVER_MS)
        self._hover_timer.timeout.connect(self._hover_pick)
        self.stack.addWidget(self.vtk)
        self.empty = QLabel("")
        self.empty.setObjectName("viewHint")
        lay.addWidget(self.stack, 1)
        self.footer = QLabel("")
        self.footer.setObjectName("viewFooter")
        self.footer.setTextFormat(Qt.RichText)
        lay.addWidget(self.footer)
        self.actors = {}              # name -> dict(actor, role, color, width, opacity)
        self.selected = None
        self.last_pick = None         # what the last click hit (set before picked is emitted)
        self.select_recolors = True   # False: a selected line keeps its colour, only thicker
        self._started = False
        self.apply_theme()

    # ----------------------------------------------------------------- lifecycle
    def showEvent(self, e):
        super().showEvent(e)
        if not self._started:
            self._started = True
            self.iren.Initialize()
            self.render()

    def shutdown(self):
        try:
            self.vtk.Finalize()
        except Exception:
            pass

    def add_page(self, w):
        self.stack.addWidget(w)

    def show_page(self, w=None):
        self.stack.setCurrentWidget(w or self.vtk)
        if w is None:
            self.render()

    # ----------------------------------------------------------------- theme
    def apply_theme(self):
        c = self.theme.c
        self.setStyleSheet(
            f"QFrame#viewCard {{ background: {c['view_bg']}; border-radius: 10px; }}"
            f"QLabel#viewTitle {{ color: {c['view_text']}; font-weight: 600; }}"
            f"QLabel#viewHint, QLabel#viewFooter {{ color: {c['view_text']}; "
            f"font-size: 12px; }}")
        self.ren.SetBackground(*self.theme.rgb("view_bg"))
        self.render()

    def render(self):
        if self._started:
            self.vtk.GetRenderWindow().Render()

    # ----------------------------------------------------------------- scene
    def clear(self, role=None):
        for n in [n for n, d in self.actors.items() if role is None or d["role"] == role]:
            self._drop_probe(n)
            self.ren.RemoveActor(self.actors.pop(n)["actor"])
        if self.selected not in self.actors:
            self.selected = None

    def add_polyline(self, name, pts, color, width=4.0, role="tree", opacity=1.0,
                     scalars=None, table=None):
        """pts: (N, 3) in mm. One actor per segment, so it can be picked/highlighted.

        scalars (N,) + table (lo, hi, rgb (n,3)): coloured per point through that colour
        table (NaN drawn in `color`) instead of one colour."""
        pts = np.asarray(pts, float)
        vp = vtkPoints()
        for p in pts:
            vp.InsertNextPoint(*p)
        line = vtkPolyLine()
        line.GetPointIds().SetNumberOfIds(len(pts))
        for i in range(len(pts)):
            line.GetPointIds().SetId(i, i)
        cells = vtkCellArray()
        cells.InsertNextCell(line)
        pd = vtkPolyData()
        pd.SetPoints(vp)
        pd.SetLines(cells)
        a = self._add(name, pd, color, width, role, opacity, lines=True)
        if scalars is not None and table is not None:
            self.set_scalars(name, scalars, table)
        return a

    def set_scalars(self, name, scalars, table):
        """Colour `name` per point by scalars (one per point of the polydata it was added
        with) through table = (lo, hi, rgb (n, 3)); NaN in the actor's own colour."""
        from vtkmodules.util.numpy_support import numpy_to_vtk
        pd = self.actors[name]["actor"].GetMapper().GetInput()
        from vtkmodules.vtkCommonCore import vtkLookupTable
        arr = numpy_to_vtk(np.ascontiguousarray(scalars, dtype=np.float64), deep=True)
        arr.SetName("scalars")
        pd.GetPointData().SetScalars(arr)
        lo, hi, rgb = table
        lut = vtkLookupTable()
        lut.SetNumberOfTableValues(len(rgb))
        lut.SetTableRange(lo, hi)
        for i, c in enumerate(rgb):
            lut.SetTableValue(i, float(c[0]), float(c[1]), float(c[2]), 1.0)
        from PySide6.QtGui import QColor
        q = QColor(self.actors[name]["color"])
        lut.SetNanColor(q.redF(), q.greenF(), q.blueF(), 1.0)
        lut.Build()
        m = self.actors[name]["actor"].GetMapper()
        m.SetLookupTable(lut)
        m.SetScalarRange(lo, hi)
        m.SetScalarModeToUsePointData()
        m.InterpolateScalarsBeforeMappingOn()     # sharp colour steps at 0.80 / 0.90
        self.actors[name]["scalars"] = True
        self._paint(name)

    def show_scalars(self, name, on):
        """Switch an actor between its per-point colours and its plain colour."""
        if name in self.actors:
            self.actors[name]["scalars_off"] = not on
            self._paint(name)

    def set_actor_opacity(self, name, opacity):
        if name in self.actors:
            self.actors[name]["opacity"] = opacity
            self.actors[name]["actor"].GetProperty().SetOpacity(opacity)

    def add_polydata(self, name, pd, color, role="surface", opacity=1.0):
        return self._add(name, pd, color, 1.0, role, opacity, lines=False)

    def add_mesh(self, name, vertices, faces, color, role="surface", opacity=1.0):
        """Triangle surface from numpy arrays (vertices (N,3) mm, faces (M,3))."""
        from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
        v = np.ascontiguousarray(vertices, dtype=np.float64)
        f = np.asarray(faces, dtype=np.int64)
        pts = vtkPoints()
        pts.SetData(numpy_to_vtk(v, deep=True))
        conn = np.hstack([np.full((len(f), 1), 3, np.int64), f]).ravel()
        cells = vtkCellArray()
        cells.SetCells(len(f), numpy_to_vtkIdTypeArray(conn, deep=True))
        pd = vtkPolyData()
        pd.SetPoints(pts)
        pd.SetPolys(cells)
        from vtkmodules.vtkFiltersCore import vtkPolyDataNormals
        nf = vtkPolyDataNormals()
        nf.SetInputData(pd)
        nf.SplittingOff()
        nf.ConsistencyOn()           # one orientation per body: no black inside-out patches
        nf.AutoOrientNormalsOn()     # outward (needs a closed body; harmless otherwise)
        nf.Update()
        return self._add(name, nf.GetOutput(), color, 1.0, role, opacity, lines=False)

    def add_sphere(self, name, center, radius, color, role="outlet"):
        from vtkmodules.vtkFiltersSources import vtkSphereSource
        sp = vtkSphereSource()
        sp.SetCenter(*[float(c) for c in center])
        sp.SetRadius(float(radius))
        sp.SetThetaResolution(16)
        sp.SetPhiResolution(12)
        sp.Update()
        return self._add(name, sp.GetOutput(), color, 1.0, role, 1.0, lines=False)

    def set_opacity(self, role, opacity):
        for d in self.actors.values():
            if d["role"] == role:
                d["opacity"] = opacity
                d["actor"].GetProperty().SetOpacity(opacity)
        self.render()

    def set_pickable(self, role, on):
        for d in self.actors.values():
            if d["role"] == role:
                d["actor"].SetPickable(on)

    def has_role(self, role):
        return any(d["role"] == role for d in self.actors.values())

    def _add(self, name, pd, color, width, role, opacity, lines):
        if name in self.actors:
            self._drop_probe(name)
            self.ren.RemoveActor(self.actors.pop(name)["actor"])
        m = vtkPolyDataMapper()
        m.SetInputData(pd)
        m.ScalarVisibilityOff()       # one colour unless _set_scalars turns it on
        a = vtkActor()
        a.SetMapper(m)
        pr = a.GetProperty()
        if lines:
            pr.SetRenderLinesAsTubes(True)
            pr.SetLineWidth(width)
            pr.LightingOff()          # flat colour, as in the design (no dark far sides)
        pr.SetOpacity(opacity)
        self.actors[name] = dict(actor=a, role=role, color=color, width=width,
                                 opacity=opacity, lines=lines)
        self._paint(name)
        self.ren.AddActor(a)
        return a

    def set_color(self, name, color):
        if name in self.actors:
            self.actors[name]["color"] = color
            self._paint(name)

    def set_visible(self, role, on):
        for d in self.actors.values():
            if d["role"] == role:
                d["actor"].SetVisibility(on)
        self.render()

    def highlight(self, name):
        """Draw `name` thicker in the selection colour; None clears it."""
        old, self.selected = self.selected, name if name in self.actors else None
        for n in {old, self.selected} - {None}:
            self._paint(n)
        self.render()

    def _paint(self, name):
        d = self.actors[name]
        pr = d["actor"].GetProperty()
        sel = name == self.selected and d["lines"]
        col = HIGHLIGHT_COLOR if sel and self.select_recolors else d["color"]
        from PySide6.QtGui import QColor
        q = QColor(col)
        pr.SetColor(q.redF(), q.greenF(), q.blueF())
        if d.get("scalars"):          # per-point colours, except while highlighted
            d["actor"].GetMapper().SetScalarVisibility(
                not (sel and self.select_recolors) and not d.get("scalars_off"))
        if d["lines"]:
            pr.SetLineWidth(d["width"] * (2.2 if sel else 1.0))

    def reset_camera(self):
        self.ren.ResetCamera()
        self.render()

    def _click(self, x, y):
        name = ""
        self.last_pick = None
        if self.picker.Pick(x, y, 0, self.ren):
            a = self.picker.GetActor()
            for n, d in self.actors.items():
                if d["actor"] is a:
                    name = n
                    break
            ds, cid = self.picker.GetDataSet(), self.picker.GetCellId()
            if name and ds is not None and cid >= 0:
                ids = ds.GetCell(cid).GetPointIds()
                self.last_pick = dict(
                    name=name, cell=cid, point_ids=[ids.GetId(i) for i in
                                                    range(ids.GetNumberOfIds())],
                    pcoords=tuple(self.picker.GetPCoords()),
                    sub_id=self.picker.GetSubId(), position=tuple(self.picker.GetPickPosition()))
        self.picked.emit(name)

    # ----------------------------------------------------------------- hover probe
    def set_probe(self, name, fn):
        """Show fn(point_ids, weights) -> text (None = nothing) while the cursor is over
        actor `name`. point_ids/weights: the picked triangle's 3 corners with barycentric
        weights, or the picked line piece's 2 ends with linear weights."""
        if name not in self.actors:
            return
        self._drop_probe(name)
        d = self.actors[name]
        self.probes[name] = fn
        self.hover_picker.AddPickList(d["actor"])
        if not d["lines"]:            # big surfaces: pick through a locator, not every face
            from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator
            loc = vtkStaticCellLocator()
            loc.SetDataSet(d["actor"].GetMapper().GetInput())
            loc.BuildLocator()
            self._locators[name] = loc
            self.hover_picker.AddLocator(loc)
            self.picker.AddLocator(loc)          # clicks get faster too; same result

    def _drop_probe(self, name):
        if name in self.probes:
            self.probes.pop(name)
            self.hover_picker.DeletePickList(self.actors[name]["actor"])
        loc = self._locators.pop(name, None)
        if loc is not None:
            self.hover_picker.RemoveLocator(loc)
            self.picker.RemoveLocator(loc)
        self._hover_done = None

    def _on_move(self, x, y, busy):
        if busy or not self.probes:
            self._hover_pos = None
            self._hover_done = None   # coming back to the same spot picks again
            self._hover_timer.stop()
            self._show_probe("")
            return
        self._hover_pos = (x, y)
        if not self._hover_timer.isActive():
            self._hover_timer.start()

    def _hover_pick(self):
        pos = self._hover_pos
        if pos is None or not self.probes:
            return
        cam = self.ren.GetActiveCamera()
        key = (pos, cam.GetPosition(), cam.GetFocalPoint(), cam.GetViewUp())
        if key == self._hover_done:
            return
        self._hover_done = key
        text = ""
        hp = self.hover_picker
        if hp.Pick(pos[0], pos[1], 0, self.ren):
            a = hp.GetActor()
            name = next((n for n, d in self.actors.items() if d["actor"] is a), None)
            fn = self.probes.get(name)
            ds, cid = hp.GetDataSet(), hp.GetCellId()
            if fn and ds is not None and cid >= 0:
                ids, w = probe_weights(ds.GetCell(cid), hp.GetSubId(), hp.GetPCoords())
                if ids:
                    text = fn(ids, w) or ""
        self._show_probe(text)

    def _show_probe(self, text):
        """Tooltip next to the cursor; '' hides it."""
        from PySide6.QtWidgets import QToolTip
        if text:
            QToolTip.showText(QCursor.pos() + QPoint(16, 16), text, self.vtk)
        elif self.probe_text:
            QToolTip.hideText()
        self.probe_text = text

    def screenshot(self, path, scale=2, background=None):
        """PNG of the 3D scene (for case folders and the report)."""
        from vtkmodules.vtkIOImage import vtkPNGWriter
        from vtkmodules.vtkRenderingCore import vtkWindowToImageFilter
        old = self.ren.GetBackground()
        if background is not None:
            self.ren.SetBackground(*background)
        self.vtk.GetRenderWindow().Render()
        f = vtkWindowToImageFilter()
        f.SetInput(self.vtk.GetRenderWindow())
        f.SetScale(scale)
        f.ReadFrontBufferOff()
        f.Update()
        w = vtkPNGWriter()
        w.SetFileName(path)
        w.SetInputConnection(f.GetOutputPort())
        w.Write()
        self.ren.SetBackground(*old)
        self.render()


def probe_weights(cell, sub_id, pcoords):
    """(point ids, weights) inside a picked cell: triangle -> 3 corners, barycentric;
    line piece of a polyline -> its 2 ends, linear. Other cells: ([], [])."""
    from vtkmodules.vtkCommonDataModel import VTK_LINE, VTK_POLY_LINE, VTK_TRIANGLE
    ids = cell.GetPointIds()
    n = ids.GetNumberOfIds()
    t = cell.GetCellType()
    if t == VTK_TRIANGLE and n == 3:
        r, s = float(pcoords[0]), float(pcoords[1])
        return [ids.GetId(0), ids.GetId(1), ids.GetId(2)], [1.0 - r - s, r, s]
    if t in (VTK_POLY_LINE, VTK_LINE) and n >= 2:
        k = min(max(int(sub_id), 0), n - 2)
        u = min(max(float(pcoords[0]), 0.0), 1.0)
        return [ids.GetId(k), ids.GetId(k + 1)], [1.0 - u, u]
    return [], []
