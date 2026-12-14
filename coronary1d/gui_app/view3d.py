"""The shared centre view: header (title · hint · Reset view · Expand view), a VTK 3D
scene or another page (waveform plots, Phase 5), and a one-line footer.

Mouse: left-drag rotates, wheel zooms, right-drag pans (middle-drag pans too). A left
click without dragging picks the object under the cursor and emits picked(name)."""
import sys

import numpy as np
from PySide6.QtCore import Qt, Signal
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


class _Style(vtkInteractorStyleTrackballCamera):
    """Trackball camera with right-drag = pan, and click detection."""

    def __init__(self, on_click):
        super().__init__()
        self._on_click = on_click
        self._down = None
        self.AddObserver("RightButtonPressEvent", lambda o, e: self.OnMiddleButtonDown())
        self.AddObserver("RightButtonReleaseEvent", lambda o, e: self.OnMiddleButtonUp())
        self.AddObserver("LeftButtonPressEvent", self._ldown)
        self.AddObserver("LeftButtonReleaseEvent", self._lup)

    def _ldown(self, _o, _e):
        self._down = self.GetInteractor().GetEventPosition()
        self.OnLeftButtonDown()

    def _lup(self, _o, _e):
        self.OnLeftButtonUp()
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
        if sys.platform == "darwin":
            # macOS (Qt 6.12, VTK 9.7): with WA_PaintOnScreen every Render() inside
            # paintEvent posts a new paint event -- ~2000 paints/s, the event loop never
            # gets a turn and the window never appears. Measured off: 4 paints in 5 s.
            self.vtk.setAttribute(Qt.WidgetAttribute.WA_PaintOnScreen, False)
        self.ren = vtkRenderer()
        self.vtk.GetRenderWindow().AddRenderer(self.ren)
        self.iren = self.vtk.GetRenderWindow().GetInteractor()
        self.iren.SetInteractorStyle(_Style(self._click))
        self.picker = vtkCellPicker()
        self.picker.SetTolerance(0.006)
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
            self.ren.RemoveActor(self.actors.pop(n)["actor"])
        if self.selected not in self.actors:
            self.selected = None

    def add_polyline(self, name, pts, color, width=4.0, role="tree", opacity=1.0):
        """pts: (N, 3) in mm. One actor per segment, so it can be picked/highlighted."""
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
        return self._add(name, pd, color, width, role, opacity, lines=True)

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
            self.ren.RemoveActor(self.actors.pop(name)["actor"])
        m = vtkPolyDataMapper()
        m.SetInputData(pd)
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
        col = self.theme.color("selection") if sel and self.select_recolors else d["color"]
        from PySide6.QtGui import QColor
        q = QColor(col)
        pr.SetColor(q.redF(), q.greenF(), q.blueF())
        if d["lines"]:
            pr.SetLineWidth(d["width"] * (2.2 if sel else 1.0))

    def reset_camera(self):
        self.ren.ResetCamera()
        self.render()

    def _click(self, x, y):
        name = ""
        if self.picker.Pick(x, y, 0, self.ren):
            a = self.picker.GetActor()
            for n, d in self.actors.items():
                if d["actor"] is a:
                    name = n
                    break
        self.picked.emit(name)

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
