"""tools/validate_3d.py on synthetic data with known answers, so the harness itself is
trusted before it judges the solver."""
import math
import os
import sys

import numpy as np
import pytest

from conftest import REPO

sys.path.insert(0, os.path.join(REPO, "tools"))
import validate_3d as V                                    # noqa: E402

vtk = pytest.importorskip("vtk")


def _tube_vtu(path, R, L, umax, scale, h=0.04):
    """Tetrahedral mesh of a cylinder (cm, axis z) with Poiseuille axial velocity
    u = umax*scale*(1 - r^2/R^2) and a linear pressure, as an svFSI snapshot."""
    from vtk.util.numpy_support import numpy_to_vtk
    img = vtk.vtkImageData()
    n = int(2 * R / h) + 3
    img.SetDimensions(n, n, int(L / h) + 1)
    img.SetOrigin(-R - h, -R - h, 0.0)
    img.SetSpacing(h, h, h)
    tet = vtk.vtkDataSetTriangleFilter()
    tet.SetInputData(img)
    tet.Update()
    cyl = vtk.vtkCylinder()
    cyl.SetRadius(R)
    cyl.SetAxis(0, 0, 1)
    clip = vtk.vtkClipDataSet()
    clip.SetInputData(tet.GetOutput())
    clip.SetClipFunction(cyl)
    clip.InsideOutOn()
    clip.Update()
    g = clip.GetOutput()
    from vtk.util.numpy_support import vtk_to_numpy
    P = vtk_to_numpy(g.GetPoints().GetData())
    r2 = (P[:, 0] ** 2 + P[:, 1] ** 2) / R ** 2
    U = np.zeros_like(P)
    U[:, 2] = umax * scale * np.clip(1 - r2, 0, None)
    for name, arr in (("velocity", U), ("pressure", 1333.22 * (100 - 10 * P[:, 2])),
                      ("GlobalNodeID", np.arange(len(P)) + 1)):
        a = numpy_to_vtk(np.ascontiguousarray(arr), deep=True)
        a.SetName(name)
        g.GetPointData().AddArray(a)
    w = vtk.vtkXMLUnstructuredGridWriter()
    w.SetFileName(path)
    w.SetInputData(g)
    w.Write()


def test_volume_sections_integrate_poiseuille(tmp_path):
    """Section flow = pi R^2 umax/2 per phase, area = pi R^2, the repeated last snapshot
    dropped, and a section placed off-centre still integrates the whole lumen."""
    R, L, umax = 0.15, 1.0, 40.0                        # cm, cm, cm/s
    scales = [1.0, 0.5, 0.25, 1.0]                      # last = first, a cycle later
    for k, sc in enumerate(scales):
        _tube_vtu(str(tmp_path / f"all_results_{k:05d}.vtu"), R, L, umax, sc)
    secs = [dict(c=np.array([0.0, 0.0, 5.0]), t=np.array([0, 0, 1.0]), r_mm=1.5),
            dict(c=np.array([0.4, 0.0, 3.0]), t=np.array([0, 0, 1.0]), r_mm=1.5)]
    out = V.volume_sections(str(tmp_path), secs, to_mm=10.0, log=lambda s: None)
    q_ex = math.pi * R ** 2 * umax / 2                  # mL/s at scale 1
    assert out["Q"].shape == (3, 2)
    for s in range(2):
        assert abs(out["area_mm2"][s] / (math.pi * 1.5 ** 2) - 1) < 0.06
        assert np.allclose(out["Q"][:, s] / q_ex, scales[:3], rtol=0.06)
        u_ex = out["Q"][0, s] * 1000 / out["area_mm2"][s]
        assert abs(out["u"][0, s] / u_ex - 1) < 1e-9     # u is Q/A by construction
    assert np.allclose(out["P"][:, 0], 100 - 10 * 0.5, rtol=1e-6)   # pressure at z=0.5 cm


def test_clinical_both_formats(tmp_path):
    a = tmp_path / "A" / "A"
    a.mkdir(parents=True)
    (a / "A_ClinicalData.csv").write_text(
        'name,sex,age,notes,BSA (m^2),HR (bpm),BP (mmHg),CO (L/min)\n'
        'KD1,N/A,N/A,"multi\nline",0.95,78,106/48,3.8\n', encoding="utf-8-sig")
    b = tmp_path / "B" / "B"
    b.mkdir(parents=True)
    (b / "B_ClinicalData.csv").write_text(
        "name,sex,age,BSA (m^2),P sys SP unknown,P sys DP unknown,"
        "Heart Rate (beats/min),Cardiac Output (L/min)\n0173_1001,Male,4,0.76,90,55,105,4.3\n")
    assert V.clinical(str(tmp_path), "A") == dict(hr=78.0, sys=106.0, dia=48.0)
    assert V.clinical(str(tmp_path), "B") == dict(hr=105.0, sys=90.0, dia=55.0)
    assert V.period_of(str(tmp_path), "A", 78.0) == (60 / 78.0, "clinical HR")


def test_wave_error_metrics():
    t = np.linspace(0, 1, 20, endpoint=False)
    y3 = np.sin(2 * np.pi * t)
    e = V.wave_err(y3 + 0.5, y3)                       # pure offset: shape perfect
    assert abs(e["mean_err"] - 0.5) < 1e-12 and e["shape_nrmse"] < 1e-12
    assert abs(e["corr"] - 1) < 1e-12
    e = V.wave_err(np.roll(y3, 10), y3)                # half-cycle shift: anti-correlated
    assert e["corr"] < -0.99


def test_phase_resampling_uses_each_runs_period():
    """A predict run with another period is compared phase by phase, not in seconds."""
    T1 = 0.9
    t1 = np.linspace(0, T1, 400, endpoint=False)
    o = dict(t=t1, T=T1)
    y = V._phase(o, np.sin(2 * np.pi * t1 / T1), 20)
    assert np.allclose(y, np.sin(2 * np.pi * np.arange(20) / 20), atol=1e-3)


def test_sharp_caps_find_curved_caps():
    """FSI-averaged caps are not planar (VMR 0173: flat_caps found 0 of 15). A tube with
    shallow conical caps (10 deg) must still give exactly its two caps, of the right
    size, from the sharp rim -- and none on a plain closed tube's wall."""
    import trimesh
    from stlprep.capping import flat_caps, sharp_rim_caps
    R, H = 1.5, 20.0
    tube = trimesh.creation.cylinder(radius=R, height=H, sections=48)
    v = tube.vertices.copy()
    ctr = np.isclose(np.hypot(v[:, 0], v[:, 1]), 0.0)          # the two fan centres
    v[ctr, 2] += np.sign(v[ctr, 2]) * R * np.tan(np.radians(10))
    m = trimesh.Trimesh(v, tube.faces, process=False)
    assert len(flat_caps(m)) < 2                                # the defect
    caps = sharp_rim_caps(m)
    assert len(caps) == 2
    for c in caps:
        assert abs(c["radius"] / R - 1) < 0.05
        assert abs(abs(c["centroid"][2]) - H / 2) < 0.5
    assert sharp_rim_caps(m, taken=caps) == []
