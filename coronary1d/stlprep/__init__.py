"""stlprep -- coronary surface mesh (.stl) -> labelled centerline graph -> solver tree.

Computational geometry only: no voxel skeleton, no neural network.

    mesh.py        clean / validate, open boundary loops, inlet/outlet classification
    centerline.py  Voronoi medial graph, Eikonal minimal paths, branch split + snap
    topology.py    networkx DAG, R_MIS + perpendicular-slice radius, ostial trimming
    naming.py      LM/LAD/LCx/RCA/D/OM/AM/PDA in RAS or LPS; topological if unoriented
    export.py      solver tree JSON, graph summary JSON, ParaView .vtp
    synthetic.py   anatomically oriented test meshes with ground truth

CLI: tools/preprocess_stl.py. Tests: tests/test_stl_pipeline.py.
"""
from .centerline import CenterlineError
from .mesh import MeshValidationError, WatertightMeshError
from .pipeline import Config, Result, run

__all__ = ["run", "Config", "Result", "WatertightMeshError", "MeshValidationError",
           "CenterlineError"]
