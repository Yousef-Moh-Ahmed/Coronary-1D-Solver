"""Stage 4: labelled DAG -> solver tree JSON, human-readable graph summary, ParaView .vtp.

The solver format (coronary1d.geometry.load_tree / validate_tree) is a flat vessel list
linked by `parent` name. Junction connectivity and boundary conditions follow from it:
a vessel with no parent receives aortic pressure at its inlet, a vessel with no children
gets an outlet Windkessel, and every parent/children set is solved as one junction with
mass and pressure continuity. Aorta and ostial stubs are NOT exported: the coronary
roots start at the ostia, which is where the solver applies aortic pressure.
"""
import datetime
import json
import os

import networkx as nx
import numpy as np


def coronary_edges(G):
    """Coronary edges, parents before children."""
    order = list(nx.topological_sort(nx.line_graph(G)))
    return [e for e in order if G.edges[e]["region"] == "coronary"]


def parent_edge(G, e):
    ps = [(p, e[0]) for p in G.predecessors(e[0])
          if G.edges[p, e[0]]["region"] == "coronary"]
    return ps[0] if ps else None


def to_solver_tree(G, provenance):
    vessels = []
    for e in coronary_edges(G):
        d = G.edges[e]
        pe = parent_edge(G, e)
        r = np.asarray(d["r_solver"])
        ref = np.asarray(d["r_ref"])
        measured = np.isfinite(d["r_slice"])
        vessels.append({
            "name": d["name"],
            "parent": G.edges[pe]["name"] if pe else None,
            "length_cm": float(d["length_mm"] / 10.0),
            "radius_profile_cm": (r / 10.0).tolist(),
            "reference_radius_profile_cm": (ref / 10.0).tolist(),
            # "_" keys are ignored by load_tree; kept for inspection and 3D comparison
            "_centerline_mm": np.round(d["pts"], 5).tolist(),
            "_r_mis_cm": (np.asarray(d["r_mis"]) / 10.0).tolist(),
            "_measured_fraction": round(float(measured.mean()), 4),
            "_radius_source": d["radius_source"],
            "_segment_id": int(d["eid"]),
            "_proximal_node": e[0],
            "_distal_node": e[1],
            "_trunk": d["trunk"],
            "_role": d["role"],
            "_max_dr": float(np.max(1.0 - r / np.maximum(ref, 1e-9))),
        })
    labels = G.graph.get("labels", {})
    tree = {**provenance,
            "_generated": datetime.datetime.now().isoformat(timespec="seconds"),
            "_pipeline": "stlprep (Voronoi medial axis + Eikonal minimal paths)",
            "_labels": {k: labels.get(k) for k in ("coord_system", "labeling",
                                                   "dominance", "warnings")},
            "vessels": vessels}
    from coronary1d.geometry import validate_tree
    validate_tree(vessels, source="stlprep export")
    return tree


def summary(G, loops, mesh_report, provenance):
    def r(x, k=4):
        return np.round(np.asarray(x, float), k).tolist()

    nodes = [dict(id=n, kind=d["kind"], xyz_mm=r(d["xyz"]), loop=d["loop"],
                  in_edges=[G.edges[p, n]["eid"] for p in G.predecessors(n)],
                  out_edges=[G.edges[n, c]["eid"] for c in G.successors(n)])
             for n, d in G.nodes(data=True)]
    edges = []
    for u, v, d in sorted(G.edges(data=True), key=lambda t: t[2]["eid"]):
        edges.append(dict(
            id=d["eid"], name=d["name"], trunk=d["trunk"], role=d["role"],
            region=d["region"], from_node=u, to_node=v, length_mm=round(d["length_mm"], 4),
            r_prox_mm=round(d["r_prox"], 4), r_dist_mm=round(d["r_dist"], 4),
            v_prox=r(d["v_prox"]), v_dist=r(d["v_dist"]),
            radius_source=d.get("radius_source"),
            min_r_solver_mm=round(float(np.min(d["r_solver"])), 4),
            min_r_mis_mm=round(float(np.min(d["r_mis"])), 4),
            s_mm=r(d["s"], 3), r_mis_mm=r(d["r_mis"]), r_solver_mm=r(d["r_solver"]),
            r_slice_mm=[None if not np.isfinite(x) else round(float(x), 4)
                        for x in d["r_slice"]]))
    rep = {k: v for k, v in vars(mesh_report).items()}
    return {**provenance, "mesh": rep, "loops": [L.to_dict() for L in loops],
            "labels": G.graph.get("labels", {}), "nodes": nodes, "edges": edges}


def write_vtp(G, path):
    """Centerlines as polylines sharing one point per junction node.

    Point data: Radius (solver radius, mm), MaximumInscribedSphereRadius, SliceRadius
    (NaN where unmeasured), ReferenceRadius, Abscissa. Cell data: SegmentId, Name, Trunk,
    Region. In ParaView colour by Name (or SegmentId) to check the labels.
    """
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk

    pts_l, arrays = [], {k: [] for k in ("Radius", "MaximumInscribedSphereRadius",
                                         "SliceRadius", "ReferenceRadius", "Abscissa")}
    node_pid, lines, cells = {}, vtk.vtkCellArray(), []

    def add_point(p, vals):
        pts_l.append(p)
        for k, x in vals.items():
            arrays[k].append(x)
        return len(pts_l) - 1

    for u, v, d in sorted(G.edges(data=True), key=lambda t: t[2]["eid"]):
        n = len(d["pts"])
        ids = []
        for i in range(n):
            vals = dict(Radius=d["r_solver"][i], MaximumInscribedSphereRadius=d["r_mis"][i],
                        SliceRadius=d["r_slice"][i], ReferenceRadius=d["r_ref"][i],
                        Abscissa=d["s"][i])
            node = u if i == 0 else v if i == n - 1 else None
            if node is not None:
                if node not in node_pid:
                    node_pid[node] = add_point(d["pts"][i], vals)
                ids.append(node_pid[node])
            else:
                ids.append(add_point(d["pts"][i], vals))
        line = vtk.vtkPolyLine()
        line.GetPointIds().SetNumberOfIds(len(ids))
        for k, pid in enumerate(ids):
            line.GetPointIds().SetId(k, pid)
        lines.InsertNextCell(line)
        cells.append(d)

    poly = vtk.vtkPolyData()
    vp = vtk.vtkPoints()
    vp.SetData(numpy_to_vtk(np.asarray(pts_l, float), deep=True))
    poly.SetPoints(vp)
    poly.SetLines(lines)
    for k, x in arrays.items():
        a = numpy_to_vtk(np.asarray(x, float), deep=True)
        a.SetName(k)
        poly.GetPointData().AddArray(a)
    poly.GetPointData().SetActiveScalars("Radius")
    seg = numpy_to_vtk(np.array([c["eid"] for c in cells], np.int32), deep=True)
    seg.SetName("SegmentId")
    poly.GetCellData().AddArray(seg)
    for key, label in (("name", "Name"), ("trunk", "Trunk"), ("region", "Region")):
        sa = vtk.vtkStringArray()
        sa.SetName(label)
        for c in cells:
            sa.InsertNextValue(str(c[key]))
        poly.GetCellData().AddArray(sa)
    w = vtk.vtkXMLPolyDataWriter()
    w.SetFileName(path)
    w.SetInputData(poly)
    w.SetDataModeToAscii()
    if not w.Write():
        raise IOError(f"vtk failed to write {path}")


def write_all(G, loops, mesh_report, provenance, out_dir, stem):
    os.makedirs(out_dir, exist_ok=True)
    paths = dict(tree=os.path.join(out_dir, f"{stem}.json"),
                 summary=os.path.join(out_dir, f"{stem}_graph.json"),
                 vtp=os.path.join(out_dir, f"{stem}_centerlines.vtp"))
    with open(paths["tree"], "w") as f:
        json.dump(to_solver_tree(G, provenance), f, indent=1)
    with open(paths["summary"], "w") as f:
        json.dump(summary(G, loops, mesh_report, provenance), f, indent=1)
    write_vtp(G, paths["vtp"])
    return paths
