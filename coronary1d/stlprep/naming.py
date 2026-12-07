"""Stage 3b: name the branches.

coord_system="RAS" (default) or "LPS": the mesh is in a patient frame, so anatomical
directions are known and the standard names are assigned.

    RAS: +x patient RIGHT, +y ANTERIOR, +z SUPERIOR       (3D Slicer, NIfTI)
    LPS: +x patient LEFT,  +y POSTERIOR, +z SUPERIOR      (DICOM, ITK)

coord_system="unoriented": arbitrary CAD frame. No anatomical name is guessed; branches
are named by topology (Tree1_Root, Tree1_Main, Tree1_Branch1, ...) and a warning is
recorded. The same happens automatically in RAS/LPS mode when any primary decision
(RCA vs LM, LAD vs LCx) has too small a margin to be trusted, because a confidently
wrong "LAD" is worse than an honest "Tree1_Branch2".

Rules (all directions in the patient frame):
- RCA vs LM: ostium offset from the aortic axis (or from the other ostium) and initial
  course; RCA is the right/anterior one, LM the left/posterior one.
- LM ends at its first MAJOR bifurcation (smaller child >= major_ratio of the larger);
  a minor earlier side branch is LM_b1.
- At that bifurcation LAD is the child coursing most anteriorly/inferiorly, LCx the
  most posterior; a third child between them is the ramus intermedius (RI).
- Along each trunk, the child that continues the trunk maximises
      r_i^3 / sum(r_k^3)  +  0.5 * cos(theta_i)
  i.e. Murray flow share plus alignment with the parent: larger and straighter wins.
  The rest are side branches numbered proximal to distal: D off LAD, OM off LCx, AM
  off RCA. Trunk segments are <T>_prox, <T>_mid[k], <T>_dist.
- PDA: the side branch of the RCA or LCx trunk that arises posterior-inferiorly (toward
  the crux) close to the midline and descends; the trunk that gives it is dominant.
"""
import networkx as nx
import numpy as np

from .topology import deflection_deg, murray_ratio

FRAMES = {
    "RAS": dict(right=(1, 0, 0), anterior=(0, 1, 0), superior=(0, 0, 1)),
    "LPS": dict(right=(-1, 0, 0), anterior=(0, -1, 0), superior=(0, 0, 1)),
}


def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


class Labeler:
    def __init__(self, G, coord_system="RAS", min_margin=0.2, major_ratio=0.5):
        if coord_system not in ("RAS", "LPS", "unoriented"):
            raise ValueError(f"coord_system must be RAS, LPS or unoriented, "
                             f"got {coord_system!r}")
        self.G = G
        self.cs = coord_system
        self.min_margin = min_margin
        self.major_ratio = major_ratio
        self.names = {}
        self.meta = dict(coord_system=coord_system, warnings=[], decisions={},
                         bifurcations=[], dominance=None, labeling="anatomical")
        if coord_system in FRAMES:
            f = FRAMES[coord_system]
            self.right = np.array(f["right"], float)
            self.ant = np.array(f["anterior"], float)
            self.sup = np.array(f["superior"], float)

    # ---------------------------------------------------------------- graph helpers
    def kids(self, edge):
        return [(edge[1], c) for c in self.G.successors(edge[1])]

    def continuation(self, edge, kids):
        """Pick the child continuing the trunk; record the bifurcation evidence."""
        G = self.G
        r3 = np.array([G.edges[k]["r_prox"] ** 3 for k in kids])
        th = np.array([deflection_deg(G, edge, k) for k in kids])
        score = r3 / r3.sum() + 0.5 * np.cos(np.radians(th))
        best = int(np.argmax(score))
        if any(b["node"] == edge[1] for b in self.meta["bifurcations"]):
            return kids[best]
        self.meta["bifurcations"].append(dict(
            node=edge[1], parent_eid=G.edges[edge]["eid"],
            children_eid=[G.edges[k]["eid"] for k in kids],
            r_parent_mm=round(G.edges[edge]["r_dist"], 4),
            r_children_mm=[round(G.edges[k]["r_prox"], 4) for k in kids],
            theta_deg=[round(float(t), 2) for t in th],
            murray_ratio=murray_ratio(G, edge[1]),
            continuation_eid=G.edges[kids[best]]["eid"]))
        return kids[best]

    def chain(self, edge):
        """Edges along the trunk from `edge`, and its side branches (s_mm, edge)."""
        out, sides, s = [edge], [], self.G.edges[edge]["length_mm"]
        while True:
            ks = self.kids(out[-1])
            if not ks:
                return out, sides
            nxt = ks[0] if len(ks) == 1 else self.continuation(out[-1], ks)
            sides += [(s, k) for k in ks if k != nxt]
            out.append(nxt)
            s += self.G.edges[nxt]["length_mm"]

    def calibre(self, edge):
        """Median R_MIS along the trunk that starts at `edge` (robust to focal lesions
        and aneurysms, which dominate any single-point radius)."""
        chain, _ = self.chain(edge)
        return float(np.median(np.concatenate([self.G.edges[e]["r_mis"] for e in chain])))

    def course(self, edge, dist=10.0):
        """Direction from an edge's start to the point `dist` mm down its trunk."""
        G = self.G
        pts, e = [G.edges[edge]["pts"]], edge
        total = G.edges[edge]["length_mm"]
        while total < dist:
            ks = self.kids(e)
            if not ks:
                break
            e = max(ks, key=lambda k: G.edges[k]["r_prox"])
            pts.append(G.edges[e]["pts"][1:])
            total += G.edges[e]["length_mm"]
        p = np.vstack(pts)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        j = min(int(np.searchsorted(s, dist)), len(p) - 1)
        return _unit(p[j] - p[0])

    def xyz(self, n):
        return self.G.nodes[n]["xyz"]

    # ---------------------------------------------------------------- naming
    @staticmethod
    def trunk_names(base, n, primary):
        if n == 1:
            return [base]
        if not primary:
            return [base] + [f"{base}_{k}" for k in range(2, n + 1)]
        mids = ["_mid"] if n == 3 else [f"_mid{k}" for k in range(1, n - 1)]
        return [f"{base}_prox"] + [base + m for m in mids] + [f"{base}_dist"]

    def name_vessel(self, edge, base, side_namer=None, primary=False, trunk=None):
        """Name the trunk starting at `edge` and, recursively, everything hanging off it."""
        chain, sides = self.chain(edge)
        for e, nm in zip(chain, self.trunk_names(base, len(chain), primary)):
            self.names[e] = dict(name=nm, trunk=trunk or base, role="trunk")
        sides.sort(key=lambda t: t[0])
        counter = {}
        for s, e in sides:
            nm = side_namer(e, s, counter) if side_namer else None
            if nm is None:
                counter["_b"] = counter.get("_b", 0) + 1
                nm = f"{base}_b{counter['_b']}"
            self.name_vessel(e, nm, primary=False)
            self.names[e]["role"] = "side"
        return chain, sides

    # ---------------------------------------------------------------- topology-only
    def label_topological(self, roots, reason=None):
        self.names = {}
        self.meta["labeling"] = "topological"
        self.meta["dominance"] = None
        if reason:
            self.meta["warnings"].append(reason)
        self.meta["warnings"].append(
            "names are topological (TreeK_Root/Main/Branch), NOT anatomical")
        roots = sorted(roots, key=lambda e: -self.G.edges[e]["r_prox"])
        for t, root in enumerate(roots, 1):
            T = f"Tree{t}"
            self.names[root] = dict(name=f"{T}_Root", trunk=T, role="root")
            ks = self.kids(root)
            if not ks:
                continue
            main = ks[0] if len(ks) == 1 else self.continuation(root, ks)
            chain, sides = self.chain(main)
            names = ([f"{T}_Main"] if len(chain) == 1
                     else [f"{T}_Main{k}" for k in range(1, len(chain) + 1)])
            for e, nm in zip(chain, names):
                self.names[e] = dict(name=nm, trunk=T, role="trunk")
            sides = [(0.0, k) for k in ks if k != main] + sides
            sides.sort(key=lambda x: x[0])
            for b, (_, e) in enumerate(sides, 1):
                self._topo_branch(e, f"{T}_Branch{b}", T)

    def _topo_branch(self, edge, base, T):
        chain, sides = self.chain(edge)
        for e, nm in zip(chain, self.trunk_names(base, len(chain), False)):
            self.names[e] = dict(name=nm, trunk=T, role="side")
        for b, (_, e) in enumerate(sorted(sides, key=lambda x: x[0]), 1):
            self._topo_branch(e, f"{base}_Branch{b}", T)

    # ---------------------------------------------------------------- anatomical
    def label(self, roots, aorta_axis=None):
        """roots: coronary root edges. aorta_axis: (n,3) aortic centerline or None."""
        if self.cs == "unoriented":
            self.label_topological(roots)
            return self.names, self.meta
        try:
            self._label_anatomical(roots, aorta_axis)
        except _Ambiguous as exc:
            self.label_topological(roots, reason=f"anatomical labels withheld: {exc}")
        return self.names, self.meta

    def _label_anatomical(self, roots, aorta_axis):
        G = self.G
        left = -self.right
        roots = sorted(roots, key=lambda e: -G.edges[e]["r_prox"])
        main, extra = roots[:2], roots[2:]
        origins = {e: self.xyz(e[0]) for e in roots}

        # ---- RCA vs LM
        def side_score(e, ref):
            off = _unit(origins[e] - ref)
            return 0.5 * off @ (self.right + self.ant) / np.sqrt(2) + 0.5 * self.course(e) @ self.right

        if aorta_axis is not None:
            def ref_for(e):
                return aorta_axis[np.argmin(np.linalg.norm(aorta_axis - origins[e], axis=1))]
        elif len(main) == 2:
            mid = 0.5 * (origins[main[0]] + origins[main[1]])
            ref_for = lambda e: mid                       # noqa: E731
        else:
            ref_for = None
        if len(main) == 2:
            sc = [side_score(e, ref_for(e)) for e in main]
            margin = abs(sc[0] - sc[1])
            rca, lm = (main[0], main[1]) if sc[0] > sc[1] else (main[1], main[0])
            self.meta["decisions"]["RCA_vs_LM"] = dict(scores=[round(x, 3) for x in sc],
                                                       margin=round(margin, 3))
            if margin < self.min_margin:
                raise _Ambiguous(f"RCA vs LM margin {margin:.2f} < {self.min_margin}")
        else:
            e = main[0]
            if not any(G.out_degree(v) >= 2 for _, v in nx.dfs_edges(G, e[0])):
                # one unbranched vessel: no anatomy to read, its direction alone is a guess
                raise _Ambiguous("single unbranched vessel: nothing anatomical to identify")
            sc = (side_score(e, ref_for(e)) if ref_for else self.course(e) @ self.right)
            self.meta["decisions"]["single_tree_side"] = dict(score=round(float(sc), 3))
            if abs(sc) < self.min_margin:
                raise _Ambiguous(f"single tree: cannot tell left from right ({sc:.2f})")
            rca, lm = (e, None) if sc > 0 else (None, e)

        # decide every primary trunk first, then the PDA, THEN number side branches,
        # so the PDA never leaves a gap in the AM/OM sequence
        lm_chain, minor, lad, lcx, rest = (self._decide_left(lm) if lm is not None
                                           else (None, [], None, None, []))
        pda = self._find_pda({"RCA": rca, "LCx": lcx}, aorta_axis, origins)

        if rca is not None:
            self.name_vessel(rca, "RCA", self._numbered("AM", pda), primary=True)
        if lm is not None:
            for k, c in enumerate(lm_chain):
                self.names[c] = dict(name="LM" if k == 0 else f"LM_{k + 1}", trunk="LM",
                                     role="trunk")
            for k, m in enumerate(minor, 1):
                self.name_vessel(m, f"LM_b{k}")
                self.names[m]["role"] = "side"
            if lad is not None:
                self.name_vessel(lad, "LAD", self._numbered("D", pda), primary=True)
                self.name_vessel(lcx, "LCx", self._numbered("OM", pda), primary=True)
            for k, r in enumerate(rest):
                self.name_vessel(r, "RI" if k == 0 else f"RI{k + 1}")
                self.names[r]["role"] = "side"

        for t, e in enumerate(extra, 1):
            self.meta["warnings"].append(f"extra coronary tree #{t} (root r="
                                         f"{G.edges[e]['r_prox']:.2f} mm) named topologically")
            self._topo_branch(e, f"ExtraTree{t}", f"ExtraTree{t}")

    def _decide_left(self, lm):
        """LM chain to its first MAJOR bifurcation, then LAD / LCx / RI there."""
        G = self.G
        chain, e, minor = [lm], lm, []
        while True:
            ks = self.kids(e)
            if not ks:
                break
            # MEDIAN calibre of each child's whole trunk, not its proximal radius: on
            # VMR 0069 (Kawasaki) an aneurysm just past the LM bifurcation read the
            # LAD's r_prox as 4.35 mm against 0.96, so the true LAD/LCx split looked
            # "minor" and neither was found
            r = sorted((self.calibre(k) for k in ks), reverse=True)
            if len(ks) >= 2 and r[1] >= self.major_ratio * r[0]:
                break
            nxt = max(ks, key=self.calibre)
            minor += [k for k in ks if k != nxt]
            chain.append(nxt)
            e = nxt
        ks = self.kids(chain[-1])
        if not ks:
            self.meta["warnings"].append("LM has no major bifurcation; LAD/LCx not found")
            return chain, minor, None, None, []
        inf = -self.sup
        lad = max(ks, key=lambda k: self.course(k) @ self.ant + 0.5 * self.course(k) @ inf)
        lcx = min(ks, key=lambda k: self.course(k) @ self.ant)
        if lad == lcx:
            raise _Ambiguous("LAD and LCx resolve to the same branch")
        margin = self.course(lad) @ self.ant - self.course(lcx) @ self.ant
        self.meta["decisions"]["LAD_vs_LCx"] = dict(
            anterior_LAD=round(float(self.course(lad) @ self.ant), 3),
            anterior_LCx=round(float(self.course(lcx) @ self.ant), 3),
            margin=round(float(margin), 3),
            theta_LAD_deg=round(deflection_deg(G, chain[-1], lad), 2),
            theta_LCx_deg=round(deflection_deg(G, chain[-1], lcx), 2))
        if margin < self.min_margin:
            raise _Ambiguous(f"LAD vs LCx anterior margin {margin:.2f} < {self.min_margin}")
        return chain, minor, lad, lcx, [k for k in ks if k not in (lad, lcx)]

    @staticmethod
    def _numbered(prefix, pda=None):
        def namer(e, s, counter):
            if e == pda:
                return "PDA"
            counter[prefix] = counter.get(prefix, 0) + 1
            return f"{prefix}{counter[prefix]}"
        return namer

    def _find_pda(self, roots, aorta_axis, origins):
        """The side branch of the RCA or LCx trunk that arises posterior-inferiorly near
        the midline (the crux) in the distal half of the trunk and descends. Its trunk is
        the dominant one. Returns the edge, or None (dominance 'Undetermined')."""
        G = self.G
        ref = (aorta_axis.mean(0) if aorta_axis is not None
               else np.mean(list(origins.values()), axis=0))
        post, inf = -self.ant, -self.sup
        crux = _unit(post + inf)
        allp = np.vstack([d["pts"] for _, _, d in G.edges(data=True)
                          if d["region"] == "coronary"])
        scale = float(np.linalg.norm(allp - ref, axis=1).max())
        best = None
        for tname, root in roots.items():
            if root is None:
                continue
            chain, sides = self.chain(root)
            total = sum(G.edges[e]["length_mm"] for e in chain)
            for s, e in sides:
                rel = self.xyz(e[0]) - ref
                c = self.course(e)
                if s < 0.5 * total or rel @ post <= 0 or c @ inf < 0.3:
                    continue
                score = (rel @ crux - 0.5 * abs(rel @ self.right)) / scale
                if score > 0.25 and (best is None or score > best[0]):
                    best = (score, tname, e)
        if best is None:
            self.meta["dominance"] = "Undetermined"
            self.meta["warnings"].append("no PDA candidate found; dominance undetermined")
            return None
        score, tname, e = best
        self.meta["dominance"] = "Right-Dominant" if tname == "RCA" else "Left-Dominant"
        self.meta["decisions"]["PDA"] = dict(from_trunk=tname, score=round(float(score), 3),
                                             eid=G.edges[e]["eid"])
        return e


class _Ambiguous(Exception):
    pass


def label_graph(G, coord_system="RAS", aorta_axis=None, **kw):
    """Name every coronary edge of G in place (edge attr 'name', 'trunk', 'role')."""
    roots = [(u, v) for u, v, d in G.edges(data=True)
             if d["region"] == "coronary" and G.nodes[u]["kind"] in ("inlet", "ostium")]
    lab = Labeler(G, coord_system, **kw)
    names, meta = lab.label(roots, aorta_axis)
    for e, d in names.items():
        G.edges[e].update(name=d["name"], trunk=d["trunk"], role=d["role"])
    # aorta and ostial stubs: descriptive, never exported to the solver
    k = 0
    for u, v, d in G.edges(data=True):
        if d["region"] == "aorta":
            k += 1
            d.update(name=f"Aorta_{k}", trunk="Aorta", role="aorta")
    branch_roots = [(u, v) for u, v, d in G.edges(data=True)
                    if d["region"] == "aortic_branch" and G.nodes[u]["kind"] == "ostium"]
    for k, root in enumerate(sorted(branch_roots, key=lambda e: G.edges[e]["eid"]), 1):
        sub = [root] + list(nx.edge_dfs(G, root[1]))
        for j, e in enumerate(sub):
            G.edges[e].update(name=f"AorticBranch{k}" + (f"_{j + 1}" if j else ""),
                              trunk=f"AorticBranch{k}", role="aortic_branch")
        for p in G.predecessors(root[0]):
            G.edges[p, root[0]].update(name=f"Ostium_AorticBranch{k}", trunk="Aorta",
                                       role="ostial_stub")
    for u, v, d in G.edges(data=True):
        if d["region"] == "ostial_stub":
            child = next((G.edges[v, w].get("name") for w in G.successors(v)), "?")
            d.update(name=f"Ostium_{child}", trunk="Aorta", role="ostial_stub")
    missing = [d["eid"] for _, _, d in G.edges(data=True) if "name" not in d]
    if missing:
        raise RuntimeError(f"edges left unnamed: {missing}")
    G.graph["labels"] = meta
    return meta
