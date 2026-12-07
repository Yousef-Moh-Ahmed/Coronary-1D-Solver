"""Global discretisation: all vessel segments live in one set of node arrays so the
interior update of the whole tree is a handful of vectorised numpy operations."""
import math
from dataclasses import dataclass
import numpy as np


def lsq_gradient(y, x, win):
    """dy/dx by a local least-squares line fit over +-win/2, not a 2-point difference.

    On an analytic profile this agrees with np.gradient to rounding; its purpose is
    robustness on a *measured* profile, where 2-point differencing amplifies sampling
    noise into a spurious taper gradient (see Params.taper_grad_len).
    """
    y = np.asarray(y, float)
    if win <= 0 or len(y) < 5:
        return np.gradient(y, x)
    h = float(x[1] - x[0])
    k = int(round((win / 2.0) / h))
    k = max(min(k, (len(y) - 1) // 2), 1)
    if k < 2:
        return np.gradient(y, x)
    i = np.arange(-k, k + 1, dtype=float)
    kern = i / ((i ** 2).sum() * h)          # LS slope weights on a uniform grid
    pad = np.pad(y, k, mode="edge")
    # correlation, not convolution: want sum_i y[n+i]*kern[i]
    return np.convolve(pad, kern[::-1], mode="valid")[:len(y)]


@dataclass
class Seg:
    vessel: str
    idx: int          # index within the vessel
    x_off: float      # position of seg start along vessel [m]
    L: float
    r_a: float
    r_b: float
    n: int            # cells
    i0: int           # first global node
    i1: int           # last global node


def _slope(v, par):
    """|d ln r / dx| of the PDE profile at each profile sample (for Params.taper_step).

    A segment where the radius changes by more than taper_step per cell gets finer
    cells, uniformly along the segment. The taper source term beta*A*dA0/dx is only
    accurate when the change per cell is small. At a Kawasaki aneurysm's outflow (VMR
    0069 LAD: r 4.9 -> 1.1 mm in ~10 mm) 2 mm cells let the cycle-mean flow swing
    2.2 -> -0.07 mL/s inside one segment; on a steady steep taper they gave +23-34% flow
    against the analytic value, refined -1.4 to -2.5% (wall distension) with inlet/outlet
    imbalance 0.02% (tests/test_measured_numerics.py).

    Tried first and rejected, both measured on that test: a staircase of flat segments
    joined by lossless junctions (+5-7% flow, imbalance 3-16%), and refining only the
    steep stretch cut out at "mild" points (imbalance 4-12%). Either leaves a segment end
    -- where the characteristic extrapolation ignores the taper term -- right next to
    strong taper. Refining the whole segment keeps segment ends where they always were.
    Cost is nodes, not time step: dt is set by the finest cell anywhere either way.
    """
    xp = np.asarray(v.x_prof, float)
    return xp, np.abs(lsq_gradient(np.log(v.r_prof), xp, par.taper_grad_len))


class Network:
    def __init__(self, vessels, par):
        self.par, self.vessels = par, vessels
        rho = par.rho
        self.segs, self.seg_of_vessel = [], {}
        cuts_info = {}
        i = 0
        for name, v in vessels.items():
            cuts = [0.0] + [s.xs for s in sorted(v.stenoses, key=lambda s: s.xs)] + [v.length]
            cuts_info[name] = sorted(v.stenoses, key=lambda s: s.xs)
            rr = lambda x: float(np.interp(x, v.x_prof, v.r_prof))
            slope = _slope(v, par) if getattr(par, "taper_step", 0.0) > 0 else None
            lst = []
            for k in range(len(cuts) - 1):
                L = cuts[k + 1] - cuts[k]
                # min_cells must not over-resolve a very short segment. Lesion cuts in
                # short vessels produce sub-millimetre segments, and forcing 6 cells into
                # 0.83 mm gives dxn = 0.139 mm -- 14x finer than the 2 mm target -- which
                # sets the CFL time step for the WHOLE tree. On real extracted anatomy
                # that meant ~323,000 steps per cycle against ~23,000 for the synthetic
                # trees. Three cells still covers the MacCormack stencil, and such a
                # segment is over-resolved at three anyway.
                n_target = int(math.ceil(L / par.dx))
                n = max(n_target, min(par.min_cells, max(3, 2 * n_target)))
                if slope is not None:          # change per cell <= taper_step (see _slope)
                    xp, g = slope
                    inside = (xp >= cuts[k]) & (xp <= cuts[k + 1])
                    gmax = float(g[inside].max()) if inside.any() else 0.0
                    n_fine = int(math.ceil(gmax * L / par.taper_step))
                    n = max(n, min(n_fine, 16 * n_target))     # floor: dx / 16
                seg = Seg(name, k, cuts[k], L, rr(cuts[k]), rr(cuts[k + 1]), n, i, i + n)
                i += n + 1
                lst.append(len(self.segs)); self.segs.append(seg)
            self.seg_of_vessel[name] = lst
        N = self.n_nodes = i
        self.x = np.zeros(N); self.dxn = np.zeros(N); self.A0 = np.zeros(N)
        self.beta = np.zeros(N); self.dbeta = np.zeros(N); self.dA0 = np.zeros(N)
        k1, k2, k3 = par.k1, par.k2, par.k3
        for s in self.segs:
            sl = slice(s.i0, s.i1 + 1)
            sx = np.linspace(0, s.L, s.n + 1)
            vv = vessels[s.vessel]
            xv = s.x_off + sx
            r = np.interp(xv, vv.x_prof, vv.r_prof)
            rp = np.interp(xv, vv.x_prof,
                           lsq_gradient(vv.r_prof, vv.x_prof, par.taper_grad_len))
            g = k1 * np.exp(k2 * r) + k3
            gp = k1 * k2 * np.exp(k2 * r)
            self.x[sl] = s.x_off + sx
            self.dxn[sl] = s.L / s.n
            self.A0[sl] = np.pi * r ** 2
            self.dA0[sl] = 2 * np.pi * r * rp
            self.beta[sl] = (4.0 / 3.0) * g / (math.sqrt(np.pi) * r)
            self.dbeta[sl] = (4.0 / (3.0 * math.sqrt(np.pi))) * (gp * r - g) / r ** 2 * rp
        self.sA0 = np.sqrt(self.A0)
        self.c0 = np.sqrt(self.beta * self.sA0 / (2 * rho))
        self.first = np.array([s.i0 for s in self.segs]); self.last = np.array([s.i1 for s in self.segs])
        self.is_first = np.zeros(N, bool); self.is_first[self.first] = True
        self.is_last = np.zeros(N, bool); self.is_last[self.last] = True
        self.interior = np.where(~(self.is_first | self.is_last))[0]
        # ---- connectivity ----
        self.roots = [self.seg_of_vessel[n][0] for n, v in vessels.items() if v.parent is None]
        self.terminals = [self.seg_of_vessel[n][-1] for n, v in vessels.items() if not v.children]
        self.junctions = []     # dict(kind, parent=seg, children=[segs], sten=Stenosis)
        for n, v in vessels.items():
            sl = self.seg_of_vessel[n]
            for k, st in enumerate(cuts_info[n]):
                self.junctions.append(dict(kind="sten", parent=sl[k], children=[sl[k + 1]], sten=st))
            if v.children:
                self.junctions.append(dict(kind="bif", parent=sl[-1],
                                           children=[self.seg_of_vessel[c][0] for c in v.children], sten=None))
        self.seg_name = [f"{s.vessel}" for s in self.segs]
