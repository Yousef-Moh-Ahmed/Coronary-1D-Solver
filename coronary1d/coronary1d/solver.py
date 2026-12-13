"""Time marching of the 1D system on the whole tree.

  A_t + q_x = 0
  q_t + (alpha q^2/A + beta A^(3/2)/(3 rho))_x = S2,   p = p_ref + beta (sqrt(A) - sqrt(A0))
  S2 = dbeta/rho [A sqrt(A0) - 2/3 A^(3/2)] + beta A dA0/(2 rho sqrt(A0)) - 8 pi nu q/A

Interior: 2nd-order MacCormack (alternating forward/backward), well-balanced for tapered vessels.
Boundaries/junctions: characteristic variables W = u +- 4c extrapolated from the interior,
Newton for (i) n-way bifurcations (mass + total-pressure continuity), (ii) stenosis elements
(viscous + turbulent + inertial pressure drop, Eq. A6), (iii) RCR outlets (implicit), (iv) pressure inlet.
"""
import math
import time
import numpy as np
from .params import MMHG


class UnstableError(RuntimeError):
    pass


def check_end_flux_cells(net, par):
    """Params.end_flux_correction puts the end correction on the first and last INTERIOR
    node of every segment, so each segment needs >= 3 nodes (>= 2 cells)."""
    bad = [(s.vessel, s.idx, s.n + 1) for s in net.segs if s.n < 2]
    if bad:
        raise ValueError(
            f"end_flux_correction needs >= 3 nodes per segment (one interior node); "
            f"{len(bad)} segment(s) have fewer, e.g. {bad[0][0]} seg {bad[0][1]} with "
            f"{bad[0][2]} nodes. Raise Params.min_cells (now {par.min_cells}) to >= 2, "
            f"or turn end_flux_correction off.")


class Solver:
    def __init__(self, net, par, wk, pa_fun, period, p_mean, p_ref=None, verbose=True,
                 keep_all_cycles=False, progress=False, wave_samples=2000):
        self.net, self.par, self.wk, self.pa_fun, self.T = net, par, wk, pa_fun, period
        self.verbose = verbose
        # Output-only options, off by default (the time loop is identical either way):
        #   keep_all_cycles: also return every cycle's inlet/outlet waveforms (decimated
        #     like the native solver: every max(nsteps // wave_samples, 1)-th step) in
        #     res["rec_all"], absolute time; the GUI shows all beats.
        #   progress: print "PROGRESS cycle <c> <max> <fraction>" lines (flushed) ~20x
        #     per cycle, for a live progress bar. Same lines as coronary1d_rs.
        self.keep_all_cycles = keep_all_cycles
        self.progress = progress
        self.wave_samples = wave_samples
        self.p_mean = p_mean
        self.p_ref = p_mean if p_ref is None else p_ref
        self.p_ven = par.p_venous_mmhg * MMHG
        rho = par.rho
        self.rho = rho
        dt0 = par.cfl * np.min(net.dxn / (net.c0 + par.u_margin))
        if not (dt0 > 0) or not np.isfinite(dt0):
            bad = int(np.argmin(net.dxn / (net.c0 + par.u_margin)))
            raise ValueError(
                f"non-positive CFL time step ({dt0:.3e} s). Cell {bad} has dx="
                f"{net.dxn[bad]:.3e} m, c0={net.c0[bad]:.3e} m/s — a segment of "
                f"non-positive length, usually a stenosis positioned outside its vessel.")
        self.nsteps = int(math.ceil(period / dt0)); self.dt = period / self.nsteps
        self.A = net.A0.copy(); self.q = np.zeros(net.n_nodes)
        self.Pc = {s: p_mean for s in wk}
        # coronary outlet state: the two capacitor-node pressures per terminal
        self.cor = (par.outlet_model == 'coronary')
        if self.cor:
            from .waveforms import lv_pressure_fun
            self.p_lv = lv_pressure_fun(par, period)
            self.cP1 = {s: p_mean for s in wk}
            self.cP2 = {s: 0.5 * (p_mean + self.p_ven) for s in wk}
            self.pim_old = {s: wk[s].get("pim_scale", 1.0) * self.p_lv(0.0) for s in wk}
            # case BCs (coronary1d.case_bc): a tabulated Pim(t) per outlet, used as-is
            for s in wk:
                if "pim_fun" in wk[s]:
                    self.pim_old[s] = wk[s]["pim_fun"](0.0)
        self.q_sten = {k: 0.0 for k, j in enumerate(net.junctions) if j["kind"] == "sten"}
        n = net
        self.c1 = n.beta / (3 * rho); self.c2 = n.beta * n.dA0 / (2 * rho * n.sA0)
        self.Kr = 2 * (getattr(par, "friction_zeta", 2.0) + 2) * math.pi * par.mu / rho
        self.r = self.dt / n.dxn
        self.first_idx = np.where(n.is_first)[0]; self.last_idx = np.where(n.is_last)[0]
        self.end_flux = bool(getattr(par, "end_flux_correction", False))
        if self.end_flux:
            check_end_flux_cells(n, par)
            self._face_in = np.zeros(len(n.segs)); self._face_out = np.zeros(len(n.segs))
        # stenosis lumped coefficients per junction
        self.sten = {}
        for k, j in enumerate(n.junctions):
            if j["kind"] == "sten":
                st = j["sten"]; Aref = math.pi * st.r_ref ** 2; Amin = math.pi * st.r_min ** 2
                kt_c = par.kt * (float(par.kt_fun(st)) if par.kt_fun else 1.0)
                self.sten[k] = dict(kv=8 * par.mu * st.Iv / math.pi,
                                    kt=rho * kt_c / (2 * Aref ** 2) * (Aref / Amin - 1) ** 2,
                                    L=rho * st.Ia)

    # ---------- interior ----------
    def _fs(self, A, q):
        n = self.net; sA = np.sqrt(A)
        F2 = q * q / A + self.c1 * A * sA
        S2 = (n.dbeta / self.rho) * (A * n.sA0 - (2.0 / 3.0) * A * sA) + self.c2 * A - self.Kr * q / A
        return F2, S2

    def _interior(self, A, q, fb):
        n, r, dt, I = self.net, self.r, self.dt, self.net.interior
        F2, S2 = self._fs(A, q)
        Ap, qp = A.copy(), q.copy()
        if fb:
            Ap[:-1] = A[:-1] - r[:-1] * (q[1:] - q[:-1])
            qp[:-1] = q[:-1] - r[:-1] * (F2[1:] - F2[:-1]) + dt * S2[:-1]
            Ap[self.last_idx] = A[self.last_idx]; qp[self.last_idx] = q[self.last_idx]
        else:
            Ap[1:] = A[1:] - r[1:] * (q[1:] - q[:-1])
            qp[1:] = q[1:] - r[1:] * (F2[1:] - F2[:-1]) + dt * S2[1:]
            Ap[self.first_idx] = A[self.first_idx]; qp[self.first_idx] = q[self.first_idx]
        if self.end_flux:
            # mass flux the corrector below uses on each segment's first and last face:
            # A_i^{n+1} = A_i - r (F_{i+1/2} - F_{i-1/2}) with F_{i+1/2} = (q_{i+1} + qp_i)/2
            # (fb) or (q_i + qp_{i+1})/2 (bf). Replaced in _boundaries (end_flux_correction).
            f, l = n.first, n.last
            if fb:
                self._face_in = 0.5 * (q[f + 1] + qp[f]); self._face_out = 0.5 * (q[l] + qp[l - 1])
            else:
                self._face_in = 0.5 * (q[f] + qp[f + 1]); self._face_out = 0.5 * (q[l - 1] + qp[l])
        F2p, S2p = self._fs(Ap, qp)
        An, qn = A.copy(), q.copy()
        if fb:
            An[I] = 0.5 * (A[I] + Ap[I] - r[I] * (qp[I] - qp[I - 1]))
            qn[I] = 0.5 * (q[I] + qp[I] - r[I] * (F2p[I] - F2p[I - 1]) + dt * S2p[I])
        else:
            An[I] = 0.5 * (A[I] + Ap[I] - r[I] * (qp[I + 1] - qp[I]))
            qn[I] = 0.5 * (q[I] + qp[I] - r[I] * (F2p[I + 1] - F2p[I]) + dt * S2p[I])
        eps = self.par.smooth
        if eps > 0:     # light 3-point filter on the deviation from rest (damps 2dx modes only)
            dA = An - n.A0
            if self.par.conservative_smooth:
                # Flux form with zero flux on the interfaces touching a pinned segment
                # end, so the filter cannot leak mass. The plain version below is a
                # diffusion over interior nodes while both ends are fixed by the
                # junction/outlet Newton solve, so whatever diffuses into an end node is
                # lost: mean flow then decays along every segment (measured 19% from
                # inlet to outlets on extracted geometry). Telescoping makes the sum over
                # each segment exactly zero.
                for s in n.segs:
                    i0, i1 = s.i0, s.i1
                    if i1 < i0 + 3:
                        continue        # fewer than two interior nodes
                    sl = slice(i0 + 1, i1)
                    fa = eps * np.diff(dA[sl])          # flux between interior nodes
                    fq = eps * np.diff(qn[sl])
                    An[i0 + 1:i1 - 1] += fa
                    An[i0 + 2:i1] -= fa
                    qn[i0 + 1:i1 - 1] += fq
                    qn[i0 + 2:i1] -= fq
            else:
                An[I] += eps * (dA[I + 1] - 2 * dA[I] + dA[I - 1])
                qn[I] += eps * (qn[I + 1] - 2 * qn[I] + qn[I - 1])
        return An, qn

    # ---------- characteristics ----------
    def _chars(self, A, q):
        n, dt = self.net, self.dt
        u = q / A; c = np.sqrt(n.beta * np.sqrt(A) / (2 * self.rho))
        Wf = u + 4 * (c - n.c0); Wb = u - 4 * (c - n.c0)
        e, s = n.last, n.first
        th = np.clip((u[e] + c[e]) * dt / n.dxn[e], 0, 1)
        WfL = Wf[e] + th * (Wf[e - 1] - Wf[e])
        if self.par.char_source:
            Sf = self._wsrc(u, A, c, +1.0)
            WfL = WfL + dt * (Sf[e] + th * (Sf[e - 1] - Sf[e]))
        th = np.clip(-(u[s] - c[s]) * dt / n.dxn[s], 0, 1)
        WbF = Wb[s] + th * (Wb[s + 1] - Wb[s])
        if self.par.char_source:
            Sb = self._wsrc(u, A, c, -1.0)
            WbF = WbF + dt * (Sb[s] + th * (Sb[s + 1] - Sb[s]))
        return WfL.tolist(), WbF.tolist()

    def _wsrc(self, u, A, c, sg):
        """dW/dt along the characteristic u + sg*c, for W = u + sg*4(c - c0) with
        p = beta(sqrt(A) - sqrt(A0)), beta(x), A0(x) and friction -Kr u/A:

          F + beta A0'/(2 rho sqrt(A0)) - (sqrt(A) - sqrt(A0)) beta'/rho
            + sg 4 (u + sg c) [(c - c0) beta'/(2 beta) - c0 A0'/(4 A0)]

        Zero at rest (u = 0, A = A0), so the at-rest balance is kept. Without it W is
        carried to the segment end as if the vessel were uniform and frictionless (see
        Params.char_source)."""
        n, rho = self.net, self.rho
        return (-self.Kr * u / A + n.beta * n.dA0 / (2 * rho * n.sA0)
                - (np.sqrt(A) - n.sA0) * n.dbeta / rho
                + sg * 4 * (u + sg * c) * ((c - n.c0) * n.dbeta / (2 * n.beta)
                                           - n.c0 * n.dA0 / (4 * n.A0)))

    # ---------- boundary solvers ----------
    def _jn_eval(self, X, bet, sA0, c0, W, sg, sten, kin=1.0):
        rho = self.rho; qs = []; Ps = []
        for j in range(len(X)):
            sA = math.sqrt(X[j]); c = math.sqrt(bet[j] * sA / (2 * rho))
            u = W[j] - sg[j] * 4 * (c - c0[j])
            qs.append(X[j] * u); Ps.append(bet[j] * (sA - sA0[j]) + kin * 0.5 * rho * u * u)
        F = [sum(sg[j] * qs[j] for j in range(len(X)))]
        for k in range(1, len(X)):
            dp = 0.0
            if sten is not None:
                q0 = qs[0]
                dp = sten["kv"] * q0 + sten["kt"] * abs(q0) * q0 + sten["L"] * (q0 - sten["qold"]) / self.dt
            F.append(Ps[0] - Ps[k] - dp)
        return F, qs

    def _jn_jac(self, X, bet, sA0, c0, W, sg, sten, kin=1.0):
        """Analytic Jacobian dF/dA of _jn_eval.

        Replaces an (n+1)-call finite-difference Jacobian, which was 88% of the solve
        (measured: _boundaries 90.3 s of a 102.5 s hyperemic tree_44, _jn_eval 3.6M calls
        at 8.1 per Newton solve against ~2 iterations -- i.e. the cost was derivatives,
        not iterations). With c = sqrt(beta/2rho)*A^(1/4):
            dc/dA = c/(4A)      du/dA = -sg*c/A
            dq/dA = u - sg*c    dP/dA = beta/(2*sqrt(A)) - kin*rho*u*sg*c/A
        Verified by tools/diag_jacobian.py against the finite-difference version it
        replaces, on 4000 junction states captured from a real hyperemic solve (n=2 and
        n=3, 1333 of them stenosis junctions): max relative deviation 1.2e-7, which is
        the h=1e-7 difference scheme's own error rather than a disagreement.
        """
        rho = self.rho; n = len(X)
        J = np.zeros((n, n))
        dq = []; dP = []
        for j in range(n):
            A = X[j]; sA = math.sqrt(A)
            c = math.sqrt(bet[j] * sA / (2 * rho))
            u = W[j] - sg[j] * 4 * (c - c0[j])
            dq.append(u - sg[j] * c)
            dP.append(bet[j] / (2 * sA) - kin * rho * u * sg[j] * c / A)
            J[0, j] = sg[j] * dq[j]
        ddp = 0.0
        if sten is not None:
            q0 = X[0] * (W[0] - sg[0] * 4 * (math.sqrt(bet[0] * math.sqrt(X[0])
                                                       / (2 * rho)) - c0[0]))
            ddp = sten["kv"] + 2 * sten["kt"] * abs(q0) + sten["L"] / self.dt
        for k in range(1, n):
            J[k, 0] = dP[0] - ddp * dq[0]
            J[k, k] -= dP[k]
        return J

    def _solve_jn(self, X, bet, sA0, c0, W, sg, sten, kin=1.0):
        n = len(X); X = list(X)
        for it in range(30):
            F, qs = self._jn_eval(X, bet, sA0, c0, W, sg, sten, kin)
            J = self._jn_jac(X, bet, sA0, c0, W, sg, sten, kin)
            dX = np.linalg.solve(J, -np.array(F))
            rel = 0.0
            for j in range(n):
                step = max(min(dX[j], 0.3 * X[j]), -0.3 * X[j])
                X[j] += step
                rel = max(rel, abs(step) / X[j])
            if rel < 1e-9: break
        F, qs = self._jn_eval(X, bet, sA0, c0, W, sg, sten, kin)
        return X, qs

    def _cor_coeffs(self, s, d, tnew):
        """Coronary outlet Ra - Ca - Ram - Cim(Pim) - Rv, backward Euler.

        Eliminating the two capacitor nodes leaves the outlet pressure linear in flow,
        P = a + b*Q, the same form the RCR Newton already consumes.

          (ca+g) P1 - g P2        = Q + ca*P1_old
          -g P1 + (cim+g+gv) P2   = cim*(P2_old + Pim_new - Pim_old) + gv*Pv

        with ca = Ca/dt, cim = Cim/dt, g = 1/Ram, gv = 1/Rv. Cim referenced to Pim is
        what makes systolic myocardial compression impede flow.
        """
        dt = self.dt
        ca, cim = d["Ca"] / dt, d["Cim"] / dt
        g, gv = 1.0 / d["Ram"], 1.0 / d["Rv"]
        if "pim_fun" in d:          # case BCs: tabulated Pim, not pim_scale * p_lv
            pim_new = d["pim_fun"](tnew)
        else:
            pim_new = d.get("pim_scale", 1.0) * self.p_lv(tnew)

        a11, a12 = ca + g, -g
        a21, a22 = -g, cim + g + gv
        det = a11 * a22 - a12 * a21
        rhs1_const = ca * self.cP1[s]
        rhs2 = cim * (self.cP2[s] + pim_new - self.pim_old[s]) + gv * self.p_ven

        # P1 = (a22*(Q + rhs1_const) - a12*rhs2)/det ;  P = P1 + Ra*Q
        b_eff = d["Ra"] + a22 / det
        a_eff = (a22 * rhs1_const - a12 * rhs2) / det
        return a_eff, b_eff, (a11, a12, a21, a22, det, rhs1_const, rhs2, pim_new)

    def _cor_update(self, s, aux, Q):
        a11, a12, a21, a22, det, rhs1_const, rhs2, pim_new = aux
        rhs1 = Q + rhs1_const
        self.cP1[s] = (a22 * rhs1 - a12 * rhs2) / det
        self.cP2[s] = (a11 * rhs2 - a21 * rhs1) / det
        self.pim_old[s] = pim_new

    def _boundaries(self, A, q, An, qn, t, WfL, WbF):
        n, par, rho = self.net, self.par, self.rho
        f_idx, l_idx = n.first, n.last
        # inlets: prescribed aortic pressure
        pa = self.pa_fun(t + self.dt)
        qin_pre = None
        if par.inlet_flow_fun is not None:
            qin_pre = float(par.inlet_flow_fun(t + self.dt))
        for s in n.roots:
            i = f_idx[s]; b, sA0 = n.beta[i], n.sA0[i]
            if qin_pre is not None:
                # FLOW inlet: with u = Q/A and the backward characteristic
                # Wb = u - 4(c - c0), solve f(A) = Q/A - 4(c - c0) - Wb = 0.
                # c = sqrt(beta/2rho) A^(1/4) so dc/dA = c/(4A) and
                # f'(A) = -Q/A^2 - c/A.
                Ax = A[i]
                for _ in range(40):
                    c = math.sqrt(b * math.sqrt(Ax) / (2 * rho))
                    f = qin_pre / Ax - 4 * (c - n.c0[i]) - WbF[s]
                    fp = -qin_pre / (Ax * Ax) - c / Ax
                    d = -f / fp
                    d = max(min(d, 0.3 * Ax), -0.3 * Ax)
                    Ax += d
                    if abs(d) < 1e-12 * Ax:
                        break
                An[i], qn[i] = Ax, qin_pre
                continue
            sA = max(sA0 + (pa - self.p_ref) / b, 0.3 * sA0)
            if par.inlet_pressure == 'total':
                # Solve p_ref + b(sA - sA0) + 0.5*rho*u^2 = pa for sA, with
                # u = WbF + 4(c - c0) and c = sqrt(b/(2rho))*sqrt(sA), so dc/dsA = c/(2 sA)
                # and du/dsA = 2c/sA. Starting from the static solution, which is the
                # answer when the ostial velocity is negligible.
                for _ in range(30):
                    c = math.sqrt(b * sA / (2 * rho))
                    u = WbF[s] + 4 * (c - n.c0[i])
                    f = self.p_ref + b * (sA - sA0) + 0.5 * rho * u * u - pa
                    fp = b + rho * u * (2 * c / sA)
                    d = -f / fp
                    d = max(min(d, 0.3 * sA), -0.3 * sA)
                    sA += d
                    if abs(d) < 1e-12 * sA:
                        break
                sA = max(sA, 0.3 * sA0)
            Anew = sA * sA
            c = math.sqrt(b * sA / (2 * rho)); u = WbF[s] + 4 * (c - n.c0[i])
            An[i], qn[i] = Anew, Anew * u
        # junctions
        for k, j in enumerate(n.junctions):
            ps, cs = j["parent"], j["children"]
            ip = l_idx[ps]; ic = [f_idx[c] for c in cs]
            idx = [ip] + ic
            X0 = [A[i] for i in idx]
            bet = [n.beta[i] for i in idx]; sA0 = [n.sA0[i] for i in idx]; c0 = [n.c0[i] for i in idx]
            W = [WfL[ps]] + [WbF[c] for c in cs]; sg = [1] + [-1] * len(cs)
            sten = None
            if j["kind"] == "sten":
                sten = dict(self.sten[k], qold=self.q_sten[k])
            kin = 1.0 if (sten is not None or par.junction_pressure == 'total') else 0.0
            X, qs = self._solve_jn(X0, bet, sA0, c0, W, sg, sten, kin)
            for m, i in enumerate(idx):
                An[i], qn[i] = X[m], qs[m]
            if sten is not None:
                self.q_sten[k] = qs[0]
        # outlets: implicit RCR
        qout = {}
        for s in n.terminals:
            i = l_idx[s]; d = self.wk[s]
            aux = None
            if self.cor:
                a, bq, aux = self._cor_coeffs(s, d, t + self.dt)
                R1 = d["Ra"]
            else:
                R1, R2, C = d["R1"], d["R2"], d["C"]
                den = 1.0 + self.dt / (C * R2)
                a = (self.Pc[s] + self.dt * self.p_ven / (C * R2)) / den
                bq = self.dt / (C * den) + R1
            b, sA0 = n.beta[i], n.sA0[i]; c00 = n.c0[i]; Wf = WfL[s]; Aold = A[i]; Ax = Aold
            for _ in range(30):
                sA = math.sqrt(Ax); c = math.sqrt(b * sA / (2 * rho)); u = Wf - 4 * (c - c00)
                qq = Ax * u
                f = self.p_ref + b * (sA - sA0) - bq * qq - a
                fp = b / (2 * sA) - bq * (u - c)
                dA = -f / fp
                dA = max(min(dA, 0.3 * Ax), -0.3 * Ax)
                Ax += dA
                if abs(dA) < 1e-12 * Ax: break
            sA = math.sqrt(Ax); c = math.sqrt(b * sA / (2 * rho)); u = Wf - 4 * (c - c00)
            An[i], qn[i] = Ax, Ax * u
            if self.cor:
                self._cor_update(s, aux, Ax * u)
            else:
                self.Pc[s] = a + (bq - R1) * Ax * u
            qout[s] = Ax * u
        if self.end_flux:
            # Params.end_flux_correction: the interior exchanged volume with the end nodes
            # through the face fluxes stored in _interior; replace them by the flow the
            # boundary/junction solves put at the end nodes (old/new step average), so each
            # segment's interior volume changes by exactly dt*(q_in - q_out).
            q_in = 0.5 * (q[f_idx] + qn[f_idx]); q_out = 0.5 * (q[l_idx] + qn[l_idx])
            An[f_idx + 1] += self.r[f_idx + 1] * (q_in - self._face_in)
            An[l_idx - 1] += self.r[l_idx - 1] * (self._face_out - q_out)
        return pa, qout

    # ---------- driver ----------
    def run(self):
        n, par = self.net, self.par
        N = n.n_nodes; t = 0.0; step = 0
        prev = None; converged = False; t0 = time.time()
        ends = np.concatenate([n.first, n.last])
        stride = max(self.nsteps // max(self.wave_samples, 1), 1)
        pstride = max(self.nsteps // 20, 1)
        rall = dict(t=[], pa=[], qin=[], qout=[], pout=[], cycle_start=[]) \
            if self.keep_all_cycles else None
        for cyc in range(par.max_cycles):
            psum = np.zeros(N); qsum = np.zeros(N)
            rec = dict(t=[], pa=[], qin=[], qout=[], pends=[])
            if rall is not None:
                rall["cycle_start"].append(t)
            for k in range(self.nsteps):
                if self.progress and k % pstride == 0:
                    print(f"PROGRESS cycle {cyc + 1} {par.max_cycles} "
                          f"{k / self.nsteps:.3f}", flush=True)
                WfL, WbF = self._chars(self.A, self.q)
                An, qn = self._interior(self.A, self.q, fb=(step % 2 == 0))
                pa, qout = self._boundaries(self.A, self.q, An, qn, t, WfL, WbF)
                self.A, self.q = An, qn; t += self.dt; step += 1
                if not np.all(np.isfinite(An)) or An.min() <= 0:
                    raise UnstableError(f"unstable at t={t:.4f}s (cycle {cyc})")
                p = self.p_ref + n.beta * (np.sqrt(An) - n.sA0)
                psum += p * self.dt; qsum += qn * self.dt
                rec["t"].append(t); rec["pa"].append(pa)
                rec["qin"].append(qn[n.first[n.roots]].copy())
                rec["qout"].append([qout[s] for s in n.terminals])
                rec["pends"].append(p[ends])
                if rall is not None and k % stride == 0:
                    rall["t"].append(t); rall["pa"].append(pa)
                    rall["qin"].append(qn[n.first[n.roots]].copy())
                    rall["qout"].append([qout[s] for s in n.terminals])
                    rall["pout"].append(p[n.last[n.terminals]].copy())
            pm, qm = psum / self.T, qsum / self.T
            qo = np.mean(np.array(rec["qout"]), axis=0)
            if prev is not None:
                err = np.max(np.abs(qo - prev)) / max(np.max(np.abs(qo)), 1e-30)
                if self.verbose: print(f"    cycle {cyc + 1}: outlet-flow change {err:.2e}")
                if err < par.tol and cyc + 1 >= par.min_cycles:
                    converged = True; break
            prev = qo
        rec = {k: np.array(v) for k, v in rec.items()}
        d2 = np.sqrt(np.mean(np.diff(rec["pends"], 2, axis=0) ** 2, axis=0)) / MMHG   # per segment end
        k = int(np.argmax(d2)); ns = len(n.segs)
        noise = dict(max_mmhg=float(d2[k]),
                     vessel=n.segs[k % ns].vessel, end="proximal" if k < ns else "distal")
        out = dict(p_mean=pm, q_mean=qm, rec=rec, noise=noise,
                   cycles=cyc + 1, converged=converged, runtime=time.time() - t0,
                   dt=self.dt, nsteps_per_cycle=self.nsteps)
        if rall is not None:
            out["rec_all"] = {k: np.array(v) for k, v in rall.items()}
        return out
