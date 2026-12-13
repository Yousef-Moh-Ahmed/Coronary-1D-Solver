//! Native time-marching core for the 1D coronary solver.
//!
//! Replaces `coronary1d.solver.Solver.run()` ONLY. Geometry parsing, stenosis detection,
//! network construction, Windkessel calibration and FFR summarisation stay in Python:
//! they run once per case and cost milliseconds, while the time loop measured 85% of a
//! 13.5 minute solve in scalar Python (per-timestep Newton on 2x2/3x3 systems, ~1.4M
//! calls). That is what a compiled language fixes; the rest would gain nothing.
//!
//! Deliberately a standalone executable, not a Python extension: solve_extracted.py is
//! already invoked as a subprocess, so a binary reading JSON and writing JSON drops into
//! the same slot with no PyO3/pybind11, no Python ABI, no build-system coupling.
//!
//!     coronary_solve <input.json> <output.json>
//!
//! Ported line-for-line from solver.py, including the details that matter: alternating
//! forward/backward MacCormack sweeps, the 3-point filter applied to the deviation from
//! rest (staged so the RHS uses pre-update values, as numpy fancy indexing does), the
//! CFL-limited characteristic extrapolation weight, and the analytic junction Jacobian.

use serde::{Deserialize, Serialize};
use std::time::Instant;

const MMHG: f64 = 133.322;
const MAXJ: usize = 8;

fn default_wave_samples() -> usize {
    2000
}

#[derive(Deserialize)]
struct Junction {
    kind: String,
    parent: usize,
    children: Vec<usize>,
    kv: f64,
    kt: f64,
    l: f64,
}

#[derive(Deserialize)]
struct Wk {
    // RCR
    r1: f64,
    r2: f64,
    c: f64,
    // coronary RCRCR (ignored unless Input::coronary): Ra - Ca - Ram - Cim(Pim) - Rv
    #[serde(default)]
    ra: f64,
    #[serde(default)]
    ram: f64,
    #[serde(default)]
    rv: f64,
    #[serde(default)]
    ca: f64,
    #[serde(default)]
    cim: f64,
    #[serde(default = "one")]
    pim_scale: f64,
    /// Case BCs (coronary1d.case_bc): index into Input::pim_curves. When set, Pim is that
    /// tabulated curve used as-is (pim_scale and plv_step are not used for this outlet).
    #[serde(default)]
    pim_curve: Option<usize>,
}

fn one() -> f64 {
    1.0
}

#[derive(Deserialize)]
struct Input {
    n_nodes: usize,
    a0: Vec<f64>,
    beta: Vec<f64>,
    sa0: Vec<f64>,
    c0: Vec<f64>,
    dxn: Vec<f64>,
    da0: Vec<f64>,
    dbeta: Vec<f64>,
    first: Vec<usize>,
    last: Vec<usize>,
    interior: Vec<usize>,
    roots: Vec<usize>,
    terminals: Vec<usize>,
    junctions: Vec<Junction>,
    wk: Vec<Wk>,
    /// Aortic pressure for each step within a cycle: pa_step[k] = pa_fun((k+1)*dt).
    /// Sampled rather than interpolated because nsteps*dt == period exactly, so the
    /// Python solver's pa_fun(t+dt) lands on these points with no interpolation error.
    pa_step: Vec<f64>,
    rho: f64,
    kr: f64,
    smooth: f64,
    p_ref: f64,
    p_ven: f64,
    period: f64,
    dt: f64,
    nsteps: usize,
    min_cycles: usize,
    max_cycles: usize,
    tol: f64,
    kin_bif: f64,
    /// How many points of the last cycle to return per waveform. 118k steps x 9 outlets
    /// would make the result JSON far larger than the solve; a couple of thousand points
    /// resolves everything a plot can show.
    #[serde(default = "default_wave_samples")]
    wave_samples: usize,
    /// Nodes whose pressure, flow and area are recorded over the last cycle (same
    /// decimation as the other waveforms). For comparing waveforms ALONG vessels against
    /// a 3D result, not just at the outlets. Empty => nothing extra recorded.
    #[serde(default)]
    probe_nodes: Vec<usize>,
    /// Output only (time loop unchanged): also return EVERY cycle's inlet/outlet
    /// waveforms, same decimation, absolute time (wave_all_*). Mirrors
    /// Solver(keep_all_cycles=True). Off => output JSON unchanged.
    #[serde(default)]
    wave_all_cycles: bool,
    /// Output only: print "PROGRESS cycle <c> <max> <fraction>" ~20x per cycle (stdout
    /// is line-buffered), for a live progress bar. Mirrors Solver(progress=True).
    #[serde(default)]
    progress: bool,
    /// Add the source terms (friction, taper, stiffness gradient) integrated along the
    /// outgoing characteristic feeding each segment end. Mirrors Solver._wsrc.
    #[serde(default)]
    char_source: bool,
    /// Apply the 3-point filter in flux form with zero flux at the pinned segment ends,
    /// so it cannot leak mass. See `interior()`.
    #[serde(default)]
    conservative_smooth: bool,
    /// Make the segment-end half-cells obey continuity (Params.end_flux_correction):
    /// after the boundary solves, the first/last interior node of every segment gets
    /// r*(step-averaged end-node flow - stored end face flux). Mirrors Solver._boundaries.
    #[serde(default)]
    end_flux_correction: bool,
    /// Use the coronary RCRCR outlet instead of RCR. The extra capacitor Cim sits at
    /// time-varying intramyocardial pressure -- the squeeze of the myocardium on the
    /// vessels inside it -- which is what makes coronary flow diastolic rather than
    /// systolic. Comparing waveforms against a 3D run that used this model while using
    /// plain RCR here would disagree precisely in the feature being compared.
    #[serde(default)]
    coronary: bool,
    /// Left-ventricular pressure per step within a cycle: plv_step[k] = p_lv((k+1)*dt).
    /// Each terminal scales it by its own pim_scale (≈1 left-sided, ≈0.30 right-sided).
    #[serde(default)]
    plv_step: Vec<f64>,
    /// Case BCs: tabulated Pim curves per step within a cycle,
    /// pim_curves[c][k] = Pim_c((k+1)*dt), and pim_curve0[c] = Pim_c(0) (seeds pim_old,
    /// as the Python solver does). Empty unless some Wk::pim_curve is set.
    #[serde(default)]
    pim_curves: Vec<Vec<f64>>,
    #[serde(default)]
    pim_curve0: Vec<f64>,
    /// Prescribed inlet FLOW per step (m^3/s), one value per root per step, laid out
    /// [step][root]. Empty => pressure inlet. SimVascular drives these models with a
    /// measured inflow waveform, so matching one of its results means matching the
    /// boundary-condition TYPE, not just its numbers.
    #[serde(default)]
    qin_step: Vec<Vec<f64>>,
    /// true => the inlet imposes p + 0.5*rho*u^2 = pa instead of p = pa. With
    /// kin_bif = 1 the junctions conserve total pressure, so pinning STATIC pressure at
    /// the ostium leaves kinetic head as free energy and any net deceleration downstream
    /// reads FFR above 1 (measured 1.0899 on an extracted tree whose ostial stub is
    /// narrower than its own children).
    inlet_total: bool,
}

#[derive(Serialize)]
struct Output {
    p_mean: Vec<f64>,
    q_mean: Vec<f64>,
    pa_mean: f64,
    cycles: usize,
    converged: bool,
    runtime: f64,
    dt: f64,
    nsteps_per_cycle: usize,
    noise_max_mmhg: f64,
    noise_index: usize,
    /// Last cycle's waveforms, decimated to `wave_samples` points. Cycle means are what
    /// FFR is defined on, but the waveforms are what show WHY -- diastolic dominance,
    /// outlet compliance, ringing -- so they are worth carrying back.
    wave_t: Vec<f64>,
    wave_pa: Vec<f64>,
    wave_qin: Vec<Vec<f64>>,
    wave_qout: Vec<Vec<f64>>,
    wave_pout: Vec<Vec<f64>>,
    /// [probe][sample]: pressure (Pa), flow (m^3/s), area (m^2) at `probe_nodes`.
    probe_p: Vec<Vec<f64>>,
    probe_q: Vec<Vec<f64>>,
    probe_a: Vec<Vec<f64>>,
    /// wave_all_cycles only (absent otherwise): every cycle, absolute time;
    /// qin/qout/pout laid out [channel][sample]; cycle start times.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    wave_all_t: Vec<f64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    wave_all_pa: Vec<f64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    wave_all_qin: Vec<Vec<f64>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    wave_all_qout: Vec<Vec<f64>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    wave_all_pout: Vec<Vec<f64>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    wave_all_cycle_start: Vec<f64>,
}

struct Solver {
    inp: Input,
    a: Vec<f64>,
    q: Vec<f64>,
    c1: Vec<f64>,
    c2: Vec<f64>,
    r: Vec<f64>,
    pc: Vec<f64>,
    // coronary outlet state: the two capacitor-node pressures, and last step's Pim
    cp1: Vec<f64>,
    cp2: Vec<f64>,
    pim_old: Vec<f64>,
    q_sten: Vec<f64>,
    f2: Vec<f64>,
    s2: Vec<f64>,
    ap: Vec<f64>,
    qp: Vec<f64>,
    f2p: Vec<f64>,
    s2p: Vec<f64>,
    an: Vec<f64>,
    qn: Vec<f64>,
    wfl: Vec<f64>,
    wbf: Vec<f64>,
    da: Vec<f64>,
    dsm: Vec<f64>,
    // end_flux_correction: mass flux on each segment's first / last face this step
    face_in: Vec<f64>,
    face_out: Vec<f64>,
}

impl Solver {
    fn new(inp: Input) -> Self {
        let n = inp.n_nodes;
        let rho = inp.rho;
        let c1: Vec<f64> = inp.beta.iter().map(|b| b / (3.0 * rho)).collect();
        let c2: Vec<f64> = (0..n)
            .map(|i| inp.beta[i] * inp.da0[i] / (2.0 * rho * inp.sa0[i]))
            .collect();
        let r: Vec<f64> = inp.dxn.iter().map(|d| inp.dt / d).collect();
        let a = inp.a0.clone();
        let nterm = inp.terminals.len();
        let njunc = inp.junctions.len();
        let nseg = inp.first.len();
        let p_ref = inp.p_ref;
        // Python seeds cP1 at p_mean, cP2 midway to venous, and pim_old at p_lv(0).
        let plv0 = inp.plv_step.last().copied().unwrap_or(0.0); // p_lv(period) == p_lv(0)
        let cp1 = vec![p_ref; nterm];
        let cp2 = vec![0.5 * (p_ref + inp.p_ven); nterm];
        let pim_old: Vec<f64> = (0..nterm)
            .map(|i| match inp.wk[i].pim_curve {
                Some(c) => inp.pim_curve0[c],
                None => inp.wk[i].pim_scale * plv0,
            })
            .collect();
        Solver {
            a,
            q: vec![0.0; n],
            c1,
            c2,
            r,
            pc: vec![p_ref; nterm],
            cp1,
            cp2,
            pim_old,
            q_sten: vec![0.0; njunc],
            f2: vec![0.0; n],
            s2: vec![0.0; n],
            ap: vec![0.0; n],
            qp: vec![0.0; n],
            f2p: vec![0.0; n],
            s2p: vec![0.0; n],
            an: vec![0.0; n],
            qn: vec![0.0; n],
            wfl: vec![0.0; nseg],
            wbf: vec![0.0; nseg],
            da: vec![0.0; n],
            dsm: vec![0.0; n],
            face_in: vec![0.0; nseg],
            face_out: vec![0.0; nseg],
            inp,
        }
    }

    #[inline]
    fn pa(&self, step: usize) -> f64 {
        self.inp.pa_step[step % self.inp.nsteps]
    }

    #[inline]
    fn fs(&self, a: &[f64], q: &[f64], f2: &mut [f64], s2: &mut [f64]) {
        let p = &self.inp;
        for i in 0..p.n_nodes {
            let ai = a[i];
            let sa = ai.sqrt();
            f2[i] = q[i] * q[i] / ai + self.c1[i] * ai * sa;
            s2[i] = (p.dbeta[i] / p.rho) * (ai * p.sa0[i] - (2.0 / 3.0) * ai * sa)
                + self.c2[i] * ai
                - p.kr * q[i] / ai;
        }
    }

    fn interior(&mut self, fb: bool) {
        let n = self.inp.n_nodes;
        let dt = self.inp.dt;
        let mut f2 = std::mem::take(&mut self.f2);
        let mut s2 = std::mem::take(&mut self.s2);
        let mut ap = std::mem::take(&mut self.ap);
        let mut qp = std::mem::take(&mut self.qp);
        let mut f2p = std::mem::take(&mut self.f2p);
        let mut s2p = std::mem::take(&mut self.s2p);
        let mut an = std::mem::take(&mut self.an);
        let mut qn = std::mem::take(&mut self.qn);

        self.fs(&self.a, &self.q, &mut f2, &mut s2);
        ap.copy_from_slice(&self.a);
        qp.copy_from_slice(&self.q);
        if fb {
            for i in 0..n - 1 {
                ap[i] = self.a[i] - self.r[i] * (self.q[i + 1] - self.q[i]);
                qp[i] = self.q[i] - self.r[i] * (f2[i + 1] - f2[i]) + dt * s2[i];
            }
            for &i in &self.inp.last {
                ap[i] = self.a[i];
                qp[i] = self.q[i];
            }
        } else {
            for i in 1..n {
                ap[i] = self.a[i] - self.r[i] * (self.q[i] - self.q[i - 1]);
                qp[i] = self.q[i] - self.r[i] * (f2[i] - f2[i - 1]) + dt * s2[i];
            }
            for &i in &self.inp.first {
                ap[i] = self.a[i];
                qp[i] = self.q[i];
            }
        }
        if self.inp.end_flux_correction {
            // face fluxes the corrector uses on each segment's first and last face
            // (see Solver._interior): F_{i+1/2} = (q_{i+1} + qp_i)/2 (fb), (q_i + qp_{i+1})/2 (bf)
            for s in 0..self.inp.first.len() {
                let (f, l) = (self.inp.first[s], self.inp.last[s]);
                if fb {
                    self.face_in[s] = 0.5 * (self.q[f + 1] + qp[f]);
                    self.face_out[s] = 0.5 * (self.q[l] + qp[l - 1]);
                } else {
                    self.face_in[s] = 0.5 * (self.q[f] + qp[f + 1]);
                    self.face_out[s] = 0.5 * (self.q[l - 1] + qp[l]);
                }
            }
        }
        self.fs(&ap, &qp, &mut f2p, &mut s2p);
        an.copy_from_slice(&self.a);
        qn.copy_from_slice(&self.q);
        if fb {
            for &i in &self.inp.interior {
                an[i] = 0.5 * (self.a[i] + ap[i] - self.r[i] * (qp[i] - qp[i - 1]));
                qn[i] =
                    0.5 * (self.q[i] + qp[i] - self.r[i] * (f2p[i] - f2p[i - 1]) + dt * s2p[i]);
            }
        } else {
            for &i in &self.inp.interior {
                an[i] = 0.5 * (self.a[i] + ap[i] - self.r[i] * (qp[i + 1] - qp[i]));
                qn[i] =
                    0.5 * (self.q[i] + qp[i] - self.r[i] * (f2p[i + 1] - f2p[i]) + dt * s2p[i]);
            }
        }
        let eps = self.inp.smooth;
        if eps > 0.0 {
            if self.inp.conservative_smooth {
                // CONSERVATIVE form. The plain filter is a diffusion applied to interior
                // nodes while each segment's two ends are pinned by the junction/outlet
                // Newton solve, so the diffusive flux that crosses into an end node is
                // simply lost: cycle-mean flow then decays along every segment and the
                // tree loses up to 19% of its mass between inlet and outlets.
                //
                // Writing it as fluxes, phi[i+1/2] = eps*(x[i+1] - x[i]), and setting
                // phi = 0 on the two interfaces that touch a pinned end, makes the sum
                // over each segment telescope to zero. Same damping in the interior,
                // no leak.
                let mut da = std::mem::take(&mut self.da);
                for i in 0..n {
                    da[i] = an[i] - self.inp.a0[i];
                }
                for s in 0..self.inp.first.len() {
                    let (i0, i1) = (self.inp.first[s], self.inp.last[s]);
                    if i1 < i0 + 3 {
                        continue; // fewer than two interior nodes: nothing to exchange
                    }
                    for i in (i0 + 1)..i1 {
                        let fl = if i > i0 + 1 { eps * (da[i] - da[i - 1]) } else { 0.0 };
                        let fr = if i < i1 - 1 { eps * (da[i + 1] - da[i]) } else { 0.0 };
                        an[i] += fr - fl;
                    }
                    for i in (i0 + 1)..i1 {
                        let fl = if i > i0 + 1 { eps * (qn[i] - qn[i - 1]) } else { 0.0 };
                        let fr = if i < i1 - 1 { eps * (qn[i + 1] - qn[i]) } else { 0.0 };
                        self.dsm[i] = fr - fl;
                    }
                    for i in (i0 + 1)..i1 {
                        qn[i] += self.dsm[i];
                    }
                }
                self.da = da;
            } else {
                // Original: numpy evaluates the RHS from the PRE-update arrays for all
                // interior nodes at once (fancy indexing copies), so stage the increments.
                let mut da = std::mem::take(&mut self.da);
                let mut dsm = std::mem::take(&mut self.dsm);
                for i in 0..n {
                    da[i] = an[i] - self.inp.a0[i];
                }
                for (k, &i) in self.inp.interior.iter().enumerate() {
                    dsm[k] = eps * (da[i + 1] - 2.0 * da[i] + da[i - 1]);
                }
                for (k, &i) in self.inp.interior.iter().enumerate() {
                    an[i] += dsm[k];
                }
                for (k, &i) in self.inp.interior.iter().enumerate() {
                    dsm[k] = eps * (qn[i + 1] - 2.0 * qn[i] + qn[i - 1]);
                }
                for (k, &i) in self.inp.interior.iter().enumerate() {
                    qn[i] += dsm[k];
                }
                self.da = da;
                self.dsm = dsm;
            }
        }
        self.f2 = f2;
        self.s2 = s2;
        self.ap = ap;
        self.qp = qp;
        self.f2p = f2p;
        self.s2p = s2p;
        self.an = an;
        self.qn = qn;
    }

    fn chars(&mut self) {
        let p = &self.inp;
        let dt = p.dt;
        for s in 0..p.first.len() {
            let e = p.last[s];
            let ue = self.q[e] / self.a[e];
            let ce = (p.beta[e] * self.a[e].sqrt() / (2.0 * p.rho)).sqrt();
            let wfe = ue + 4.0 * (ce - p.c0[e]);
            let em = e - 1;
            let um = self.q[em] / self.a[em];
            let cm = (p.beta[em] * self.a[em].sqrt() / (2.0 * p.rho)).sqrt();
            let wfm = um + 4.0 * (cm - p.c0[em]);
            let th = ((ue + ce) * dt / p.dxn[e]).clamp(0.0, 1.0);
            self.wfl[s] = wfe + th * (wfm - wfe);
            if p.char_source {
                let se = wsrc(p, e, ue, self.a[e], ce, 1.0);
                let sm = wsrc(p, em, um, self.a[em], cm, 1.0);
                self.wfl[s] += dt * (se + th * (sm - se));
            }

            let f = p.first[s];
            let uf = self.q[f] / self.a[f];
            let cf = (p.beta[f] * self.a[f].sqrt() / (2.0 * p.rho)).sqrt();
            let wb = uf - 4.0 * (cf - p.c0[f]);
            let fp = f + 1;
            let up = self.q[fp] / self.a[fp];
            let cp = (p.beta[fp] * self.a[fp].sqrt() / (2.0 * p.rho)).sqrt();
            let wbp = up - 4.0 * (cp - p.c0[fp]);
            let th = (-(uf - cf) * dt / p.dxn[f]).clamp(0.0, 1.0);
            self.wbf[s] = wb + th * (wbp - wb);
            if p.char_source {
                let sf = wsrc(p, f, uf, self.a[f], cf, -1.0);
                let sp = wsrc(p, fp, up, self.a[fp], cp, -1.0);
                self.wbf[s] += dt * (sf + th * (sp - sf));
            }
        }
    }
}

/// dW/dt along u + sg*c for W = u + sg*4(c - c0); see coronary1d Solver._wsrc.
fn wsrc(p: &Input, i: usize, u: f64, a: f64, c: f64, sg: f64) -> f64 {
    let c0 = p.c0[i];
    -p.kr * u / a + p.beta[i] * p.da0[i] / (2.0 * p.rho * p.sa0[i])
        - (a.sqrt() - p.sa0[i]) * p.dbeta[i] / p.rho
        + sg * 4.0 * (u + sg * c)
            * ((c - c0) * p.dbeta[i] / (2.0 * p.beta[i]) - c0 * p.da0[i] / (4.0 * p.a0[i]))
}

type Sten = Option<(f64, f64, f64, f64)>; // kv, kt, l, qold

#[allow(clippy::too_many_arguments)]
fn jn_eval(
    x: &[f64], bet: &[f64], sa0: &[f64], c0: &[f64], w: &[f64], sg: &[f64],
    sten: Sten, kin: f64, rho: f64, dt: f64, n: usize,
    qs: &mut [f64], f: &mut [f64],
) {
    let mut ps = [0.0f64; MAXJ];
    for j in 0..n {
        let sa = x[j].sqrt();
        let c = (bet[j] * sa / (2.0 * rho)).sqrt();
        let u = w[j] - sg[j] * 4.0 * (c - c0[j]);
        qs[j] = x[j] * u;
        ps[j] = bet[j] * (sa - sa0[j]) + kin * 0.5 * rho * u * u;
    }
    let mut acc = 0.0;
    for j in 0..n {
        acc += sg[j] * qs[j];
    }
    f[0] = acc;
    for k in 1..n {
        let mut dp = 0.0;
        if let Some((kv, kt, l, qold)) = sten {
            let q0 = qs[0];
            dp = kv * q0 + kt * q0.abs() * q0 + l * (q0 - qold) / dt;
        }
        f[k] = ps[0] - ps[k] - dp;
    }
}

/// Analytic dF/dA. With c = sqrt(beta/2rho)*A^(1/4):
///   dc/dA = c/(4A), du/dA = -sg*c/A, dq/dA = u - sg*c,
///   dP/dA = beta/(2 sqrt A) - kin*rho*u*sg*c/A
#[allow(clippy::too_many_arguments)]
fn jn_jac(
    x: &[f64], bet: &[f64], c0: &[f64], w: &[f64], sg: &[f64],
    sten: Sten, kin: f64, rho: f64, dt: f64, n: usize,
    jm: &mut [[f64; MAXJ]; MAXJ],
) {
    let mut dq = [0.0f64; MAXJ];
    let mut dp = [0.0f64; MAXJ];
    for row in jm.iter_mut().take(n) {
        for v in row.iter_mut().take(n) {
            *v = 0.0;
        }
    }
    for j in 0..n {
        let a = x[j];
        let sa = a.sqrt();
        let c = (bet[j] * sa / (2.0 * rho)).sqrt();
        let u = w[j] - sg[j] * 4.0 * (c - c0[j]);
        dq[j] = u - sg[j] * c;
        dp[j] = bet[j] / (2.0 * sa) - kin * rho * u * sg[j] * c / a;
        jm[0][j] = sg[j] * dq[j];
    }
    let mut ddp = 0.0;
    if let Some((kv, kt, l, _)) = sten {
        let sa = x[0].sqrt();
        let c = (bet[0] * sa / (2.0 * rho)).sqrt();
        let u = w[0] - sg[0] * 4.0 * (c - c0[0]);
        let q0 = x[0] * u;
        ddp = kv + 2.0 * kt * q0.abs() + l / dt;
    }
    for k in 1..n {
        jm[k][0] = dp[0] - ddp * dq[0];
        jm[k][k] -= dp[k];
    }
}

/// Gaussian elimination with partial pivoting; n <= MAXJ.
fn solve_lin(jm: &mut [[f64; MAXJ]; MAXJ], b: &mut [f64], n: usize) -> bool {
    for col in 0..n {
        let mut piv = col;
        let mut best = jm[col][col].abs();
        for row in (col + 1)..n {
            let v = jm[row][col].abs();
            if v > best {
                best = v;
                piv = row;
            }
        }
        if best < 1e-300 {
            return false;
        }
        if piv != col {
            jm.swap(piv, col);
            b.swap(piv, col);
        }
        let d = jm[col][col];
        for row in (col + 1)..n {
            let f = jm[row][col] / d;
            if f == 0.0 {
                continue;
            }
            for k in col..n {
                jm[row][k] -= f * jm[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    for col in (0..n).rev() {
        let mut s = b[col];
        for k in (col + 1)..n {
            s -= jm[col][k] * b[k];
        }
        b[col] = s / jm[col][col];
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn solve_jn(
    x: &mut [f64], bet: &[f64], sa0: &[f64], c0: &[f64], w: &[f64], sg: &[f64],
    sten: Sten, kin: f64, rho: f64, dt: f64, n: usize, qs: &mut [f64],
) {
    let mut f = [0.0f64; MAXJ];
    let mut jm = [[0.0f64; MAXJ]; MAXJ];
    for _ in 0..30 {
        jn_eval(x, bet, sa0, c0, w, sg, sten, kin, rho, dt, n, qs, &mut f);
        jn_jac(x, bet, c0, w, sg, sten, kin, rho, dt, n, &mut jm);
        let mut rhs = [0.0f64; MAXJ];
        for k in 0..n {
            rhs[k] = -f[k];
        }
        if !solve_lin(&mut jm, &mut rhs, n) {
            break;
        }
        let mut rel: f64 = 0.0;
        for j in 0..n {
            let lim = 0.3 * x[j];
            let step = rhs[j].max(-lim).min(lim);
            x[j] += step;
            rel = rel.max(step.abs() / x[j]);
        }
        if rel < 1e-9 {
            break;
        }
    }
    jn_eval(x, bet, sa0, c0, w, sg, sten, kin, rho, dt, n, qs, &mut f);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: coronary_solve <input.json> <output.json>");
        std::process::exit(2);
    }
    let txt = std::fs::read_to_string(&args[1]).expect("cannot read input");
    let inp: Input = serde_json::from_str(&txt).expect("bad input json");
    let t0 = Instant::now();

    let n = inp.n_nodes;
    let nseg = inp.first.len();
    let nterm = inp.terminals.len();
    let period = inp.period;
    let dt = inp.dt;
    let nsteps = inp.nsteps;
    let max_cycles = inp.max_cycles;
    let min_cycles = inp.min_cycles;
    let tol = inp.tol;
    let p_ref = inp.p_ref;
    let p_ven = inp.p_ven;
    let rho = inp.rho;
    let kin_bif = inp.kin_bif;
    let inlet_total = inp.inlet_total;
    let coronary = inp.coronary;
    if inp.end_flux_correction {
        // the correction goes on the first/last INTERIOR node: needs >= 3 nodes per segment
        for s in 0..nseg {
            if inp.last[s] < inp.first[s] + 2 {
                eprintln!("end_flux_correction needs >= 3 nodes per segment (one interior \
                           node); segment {s} has {}. Raise Params.min_cells to >= 2, or \
                           turn end_flux_correction off.", inp.last[s] - inp.first[s] + 1);
                std::process::exit(2);
            }
        }
    }

    // case BCs: every referenced Pim curve must exist and hold one value per step
    for (ti, w) in inp.wk.iter().enumerate() {
        if let Some(c) = w.pim_curve {
            if !coronary || c >= inp.pim_curves.len() || c >= inp.pim_curve0.len()
                || inp.pim_curves[c].len() != nsteps
            {
                eprintln!("outlet {ti}: pim_curve {c} missing, wrong length (need {nsteps} \
                           steps) or not a coronary run");
                std::process::exit(2);
            }
        }
    }

    let mut sv = Solver::new(inp);

    let mut psum = vec![0.0f64; n];
    let mut qsum = vec![0.0f64; n];
    let mut p_mean = vec![0.0f64; n];
    let mut q_mean = vec![0.0f64; n];
    let mut prev: Option<Vec<f64>> = None;
    let mut converged = false;
    let mut cycles = 0usize;
    let mut pa_sum = 0.0f64;
    let mut qout = vec![0.0f64; nterm];
    let mut qout_acc = vec![0.0f64; nterm];
    let nends = 2 * nseg;
    let mut pends_hist: Vec<Vec<f64>> = Vec::new();
    let mut step: usize = 0;
    let mut t = 0.0f64;
    let nroot = sv.inp.roots.len();
    let stride = (nsteps / sv.inp.wave_samples.max(1)).max(1);
    let mut w_t: Vec<f64> = Vec::new();
    let mut w_pa: Vec<f64> = Vec::new();
    let mut w_qin: Vec<Vec<f64>> = vec![Vec::new(); nroot];
    let mut w_qout: Vec<Vec<f64>> = vec![Vec::new(); nterm];
    let mut w_pout: Vec<Vec<f64>> = vec![Vec::new(); nterm];
    let nprobe = sv.inp.probe_nodes.len();
    let mut pr_p: Vec<Vec<f64>> = vec![Vec::new(); nprobe];
    let mut pr_q: Vec<Vec<f64>> = vec![Vec::new(); nprobe];
    let mut pr_a: Vec<Vec<f64>> = vec![Vec::new(); nprobe];
    let wave_all = sv.inp.wave_all_cycles;
    let progress = sv.inp.progress;
    let pstride = (nsteps / 20).max(1);
    let mut a_t: Vec<f64> = Vec::new();
    let mut a_pa: Vec<f64> = Vec::new();
    let mut a_qin: Vec<Vec<f64>> = if wave_all { vec![Vec::new(); nroot] } else { Vec::new() };
    let mut a_qout: Vec<Vec<f64>> = if wave_all { vec![Vec::new(); nterm] } else { Vec::new() };
    let mut a_pout: Vec<Vec<f64>> = if wave_all { vec![Vec::new(); nterm] } else { Vec::new() };
    let mut a_start: Vec<f64> = Vec::new();

    'cycles: for cyc in 0..max_cycles {
        if wave_all {
            a_start.push(t);
        }
        psum.iter_mut().for_each(|v| *v = 0.0);
        qsum.iter_mut().for_each(|v| *v = 0.0);
        qout_acc.iter_mut().for_each(|v| *v = 0.0);
        pa_sum = 0.0;
        pends_hist.clear();
        pends_hist.reserve(nsteps);
        // keep only the LAST cycle's waveforms
        w_t.clear();
        w_pa.clear();
        w_qin.iter_mut().for_each(|v| v.clear());
        w_qout.iter_mut().for_each(|v| v.clear());
        pr_p.iter_mut().for_each(|v| v.clear());
        pr_q.iter_mut().for_each(|v| v.clear());
        pr_a.iter_mut().for_each(|v| v.clear());
        w_pout.iter_mut().for_each(|v| v.clear());
        let cycle_t0 = t;

        for k_step in 0..nsteps {
            if progress && k_step % pstride == 0 {
                println!("PROGRESS cycle {} {} {:.3}", cyc + 1, max_cycles,
                         k_step as f64 / nsteps as f64);
            }
            sv.chars();
            sv.interior(step % 2 == 0);

            let pa = sv.pa(step);
            let plv = if coronary && !sv.inp.plv_step.is_empty() {
                sv.inp.plv_step[step % sv.inp.plv_step.len()]
            } else {
                0.0
            };
            {
                let mut an = std::mem::take(&mut sv.an);
                let mut qn = std::mem::take(&mut sv.qn);

                // inlets: prescribed aortic pressure
                for si in 0..sv.inp.roots.len() {
                    let s = sv.inp.roots[si];
                    let i = sv.inp.first[s];
                    let b = sv.inp.beta[i];
                    let sa0 = sv.inp.sa0[i];
                    let c0i = sv.inp.c0[i];
                    if !sv.inp.qin_step.is_empty() {
                        // FLOW inlet: solve Q/A - 4(c - c0) - Wb = 0 for A, with
                        // c = sqrt(beta/2rho) A^(1/4), dc/dA = c/(4A),
                        // f'(A) = -Q/A^2 - c/A.
                        let row = &sv.inp.qin_step[step % sv.inp.qin_step.len()];
                        let qq = row[si.min(row.len() - 1)];
                        let mut ax = sv.a[i];
                        for _ in 0..40 {
                            let c = (b * ax.sqrt() / (2.0 * rho)).sqrt();
                            let f = qq / ax - 4.0 * (c - c0i) - sv.wbf[s];
                            let fp = -qq / (ax * ax) - c / ax;
                            let lim = 0.3 * ax;
                            let d = (-f / fp).max(-lim).min(lim);
                            ax += d;
                            if d.abs() < 1e-12 * ax {
                                break;
                            }
                        }
                        an[i] = ax;
                        qn[i] = qq;
                        continue;
                    }
                    let mut sa = (sa0 + (pa - p_ref) / b).max(0.3 * sa0);
                    if inlet_total {
                        // Solve p_ref + b(sa - sa0) + 0.5*rho*u^2 = pa, with
                        // u = wbf + 4(c - c0), c = sqrt(b/(2rho))*sqrt(sa), so
                        // dc/dsa = c/(2 sa) and du/dsa = 2c/sa. The static solution is
                        // the starting guess (exact when ostial velocity is negligible).
                        for _ in 0..30 {
                            let c = (b * sa / (2.0 * rho)).sqrt();
                            let u = sv.wbf[s] + 4.0 * (c - c0i);
                            let f = p_ref + b * (sa - sa0) + 0.5 * rho * u * u - pa;
                            let fp = b + rho * u * (2.0 * c / sa);
                            let lim = 0.3 * sa;
                            let d = (-f / fp).max(-lim).min(lim);
                            sa += d;
                            if d.abs() < 1e-12 * sa {
                                break;
                            }
                        }
                        sa = sa.max(0.3 * sa0);
                    }
                    let anew = sa * sa;
                    let c = (b * sa / (2.0 * rho)).sqrt();
                    let u = sv.wbf[s] + 4.0 * (c - c0i);
                    an[i] = anew;
                    qn[i] = anew * u;
                }

                // junctions
                for k in 0..sv.inp.junctions.len() {
                    let ps = sv.inp.junctions[k].parent;
                    let is_sten = sv.inp.junctions[k].kind == "sten";
                    let nch = sv.inp.junctions[k].children.len();
                    let nn = nch + 1;
                    let mut idx = [0usize; MAXJ];
                    let mut x = [0.0f64; MAXJ];
                    let mut bet = [0.0f64; MAXJ];
                    let mut sa0 = [0.0f64; MAXJ];
                    let mut c0 = [0.0f64; MAXJ];
                    let mut w = [0.0f64; MAXJ];
                    let mut sg = [0.0f64; MAXJ];
                    idx[0] = sv.inp.last[ps];
                    w[0] = sv.wfl[ps];
                    sg[0] = 1.0;
                    for m in 0..nch {
                        let c = sv.inp.junctions[k].children[m];
                        idx[m + 1] = sv.inp.first[c];
                        w[m + 1] = sv.wbf[c];
                        sg[m + 1] = -1.0;
                    }
                    for m in 0..nn {
                        let i = idx[m];
                        x[m] = sv.a[i];
                        bet[m] = sv.inp.beta[i];
                        sa0[m] = sv.inp.sa0[i];
                        c0[m] = sv.inp.c0[i];
                    }
                    let sten: Sten = if is_sten {
                        let j = &sv.inp.junctions[k];
                        Some((j.kv, j.kt, j.l, sv.q_sten[k]))
                    } else {
                        None
                    };
                    let kin = if is_sten { 1.0 } else { kin_bif };
                    let mut qs = [0.0f64; MAXJ];
                    solve_jn(&mut x, &bet, &sa0, &c0, &w, &sg, sten, kin, rho, dt, nn, &mut qs);
                    for m in 0..nn {
                        an[idx[m]] = x[m];
                        qn[idx[m]] = qs[m];
                    }
                    if is_sten {
                        sv.q_sten[k] = qs[0];
                    }
                }

                // outlets: implicit RCR
                for ti in 0..nterm {
                    let s = sv.inp.terminals[ti];
                    let i = sv.inp.last[s];
    // Outlet: either RCR, or the coronary RCRCR whose two capacitor nodes eliminate to
    // the same linear form P = a + b*Q that the Newton below consumes.
    //
    //   (ca+g) P1 - g P2       = Q + ca*P1_old
    //   -g P1 + (cim+g+gv) P2  = cim*(P2_old + Pim_new - Pim_old) + gv*Pv
    //
    // with ca = Ca/dt, cim = Cim/dt, g = 1/Ram, gv = 1/Rv. Cim referenced to Pim is what
    // makes systolic myocardial compression impede flow.
                    let (r1, a_eff, bq, cor_aux);
                    if coronary {
                        let d = &sv.inp.wk[ti];
                        let ca = d.ca / dt;
                        let cim = d.cim / dt;
                        let g = 1.0 / d.ram;
                        let gv = 1.0 / d.rv;
                        let pim_new = match d.pim_curve {
                            Some(c) => sv.inp.pim_curves[c][step % nsteps],
                            None => d.pim_scale * plv,
                        };
                        let a11 = ca + g;
                        let a12 = -g;
                        let a21 = -g;
                        let a22 = cim + g + gv;
                        let det = a11 * a22 - a12 * a21;
                        let rhs1c = ca * sv.cp1[ti];
                        let rhs2 = cim * (sv.cp2[ti] + pim_new - sv.pim_old[ti]) + gv * p_ven;
                        r1 = d.ra;
                        bq = d.ra + a22 / det;
                        a_eff = (a22 * rhs1c - a12 * rhs2) / det;
                        cor_aux = Some((a11, a12, a21, a22, det, rhs1c, rhs2, pim_new));
                    } else {
                        let d = &sv.inp.wk[ti];
                        let (rr1, r2, cc) = (d.r1, d.r2, d.c);
                        let den = 1.0 + dt / (cc * r2);
                        r1 = rr1;
                        a_eff = (sv.pc[ti] + dt * p_ven / (cc * r2)) / den;
                        bq = dt / (cc * den) + rr1;
                        cor_aux = None;
                    }
                    let b = sv.inp.beta[i];
                    let sa0 = sv.inp.sa0[i];
                    let c00 = sv.inp.c0[i];
                    let wf = sv.wfl[s];
                    let mut ax = sv.a[i];
                    for _ in 0..30 {
                        let sa = ax.sqrt();
                        let c = (b * sa / (2.0 * rho)).sqrt();
                        let u = wf - 4.0 * (c - c00);
                        let qq = ax * u;
                        let f = p_ref + b * (sa - sa0) - bq * qq - a_eff;
                        let fp = b / (2.0 * sa) - bq * (u - c);
                        let lim = 0.3 * ax;
                        let da = (-f / fp).max(-lim).min(lim);
                        ax += da;
                        if da.abs() < 1e-12 * ax {
                            break;
                        }
                    }
                    let sa = ax.sqrt();
                    let c = (b * sa / (2.0 * rho)).sqrt();
                    let u = wf - 4.0 * (c - c00);
                    an[i] = ax;
                    qn[i] = ax * u;
                    let qq_out = ax * u;
                    if let Some((a11, a12, a21, a22, det, rhs1c, rhs2, pim_new)) = cor_aux {
                        let rhs1 = qq_out + rhs1c;
                        sv.cp1[ti] = (a22 * rhs1 - a12 * rhs2) / det;
                        sv.cp2[ti] = (a11 * rhs2 - a21 * rhs1) / det;
                        sv.pim_old[ti] = pim_new;
                    } else {
                        sv.pc[ti] = a_eff + (bq - r1) * qq_out;
                    }
                    qout[ti] = qq_out;
                }

                // end_flux_correction (Solver._boundaries): replace the end face fluxes
                // by the step-averaged end-node flow, so each segment's interior volume
                // changes by exactly dt*(q_in - q_out).
                if sv.inp.end_flux_correction {
                    for s in 0..nseg {
                        let (f, l) = (sv.inp.first[s], sv.inp.last[s]);
                        let q_in = 0.5 * (sv.q[f] + qn[f]);
                        let q_out = 0.5 * (sv.q[l] + qn[l]);
                        an[f + 1] += sv.r[f + 1] * (q_in - sv.face_in[s]);
                        an[l - 1] += sv.r[l - 1] * (sv.face_out[s] - q_out);
                    }
                }

                sv.an = an;
                sv.qn = qn;
            }

            std::mem::swap(&mut sv.a, &mut sv.an);
            std::mem::swap(&mut sv.q, &mut sv.qn);
            t += dt;
            step += 1;

            let mut pends = vec![0.0f64; nends];
            for i in 0..n {
                if !sv.a[i].is_finite() || sv.a[i] <= 0.0 {
                    // Report enough to diagnose: which node, how far it had already
                    // drifted from rest, and whether it sits next to a pinned segment
                    // end (where the boundary Newton solve fixes the state).
                    let seg = (0..nseg).find(|&s| sv.inp.first[s] <= i && i <= sv.inp.last[s]);
                    let (sfirst, slast) = match seg {
                        Some(s) => (sv.inp.first[s], sv.inp.last[s]),
                        None => (0, 0),
                    };
                    eprintln!("UNSTABLE t={t:.5} s cycle {cyc} step {step}");
                    eprintln!("  node {i}  seg {:?}  cells {}  dist to seg ends: \
                               prox {} dist {}",
                              seg, slast - sfirst, i - sfirst, slast - i);
                    eprintln!("  A={:.6e} A0={:.6e} ratio={:.4}  q={:.6e}  dxn={:.4} mm  \
                               c0={:.2} m/s",
                              sv.a[i], sv.inp.a0[i], sv.a[i] / sv.inp.a0[i], sv.q[i],
                              sv.inp.dxn[i] * 1e3, sv.inp.c0[i]);
                    // the worst-drifted nodes just before the blow-up
                    let mut rank: Vec<(f64, usize)> = (0..n)
                        .filter(|&k| sv.a[k].is_finite() && sv.a[k] > 0.0)
                        .map(|k| ((sv.a[k] / sv.inp.a0[k] - 1.0).abs(), k))
                        .collect();
                    rank.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap());
                    eprintln!("  worst |A/A0-1| elsewhere:");
                    for &(v, k) in rank.iter().take(5) {
                        let sg = (0..nseg).find(|&s| sv.inp.first[s] <= k && k <= sv.inp.last[s]);
                        let (f0, l0) = match sg {
                            Some(s) => (sv.inp.first[s], sv.inp.last[s]),
                            None => (0, 0),
                        };
                        eprintln!("    node {k:5} seg {sg:?} prox{} dist{}  {:.4}  \
                                   dxn {:.3} mm", k - f0, l0 - k, v, sv.inp.dxn[k] * 1e3);
                    }
                    std::process::exit(3);
                }
                let p = p_ref + sv.inp.beta[i] * (sv.a[i].sqrt() - sv.inp.sa0[i]);
                psum[i] += p * dt;
                qsum[i] += sv.q[i] * dt;
            }
            for s in 0..nseg {
                let fi = sv.inp.first[s];
                let li = sv.inp.last[s];
                pends[s] = p_ref + sv.inp.beta[fi] * (sv.a[fi].sqrt() - sv.inp.sa0[fi]);
                pends[nseg + s] = p_ref + sv.inp.beta[li] * (sv.a[li].sqrt() - sv.inp.sa0[li]);
            }
            pends_hist.push(pends);
            pa_sum += pa;
            for ti in 0..nterm {
                qout_acc[ti] += qout[ti];
            }
            if k_step % stride == 0 {
                w_t.push(t - cycle_t0);
                w_pa.push(pa);
                for (ri, &s) in sv.inp.roots.iter().enumerate() {
                    w_qin[ri].push(sv.q[sv.inp.first[s]]);
                }
                for ti in 0..nterm {
                    let i = sv.inp.last[sv.inp.terminals[ti]];
                    w_qout[ti].push(qout[ti]);
                    w_pout[ti]
                        .push(p_ref + sv.inp.beta[i] * (sv.a[i].sqrt() - sv.inp.sa0[i]));
                }
                for (pi, &i) in sv.inp.probe_nodes.iter().enumerate() {
                    pr_p[pi].push(p_ref + sv.inp.beta[i] * (sv.a[i].sqrt() - sv.inp.sa0[i]));
                    pr_q[pi].push(sv.q[i]);
                    pr_a[pi].push(sv.a[i]);
                }
                if wave_all {
                    a_t.push(t);
                    a_pa.push(pa);
                    for (ri, &s) in sv.inp.roots.iter().enumerate() {
                        a_qin[ri].push(sv.q[sv.inp.first[s]]);
                    }
                    for ti in 0..nterm {
                        let i = sv.inp.last[sv.inp.terminals[ti]];
                        a_qout[ti].push(qout[ti]);
                        a_pout[ti]
                            .push(p_ref + sv.inp.beta[i] * (sv.a[i].sqrt() - sv.inp.sa0[i]));
                    }
                }
            }
        }

        for i in 0..n {
            p_mean[i] = psum[i] / period;
            q_mean[i] = qsum[i] / period;
        }
        let qo: Vec<f64> = qout_acc.iter().map(|v| v / nsteps as f64).collect();
        cycles = cyc + 1;
        if let Some(pv) = &prev {
            let mut num: f64 = 0.0;
            let mut den: f64 = 1e-30;
            for ti in 0..nterm {
                num = num.max((qo[ti] - pv[ti]).abs());
                den = den.max(qo[ti].abs());
            }
            let err = num / den;
            println!("    cycle {}: outlet-flow change {:.2e}", cycles, err);
            if err < tol && cycles >= min_cycles {
                converged = true;
                prev = Some(qo);
                break 'cycles;
            }
        }
        prev = Some(qo);
    }

    // numerical ringing: rms of the 2nd time-difference at each segment end
    let mut noise_max = 0.0f64;
    let mut noise_idx = 0usize;
    if pends_hist.len() > 2 {
        let m = pends_hist.len();
        for e in 0..nends {
            let mut acc = 0.0f64;
            for k in 0..m - 2 {
                let d2 = pends_hist[k + 2][e] - 2.0 * pends_hist[k + 1][e] + pends_hist[k][e];
                acc += d2 * d2;
            }
            let rms = (acc / (m - 2) as f64).sqrt() / MMHG;
            if rms > noise_max {
                noise_max = rms;
                noise_idx = e;
            }
        }
    }

    let out = Output {
        p_mean,
        q_mean,
        pa_mean: pa_sum / nsteps as f64,
        cycles,
        converged,
        runtime: t0.elapsed().as_secs_f64(),
        dt,
        nsteps_per_cycle: nsteps,
        noise_max_mmhg: noise_max,
        noise_index: noise_idx,
        wave_t: w_t,
        wave_pa: w_pa,
        wave_qin: w_qin,
        wave_qout: w_qout,
        wave_pout: w_pout,
        probe_p: pr_p,
        probe_q: pr_q,
        probe_a: pr_a,
        wave_all_t: a_t,
        wave_all_pa: a_pa,
        wave_all_qin: a_qin,
        wave_all_qout: a_qout,
        wave_all_pout: a_pout,
        wave_all_cycle_start: a_start,
    };
    std::fs::write(&args[2], serde_json::to_string(&out).unwrap()).expect("cannot write output");
}
