"""Aortic pressure inlet waveform: synthetic or from CSV (time_s, pressure_mmHg)."""
import csv
import math
import numpy as np
from .params import MMHG


def _shape(s):
    ts, k = 0.12, 4.0
    up = 0.5 * (1.0 - np.cos(np.pi * np.clip(s, 0, ts) / ts))
    d = np.clip((s - ts) / (1.0 - ts), 0, 1)
    dec = (np.exp(-k * d) - np.exp(-k)) / (1.0 - np.exp(-k))
    notch = (-0.04 * np.exp(-((s - 0.36) / 0.018) ** 2)
             + 0.03 * np.exp(-((s - 0.40) / 0.030) ** 2))
    return np.where(s < ts, up, dec + notch)


def lv_pressure_fun(par, period):
    """Left-ventricular pressure p_lv(t) [Pa], periodic.

    Drives the intramyocardial pressure acting on the coronary microvasculature. A
    half-sine ejection bump over `systolic_fraction` of the beat, then a low filling
    plateau -- crude in shape but right in the quantity that matters here, the cycle
    mean, since Pim enters the outlet element through a capacitor.

    Validated: the defaults give a mean of 32.96 mmHg against 33.17 mmHg measured in the
    VMR project file for 0069_H_CORO_KD (Simulations/.../cort.dat), within 0.6%.
    """
    ts = max(par.systolic_fraction, 1e-6) * period
    p_sys = par.p_lv_sys_mmhg * MMHG
    p_dia = par.p_lv_dia_mmhg * MMHG

    def fun(t):
        tt = t % period
        if tt >= ts:
            return p_dia
        return p_dia + (p_sys - p_dia) * math.sin(math.pi * tt / ts)

    return fun


def aortic_pressure_fun(par, csv_path=None):
    """Returns (p(t) [Pa] periodic function, period [s], mean pressure [Pa])."""
    if csv_path:
        with open(csv_path) as f:
            rows = [r for r in csv.reader(f)][1:]
        t = np.array([float(r[0]) for r in rows]); p = np.array([float(r[1]) for r in rows]) * MMHG
        t = t - t[0]
        T = float(t[-1])
        if abs(p[-1] - p[0]) > 1e-6 * MMHG:          # close the loop
            t = np.append(t, T + (t[1] - t[0])); p = np.append(p, p[0]); T = float(t[-1])
        fun = lambda tt: float(np.interp(tt % T, t, p))
        mean = float(np.trapezoid(p, t) / T) if hasattr(np, "trapezoid") else float(np.trapz(p, t) / T)
        return fun, T, mean
    T = par.period
    s = np.linspace(0, 1, 2001)
    pp = (par.p_dia_mmhg + (par.p_sys_mmhg - par.p_dia_mmhg) * _shape(s)) * MMHG
    fun = lambda tt: float(np.interp((tt % T) / T, s, pp))
    return fun, T, float(np.mean(pp[:-1]))
