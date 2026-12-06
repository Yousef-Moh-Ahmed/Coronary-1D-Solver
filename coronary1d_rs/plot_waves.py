"""Inlet and outlet waveforms: pressure and mass flow over one cardiac cycle.

coronary1d/plots.py plots outlet pressure, outlet flow and the pull-back curves, but not
inlet flow, and it needs the Python solver's `rec`. This works from the native solver's
decimated waveforms instead, and adds the inlet.

Mass flow is what is asked for, so the flow axes are g/s (rho * Q). Volumetric mL/s is on
the right-hand axis because that is what clinical numbers are quoted in.

    python plot_waves.py <tree.json> [--out waves.png] [--inlet total] [--show]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.join(os.path.dirname(HERE), "coronary1d")
sys.path.insert(0, HERE)
sys.path.insert(0, PROJ)

from bridge import run_native, setup                  # noqa: E402
from coronary1d.params import MMHG                    # noqa: E402

BG = "#12171d"
PANEL = "#1b222b"
INK = "#e8eef5"
MUTED = "#8899aa"
GRID = "#2a3542"
CYCLE = ["#5BA8F5", "#F08A4B", "#5FBF6A", "#C77DD4", "#E3C84A",
         "#4CD0C3", "#F0637F", "#9B8CE8", "#9BC24A", "#D4A24C"]


def style(ax, title, xlabel, ylabel):
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=INK, fontsize=10, pad=8)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=8)
    ax.set_ylabel(ylabel, color=INK, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6, alpha=0.7)
    for sp in ax.spines.values():
        sp.set_color(GRID)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tree")
    ap.add_argument("--out")
    ap.add_argument("--q-per-terminal", type=float, default=0.55)
    ap.add_argument("--inlet", choices=("static", "total"), default="static")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()

    par, V, net, pa_fun, T, p_mean, wk, q_total = setup(
        a.tree, a.q_per_terminal, 2.7, 2.0e-3, a.inlet)
    res = run_native(net, par, wk, pa_fun, T, p_mean, tag="wave", quiet=True)
    rec = res["rec"]
    rho = par.rho
    t = rec["t"]
    if t.size == 0:
        raise SystemExit("no waveforms returned; rebuild the native solver")

    root_names = [net.segs[s].vessel for s in net.roots]
    term_names = [net.segs[s].vessel for s in net.terminals]

    import matplotlib
    if not a.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(13, 7.5), facecolor=BG)
    fig.suptitle(f"{os.path.basename(a.tree)} — hyperemia, last cycle "
                 f"(inlet={a.inlet})", color=INK, fontsize=12, y=0.98)

    # --- inlet pressure
    style(ax[0][0], "Inlet pressure (aortic)", "t [s]", "p [mmHg]")
    ax[0][0].plot(t, rec["pa"] / MMHG, color="#e8eef5", lw=1.6, label="aortic")
    pm = float(np.mean(rec["pa"])) / MMHG
    ax[0][0].axhline(pm, color=MUTED, ls="--", lw=0.8)
    ax[0][0].text(t[-1], pm, f"  mean {pm:.1f}", color=MUTED, fontsize=7, va="center")
    ax[0][0].legend(fontsize=7, facecolor=PANEL, edgecolor=GRID, labelcolor=INK)

    # --- inlet mass flow
    style(ax[0][1], "Inlet mass flow", "t [s]", "mass flow [g/s]")
    for i, n in enumerate(root_names):
        ax[0][1].plot(t, rec["qin"][:, i] * rho * 1e3, lw=1.3,
                      color=CYCLE[i % len(CYCLE)], label=n)
    tot = rec["qin"].sum(axis=1) * rho * 1e3
    ax[0][1].plot(t, tot, color=INK, lw=1.8, ls="--", label="total")
    ax[0][1].legend(fontsize=7, ncol=2, facecolor=PANEL, edgecolor=GRID, labelcolor=INK)
    sec = ax[0][1].secondary_yaxis(
        "right", functions=(lambda g: g / rho, lambda m: m * rho))
    sec.set_ylabel("volumetric [mL/s]", color=MUTED, fontsize=8)
    sec.tick_params(colors=MUTED, labelsize=7)

    # --- outlet pressures
    style(ax[1][0], "Outlet pressure", "t [s]", "p [mmHg]")
    for i, n in enumerate(term_names):
        ax[1][0].plot(t, rec["pout"][:, i] / MMHG, lw=1.1,
                      color=CYCLE[i % len(CYCLE)], label=n)
    ax[1][0].legend(fontsize=6, ncol=3, facecolor=PANEL, edgecolor=GRID, labelcolor=INK)

    # --- outlet mass flows
    style(ax[1][1], "Outlet mass flow", "t [s]", "mass flow [g/s]")
    for i, n in enumerate(term_names):
        ax[1][1].plot(t, rec["qout"][:, i] * rho * 1e3, lw=1.1,
                      color=CYCLE[i % len(CYCLE)], label=n)
    ax[1][1].legend(fontsize=6, ncol=3, facecolor=PANEL, edgecolor=GRID, labelcolor=INK)
    sec = ax[1][1].secondary_yaxis(
        "right", functions=(lambda g: g / rho, lambda m: m * rho))
    sec.set_ylabel("volumetric [mL/s]", color=MUTED, fontsize=8)
    sec.tick_params(colors=MUTED, labelsize=7)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = a.out or os.path.splitext(a.tree)[0] + "_waves.png"
    fig.savefig(out, dpi=130, facecolor=BG)
    print(f"wrote {out}")

    # mass is conserved only in the cycle mean: the vessels store volume within a beat
    qin_m = float(np.mean(rec["qin"].sum(axis=1))) * rho * 1e3
    qout_m = float(np.mean(rec["qout"].sum(axis=1))) * rho * 1e3
    print(f"  cycle-mean inlet  {qin_m:.4f} g/s   outlet {qout_m:.4f} g/s   "
          f"imbalance {100 * abs(qin_m - qout_m) / max(qin_m, 1e-30):.2f}%")
    print(f"  peak/mean inlet flow {np.max(rec['qin'].sum(axis=1)) / max(np.mean(rec['qin'].sum(axis=1)), 1e-30):.2f}")
    if a.show:
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
