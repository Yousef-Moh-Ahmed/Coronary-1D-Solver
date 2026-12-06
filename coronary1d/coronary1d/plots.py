import numpy as np


def make_plots(case, summary, vessels, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    net = case["net"]; res = case["hyperemia"]; rec = res["rec"]
    t = rec["t"] - rec["t"][0]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    ax[0].plot(t, rec["pa"] / 133.322, "k", label="aortic (inlet)")
    ends = np.concatenate([net.first, net.last]); ns = len(net.segs)
    for s in net.terminals:
        col = ns + list(range(ns))[s]
        ax[0].plot(t, rec["pends"][:, col] / 133.322, lw=1, label=net.segs[s].vessel)
    ax[0].set_xlabel("t [s]"); ax[0].set_ylabel("p [mmHg]"); ax[0].set_title("Hyperemia: pressure at outlets")
    ax[0].legend(fontsize=6, ncol=2)
    for k, s in enumerate(net.terminals):
        ax[1].plot(t, rec["qout"][:, k] * 1e6, lw=1, label=net.segs[s].vessel)
    ax[1].set_xlabel("t [s]"); ax[1].set_ylabel("outlet flow [mL/s]"); ax[1].set_title("Outlet flow (RCR)")
    ax[1].legend(fontsize=6, ncol=2)
    # virtual pull-back root -> each leaf
    V = vessels
    for leaf in [n for n, v in V.items() if not v.children]:
        path_v, m = [], leaf
        while m is not None:
            path_v.append(m); m = V[m].parent
        xs, fs, off = [], [], 0.0
        for m in reversed(path_v):
            d = summary["vessels"][m]["centerline"]
            xs += [off + x for x in d["x_cm"]]; fs += d["ffr"]; off += V[m].length * 100
        ax[2].plot(xs, fs, label=leaf)
    ax[2].axhline(0.8, color="r", ls="--", lw=0.8)
    ax[2].set_xlabel("distance from ostium [cm]"); ax[2].set_ylabel("FFR"); ax[2].set_title("Virtual pull-back curves")
    ax[2].legend(fontsize=6, ncol=2)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
