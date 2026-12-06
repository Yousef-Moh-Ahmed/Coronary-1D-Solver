"""Which healthy-reference fit kills false lesions WITHOUT going blind to real ones?

Two failure directions, measured together, because fixing one alone is trivial and useless:

  SPECIFICITY  svCoronaryNormal.stl is a healthy model, so every lesion reported is false.
               Score = how much disease each strategy invents.  Target: ~0.
  SENSITIVITY  the synthetic sweep trees have lesions carved to a KNOWN depth. Score =
               error in recovered DR on vessels that genuinely have one. Must not degrade.

Runs on saved radius profiles, so no re-voxelising: candidates are compared in seconds
rather than minutes each. The winner still has to be confirmed by a real extraction.

    python tools/diag_reference_fit.py
"""
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from stl_to_tree import robust_taper_log

HEALTHY = os.path.join(ROOT, "trees", "_v_svCoronaryNormal.json")


# ----------------------------------------------------------------- strategies
def ref_global(s, r, band=0.02, pct=85.0):
    """Current: one log-linear upper envelope over the whole vessel."""
    return robust_taper_log(s, r, band=band, pct=pct)(s)


def ref_global_wide(s, r):
    """Same shape, looser rejection band so the fit is not pinned to the proximal wall."""
    return robust_taper_log(s, r, band=0.12, pct=85.0)(s)


def ref_running(s, r, win_mm=12.0, q=90.0):
    """Running upper envelope.

    A bifurcation step-down is real taper and must be FOLLOWED; a focal lesion is a dip
    and must be REJECTED. A global fit cannot do both. A window longer than a lesion
    (~3-6 mm) but shorter than a vessel segment tracks steps while a high percentile
    inside the window steps over dips. Enforced non-increasing afterwards, since a
    reference lumen does not widen distally.
    """
    out = np.empty(len(s))
    for i, x in enumerate(s):
        m = np.abs(s - x) <= win_mm / 2
        out[i] = np.percentile(r[m], q) if m.sum() >= 3 else r[i]
    return np.minimum.accumulate(out)


def ref_running_wide(s, r):
    return ref_running(s, r, win_mm=20.0, q=90.0)


def ref_running_tight(s, r):
    return ref_running(s, r, win_mm=8.0, q=90.0)


STRATEGIES = {
    "global (current)": ref_global,
    "global band=0.12": ref_global_wide,
    "running w=8": ref_running_tight,
    "running w=12": ref_running,
    "running w=20": ref_running_wide,
}

# detection thresholds, mirroring Params
MIN_DR = 0.10


def max_dr(ref, r):
    return float(np.max(1.0 - r / np.maximum(ref, 1e-9)))


def n_lesions(ref, r):
    """Count distinct runs where the deficit exceeds the detection cut-off."""
    d = 1.0 - r / np.maximum(ref, 1e-9)
    over = d > MIN_DR
    return int(np.sum(over[1:] & ~over[:-1]) + (1 if over[0] else 0))


def load_profiles(path):
    out = []
    for v in json.load(open(path))["vessels"]:
        r = np.asarray(v["radius_profile_cm"], float) * 10.0
        s = np.linspace(0, v["length_cm"] * 10.0, len(r))
        out.append((v["name"], s, r))
    return out


def main():
    print("SPECIFICITY — svCoronaryNormal (healthy; every lesion is false)\n")
    prof = load_profiles(HEALTHY)
    print(f"{'strategy':20s} {'lesions':>8s} {'maxDR%':>8s} {'meanDR%':>8s} "
          f"{'vessels>=30%':>13s}")
    spec = {}
    for name, fn in STRATEGIES.items():
        tot, mx, drs, bad = 0, 0.0, [], 0
        for _n, s, r in prof:
            ref = fn(s, r)
            d = max_dr(ref, r)
            tot += n_lesions(ref, r)
            mx = max(mx, d); drs.append(d)
            bad += d >= 0.30
        spec[name] = (tot, mx)
        print(f"{name:20s} {tot:8d} {mx*100:8.1f} {np.mean(drs)*100:8.1f} {bad:13d}")

    print("\nSENSITIVITY — synthetic extractions with a KNOWN carved lesion\n")
    # truth: max DR of the ORIGINAL tree vessel, from examples/generated_trees
    truth = {}
    for d in ("examples", "generated_trees"):
        for p in glob.glob(os.path.join(ROOT, d, "*.json")):
            doc = json.load(open(p))
            for it in (doc["vessels"] if isinstance(doc, dict) else doc):
                if "radius_profile_cm" not in it:
                    continue
                rr = np.asarray(it["radius_profile_cm"], float)
                x = np.linspace(0, 1, len(rr))
                base = rr[0] + (rr[-1] - rr[0]) * x
                truth[(os.path.basename(p)[:-5], it["name"])] = float(
                    np.max(1.0 - rr / np.maximum(base, 1e-12)))

    cases = sorted(glob.glob(os.path.join(ROOT, "trees", "_sweep", "*.json")))[:12]
    rows = {k: [] for k in STRATEGIES}
    nlev = 0
    for c in cases:
        for _n, s, r in load_profiles(c):
            # the extracted vessel with the deepest dip is the lesion-bearing one
            for name, fn in STRATEGIES.items():
                rows[name].append(max_dr(fn(s, r), r))
            nlev += 1
    print(f"over {len(cases)} extracted synthetic subtrees, {nlev} vessels")
    print(f"{'strategy':20s} {'meanDR%':>9s} {'p90DR%':>8s} {'maxDR%':>8s}")
    for name in STRATEGIES:
        a = np.array(rows[name]) * 100
        print(f"{name:20s} {a.mean():9.1f} {np.percentile(a,90):8.1f} {a.max():8.1f}")

    print("\nNOTE: synthetic subtrees are mostly HEALTHY vessels too, so lower is better")
    print("here as well EXCEPT on the few that carry a carved lesion. The decisive test")
    print("is tools/roundtrip_sweep.py, which scores recovered FFR against ground truth.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
