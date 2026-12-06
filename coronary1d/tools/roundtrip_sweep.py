"""Error distribution of the STL geometry pipeline over every committed tree.

`roundtrip_test.py` scores ONE case. The headline "max |dFFR| 0.040" came from a single
subtree, which is an anecdote, not an accuracy figure. This drives the same round trip
over all distinct trees x all three coronary roots and reports a distribution.

    tree JSON -> STL -> centerline + perpendicular areas -> tree JSON -> FFR
    compared against solving the ORIGINAL tree, same Params, same q_total.

Scope and limits, stated up front because they bound what the number means:
  - Synthetic STLs are cleaner than clinical ones (no segmentation noise, no touching
    neighbours), so this is a BEST CASE for extraction.
  - The lesions are ones coronary_tree_generator_v2.py carved, so this does not validate
    Kt against reality -- see PLAN.md Step 7, which has no oracle.
  - It measures EXTRACTION, which the uncertainty budget says is the dominant term
    (throat +-10% = 0.114 FFR vs +-0.008 for all numerics).

Resumable: each finished case is appended to <out>/cases.jsonl and skipped on re-run.

    python tools/roundtrip_sweep.py                 # all cases
    python tools/roundtrip_sweep.py --report        # summarise what is already done
"""
import argparse
import hashlib
import itertools
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from roundtrip_test import describe, match, prune, solve, subtree_q_total

PY = sys.executable
OUT = os.path.join(ROOT, "stl", "_sweep")
ROOTS = ("LAD", "LCx", "RCA")


def distinct_trees():
    """The committed trees, de-duplicated by content hash.

    examples/ and generated_trees/ overlap: tree_9 and tree_10 are byte-identical in
    both, so the repo's "17 trees" is 17 files but only 15 distinct cases.
    """
    seen, out = {}, []
    for d in ("examples", "generated_trees"):
        dd = os.path.join(ROOT, d)
        for f in sorted(os.listdir(dd)):
            if not f.endswith(".json"):
                continue
            p = os.path.join(dd, f)
            h = hashlib.sha256(open(p, "rb").read()).hexdigest()[:10]
            if h in seen:
                continue
            seen[h] = p
            out.append((f"{d.split('_')[0]}_{f[:-5]}", p))
    return out


def logical_true(items):
    """Collapse one-child chains into single logical vessels before comparing.

    A vessel with exactly ONE child is a continuation, not a bifurcation: the geometry has
    no branch point there and the STL is one continuous tube, so no extraction algorithm
    can recover the split -- it is the generator's serialisation convention (the `*_d1`
    segments), not anatomy. Scoring against it measures the convention.

    Measured: all 11 cases the sweep reported as "dropped a branch" contain exactly this
    pattern, and the spur-threshold sweep showed the count never recovers at any threshold
    (0.25 behaves like 1.0). Before spur pruning some of them scored 4/4 -- but only
    because spurious stubs happened to cut the conduit near the modelled split, i.e. the
    right count for the wrong reason. The metric was rewarding an artefact.

    Returns [(head, tail, [names in chain])]; FFR is taken at the TAIL's distal end, which
    is where the extracted vessel actually ends.
    """
    kids = {}
    for it in items:
        kids.setdefault(it.get("parent"), []).append(it["name"])
    by = {it["name"]: it for it in items}
    merged_into = {}
    out = []
    for it in items:
        if it["name"] in merged_into:
            continue
        chain = [it["name"]]
        cur = it["name"]
        while len(kids.get(cur, [])) == 1:
            nxt = kids[cur][0]
            chain.append(nxt)
            merged_into[nxt] = it["name"]
            cur = nxt
        out.append((chain[0], chain[-1], chain))
    return [c for c in out if c[0] not in merged_into], by


def spatial_match(truth_path, items, ext_raw):
    """Pair true to extracted vessels by 3D POSITION, not by length.

    Length matching caused three separate false findings in this sweep, the worst being a
    reported "missed severe lesion" on examples_tree_10/RCA. Extraction had actually found
    that throat to within 3% (0.319 mm vs a true 0.330) but placed it in `root_b2`, while
    the matcher paired true RCA_b1 with `root_b1` -- true lengths 32.8/40.0 map badly onto
    extracted 29.3/31.7, because extraction compresses vessels non-uniformly (junction
    margins at one end, skeleton shortfall at the other). Length agreement is therefore not
    evidence of identity.

    tree_to_stl.py writes p0/p1 (the vessel's 3D endpoints, in mm) into <stl>_truth.json,
    and stl_to_tree.py keeps `_centerline_mm`, so the correspondence can be settled
    geometrically. Cost: each true vessel is scored against each extracted centerline by
    mean point-to-segment distance, then the globally best assignment is chosen by brute
    force over permutations (vessel counts here are 3-4).
    """
    truth = {v["name"]: v for v in json.load(open(truth_path))["vessels"]}
    chains, _ = logical_true(items)
    chains = [c for c in chains if c[0] in truth and c[1] in truth]
    tnames = [c[0] for c in chains]
    cl = {e["name"]: np.asarray(e.get("_centerline_mm", []), float) for e in ext_raw}
    enames = [n for n in cl if cl[n].size]
    if not tnames or not enames:
        return None

    def seg_dist(P, a, b):
        ab = b - a
        denom = float(ab @ ab) or 1e-12
        t = np.clip(((P - a) @ ab) / denom, 0.0, 1.0)
        return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)

    cost = np.zeros((len(tnames), len(enames)))
    for i, (head, tail, _members) in enumerate(chains):
        # span the whole chain: head's proximal point to the tail's distal point
        a = np.asarray(truth[head]["p0"], float)
        b = np.asarray(truth[tail]["p1"], float)
        for j, en in enumerate(enames):
            cost[i, j] = float(np.mean(seg_dist(cl[en], a, b)))

    best, order = None, None
    for perm in itertools.permutations(range(len(enames)), min(len(tnames), len(enames))):
        tot = sum(cost[i, perm[i]] for i in range(len(perm)))
        if best is None or tot < best:
            best, order = tot, perm
    chain_of = {c[0]: c[2] for c in chains}
    pairs = [(tnames[i], enames[order[i]]) for i in range(len(order))]
    return pairs, float(best / max(len(order), 1)), chain_of


def run(cmd):
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if r.returncode != 0:
        tail = (r.stderr or r.stdout or "").strip().splitlines()
        raise RuntimeError("; ".join(tail[-3:]) or f"exit {r.returncode}")
    return time.perf_counter() - t0


def one_case(tag, tree_path, sub, reuse=False):
    """Full round trip for one (tree, root). Returns per-vessel rows plus stage timings.

    `reuse` skips the STL synthesis and extraction when their outputs already exist, so a
    pure SCORING change can be re-measured without re-voxelising (~3x cheaper). It must
    not be used after changing stl_to_tree.py.
    """
    stl = os.path.join(OUT, f"{tag}_{sub}.stl")
    ext_json = os.path.join(ROOT, "trees", "_sweep", f"{tag}_{sub}.json")
    os.makedirs(os.path.dirname(ext_json), exist_ok=True)

    if reuse and os.path.exists(stl) and os.path.exists(ext_json):
        t_stl = t_ext = 0.0
    else:
        t_stl = run([PY, os.path.join("tools", "tree_to_stl.py"), tree_path,
                     "--subtree", sub, "--out", stl, "--units", "mm"])
        t_ext = run([PY, os.path.join("tools", "stl_to_tree.py"), stl,
                     "--units", "mm", "--out", ext_json])

    d = json.load(open(tree_path))
    all_items = d["vessels"] if isinstance(d, dict) else d
    items = prune(all_items, sub)
    ext_raw = json.load(open(ext_json))["vessels"]
    ext = [{k: v for k, v in e.items() if not k.startswith("_")} for e in ext_raw]

    tr, er = describe(items), describe(ext)
    # Geometric pairing where the truth file allows it; length matching only as a fallback.
    truth_path = stl[:-4] + "_truth.json"
    sm = spatial_match(truth_path, items, ext_raw) if os.path.exists(truth_path) else None
    if sm is not None:
        pairs, match_dist, chain_of = sm
        match_how = "spatial"
    else:
        pairs, match_dist, match_how = match(tr, er), float("nan"), "length"
        chain_of = {}
    n_logical = len(logical_true(items)[0])
    qt = subtree_q_total(all_items, items)

    tmp = os.path.join(OUT, "_solve")
    os.makedirs(tmp, exist_ok=True)
    t0 = time.perf_counter()
    St = solve(items, f"{tag}_{sub}_true", tmp, qt)
    Se = solve(ext, f"{tag}_{sub}_ext", tmp, qt)
    t_solve = time.perf_counter() - t0

    # Topology agreement decides whether a dFFR means anything. If extraction drops or
    # invents a branch, the length-based pairing starts comparing different vessels and
    # "geometry error" becomes inseparable from "wrong vessel compared" -- measured on
    # examples_tree_1/RCA, where 4 true vessels became 3 and the matcher crossed
    # RCA_b1<->root_b2. So flag it and report those cases separately.
    topo_ok = n_logical == len(ext) == len(pairs)
    rows = []
    for t, e in pairs:
        members = chain_of.get(t, [t])
        tail = members[-1]
        # FFR at the chain's TAIL: that distal point is where the extracted vessel ends.
        dt, de = St["vessels"][tail], Se["vessels"][e]
        rows.append(dict(
            tree=tag, root=sub, true=t, tail=tail, ext=e, topo_ok=topo_ok,
            match_how=match_how, match_dist=match_dist, n_chain=len(members),
            ffr_true=dt["ffr_distal"], ffr_ext=de["ffr_distal"],
            # geometry pooled over the chain, so lengths and throats are comparable
            dr_true=max(tr[n]["dr"] for n in members), dr_ext=er[e]["dr"],
            rmin_true=min(tr[n]["rmin"] for n in members), rmin_ext=er[e]["rmin"],
            L_true=sum(tr[n]["L"] for n in members), L_ext=er[e]["L"],
            n_les_true=sum(len(St["vessels"][n]["stenoses"]) for n in members),
            n_les_ext=len(de["stenoses"])))
    return rows, dict(stl=t_stl, extract=t_ext, solve2=t_solve,
                      n_true=len(items), n_ext=len(ext), n_pairs=len(pairs),
                      topo_ok=topo_ok, match_how=match_how, match_dist=match_dist)


def load_done(path):
    if not os.path.exists(path):
        return {}
    done = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                done[(r["tree"], r["root"])] = r
    return done


def report(done):
    rows = [r for rec in done.values() for r in rec.get("rows", [])]
    fails = [(k, rec["error"]) for k, rec in done.items() if rec.get("error")]
    print(f"\n{'=' * 78}\nSTL PIPELINE ERROR DISTRIBUTION")
    print(f"cases attempted {len(done)}   succeeded {len(done) - len(fails)}   "
          f"failed {len(fails)}   vessels compared {len(rows)}")
    if fails:
        print("\nfailures:")
        for (t, s), e in fails:
            print(f"  {t:22s} {s:4s} {e[:90]}")
    if not rows:
        return

    d = np.array([r["ffr_ext"] - r["ffr_true"] for r in rows])
    ad = np.abs(d)
    les = np.array([r["n_les_true"] > 0 for r in rows])

    def block(name, mask):
        if mask.sum() == 0:
            print(f"\n{name}: none")
            return
        a = ad[mask]
        print(f"\n{name}  (n={mask.sum()})")
        print(f"  mean |dFFR| {a.mean():.4f}   median {np.median(a):.4f}   "
              f"p90 {np.percentile(a, 90):.4f}   max {a.max():.4f}")
        print(f"  bias (signed mean) {d[mask].mean():+.4f}   rms {np.sqrt((d[mask] ** 2).mean()):.4f}")

    how = [r.get("match_how", "length") for r in rows]
    md = np.array([r.get("match_dist", np.nan) for r in rows], float)
    nsp = sum(1 for h in how if h == "spatial")
    print(f"\nPAIRING: {nsp}/{len(rows)} vessels matched SPATIALLY (3D position); "
          f"{len(rows) - nsp} fell back to length")
    if np.isfinite(md).any():
        print(f"  mean point-to-segment distance: median "
              f"{np.nanmedian(md):.3f} mm   max {np.nanmax(md):.3f} mm")
        print("  median is sub-voxel, so typical pairings are unambiguous; a pairing at "
              "the\n  upper end means no extracted vessel corresponds well to the true "
              "one, i.e.\n  extraction dropped or merged a branch -- a PIPELINE failure, "
              "not a matcher one.")

    topo = np.array([r.get("topo_ok", True) for r in rows])
    ncase = len(set((r["tree"], r["root"]) for r in rows))
    ntopo = len(set((r["tree"], r["root"]) for r in rows if r.get("topo_ok", True)))
    print(f"\nTOPOLOGY: {ntopo}/{ncase} cases recovered the right vessel count. "
          f"Only those give a clean dFFR;")
    print("  in the rest, extraction dropped or invented a branch and the pairing "
          "compares different vessels.")

    # Same vessel COUNT does not mean correct PAIRING. examples_tree_10/RCA passed the
    # topology check yet the matcher crossed the two branches: true 0.4358 pairs with ext
    # 0.4426 and true 0.9522 with ext 0.8298, but it reported 0.9522->0.4426 and
    # 0.4358->0.8298, manufacturing the 0.5096 maximum and two of the four 0.80 miscalls.
    # Extraction legitimately shortens vessels at junction margins (median 4%), so a pair
    # whose lengths disagree by >20% is almost certainly not the same vessel -- that is a
    # defect in THIS harness, not in the pipeline, and pooling the two would misattribute
    # harness error to extraction accuracy.
    Lt_ = np.array([r.get("L_true", np.nan) for r in rows], float)
    Le_ = np.array([r.get("L_ext", np.nan) for r in rows], float)
    with np.errstate(invalid="ignore", divide="ignore"):
        lrel = np.abs(Le_ - Lt_) / Lt_
    wm = topo & np.isfinite(lrel) & (lrel < 0.20)

    block("WELL-MATCHED vessels  <-- THE DEFENSIBLE NUMBER", wm)
    block("well-matched, WITH a true lesion (decision-relevant)", wm & les)
    block("topology-matched but pairing suspect (|dL| > 20%)", topo & ~wm)
    block("topology-matched vessels (count only, pairing unchecked)", topo)
    block("topology-matched, WITH a true lesion", topo & les)
    block("topology-matched, no lesion", topo & ~les)
    block("topology-MISMATCHED (pairing unreliable)", ~topo)
    block("ALL vessels pooled (mixes the two; for reference only)",
          np.ones(len(rows), bool))

    # A pair whose lengths disagree badly is probably not the same vessel.
    Lt = np.array([r.get("L_true", np.nan) for r in rows], float)
    Le = np.array([r.get("L_ext", np.nan) for r in rows], float)
    ok = np.isfinite(Lt) & np.isfinite(Le) & (Lt > 0)
    if ok.sum():
        lerr = 100 * np.abs(Le - Lt)[ok] / Lt[ok]
        print(f"\npair length agreement (sanity check on the matcher, n={ok.sum()}): "
              f"median {np.median(lerr):.1f}%   p90 {np.percentile(lerr, 90):.1f}%   "
              f"max {lerr.max():.1f}%")

    # The clinical question is the 0.80 call, not the FFR value. Scored on
    # topology-matched vessels, since elsewhere the compared pair may differ.
    sub = [r for r, k in zip(rows, wm) if k]
    ft = np.array([r["ffr_true"] for r in sub]); fe = np.array([r["ffr_ext"] for r in sub])
    if len(sub):
        agree = (ft <= 0.80) == (fe <= 0.80)
        print(f"\n0.80 threshold agreement (well-matched) {agree.sum()}/{len(sub)} "
              f"({100 * agree.mean():.0f}%)   true positives {(ft <= 0.80).sum()}")
        for r in sub:
            if (r["ffr_true"] <= 0.80) != (r["ffr_ext"] <= 0.80):
                print(f"    MISCALL {r['tree']:22s} {r['root']:4s} {r['true']:10s} "
                      f"true {r['ffr_true']:.4f} -> ext {r['ffr_ext']:.4f}")

    # Throat radius is the dominant budget term; report how well it was recovered.
    m = wm & les & np.array([r["rmin_true"] > 0 for r in rows])
    if m.sum():
        rt = np.array([r["rmin_true"] for r in rows])[m]
        re_ = np.array([r["rmin_ext"] for r in rows])[m]
        pe = 100 * (re_ - rt) / rt
        print(f"\nthroat radius on lesion vessels (n={m.sum()}): "
              f"mean {pe.mean():+.1f}%   mean |err| {np.abs(pe).mean():.1f}%   "
              f"range {pe.min():+.1f}..{pe.max():+.1f}%")

    t = [rec["timing"] for rec in done.values() if rec.get("timing")]
    if t:
        print(f"\nper-case wall time (n={len(t)}):")
        for k, lbl in (("stl", "tree->STL"), ("extract", "STL->tree"),
                       ("solve2", "2 solves (true+ext)")):
            v = np.array([x[k] for x in t])
            print(f"  {lbl:22s} median {np.median(v):6.1f} s   max {v.max():6.1f} s")
        tot = np.array([x["stl"] + x["extract"] + x["solve2"] for x in t])
        print(f"  {'TOTAL per case':22s} median {np.median(tot):6.1f} s")
        print("  note: one FFR result needs STL->tree + ONE solve, i.e. about half of"
              " the 2-solve figure")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", action="store_true", help="summarise cached cases only")
    ap.add_argument("--reuse-extraction", action="store_true",
                    help="re-solve and re-score using the STL/tree files already on disk. "
                         "For SCORING changes only -- never after editing stl_to_tree.py")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cache = os.path.join(a.out, "cases.jsonl")
    done = load_done(cache)

    if a.report:
        report(done)
        return 0

    trees = distinct_trees()
    todo = [(tag, p, s) for tag, p in trees for s in ROOTS if (tag, s) not in done]
    print(f"{len(trees)} distinct trees x {len(ROOTS)} roots = {len(trees) * len(ROOTS)} cases; "
          f"{len(done)} cached, {len(todo)} to run", flush=True)

    for i, (tag, p, s) in enumerate(todo, 1):
        t0 = time.perf_counter()
        rec = dict(tree=tag, root=s)
        try:
            rows, timing = one_case(tag, p, s, reuse=a.reuse_extraction)
            rec.update(rows=rows, timing=timing)
            worst = max(abs(r["ffr_ext"] - r["ffr_true"]) for r in rows)
            print(f"[{i}/{len(todo)}] {tag:22s} {s:4s} ok  "
                  f"{timing['n_pairs']} pairs  max|dFFR| {worst:.4f}  "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
        except Exception as exc:                       # keep going; a failure IS a result
            rec["error"] = f"{type(exc).__name__}: {exc}"
            print(f"[{i}/{len(todo)}] {tag:22s} {s:4s} FAIL  {rec['error'][:80]}  "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
        with open(cache, "a") as f:
            f.write(json.dumps(rec) + "\n")
        done[(tag, s)] = rec

    report(done)
    return 0


if __name__ == "__main__":
    sys.exit(main())
