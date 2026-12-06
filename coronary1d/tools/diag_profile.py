"""Where does the solve time actually go?  PLAN.md Step 8 (scoped).

Step 8 proper -- the JAX port -- is gated on Step 7 demanding 10^3-10^4 solves, and that
demand does not exist (Step 7 has no oracle to fit against). What is still worth knowing
before ever committing to a rewrite is the cost BREAKDOWN, because it decides whether a
rewrite is even the right tool:

  - time dominated by the vectorised interior update  -> numpy is already near the metal,
    and only a different execution model (JAX/C) helps;
  - time dominated by per-vessel Python overhead (boundary scalar solves, junction
    Newton, dict lookups) -> a rewrite is not needed, the loop structure is the problem.

    python tools/diag_profile.py [tree_44]
"""
import cProfile
import io
import os
import pstats
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from coronary1d import Params, load_tree, run_case


def main():
    tree = sys.argv[1] if len(sys.argv) > 1 else "tree_44"
    path = os.path.join(ROOT, "examples", f"{tree}.json")

    par = Params(flow_exponent=2.7)
    V = load_tree(path, par)
    print(f"{tree}: {len(V)} vessels")

    t0 = time.perf_counter()
    pr = cProfile.Profile()
    pr.enable()
    run_case(V, par, q_total=6.05e-6, do_rest=False, verbose=False)
    pr.disable()
    wall = time.perf_counter() - t0
    print(f"hyperemic solve: {wall:.1f} s wall\n")

    buf = io.StringIO()
    st = pstats.Stats(pr, stream=buf).sort_stats("tottime")
    st.print_stats(18)
    # Keep only the table rows; the header repeats what we already printed.
    for line in buf.getvalue().splitlines():
        if "coronary1d" in line or "{" in line or "ncalls" in line:
            print(line.rstrip())

    print("\ninterpretation:")
    print("  numpy ufuncs high in tottime      -> array work dominates; needs JAX/C")
    print("  solver.py Python frames dominate  -> per-cell/per-vessel overhead; the loop")
    print("                                       structure is the problem, not numpy")


if __name__ == "__main__":
    sys.exit(main())
