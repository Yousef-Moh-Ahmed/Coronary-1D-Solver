"""
Coronary tree generator v2
--------------------------
Generates JSON coronary trees matching the topology and radius-profile format
of the supplied tree_2.json and tree_3.json examples.

Default topology:
    LAD  -> LAD_b1, LAD_b2
    LCx  -> LCx_b1, LCx_b2
    RCA  -> RCA_b1, RCA_b2
    Optional one distal branch (e.g. LCx_b2_d1) from selected first-order branches.

Each vessel contains:
    name, parent, length_cm, r0_cm, radius_profile_cm, r_end_cm, stenosis

Units: cm. Radius profiles contain 200 samples by default.
"""

import argparse
import json
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------
# PARAMETERS — chosen to reproduce the supplied example-tree scale
# ---------------------------------------------------------------------

ROOT_NAMES = ("LAD", "LCx", "RCA")

N_POINTS = 200
LENGTH_RANGE_CM = (1.5, 4.0)
ROOT_RADIUS_RANGE_CM = (0.15, 0.35)

# Linear background taper: radius change in cm per cm of vessel length.
TAPER_SLOPE_RANGE = (-0.02, 0.01)

# Murray bifurcation exponent, consistent with the range used in the
# original generator.
MURRAY_EXPONENT_RANGE = (2.1, 2.7)
FLOW_SPLIT_RANGE = (0.40, 0.60)

# Keep the occasional third-generation branch seen in tree_2.
DISTAL_BRANCH_PROBABILITY = 0.15
DISTAL_RADIUS_RATIO_RANGE = (0.68, 0.82)

# Stenosis severity is the maximum fractional radius reduction.
# Raised so that lesions can actually reach FFR < 0.8 under hyperemia:
#   mild   -> ~0.80-0.95 FFR (mostly negative labels)
#   severe -> ~0.45-0.80 FFR (hemodynamically significant)
MILD_SEVERITY_RANGE = (0.35, 0.55)
SEVERE_SEVERITY_RANGE = (0.62, 0.82)
SEVERE_FRACTION_MIXED = 0.70   # share of lesions drawn from the severe range in 'mixed' mode

# Gaussian stenosis width (fraction of vessel length), drawn per lesion.
# Longer lesions add viscous loss, so FFR drops further at the same severity.
STENOSIS_SIGMA_FRACTION_RANGE = (0.06, 0.10)


# ---------------------------------------------------------------------
# BASIC GEOMETRY
# ---------------------------------------------------------------------

def sample_length(rng):
    return float(np.round(rng.uniform(*LENGTH_RANGE_CM), 2))


def generate_background_radius(r0, length, rng):
    """Generate a gently tapered, non-stenosed vessel radius profile."""
    x = np.linspace(0.0, length, N_POINTS)
    slope = rng.uniform(*TAPER_SLOPE_RANGE)

    # Prevent unrealistic small or negative radii.
    radius = np.maximum(r0 + slope * x, 0.05)
    return x, radius


def paired_murray_radii(parent_end_radius, rng):
    """
    Calculate both daughter radii together:
        r_parent**n = r_child1**n + r_child2**n

    The same exponent and flow split are used for the pair.
    """
    exponent = rng.uniform(*MURRAY_EXPONENT_RANGE)
    flow_fraction_1 = rng.uniform(*FLOW_SPLIT_RANGE)
    flow_fraction_2 = 1.0 - flow_fraction_1

    r1 = parent_end_radius * flow_fraction_1 ** (1.0 / exponent)
    r2 = parent_end_radius * flow_fraction_2 ** (1.0 / exponent)
    return float(r1), float(r2)


def smooth_child_profile(radius_profile, parent_end_radius):
    """
    Apply a gentle exponential transition to a daughter-vessel profile.
    The daughter starts below the parent terminal radius and approaches
    its background taper smoothly.
    """
    n = len(radius_profile)
    u = np.linspace(0.0, 1.0, n)

    child_start = min(float(radius_profile[0]), parent_end_radius * 0.88)
    decay = 1.0 - np.exp(-u / 0.18)

    smoothed = child_start + (radius_profile - child_start) * decay
    return np.maximum(smoothed, 0.05)


# ---------------------------------------------------------------------
# STENOSIS
# ---------------------------------------------------------------------

def apply_stenosis(radius_profile, length, severity, rng):
    """
    Apply one smooth, localized Gaussian stenosis.

    severity=0.50 means a maximum 50% reduction in radius at the
    stenosis centre (not a 50% area reduction).
    """
    x = np.linspace(0.0, length, len(radius_profile))

    # Keep the lesion away from the very beginning/end of the vessel.
    center_fraction = rng.uniform(0.35, 0.65)
    center = center_fraction * length
    sigma = rng.uniform(*STENOSIS_SIGMA_FRACTION_RANGE) * length

    gaussian = np.exp(-0.5 * ((x - center) / sigma) ** 2)
    factor = 1.0 - severity * gaussian

    return np.maximum(radius_profile * factor, 0.03)


# ---------------------------------------------------------------------
# VESSEL CONSTRUCTION
# ---------------------------------------------------------------------

def make_vessel(
    name,
    parent,
    length,
    r0,
    parent_end_radius,
    stenosis_severity,
    rng,
):
    """Build one vessel using the same JSON field names as the examples."""
    _, radius = generate_background_radius(r0, length, rng)

    if parent is not None:
        radius = smooth_child_profile(radius, parent_end_radius)

    stenosis = None
    if stenosis_severity is not None:
        radius = apply_stenosis(
            radius, length, stenosis_severity, rng
        )
        stenosis = {"severity": float(stenosis_severity)}

    return {
        "name": str(name),
        "parent": parent,
        "length_cm": float(length),
        "r0_cm": float(r0),
        "radius_profile_cm": [float(v) for v in radius],
        "r_end_cm": float(radius[-1]),
        "stenosis": stenosis,
    }


# ---------------------------------------------------------------------
# DISEASE ASSIGNMENT
# ---------------------------------------------------------------------

def choose_disease(rng, disease_mode):
    """
    Return a list of stenosis severities for the six first-order branches.

    Modes:
      mixed  : variable disease burden, including healthy trees
      healthy: no stenoses
      mild   : 1–3 mild stenoses
      severe : 1–3 moderate/severe stenoses
    """
    if disease_mode == "healthy":
        return []

    if disease_mode == "mild":
        count = int(rng.integers(1, 4))
        return [
            float(rng.uniform(*MILD_SEVERITY_RANGE))
            for _ in range(count)
        ]

    if disease_mode == "severe":
        count = int(rng.integers(1, 4))
        return [
            float(rng.uniform(*SEVERE_SEVERITY_RANGE))
            for _ in range(count)
        ]

    # Mixed mode: some healthy trees, otherwise 1–3 diseased branches.
    if rng.random() < 0.18:
        return []

    count = int(rng.choice([1, 2, 3], p=[0.30, 0.45, 0.25]))
    severities = []
    for _ in range(count):
        if rng.random() > SEVERE_FRACTION_MIXED:
            value = rng.uniform(*MILD_SEVERITY_RANGE)
        else:
            value = rng.uniform(*SEVERE_SEVERITY_RANGE)
        severities.append(float(value))
    return severities


# ---------------------------------------------------------------------
# TREE GENERATION
# ---------------------------------------------------------------------

def generate_tree(tree_id, rng, disease_mode="mixed"):
    vessels = []
    terminal_radii = {}

    # 1) Main vessels: LAD, LCx and RCA.
    for root_name in ROOT_NAMES:
        root_length = sample_length(rng)
        root_r0 = float(rng.uniform(*ROOT_RADIUS_RANGE_CM))

        root = make_vessel(
            name=root_name,
            parent=None,
            length=root_length,
            r0=root_r0,
            parent_end_radius=None,
            stenosis_severity=None,
            rng=rng,
        )
        vessels.append(root)
        terminal_radii[root_name] = root["r_end_cm"]

    # 2) Exactly two first-order branches from each main vessel.
    branch_specs = []
    for root_name in ROOT_NAMES:
        r1, r2 = paired_murray_radii(terminal_radii[root_name], rng)
        branch_specs.extend([
            (root_name, f"{root_name}_b1", r1),
            (root_name, f"{root_name}_b2", r2),
        ])

    # Randomly assign the selected stenosis severities to first-order branches.
    severities = choose_disease(rng, disease_mode)
    selected_slots = set()
    if severities:
        selected_slots = set(
            int(i) for i in rng.choice(
                len(branch_specs),
                size=len(severities),
                replace=False,
            )
        )

    severity_by_slot = {}
    for slot, severity in zip(sorted(selected_slots), severities):
        severity_by_slot[slot] = severity

    first_order_terminal_radii = []

    for slot, (root_name, branch_name, branch_r0) in enumerate(branch_specs):
        parent_end = terminal_radii[root_name]
        length = sample_length(rng)

        branch = make_vessel(
            name=branch_name,
            parent=root_name,
            length=length,
            r0=branch_r0,
            parent_end_radius=parent_end,
            stenosis_severity=severity_by_slot.get(slot),
            rng=rng,
        )
        vessels.append(branch)
        terminal_radii[branch_name] = branch["r_end_cm"]
        first_order_terminal_radii.append((branch_name, branch["r_end_cm"]))

    # 3) Occasionally add one distal branch to a first-order branch.
    # This reproduces entries such as LCx_b2_d1 in tree_2.json.
    # A stenosed branch is kept terminal: a thin distal child would starve it of
    # flow (Murray split ~ r^n), leaving ~0 pressure drop across the lesion.
    stenosed_names = {v["name"] for v in vessels if v["stenosis"] is not None}
    for branch_name, branch_end_radius in first_order_terminal_radii:
        if rng.random() >= DISTAL_BRANCH_PROBABILITY:
            continue
        if branch_name in stenosed_names:
            continue

        distal_name = f"{branch_name}_d1"
        distal_length = sample_length(rng)
        distal_r0 = branch_end_radius * rng.uniform(
            *DISTAL_RADIUS_RATIO_RANGE
        )

        distal = make_vessel(
            name=distal_name,
            parent=branch_name,
            length=distal_length,
            r0=distal_r0,
            parent_end_radius=branch_end_radius,
            stenosis_severity=None,
            rng=rng,
        )
        vessels.append(distal)

    return {"vessels": vessels}


# ---------------------------------------------------------------------
# VALIDATION AND OUTPUT
# ---------------------------------------------------------------------

def validate_tree(tree):
    vessels = tree["vessels"]
    names = [v["name"] for v in vessels]

    if len(names) != len(set(names)):
        raise ValueError("Duplicate vessel names found.")

    name_set = set(names)
    for vessel in vessels:
        if vessel["parent"] is not None and vessel["parent"] not in name_set:
            raise ValueError(
                f"Missing parent {vessel['parent']} for {vessel['name']}"
            )

        profile = vessel["radius_profile_cm"]
        if len(profile) != N_POINTS:
            raise ValueError(
                f"{vessel['name']} has {len(profile)} points; expected {N_POINTS}"
            )
        if any((not np.isfinite(r)) or r <= 0 for r in profile):
            raise ValueError(f"Invalid radius in {vessel['name']}")
        if not np.isclose(profile[-1], vessel["r_end_cm"], rtol=1e-7):
            raise ValueError(f"r_end_cm mismatch in {vessel['name']}")

    roots = [v for v in vessels if v["parent"] is None]
    if [v["name"] for v in roots] != list(ROOT_NAMES):
        raise ValueError("Expected root vessels LAD, LCx and RCA in that order.")

    for root_name in ROOT_NAMES:
        children = [v for v in vessels if v["parent"] == root_name]
        if len(children) != 2:
            raise ValueError(f"{root_name} must have exactly two first-order branches.")


def generate_dataset(count, output_dir, seed=None, disease_mode="mixed"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    for tree_id in range(1, count + 1):
        tree = generate_tree(tree_id, rng, disease_mode)
        validate_tree(tree)

        output_path = output_dir / f"tree_{tree_id}.json"
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(tree, f, indent=4)

        stenosed = [
            v["name"] for v in tree["vessels"]
            if v["stenosis"] is not None
        ]
        print(
            f"Tree {tree_id:04d}: "
            f"{len(tree['vessels'])} vessels | "
            f"{len(stenosed)} stenoses | "
            f"saved: {output_path}"
        )

    print(f"\nFinished. JSON files are in: {output_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate coronary trees matching the supplied JSON examples."
    )
    parser.add_argument(
        "--count", type=int, default=10,
        help="Number of trees to generate (default: 10)."
    )
    parser.add_argument(
        "--output", type=str, default="generated_trees",
        help="Output directory (default: ./generated_trees)."
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Optional random seed for reproducible generation."
    )
    parser.add_argument(
        "--disease-mode",
        choices=("mixed", "healthy", "mild", "severe"),
        default="mixed",
        help="Stenosis distribution to generate (default: mixed)."
    )
    args = parser.parse_args()

    if args.count < 1:
        parser.error("--count must be at least 1.")

    generate_dataset(
        count=args.count,
        output_dir=args.output,
        seed=args.seed,
        disease_mode=args.disease_mode,
    )


if __name__ == "__main__":
    main()
