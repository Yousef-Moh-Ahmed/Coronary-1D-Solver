"""Tree JSON validation.

The positive case matters as much as the negative ones: validate_tree runs on every
load, so a rule that is too strict breaks the committed corpus.
"""
import glob
import json
import os
import re

import pytest

from coronary1d.geometry import validate_tree

from conftest import REPO

ALL_TREES = sorted(glob.glob(os.path.join(REPO, "examples", "*.json"))) + \
            sorted(glob.glob(os.path.join(REPO, "generated_trees", "*.json")))


def good():
    return [
        dict(name="A", parent=None, length_cm=3.0, r0_cm=0.2, r_end_cm=0.18),
        dict(name="B", parent="A", length_cm=2.0, r0_cm=0.15, r_end_cm=0.13),
    ]


@pytest.mark.parametrize("path", ALL_TREES, ids=lambda p: os.path.basename(p))
def test_committed_trees_all_validate(path):
    d = json.load(open(path))
    items = d["vessels"] if isinstance(d, dict) else d
    roots = validate_tree(items, source=os.path.basename(path))
    assert roots, "expected at least one root vessel"


def test_accepts_multiple_roots():
    """LAD / LCx / RCA are three independent ostia — not an error."""
    items = good() + [dict(name="C", parent=None, length_cm=2.5, r0_cm=0.2)]
    assert sorted(validate_tree(items)) == ["A", "C"]


def test_accepts_radius_profile():
    items = [dict(name="A", parent=None, length_cm=3.0,
                  radius_profile_cm=[0.2, 0.19, 0.18])]
    assert validate_tree(items) == ["A"]


@pytest.mark.parametrize("mutate, expect", [
    (lambda v: v[0].pop("name"), "non-empty string 'name'"),
    (lambda v: v[0].update(length_cm=0), "'length_cm' must be a positive number"),
    (lambda v: v[0].update(length_cm="3"), "'length_cm' must be a positive number"),
    (lambda v: v[1].update(parent="nope"), "not defined"),
    (lambda v: v[1].update(name="A"), "duplicate vessel names"),
    (lambda v: v[0].pop("r0_cm"), "either 'radius_profile_cm' or 'r0_cm'"),
    (lambda v: v[0].update(r0_cm=-0.2), "'r0_cm' must be a positive number"),
    (lambda v: v[0].update(radius_profile_cm=[0.2]), ">= 2 samples"),
    (lambda v: v[0].update(radius_profile_cm=[0.2, 0.0, 0.1]), "non-positive"),
    (lambda v: v[0].update(stenosis=dict(severity=1.0)), "'severity' must be in [0, 1)"),
    (lambda v: v[0].update(stenosis=dict(severity=0.5, position=2.0)), "'position' must be in [0, 1]"),
    (lambda v: v[0].update(stenosis=dict(severity=0.5, length_cm=0)), "stenosis 'length_cm' must be positive"),
])
def test_rejects_malformed(mutate, expect):
    items = good()
    mutate(items)
    with pytest.raises(ValueError, match=re.escape(expect)):
        validate_tree(items)


def test_rejects_parent_cycle():
    items = good()
    items[0]["parent"] = "B"          # A -> B -> A, so no root exists
    with pytest.raises(ValueError, match="cyclic|cycle"):
        validate_tree(items)


def test_rejects_cycle_with_a_root_present():
    items = good() + [
        dict(name="C", parent="D", length_cm=2.0, r0_cm=0.1),
        dict(name="D", parent="C", length_cm=2.0, r0_cm=0.1),
    ]
    with pytest.raises(ValueError, match="parent cycle"):
        validate_tree(items)


def test_rejects_empty():
    with pytest.raises(ValueError, match="non-empty list"):
        validate_tree([])
