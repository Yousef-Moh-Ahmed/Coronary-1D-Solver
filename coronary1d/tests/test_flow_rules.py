"""Flow rules that set the total coronary flow (windkessel.py). Pure arithmetic: fast."""
import json
import os
import subprocess
import sys

import pytest

from coronary1d.windkessel import (CO_CFR, CO_FRACTION, CO_SHARE,
                                   rest_flow_from_cardiac_output, root_side)

HERE = os.path.dirname(os.path.abspath(__file__))


def _tree(*roots):
    items = []
    for r in roots:
        items += [dict(name=r, parent=None), dict(name=r + "_a", parent=r),
                  dict(name=r + "_b", parent=r)]
    return items


def test_root_side_names():
    assert root_side("LM") == root_side("LAD_prox") == root_side("LCx") == "left"
    assert root_side("RCA") == root_side("RCA_prox") == "right"
    assert root_side("Tree1_Root") is None


def test_both_trees_get_the_whole_coronary_flow():
    q, _ = rest_flow_from_cardiac_output(_tree("LM", "RCA_prox"), co_l_min=5.0)
    assert q == pytest.approx(CO_FRACTION * 5000 / 60)          # 3.75 mL/s
    # two unnamed roots are taken as the two trees
    q2, _ = rest_flow_from_cardiac_output(_tree("Tree1_Root", "Tree2_Root"), co_l_min=5.0)
    assert q2 == pytest.approx(q)


def test_single_tree_gets_its_dominance_share():
    whole = CO_FRACTION * 6000 / 60
    for dom in CO_SHARE:
        ql, _ = rest_flow_from_cardiac_output(_tree("LM"), co_l_min=6.0, dominance=dom)
        qr, _ = rest_flow_from_cardiac_output(_tree("RCA"), co_l_min=6.0, dominance=dom)
        assert ql == pytest.approx(whole * CO_SHARE[dom]["left"])
        assert qr == pytest.approx(whole * CO_SHARE[dom]["right"])
        assert ql + qr == pytest.approx(whole)                 # shares add to one


def test_flow_scales_with_cardiac_output():
    a, _ = rest_flow_from_cardiac_output(_tree("LM"), co_l_min=4.0)
    b, _ = rest_flow_from_cardiac_output(_tree("LM"), co_l_min=8.0)
    assert b == pytest.approx(2 * a)


def test_lone_unnamed_root_is_refused():
    with pytest.raises(ValueError, match="unnamed root"):
        rest_flow_from_cardiac_output(_tree("Tree1_Root"))


def test_cfr_is_the_papers_value():
    assert CO_CFR == pytest.approx(2.6)


def test_solve_native_refuses_two_flow_rules(tmp_path):
    exe = os.path.join(HERE, "..", "..", "coronary1d_rs", "solve_native.py")
    if not os.path.exists(exe):
        pytest.skip("coronary1d_rs not beside this project")
    tree = tmp_path / "t.json"
    tree.write_text(json.dumps({"vessels": [dict(name="LM", parent=None, length_cm=2.0,
                                                 r0_cm=0.2, r_end_cm=0.18)]}))
    r = subprocess.run([sys.executable, exe, str(tree), "--flow-from-calibre",
                        "--flow-from-co"], capture_output=True, text=True)
    assert r.returncode == 2 and "give one" in r.stderr


@pytest.mark.parametrize("exe", [os.path.join(HERE, "..", "..", "coronary1d_rs",
                                              "solve_native.py"),
                                 os.path.join(HERE, "..", "tools", "solve_extracted.py")])
def test_co_rule_refused_with_kim_outlet_rule(exe, tmp_path):
    """The Kim rule computes its own flow; --flow-from-co would also change its hyperemia."""
    tree = tmp_path / "t.json"
    tree.write_text(json.dumps({"vessels": [dict(name="LM", parent=None, length_cm=2.0,
                                                 r0_cm=0.2, r_end_cm=0.18)]}))
    r = subprocess.run([sys.executable, exe, str(tree), "--flow-from-co",
                        "--outlet-rule", "ansys_kim2010"], capture_output=True, text=True)
    assert r.returncode == 2 and "ansys_kim2010" in r.stderr, r.stderr
