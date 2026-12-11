"""Analytical checks of the idealisation switches in ops_builder (no case data):

    end releases (R2.2) and automatic constraints (R2.3).

    pytest tests/test_idealisation.py

Beam: E I, length L, along X. Released end(s) as stated per test.
  release, pinned-pinned, moment M at the free-rotation end:  theta = M L / (3 E I)
  spring gamma at the far end:  k = 3 gamma E I / ((1 - gamma) L)
      M = theta (E I / L) (4 - 4 (E I/L) / (4 E I/L + k))     (gamma = 0.5 -> 24/7)
  reduced_I: I x i_factor on the whole member, both ends connected
  two cantilevers meeting at a node released in bending on both sides:
      node rotation singular without stabiliser; tip load P -> P / (2 * 3 E I / L^3)
"""
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aoir.fea import ops_builder as ob  # noqa: E402

E, A, I, J, L = 2.1e11, 1.0e-2, 1.0e-5, 2.0e-5, 4.0
FREE = [0, 0, 0, 0, 0, 0]
PIN = [0, 0, 0, 0, 1, 1]


def _el(eid, ni, nj, rel_i, rel_j, **extra):
    return {"id": eid, "element_type": "frame", "node_i": ni, "node_j": nj, "angle": 0.0,
            "releases": {"i": list(rel_i), "j": list(rel_j)}, "E": E, "material": "steel",
            "Area": A, "I33": I, "I22": I, "J": J, **extra}


def _model(nodes, elements, supports, end_release=None):
    m = {"nodes": [{"node_id": k, "coord": c} for k, c in nodes.items()],
         "elements": elements, "supports": supports, "diaphragms": [], "nodal_mass": {}}
    if end_release:
        m["analysis"] = {"end_release": end_release}
    return m


def _static(load_node, load):
    ops = ob.ops
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(load_node, *load)
    ops.constraints("Transformation")
    ops.numberer("RCM")
    ops.system("BandGeneral")
    ops.integrator("LoadControl", 1.0)
    ops.algorithm("Linear")
    ops.analysis("Static")
    assert ops.analyze(1) == 0


def _rotation_far_end(rel_i, er=None, **extra):
    """node 1 fully fixed, node 2 translations fixed; moment Mz at node 2."""
    m = _model({1: [0, 0, 0], 2: [L, 0, 0]}, [_el(1, 1, 2, rel_i, FREE, **extra)],
               [{"node_id": 1, "fix": [1] * 6}, {"node_id": 2, "fix": [1, 1, 1, 1, 1, 0]}], er)
    ob.build(m)
    _static(2, [0, 0, 0, 0, 0, 1000.0])
    th = ob.ops.nodeDisp(2, 6)
    ob.ops.wipe()
    return th


def test_fixed_reference():
    assert _rotation_far_end(FREE) == pytest.approx(1000 * L / (4 * E * I), rel=1e-9)


def test_release_exact():
    th = _rotation_far_end(PIN, {"model": "release"})
    assert th == pytest.approx(1000 * L / (3 * E * I), rel=1e-9)


@pytest.mark.parametrize("gamma", [0.25, 0.5, 0.75])
def test_spring_fixity(gamma):
    k = 3 * gamma * E * I / ((1 - gamma) * L)
    S = (E * I / L) * (4 - 4 * (E * I / L) / (4 * E * I / L + k))
    th = _rotation_far_end(PIN, {"model": "spring", "fixity": gamma})
    assert th == pytest.approx(1000 / S, rel=1e-6)


def test_spring_limits():
    th0 = _rotation_far_end(PIN, {"model": "spring", "fixity": 0.0})
    th1 = _rotation_far_end(PIN, {"model": "spring", "fixity": 0.999999})
    assert th0 == pytest.approx(1000 * L / (3 * E * I), rel=1e-6)
    assert th1 == pytest.approx(1000 * L / (4 * E * I), rel=1e-3)


def test_reduced_I_default_unchanged():
    # no end_release block -> reduced_I, I x 0.05 on the whole member, ends connected
    f = ob.DEFAULT_RELEASE_I_FACTOR
    assert _rotation_far_end(PIN) == pytest.approx(1000 * L / (4 * E * I * f), rel=1e-9)


def test_per_element_override_and_forced():
    m = _model({1: [0, 0, 0], 2: [L, 0, 0]}, [_el(1, 1, 2, PIN, FREE, release_model="release")],
               [{"node_id": 1, "fix": [1] * 6}, {"node_id": 2, "fix": [1, 1, 1, 1, 1, 0]}])
    ob.build(m)
    _static(2, [0, 0, 0, 0, 0, 1000.0])
    assert ob.ops.nodeDisp(2, 6) == pytest.approx(1000 * L / (3 * E * I), rel=1e-9)
    ob.ops.wipe()
    ob.build(m, end_release={"model": "reduced_I"})        # forced wins over the element
    _static(2, [0, 0, 0, 0, 0, 1000.0])
    assert ob.ops.nodeDisp(2, 6) == pytest.approx(1000 * L / (4 * E * I * 0.05), rel=1e-9)
    ob.ops.wipe()


@pytest.mark.parametrize("er", [{"model": "release"}, {"model": "spring", "fixity": 0.0}])
def test_stabiliser_two_cantilevers(er):
    m = _model({1: [0, 0, 0], 2: [L, 0, 0], 3: [2 * L, 0, 0]},
               [_el(1, 1, 2, FREE, PIN), _el(2, 2, 3, PIN, FREE)],
               [{"node_id": 1, "fix": [1] * 6}, {"node_id": 3, "fix": [1] * 6}], er)
    info = ob.build(m)
    assert info["stabilised_nodes"] == [2]
    _static(2, [0, -1000.0, 0, 0, 0, 0])
    assert ob.ops.nodeDisp(2, 2) == pytest.approx(-1000 / (2 * 3 * E * I / L ** 3), rel=1e-5)
    ob.ops.wipe()


def test_fixity_to_k():
    assert ob.fixity_to_k(0.0, E, I, L) == 0.0
    assert math.isinf(ob.fixity_to_k(1.0, E, I, L))
    assert ob.fixity_to_k(0.5, E, I, L) == pytest.approx(3 * E * I / L)


# ── automatic constraints (R2.3) ─────────────────────────────────────────────
def _portal():
    """two fixed-base columns + beam; rigid diaphragm, mass only on the master."""
    H = 3.0
    m = _model({1: [0, 0, 0], 2: [L, 0, 0], 3: [0, 0, H], 4: [L, 0, H]},
               [_el(1, 1, 3, FREE, FREE), _el(2, 2, 4, FREE, FREE), _el(3, 3, 4, FREE, FREE)],
               [{"node_id": 1, "fix": [1] * 6}, {"node_id": 2, "fix": [1] * 6}])
    m["diaphragms"] = [{"name": "D1", "master": 3, "slaves": [4]}]
    m["nodal_mass"] = {"3": {"mx": 1000.0, "my": 1000.0, "mz": 1000.0, "mrz": 100.0}}
    return m


@pytest.mark.parametrize("rule,dofs", [("pin", ["UZ", "RX", "RY"]), ("pin_uz", ["UZ"]),
                                       ("pin_rot", ["RX", "RY"]), ("free", None)])
def test_massless_floor_node_rules(rule, dofs):
    info = ob.build(_portal(), auto_constraints={"massless_floor_nodes": rule})
    f, _ = ob.eigen(2)
    ob.ops.wipe()
    got = [a for a in info["auto_constraints"] if a["rule"] == "massless_floor_node"]
    if dofs is None:
        assert got == []
    else:
        assert [a["node"] for a in got] == [4] and got[0]["dofs"] == dofs
    assert info["constraint_settings"]["massless_floor_nodes"] == rule
    assert all(x > 0 for x in f)


def test_default_is_pin_and_model_setting():
    m = _portal()
    assert ob.build(m)["constraint_settings"]["massless_floor_nodes"] == "pin"
    ob.ops.wipe()
    m["analysis"] = {"auto_constraints": {"massless_floor_nodes": "free"}}
    assert ob.build(m)["constraint_settings"]["massless_floor_nodes"] == "free"
    ob.ops.wipe()
    with pytest.raises(ValueError):
        ob.build(m, auto_constraints={"massless_floor_nodes": "bogus"})
