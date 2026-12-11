"""
gravity.py — the physical gravity load case for the cross-solver check (R1.4).

Same load model as aoir/fea/static_basic.py (element self-weight at the member
ends + floor mass M*g on the floor nodes), on the model ops_builder builds with
gravity=True (UZ live at mass-less floor nodes, no modal lumped mass).

    loads(model, built)      -> {node: Fz [N, positive down]} without supports
    solve(model, built, P)   -> OpenSees reference: total reaction, joint
                                displacements, reactions per restrained joint
    write_reference(path, ...) <stem>_ops_static.json for compare_solvers.py
"""

import json
import os

from aoir.fea import ops_builder as ob
from aoir.fea.static_basic import gravity_node_loads

ops = ob.ops


def loads(model, built):
    node_Fz, sw, fl = gravity_node_loads(model, built)
    sup = set(built["support_ids"])
    P = {n: w for n, w in node_Fz.items() if n not in sup and abs(w) > 0}
    return P, sw, fl


def solve(built, P):
    """apply P (N, down) to the domain just built and solve linear static."""
    ops.timeSeries("Constant", 1)
    ops.pattern("Plain", 1, 1)
    for n, w in P.items():
        ops.load(n, 0.0, 0.0, -w, 0.0, 0.0, 0.0)
    ops.system("BandGeneral")
    ops.numberer("RCM")
    ops.constraints("Transformation")
    ops.integrator("LoadControl", 1.0)
    ops.algorithm("Linear")
    ops.analysis("Static")
    if ops.analyze(1) != 0:
        raise RuntimeError("OpenSees gravity analysis failed")
    ops.reactions()
    spring_nodes = set(built["spring_nodes"])
    joints = [n for n in ops.getNodeTags() if n not in spring_nodes]
    disp = {str(n): [float(v) for v in ops.nodeDisp(n)[:6]] for n in joints}
    reac, tot = {}, [0.0] * 6
    for n in ops.getFixedNodes():
        R = [float(v) for v in ops.nodeReaction(n)[:6]]
        reac[str(n)] = R
        for k in range(6):
            tot[k] += R[k]
    return {"applied_N": sum(P.values()), "total_reaction_N": tot,
            "disp": disp, "reactions": reac}


def write_reference(path, model_path, res, sw, fl):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"model": os.path.basename(model_path), "case": "GRAV",
                   "self_weight_N": sw, "floor_N": fl, **res}, fh)
