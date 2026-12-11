"""
static_basic.py — Gravity Equilibrium Check

Verifies the model carries its own weight: total applied gravity (element
self-weight + floor loads) must equal the sum of vertical support reactions.

Reads  : <case>/data/fea/fea_basic.json
Writes : <case>/data/fea/static_check.json

WHY THIS BUILDS ITS OWN LOADS
-----------------------------
The modal model lumps ~81% of the mass at three synthetic diaphragm master
nodes at the floor mass centres. Those masters attach to no element and are
UZ-pinned, so that lumped mass has no vertical load path — using it for a
gravity check is meaningless (it gave an 83% equilibrium error).

A gravity check needs a PHYSICAL vertical load model, which fea_basic.json
supports:
  * element self-weight = rho * A * L * g, split half to each end node
  * floor loads         = each diaphragm's stored floor mass M, applied at the
                          REAL floor nodes (diaphragm slaves), not the synthetic
                          master

Structure (nodes, elements, supports, diaphragms, base springs) is still built
through ops_builder.build(..., gravity=True), keeping parity with the modal
model. gravity=True keeps UZ live so load can reach ground AND skips the modal
lumped nodal_mass, since this script supplies its own loads.
"""

import json
import os
import sys

import openseespy.opensees as ops

from aoir import paths
from aoir.fea import ops_builder

FEA_FILE = paths.FEA_BASIC
OUT_DIR  = paths.FEA_DIR

TOL_EQUIL = 0.02
G         = 9.81


def gravity_node_loads(model, built):
    """Vertical nodal loads of the physical gravity model (N, positive down):
    element self-weight split to the two end nodes + each diaphragm's floor
    mass M*g shared by its real floor nodes. `built` = ops_builder.build(...,
    gravity=True). Returns (node_Fz, self_weight_total, floor_total); loads on
    support nodes are included in node_Fz and skipped when applied."""
    C           = built["node_map"]
    support_ids = built["support_ids"]
    remap       = built.get("node_remap", {})
    elements    = model["elements"]
    diaphragms  = model.get("diaphragms", [])

    def rid(n):
        return remap.get(n, n)

    node_Fz = {}

    def add(nid, w):
        nid = rid(nid)
        if nid in C:
            node_Fz[nid] = node_Fz.get(nid, 0.0) + w

    # 1) element self-weight
    sw_total = 0.0
    for e in elements:
        sec = e.get("section")
        rho = e.get("rho") or (sec.get("mat_props", {}).get("rho")
                               if isinstance(sec, dict) else None)
        A = e.get("Area"); L = e.get("length")
        if not (rho and A and L):
            continue
        w = rho * A * L * G
        sw_total += w
        add(e["node_i"], w/2.0)
        add(e["node_j"], w/2.0)

    # 2) floor loads: stored floor mass M at the real floor nodes (slaves)
    floor_total = 0.0
    for d in diaphragms:
        M = d.get("M")
        if not M:
            continue
        slaves = [rid(s) for s in d.get("slaves", [])]
        slaves = [s for s in slaves if s in C and s not in support_ids]
        if not slaves:
            continue
        w = M * G
        floor_total += w
        share = w / len(slaves)
        for s in slaves:
            node_Fz[s] = node_Fz.get(s, 0.0) + share
    return node_Fz, sw_total, floor_total


def run_static_check(fea_file, out_dir):
    with open(fea_file) as f:
        model = json.load(f)

    audit = model.get("audit", {})
    if audit.get("errors"):
        print("[static_check] fea_basic ERRORS — aborting:")
        for e in audit["errors"]:
            print(f"  x {e}")
        return

    print("Static Equilibrium Check")
    print("=" * 45)

    elements   = model["elements"]
    diaphragms = model.get("diaphragms", [])

    # ── build structure through the shared builder (no modal mass) ───────────
    built = ops_builder.build(model, verbose=True, gravity=True)
    C           = built["node_map"]
    support_ids = built["support_ids"]
    remap       = built.get("node_remap", {})

    def rid(n):
        return remap.get(n, n)

    node_Fz, sw_total, floor_total = gravity_node_loads(model, built)

    # ── apply loads ──────────────────────────────────────────────────────────
    ops.timeSeries("Constant", 1)
    ops.pattern("Plain", 1, 1)
    load_applied = 0.0
    for nid, w in node_Fz.items():
        if nid in support_ids:
            continue
        ops.load(nid, 0.0, 0.0, -w, 0.0, 0.0, 0.0)
        load_applied += w

    print(f"  Element self-weight:  {sw_total/1000:8.2f} kN")
    print(f"  Floor loads (M*g):    {floor_total/1000:8.2f} kN")
    print(f"  Applied (non-support):{load_applied/1000:8.2f} kN")

    # ── solve ────────────────────────────────────────────────────────────────
    ops.system("BandGeneral")
    ops.numberer("RCM")
    ops.constraints("Transformation")
    ops.integrator("LoadControl", 1.0)
    ops.algorithm("Linear")
    ops.analysis("Static")
    if ops.analyze(1) != 0:
        print("  [ERROR] Static analysis failed.")
        return

    # ── reactions ────────────────────────────────────────────────────────────
    ops.reactions()
    reactions, total_Fz = [], 0.0
    for nid in sorted(support_ids):
        try:
            R = ops.nodeReaction(nid)
            Rz = R[2] if len(R) > 2 else 0.0
            reactions.append({"node_id": nid, "Fx": R[0], "Fy": R[1], "Fz": Rz})
            total_Fz += Rz
        except Exception:
            pass

    print("\n  Support reactions:")
    for r in reactions:
        print(f"    node {r['node_id']:6d}  Fx={r['Fx']/1000:8.2f}  "
              f"Fy={r['Fy']/1000:8.2f}  Fz={r['Fz']/1000:8.2f} kN")

    print(f"\n  Total Fz (reactions): {total_Fz/1000:.2f} kN")
    print(f"  Total applied:        {load_applied/1000:.2f} kN")

    err = abs(abs(total_Fz) - load_applied) / max(load_applied, 1.0) * 100
    passed = err < TOL_EQUIL * 100
    print(f"\n  Equilibrium error:  {err:.3f}%")
    print(f"  Tolerance:          {TOL_EQUIL*100:.1f}%")
    print(f"  Result:             {'PASS' if passed else 'FAIL'}")

    max_uz, max_node = 0.0, None
    for nid in C:
        if nid in support_ids:
            continue
        try:
            uz = abs(ops.nodeDisp(nid)[2])
            if uz > max_uz:
                max_uz, max_node = uz, nid
        except Exception:
            pass
    print(f"\n  Max vertical disp:  {max_uz*1000:.3f} mm  (node {max_node})")

    result = {
        "element_self_weight_kN": round(sw_total/1000, 2),
        "floor_loads_kN":         round(floor_total/1000, 2),
        "load_applied_kN":        round(load_applied/1000, 2),
        "total_reaction_kN":      round(total_Fz/1000, 2),
        "equilibrium_error_pct":  round(err, 3),
        "equilibrium_passed":     passed,
        "max_vertical_disp_mm":   round(max_uz*1000, 3),
        "max_disp_node":          max_node,
        "reactions":              reactions,
    }
    with open(os.path.join(out_dir, "static_check.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {os.path.join(out_dir, 'static_check.json')}")
    print("=" * 45)


if __name__ == "__main__":
    run_static_check(FEA_FILE, OUT_DIR)
