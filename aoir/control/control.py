"""
control.py — Pipeline Stage: Control
Orchestrates data validation and geometry correction.

Reads  : <case>/data/ao_ir_abstracted/, <case>/config/control_config.json,
         <case>/eil/manual_edits.json
Writes : <case>/data/ao_ir_refined/, <case>/data/boundary_conditions/manual_supports.json

Steps (each can be toggled via control_config.json):
  1. Duplicates
  2. Column verticality
  3. Node merge
  4. Column split
  5. Beam connectivity
  6. Brace connectivity
  7. Wall/slab strip
  8. Column XY enforce
  9. Joint repair (config key "joint_repair"; legacy name "manual_stella_fix")
 10. Manual edits (add/remove nodes and elements from manual_edits.json)

Joint repair uses no hardcoded node IDs (they change whenever abstraction
exclusions change): X-brace crossing nodes are detected from topology and
re-centred from the connected brace geometry; brace ends that stop short of a
frame joint are merged within safe_joint_merge_tol.
"""

import json
import os
import math
from itertools import combinations

from aoir import paths
from aoir.control.control_helpers.ctrl_duplicates         import ctrl_duplicates
from aoir.control.control_helpers.ctrl_verticality        import ctrl_verticality
from aoir.control.control_helpers.ctrl_node_merge         import ctrl_node_merge
from aoir.control.control_helpers.ctrl_column_split       import ctrl_column_split
from aoir.control.control_helpers.ctrl_beam_connectivity  import ctrl_beam_connectivity
from aoir.control.control_helpers.ctrl_brace_connectivity import ctrl_brace_connectivity
from aoir.control.control_helpers.ctrl_wall_slab          import ctrl_remove_wall_slab_nodes
from aoir.control.control_helpers.ctrl_column_enforce     import ctrl_column_xy_enforce
from aoir.control.control_helpers.ctrl_manual_edits       import ctrl_manual_edits

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────
BASE    = paths.ABSTRACT_DIR
OUT     = paths.REFINED_DIR
CFG     = paths.CONTROL_CONFIG
EDITS   = paths.EDITS_FILE
BC_DIR  = paths.BC_DIR

# ─────────────────────────────────────────────────────────────────────────────
# Default config — overridden by control_config.json if present
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_CONFIG = {
    "tol":           0.05,
    "tol_eps":       1e-4,
    "snap_max":      2.0,
    "snap_col_tol":  0.3,
    "z_tol":         0.5,
    "steps": {
        "duplicates":         True,
        "verticality":        True,
        "node_merge":         True,
        "column_split":       True,
        "beam_connectivity":  True,
        "brace_connectivity": True,
        "wall_slab_strip":    True,
        "column_enforce":     True,
        "joint_repair":  True,
        "manual_edits":       True,
    },
    "joint_repair": {
        "enabled": True,

        # IMPORTANT:
        # Do not use hardcoded node-ID merges here.
        # Node IDs change when model_config exclusions are applied.
        "merge_groups": [],

        # Auto-detect brace-cross nodes from connectivity.
        # A brace-cross node is a node connected to at least 4 brace/member-like
        # elements. It is then recomputed from the opposite brace endpoints.
        "brace_cross_nodes": "auto",

        # Maximum acceptable distance between the two reconstructed crossing lines.
        # If the connected brace segments do not geometrically support a reliable
        # intersection, the node is left unchanged and a warning is printed.
        "brace_cross_max_gap": 0.75,

        # Avoid accidental large moves in dense frames.
        "brace_cross_max_move": 0.60,

        # Safe automatic merge for small gaps between brace endpoints and
        # frame joints. This replaces old hardcoded node merges.
        "safe_joint_merge_enabled": True,
        "safe_joint_merge_tol": 0.35,

        # Remove element records whose node_i and node_j become identical after merge.
        "remove_degenerate": True,
    }
}


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
def load_config(cfg_path):
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            user = json.load(f)
        # legacy key (before the step was made general): manual_stella_fix
        if "manual_stella_fix" in user:
            user.setdefault("joint_repair", user.pop("manual_stella_fix"))
        if "manual_stella_fix" in user.get("steps", {}):
            user["steps"].setdefault("joint_repair", user["steps"].pop("manual_stella_fix"))

        # merge with defaults
        cfg = DEFAULT_CONFIG.copy()
        cfg.update({k: v for k, v in user.items()
                    if k not in ("steps", "joint_repair")})

        cfg["steps"] = {
            **DEFAULT_CONFIG["steps"],
            **user.get("steps", {})
        }

        cfg["joint_repair"] = {
            **DEFAULT_CONFIG["joint_repair"],
            **user.get("joint_repair", {})
        }

        print(f"  Config loaded from {cfg_path}")
        return cfg

    print(f"  Config: built-in defaults (no {cfg_path})")
    return DEFAULT_CONFIG


# ─────────────────────────────────────────────────────────────────────────────
# Load / Save
# ─────────────────────────────────────────────────────────────────────────────
def load_gta(base):
    with open(os.path.join(base, "geometry.json")) as f:
        G = json.load(f)
    with open(os.path.join(base, "topology.json")) as f:
        T = json.load(f)
    with open(os.path.join(base, "attributes.json")) as f:
        A = json.load(f)
    return G, T, A


def save_gta(G, T, A, out):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "geometry.json"), "w") as f:
        json.dump(G, f, indent=2)
    with open(os.path.join(out, "topology.json"), "w") as f:
        json.dump(T, f, indent=2)
    with open(os.path.join(out, "attributes.json"), "w") as f:
        json.dump(A, f, indent=2)


# ─────────────────────────────────────────────────────────────────────────────
# Joint repair helpers (close-joint merge + auto brace-cross)
# ─────────────────────────────────────────────────────────────────────────────
def _node_map(T):
    return {int(n["node_id"]): n for n in T.get("nodes", [])}


def _topo_map(T):
    return {e.get("element_id"): e for e in T.get("elements", [])}


def _geom_map(G):
    return {g.get("element_id"): g for g in G}


def _attr_map(A):
    return {a.get("element_id"): a for a in A.get("elements", [])}


def _round_coord(c, ndigits=6):
    return [round(float(c[0]), ndigits),
            round(float(c[1]), ndigits),
            round(float(c[2]), ndigits)]


def _average_coords(coords):
    n = len(coords)
    return _round_coord([
        sum(c[0] for c in coords) / n,
        sum(c[1] for c in coords) / n,
        sum(c[2] for c in coords) / n,
    ])


def _dist(a, b):
    return math.dist([float(x) for x in a], [float(x) for x in b])


def _vec(a, b):
    return [float(b[i]) - float(a[i]) for i in range(3)]


def _dot(a, b):
    return sum(float(a[i]) * float(b[i]) for i in range(3))


def _norm(a):
    return math.sqrt(_dot(a, a))


def _sub(a, b):
    return [float(a[i]) - float(b[i]) for i in range(3)]


def _add(a, b):
    return [float(a[i]) + float(b[i]) for i in range(3)]


def _mul(a, s):
    return [float(a[i]) * float(s) for i in range(3)]


def _segment_closest_points(a, b, c, d):
    """
    Closest points between two finite 3D segments a-b and c-d.
    Returns (pa, pb, t, u, gap) where:
        pa = a + t*(b-a)
        pb = c + u*(d-c)
    If almost parallel, returns None.
    """
    a = [float(x) for x in a]
    b = [float(x) for x in b]
    c = [float(x) for x in c]
    d = [float(x) for x in d]

    r = _vec(a, b)
    s = _vec(c, d)
    w = _sub(a, c)

    rr = _dot(r, r)
    ss = _dot(s, s)
    rs = _dot(r, s)

    denom = rr * ss - rs * rs
    if abs(denom) < 1e-12:
        return None

    # Standard closest-line parameters
    t = (rs * _dot(s, w) - ss * _dot(r, w)) / denom
    u = (rr * _dot(s, w) - rs * _dot(r, w)) / denom

    # We need the crossing inside both reconstructed diagonal segments.
    if not (0.0 <= t <= 1.0 and 0.0 <= u <= 1.0):
        return None

    pa = _add(a, _mul(r, t))
    pb = _add(c, _mul(s, u))
    gap = _dist(pa, pb)

    return pa, pb, t, u, gap


def _all_pairings_of_four(items):
    """
    Returns the 3 unique ways to split four items into two unordered pairs.
    """
    a, b, c, d = items
    return [
        ((a, b), (c, d)),
        ((a, c), (b, d)),
        ((a, d), (b, c)),
    ]


def _rebuild_connectivity(T):
    nm = _node_map(T)

    for n in T.get("nodes", []):
        n["connected_elements"] = []

    for e in T.get("elements", []):
        eid = e.get("element_id")
        for key in ("node_i", "node_j"):
            nid = e.get(key)
            if nid in nm:
                nm[nid].setdefault("connected_elements", []).append(eid)


def _sync_geometry_from_topology(G, T):
    """
    Make geometry.json follow the authoritative topology node graph.
    This is essential for view_control.py and downstream FEA export.
    """
    nm = _node_map(T)
    tm = _topo_map(T)

    updated = 0
    skipped = 0

    for g in G:
        if g.get("geometry_type") != "linear":
            continue

        eid = g.get("element_id")
        te = tm.get(eid)
        if not te:
            skipped += 1
            continue

        ni = te.get("node_i")
        nj = te.get("node_j")
        if ni not in nm or nj not in nm:
            skipped += 1
            continue

        ci = nm[ni].get("coord")
        cj = nm[nj].get("coord")
        if not ci or not cj:
            skipped += 1
            continue

        g.setdefault("geometry", {})
        g["geometry"]["start"] = list(ci)
        g["geometry"]["end"] = list(cj)

        L = _dist(ci, cj)
        g["geometry"]["length"] = round(L, 6)

        if L > 1e-12:
            g["geometry"]["direction"] = [
                round((cj[0] - ci[0]) / L, 6),
                round((cj[1] - ci[1]) / L, 6),
                round((cj[2] - ci[2]) / L, 6),
            ]

        updated += 1

    print(f"  [manual] geometry synchronized from topology: {updated} linear elements")
    if skipped:
        print(f"  [manual] geometry sync skipped: {skipped} elements")


def _merge_node_group(T, keep, remove_nodes, mode="average"):
    nm = _node_map(T)

    keep = int(keep)
    remove_nodes = [int(nid) for nid in remove_nodes]

    if keep not in nm:
        print(f"  [manual][WARN] keep node {keep} not found; merge skipped")
        return False

    existing_remove = [nid for nid in remove_nodes if nid in nm]
    missing_remove = [nid for nid in remove_nodes if nid not in nm]

    if missing_remove:
        print(f"  [manual][WARN] remove nodes not found for keep {keep}: {missing_remove}")

    if not existing_remove:
        print(f"  [manual] node {keep}: no existing nodes to merge")
        return False

    all_nids = [keep] + existing_remove
    coords = [nm[nid]["coord"] for nid in all_nids]

    if mode == "average":
        new_coord = _average_coords(coords)
    elif mode == "keep":
        new_coord = list(nm[keep]["coord"])
    else:
        raise ValueError(f"Unsupported merge mode: {mode}")

    print(f"  [manual] merge nodes {all_nids} -> keep {keep}, coord={new_coord}")

    # Update keep coordinate
    nm[keep]["coord"] = list(new_coord)
    nm[keep]["x"] = new_coord[0]
    nm[keep]["y"] = new_coord[1]
    nm[keep]["z"] = new_coord[2]

    # Redirect element node references
    remove_set = set(existing_remove)
    redirected = 0
    for e in T.get("elements", []):
        if e.get("node_i") in remove_set:
            e["node_i"] = keep
            redirected += 1
        if e.get("node_j") in remove_set:
            e["node_j"] = keep
            redirected += 1

    # Remove redundant node records
    T["nodes"] = [
        n for n in T.get("nodes", [])
        if int(n["node_id"]) not in remove_set
    ]

    print(f"           redirected element endpoints: {redirected}")
    return True


def _connected_elements_to_node(T, node_id):
    node_id = int(node_id)
    out = []
    for e in T.get("elements", []):
        if e.get("node_i") == node_id or e.get("node_j") == node_id:
            out.append(e)
    return out


def _element_role(eid, G, A):
    gm = _geom_map(G)
    am = _attr_map(A)
    g = gm.get(eid, {})
    a = am.get(eid, {})
    return (g.get("role") or a.get("role") or "").lower()


def _repair_brace_cross_node(G, T, A, node_id, max_gap=0.75, max_move=0.60):
    """
    Recomputes an X-brace intersection node using the opposite endpoints of
    the connected brace/member segments.

    This is intended for cases such as node 66, where the cross node is below
    the actual geometric crossing level.
    """
    node_id = int(node_id)
    nm = _node_map(T)

    if node_id not in nm:
        print(f"  [manual][WARN] brace-cross node {node_id} not found; skipped")
        return False

    brace_roles = {"brace", "member", "strut", "tie", "cable"}
    connected = _connected_elements_to_node(T, node_id)

    candidates = []
    for e in connected:
        eid = e.get("element_id")
        role = _element_role(eid, G, A)

        # Keep structural diagonal-like members. We include "member" because
        # some braces may still be labelled as member after abstraction.
        if role not in brace_roles:
            continue

        ni = e.get("node_i")
        nj = e.get("node_j")

        if ni == node_id:
            other = nj
        elif nj == node_id:
            other = ni
        else:
            continue

        if other not in nm:
            continue

        c = nm[other].get("coord")
        if not c:
            continue

        candidates.append({
            "eid": eid,
            "role": role,
            "other_node": other,
            "coord": list(c),
        })

    # Need at least 4 surrounding brace segment endpoints for a reliable X-cross.
    if len(candidates) < 4:
        print(f"  [manual][WARN] node {node_id}: only {len(candidates)} brace-like connected segments; cross repair skipped")
        return False

    current = nm[node_id].get("coord")
    best = None

    # Try every 4-candidate subset and every pairing.
    # Choose the pairing whose reconstructed diagonal segments intersect with
    # the smallest 3D gap.
    for subset in combinations(candidates, 4):
        for pair1, pair2 in _all_pairings_of_four(list(subset)):
            a = pair1[0]["coord"]
            b = pair1[1]["coord"]
            c = pair2[0]["coord"]
            d = pair2[1]["coord"]

            result = _segment_closest_points(a, b, c, d)
            if result is None:
                continue

            pa, pb, t, u, gap = result
            mid = _round_coord([(pa[0] + pb[0]) / 2.0,
                                (pa[1] + pb[1]) / 2.0,
                                (pa[2] + pb[2]) / 2.0])

            # mild penalty if the new point is very far from current node;
            # avoids accidental repair to a remote crossing in dense frames
            move_dist = _dist(current, mid)
            score = gap + 0.05 * move_dist

            if best is None or score < best["score"]:
                best = {
                    "score": score,
                    "gap": gap,
                    "move_dist": move_dist,
                    "coord": mid,
                    "pairs": (
                        (pair1[0]["other_node"], pair1[1]["other_node"]),
                        (pair2[0]["other_node"], pair2[1]["other_node"]),
                    ),
                }

    if best is None:
        print(f"  [manual][WARN] node {node_id}: no valid brace-cross reconstruction found")
        return False

    if best["gap"] > max_gap:
        print(f"  [manual][WARN] node {node_id}: best cross gap {best['gap']:.4f}m > max_gap {max_gap:.4f}m; skipped")
        return False

    if best["move_dist"] > max_move:
        print(f"  [manual][WARN] node {node_id}: required move {best['move_dist']:.4f}m > max_move {max_move:.4f}m; skipped")
        return False

    old = list(nm[node_id]["coord"])
    new = list(best["coord"])

    nm[node_id]["coord"] = new
    nm[node_id]["x"] = new[0]
    nm[node_id]["y"] = new[1]
    nm[node_id]["z"] = new[2]
    nm[node_id]["coord_original_manual_fix"] = old

    print(f"  [manual] brace-cross node {node_id}:")
    print(f"           old={_round_coord(old)}")
    print(f"           new={_round_coord(new)}")
    print(f"           reconstructed from opposite node pairs {best['pairs']}, gap={best['gap']:.4f}m, move={best['move_dist']:.4f}m")

    return True


def _remove_degenerate_elements(G, T, A):
    nm = _node_map(T)
    removed_ids = set()
    kept_elements = []

    for e in T.get("elements", []):
        eid = e.get("element_id")
        ni = e.get("node_i")
        nj = e.get("node_j")

        if ni == nj:
            removed_ids.add(eid)
            continue

        ci = nm.get(ni, {}).get("coord")
        cj = nm.get(nj, {}).get("coord")

        if not ci or not cj:
            removed_ids.add(eid)
            continue

        if _dist(ci, cj) <= 1e-8:
            removed_ids.add(eid)
            continue

        kept_elements.append(e)

    if removed_ids:
        print(f"  [manual] removed degenerate elements: {sorted(removed_ids)}")

    T["elements"] = kept_elements
    G = [g for g in G if g.get("element_id") not in removed_ids]
    A["elements"] = [a for a in A.get("elements", [])
                     if a.get("element_id") not in removed_ids]

    return G, T, A, removed_ids


def _remove_unreferenced_nodes(T):
    used = set()
    for e in T.get("elements", []):
        used.add(e.get("node_i"))
        used.add(e.get("node_j"))

    before = len(T.get("nodes", []))
    T["nodes"] = [n for n in T.get("nodes", [])
                  if n.get("node_id") in used]
    after = len(T.get("nodes", []))

    if before != after:
        print(f"  [manual] removed unreferenced nodes: {before - after}")




def _node_connectivity_classes(G, T, A):
    """
    Return node classes based on connected element roles.

    frame = beam/column-like
    brace = brace/member/strut/tie/cable-like

    Internal X-brace crossing nodes usually have brace>=4 and frame==0.
    Frame joints with braces have frame>0 and must be preserved as master joints.
    """
    gm = _geom_map(G)
    am = _attr_map(A)

    brace_roles  = {"brace", "member", "member_structural", "strut", "tie", "cable"}
    frame_roles  = {"beam", "column"}
    brace_itypes = {"brace_candidate", "member_candidate", "strut_candidate", "tie_candidate", "cable_candidate"}
    frame_itypes = {"beam_candidate", "column_candidate"}

    classes = {}
    for n in T.get("nodes", []):
        nid = n.get("node_id")
        classes[nid] = {
            "frame": 0,
            "brace": 0,
            "other": 0,
            "degree": 0,
            "elements": [],
        }

    for e in T.get("elements", []):
        eid = e.get("element_id")
        g = gm.get(eid, {}) or {}
        a = am.get(eid, {}) or {}
        role = (g.get("role") or a.get("role") or "").lower()
        ityp = (g.get("inferred_type") or a.get("inferred_type") or "").lower()

        is_brace = role in brace_roles or ityp in brace_itypes
        is_frame = role in frame_roles or ityp in frame_itypes

        for nid in (e.get("node_i"), e.get("node_j")):
            if nid not in classes:
                continue
            classes[nid]["degree"] += 1
            classes[nid]["elements"].append(eid)
            if is_brace:
                classes[nid]["brace"] += 1
            elif is_frame:
                classes[nid]["frame"] += 1
            else:
                classes[nid]["other"] += 1

    return classes


def _safe_auto_merge_close_structural_joints(G, T, A, tol=0.35):
    """
    Merge small topology gaps automatically without hardcoded node IDs.

    Merge rule:
      - distance <= tol
      - at least one node is a frame joint, and at least one node is brace-like
      - internal X-brace crossing nodes are protected and never merged
      - master node is the one with frame connectivity, so beam/column grid
        coordinates are preserved

    This targets the exact visual problem where brace endpoints sit slightly
    beside the beam/column joint instead of sharing the same topology node.
    """
    nm = _node_map(T)
    cls = _node_connectivity_classes(G, T, A)

    def is_internal_cross(nid):
        c = cls.get(nid, {})
        return c.get("brace", 0) >= 4 and c.get("frame", 0) == 0

    def can_merge(a, b):
        ca = cls.get(a, {})
        cb = cls.get(b, {})

        if is_internal_cross(a) or is_internal_cross(b):
            return False

        # At least one true frame joint must anchor the merge.
        if ca.get("frame", 0) == 0 and cb.get("frame", 0) == 0:
            return False

        # The pair must involve brace connectivity; otherwise it may be a
        # legitimate close beam/column split.
        if ca.get("brace", 0) == 0 and cb.get("brace", 0) == 0:
            return False

        return True

    # Candidate close pairs
    pairs = []
    ids = sorted(nm)
    for i, a in enumerate(ids):
        for b in ids[i+1:]:
            d = _dist(nm[a]["coord"], nm[b]["coord"])
            if d <= tol and can_merge(a, b):
                pairs.append((d, a, b))

    if not pairs:
        print(f"  [manual] safe close-joint merge: 0 pairs within {tol:.3f}m")
        return []

    pairs.sort()

    parent = {nid: nid for nid in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for d, a, b in pairs:
        union(a, b)

    clusters = {}
    for nid in ids:
        r = find(nid)
        clusters.setdefault(r, []).append(nid)

    merge_clusters = []
    for members in clusters.values():
        if len(members) < 2:
            continue
        # Only keep clusters generated by at least one candidate pair.
        ok = False
        for _, a, b in pairs:
            if a in members and b in members:
                ok = True
                break
        if ok:
            merge_clusters.append(sorted(members))

    merged_report = []

    for members in merge_clusters:
        # Choose master: strongest frame node first, then degree, then smallest id.
        keep = sorted(
            members,
            key=lambda nid: (
                -cls.get(nid, {}).get("frame", 0),
                -cls.get(nid, {}).get("degree", 0),
                nid,
            )
        )[0]

        remove = [nid for nid in members if nid != keep]

        keep_coord = list(nm[keep]["coord"])

        print(f"  [manual] safe close-joint merge {members} -> keep {keep}, coord={_round_coord(keep_coord)}")

        # Keep the frame joint coordinate. This avoids moving beam/column grid nodes.
        nm[keep]["coord"] = keep_coord
        nm[keep]["x"] = keep_coord[0]
        nm[keep]["y"] = keep_coord[1]
        nm[keep]["z"] = keep_coord[2]

        remset = set(remove)
        redirected = 0
        for e in T.get("elements", []):
            if e.get("node_i") in remset:
                e["node_i"] = keep
                redirected += 1
            if e.get("node_j") in remset:
                e["node_j"] = keep
                redirected += 1

        T["nodes"] = [
            n for n in T.get("nodes", [])
            if n.get("node_id") not in remset
        ]

        merged_report.append({
            "keep": keep,
            "remove": remove,
            "coord": keep_coord,
            "redirected": redirected,
        })

    if merged_report:
        print(f"  [manual] safe close-joint merge summary: {len(merged_report)} clusters")

    return merged_report


def _auto_detect_brace_cross_nodes(G, T, A, min_connected=4):
    """
    Detect X-brace crossing nodes without relying on node IDs.

    SAFE rule:
      candidate = node connected to at least 4 brace/member-like elements
                  AND not connected to beam/column/frame elements.

    Reason:
      Frame joints can also be connected to many braces, but they must NOT be
      moved. Only internal X-brace crossing nodes should be recomputed.
    """
    counts = {}

    brace_roles = {"brace", "member", "member_structural", "strut", "tie", "cable"}
    frame_roles = {"beam", "column"}
    brace_itypes = {"brace_candidate", "member_candidate", "strut_candidate", "tie_candidate", "cable_candidate"}
    frame_itypes = {"beam_candidate", "column_candidate"}

    def elem_role_itype(eid):
        gm = _geom_map(G)
        am = _attr_map(A)
        g = gm.get(eid, {}) or {}
        a = am.get(eid, {}) or {}
        role = (g.get("role") or a.get("role") or "").lower()
        ityp = (g.get("inferred_type") or a.get("inferred_type") or "").lower()
        return role, ityp

    for n in T.get("nodes", []):
        nid = n.get("node_id")
        counts[nid] = {
            "brace": 0,
            "frame": 0,
            "other": 0,
            "elements": [],
        }

    for e in T.get("elements", []):
        eid = e.get("element_id")
        role, ityp = elem_role_itype(eid)

        is_brace = role in brace_roles or ityp in brace_itypes
        is_frame = role in frame_roles or ityp in frame_itypes

        for nid in (e.get("node_i"), e.get("node_j")):
            if nid not in counts:
                continue
            counts[nid]["elements"].append(eid)
            if is_brace:
                counts[nid]["brace"] += 1
            elif is_frame:
                counts[nid]["frame"] += 1
            else:
                counts[nid]["other"] += 1

    out = []
    rejected_frame = []

    for nid, c in counts.items():
        if c["brace"] >= min_connected and c["frame"] == 0:
            out.append(nid)
        elif c["brace"] >= min_connected and c["frame"] > 0:
            rejected_frame.append((nid, c["brace"], c["frame"]))

    out = sorted(out)
    print(f"  [manual] auto brace-cross candidates SAFE: {out}")
    if rejected_frame:
        print("  [manual] skipped frame joints with many braces:")
        for nid, nb, nf in rejected_frame:
            print(f"           node {nid}: brace_like={nb}, frame_like={nf}")

    return out


def ctrl_joint_repair(G, T, A, cfg):
    """
    Generic joint repair: merges brace ends that stop short of a frame joint
    (safe_joint_merge_tol) and re-centres brace-cross nodes on the intersection
    of the opposite brace lines (brace_cross_nodes = "auto").
    """
    if not cfg.get("enabled", True):
        print("  [9] joint repair disabled")
        return G, T, A, {}

    print("\n[9] Joint repair — close-joint merge + auto brace-cross")

    report = {
        "merged": [],
        "brace_cross_repaired": [],
        "degenerate_removed": [],
        "safe_joint_merged": [],
    }

    # 0. Safe automatic close-joint merge.
    #    This fixes brace endpoint / frame joint gaps without relying on node IDs.
    if cfg.get("safe_joint_merge_enabled", True):
        merged = _safe_auto_merge_close_structural_joints(
            G, T, A,
            tol=float(cfg.get("safe_joint_merge_tol", 0.35)),
        )
        report["safe_joint_merged"].extend(merged)
        if cfg.get("remove_degenerate", True):
            G, T, A, removed = _remove_degenerate_elements(G, T, A)
            report["degenerate_removed"].extend(sorted(removed))
        _rebuild_connectivity(T)

    # 1. Optional explicit merge groups. Default is empty because node IDs
    #    change when model_config exclusions are applied.
    for group in cfg.get("merge_groups", []):
        keep = group.get("keep")
        remove_nodes = group.get("remove", [])
        mode = group.get("mode", "average")

        ok = _merge_node_group(T, keep, remove_nodes, mode=mode)
        if ok:
            report["merged"].append({
                "keep": keep,
                "remove": remove_nodes,
                "mode": mode,
            })

    # After merging, remove any collapsed elements before cross repair
    if cfg.get("remove_degenerate", True):
        G, T, A, removed = _remove_degenerate_elements(G, T, A)
        report["degenerate_removed"].extend(sorted(removed))

    # Rebuild after merge/removal
    _rebuild_connectivity(T)

    # 2. Repair brace-cross nodes.
    #    Use automatic detection unless an explicit list is provided.
    cross_cfg = cfg.get("brace_cross_nodes", "auto")
    if cross_cfg == "auto":
        cross_nodes = _auto_detect_brace_cross_nodes(G, T, A, min_connected=4)
    else:
        cross_nodes = [int(nid) for nid in cross_cfg]

    for nid in cross_nodes:
        ok = _repair_brace_cross_node(
            G, T, A,
            node_id=nid,
            max_gap=float(cfg.get("brace_cross_max_gap", 0.75)),
            max_move=float(cfg.get("brace_cross_max_move", 0.60)),
        )
        if ok:
            report["brace_cross_repaired"].append(nid)

    # Final cleanup and sync
    if cfg.get("remove_degenerate", True):
        G, T, A, removed = _remove_degenerate_elements(G, T, A)
        report["degenerate_removed"].extend(
            [eid for eid in sorted(removed) if eid not in report["degenerate_removed"]]
        )

    _remove_unreferenced_nodes(T)
    _rebuild_connectivity(T)
    _sync_geometry_from_topology(G, T)

    print(f"  [manual] summary: safe_joint_merged={len(report['safe_joint_merged'])}, "
          f"merged={len(report['merged'])}, "
          f"brace_cross_repaired={len(report['brace_cross_repaired'])}, "
          f"degenerate_removed={len(report['degenerate_removed'])}")

    return G, T, A, report


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    cfg   = load_config(CFG)
    steps = cfg["steps"]
    tol   = cfg["tol"]

    G, T, A = load_gta(BASE)
    print(f"Loaded — {len(G)} elements, {len(T['nodes'])} nodes\n")

    if steps["duplicates"]:
        G, T, A, _ = ctrl_duplicates(G, T, A, tol)

    if steps["verticality"]:
        G, T, A, _ = ctrl_verticality(G, T, A, tol)

    if steps["node_merge"]:
        G, T, A, _ = ctrl_node_merge(G, T, A, tol)

    if steps.get("column_split", True):
        G, T, A, _ = ctrl_column_split(G, T, A, tol)

    if steps["beam_connectivity"]:
        G, T, A, _ = ctrl_beam_connectivity(
            G, T, A, tol,
            snap_col_tol=cfg["snap_col_tol"],
            z_tol=cfg["z_tol"],
            snap_max=cfg["snap_max"],
        )

    if steps["brace_connectivity"]:
        G, T, A, _ = ctrl_brace_connectivity(G, T, A, tol, cfg["snap_max"])

    if steps["wall_slab_strip"]:
        G, T, A = ctrl_remove_wall_slab_nodes(G, T, A)

    if steps["column_enforce"]:
        G, T, A = ctrl_column_xy_enforce(G, T, A, cfg["tol_eps"])

    if steps.get("joint_repair", True):
        G, T, A, _ = ctrl_joint_repair(
            G, T, A,
            cfg.get("joint_repair", DEFAULT_CONFIG["joint_repair"])
        )

    if steps.get("manual_edits", True):
        G, T, A, _ = ctrl_manual_edits(
            G, T, A, EDITS, out_dir=BC_DIR,
            report_path=paths.EDITS_REPORT)

    save_gta(G, T, A, OUT)
    print(f"\nDone — {len(G)} elements, {len(T['nodes'])} nodes")
    print(f"Saved to {OUT}")
