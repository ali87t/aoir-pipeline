"""
ctrl_brace_connectivity.py — Control Helper 5
Snaps brace/cable/strut/tie endpoints to nearest frame node in 3D.
Cross nodes (brace intersections) are skipped — placed by build_topology.
"""

from .shared import dist3D, node_refs, node_live
from .ctrl_node_merge import ctrl_node_merge


def ctrl_brace_connectivity(G, T, A, tol=0.05, snap_max=2.0):
    """
    Returns: G, T, A, merge_zones
    """
    BRACE_ROLES = {"brace_candidate", "cable_candidate",
                   "strut_candidate", "tie_candidate"}

    frame_ids = {g["element_id"] for g in G
                 if g["inferred_type"] in ("column_candidate", "beam_candidate")}
    brace_ids = {g["element_id"] for g in G
                 if g["inferred_type"] in BRACE_ROLES}

    frame_nodes = set()
    for e in T["elements"]:
        if e["element_id"] in frame_ids:
            frame_nodes.add(e["node_i"])
            frame_nodes.add(e["node_j"])
    frame_nodes = list(frame_nodes)

    # cross nodes: connected to 2+ brace elements — do not snap
    brace_node_count = {}
    for n in T["nodes"]:
        count = sum(1 for eid in n["connected_elements"] if eid in brace_ids)
        if count >= 2:
            brace_node_count[n["node_id"]] = count
    cross_nodes = set(brace_node_count.keys())

    coords        = node_refs(T)
    live          = node_live(T)
    fixed         = 0
    skipped_cross = 0
    warned        = 0

    for e in T["elements"]:
        if e["element_id"] not in brace_ids:
            continue
        for key in ("node_i", "node_j"):
            nid = e[key]

            if nid in cross_nodes:
                skipped_cross += 1
                continue

            p = coords[nid]
            if not frame_nodes:
                warned += 1
                continue

            nearest = min(frame_nodes, key=lambda fid: dist3D(p, coords[fid]))
            d = dist3D(p, coords[nearest])

            if d < snap_max:
                live[nid][0] = coords[nearest][0]
                live[nid][1] = coords[nearest][1]
                live[nid][2] = coords[nearest][2]
                fixed += 1
            else:
                warned += 1

    msg = f"[5] Brace connectivity — {fixed} snapped, {skipped_cross} cross nodes (left)"
    if warned:
        msg += f", {warned} skipped"
    print(msg)

    G, T, A, merge_zones = ctrl_node_merge(G, T, A, tol)
    return G, T, A, merge_zones
