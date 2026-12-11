"""
ctrl_beam_connectivity.py — Control Helper 4
Snaps primary beam endpoints to nearest column node at same floor level.

Key distinction:
  - Primary beam endpoint: already close to column (within snap_col_tol) → snap
  - Secondary beam endpoint: far from all columns → placed on primary beam
    by build_topology → do NOT snap, leave in place

Z_TOL prevents cross-floor snapping.

For curved roof structures where beams connect beam-to-beam (not to columns),
this helper can be extended via ctrl_curved_beam.py.
"""

from .shared import dist2D, dist3D, node_refs, node_live, sync_geometry
from .ctrl_node_merge import ctrl_node_merge


def ctrl_beam_connectivity(G, T, A, tol=0.05, snap_col_tol=0.3,
                            z_tol=0.5, snap_max=2.0):
    """
    Returns: G, T, A, merge_zones
    """
    col_ids  = {g["element_id"] for g in G if g["inferred_type"] == "column_candidate"}
    beam_ids = {g["element_id"] for g in G if g["inferred_type"] == "beam_candidate"}

    col_nodes = set()
    for e in T["elements"]:
        if e["element_id"] in col_ids:
            col_nodes.add(e["node_i"])
            col_nodes.add(e["node_j"])
    col_nodes = list(col_nodes)

    coords      = node_refs(T)
    live        = node_live(T)
    fixed       = 0
    skipped_sec = 0
    warned      = 0

    for e in T["elements"]:
        if e["element_id"] not in beam_ids:
            continue
        for key in ("node_i", "node_j"):
            nid = e[key]
            p   = coords[nid]

            same_z = [cid for cid in col_nodes
                      if abs(coords[cid][2] - p[2]) < z_tol]

            if not same_z:
                warned += 1
                continue

            nearest = min(same_z, key=lambda cid: dist2D(p, coords[cid]))
            d = dist2D(p, coords[nearest])

            if d < snap_col_tol:
                live[nid][0] = coords[nearest][0]
                live[nid][1] = coords[nearest][1]
                live[nid][2] = coords[nearest][2]
                fixed += 1
            else:
                skipped_sec += 1

    msg = f"[4] Beam connectivity — {fixed} snapped, {skipped_sec} secondary (left)"
    if warned:
        msg += f", {warned} no column at level"
    print(msg)

    G, T, A, merge_zones = ctrl_node_merge(G, T, A, tol)
    return G, T, A, merge_zones
