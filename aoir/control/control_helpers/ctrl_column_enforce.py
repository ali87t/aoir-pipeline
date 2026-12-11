"""
ctrl_column_enforce.py — Control Helper 6
After all merges, force column upper node XY to exactly match lower node.
Corrects any residual XY drift after node merge operations.
"""

from .shared import dist2D, node_live, sync_geometry


def ctrl_column_xy_enforce(G, T, A, tol_eps=1e-4):
    """
    Returns: G, T, A
    """
    col_ids = {g["element_id"] for g in G if g["inferred_type"] == "column_candidate"}
    live    = node_live(T)
    fixed   = 0

    for e in T["elements"]:
        if e["element_id"] not in col_ids:
            continue
        ni, nj = e["node_i"], e["node_j"]
        pi, pj = live[ni], live[nj]

        if pi[2] <= pj[2]:
            ref, top = pi, pj
        else:
            ref, top = pj, pi

        if dist2D(ref, top) > tol_eps:
            top[0] = ref[0]
            top[1] = ref[1]
            fixed += 1

    G = sync_geometry(G, T)
    print(f"[6] Column XY enforce — {fixed} corrected")
    return G, T, A
