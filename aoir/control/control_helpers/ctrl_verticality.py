"""
ctrl_verticality.py — Control Helper 2
Enforces vertical alignment of columns (XY correction at top node).
"""

from .shared import dist2D, node_refs, node_live, sync_geometry


def ctrl_verticality(G, T, A, tol=0.05):
    """
    For each column, force the top node XY to match the bottom node XY.
    Corrects slight IFC modeling offsets.

    Returns: G, T, A, fixed_ids (set)
    """
    col_ids = {g["element_id"] for g in G if g["inferred_type"] == "column_candidate"}
    live    = node_live(T)
    coords  = node_refs(T)
    fixed   = []

    for e in T["elements"]:
        if e["element_id"] not in col_ids:
            continue
        ni, nj = e["node_i"], e["node_j"]
        pi, pj = coords[ni], coords[nj]

        if pi[2] <= pj[2]:
            bot, top_id = pi, nj
        else:
            bot, top_id = pj, ni

        top = live[top_id]
        if dist2D(bot, top) > tol:
            top[0] = bot[0]
            top[1] = bot[1]
            fixed.append(e["element_id"])

    G = sync_geometry(G, T)
    print(f"[2] Verticality — {len(fixed)} columns corrected")
    return G, T, A, set(fixed)
