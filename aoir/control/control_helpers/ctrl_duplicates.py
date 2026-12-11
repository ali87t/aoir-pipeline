"""
ctrl_duplicates.py — Control Helper 1
Detects and removes duplicate elements (same geometry).
Handles both linear (segment) and surface (bbox) elements.
"""

from .shared import dist3D


def ctrl_duplicates(G, T, A, tol=0.05):
    """
    Remove duplicate elements.
    Keeps first occurrence of each duplicate group.

    Returns: G, T, A, removed_ids (set)
    """

    def same_seg(g1, g2):
        s1, e1 = g1["start"], g1["end"]
        s2, e2 = g2["start"], g2["end"]
        return (dist3D(s1, s2) <= tol and dist3D(e1, e2) <= tol) or \
               (dist3D(s1, e2) <= tol and dist3D(e1, s2) <= tol)

    def same_bbox(g1, g2):
        return dist3D(g1["bbox_min"], g2["bbox_min"]) <= tol and \
               dist3D(g1["bbox_max"], g2["bbox_max"]) <= tol

    groups, visited = [], set()
    for i in range(len(G)):
        if G[i]["element_id"] in visited:
            continue
        group = [G[i]["element_id"]]
        for j in range(i + 1, len(G)):
            e1, e2 = G[i], G[j]
            if e1["geometry_type"] == e2["geometry_type"] == "linear":
                if same_seg(e1["geometry"], e2["geometry"]):
                    group.append(e2["element_id"])
            elif e1["geometry_type"] == e2["geometry_type"] == "surface":
                if same_bbox(e1["geometry"], e2["geometry"]):
                    group.append(e2["element_id"])
        if len(group) > 1:
            groups.append(group)
            visited.update(group)

    all_ids     = {e["element_id"] for e in G}
    grouped_ids = {eid for g in groups for eid in g}
    keep        = {g[0] for g in groups} | (all_ids - grouped_ids)
    removed     = grouped_ids - keep

    G             = [e for e in G if e["element_id"] in keep]
    T["elements"] = [e for e in T["elements"] if e["element_id"] in keep]
    A["elements"] = [e for e in A["elements"] if e["element_id"] in keep]
    for n in T["nodes"]:
        n["connected_elements"] = [
            eid for eid in n["connected_elements"] if eid in keep]

    print(f"[1] Duplicates — {len(groups)} groups, {len(removed)} removed")
    return G, T, A, removed
