"""
ctrl_node_merge.py — Control Helper 3
Merges nodes within tolerance using union-find.
Removes zero-length elements produced by merging.
"""

from .shared import dist3D, sync_geometry, rebuild_connectivity


def ctrl_node_merge(G, T, A, tol=0.05):
    """
    Merge nodes within tol using union-find to avoid centroid drift.
    Removes zero-length elements after merge.

    Returns: G, T, A, merge_zones (list of centroids)
    """
    coords = {n["node_id"]: n["coord"][:] for n in T["nodes"]}
    nids   = list(coords.keys())

    # union-find
    parent = {nid: nid for nid in nids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        parent[find(x)] = find(y)

    for i in range(len(nids)):
        for j in range(i + 1, len(nids)):
            if dist3D(coords[nids[i]], coords[nids[j]]) < tol:
                union(nids[i], nids[j])

    groups = {}
    for nid in nids:
        root = find(nid)
        groups.setdefault(root, []).append(nid)

    merge_zones = [
        [sum(coords[m][k] for m in g) / len(g) for k in range(3)]
        for g in groups.values() if len(g) > 1
    ]

    new_nodes = {}
    node_map  = {}
    for new_id, (_, group) in enumerate(groups.items(), 1):
        centroid = [sum(coords[m][k] for m in group) / len(group) for k in range(3)]
        new_nodes[new_id] = centroid
        for nid in group:
            node_map[nid] = new_id

    T["nodes"] = [{"node_id": nid, "coord": c} for nid, c in new_nodes.items()]

    for e in T["elements"]:
        e["node_i"] = node_map[e["node_i"]]
        e["node_j"] = node_map[e["node_j"]]

    # remove zero-length elements
    T["elements"] = [e for e in T["elements"] if e["node_i"] != e["node_j"]]

    rebuild_connectivity(T)

    merged = len(coords) - len(new_nodes)
    G = sync_geometry(G, T)
    print(f"[3] Node merge — {merged} merged, {len(new_nodes)} remain")
    return G, T, A, merge_zones
