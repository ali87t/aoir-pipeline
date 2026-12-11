"""
ctrl_wall_slab.py — Control Helper 5b
Removes surface elements (wall/slab/plate/roof) from G, T, A.
Removes orphan nodes not referenced by any remaining frame element.
"""

from .shared import rebuild_connectivity, sync_geometry


def ctrl_remove_wall_slab_nodes(G, T, A):
    """
    Returns: G, T, A
    """
    SURFACE_ROLES = {"slab_candidate", "wall_candidate",
                     "roof_candidate", "plate_candidate"}

    remove_eids = {
        g["element_id"] for g in G
        if g.get("geometry_type") == "surface"
        or g.get("inferred_type", "") in SURFACE_ROLES
    }

    # nodes used by remaining frame elements
    active_nodes = set()
    for e in T["elements"]:
        if e["element_id"] not in remove_eids:
            active_nodes.add(e["node_i"])
            active_nodes.add(e["node_j"])

    orphan_nodes = {
        n["node_id"] for n in T["nodes"]
        if n["node_id"] not in active_nodes
    }

    G             = [g for g in G if g["element_id"] not in remove_eids]
    T["elements"] = [e for e in T["elements"] if e["element_id"] not in remove_eids]
    T["nodes"]    = [n for n in T["nodes"] if n["node_id"] not in orphan_nodes]
    A["elements"] = [e for e in A["elements"] if e["element_id"] not in remove_eids]

    rebuild_connectivity(T)
    G = sync_geometry(G, T)

    print(f"[5b] Wall/slab strip — {len(remove_eids)} surface elements removed, "
          f"{len(orphan_nodes)} orphan nodes removed")
    return G, T, A
