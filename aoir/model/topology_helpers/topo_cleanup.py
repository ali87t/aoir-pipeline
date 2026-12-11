"""
topo_cleanup — degenerate element removal and geometry/topology sync.
"""

from .shared import dist3d, is_linear, update_linear_geometry, rebuild_connectivity


def remove_degenerate_elements(geometry, topology, cfg):
    min_seg = cfg["tolerances"]["min_seg"]

    nodes = topology["nodes"]
    elements = topology["elements"]
    node_coord = {n["node_id"]: n["coord"] for n in nodes}

    keep_elements = []
    removed_ids = set()

    for e in elements:
        ni = e.get("node_i")
        nj = e.get("node_j")

        if ni == nj:
            removed_ids.add(e["element_id"])
            continue
        if ni not in node_coord or nj not in node_coord:
            removed_ids.add(e["element_id"])
            continue
        if dist3d(node_coord[ni], node_coord[nj]) < min_seg:
            removed_ids.add(e["element_id"])
            continue
        keep_elements.append(e)

    topology["elements"] = keep_elements

    active_nodes = set()
    for e in topology["elements"]:
        active_nodes.add(e["node_i"])
        active_nodes.add(e["node_j"])
    topology["nodes"] = [n for n in nodes if n["node_id"] in active_nodes]

    if removed_ids:
        geometry[:] = [g for g in geometry if g.get("element_id") not in removed_ids]

    rebuild_connectivity(topology["nodes"], topology["elements"])

    print(f"[topology] Degenerate cleanup: {len(removed_ids)} elements removed")
    print(f"[topology] Final topology: {len(topology['nodes'])} nodes, "
          f"{len(topology['elements'])} elements")
    return geometry, topology


def sync_geometry_from_topology(geometry, topology):
    node_coord = {n["node_id"]: n["coord"] for n in topology["nodes"]}
    topo_map = {e["element_id"]: e for e in topology["elements"]}

    updated = 0
    for g in geometry:
        if not is_linear(g):
            continue
        topo = topo_map.get(g["element_id"])
        if not topo:
            continue
        ni = topo.get("node_i")
        nj = topo.get("node_j")
        if ni in node_coord and nj in node_coord:
            update_linear_geometry(g, node_coord[ni], node_coord[nj])
            updated += 1

    print(f"[topology] Geometry synchronized from topology: {updated} elements")
    return geometry
