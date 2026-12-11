"""
topo_initial — create nodes and elements from repaired linear geometry.
"""

from .shared import (
    is_linear, round_point, dist3d,
    get_or_add_node, rebuild_connectivity,
)


def build_initial_topology(geometry_data, cfg):
    tol = cfg["tolerances"]["node_merge"]
    min_seg = cfg["tolerances"]["min_seg"]

    nodes = []
    elements = []
    counter = [1]

    for elem in geometry_data:
        if not is_linear(elem):
            continue

        start = round_point(elem["geometry"]["start"])
        end = round_point(elem["geometry"]["end"])

        if dist3d(start, end) < min_seg:
            continue

        node_i = get_or_add_node(start, nodes, counter, tol)
        node_j = get_or_add_node(end, nodes, counter, tol)

        if node_i == node_j:
            continue

        elements.append({
            "element_id": elem["element_id"],
            "node_i": node_i,
            "node_j": node_j,
        })

    rebuild_connectivity(nodes, elements)
    print(f"[topology] Initial topology: {len(nodes)} nodes, {len(elements)} elements")
    return {"nodes": nodes, "elements": elements}
