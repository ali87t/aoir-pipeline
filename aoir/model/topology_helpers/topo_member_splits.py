"""
topo_member_splits — split beams/columns at existing intermediate nodes.

Fixes: brace endpoint landing mid-beam, beam landing mid-column,
columns passing through storey levels without intermediate nodes.
"""

import copy

from .shared import (
    np3, is_linear, is_beam, is_column,
    point_on_segment, find_geometry_by_id,
    update_linear_geometry, rebuild_connectivity,
)


def split_element_into_chain(elem, chain, elements, geometry, next_eid, node_coord):
    """
    Split an element along a sorted node chain.
    First segment keeps the parent element_id; subsequent segments get
    synthetic IDs with _split_from lineage.
    """
    if len(chain) < 2:
        return 0

    parent_id = elem["element_id"]
    original_geom = find_geometry_by_id(geometry, parent_id)
    if original_geom is None:
        return 0

    elem["node_i"] = chain[0]
    elem["node_j"] = chain[1]
    update_linear_geometry(original_geom, node_coord[chain[0]], node_coord[chain[1]])

    added = 0
    for k in range(1, len(chain) - 1):
        new_eid = next_eid[0]
        next_eid[0] += 1

        elements.append({
            "element_id": new_eid,
            "node_i": chain[k],
            "node_j": chain[k + 1],
            "_split_from": parent_id,
        })

        g2 = copy.deepcopy(original_geom)
        g2["element_id"] = new_eid
        g2["_split_from"] = parent_id
        update_linear_geometry(g2, node_coord[chain[k]], node_coord[chain[k + 1]])
        geometry.append(g2)
        added += 1

    return added


def refine_primary_member_splits(geometry, topology, cfg):
    tol_split = cfg["tolerances"]["split"]
    min_seg = cfg["tolerances"]["min_seg"]

    nodes = topology["nodes"]
    elements = topology["elements"]

    geom_map = {g["element_id"]: g for g in geometry if is_linear(g)}
    node_coord = {n["node_id"]: n["coord"] for n in nodes}

    all_eids = [e["element_id"] for e in elements if isinstance(e["element_id"], int)]
    next_eid = [max(all_eids) + 10000 if all_eids else 10000]

    total_new_segments = 0
    processed = set()

    for e in list(elements):
        eid = e["element_id"]
        if eid in processed:
            continue

        g = geom_map.get(eid)
        if g is None:
            continue

        # only primary members — brace crossings handled by topo_brace_crosses
        if not (is_beam(g) or is_column(g)):
            continue

        n1 = e["node_i"]
        n2 = e["node_j"]
        a = np3(node_coord[n1])
        b = np3(node_coord[n2])

        internal = []
        for n in nodes:
            nk = n["node_id"]
            if nk in (n1, n2):
                continue
            t = point_on_segment(n["coord"], a, b, tol_split, min_seg)
            if t is not None:
                internal.append((t, nk))

        if not internal:
            continue

        internal.sort(key=lambda x: x[0])
        chain = [n1] + [nk for _, nk in internal] + [n2]

        chain_clean = []
        for nk in chain:
            if not chain_clean or chain_clean[-1] != nk:
                chain_clean.append(nk)

        if len(chain_clean) <= 2:
            continue

        total_new_segments += split_element_into_chain(
            e, chain_clean, elements, geometry, next_eid, node_coord
        )
        processed.add(eid)

    rebuild_connectivity(nodes, elements)
    print(f"[topology] Primary member splits: {total_new_segments} new segments")
    return geometry, topology
