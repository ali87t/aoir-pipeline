"""
topo_brace_crosses — OPTIONAL: insert a shared node at brace/brace
crossings and split both braces.

When to enable (topology_config.json → steps.brace_crosses):
  true  — crossing connection is structural: buckling-length restraint is
          modelled, or a physical member frames into the crossing point.
  false — X-braces are continuous corner-to-corner diagonals (typical for
          modal/elastic analysis with tension-capable truss braces).
          No crossing node → no spurious out-of-plane local modes and no
          downstream merge/pinning machinery.

Default: false.
"""

import numpy as np

from .shared import (
    np3, dist3d, is_linear, is_brace,
    segment_closest_points, get_or_add_node,
    find_geometry_by_id, update_linear_geometry, rebuild_connectivity,
)


def _split_one_element_at_node(elem, mid_nid, elements, geometry, next_eid,
                               node_coord, min_seg):
    n1 = elem["node_i"]
    n2 = elem["node_j"]

    if mid_nid in (n1, n2):
        return False
    if dist3d(node_coord[n1], node_coord[mid_nid]) < min_seg:
        return False
    if dist3d(node_coord[mid_nid], node_coord[n2]) < min_seg:
        return False

    parent_id = elem["element_id"]
    old_j = elem["node_j"]
    elem["node_j"] = mid_nid

    new_eid = next_eid[0]
    next_eid[0] += 1

    elements.append({
        "element_id": new_eid,
        "node_i": mid_nid,
        "node_j": old_j,
        "_split_from": parent_id,
    })

    g = find_geometry_by_id(geometry, parent_id)
    if g is not None:
        import copy
        g2 = copy.deepcopy(g)
        g2["element_id"] = new_eid
        g2["_split_from"] = parent_id
        update_linear_geometry(g, node_coord[n1], node_coord[mid_nid])
        update_linear_geometry(g2, node_coord[mid_nid], node_coord[old_j])
        geometry.append(g2)

    return True


def refine_brace_crosses(geometry, topology, cfg):
    tol_cross = cfg["tolerances"]["brace_cross"]
    min_seg = cfg["tolerances"]["min_seg"]

    nodes = topology["nodes"]
    elements = topology["elements"]

    brace_ids = {g["element_id"] for g in geometry if is_linear(g) and is_brace(g)}

    all_eids = [e["element_id"] for e in elements if isinstance(e["element_id"], int)]
    next_eid = [max(all_eids) + 20000 if all_eids else 20000]
    node_counter = [max([n["node_id"] for n in nodes], default=0) + 1]

    crosses = 0

    # dict lookup instead of repeated linear scans (was O(n^3))
    elem_by_id = {e["element_id"]: e for e in elements}
    brace_eids = [e["element_id"] for e in elements if e["element_id"] in brace_ids]

    for i in range(len(brace_eids)):
        for j in range(i + 1, len(brace_eids)):
            ei = elem_by_id.get(brace_eids[i])
            ej = elem_by_id.get(brace_eids[j])
            if ei is None or ej is None:
                continue

            node_coord = {n["node_id"]: n["coord"] for n in nodes}

            a = node_coord.get(ei["node_i"])
            b = node_coord.get(ei["node_j"])
            c = node_coord.get(ej["node_i"])
            d = node_coord.get(ej["node_j"])
            if any(x is None for x in (a, b, c, d)):
                continue

            result = segment_closest_points(a, b, c, d)
            if result is None:
                continue
            pa, pb, t, u = result

            if not (0.01 < t < 0.99 and 0.01 < u < 0.99):
                continue
            if np.linalg.norm(pa - pb) > tol_cross:
                continue

            mid_pt = ((pa + pb) / 2.0).tolist()

            Li = float(np.linalg.norm(np3(b) - np3(a)))
            Lj = float(np.linalg.norm(np3(d) - np3(c)))
            di_end = min(t, 1.0 - t) * Li
            dj_end = min(u, 1.0 - u) * Lj

            split_i = di_end >= min_seg
            split_j = dj_end >= min_seg
            if not split_i and not split_j:
                continue

            mid_nid = get_or_add_node(mid_pt, nodes, node_counter, tol_cross)
            node_coord = {n["node_id"]: n["coord"] for n in nodes}

            did_split = False
            if split_i:
                did_split = _split_one_element_at_node(
                    ei, mid_nid, elements, geometry, next_eid, node_coord, min_seg
                ) or did_split
            if split_j:
                did_split = _split_one_element_at_node(
                    ej, mid_nid, elements, geometry, next_eid, node_coord, min_seg
                ) or did_split

            if did_split:
                crosses += 1
                # keep lookup map in sync with appended elements
                elem_by_id = {e["element_id"]: e for e in elements}

    rebuild_connectivity(nodes, elements)
    print(f"[topology] Brace crosses: {crosses}")
    return geometry, topology
