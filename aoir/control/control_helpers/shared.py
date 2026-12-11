"""
shared.py — Shared utility functions for control helpers.
All ctrl_*.py modules import from here.
"""

import math


def dist2D(a, b):
    return math.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)


def dist3D(a, b):
    return math.sqrt(sum((x - y)**2 for x, y in zip(a, b)))


def node_refs(T):
    """Snapshot copies — safe for comparison, not for mutation."""
    return {n["node_id"]: n["coord"][:] for n in T["nodes"]}


def node_live(T):
    """Live references into T['nodes'] — mutations propagate."""
    return {n["node_id"]: n["coord"] for n in T["nodes"]}


def sync_geometry(G, T):
    """Push current node coords into geometry start/end."""
    coords  = node_refs(T)
    e_nodes = {e["element_id"]: e for e in T["elements"]}
    for g in G:
        if g["geometry_type"] == "linear" and g["element_id"] in e_nodes:
            e = e_nodes[g["element_id"]]
            g["geometry"]["start"] = coords[e["node_i"]][:]
            g["geometry"]["end"]   = coords[e["node_j"]][:]
    return G


def rebuild_connectivity(T):
    nid_map = {n["node_id"]: n for n in T["nodes"]}
    for n in T["nodes"]:
        n["connected_elements"] = []
    for e in T["elements"]:
        for key in ("node_i", "node_j"):
            nid = e[key]
            if nid in nid_map:
                nid_map[nid]["connected_elements"].append(e["element_id"])
