"""
topology_helpers.shared — common geometry, node, and predicate utilities.

Rule: NO tolerance constants live here. Every function that needs a
tolerance receives it as an argument. All case-specific values come from
topology_config.json via the orchestrator (build_topology.py).
"""

import numpy as np


# --------------------------------------------------
# BASIC GEOMETRY
# --------------------------------------------------

def round_point(pt):
    return [round(float(pt[0]), 6), round(float(pt[1]), 6), round(float(pt[2]), 6)]


def np3(pt):
    return np.array(pt, dtype=float)


def dist3d(a, b):
    return float(np.linalg.norm(np3(a) - np3(b)))


def unit(v):
    v = np.array(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        return None
    return v / n


# --------------------------------------------------
# ROLE PREDICATES
# --------------------------------------------------

def is_linear(g):
    return (
        g.get("geometry_type") == "linear"
        and (g.get("geometry") or {}).get("start")
        and (g.get("geometry") or {}).get("end")
    )


def is_beam(g):
    inf = (g.get("inferred_type") or "").lower()
    role = (g.get("role") or "").lower()
    return "beam" in inf or role in {"beam", "member_structural", "member"}


def is_column(g):
    inf = (g.get("inferred_type") or "").lower()
    role = (g.get("role") or "").lower()
    return "column" in inf or role in {"column", "pile"}


def is_brace(g):
    inf = (g.get("inferred_type") or "").lower()
    role = (g.get("role") or "").lower()
    return (
        "brace" in inf or "strut" in inf or "tie" in inf or "cable" in inf
        or role in {"brace", "strut", "tie", "cable"}
    )


# --------------------------------------------------
# LINEAR GEOMETRY UPDATE
# --------------------------------------------------

def compute_local_axes(direction):
    ex = unit(direction)
    if ex is None:
        ex = np.array([1.0, 0.0, 0.0])

    ref = np.array([1.0, 0.0, 0.0]) if abs(ex[2]) > 0.9 else np.array([0.0, 0.0, 1.0])
    ey = np.cross(ref, ex)
    if np.linalg.norm(ey) < 1e-12:
        ref = np.array([0.0, 1.0, 0.0])
        ey = np.cross(ref, ex)
    ey /= np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    ez /= np.linalg.norm(ez)

    return {
        "ex": np.round(ex, 6).tolist(),
        "ey": np.round(ey, 6).tolist(),
        "ez": np.round(ez, 6).tolist(),
    }


def update_linear_geometry(g, start, end):
    start = np3(start)
    end = np3(end)
    v = end - start
    L = float(np.linalg.norm(v))

    geo = g.setdefault("geometry", {})
    geo["start"] = round_point(start)
    geo["end"] = round_point(end)
    geo["length"] = round(L, 4)

    if L > 1e-12:
        d = v / L
        geo["direction"] = np.round(d, 6).tolist()
        geo["local_axes"] = compute_local_axes(d)
    else:
        geo["direction"] = [1.0, 0.0, 0.0]
        geo["local_axes"] = compute_local_axes([1.0, 0.0, 0.0])


# --------------------------------------------------
# CLUSTERING / SNAPPING
# --------------------------------------------------

def cluster_1d(values, tol):
    vals = sorted(float(v) for v in values if v is not None)
    if not vals:
        return []
    clusters = [[vals[0]]]
    for v in vals[1:]:
        if abs(v - clusters[-1][-1]) <= tol:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return [round(float(sum(c) / len(c)), 6) for c in clusters]


def nearest_value(value, candidates):
    if not candidates:
        return None, None
    pairs = [(abs(float(value) - float(c)), float(c)) for c in candidates]
    return min(pairs, key=lambda x: x[0])


def snap_scalar(value, candidates, tol):
    d, c = nearest_value(value, candidates)
    if c is not None and d <= tol:
        return c, True
    return float(value), False


def point_to_segment_distance(p, a, b):
    p, a, b = np3(p), np3(a), np3(b)
    ab = b - a
    L2 = float(np.dot(ab, ab))
    if L2 < 1e-12:
        return float(np.linalg.norm(p - a)), 0.0, a
    t = float(np.dot(p - a, ab) / L2)
    t_clamped = max(0.0, min(1.0, t))
    foot = a + t_clamped * ab
    return float(np.linalg.norm(p - foot)), t_clamped, foot


def point_on_segment(p, a, b, tol, min_seg):
    """t ∈ (0,1) if p lies on segment a-b within tol, else None."""
    p, a, b = np3(p), np3(a), np3(b)
    ab = b - a
    L = np.linalg.norm(ab)
    if L < 1e-9:
        return None
    t = float(np.dot(p - a, ab) / (L * L))
    if t <= 1e-4 or t >= 1.0 - 1e-4:
        return None
    foot = a + t * ab
    if np.linalg.norm(foot - p) <= tol:
        if t * L < min_seg or (1.0 - t) * L < min_seg:
            return None
        return t
    return None


def segment_closest_points(a, b, c, d):
    """Closest points between lines a-b and c-d → (pa, pb, t, u) or None (parallel)."""
    a, b, c, d = np3(a), np3(b), np3(c), np3(d)
    r = b - a
    s = d - c
    w = a - c
    denom = np.dot(r, r) * np.dot(s, s) - np.dot(r, s) ** 2
    if abs(denom) < 1e-10:
        return None
    t = float((np.dot(r, s) * np.dot(s, w) - np.dot(s, s) * np.dot(r, w)) / denom)
    u = float((np.dot(r, r) * np.dot(s, w) - np.dot(r, s) * np.dot(r, w)) / denom)
    return a + t * r, c + u * s, t, u


# --------------------------------------------------
# NODE MANAGEMENT
# --------------------------------------------------

def find_existing_node(pt, nodes, tol):
    p = np3(pt)
    for node in nodes:
        if np.linalg.norm(p - np3(node["coord"])) <= tol:
            return node["node_id"]
    return None


def add_node(coord, nodes, counter):
    nid = counter[0]
    nodes.append({
        "node_id": nid,
        "coord": round_point(coord),
        "connected_elements": [],
    })
    counter[0] += 1
    return nid


def get_or_add_node(coord, nodes, counter, tol):
    existing = find_existing_node(coord, nodes, tol)
    if existing is not None:
        return existing
    return add_node(coord, nodes, counter)


def rebuild_connectivity(nodes, elements):
    nid_map = {n["node_id"]: n for n in nodes}
    for n in nodes:
        n["connected_elements"] = []
    for e in elements:
        for key in ("node_i", "node_j"):
            nid = e.get(key)
            if nid in nid_map:
                nid_map[nid]["connected_elements"].append(e["element_id"])


def find_geometry_by_id(geometry, eid):
    for g in geometry:
        if g.get("element_id") == eid:
            return g
    return None
