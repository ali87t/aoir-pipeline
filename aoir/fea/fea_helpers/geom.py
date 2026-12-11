"""
fea_helpers/geom.py — plan/section geometry utilities.

Extracted verbatim from fea_basic.py. No behaviour change.
"""

import math


def polygon_area_3d(pts: list) -> float:
    """
    Area of a 3D planar polygon via cross product triangulation.
    Works for any orientation — vertical walls, horizontal slabs, inclined surfaces.
    No numpy required.
    """
    if len(pts) < 3:
        return 0.0

    def _cross(a, b):
        return [a[1]*b[2] - a[2]*b[1],
                a[2]*b[0] - a[0]*b[2],
                a[0]*b[1] - a[1]*b[0]]

    p0       = pts[0]
    area_vec = [0.0, 0.0, 0.0]
    for i in range(1, len(pts) - 1):
        v1 = [pts[i][k]   - p0[k] for k in range(3)]
        v2 = [pts[i+1][k] - p0[k] for k in range(3)]
        c  = _cross(v1, v2)
        area_vec = [area_vec[k] + c[k] for k in range(3)]

    return math.sqrt(sum(x**2 for x in area_vec)) / 2.0


# ─────────────────────────────────────────────────────────────────────────────
# Plan polygons
# ─────────────────────────────────────────────────────────────────────────────
def floor_polygon(node_xy, edges):
    """
    Outer boundary of a floor, traced from its beam network.

    node_xy : {node_id: (x, y)}
    edges   : iterable of (node_i, node_j)

    Returns the boundary as a counter-clockwise list of (x, y), or None when the
    network is too sparse or disconnected to trace (caller falls back to the
    bounding box).

    Method: start at the lowest-leftmost node heading downward, then at each
    node take the neighbour at the smallest counter-clockwise angle from the
    reversed incoming direction. That is the standard planar-graph outer-face
    walk; it follows re-entrant corners correctly, so an L-shaped or U-shaped
    plan gives its true outline rather than its bounding box. Interior holes are
    not represented.
    """
    adj = {}
    for a, b in edges:
        if a not in node_xy or b not in node_xy or a == b:
            continue
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    if len(adj) < 3:
        return None

    start = min(adj, key=lambda n: (node_xy[n][0], node_xy[n][1]))
    cur, prev = start, None
    d = (0.0, -1.0)
    order, guard = [], 0

    while True:
        guard += 1
        if guard > 20000:
            return None
        order.append(cur)

        cands = [n for n in adj[cur] if n != prev] or list(adj[cur])
        if not cands:
            return None

        base = math.atan2(-d[1], -d[0])
        best, best_ang = None, None
        for n in cands:
            vx = node_xy[n][0] - node_xy[cur][0]
            vy = node_xy[n][1] - node_xy[cur][1]
            ang = (math.atan2(vy, vx) - base) % (2.0 * math.pi)
            if ang < 1e-12:
                ang += 2.0 * math.pi
            if best_ang is None or ang < best_ang:
                best, best_ang = n, ang

        vx = node_xy[best][0] - node_xy[cur][0]
        vy = node_xy[best][1] - node_xy[cur][1]
        L = math.hypot(vx, vy) or 1.0
        d = (vx / L, vy / L)
        prev, cur = cur, best
        if cur == start:
            break

    if len(order) < 3:
        return None
    return [node_xy[n] for n in order]


def polygon_plan_props(pts):
    """
    Area, centroid and polar second moment of a closed plan polygon.

    Returns (area, cx, cy, J_c) with J_c = integral of r^2 dA about the
    centroid. For a uniform areal mass m the rotational inertia about the
    centroid is  Izz = m * J_c / area,  which reduces to m(a^2+b^2)/12 for an
    a x b rectangle.

    Returns None for a degenerate polygon.
    """
    n = len(pts)
    if n < 3:
        return None

    A2 = 0.0
    cx = cy = 0.0
    Ix = Iy = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        cr = x1 * y2 - x2 * y1
        A2 += cr
        cx += (x1 + x2) * cr
        cy += (y1 + y2) * cr
        Ix += cr * (y1 * y1 + y1 * y2 + y2 * y2)
        Iy += cr * (x1 * x1 + x1 * x2 + x2 * x2)

    area = A2 / 2.0
    if abs(area) < 1e-9:
        return None

    cx /= (3.0 * A2)
    cy /= (3.0 * A2)
    Ix /= 12.0
    Iy /= 12.0

    if area < 0:                      # ensure positive area / consistent signs
        area, Ix, Iy = -area, -Ix, -Iy

    J0 = Ix + Iy                      # about the origin
    J_c = J0 - area * (cx * cx + cy * cy)
    return area, cx, cy, J_c
