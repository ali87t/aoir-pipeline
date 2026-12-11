"""
topo_grid_snap — XY grid reconstruction and beam/column endpoint snapping.
"""

from .shared import (
    is_linear, is_beam, is_column, is_brace,
    cluster_1d, snap_scalar, update_linear_geometry,
)
from .topo_levels import snap_z_to_levels


def build_xy_grid(geometry_data, cfg):
    """
    X/Y grid lines from beams and columns.
    Braces excluded — their PCA endpoints often stop short of joints.
    """
    tol = cfg["tolerances"]["grid_cluster"]
    xs, ys = [], []

    for g in geometry_data:
        if not is_linear(g):
            continue
        if not (is_beam(g) or is_column(g)):
            continue
        s = g["geometry"]["start"]
        e = g["geometry"]["end"]
        xs.extend([s[0], e[0]])
        ys.extend([s[1], e[1]])

    # fallback when classifier finds too few beams/columns
    if len(xs) < 4 or len(ys) < 4:
        for g in geometry_data:
            if not is_linear(g) or is_brace(g):
                continue
            s = g["geometry"]["start"]
            e = g["geometry"]["end"]
            xs.extend([s[0], e[0]])
            ys.extend([s[1], e[1]])

    x_grid = cluster_1d(xs, tol)
    y_grid = cluster_1d(ys, tol)

    print(f"[topology] XY grid: {len(x_grid)} X-lines, {len(y_grid)} Y-lines")
    print(f"           X = {x_grid}")
    print(f"           Y = {y_grid}")
    return x_grid, y_grid


def make_joint_candidates(x_grid, y_grid, levels):
    """Potential frame joints = grid intersections at known levels."""
    return [
        [float(x), float(y), float(z)]
        for z in levels for y in y_grid for x in x_grid
    ]


def snap_beam_column_endpoints(geometry_data, x_grid, y_grid, levels, cfg):
    xy_tol = cfg["tolerances"]["xy_snap"]
    z_tol = cfg["tolerances"]["level_snap"]
    updated = 0

    for g in geometry_data:
        if not is_linear(g):
            continue
        if not (is_beam(g) or is_column(g)):
            continue

        s = list(g["geometry"]["start"])
        e = list(g["geometry"]["end"])

        changed = False
        for pt in (s, e):
            x_new, okx = snap_scalar(pt[0], x_grid, xy_tol)
            y_new, oky = snap_scalar(pt[1], y_grid, xy_tol)
            z_new, okz = snap_z_to_levels(pt[2], levels, z_tol)
            if okx:
                pt[0] = x_new
                changed = True
            if oky:
                pt[1] = y_new
                changed = True
            if okz:
                pt[2] = z_new
                changed = True

        if changed:
            update_linear_geometry(g, s, e)
            updated += 1

    print(f"[topology] Beam/column endpoint snap: {updated} elements updated")
    return geometry_data
