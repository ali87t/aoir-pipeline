import numpy as np

def classify_by_geometry(points, tol_ratio=3.0):
    """
    Classify element based purely on bounding box extents.
    """

    pts = np.array(points)

    mn = pts.min(axis=0)
    mx = pts.max(axis=0)

    dx = mx[0] - mn[0]
    dy = mx[1] - mn[1]
    dz = mx[2] - mn[2]

    extents = np.array([dx, dy, dz])

    largest_axis = np.argmax(extents)

    # column
    if largest_axis == 2 and dz > tol_ratio * max(dx, dy):
        return "column_candidate"

    # wall
    if dz > tol_ratio * min(dx, dy) and min(dx, dy) < 0.5 * max(dx, dy):
        return "wall_candidate"

    # beam
    if largest_axis in [0, 1] and max(dx, dy) > tol_ratio * dz:
        return "beam_candidate"

    # slab
    if dz < min(dx, dy) * 0.3:
        return "slab_candidate"

    # roof (fallback thin)
    if dz < 0.5 * min(dx, dy):
        return "roof_candidate"

    return "solid"