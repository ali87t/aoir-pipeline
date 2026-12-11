import json
import os
import numpy as np
from scipy.spatial import ConvexHull
from aoir.model.structural_classifier import classify_by_geometry


# --------------------------------------------------
# ROLE REGISTRIES
# --------------------------------------------------

# Roles that are always linear regardless of geometry classifier
LINEAR_ROLES = {
    "column", "pile",
    "beam",
    "member_structural",
    "brace", "cable", "strut", "tie",   # proxy elements — extend here
}

# Roles that are always surface
SURFACE_ROLES = {
    "slab", "wall", "plate_structural",
}

# Roles mapped to inferred_type label
ROLE_TO_INFERRED = {
    "column":            "column_candidate",
    "pile":              "column_candidate",
    "beam":              "beam_candidate",
    "member_structural": "beam_candidate",
    "slab":              "slab_candidate",
    "wall":              "wall_candidate",
    "brace":             "brace_candidate",
    "cable":             "cable_candidate",
    "strut":             "strut_candidate",
    "tie":               "tie_candidate",
    # add new proxy roles here — they automatically get linear geometry
}


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def load_raw(path):
    with open(path, "r") as f:
        return json.load(f)


def save_geometry(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def centroid(points):
    pts = np.array(points)
    return np.round(pts.mean(axis=0), 4).tolist()


def compute_local_axes(direction):
    ex  = np.array(direction, dtype=float)
    ref = np.array([1.0, 0.0, 0.0]) if abs(ex[2]) > 0.9 else np.array([0.0, 0.0, 1.0])
    ey  = np.cross(ref, ex)
    ey /= np.linalg.norm(ey)
    ez  = np.cross(ex, ey)
    ez /= np.linalg.norm(ez)
    return {
        "ex": np.round(ex, 6).tolist(),
        "ey": np.round(ey, 6).tolist(),
        "ez": np.round(ez, 6).tolist(),
    }


def dominant_axis_from_bbox(points):
    """
    Axis from bbox longest span.
    Works for axis-aligned elements.
    For diagonal elements (braces) use pca_axis instead.
    """
    pts       = np.array(points, dtype=float)
    mn        = pts.min(axis=0)
    mx        = pts.max(axis=0)
    extents   = mx - mn
    axis_idx  = int(np.argmax(extents))
    direction = np.zeros(3)
    direction[axis_idx] = 1.0
    projections = pts[:, axis_idx]
    c           = pts.mean(axis=0)
    start = c.copy(); start[axis_idx] = projections.min()
    end   = c.copy(); end[axis_idx]   = projections.max()
    return {
        "start":     np.round(start, 4).tolist(),
        "end":       np.round(end,   4).tolist(),
        "length":    round(float(projections.max() - projections.min()), 4),
        "direction": direction.tolist(),
    }


def pca_axis(points):
    """
    PCA-based element axis — correct for diagonal elements (braces, cables).
    Principal component = extrusion direction.
    Start/end = extreme projections along that axis.
    """
    pts  = np.array(points, dtype=float)
    ctr  = pts.mean(axis=0)
    _, _, Vt = np.linalg.svd(pts - ctr, full_matrices=False)
    direction = Vt[0]                          # first principal component
    if direction[np.argmax(np.abs(direction))] < 0:
        direction = -direction                 # canonical orientation

    proj  = pts @ direction
    start = ctr + direction * (proj.min() - np.dot(ctr, direction))
    end   = ctr + direction * (proj.max() - np.dot(ctr, direction))

    return {
        "start":     np.round(start, 4).tolist(),
        "end":       np.round(end,   4).tolist(),
        "length":    round(float(proj.max() - proj.min()), 4),
        "direction": np.round(direction, 6).tolist(),
    }


def is_diagonal(points, threshold=0.15):
    """
    True if element is not axis-aligned — signals PCA axis should be used.
    threshold: max fraction of non-dominant span vs dominant span.
    """
    pts     = np.array(points, dtype=float)
    spans   = pts.max(axis=0) - pts.min(axis=0)
    sorted_ = np.sort(spans)[::-1]
    if sorted_[0] < 1e-6:
        return False
    return (sorted_[1] / sorted_[0]) > threshold


def axis_to_linear_geometry(axis_points):
    """
    Linear geometry from an authored IFC Axis polyline (extractor field 'axis').
    Uses first/last points — straight members. Returns None for degenerate axes.
    """
    s = np.array(axis_points[0], dtype=float)
    e = np.array(axis_points[-1], dtype=float)
    v = e - s
    L = float(np.linalg.norm(v))
    if L < 1e-6:
        return None
    d = v / L
    if d[np.argmax(np.abs(d))] < 0:
        d, s, e = -d, e, s   # canonical orientation
    return {
        "start":     np.round(s, 4).tolist(),
        "end":       np.round(e, 4).tolist(),
        "length":    round(L, 4),
        "direction": np.round(d, 6).tolist(),
    }


def build_linear_geometry(verts, role, axis_points=None):
    """
    Axis source priority:
      1. authored IFC Axis representation (exact analytical centerline)
      2. PCA (braces/cables and any diagonal element)
      3. bbox longest axis (axis-aligned columns/beams — faster, sufficient)
    """
    if axis_points and len(axis_points) >= 2:
        axis = axis_to_linear_geometry(axis_points)
        if axis is not None:
            axis["source"] = "ifc_axis"
            axis["local_axes"] = compute_local_axes(axis["direction"])
            return axis

    if role in ("brace", "cable", "strut", "tie") or is_diagonal(verts):
        axis = pca_axis(verts)
        axis["source"] = "pca"
    else:
        axis = dominant_axis_from_bbox(verts)
        axis["source"] = "bbox"

    local_axes = compute_local_axes(axis["direction"])
    axis["local_axes"] = local_axes
    return axis


def bounding_box(points):
    pts = np.array(points, dtype=float)
    return {
        "centroid": centroid(points),
        "bbox_min": np.round(pts.min(axis=0), 4).tolist(),
        "bbox_max": np.round(pts.max(axis=0), 4).tolist(),
    }


# --------------------------------------------------
# SURFACE FOOTPRINT
# --------------------------------------------------

def surface_footprint(points):
    """
    Footprint polygon for slab / wall / plate elements.
    thickness = smallest bbox span.
    footprint = convex hull projected to mid-plane.
    """
    pts   = np.array(points, dtype=float)
    mn    = pts.min(axis=0)
    mx    = pts.max(axis=0)
    spans = mx - mn

    thin_idx  = int(np.argmin(spans))
    thickness = round(float(spans[thin_idx]), 4)
    level     = round(float((mn[thin_idx] + mx[thin_idx]) / 2), 4)

    normal           = [0.0, 0.0, 0.0]
    normal[thin_idx] = 1.0

    plane_axes = [i for i in range(3) if i != thin_idx]
    pts_2d     = pts[:, plane_axes]

    try:
        hull    = ConvexHull(pts_2d)
        hull_2d = pts_2d[hull.vertices]
    except Exception:
        hull_2d = np.array([
            [pts_2d[:, 0].min(), pts_2d[:, 1].min()],
            [pts_2d[:, 0].max(), pts_2d[:, 1].min()],
            [pts_2d[:, 0].max(), pts_2d[:, 1].max()],
            [pts_2d[:, 0].min(), pts_2d[:, 1].max()],
        ])

    footprint = []
    for p2 in hull_2d:
        p3 = [0.0, 0.0, 0.0]
        for i, ax in enumerate(plane_axes):
            p3[ax] = round(float(p2[i]), 4)
        p3[thin_idx] = level
        footprint.append(p3)

    return {
        "centroid":  centroid(points),
        "bbox_min":  np.round(mn, 4).tolist(),
        "bbox_max":  np.round(mx, 4).tolist(),
        "normal":    normal,
        "thickness": thickness,
        "level":     level,
        "footprint": footprint,
    }


# --------------------------------------------------
# INFERRED TYPE RESOLUTION
# --------------------------------------------------


def resolve_inferred_type(elem):
    """
    Determine inferred_type from structural_role first (set by extractor),
    then fall back to ifc_class, then geometry classifier.

    Priority:
      1. structural_role.role in ROLE_TO_INFERRED  → direct mapping
         ifc_extractor.py is the authoritative source for structural role.
         For IfcColumn elements, it uses Pset_ColumnCommon.Reference to
         distinguish true columns (HEB/HEA) from braces (RO/CHS/L-angle),
         regardless of the element's geometric orientation.
      2. ifc_class fallback for standard classes not in role map
      3. geometry classifier                        → aspect ratio heuristic
    """
    role      = elem.get("structural_role", {}).get("role")
    ifc_class = elem["ifc_class"]
    verts     = elem["vertices"]

    # 1. role-based — extractor is authoritative (includes IfcColumn braces)
    if role in ROLE_TO_INFERRED:
        return ROLE_TO_INFERRED[role]

    # 2. ifc_class fallback for standard classes not in role map
    CLASS_MAP = {
        "IfcBeam":               "beam_candidate",
        "IfcBeamStandardCase":   "beam_candidate",
        "IfcColumn":             "column_candidate",
        "IfcColumnStandardCase": "column_candidate",
        "IfcPile":               "column_candidate",
        "IfcSlab":               "slab_candidate",
        "IfcWall":               "wall_candidate",
        "IfcWallStandardCase":   "wall_candidate",
        "IfcRoof":               "roof_candidate",
        "IfcFooting":            "footing_candidate",
    }
    if ifc_class in CLASS_MAP:
        return CLASS_MAP[ifc_class]

    # 3. geometry classifier for anything remaining
    return classify_by_geometry(verts)



# --------------------------------------------------
# MAIN AO-IR GEOMETRY BUILDER
# --------------------------------------------------

def build_geometry(raw_data):

    geometry_elements = []
    skipped           = 0

    for elem in raw_data:

        verts = elem.get("vertices")
        if not verts:
            continue

        # filter non-structural (keep flag from extractor)
        role_info = elem.get("structural_role", {})
        if not role_info.get("keep", True):
            skipped += 1
            continue

        role     = role_info.get("role", "review")
        inferred = resolve_inferred_type(elem)

        # --- geometry construction ---
        if role in LINEAR_ROLES or inferred.endswith("_candidate") and inferred in (
            "beam_candidate", "column_candidate",
            "brace_candidate", "cable_candidate",
            "strut_candidate", "tie_candidate",
            "member_candidate",
        ):
            geometry_type = "linear"
            geometry      = build_linear_geometry(verts, role, elem.get("axis"))

        elif role in SURFACE_ROLES or inferred in (
            "slab_candidate", "wall_candidate",
            "roof_candidate", "plate_candidate",
        ):
            geometry_type = "surface"
            geometry      = surface_footprint(verts)

        elif inferred == "footing_candidate":
            geometry_type = "solid"
            geometry      = bounding_box(verts)

        else:
            geometry_type = "solid"
            geometry      = bounding_box(verts)

        geometry_elements.append({
            "element_id":    elem["id"],
            "global_id":     elem["global_id"],
            "name":          elem.get("name"),
            "ifc_class":     elem["ifc_class"],
            "role":          role,
            "inferred_type": inferred,
            "geometry_type": geometry_type,
            "geometry":      geometry,
        })

    print(f"Geometry built: {len(geometry_elements)} elements, {skipped} non-structural skipped.")
    return geometry_elements


# --------------------------------------------------
# EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    from aoir import paths
    raw_path = paths.RAW_EXTRACTED
    out_path = os.path.join(paths.AO_IR_DIR, "geometry.json")

    raw_data      = load_raw(raw_path)
    geometry_data = build_geometry(raw_data)
    save_geometry(geometry_data, out_path)

    print(f"Saved → {out_path}")