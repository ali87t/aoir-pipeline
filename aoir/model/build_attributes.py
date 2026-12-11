import json
import math
import os
import numpy as np


# --------------------------------------------------
# PATHS
# --------------------------------------------------

from aoir import paths

RAW_PATH  = paths.RAW_EXTRACTED
GEO_PATH  = os.path.join(paths.AO_IR_DIR, "geometry.json")
TOP_PATH  = os.path.join(paths.AO_IR_DIR, "topology.json")
OUT_PATH  = os.path.join(paths.AO_IR_DIR, "attributes.json")


# --------------------------------------------------
# PSET HELPERS
# --------------------------------------------------

def _pset_value(psets, key):
    for pset in psets.values():
        if key in pset:
            return pset[key]
    return None


def _pset_bool(psets, key):
    val = _pset_value(psets, key)
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.lower() in ("true", "yes", "1")
    return None


# --------------------------------------------------
# LOCAL AXIS ANGLE
# --------------------------------------------------

def compute_local_axis_angle(elem_direction, x_axis):
    """
    Section rotation angle (degrees) about the element axis.
    FEA convention:
      - Vertical elements  : default local 2 = global +X
      - Inclined/horizontal: default local 2 = global +Z projected onto section plane

    For diagonal elements (braces) elem_direction comes from PCA geometry,
    not from IFC placement — passed in explicitly.
    """
    if not elem_direction or not x_axis:
        return 0.0

    ed  = np.array(elem_direction, dtype=float)
    xa  = np.array(x_axis, dtype=float)
    Z   = np.array([0.0, 0.0, 1.0])
    X   = np.array([1.0, 0.0, 0.0])

    sec_x = xa - np.dot(xa, ed) * ed
    norm  = np.linalg.norm(sec_x)
    if norm < 1e-6:
        return 0.0
    sec_x /= norm

    is_vertical = abs(abs(np.dot(ed, Z)) - 1.0) < 1e-4

    if is_vertical:
        ref = X - np.dot(X, ed) * ed
    else:
        ref = Z - np.dot(Z, ed) * ed

    ref_norm = np.linalg.norm(ref)
    if ref_norm < 1e-6:
        return 0.0
    ref /= ref_norm

    cos_a = float(np.clip(np.dot(ref, sec_x), -1.0, 1.0))
    sin_a = float(np.dot(np.cross(ref, sec_x), ed))

    return round(math.degrees(math.atan2(sin_a, cos_a)), 4)


# --------------------------------------------------
# SECTION REFERENCE
# --------------------------------------------------

def get_section_reference(raw_elem):
    """
    Priority:
      1. profile.parameters.ProfileName
      2. Pset_BeamCommon / Pset_ColumnCommon / Pset_MemberCommon .Reference
      3. Any pset with a Reference key
    """
    prof_name = raw_elem.get("profile", {}).get("parameters", {}).get("ProfileName")
    if prof_name:
        return prof_name

    psets = raw_elem.get("property_sets", {})
    for pset_name in ("Pset_BeamCommon", "Pset_ColumnCommon", "Pset_MemberCommon"):
        ref = psets.get(pset_name, {}).get("Reference")
        if ref:
            return ref

    for pset in psets.values():
        ref = pset.get("Reference")
        if ref:
            return ref

    return None


# --------------------------------------------------
# MATERIAL HINT
# --------------------------------------------------

# roles where steel is the default material hint
STEEL_ROLES = {"brace", "cable", "strut", "tie", "member_structural"}

def get_material_hint(raw_elem):
    """
    Return 'STEEL' or 'CONCRETE' hint based on role and material name.
    Used downstream in fea_basic for section resolution fallback.
    """
    role     = raw_elem.get("structural_role", {}).get("role", "")
    mat_name = (raw_elem.get("material", {}).get("name") or "").lower()

    if role in STEEL_ROLES:
        return "STEEL"
    if "steel" in mat_name or "s235" in mat_name or "s355" in mat_name:
        return "STEEL"
    if "concrete" in mat_name or "c25" in mat_name or "c30" in mat_name:
        return "CONCRETE"
    return None   # unknown — fea_basic will decide from section reference


# --------------------------------------------------
# BUILD SINGLE ELEMENT ATTRIBUTES
# --------------------------------------------------

def build_element_attrs(elem_id, global_id, name, ifc_class,
                        predefined_type, role, raw_elem, geo_elem):
    """
    Build the attributes dict for one element (original or split).
    geo_elem provides the geometry-derived direction (PCA for braces).
    raw_elem provides placement, profile, material, psets.
    """
    placement = raw_elem.get("placement", {})
    section   = raw_elem.get("section", {})
    profile   = raw_elem.get("profile", {})
    material  = raw_elem.get("material", {})
    psets     = raw_elem.get("property_sets", {})

    # prefer geometry direction (PCA-corrected) over raw bbox direction
    if geo_elem and geo_elem.get("geometry_type") == "linear":
        elem_dir = geo_elem["geometry"].get("direction")
    else:
        elem_dir = section.get("elem_direction")

    x_axis = placement.get("x_axis")
    angle  = compute_local_axis_angle(elem_dir, x_axis)

    roll = _pset_value(psets, "Roll")

    return {
        "element_id":      elem_id,
        "global_id":       global_id,
        "name":            name,
        "ifc_class":       ifc_class,
        "predefined_type": predefined_type,
        "role":            role,

        # --- placement / orientation ---
        "placement": {
            "origin": placement.get("origin"),
            "x_axis": placement.get("x_axis"),
            "y_axis": placement.get("y_axis"),
            "z_axis": placement.get("z_axis"),
        },

        # --- section ---
        "section": {
            "reference":        get_section_reference(raw_elem),
            "profile_type":     profile.get("profile_type"),
            "profile_params":   profile.get("parameters", {}),
            "width":            section.get("width"),
            "depth":            section.get("depth"),
            "elem_direction":   elem_dir,
            "local_axis_angle": angle,
            "roll_ifc":         roll,
        },

        # --- material ---
        "material": {
            "name":        material.get("name"),
            "source_type": material.get("source_type"),
            "details":     material.get("details", {}),
            "properties":  material.get("properties"),   # E/rho/nu from extractor
            "hint":        get_material_hint(raw_elem),
        },

        # --- storey (authored Revit level, from extractor) ---
        "storey": raw_elem.get("storey"),

        # --- structural flags ---
        "structural": {
            "load_bearing": _pset_bool(psets, "LoadBearing"),
            "is_external":  _pset_value(psets, "IsExternal"),
            "slope":        _pset_value(psets, "Slope"),
            "roll":         roll,
        },

        # --- property sets ---
        "property_sets": psets,
    }


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def build_attributes(raw_path, geo_path, top_path, out_path):

    with open(raw_path) as f:
        raw_list = json.load(f)

    with open(geo_path) as f:
        geo_list = json.load(f)

    with open(top_path) as f:
        topology = json.load(f)

    # lookup maps
    raw_by_id = {e["id"]: e for e in raw_list}
    geo_by_id = {g["element_id"]: g for g in geo_list}

    # split element map: new_id → parent_id
    split_map = {
        e["element_id"]: e["_split_from"]
        for e in topology["elements"]
        if "_split_from" in e
    }

    # all element IDs in topology (authoritative list after splitting)
    topo_ids = [e["element_id"] for e in topology["elements"]]

    elements = []
    n_original = 0
    n_split    = 0
    n_missing  = 0

    for eid in topo_ids:

        if eid in split_map:
            # --- split element: inherit from parent ---
            parent_id = split_map[eid]
            raw_elem  = raw_by_id.get(parent_id)
            geo_elem  = geo_by_id.get(eid)           # geometry was cloned per half

            if raw_elem is None:
                n_missing += 1
                continue

            role            = raw_elem.get("structural_role", {}).get("role", "review")
            parent_global   = raw_elem.get("global_id", "")
            global_id       = f"{parent_global}_s{eid}"   # unique synthetic global id
            name            = raw_elem.get("name")

            attrs = build_element_attrs(
                elem_id        = eid,
                global_id      = global_id,
                name           = name,
                ifc_class      = raw_elem["ifc_class"],
                predefined_type= raw_elem.get("predefined_type"),
                role           = role,
                raw_elem       = raw_elem,
                geo_elem       = geo_elem,
            )
            attrs["_split_from"] = parent_id
            elements.append(attrs)
            n_split += 1

        else:
            # --- original element ---
            raw_elem = raw_by_id.get(eid)
            geo_elem = geo_by_id.get(eid)

            if raw_elem is None:
                n_missing += 1
                continue

            role = raw_elem.get("structural_role", {}).get("role", "review")

            attrs = build_element_attrs(
                elem_id        = eid,
                global_id      = raw_elem.get("global_id", ""),
                name           = raw_elem.get("name"),
                ifc_class      = raw_elem["ifc_class"],
                predefined_type= raw_elem.get("predefined_type"),
                role           = role,
                raw_elem       = raw_elem,
                geo_elem       = geo_elem,
            )
            elements.append(attrs)
            n_original += 1

    out = {"elements": elements}

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"Attributes built — {n_original} original, {n_split} split, {n_missing} missing")
    print(f"Total: {len(elements)} elements → {out_path}")


# --------------------------------------------------
# EXECUTE
# --------------------------------------------------

if __name__ == "__main__":
    build_attributes(RAW_PATH, GEO_PATH, TOP_PATH, OUT_PATH)