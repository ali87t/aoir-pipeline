import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.placement
import json
import os
import numpy as np

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

SETTINGS = ifcopenshell.geom.settings()
SETTINGS.set(SETTINGS.DISABLE_OPENING_SUBTRACTIONS, True)
SETTINGS.set(SETTINGS.USE_WORLD_COORDS, True)


# --------------------------------------------------
# STRUCTURAL ROLE TAGGING
# --------------------------------------------------

# IFC class → role (definitive — no geometry check needed)
IFC_ROLE_MAP = {
    # structural — keep
    "IfcColumn":             "column",
    "IfcColumnStandardCase": "column",
    "IfcBeam":               "beam",
    "IfcBeamStandardCase":   "beam",
    "IfcWall":               "wall",
    "IfcWallStandardCase":   "wall",
    "IfcSlab":               "slab",
    "IfcPile":               "pile",
    "IfcMember":             "member",       # review — load-bearing + name check applied
    "IfcPlate":              "plate",        # review — load-bearing check applied

    # foundations — defer to support step
    "IfcFooting":            "footing",

    # non-structural — remove
    "IfcRailing":            "railing",
    "IfcStair":              "stair",
    "IfcStairFlight":        "stair",
    "IfcDoor":               "non_structural",
    "IfcWindow":             "non_structural",
    "IfcFurnishingElement":  "non_structural",
    "IfcOpeningElement":     "non_structural",
    "IfcCurtainWall":        "curtain_wall",  # review — load-bearing check applied
    "IfcFlowFitting":        "review",        # MEP class — name-pattern check applied (cables)
    "IfcCovering":           "non_structural",
    "IfcBuildingElementProxy": "review",      # name check applied first
    "IfcSpace":              "non_structural",
    "IfcSite":               "non_structural",
    "IfcBuildingStorey":     "non_structural",
}

# --------------------------------------------------
# ROLE HELPER REGISTRY
# role → "module_path:function_name"
# Called after record build; result stored under record[<role>_data].
# Soft-fails on ImportError (helper not yet implemented).
# Extend here to support new element types.
# --------------------------------------------------

ROLE_HELPERS = {
    "cable":       ("helpers.cable_extractor", "get_cable_data",  "cable_data"),
    "glass_panel": ("helpers.glass_extractor", "get_glass_data",  "glass_data"),
    # "tie":       ("helpers.tie_extractor",   "get_tie_data",    "tie_data"),
}

# --------------------------------------------------
# MATERIAL NAME → MECHANICAL PROPERTIES FALLBACK
# Used when IFC carries no authored mechanical properties (typical Revit).
# name substring → (E [Pa], rho [kg/m3], nu)
# --------------------------------------------------

MATERIAL_NAME_PROPS = {
    "s235":  {"E": 210e9, "rho": 7850.0, "nu": 0.3, "grade": "S235"},
    "s275":  {"E": 210e9, "rho": 7850.0, "nu": 0.3, "grade": "S275"},
    "s355":  {"E": 210e9, "rho": 7850.0, "nu": 0.3, "grade": "S355"},
    "acciaio": {"E": 210e9, "rho": 7850.0, "nu": 0.3, "grade": "STEEL_GENERIC"},
    "steel": {"E": 210e9, "rho": 7850.0, "nu": 0.3, "grade": "STEEL_GENERIC"},
    "c25":   {"E": 31e9,  "rho": 2500.0, "nu": 0.2, "grade": "C25/30"},
    "c30":   {"E": 33e9,  "rho": 2500.0, "nu": 0.2, "grade": "C30/37"},
    "calcestruzzo": {"E": 31e9, "rho": 2500.0, "nu": 0.2, "grade": "CONCRETE_GENERIC"},
    "concrete":     {"E": 31e9, "rho": 2500.0, "nu": 0.2, "grade": "CONCRETE_GENERIC"},
    # add more grades here as needed
}

# roles that get a load-bearing check to promote/demote
REVIEW_ROLES = {"member", "plate", "curtain_wall", "review"}

# non-structural roles — extracted but flagged, removed in pre_filter
REMOVE_ROLES = {"railing", "stair", "non_structural"}

# deferred roles — extracted but not used in main FEA, used for supports
DEFER_ROLES  = {"footing"}

# --------------------------------------------------
# PROXY NAME PATTERN REGISTRY
# Maps name substring → structural role.
# Applied to IfcBuildingElementProxy and IfcMember before class-based lookup.
# Extend here to support new element types (cables, struts, ties, etc.)
# --------------------------------------------------

PROXY_NAME_ROLES = {
    "brace":  "brace",
    "cable":  "cable",       # catches "CABLE:CABLE:..." from IfcFlowFitting
    "strut":  "strut",
    "tie":    "tie",
    "glass":  "glass_panel", # catches "roof glasses", "glass facade", etc.
    # add more patterns here as needed
}

# IFC classes that participate in name-pattern role resolution
PROXY_CLASSES = {
    "IfcBuildingElementProxy",
    "IfcMember",
    "IfcFlowFitting",   # MEP class used for cables
    "IfcCurtainWall",   # used for glass panels
}


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def _pset_bool(psets, key):
    for pset in psets.values():
        if key in pset:
            val = pset[key]
            if isinstance(val, bool):
                return val
            if isinstance(val, str):
                return val.lower() in ("true", "yes", "1")
    return None


def _pset_value(psets, key):
    for pset in psets.values():
        if key in pset:
            return pset[key]
    return None


# --------------------------------------------------
# STRUCTURAL ROLE
# --------------------------------------------------

def get_structural_role(elem, psets):
    """
    Assign structural_role based on:
      1. Name pattern match (for proxy/member classes)
         + IFC PredefinedType BRACE (element or type) -> brace
      2. Section name override for IfcColumn (profile-based brace detection)
      3. IFC class map
      4. LoadBearing pset refinement for review roles
      5. PredefinedType refinement for slabs

    Returns dict:
      role         — semantic role string
      keep         — include in structural model
      load_bearing — from pset (bool or None)
      deferred     — True for footings (used in support step)

    Note on IfcColumn brace detection
    ----------------------------------
    Some authoring tools (e.g. Revit) export both diagonal AND vertical
    bracing members as IfcColumn. Geometric orientation alone is insufficient
    — a vertical RO120x5 is still a brace. The correct discriminator is the
    section profile name read from Pset_ColumnCommon.Reference:
      HEB / HEA / HEM / UC / W  → true column
      RO / CHS / L              → brace (regardless of orientation)
    """
    ifc_class = elem.is_a()
    name      = (getattr(elem, "Name", None) or "").lower()

    # --- 1. name-pattern override for proxy/ambiguous classes ---
    if ifc_class in PROXY_CLASSES:
        for pattern, role in PROXY_NAME_ROLES.items():
            if pattern in name:
                return {
                    "role":         role,
                    "keep":         True,
                    "load_bearing": True,
                    "deferred":     False,
                }

    # --- 1b. standard IFC PredefinedType (element, else its type object) ---
    # IfcMember/IfcColumn/IfcBeam typed BRACE is a brace whatever its name —
    # the vendor-neutral signal (Tekla, Archicad, IfcOpenShell exports).
    if ifc_class in ("IfcMember", "IfcMemberStandardCase", "IfcColumn",
                     "IfcColumnStandardCase", "IfcBeam", "IfcBeamStandardCase"):
        pdt = getattr(elem, "PredefinedType", None)
        if pdt in (None, "NOTDEFINED", "USERDEFINED"):
            for rel in getattr(elem, "IsTypedBy", None) or []:
                pdt = getattr(rel.RelatingType, "PredefinedType", None) or pdt
        if pdt == "BRACE":
            return {
                "role":         "brace",
                "keep":         True,
                "load_bearing": True,
                "deferred":     False,
            }

    # --- 2. section-name override for IfcColumn ---
    # Profiles that always indicate a brace regardless of orientation.
    COLUMN_BRACE_PREFIXES = (
        "ro",           # EN 10210-2 CHS  e.g. RO120x5
        "chs",          # alternative CHS naming
        "shs",          # Square Hollow Section
        "rhs",          # Rectangular Hollow Section
        "ali uguali",   # Italian equal-leg angle ("pilastro a L ali uguali")
        "l100",         # explicit L100 catch
        "l90", "l80", "l70", "l60", "l50",  # common angle sizes
    )

    if ifc_class in ("IfcColumn", "IfcColumnStandardCase"):
        ref = (_pset_value(psets, "Reference") or "").lower().strip()
        if ref:
            for prefix in COLUMN_BRACE_PREFIXES:
                if ref.startswith(prefix) or prefix in ref:
                    return {
                        "role":         "brace",
                        "keep":         True,
                        "load_bearing": True,
                        "deferred":     False,
                    }

    # --- 3. class-based role ---
    role         = IFC_ROLE_MAP.get(ifc_class, "review")
    load_bearing = _pset_bool(psets, "LoadBearing")

    # --- 3. review roles: promote/demote by LoadBearing pset ---
    if role in REVIEW_ROLES:
        if load_bearing is True:
            if ifc_class == "IfcMember":
                role = "member_structural"
            elif ifc_class == "IfcPlate":
                role = "plate_structural"
            elif ifc_class == "IfcCurtainWall":
                role = "wall"
            else:
                role = "member_structural"
        elif load_bearing is False:
            role = "non_structural"
        # None → keep as "review" for downstream decision

    # --- 4. slab PredefinedType refinement ---
    if role == "slab":
        pdt = getattr(elem, "PredefinedType", None)
        if pdt == "LANDING":
            role = "stair"

    keep = role not in REMOVE_ROLES

    return {
        "role":         role,
        "keep":         keep,
        "load_bearing": load_bearing,
        "deferred":     role in DEFER_ROLES,
    }


# --------------------------------------------------
# SHAPE
# --------------------------------------------------

def get_representation_info(elem):
    reps = []
    if not elem.Representation:
        return reps
    for rep in elem.Representation.Representations:
        reps.append({
            "identifier": rep.RepresentationIdentifier,
            "type":       rep.RepresentationType,
        })
    return reps


def get_shape_data(elem, decimals=4):
    try:
        shape = ifcopenshell.geom.create_shape(SETTINGS, elem)
        verts = np.round(np.array(shape.geometry.verts).reshape(-1, 3), decimals).tolist()
        faces = np.array(shape.geometry.faces).reshape(-1, 3).tolist()
        return verts, faces
    except Exception as e:
        return None, None


# --------------------------------------------------
# AXIS REPRESENTATION (authored centerline)
# --------------------------------------------------

def get_axis_polyline(elem, unit_scale=1.0):
    """
    Extract the authored 'Axis' representation as a world-space polyline.

    Returns list of [x, y, z] points (>= 2) or None when no Axis rep exists
    (common in Revit exports — downstream falls back to PCA in build_geometry).

    Handles IfcPolyline and IfcTrimmedCurve/IfcLine (straight members only).
    Curved axes (IfcCompositeCurve arcs) are returned as their defining
    points if available — refinement deferred to a curved-member helper.
    """
    if not elem.Representation:
        return None

    axis_rep = None
    for rep in elem.Representation.Representations:
        if rep.RepresentationIdentifier == "Axis":
            axis_rep = rep
            break
    if axis_rep is None:
        return None

    # local → world transform
    try:
        M = ifcopenshell.util.placement.get_local_placement(elem.ObjectPlacement)
    except Exception:
        M = np.eye(4)

    def _to_world(p_local):
        p = np.array(list(p_local) + [0.0] * (3 - len(p_local)), dtype=float)
        p *= unit_scale
        w = M @ np.array([p[0], p[1], p[2], 1.0])
        return [round(float(w[0]), 6), round(float(w[1]), 6), round(float(w[2]), 6)]

    def _curve_points(curve):
        pts = []
        try:
            if curve.is_a("IfcPolyline"):
                pts = [_to_world(pt.Coordinates) for pt in curve.Points]
            elif curve.is_a("IfcTrimmedCurve"):
                basis = curve.BasisCurve
                if basis.is_a("IfcLine"):
                    for trim in (curve.Trim1, curve.Trim2):
                        for t in trim:
                            if t.is_a("IfcCartesianPoint"):
                                pts.append(_to_world(t.Coordinates))
            elif curve.is_a("IfcCompositeCurve"):
                for seg in curve.Segments:
                    pts.extend(_curve_points(seg.ParentCurve))
        except Exception:
            return []
        return pts

    points = []
    for item in axis_rep.Items:
        points.extend(_curve_points(item))

    if len(points) >= 2:
        return points
    return None


# --------------------------------------------------
# PROJECT META: UNITS + STOREYS
# --------------------------------------------------

def get_unit_scale(ifc):
    """
    Length unit of the IFC project and scale factor to metres.
    Returns (unit_name, scale_to_m).
    """
    PREFIX_SCALE = {
        "MILLI": 1e-3, "CENTI": 1e-2, "DECI": 1e-1,
        None: 1.0, "KILO": 1e3,
    }
    try:
        for unit in ifc.by_type("IfcProject")[0].UnitsInContext.Units:
            if getattr(unit, "UnitType", None) == "LENGTHUNIT":
                if unit.is_a("IfcSIUnit"):
                    prefix = getattr(unit, "Prefix", None)
                    scale  = PREFIX_SCALE.get(prefix, 1.0)
                    name   = f"{prefix or ''}METRE"
                    return name, scale
                if unit.is_a("IfcConversionBasedUnit"):
                    # imperial etc. — conversion factor to SI
                    name  = unit.Name
                    scale = float(unit.ConversionFactor.ValueComponent.wrappedValue)
                    return name, scale
    except Exception:
        pass
    return "UNKNOWN", 1.0


def get_storeys(ifc, unit_scale=1.0):
    """
    List of building storeys with elevations (metres) and the
    element_id → storey mapping from IfcRelContainedInSpatialStructure.
    """
    storeys = []
    elem_to_storey = {}

    try:
        for st in ifc.by_type("IfcBuildingStorey"):
            elev = getattr(st, "Elevation", None)
            storeys.append({
                "name":      getattr(st, "Name", None),
                "global_id": st.GlobalId,
                "elevation": round(float(elev) * unit_scale, 6) if elev is not None else None,
            })
        storeys.sort(key=lambda s: (s["elevation"] is None, s["elevation"]))

        for rel in ifc.by_type("IfcRelContainedInSpatialStructure"):
            st = rel.RelatingStructure
            if not st.is_a("IfcBuildingStorey"):
                continue
            elev = getattr(st, "Elevation", None)
            info = {
                "name":      getattr(st, "Name", None),
                "elevation": round(float(elev) * unit_scale, 6) if elev is not None else None,
            }
            for prod in rel.RelatedElements:
                elem_to_storey[prod.id()] = info
    except Exception:
        pass

    return storeys, elem_to_storey


# --------------------------------------------------
# PLACEMENT
# --------------------------------------------------

def get_local_placement(elem):
    """
    World-space local coordinate system via full placement hierarchy.
    z_axis = element extrusion direction in IFC local space.
    Note: unreliable for MappedRepresentation — use elem_direction
    from vertices in build_geometry instead.
    """
    result = {
        "origin": None,
        "x_axis": None,
        "y_axis": None,
        "z_axis": None,
        "matrix": None,
    }
    try:
        matrix = ifcopenshell.util.placement.get_local_placement(elem.ObjectPlacement)
        result["origin"] = matrix[:3, 3].tolist()
        result["x_axis"] = matrix[:3, 0].tolist()
        result["y_axis"] = matrix[:3, 1].tolist()
        result["z_axis"] = matrix[:3, 2].tolist()
        result["matrix"] = matrix[:3, :].tolist()
    except Exception:
        pass
    return result


# --------------------------------------------------
# SECTION DIMS FROM VERTICES
# --------------------------------------------------

def compute_section_dims(verts, x_axis):
    """
    Compute section width and depth from world-space vertices.
    elem_direction = first principal component of the vertex cloud (PCA).
    Correct for diagonal elements (braces, inclined members) where the old
    bbox-longest-axis snap returned a wrong global axis.
    """
    result = {
        "elem_direction": None,
        "width":          None,
        "depth":          None,
    }

    if not verts or not x_axis:
        return result

    pts = np.array(verts, dtype=float)
    ctr = pts.mean(axis=0)
    try:
        _, _, Vt = np.linalg.svd(pts - ctr, full_matrices=False)
        elem_dir = Vt[0]
        if elem_dir[np.argmax(np.abs(elem_dir))] < 0:
            elem_dir = -elem_dir          # canonical orientation
    except Exception:
        # degenerate cloud — fall back to bbox longest axis
        spans    = pts.max(axis=0) - pts.min(axis=0)
        elem_dir = np.zeros(3)
        elem_dir[int(np.argmax(spans))] = 1.0

    result["elem_direction"] = np.round(elem_dir, 6).tolist()

    xa      = np.array(x_axis, dtype=float)
    xa_proj = xa - np.dot(xa, elem_dir) * elem_dir
    norm    = np.linalg.norm(xa_proj)
    if norm < 1e-6:
        # x_axis is parallel to the element axis (Revit places beams with local
        # x along the length), so it carries no section orientation. Pick a
        # HORIZONTAL perpendicular — the order below keeps `width` = the
        # horizontal section dimension and `depth` = the vertical one for
        # horizontal members, which is what downstream DB matching expects.
        # Choosing a vertical reference here silently swaps width/depth.
        xa_proj = None
        for cand in ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]):
            c      = np.array(cand)
            c_proj = c - np.dot(c, elem_dir) * elem_dir
            n_c    = np.linalg.norm(c_proj)
            if n_c > 1e-6:
                xa_proj = c_proj / n_c
                break
        if xa_proj is None:
            return result
    else:
        xa_proj /= norm

    ya_proj = np.cross(elem_dir, xa_proj)
    n2      = np.linalg.norm(ya_proj)
    if n2 > 1e-6:
        ya_proj /= n2

    proj_x = pts @ xa_proj
    proj_y = pts @ ya_proj

    result["width"] = round(float(proj_x.max() - proj_x.min()), 4)
    result["depth"] = round(float(proj_y.max() - proj_y.min()), 4)

    return result


# --------------------------------------------------
# PROFILE (parametric — best effort)
# --------------------------------------------------

def _parse_swept(swept):
    p = {"profile_type": swept.is_a(), "parameters": {}}
    for k, v in swept.get_info().items():
        if isinstance(v, (int, float, str, bool)):
            p["parameters"][k] = v
    if swept.is_a("IfcArbitraryClosedProfileDef") and swept.OuterCurve:
        try:
            pts   = []
            curve = swept.OuterCurve
            if hasattr(curve, "Points"):
                pts = [list(pt.Coordinates[:2]) for pt in curve.Points]
            elif hasattr(curve, "Segments"):
                for seg in curve.Segments:
                    pc = seg.ParentCurve
                    if hasattr(pc, "Points"):
                        pts += [list(pt.Coordinates[:2]) for pt in pc.Points]
            if pts:
                xs = [pt[0] for pt in pts]
                ys = [pt[1] for pt in pts]
                p["parameters"]["outer_curve_width"]  = round(max(xs) - min(xs), 6)
                p["parameters"]["outer_curve_height"] = round(max(ys) - min(ys), 6)
                # full polygon — used in fea_basic for exact section property computation
                p["parameters"]["outer_curve_points"] = [
                    [round(x, 6), round(y, 6)] for x, y in pts
                ]
        except Exception:
            pass
    return p


def get_profile(elem):
    try:
        if elem.Representation:
            for rep in elem.Representation.Representations:
                if rep.RepresentationIdentifier == "Body":
                    for item in rep.Items:
                        swept = None
                        if hasattr(item, "SweptArea") and item.SweptArea:
                            swept = item.SweptArea
                        elif hasattr(item, "MappingSource"):
                            for sub in item.MappingSource.MappedRepresentation.Items:
                                if hasattr(sub, "SweptArea") and sub.SweptArea:
                                    swept = sub.SweptArea
                                    break
                        if swept:
                            return _parse_swept(swept)
    except Exception:
        pass

    try:
        if hasattr(elem, "HasAssociations"):
            for assoc in elem.HasAssociations:
                if assoc.is_a("IfcRelAssociatesMaterial"):
                    mat = assoc.RelatingMaterial
                    if mat.is_a("IfcMaterialProfileSet"):
                        for mp in mat.MaterialProfiles:
                            if mp.Profile:
                                return _parse_swept(mp.Profile)
    except Exception:
        pass

    return {"profile_type": None, "parameters": {}}


# --------------------------------------------------
# MATERIAL
# --------------------------------------------------

def _authored_material_props(mat):
    """
    Read authored mechanical properties from IfcMaterialProperties
    (IFC4: HasProperties; IFC2x3: IfcMechanicalMaterialProperties).
    Returns dict with any of E, rho, nu found, else {}.
    """
    props = {}
    KEY_MAP = {
        "YoungModulus":  "E",
        "MassDensity":   "rho",
        "PoissonRatio":  "nu",
    }
    try:
        # IFC4 path
        for mp in getattr(mat, "HasProperties", None) or []:
            for p in getattr(mp, "Properties", None) or []:
                if p.is_a("IfcPropertySingleValue") and p.NominalValue:
                    if p.Name in KEY_MAP:
                        props[KEY_MAP[p.Name]] = float(p.NominalValue.wrappedValue)
    except Exception:
        pass
    try:
        # IFC2x3 path — IfcMechanicalMaterialProperties references Material
        ifc_file = mat.wrapped_data.file
        for mmp in ifc_file.by_type("IfcMechanicalMaterialProperties"):
            if mmp.Material == mat:
                if mmp.YoungModulus is not None:
                    props["E"] = float(mmp.YoungModulus)
                if mmp.PoissonRatio is not None:
                    props["nu"] = float(mmp.PoissonRatio)
    except Exception:
        pass
    return props


def _name_material_props(name):
    """Fallback: grade lookup from material name substring."""
    n = (name or "").lower()
    for pattern, props in MATERIAL_NAME_PROPS.items():
        if pattern in n:
            return dict(props, source="name_fallback")
    return None


def get_material(elem):
    result = {"source_type": None, "name": None, "details": {}, "properties": None}
    try:
        if not hasattr(elem, "HasAssociations"):
            return result
        for assoc in elem.HasAssociations:
            if not assoc.is_a("IfcRelAssociatesMaterial"):
                continue
            mat = assoc.RelatingMaterial
            result["source_type"] = mat.is_a()
            if mat.is_a("IfcMaterial"):
                result["name"] = mat.Name
                authored = _authored_material_props(mat)
                if authored:
                    authored["source"] = "authored"
                    result["properties"] = authored
            elif mat.is_a("IfcMaterialLayerSet"):
                result["name"] = mat.LayerSetName
                result["details"]["layers"] = [
                    {
                        "name":      l.Material.Name if l.Material else None,
                        "thickness": l.LayerThickness,
                    }
                    for l in mat.MaterialLayers
                ]
            elif mat.is_a("IfcMaterialProfileSet"):
                result["name"] = mat.Name
                result["details"]["profiles"] = [
                    {
                        "material": mp.Material.Name if mp.Material else None,
                        "profile":  mp.Profile.ProfileName if mp.Profile else None,
                    }
                    for mp in mat.MaterialProfiles
                ]
    except Exception:
        pass

    # fallback: grade properties from material name
    if result["properties"] is None and result["name"]:
        result["properties"] = _name_material_props(result["name"])

    return result


# --------------------------------------------------
# PROPERTY SETS
# --------------------------------------------------

def get_property_sets(elem):
    """
    Collects psets from both instance (IsDefinedBy) and
    type object (IsTypedBy → HasPropertySets) to catch
    type-level LoadBearing and other common properties.
    """
    psets = {}

    def _extract(prop_def):
        if prop_def.is_a("IfcPropertySet"):
            props = {}
            for p in prop_def.HasProperties:
                if p.is_a("IfcPropertySingleValue") and p.NominalValue:
                    props[p.Name] = p.NominalValue.wrappedValue
            if props:
                psets[prop_def.Name] = props

    try:
        # instance-level psets
        if hasattr(elem, "IsDefinedBy"):
            for rel in elem.IsDefinedBy:
                if rel.is_a("IfcRelDefinesByProperties"):
                    _extract(rel.RelatingPropertyDefinition)

        # type-level psets (often where LoadBearing lives)
        if hasattr(elem, "IsTypedBy"):
            for rel in elem.IsTypedBy:
                type_obj = rel.RelatingType
                if hasattr(type_obj, "HasPropertySets") and type_obj.HasPropertySets:
                    for prop_def in type_obj.HasPropertySets:
                        _extract(prop_def)
    except Exception:
        pass

    return psets


# --------------------------------------------------
# MAIN EXTRACTION
# --------------------------------------------------

def extract_ifc(ifc_path, output_path, meta_path=None):
    ifc       = ifcopenshell.open(ifc_path)
    extracted = []
    summary   = {}
    skipped   = 0
    axis_hits = 0

    # ---- project meta: units + storeys ----
    unit_name, unit_scale = get_unit_scale(ifc)
    if unit_scale != 1.0:
        print(f"[extractor][WARN] length unit is {unit_name} "
              f"(scale {unit_scale} → m). Geometry from tessellation is already "
              f"in project units; verify downstream consistency.")

    storeys, elem_to_storey = get_storeys(ifc, unit_scale)

    for elem in ifc.by_type("IfcProduct"):
        if not hasattr(elem, "Representation") or not elem.Representation:
            continue

        # resolve psets and role before tessellating
        psets     = get_property_sets(elem)
        role_info = get_structural_role(elem, psets)

        # skip non-structural early — avoid expensive tessellation
        if not role_info["keep"] and not role_info["deferred"]:
            skipped += 1
            continue

        verts, faces = get_shape_data(elem)
        if verts is None:
            continue

        placement = get_local_placement(elem)

        axis = get_axis_polyline(elem, unit_scale)
        if axis:
            axis_hits += 1

        record = {
            "id":              elem.id(),
            "global_id":       elem.GlobalId,
            "name":            getattr(elem, "Name", None),
            "ifc_class":       elem.is_a(),
            "predefined_type": getattr(elem, "PredefinedType", None),
            "structural_role": role_info,
            "representations": get_representation_info(elem),
            "placement":       placement,
            "axis":            axis,                       # authored centerline or None
            "storey":          elem_to_storey.get(elem.id()),
            "section":         compute_section_dims(verts, placement.get("x_axis")),
            "profile":         get_profile(elem),
            "material":        get_material(elem),
            "property_sets":   psets,
            "vertices":        verts,
            "faces":           faces,
        }

        # -- role helper registry: soft-import, one hook per role --
        role = role_info["role"]
        if role in ROLE_HELPERS:
            module_path, fn_name, out_key = ROLE_HELPERS[role]
            try:
                import importlib
                fn = getattr(importlib.import_module(module_path), fn_name)
                record[out_key] = fn(elem, psets, verts)
            except (ImportError, AttributeError):
                record[out_key] = None   # helper not yet implemented

        extracted.append(record)

        r = role_info["role"]
        summary[r] = summary.get(r, 0) + 1

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(extracted, f, indent=2)

    # ---- model meta (separate file — consumed by abstraction/control/fea) ----
    if meta_path is None:
        meta_path = os.path.join(os.path.dirname(output_path), "model_meta.json")

    project = ifc.by_type("IfcProject")
    meta = {
        "schema_version":  1,
        "source_file":     os.path.basename(ifc_path),
        "length_unit":     unit_name,
        "unit_scale_to_m": unit_scale,
        "project": {
            "name":      getattr(project[0], "Name", None) if project else None,
            "global_id": project[0].GlobalId if project else None,
        },
        "storeys":         storeys,
        "counts": {
            "elements_extracted": len(extracted),
            "elements_skipped":   skipped,
            "axis_representations": axis_hits,
        },
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Extracted {len(extracted)} elements → {output_path}")
    print(f"Meta ({unit_name}, {len(storeys)} storeys, "
          f"{axis_hits} axis reps) → {meta_path}")
    print(f"Skipped   {skipped} non-structural elements")
    print("Role summary:")
    for role, count in sorted(summary.items()):
        print(f"  {role:<22} {count}")


# --------------------------------------------------
# EXECUTE
# --------------------------------------------------

if __name__ == "__main__":

    from aoir import paths
    paths.ensure(paths.AO_IR_DIR)
    extract_ifc(paths.IFC_FILE, paths.RAW_EXTRACTED)