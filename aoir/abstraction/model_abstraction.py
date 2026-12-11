"""
model_abstraction.py — Analysis-Oriented Model Abstraction Layer
Pipeline position: GTA → [model_abstraction] → control

Reads  : <case>/data/ao_ir/  (geometry.json, topology.json, attributes.json)
Writes : <case>/data/ao_ir_abstracted/  (geometry.json, topology.json, attributes.json,
                                      abstraction_report.json)

Four sequential steps:
  1. correct_roles     — geometry-based role fixes (angle, section type)
  2. simplify          — level detection, element snap to level Z, brace end detection
  3. classify          — fea/load/excluded tag + fea_type per corrected role
  4. apply_overrides   — group/element rules: tag, role, fea_type, move_to_level (from model_config.json)

Analysis scales:
  global   — primary structure only (modal, base shear, drift)
  detailed — full structural model (stress, connections, nonlinear)
"""

import json
import math
import os
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────
from aoir import paths

IN_DIR      = paths.AO_IR_DIR
OUT_DIR     = paths.ABSTRACT_DIR
CONFIG_FILE = paths.MODEL_CONFIG


# ─────────────────────────────────────────────────────────────────────────────
# Classification criteria per analysis scale (fallback when no user config)
# ─────────────────────────────────────────────────────────────────────────────
CRITERIA = {
    "global": {
        "member_min_depth":             0.3,
        "plate_min_depth":              0.2,
        "review_load_bearing_required": True,
        "review_min_depth":             0.3,
    },
    "detailed": {
        "member_min_depth":             0.0,
        "plate_min_depth":              0.0,
        "review_load_bearing_required": False,
        "review_min_depth":             0.0,
    },
}

# Default per-role disposition (user-overridable via Tab 1)
# Values: "fea_model" | "load_geometry" | "excluded" | "auto" (use depth/criteria logic)
ROLE_DISPOSITION_DEFAULT = {
    "beam":             "fea_model",
    "column":           "fea_model",
    "brace":            "fea_model",
    "strut":            "fea_model",
    "tie":              "fea_model",
    "cable":            "fea_model",
    "wall":             "fea_model",
    "slab":             "fea_model",
    "member_structural":"fea_model",
    "member":           "auto",       # depth threshold applies
    "plate":            "auto",       # depth + geometry type applies
    "plate_structural": "auto",
    "glass_panel":      "load_geometry",
    "curtain_wall":     "load_geometry",
    "footing":          "load_geometry",
    "review":           "auto",       # load_bearing + depth applies
    "non_structural":   "excluded",
    "railing":          "excluded",
    "stair":            "excluded",
    "furniture":        "excluded",
}

# Default FEA element type per role
ROLE_FEA_TYPE = {
    "beam":             "1D beam",
    "column":           "1D beam",
    "brace":            "1D truss",
    "strut":            "1D truss",
    "tie":              "1D truss",
    "cable":            "1D cable",
    "wall":             "2D shell",
    "slab":             "2D shell",
    "plate":            "1D beam",
    "plate_structural": "1D beam",
    "member":           "1D beam",
    "member_structural":"1D beam",
    "glass_panel":      "load only",
    "curtain_wall":     "load only",
}


# ─────────────────────────────────────────────────────────────────────────────
# I/O
# ─────────────────────────────────────────────────────────────────────────────
def load_all(in_dir):
    with open(os.path.join(in_dir, "geometry.json"))   as f: G = json.load(f)
    with open(os.path.join(in_dir, "topology.json"))   as f: T = json.load(f)
    with open(os.path.join(in_dir, "attributes.json")) as f: A = json.load(f)
    return G, T, A


def save_all(G, T, A, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "geometry.json"),   "w") as f: json.dump(G, f, indent=2)
    with open(os.path.join(out_dir, "topology.json"),   "w") as f: json.dump(T, f, indent=2)
    with open(os.path.join(out_dir, "attributes.json"), "w") as f: json.dump(A, f, indent=2)


def load_config(config_file):
    if os.path.exists(config_file):
        with open(config_file) as f:
            return json.load(f)
    return {}


# ─────────────────────────────────────────────────────────────────────────────
# Geometry helpers
# ─────────────────────────────────────────────────────────────────────────────
def element_vector(geom):
    """Returns (dx, dy, dz) or None if geometry missing."""
    geo = (geom or {}).get("geometry") or {}
    s, e = geo.get("start"), geo.get("end")
    if not s or not e:
        return None
    return (e[0] - s[0], e[1] - s[1], e[2] - s[2])


def angle_from_vertical(geom):
    """Returns angle in degrees from vertical (0° = column, 90° = beam)."""
    v = element_vector(geom)
    if v is None:
        return None
    dx, dy, dz = v
    length = math.sqrt(dx**2 + dy**2 + dz**2)
    if length < 1e-6:
        return None
    return math.degrees(math.acos(abs(dz) / length))


def element_length(geom):
    """Returns element length in meters."""
    v = element_vector(geom)
    if v is None:
        return None
    return math.sqrt(sum(c**2 for c in v))


def element_midz(geom):
    """Returns midpoint Z of element."""
    geo = (geom or {}).get("geometry") or {}
    s, e = geo.get("start"), geo.get("end")
    if not s or not e:
        return None
    return (s[2] + e[2]) / 2.0


def element_topz(geom):
    """Returns top Z of element."""
    geo = (geom or {}).get("geometry") or {}
    s, e = geo.get("start"), geo.get("end")
    if not s or not e:
        return None
    return max(s[2], e[2])


def element_botz(geom):
    """Returns bottom Z of element."""
    geo = (geom or {}).get("geometry") or {}
    s, e = geo.get("start"), geo.get("end")
    if not s or not e:
        return None
    return min(s[2], e[2])


def move_surface_to_z(g, target_z):
    """
    Rigid-diaphragm simplification: realign a surface element (slab) vertically
    with no topology/connectivity check — just overwrite centroid/level/bbox/footprint Z.
    """
    geo = g.get("geometry") or {}
    thickness = geo.get("thickness", 0.0) or 0.0
    if geo.get("centroid") is not None:
        geo["z_original"] = geo["centroid"][2]
        geo["centroid"][2] = target_z
    if "level" in geo:
        geo["level"] = target_z
    if geo.get("bbox_min") is not None:
        geo["bbox_min"][2] = target_z - thickness / 2.0
    if geo.get("bbox_max") is not None:
        geo["bbox_max"][2] = target_z + thickness / 2.0
    for pt in (geo.get("footprint") or []):
        pt[2] = target_z


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Role Correction
# ─────────────────────────────────────────────────────────────────────────────
def correct_roles(G, A, cfg):
    """
    Geometry-based role correction applied before any classification.

    Rules (in order):
      1. column with angle > brace_angle_threshold → brace
      2. column with angle > beam_angle_threshold  → beam
      3. member with cable keywords in name/profile → cable
      4. member with very small section + high slenderness → brace (strut)
      5. role_disposition: per-role forced disposition (from Tab 1 config)

    Config keys (role_correction block):
      brace_angle_threshold : float
      beam_angle_threshold  : float
      cable_keywords        : list
      min_cable_slenderness : float
      role_disposition      : dict  role → "fea_model"|"load_geometry"|"excluded"|"auto"
    """
    rc = cfg.get("role_correction", {})
    brace_thresh  = rc.get("brace_angle_threshold", 20.0)
    beam_thresh   = rc.get("beam_angle_threshold",  70.0)
    cable_kw      = [k.lower() for k in rc.get("cable_keywords",
                     ["cable", "cavo", "tirante", "rod", "strand"])]
    min_slender   = rc.get("min_cable_slenderness", 30.0)
    role_disp     = {**ROLE_DISPOSITION_DEFAULT, **rc.get("role_disposition", {})}

    attr_map = {e["element_id"]: e for e in A["elements"]}
    geom_map = {g["element_id"]: g for g in G}

    corrections = {}

    for eid, attr in attr_map.items():
        role    = attr.get("role", "review")
        geom    = geom_map.get(eid)
        angle   = angle_from_vertical(geom)
        name    = (attr.get("name") or "").lower()
        section = attr.get("section") or {}
        profile = (section.get("reference") or "").lower()
        depth   = section.get("depth", 0.0) or 0.0
        length  = element_length(geom)

        new_role = role
        reason   = None

        # Rule 1–2: column by angle
        if role == "column" and angle is not None:
            if angle > beam_thresh:
                new_role = "beam"
                reason   = f"column→beam: angle={angle:.1f}° > {beam_thresh}°"
            elif angle > brace_thresh:
                new_role = "brace"
                reason   = f"column→brace: angle={angle:.1f}° > {brace_thresh}°"

        # Rule 3: cable by keywords
        if role in ("member", "strut", "tie", "brace", "column") and new_role == role:
            if any(kw in name or kw in profile for kw in cable_kw):
                new_role = "cable"
                reason   = "cable keyword in name/profile"

        # Rule 4: slender member → brace
        if role == "member" and new_role == role:
            if depth > 0 and length is not None and length / depth >= min_slender:
                new_role = "brace"
                reason   = f"member→brace: slenderness={length/depth:.1f} >= {min_slender}"

        if new_role != role:
            corrections[eid] = (role, new_role, reason)
            attr["role"]          = new_role
            attr["role_original"] = role
            attr["role_reason"]   = reason
            if geom:
                geom["role"] = new_role

        # Store resolved disposition on element for classify step
        final_role = attr.get("role", role)
        attr["_disposition"] = role_disp.get(final_role, "auto")

    print(f"  [1] Role correction: {len(corrections)} elements reassigned")
    for eid, (old, new, reason) in list(corrections.items())[:10]:
        print(f"      id={eid}: {old} → {new}  ({reason})")
    if len(corrections) > 10:
        print(f"      ... (+{len(corrections)-10} more)")

    # disposition summary
    disp_counts = {}
    for attr in attr_map.values():
        d = attr.get("_disposition", "auto")
        disp_counts[d] = disp_counts.get(d, 0) + 1
    print(f"      disposition: " + ", ".join(f"{k}={v}" for k, v in sorted(disp_counts.items())))

    return G, A, corrections


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Simplification
# ─────────────────────────────────────────────────────────────────────────────
def detect_levels(col_tops, level_gap):
    """
    Cluster column top Z values into floor levels.
    Returns list of dicts: {label, z, z_min, z_max}
    Level Z = mean of column tops in cluster (engineering: top of columns).
    """
    if not col_tops:
        return []
    zvals = sorted(col_tops)
    clusters, current = [], [zvals[0]]
    for z in zvals[1:]:
        if z - current[-1] <= level_gap:
            current.append(z)
        else:
            clusters.append(current)
            current = [z]
    clusters.append(current)

    levels = []
    for i, c in enumerate(clusters):
        z_mean = sum(c) / len(c)
        levels.append({
            "label": f"L{i+1}",
            "z":     round(z_mean, 4),
            "z_min": round(min(c), 4),
            "z_max": round(max(c), 4),
            "col_count": len(c),
        })
    return levels


def remap_levels(T, G, levels, remaps, remap_tol):
    """
    Merge one detected level into another (idealization decision, per case).

    Each remap = {"from": "<label>", "to": "<label>"}. Every node whose Z falls
    inside the SOURCE level's envelope [z_min - remap_tol, z_max + remap_tol] is
    moved to the TARGET level's Z, then the source level is dropped from the list.

    Operates on nodes by Z-band (not by element end-pairs), so a column whose top
    ends at the source level has that top node raised to the target while its base
    node — at a different Z, outside the band — is left untouched: the column
    extends to the target level rather than being translated whole. Slabs (no
    topology) are handled by their surface Z.

    Returns the reduced `levels` list and a report list of applied remaps.
    """
    if not remaps:
        return levels, []

    by_label = {lvl["label"]: lvl for lvl in levels}
    node_map = {n["node_id"]: n for n in T["nodes"]}
    applied  = []

    for rm in remaps:
        src_label = rm.get("from")
        tgt_label = rm.get("to")
        src = by_label.get(src_label)
        tgt = by_label.get(tgt_label)
        if src is None or tgt is None:
            print(f"      [WARN] remap {src_label}→{tgt_label}: unknown level, skipped")
            continue
        if src_label == tgt_label:
            print(f"      [WARN] remap {src_label}→{tgt_label}: same level, skipped")
            continue

        lo = src["z_min"] - remap_tol
        hi = src["z_max"] + remap_tol
        tgt_z = tgt["z"]

        moved = 0
        for node in T["nodes"]:
            nz = node.get("z") if node.get("z") is not None else node["coord"][2]
            if lo <= nz <= hi:
                if nz != tgt_z:
                    node["z_original"] = nz
                node["z"]        = tgt_z
                node["coord"][2] = tgt_z
                node["level"]    = tgt_label
                moved += 1

        # slabs / surfaces: no topology node — move the surface Z directly
        slabs = 0
        for g in G:
            if g.get("geometry_type") == "surface":
                geo = g.get("geometry") or {}
                z = geo.get("level")
                if z is None:
                    c = geo.get("centroid")
                    z = c[2] if c else None
                if z is not None and lo <= z <= hi and z != tgt_z:
                    move_surface_to_z(g, tgt_z)
                    slabs += 1

        # fold source column-envelope into the target so downstream stays consistent
        tgt["z_min"] = min(tgt["z_min"], src["z_min"])
        tgt["z_max"] = max(tgt["z_max"], src["z_max"])
        tgt["col_count"] = tgt.get("col_count", 0) + src.get("col_count", 0)
        levels = [lvl for lvl in levels if lvl["label"] != src_label]
        by_label.pop(src_label, None)

        print(f"      remap {src_label}→{tgt_label}: {moved} nodes, {slabs} slabs "
              f"moved to Z={tgt_z:.3f} (band [{lo:.3f}, {hi:.3f}])")
        applied.append({"from": src_label, "to": tgt_label, "target_z": round(tgt_z, 4),
                        "band": [round(lo, 4), round(hi, 4)],
                        "nodes_moved": moved, "slabs_moved": slabs})

    return levels, applied


def assign_level(z, levels, level_gap):
    """Returns matching level dict or None."""
    if z is None:
        return None
    for lvl in levels:
        if lvl["z_min"] - level_gap <= z <= lvl["z_max"] + level_gap:
            return lvl
    return None


def simplify(G, T, A, cfg):
    """
    1. Collect column top Z values → detect floor levels
    2. Snap element endpoints to nearest level Z (within snap tolerance)
    3. Detect brace ends that don't land on any node → flag as gap candidates
    4. Report user-configured level overrides (from config panel)

    Config keys (simplification block):
      level_gap        : float  Z clustering gap for level detection (default 0.5m)
      level_snap_tol   : float  max distance to snap endpoint to level (default 0.3m)
      brace_gap_tol    : float  max gap to flag as brace end disconnect (default 0.2m)
      min_element_length: float  elements shorter than this are flagged (default 0.05m)
      level_overrides  : dict   label → z override from config panel
      remap_levels     : list   [{"from": label, "to": label}] merge source→target
      remap_tol        : float  Z-band padding around source envelope (default 0.05m)

    Level detection uses BOTH ends (top and bottom) of every column, not just tops —
    this catches levels that only show up as a column's base (foundation level, or a
    story where columns are split per floor rather than continuous).
    """
    sc             = cfg.get("simplification", {})
    level_gap      = sc.get("level_gap",         0.5)
    snap_tol       = sc.get("level_snap_tol",    0.3)
    brace_gap_tol  = sc.get("brace_gap_tol",     0.2)
    min_len        = sc.get("min_element_length", 0.05)
    level_overrides= sc.get("level_overrides",   {})  # label → z
    level_roles    = sc.get("level_roles", ["column", "beam"])  # roles that pin levels
    extra_levels   = sc.get("extra_levels",      [])  # [z, ...] user-added levels
    diaphragms     = sc.get("diaphragms",        {})  # label → rigid|semi_rigid|none
    remaps         = sc.get("remap_levels",      [])  # [{"from","to"}]
    remap_tol      = sc.get("remap_tol",         0.05)
    gather_bands   = sc.get("gather_bands",      {})  # label → half-band; pull all
                                                      # nodes within ±band onto level Z

    attr_map = {e["element_id"]: e for e in A["elements"]}
    geom_map = {g["element_id"]: g for g in G}
    node_map = {n["node_id"]: n for n in T["nodes"]}
    topo_map = {e["element_id"]: e for e in T["elements"]}

    # ── collect level-defining end Z (top + bottom) from configured roles ──────
    #    default column+beam: beams pin floor levels where no column is tagged
    col_ends = []
    for eid, attr in attr_map.items():
        if attr.get("role") in level_roles:
            geom = geom_map.get(eid)
            zt = element_topz(geom)
            zb = element_botz(geom)
            if zt is not None:
                col_ends.append(zt)
            if zb is not None:
                col_ends.append(zb)

    levels = detect_levels(col_ends, level_gap)

    # ── user-added levels (control-ready: force a level detection missed, e.g.
    #    column bases at -2.1). Labeled A1,A2… so detected L-labels never renumber
    #    (keeps saved overrides/remaps/diaphragm flags valid). ────────────────────
    if extra_levels:
        existing_z = [lvl["z"] for lvl in levels]
        added = 0
        for i, z in enumerate(sorted(set(extra_levels))):
            if any(abs(z - ez) <= 1e-6 for ez in existing_z):
                continue  # already a detected level
            added += 1
            levels.append({
                "label": f"A{added}",
                "z": round(float(z), 4),
                "z_min": round(float(z), 4),
                "z_max": round(float(z), 4),
                "col_count": 0,
                "user_added": True,
            })
        if added:
            print(f"      {added} user-added level(s): "
                  f"{', '.join(f'A{i+1}@{z:.3f}' for i, z in enumerate(sorted(set(extra_levels))))}")

    # attach diaphragm decision per level (default none)
    for lvl in levels:
        lvl["diaphragm"] = diaphragms.get(lvl["label"], "none")

    # ── level remaps (idealization: merge source level into target) ────────────
    #    runs before candidates/snap so downstream sees the reduced level set
    levels, remap_report = remap_levels(T, G, levels, remaps, remap_tol)

    # ── per-level gather: pull ALL nodes within ±band onto the level Z ──────────
    #    unlike the global snap_tol, band is per-level and wider — gathers loose
    #    surrounding elements (any role) that never formed their own cluster.
    #    node-based: a column crossing the band has only its in-band end moved,
    #    so it extends to the level rather than being translated whole.
    gather_report = []
    if gather_bands:
        lvl_by_label = {lvl["label"]: lvl for lvl in levels}
        for label, band in gather_bands.items():
            lvl = lvl_by_label.get(label)
            if lvl is None or not band or band <= 0:
                continue
            tz = lvl["z"]
            lo, hi = tz - band, tz + band
            moved = 0
            for node in T["nodes"]:
                nz = node.get("z") if node.get("z") is not None else node["coord"][2]
                if lo <= nz <= hi and nz != tz:
                    node["z_original"] = nz
                    node["z"]        = tz
                    node["coord"][2] = tz
                    node["level"]    = label
                    moved += 1
            slabs = 0
            for g in G:
                if g.get("geometry_type") == "surface":
                    geo = g.get("geometry") or {}
                    z = geo.get("level")
                    if z is None:
                        c = geo.get("centroid")
                        z = c[2] if c else None
                    if z is not None and lo <= z <= hi and z != tz:
                        move_surface_to_z(g, tz)
                        slabs += 1
            if moved or slabs:
                print(f"      gather {label}: {moved} nodes, {slabs} slabs "
                      f"pulled to Z={tz:.3f} (band ±{band})")
                gather_report.append({"label": label, "band": band,
                                      "target_z": round(tz, 4),
                                      "nodes_moved": moved, "slabs_moved": slabs})

    # ── per-level Z candidates from other roles (column is always one candidate;
    #    brace/beam end-nodes and slab elevations near this level's envelope are
    #    surfaced as alternative candidates the user can pick instead) ──────────
    all_node_zs = {n["node_id"]: (n["z"] if n.get("z") is not None else n["coord"][2]) for n in T["nodes"]}
    candidate_pool = {}
    for eid, topo in topo_map.items():
        attr = attr_map.get(eid)
        if not attr or attr.get("role") == "column":
            continue
        role = attr.get("role", "?")
        for key in ("node_i", "node_j"):
            nid = topo.get(key)
            z = all_node_zs.get(nid)
            if z is not None:
                candidate_pool.setdefault(role, []).append(z)
    # slabs: rigid-diaphragm, no topology — use the surface's own Z directly
    for g in G:
        attr = attr_map.get(g["element_id"])
        if attr and attr.get("role") == "slab":
            geo = g.get("geometry") or {}
            z = geo.get("level")
            if z is None:
                c = geo.get("centroid")
                z = c[2] if c else None
            if z is not None:
                candidate_pool.setdefault("slab", []).append(z)

    for lvl in levels:
        lo, hi = lvl["z_min"] - level_gap, lvl["z_max"] + level_gap
        candidates = [{"role": "column", "z": lvl["z"], "count": lvl["col_count"]}]
        for role, zlist in candidate_pool.items():
            in_range = [z for z in zlist if lo <= z <= hi]
            if in_range:
                candidates.append({
                    "role":  role,
                    "z":     round(sum(in_range) / len(in_range), 4),
                    "count": len(in_range),
                })
        lvl["candidates"] = candidates

    # apply user overrides
    for lvl in levels:
        if lvl["label"] in level_overrides:
            lvl["z"] = level_overrides[lvl["label"]]

    print(f"  [2] Simplification: {len(levels)} levels detected from "
          f"{len(col_ends)} end-Z values ({'+'.join(level_roles)}, top+bottom)")
    for lvl in levels:
        print(f"      {lvl['label']:4s}  Z={lvl['z']:.3f}m  "
              f"[{lvl['z_min']:.3f}–{lvl['z_max']:.3f}]  cols={lvl['col_count']}")

    # ── snap node Z to levels ───────────────────────────────────────────────
    level_zs = [lvl["z"] for lvl in levels]
    snapped_nodes = 0
    for node in T["nodes"]:
        nz = node.get("z") or node["coord"][2]
        for lvl in levels:
            if abs(nz - lvl["z"]) <= snap_tol:
                if nz != lvl["z"]:
                    node["z_original"] = nz
                    node["z"]          = lvl["z"]
                    node["coord"][2]   = lvl["z"]
                    node["level"]      = lvl["label"]
                    snapped_nodes += 1
                else:
                    node["z"]          = lvl["z"]
                    node["coord"][2]   = lvl["z"]
                    node["level"]      = lvl["label"]
                break

    print(f"      {snapped_nodes} nodes snapped to level Z")

    # ── detect near-level gaps (any role: brace, beam, slab, ...) ──────────────
    all_node_zs = {n["node_id"]: (n["z"] if n.get("z") is not None else n["coord"][2]) for n in T["nodes"]}
    near_level_gaps = []

    for eid, attr in attr_map.items():
        topo = topo_map.get(eid)
        if not topo:
            continue
        for key in ("node_i", "node_j"):
            nid = topo.get(key)
            nz  = all_node_zs.get(nid)
            if nid is None or nz is None:
                continue
            # check if this node is close to a level but not snapped
            nearest = min(((abs(nz - lz), lz, lvl["label"]) for lz, lvl in zip(level_zs, levels)),
                          default=None, key=lambda t: t[0]) if level_zs else None
            if nearest is not None and 0 < nearest[0] <= brace_gap_tol:
                near_level_gaps.append({
                    "element_id": eid,
                    "role":       attr.get("role", ""),
                    "node_id":    nid,
                    "node_z":     round(nz, 4),
                    "gap":        round(nearest[0], 4),
                    "level":      nearest[2],
                })

    if near_level_gaps:
        print(f"      {len(near_level_gaps)} near-level gaps detected (within {brace_gap_tol}m of level)")
        for f in near_level_gaps[:5]:
            print(f"      → eid={f['element_id']} role={f['role']} node={f['node_id']} "
                  f"z={f['node_z']:.3f} gap={f['gap']:.4f}m → {f['level']}")
        if len(near_level_gaps) > 5:
            print(f"      ... (+{len(near_level_gaps)-5} more)")

    # ── slabs: snap or flag (rigid diaphragm — no in-plane topology check) ─────
    slabs_snapped = 0
    for g in G:
        eid  = g["element_id"]
        attr = attr_map.get(eid)
        if not attr or attr.get("role") != "slab":
            continue
        geo = g.get("geometry") or {}
        z = geo.get("level")
        if z is None:
            c = geo.get("centroid")
            z = c[2] if c else None
        if z is None or not level_zs:
            continue
        nearest = min(((abs(z - lz), lz, lvl["label"]) for lz, lvl in zip(level_zs, levels)),
                      key=lambda t: t[0])
        gap, target_z, label = nearest
        if gap <= snap_tol:
            if gap > 0:
                move_surface_to_z(g, target_z)
                slabs_snapped += 1
        elif gap <= brace_gap_tol:
            near_level_gaps.append({
                "element_id": eid,
                "role":       "slab",
                "node_id":    None,
                "node_z":     round(z, 4),
                "gap":        round(gap, 4),
                "level":      label,
            })

    if slabs_snapped:
        print(f"      {slabs_snapped} slabs snapped to level Z (rigid diaphragm)")

    # ── flag short elements ─────────────────────────────────────────────────
    short_flags = []
    for eid, attr in attr_map.items():
        geom = geom_map.get(eid)
        l    = element_length(geom)
        if l is not None and l < min_len:
            short_flags.append({"element_id": eid, "length": round(l, 4),
                                 "role": attr.get("role", "?")})

    if short_flags:
        print(f"      {len(short_flags)} short elements flagged (< {min_len}m)")

    # ── store level info on geometry elements ───────────────────────────────
    for g in G:
        eid  = g["element_id"]
        geom = g.get("geometry") or {}
        s, e = geom.get("start"), geom.get("end")
        if s and e:
            mid_z = (s[2] + e[2]) / 2.0
        elif g.get("geometry_type") == "surface":
            mid_z = geom.get("level")
            if mid_z is None:
                c = geom.get("centroid")
                mid_z = c[2] if c else None
        else:
            mid_z = None
        lvl = assign_level(mid_z, levels, level_gap) if mid_z is not None else None
        g["level"] = lvl["label"] if lvl else None

    simplification_report = {
        "levels":          levels,
        "remaps":          remap_report,
        "gathers":         gather_report,
        "snapped_nodes":   snapped_nodes,
        "slabs_snapped":   slabs_snapped,
        "near_level_gaps": near_level_gaps,
        "short_elements":  short_flags,
    }
    return G, T, A, simplification_report


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Classification
# ─────────────────────────────────────────────────────────────────────────────
def check_region(geom, region_cfg, levels):
    """
    Returns outside_tag if element is outside region of interest, else None.
    region_cfg keys:
      enabled     : bool
      type        : "level_range" | "bbox"
      level_min   : str  e.g. "L1"
      level_max   : str  e.g. "L4"
      x_min/x_max : float (bbox)
      y_min/y_max : float (bbox)
      z_min/z_max : float (bbox)
      outside_tag : "load_geometry" | "excluded"
    """
    if not region_cfg or not region_cfg.get("enabled"):
        return None

    outside_tag = region_cfg.get("outside_tag", "load_geometry")
    rtype       = region_cfg.get("type", "level_range")

    if rtype == "level_range":
        elem_level = (geom or {}).get("level")
        level_labels = [l["label"] for l in levels]
        lmin = region_cfg.get("level_min")
        lmax = region_cfg.get("level_max")
        if not lmin or not lmax or not level_labels:
            return None
        imin = level_labels.index(lmin) if lmin in level_labels else 0
        imax = level_labels.index(lmax) if lmax in level_labels else len(level_labels) - 1
        ielem = level_labels.index(elem_level) if elem_level in level_labels else -1
        if ielem < 0 or not (imin <= ielem <= imax):
            return outside_tag

    elif rtype == "bbox":
        geo = ((geom or {}).get("geometry")) or {}
        s, e = geo.get("start"), geo.get("end")
        if not s or not e:
            return outside_tag
        mx, my, mz = (s[0]+e[0])/2, (s[1]+e[1])/2, (s[2]+e[2])/2
        for val, lo, hi in [
            (mx, region_cfg.get("x_min"), region_cfg.get("x_max")),
            (my, region_cfg.get("y_min"), region_cfg.get("y_max")),
            (mz, region_cfg.get("z_min"), region_cfg.get("z_max")),
        ]:
            if lo is not None and val < lo: return outside_tag
            if hi is not None and val > hi: return outside_tag

    return None


def classify_element(attr, geom, criteria, levels=None, region_cfg=None):
    """
    Returns (tag, fea_type, reason).
    Uses attr["_disposition"] set by correct_roles().
    """
    role         = attr.get("role", "review")
    disposition  = attr.get("_disposition", "auto")
    load_bearing = (attr.get("structural") or {}).get("load_bearing", None)
    depth        = (attr.get("section")    or {}).get("depth", 0.0) or 0.0
    geom_type    = (geom or {}).get("geometry_type", "linear")
    fea_type     = ROLE_FEA_TYPE.get(role, "1D beam")

    # always excluded regardless of disposition
    if role in ("non_structural", "railing", "stair", "furniture"):
        return "excluded", fea_type, "non_structural role"

    # region of interest filter
    region_tag = check_region(geom, region_cfg, levels or [])
    if region_tag:
        return region_tag, fea_type, "outside region of interest"

    # explicit disposition from role_correction / Tab 1
    if disposition == "fea_model":
        return "fea_model", fea_type, f"role_disposition=fea_model"
    if disposition == "load_geometry":
        return "load_geometry", fea_type, f"role_disposition=load_geometry"
    if disposition == "excluded":
        return "excluded", fea_type, f"role_disposition=excluded"

    # "auto" — use criteria/depth logic
    if role == "member":
        if depth >= criteria["member_min_depth"]:
            return "fea_model", fea_type, f"member depth={depth:.3f}m"
        return "excluded", fea_type, f"member depth={depth:.3f}m < threshold"

    if role in ("plate", "plate_structural"):
        if geom_type == "surface":
            return "load_geometry", "load only", "plate surface → load area"
        if depth >= criteria["plate_min_depth"]:
            return "fea_model", fea_type, f"plate depth={depth:.3f}m"
        return "load_geometry", fea_type, f"plate depth={depth:.3f}m < threshold"

    if role == "curtain_wall":
        return "load_geometry", "load only", "curtain_wall"

    if role == "footing":
        return "load_geometry", fea_type, "footing → support step"

    if role == "review":
        if criteria["review_load_bearing_required"] and load_bearing is not True:
            return "excluded", fea_type, "review: load_bearing not confirmed"
        if depth < criteria["review_min_depth"]:
            return "excluded", fea_type, f"review: depth={depth:.3f}m < threshold"
        return "fea_model", fea_type, f"review: load_bearing={load_bearing}"

    return "excluded", fea_type, f"unhandled role={role}"


def classify(G, A, scale, cfg, levels=None):
    """
    Assigns abstraction tag + fea_type to every element.
    """
    cl_cfg      = cfg.get("classification", {})
    criteria    = dict(CRITERIA[scale])
    # allow config overrides on depth thresholds
    dt = cl_cfg.get("depth_thresholds", {})
    criteria.update({k: v for k, v in dt.items() if k in criteria})

    region_cfg   = cl_cfg.get("region")
    fea_type_by_id = cfg.get("fea_types_by_id", {})

    attr_map    = {e["element_id"]: e for e in A["elements"]}
    geom_map    = {g["element_id"]: g for g in G}
    summary     = {"fea_model": 0, "load_geometry": 0, "excluded": 0}
    role_detail = {}

    for eid, attr in attr_map.items():
        geom = geom_map.get(eid)
        tag, fea_type, reason = classify_element(
            attr, geom, criteria,
            levels=levels, region_cfg=region_cfg,
        )

        # config panel fea_type override per element
        if str(eid) in fea_type_by_id:
            fea_type = fea_type_by_id[str(eid)]

        attr["abstraction"] = {
            "tag":      tag,
            "fea_type": fea_type,
            "reason":   reason,
            "scale":    scale,
        }
        if geom:
            geom["abstraction"] = attr["abstraction"].copy()

        summary[tag] += 1
        role = attr.get("role", "unknown")
        role_detail.setdefault(role, {"fea_model": 0, "load_geometry": 0, "excluded": 0})
        role_detail[role][tag] += 1

    print(f"  [3] Classification ({scale}):")
    print(f"      fea_model={summary['fea_model']}  "
          f"load_geometry={summary['load_geometry']}  "
          f"excluded={summary['excluded']}")
    for role, counts in sorted(role_detail.items()):
        parts = [f"{t}={counts[t]}" for t in ("fea_model","load_geometry","excluded") if counts[t]]
        print(f"      {role:<22} {', '.join(parts)}")

    return G, A, summary, role_detail


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Overrides
# ─────────────────────────────────────────────────────────────────────────────
def apply_overrides(G, T, A, cfg, levels=None):
    """
    Applies user overrides in order:
      1. Name pattern exclusions
      2. Group rules  (role + depth range + material + profile -> tag/role/fea_type/move_to_level)
      3. Element rules (individual element_id -> tag/role/fea_type/move_to_level)
      4. move_to_level actions (applied last, on the full matched set - see below)
    Later rules win over earlier ones for tag/role/fea_type.

    Config keys (overrides block):
      exclude_name_patterns : list of str
      group_rules           : list of {role, depth_min, depth_max, material, profile,
                                        action: {tag, role, fea_type, move_to_level}}
      element_rules         : list of {element_id, action: {tag, role, fea_type, move_to_level}}
      excluded_element_ids  : list of int (legacy, treated as element rules)

    move_to_level semantics:
      action["move_to_level"] = "<level label>" snaps an element's end node(s) to that
      level's Z. Because nodes are shared between elements, a node is only moved if EVERY
      element connected to it is also part of the same rule's matched set - otherwise the
      node is left untouched and a warning is logged, to avoid silently distorting
      unselected elements that share the joint.
    """
    levels   = levels or []
    level_z_by_label = {lvl["label"]: lvl["z"] for lvl in levels}

    ov       = cfg.get("overrides", {})
    patterns = [p.lower() for p in cfg.get("exclude_name_patterns", [])]
    g_rules  = ov.get("group_rules",   [])
    e_rules  = ov.get("element_rules", [])
    legacy_excluded = set(cfg.get("excluded_element_ids", []))

    attr_map = {e["element_id"]: e for e in A["elements"]}
    geom_map = {g["element_id"]: g for g in G}
    node_map = {n["node_id"]: n for n in T["nodes"]}
    topo_map = {e["element_id"]: e for e in T["elements"]}

    # who else touches each node, so a move can be vetoed if it would affect
    # an element outside the current rule's matched set
    node_owners = {}
    for eid, topo in topo_map.items():
        for key in ("node_i", "node_j"):
            nid = topo.get(key)
            if nid is not None:
                node_owners.setdefault(nid, set()).add(eid)

    override_count = 0
    moved_nodes     = 0
    skipped_shared  = 0
    moved_slabs     = 0
    skipped_unresolved = 0

    def apply_action(attr, geom, action, source):
        nonlocal override_count
        ab = attr.setdefault("abstraction", {})
        if "tag"      in action: ab["tag"]      = action["tag"]
        if "fea_type" in action: ab["fea_type"] = action["fea_type"]
        if "role"     in action:
            attr["role_original"] = attr.get("role")
            attr["role"]          = action["role"]
            if geom: geom["role"] = action["role"]
        ab["override"] = source
        if geom: geom["abstraction"] = ab.copy()
        override_count += 1

    def apply_move(matched_eids, target_label, source):
        nonlocal moved_nodes, skipped_shared, moved_slabs, skipped_unresolved
        target_z = level_z_by_label.get(target_label)
        if target_z is None:
            print(f"      [WARN] {source}: unknown level '{target_label}', move skipped "
                  f"({len(matched_eids)} elements unaffected)")
            return
        touched_nodes = set()
        for eid in matched_eids:
            topo = topo_map.get(eid)
            if topo:
                for key in ("node_i", "node_j"):
                    nid = topo.get(key)
                    if nid is not None:
                        touched_nodes.add(nid)
                continue
            # no topology entry — rigid-diaphragm surface element (e.g. slab):
            # move its geometry directly, no connectivity check possible/needed.
            geom = geom_map.get(eid)
            if geom and geom.get("geometry_type") == "surface":
                move_surface_to_z(geom, target_z)
                moved_slabs += 1
            else:
                skipped_unresolved += 1
                print(f"      [WARN] {source}: eid={eid} has no topology and is not a "
                      f"surface element, move skipped")
        for nid in touched_nodes:
            owners = node_owners.get(nid, set())
            if not owners.issubset(matched_eids):
                skipped_shared += 1
                continue
            node = node_map.get(nid)
            if node is None:
                continue
            node["z_original"] = node.get("z") if node.get("z") is not None else node["coord"][2]
            node["z"]          = target_z
            node["coord"][2]   = target_z
            node["level"]      = target_label
            moved_nodes += 1

    # -- 1 & 2: name patterns + group rules (tag/role/fea_type) -----------------
    group_move_rules = []  # entries with their own matched-id accumulator
    for rule in g_rules:
        if "move_to_level" in rule.get("action", {}):
            group_move_rules.append({"rule": rule, "matched": set()})

    for eid, attr in attr_map.items():
        geom = geom_map.get(eid)
        name = (attr.get("name") or "").lower()

        # 1. name pattern exclusions
        for pat in patterns:
            if pat and pat in name:
                apply_action(attr, geom,
                             {"tag": "excluded"},
                             f"name_pattern:'{pat}'")
                break

        # 2. group rules
        role     = attr.get("role", "")
        section  = attr.get("section") or {}
        depth    = section.get("depth", 0.0) or 0.0
        material = (attr.get("material") or {}).get("name", "")
        profile  = (section.get("reference") or "")

        for entry in group_move_rules:
            rule = entry["rule"]
            match = True
            if "role"      in rule and rule["role"]     != role:     match = False
            if "depth_min" in rule and depth < rule["depth_min"]:    match = False
            if "depth_max" in rule and depth > rule["depth_max"]:    match = False
            if "material"  in rule and rule["material"].lower() not in material.lower():
                match = False
            if "profile"   in rule and rule["profile"].lower() not in profile.lower():
                match = False
            if match:
                entry["matched"].add(eid)

        for rule in g_rules:
            match = True
            if "role"      in rule and rule["role"]     != role:     match = False
            if "depth_min" in rule and depth < rule["depth_min"]:    match = False
            if "depth_max" in rule and depth > rule["depth_max"]:    match = False
            if "material"  in rule and rule["material"].lower() not in material.lower():
                match = False
            if "profile"   in rule and rule["profile"].lower() not in profile.lower():
                match = False
            if match:
                non_move_action = {k: v for k, v in rule["action"].items() if k != "move_to_level"}
                if non_move_action:
                    apply_action(attr, geom, non_move_action, f"group_rule:{rule}")

        # 3. legacy excluded_element_ids
        if eid in legacy_excluded:
            apply_action(attr, geom, {"tag": "excluded"}, "legacy_excluded_id")

    # apply group-rule moves on their full matched set
    for entry in group_move_rules:
        rule = entry["rule"]
        apply_move(entry["matched"], rule["action"]["move_to_level"], f"group_rule:{rule}")

    # -- 4. element rules (highest priority - run last) -------------------------
    e_rule_map = {r["element_id"]: r for r in e_rules}
    for eid, attr in attr_map.items():
        if eid in e_rule_map:
            rule = e_rule_map[eid]
            non_move_action = {k: v for k, v in rule["action"].items() if k != "move_to_level"}
            if non_move_action:
                apply_action(attr, geom_map.get(eid), non_move_action, f"element_rule:id={eid}")

    for rule in e_rules:
        if "move_to_level" in rule.get("action", {}):
            apply_move({rule["element_id"]}, rule["action"]["move_to_level"],
                       f"element_rule:id={rule['element_id']}")

    print(f"  [4] Overrides: {override_count} elements modified, "
          f"{moved_nodes} nodes moved, {skipped_shared} node-moves skipped (shared with unmatched elements), "
          f"{moved_slabs} slabs moved, {skipped_unresolved} moves unresolved")
    return G, T, A



# ─────────────────────────────────────────────────────────────────────────────
# Geometry–Topology Synchronisation
# ─────────────────────────────────────────────────────────────────────────────
def sync_geometry_from_topology(G, T):
    """
    Synchronise linear geometry start/end coordinates with the cleaned topology
    node coordinates.

    Why this is needed:
      - topology.json stores the actual node_i/node_j graph used by FEA;
      - abstraction_report.json and view_abstraction.py draw geometry.start/end;
      - after snapping/moving nodes, geometry.start/end must be updated too,
        otherwise the viewer can still show apparent gaps.
    """
    node_map = {
        n["node_id"]: n.get("coord")
        for n in T.get("nodes", [])
        if n.get("coord") is not None
    }

    topo_map = {
        e["element_id"]: e
        for e in T.get("elements", [])
    }

    updated = 0

    for g in G:
        if g.get("geometry_type") != "linear":
            continue

        eid = g.get("element_id")
        topo = topo_map.get(eid)
        if not topo:
            continue

        ni = topo.get("node_i")
        nj = topo.get("node_j")

        if ni not in node_map or nj not in node_map:
            continue

        start = list(node_map[ni])
        end   = list(node_map[nj])

        geo = g.setdefault("geometry", {})
        geo["start"] = start
        geo["end"]   = end

        s = np.array(start, dtype=float)
        e = np.array(end,   dtype=float)
        v = e - s
        length = float(np.linalg.norm(v))

        geo["length"] = round(length, 4)

        if length > 1e-9:
            geo["direction"] = np.round(v / length, 6).tolist()

        updated += 1

    print(f"  [sync] Geometry synchronised from topology: {updated} linear elements")
    return G

# ─────────────────────────────────────────────────────────────────────────────
# Filter to FEA model
# ─────────────────────────────────────────────────────────────────────────────
def filter_fea(G, T, A):
    """Keep only fea_model elements. Rebuild topology nodes + connectivity."""
    attr_map = {e["element_id"]: e for e in A["elements"]}
    fea_ids  = {
        eid for eid, attr in attr_map.items()
        if (attr.get("abstraction") or {}).get("tag") == "fea_model"
    }

    G_out = [g for g in G if g["element_id"] in fea_ids]
    A_out = {"elements": [e for e in A["elements"] if e["element_id"] in fea_ids]}
    T_out = dict(T)
    T_out["elements"] = [e for e in T["elements"] if e["element_id"] in fea_ids]

    active_nodes = set()
    for e in T_out["elements"]:
        active_nodes.add(e["node_i"])
        active_nodes.add(e["node_j"])
    T_out["nodes"] = [n for n in T["nodes"] if n["node_id"] in active_nodes]

    node_map = {n["node_id"]: n for n in T_out["nodes"]}
    for n in T_out["nodes"]:
        n["connected_elements"] = []
    for e in T_out["elements"]:
        for key in ("node_i", "node_j"):
            nid = e[key]
            if nid in node_map:
                node_map[nid]["connected_elements"].append(e["element_id"])

    return G_out, T_out, A_out


# ─────────────────────────────────────────────────────────────────────────────
# Abstraction report
# ─────────────────────────────────────────────────────────────────────────────
def build_report(G, A, attr_map, scale, summary, role_detail, simplification_report):
    return {
        "scale":   scale,
        "summary": summary,
        "roles":   role_detail,
        "simplification": simplification_report,
        "elements": [
            {
                "element_id":    g["element_id"],
                "name":          g.get("name", ""),
                "role":          attr_map.get(g["element_id"], {}).get("role", ""),
                "role_original": attr_map.get(g["element_id"], {}).get("role_original"),
                "tag":           (g.get("abstraction") or {}).get("tag", "excluded"),
                "fea_type":      (g.get("abstraction") or {}).get("fea_type", ""),
                "reason":        (g.get("abstraction") or {}).get("reason", ""),
                "override":      (g.get("abstraction") or {}).get("override"),
                "level":         g.get("level"),
                "geometry_type": g.get("geometry_type", "linear"),
                "start":         (g.get("geometry") or {}).get("start"),
                "end":           (g.get("geometry") or {}).get("end"),
                "depth":         ((attr_map.get(g["element_id"]) or {})
                                  .get("section") or {}).get("depth", 0.0),
            }
            for g in G
        ],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def run_abstraction(in_dir, out_dir, scale, config_file=CONFIG_FILE):
    print(f"\n{'='*60}")
    print(f" Model Abstraction  —  scale: {scale.upper()}")
    print(f"{'='*60}")
    print(f" In  : {in_dir}")
    print(f" Out : {out_dir}")
    print(f" Cfg : {config_file}\n")

    G, T, A = load_all(in_dir)
    cfg      = load_config(config_file)

    print(f" Loaded: {len(G)} elements, {len(T['nodes'])} nodes")
    if cfg:
        print(f" Config: {len(cfg.get('excluded_element_ids', []))} excluded ids, "
              f"{len(cfg.get('exclude_name_patterns', []))} patterns, "
              f"{len((cfg.get('overrides') or {}).get('group_rules', []))} group rules, "
              f"{len((cfg.get('overrides') or {}).get('element_rules', []))} element rules")
    else:
        print(f" Config: none — using defaults")
    print()

    # Step 1 — Role correction
    G, A, role_corrections = correct_roles(G, A, cfg)

    # Step 2 — Simplification
    G, T, A, simp_report = simplify(G, T, A, cfg)

    # Step 3 — Classification
    levels = simp_report.get("levels", [])
    G, A, summary, role_detail = classify(G, A, scale, cfg, levels=levels)

    # Step 4 — Overrides
    G, T, A = apply_overrides(G, T, A, cfg, levels=levels)

    # Keep geometry.start/end consistent with the topology graph actually used by FEA.
    G = sync_geometry_from_topology(G, T)

    # Filter to fea_model only for control pipeline
    attr_map_full = {e["element_id"]: e for e in A["elements"]}
    report = build_report(G, A, attr_map_full, scale, summary, role_detail, simp_report)

    G_out, T_out, A_out = filter_fea(G, T, A)

    # Save
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "abstraction_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    save_all(G_out, T_out, A_out, out_dir)

    print(f"\n Nodes: {len(T['nodes'])} → {len(T_out['nodes'])}")
    print(f" Elements: {len(G)} → {len(G_out)} (fea_model only)")
    print(f" Saved to {out_dir}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    import sys
    # scale: CLI argument, else case.json "scale", else "global"
    scale = (sys.argv[1] if len(sys.argv) > 1
             else paths.case_config().get("scale", "global")).lower()
    if scale not in CRITERIA:
        print(f"[ERROR] Unknown scale '{scale}'. Choose: {list(CRITERIA.keys())}")
        sys.exit(1)
    run_abstraction(IN_DIR, OUT_DIR, scale)
