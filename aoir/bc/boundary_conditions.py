"""
boundary_conditions.py — Boundary Conditions Backend
Pipeline position: control → [boundary_conditions] → fea_basic

Auto-detects from IFC/topology:
  - Column base support nodes
  - Wall base nodes
  - Manual supports from control step 10 (manual_supports.json)
  - Free beam ends (endpoints with no connection)
  - IFC pset hints for connection types
  - Material/load data from IFC
  - Floor levels (from the beam network)
  - Per-level wall lines (from IfcWall geometry, when the IFC carries walls)

Writes:
  - <case>/data/boundary_conditions/connections.json   (regenerated every run)
  - <case>/config/loads.json                           (authored entries kept,
                                                        missing levels filled)

Engineer can then adjust via boundary_conditions_panel.py before running fea_basic.

CASE INDEPENDENCE
-----------------
This module contains no structure-specific data. Floor levels come from the
topology; per-level mass values come from loads.json (authored in the panel) or
from the IFC. On re-run authored entries are PRESERVED — detection only fills
levels that have no authored counterpart, and only refreshes wall lines whose
source is "ifc_wall".
"""

import json
import math
import os

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────
from aoir import paths

AOIR_DIR = paths.REFINED_DIR
RAW_DIR  = paths.AO_IR_DIR
BC_DIR   = paths.BC_DIR

# ─────────────────────────────────────────────────────────────────────────────
# Defaults
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_RULES = {
    "column_base":    "fixed",
    "beam_to_column": "pinned",
    "beam_to_beam":   "pinned",
    "brace_to_frame": "truss",
}

RELEASE_DOFS = {
    "moment": {"i": [0,0,0,0,0,0], "j": [0,0,0,0,0,0]},
    "pinned": {"i": [0,0,0,0,1,1], "j": [0,0,0,0,1,1]},
    "truss":  {"i": [0,0,0,1,1,1], "j": [0,0,0,1,1,1]},
    "free":   {"i": [0,0,0,0,0,0], "j": [1,1,1,1,1,1]},
}

SUPPORT_DOFS = {
    "fixed":  [1,1,1,1,1,1],
    "pinned": [1,1,1,0,0,0],
    "roller": [0,1,1,0,0,0],
    # vertical_only — bearing without horizontal restraint. Needed for elements
    # that rest on a slab rather than being anchored to it (e.g. a stair bottom
    # flight). With "pinned" such an element becomes a full-height
    # diagonal brace to ground; with "vertical_only" it carries its own weight
    # and contributes almost no lateral stiffness. Real connections lie between
    # the two — a high-sensitivity candidate for PSO model updating.
    "vertical_only": [0,0,1,0,0,0],
    "free":   [0,0,0,0,0,0],
}

DEFAULT_LOADS = {
    "wall":          {"equivalent_density": 205, "thickness": 0.10},
    "slab":          {"equivalent_density": 208, "thickness": 0.20},

    # Per-level non-structural mass.
    #
    # Generated as one entry per detected floor level by detect_floor_levels().
    # NOTHING structure-specific belongs here — author values in the panel, which
    # writes them to loads.json, and this module preserves them on re-run.
    #
    #   z            — floor level (re-snapped to the current topology each run)
    #   deck_kg_m2   — areal mass of the floor/roof package
    #   wall_lines   — positioned wall masses; these are what produce a genuine
    #                  mass eccentricity. Each: {axis, value, span, kg, source}
    #                  axis="y" → line runs along X at fixed y=value, span=[x0,x1]
    #                  axis="x" → line runs along Y at fixed x=value, span=[y0,y1]
    #   point_masses — {coord:[x,y], kg}
    #   wall_kg      — LEGACY scalar, no position; lands at the geometric centre
    #                  and therefore contributes zero eccentricity. Still read by
    #                  fea_basic for back-compatibility. Prefer wall_lines.
    "floor_mass": [],

    "floor_mass_defaults": {
        "deck_kg_m2":   0.0,
        "wall_lines":   [],
        "point_masses": [],
    },

    "floor_sdl_kpa": 0.0,
    "live_kpa":      2.0,
    # Modal mass is permanent only (G1 + G2 + walls): OMA identification is
    # ambient, so no variable load participates. live_psi2 is retained for
    # future seismic combinations but is not applied to the modal mass.
    "live_psi2":     0.3,
    "g":             9.81,
    "brace_section_override": None,

    # ── Brace idealisation ───────────────────────────────────────────────────
    # Applied by fea_helpers/elements.py to brace-type members only.
    #
    # brace_eff_area — per-section multiplier on the brace AXIAL AREA (EA/L):
    #   connection slip, eccentric single-angle attachment, partial axial
    #   engagement. It does NOT reduce brace mass (Area_gross is kept for
    #   self-weight). 1.0 = gross section — the only defensible default for a
    #   new structure; identify per-section values by PSO (EA_scale), not by
    #   hand-tuning here.
    #
    # brace_connection — per-section end condition ("moment" | "pinned" |
    #   {type, i_factor}) from connection drawings/photos; a physical input.
    #   elements.py uses the case dict if loads.json defines the key at all, so
    #   list every brace section that should not take "_default".
    "brace_eff_area": {
        "_default":    1.0,
    },
    "brace_connection": {
        "_default":    "moment",
    },
}

Z_BASE_TOL      = 0.1    # m — nodes within this of min Z are base nodes
FLOOR_LEVEL_GAP = 0.80   # m — min separation between distinct floor levels
FLOOR_BASE_TOL  = 0.30   # m — nodes this close to min Z are ground, not a floor
FLOOR_MATCH_TOL = 0.45   # m — authored floor_mass z matches a detected level
WALL_MIN_LEN    = 0.50   # m — shorter wall footprints are ignored
WALL_MIN_HEIGHT = 0.50   # m


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def dist2D(a, b):
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)


def dist3D_(a, b):
    return math.sqrt(sum((x-y)**2 for x, y in zip(a, b)))


def _pset_value(psets, key):
    for pset in psets.values():
        if key in pset:
            return pset[key]
    return None


def _deep(obj):
    """Deep copy of plain JSON-compatible data."""
    return json.loads(json.dumps(obj))


# ─────────────────────────────────────────────────────────────────────────────
# Auto-detection — supports
# ─────────────────────────────────────────────────────────────────────────────
def detect_support_nodes(G, T, A):
    """
    Detect column base nodes and wall base nodes.
    Returns list of {node_id, coord, source, type}
    """
    attr_map  = {e["element_id"]: e for e in A["elements"]}
    node_map  = {n["node_id"]: n["coord"] for n in T["nodes"]}

    col_ids   = {g["element_id"] for g in G if g.get("inferred_type") == "column_candidate"}
    wall_ids  = {g["element_id"] for g in G
                 if g.get("inferred_type") in ("wall_candidate",) or
                 g.get("geometry_type") == "surface"}

    # find global min Z
    all_z = [n["coord"][2] for n in T["nodes"]]
    min_z = min(all_z) if all_z else 0.0

    supports = {}

    # column base nodes
    for e in T["elements"]:
        if e["element_id"] not in col_ids:
            continue
        ni, nj = e["node_i"], e["node_j"]
        ci, cj = node_map.get(ni), node_map.get(nj)
        if not ci or not cj:
            continue
        base_id = ni if ci[2] <= cj[2] else nj
        base_coord = node_map[base_id]
        if abs(base_coord[2] - min_z) <= Z_BASE_TOL:
            if base_id not in supports:
                supports[base_id] = {
                    "node_id": base_id,
                    "coord":   base_coord,
                    "source":  "column_base",
                    "type":    DEFAULT_RULES["column_base"],
                    "dofs":    SUPPORT_DOFS[DEFAULT_RULES["column_base"]],
                }

    print(f"  [BC] Column base supports detected: {len(supports)}")

    # wall base nodes — from raw geometry vertices at base
    raw_path = os.path.join(RAW_DIR, "raw_extracted.json")
    if os.path.exists(raw_path):
        with open(raw_path) as f: raw = json.load(f)
        wall_base_count = 0
        for elem in raw:
            role = (elem.get("structural_role") or {}).get("role", "")
            if role not in ("wall",):
                continue
            verts = elem.get("vertices") or []
            if not verts:
                continue
            # find base vertices (lowest Z)
            min_vz = min(v[2] for v in verts)
            base_verts = [v for v in verts if abs(v[2] - min_vz) < Z_BASE_TOL]
            # find topology nodes near these vertices
            for bv in base_verts:
                for nid, coord in node_map.items():
                    if (abs(coord[0]-bv[0]) < 0.1 and
                        abs(coord[1]-bv[1]) < 0.1 and
                        abs(coord[2]-bv[2]) < 0.1):
                        if nid not in supports:
                            supports[nid] = {
                                "node_id": nid,
                                "coord":   coord,
                                "source":  "wall_base",
                                "type":    "fixed",
                                "dofs":    SUPPORT_DOFS["fixed"],
                            }
                            wall_base_count += 1
        print(f"  [BC] Wall base supports detected: {wall_base_count}")

    return list(supports.values())


def merge_manual_supports(supports, T, bc_dir):
    """
    Merge engineer-authored supports written by control_helpers/ctrl_manual_edits.py.

    Needed because auto-detection only finds COLUMN base nodes at min Z. A stair
    stringer base connects to a beam only, so it is invisible to that rule and
    must be declared manually.

    Staleness guard
    ---------------
    manual_supports.json stores both node_id and coord. node_id is only valid
    for the topology it was resolved against; if control ran again with a
    different model the IDs shift. So the coord is re-checked, and the support
    is re-resolved by nearest node when the ID no longer matches.

    Returns updated supports list.
    """
    path = os.path.join(bc_dir, "manual_supports.json")
    if not os.path.exists(path):
        print("  [BC] Manual supports: none")
        return supports

    with open(path) as f:
        manual = json.load(f).get("node_supports", [])

    if not manual:
        print("  [BC] Manual supports: none")
        return supports

    node_map    = {n["node_id"]: n["coord"] for n in T["nodes"]}
    existing    = {s["node_id"] for s in supports}
    added       = 0
    updated     = 0
    relocated   = 0
    skipped     = 0

    for ms in manual:
        nid   = ms.get("node_id")
        coord = ms.get("coord")
        stype = ms.get("type", "pinned")

        # verify / re-resolve
        if nid in node_map and coord and dist3D_(node_map[nid], coord) < 1e-3:
            pass                                     # id still valid
        elif coord:
            cands = [(dist3D_(c, coord), n) for n, c in node_map.items()]
            if not cands:
                print(f"  [BC][SKIP] manual support: topology has no nodes")
                skipped += 1
                continue
            d, best = min(cands, key=lambda x: x[0])
            if d > 0.30:
                print(f"  [BC][SKIP] manual support at {coord}: nearest node "
                      f"{best} is {d:.3f} m away — stale, rerun Control")
                skipped += 1
                continue
            if best != nid:
                print(f"  [BC] manual support re-resolved: node {nid} → {best} "
                      f"(coord {coord}, d={d:.3f} m)")
                relocated += 1
            nid = best
        elif nid not in node_map:
            print(f"  [BC][SKIP] manual support: node {nid} not in topology "
                  f"and no coord to re-resolve")
            skipped += 1
            continue

        # an explicit dofs mask (type="custom") is honored verbatim; the named
        # types map through SUPPORT_DOFS as before.
        dofs = ms.get("dofs") or SUPPORT_DOFS.get(stype, SUPPORT_DOFS["pinned"])

        if nid in existing:
            for s in supports:
                if s["node_id"] == nid:
                    s["type"]   = stype
                    s["dofs"]   = dofs
                    s["source"] = "manual_edit"
                    updated += 1
            continue

        supports.append({
            "node_id": nid,
            "coord":   node_map[nid],
            "source":  "manual_edit",
            "type":    stype,
            "dofs":    dofs,
        })
        existing.add(nid)
        added += 1

    print(f"  [BC] Manual supports: {added} added, {updated} overrode auto-detected, "
          f"{relocated} re-resolved, {skipped} skipped")
    return supports


def detect_free_ends(G, T, A):
    """
    Detect beam endpoints that are not connected to any column.
    These are potential free/cantilever ends.
    Returns list of {element_id, end ('i'|'j'), node_id, coord}
    """
    attr_map  = {e["element_id"]: e for e in A["elements"]}
    node_map  = {n["node_id"]: n["coord"] for n in T["nodes"]}

    col_ids  = {g["element_id"] for g in G if g.get("inferred_type") == "column_candidate"}
    beam_ids = {g["element_id"] for g in G if g.get("inferred_type") == "beam_candidate"}

    col_nodes = set()
    for e in T["elements"]:
        if e["element_id"] in col_ids:
            col_nodes.add(e["node_i"])
            col_nodes.add(e["node_j"])

    free_ends = []
    for e in T["elements"]:
        if e["element_id"] not in beam_ids:
            continue
        for end, nid in [("i", e["node_i"]), ("j", e["node_j"])]:
            # check if node is connected to any column
            node = next((n for n in T["nodes"] if n["node_id"] == nid), None)
            if not node:
                continue
            connected = set(node.get("connected_elements", []))
            if not connected & col_ids:
                # also check if connected to other beams only
                other_beams = connected & beam_ids - {e["element_id"]}
                if not other_beams:
                    # truly isolated endpoint → free end candidate
                    free_ends.append({
                        "element_id": e["element_id"],
                        "end":        end,
                        "node_id":    nid,
                        "coord":      node_map.get(nid),
                    })

    print(f"  [BC] Free end candidates detected: {len(free_ends)}")
    return free_ends


def detect_ifc_connections(A):
    """
    Try to extract connection type from IFC psets.
    Returns list of {element_id, connection}
    """
    overrides = []
    for elem in A["elements"]:
        psets = elem.get("property_sets", {})
        conn  = (_pset_value(psets, "ConnectionType") or
                 _pset_value(psets, "JointType")      or
                 _pset_value(psets, "EndRelease"))
        if not conn:
            continue
        cl = str(conn).lower()
        if "moment" in cl or "rigid" in cl:
            overrides.append({"element_id": elem["element_id"], "connection": "moment"})
        elif "pin" in cl or "hinge" in cl or "simple" in cl:
            overrides.append({"element_id": elem["element_id"], "connection": "pinned"})

    print(f"  [BC] IFC connection overrides: {len(overrides)}")
    return overrides


# ─────────────────────────────────────────────────────────────────────────────
# Auto-detection — floor levels and floor mass
# ─────────────────────────────────────────────────────────────────────────────
def detect_floor_levels(G, T, gap=FLOOR_LEVEL_GAP, base_tol=FLOOR_BASE_TOL):
    """
    Cluster beam-node Z values into floor levels; ground level is excluded.

    Mirrors ctrl_column_split._floor_levels_from_beams so that Control and
    Boundary Conditions agree on what counts as a floor. This is what makes the
    floor_mass block structure-independent: the levels come from the model, not
    from a hardcoded list.

    Returns a sorted list of level Z values.
    """
    beam_ids = {g["element_id"] for g in G
                if g.get("inferred_type") == "beam_candidate"}
    node_map = {n["node_id"]: n["coord"] for n in T["nodes"]}

    zs = []
    for e in T["elements"]:
        if e["element_id"] not in beam_ids:
            continue
        for nid in (e["node_i"], e["node_j"]):
            c = node_map.get(nid)
            if c:
                zs.append(c[2])

    if not zs or not node_map:
        print("  [BC] Floor levels detected: none (no beam network)")
        return []

    min_z = min(c[2] for c in node_map.values())

    zs.sort()
    clusters, cur = [], [zs[0]]
    for z in zs[1:]:
        if z - cur[-1] <= gap:
            cur.append(z)
        else:
            clusters.append(cur)
            cur = [z]
    clusters.append(cur)

    levels = [round(sum(c) / len(c), 3) for c in clusters]
    levels = [z for z in levels if abs(z - min_z) > base_tol]

    print(f"  [BC] Floor levels detected: {levels}")
    return levels


def detect_wall_lines(levels, loads_cfg, tol=FLOOR_MATCH_TOL):
    """
    Derive per-level wall lines from IfcWall geometry in raw_extracted.json.

    A wall is reduced to a line load: a dominant plan axis, an offset on the
    perpendicular axis, and a span. Its mass is

        kg = equivalent_density x thickness x length x height

    and it is assigned to the floor level it stands ON (nearest level at or
    below its base), because that diaphragm carries it.

    Axis convention matches fea_basic._line_mass_distribution:
        axis="y"  → line runs along X at fixed y=value, span=[x0,x1]
        axis="x"  → line runs along Y at fixed x=value, span=[y0,y1]

    Returns {level_z: [wall_line, ...]}, empty when the IFC carries no walls
    (calculation-only models) — the panel then supplies them manually.
    """
    out = {z: [] for z in levels}
    raw_path = os.path.join(RAW_DIR, "raw_extracted.json")
    if not os.path.exists(raw_path) or not levels:
        return out

    with open(raw_path) as f:
        raw = json.load(f)

    rho = float(loads_cfg["wall"]["equivalent_density"])
    t   = float(loads_cfg["wall"]["thickness"])
    n   = 0

    for e in raw:
        role = (e.get("structural_role") or {}).get("role", "")
        if e.get("ifc_class") != "IfcWall" and role != "wall":
            continue
        verts = e.get("vertices") or []
        if len(verts) < 3:
            continue

        xs = [v[0] for v in verts]
        ys = [v[1] for v in verts]
        zs = [v[2] for v in verts]
        dx, dy = max(xs) - min(xs), max(ys) - min(ys)
        h      = max(zs) - min(zs)
        z_base = min(zs)

        cands = [z for z in levels if z <= z_base + tol]
        if not cands:
            continue
        lvl = min(cands, key=lambda z: abs(z - z_base))

        if dx >= dy:                      # runs along X, offset in Y
            axis   = "y"
            value  = 0.5 * (min(ys) + max(ys))
            span   = [min(xs), max(xs)]
            length = dx
        else:                             # runs along Y, offset in X
            axis   = "x"
            value  = 0.5 * (min(xs) + max(xs))
            span   = [min(ys), max(ys)]
            length = dy

        if length < WALL_MIN_LEN or h < WALL_MIN_HEIGHT:
            continue

        out[lvl].append({
            "axis":   axis,
            "value":  round(value, 4),
            "span":   [round(span[0], 4), round(span[1], 4)],
            "kg":     round(rho * t * length * h, 1),
            "source": "ifc_wall",
            "note":   e.get("name") or e.get("ifc_class") or "IfcWall",
        })
        n += 1

    if n:
        detail = ", ".join(f"z={z}:{len(v)}" for z, v in out.items() if v)
        print(f"  [BC] Wall lines from IFC: {n}  ({detail})")
    else:
        print("  [BC] Wall lines from IFC: none "
              "(calculation-only model — author them in the panel)")
    return out


def _merge_wall_lines(authored, detected):
    """
    Wall-line merge policy, mirroring the support override contract:

      * source="manual_edit"  — engineer authored; never touched by detection
      * source="ifc_wall"     — regenerated from the IFC on every run
      * source="default"/none — treated as authored and preserved

    Returns the merged list.
    """
    kept = [w for w in authored if w.get("source") != "ifc_wall"]
    return kept + _deep(detected)


def _merge_floor_mass(levels, authored, defaults, wall_lines_by_level,
                      tol=FLOOR_MATCH_TOL):
    """
    Build one floor_mass entry per detected level.

    An authored entry whose z still matches a level is carried over intact and
    re-snapped to the current topology z; missing schema keys are backfilled so
    the panel always has fields to bind to. Authored levels that no longer exist
    are reported and dropped — same staleness contract as merge_manual_supports.
    """
    out, used = [], set()

    for z in levels:
        match, best_d, mi = None, 1e9, None
        for i, fm in enumerate(authored):
            if i in used:
                continue
            d = abs(float(fm.get("z", 1e9)) - z)
            if d < best_d:
                match, best_d, mi = fm, d, i

        if match is not None and best_d <= tol:
            used.add(mi)
            entry = _deep(match)
            entry["z"] = z                       # re-snap to current topology
            for k, v in defaults.items():        # backfill new schema keys
                entry.setdefault(k, _deep(v))
        else:
            entry = {"z": z, "note": ""}
            entry.update(_deep(defaults))

        entry["wall_lines"] = _merge_wall_lines(
            entry.get("wall_lines") or [], wall_lines_by_level.get(z, []))
        out.append(entry)

    for i, fm in enumerate(authored):
        if i not in used:
            print(f"  [BC][WARN] authored floor_mass z={fm.get('z')} has no "
                  f"matching level — dropped (rerun Control if unexpected)")

    n_auth = len(used)
    print(f"  [BC] floor_mass: {len(out)} levels "
          f"({n_auth} authored preserved, {len(out) - n_auth} defaulted)")
    return out


def detect_loads(A, levels=None, existing=None):
    """
    Assemble loads.json content.

    levels   : floor levels from detect_floor_levels()
    existing : previously written loads.json, so authored values survive re-runs

    Returns (loads_dict, sources_dict).
    """
    out = _deep(DEFAULT_LOADS)
    existing = existing or {}
    sources = {}

    # carry over authored scalars before anything derived from them is computed
    for key in ("wall", "slab"):
        if isinstance(existing.get(key), dict):
            out[key].update(existing[key])
    # brace_eff_area / brace_connection are authored idealisation choices, not
    # detected quantities — they must survive a BC re-run like any other
    # engineer-set value, otherwise a regeneration silently resets the brace
    # stiffness to gross section and every downstream frequency changes.
    for key in ("floor_sdl_kpa", "live_kpa", "live_psi2", "g",
                "brace_section_override", "brace_eff_area",
                "brace_connection", "beam_connection",
                "support_springs"):
        if key in existing:
            out[key] = existing[key]
    if "floor_sdl_kpa" in existing:
        sources["sdl"] = "authored"      # P0: not "default"

    raw_path = os.path.join(RAW_DIR, "raw_extracted.json")
    raw = None
    if os.path.exists(raw_path):
        with open(raw_path) as f:
            raw = json.load(f)

    if raw is not None:
        # wall density
        for e in raw:
            if e.get("ifc_class") != "IfcWall": continue
            details = (e.get("material") or {}).get("details", {})
            d = details.get("Density") or details.get("MassDensity")
            if d and float(d) > 0:
                out["wall"]["equivalent_density"] = float(d)
                sources["wall_density"] = "ifc_material"; break
        sources.setdefault("wall_density", "default")

        # slab density
        for e in raw:
            if e.get("ifc_class") != "IfcSlab": continue
            details = (e.get("material") or {}).get("details", {})
            d = details.get("Density") or details.get("MassDensity")
            if d and float(d) > 0:
                out["slab"]["equivalent_density"] = float(d)
                sources["slab_density"] = "ifc_material"; break
        sources.setdefault("slab_density", "default")

        # SDL from psets
        for e in raw:
            psets = e.get("property_sets", {})
            sdl = (_pset_value(psets, "SuperimposedDeadLoad") or
                   _pset_value(psets, "SDL") or
                   _pset_value(psets, "FinishLoad"))
            if sdl is not None:
                out["floor_sdl_kpa"] = float(sdl)
                sources["sdl"] = "ifc_pset"; break
        sources.setdefault("sdl", "default")
    else:
        sources = {"wall_density": "default", "slab_density": "default",
                   "sdl": sources.get("sdl", "default")}

    # ── floor_mass: one entry per detected level, authored values preserved ──
    levels = levels or []
    wall_lines = detect_wall_lines(levels, out)
    out["floor_mass"] = _merge_floor_mass(
        levels,
        existing.get("floor_mass") or [],
        out.get("floor_mass_defaults", {}),
        wall_lines,
    )
    sources["wall_lines"] = "ifc_wall" if any(wall_lines.values()) else "manual"

    print(f"  [BC] Load sources: {sources}")
    return out, sources


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def build_boundary_conditions(aoir_dir, bc_dir, loads_path=paths.LOADS_FILE):
    print("Boundary Conditions — auto-detection")
    os.makedirs(bc_dir, exist_ok=True)
    os.makedirs(os.path.dirname(loads_path), exist_ok=True)

    # load data
    with open(os.path.join(aoir_dir, "geometry.json"))   as f: G = json.load(f)
    with open(os.path.join(aoir_dir, "topology.json"))   as f: T = json.load(f)
    with open(os.path.join(aoir_dir, "attributes.json")) as f: A = json.load(f)

    # previously authored loads — merged, never clobbered
    existing = {}
    if os.path.exists(loads_path):
        with open(loads_path) as f:
            existing = json.load(f)

    # auto-detect
    levels         = detect_floor_levels(G, T)
    support_nodes  = detect_support_nodes(G, T, A)
    support_nodes  = merge_manual_supports(support_nodes, T, bc_dir)
    free_ends      = detect_free_ends(G, T, A)
    ifc_overrides  = detect_ifc_connections(A)
    loads, sources = detect_loads(A, levels, existing)

    # ── connections.json ──────────────────────────────────────────────────────
    connections = {
        "_note":         "Auto-generated by boundary_conditions.py. Adjust in panel.",
        "_source":       "boundary_conditions.py",
        "default_rules": DEFAULT_RULES,
        "release_dofs":  RELEASE_DOFS,
        "support_dofs":  SUPPORT_DOFS,
        "node_supports": support_nodes,
        "free_ends":     free_ends,
        "overrides":     ifc_overrides,
    }

    conn_path = os.path.join(bc_dir, "connections.json")
    with open(conn_path, "w") as f:
        json.dump(connections, f, indent=2)
    print(f"\n  connections.json → {conn_path}")
    print(f"    {len(support_nodes)} support nodes")
    print(f"    {len(free_ends)} free end candidates")
    print(f"    {len(ifc_overrides)} IFC overrides")

    # ── loads.json ────────────────────────────────────────────────────────────
    loads["_note"]    = "Auto-generated by boundary_conditions.py. Adjust in panel."
    loads["_source"]  = "boundary_conditions.py"
    loads["_sources"] = sources

    with open(loads_path, "w") as f:
        json.dump(loads, f, indent=2)
    print(f"\n  loads.json → {loads_path}")
    print(f"    wall: {loads['wall']['equivalent_density']} kg/m³  t={loads['wall']['thickness']}m")
    print(f"    slab: {loads['slab']['equivalent_density']} kg/m³  t={loads['slab']['thickness']}m")
    print(f"    SDL={loads['floor_sdl_kpa']} kN/m²  live={loads['live_kpa']} kN/m²")
    if float(loads.get('floor_sdl_kpa') or 0) > 20:
        print(f"    [WARN] SDL={loads['floor_sdl_kpa']} kN/m² is implausible "
              f"(typical 0.5–5). Check loads.json / BC panel.")
    for fm in loads["floor_mass"]:
        nw     = len(fm.get("wall_lines") or [])
        npm    = len(fm.get("point_masses") or [])
        legacy = f"  wall_kg={fm['wall_kg']}" if fm.get("wall_kg") else ""
        print(f"    z={fm['z']}  deck={fm.get('deck_kg_m2', 0)} kg/m²  "
              f"wall_lines={nw}  point_masses={npm}{legacy}")


if __name__ == "__main__":
    build_boundary_conditions(AOIR_DIR, BC_DIR)
