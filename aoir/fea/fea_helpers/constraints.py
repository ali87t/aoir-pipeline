"""
fea_helpers/constraints.py — Stage 2: supports, support springs, diaphragms.

Detects column-base supports (with connections.json overrides), attaches
authored support springs, and groups floor nodes into diaphragms. The diaphragm
dicts produced here are mutated later by fea_helpers.mass, which replaces the
frame master of a RIGID level with a synthetic master at the floor mass centre.

Idealisation inputs (all authored, none hard-coded per structure)
-----------------------------------------------------------------
  Diaphragm per level
      Source: the per-level decision made in the Model Config panel
      (model_config.json simplification.diaphragms → abstraction_report.json
      simplification.levels[*].diaphragm = rigid | semi_rigid | none).
      rigid       → rigidDiaphragm on UX,UY,RZ (synthetic master at CM)
      semi_rigid  → treated as flexible for now (no membrane element yet)
      none        → flexible: no plan constraint, in-plane stiffness from the
                    floor members only, floor mass spread over the real nodes
      Fallback (legacy): when no level carries a rigid/semi_rigid decision —
      i.e. the panel was never used — every level uses the global
      connections["diaphragm"]["mode"] (default "rigid"), as before.

  Support springs   (loads.json "support_springs", list of groups)
      {"name": "perimeter",
       "match": {"type": "vertical_only", "z": 5.57, "z_tol": 0.10,
                 "bbox": [xmin, xmax, ymin, ymax]},      # all keys optional
       "k_trans": 1.0e6,                                  # N/m, free UX/UY/UZ
       "k_rot":   0.0,                                    # N·m/rad, free RX/RY/RZ
       "zones":   {"N": k, "E": k, "S": k, "W": k},       # optional, overrides k_trans
       "zone_axis_deg": 0.0}                              # rotate the N/E/S/W frame
      A spring acts only on the DOFs the support leaves free (ops_builder).
      Zones are assigned by the angle of each node about the centroid of the
      group (E: -45..45°, N: 45..135°, W: 135..225°, S: 225..315°), so the
      perimeter stiffness can be identified per side by model updating.
"""

import json
import math
import os

from .defaults import _DEFAULT_CONNECTIONS
from aoir import paths


LEVEL_MATCH_TOL = 0.45      # m — floor level ↔ abstraction level
_MODE_MAP = {"rigid": "rigid", "semi_rigid": "flexible", "semi-rigid": "flexible",
             "none": "flexible", "flexible": "flexible", "": "flexible"}


# ─────────────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────────────
def _abstraction_levels():
    """[(label, z, raw_decision)] from abstraction_report.json, or []."""
    path = os.path.join(paths.ABSTRACT_DIR, "abstraction_report.json")
    if not os.path.exists(path):
        return []
    try:
        with open(path) as f:
            rep = json.load(f)
    except Exception as ex:
        print(f"[fea_basic] WARNING: abstraction_report unreadable ({ex})")
        return []
    simp = rep.get("simplification") or rep
    out = []
    for lvl in simp.get("levels", []) or []:
        z = lvl.get("z")
        if z is None:
            continue
        out.append((lvl.get("label", "?"), float(z),
                    str(lvl.get("diaphragm", "none") or "none").lower()))
    return out


def _resolve_level_modes(floor_levels, global_mode):
    """
    Map every floor z → (mode, label, source). Per-level decisions win; the
    legacy global mode is used only when the panel holds no decision at all.
    """
    abst = _abstraction_levels()
    decided = [a for a in abst if a[2] in ("rigid", "semi_rigid", "semi-rigid")]
    out = {}
    if not decided:
        why = ("no abstraction_report" if not abst else
               "no level marked rigid/semi_rigid in Model Config")
        print(f"[fea_basic] diaphragm: {why} → legacy global mode "
              f"'{global_mode}' on every level")
        for z in floor_levels:
            out[z] = (global_mode, None, "global")
        return out

    for z in floor_levels:
        best = min(abst, key=lambda a: abs(a[1] - z))
        if abs(best[1] - z) <= LEVEL_MATCH_TOL:
            raw = best[2]
            mode = _MODE_MAP.get(raw)
            if mode is None:
                print(f"[fea_basic] WARNING: unknown diaphragm decision {raw!r} "
                      f"for {best[0]} — treated as flexible")
                mode = "flexible"
            if raw in ("semi_rigid", "semi-rigid"):
                print(f"[fea_basic] NOTE: {best[0]} semi_rigid → modelled as "
                      f"flexible (floor members only; no membrane element)")
            out[z] = (mode, best[0], "model_config")
        else:
            print(f"[fea_basic] WARNING: floor z={z:.3f} matches no abstraction "
                  f"level (nearest {best[0]} z={best[1]:.3f}) → flexible")
            out[z] = ("flexible", None, "unmatched")
    return out


def _zone_of(x, y, cx, cy, axis_deg):
    a = (math.degrees(math.atan2(y - cy, x - cx)) - axis_deg) % 360.0
    if a < 45 or a >= 315:
        return "E"
    if a < 135:
        return "N"
    if a < 225:
        return "W"
    return "S"


def _apply_support_springs(supports, nodes, loads_cfg):
    """Attach k_trans / k_rot (and spring_group / zone tags) to supports."""
    groups = (loads_cfg or {}).get("support_springs") or []
    if not groups:
        return
    for g in groups:
        name  = g.get("name", "springs")
        match = g.get("match") or {}
        mtype = match.get("type")
        mz    = match.get("z")
        ztol  = float(match.get("z_tol", 0.10))
        bbox  = match.get("bbox")

        sel = []
        for s in supports:
            c = nodes.get(s["node_id"])
            if c is None:
                continue
            if mtype and s.get("type") != mtype:
                continue
            if mz is not None and abs(c[2] - float(mz)) > ztol:
                continue
            if bbox and not (bbox[0] <= c[0] <= bbox[1] and bbox[2] <= c[1] <= bbox[3]):
                continue
            sel.append(s)
        if not sel:
            print(f"[fea_basic] WARNING: support_springs '{name}' matched no support")
            continue

        k_tr  = float(g.get("k_trans", 0.0) or 0.0)
        k_ro  = float(g.get("k_rot", 0.0) or 0.0)
        zones = g.get("zones") or {}
        axis  = float(g.get("zone_axis_deg", 0.0) or 0.0)
        cx = sum(nodes[s["node_id"]][0] for s in sel) / len(sel)
        cy = sum(nodes[s["node_id"]][1] for s in sel) / len(sel)

        tally = {}
        for s in sel:
            x, y, _ = nodes[s["node_id"]]
            zn = _zone_of(x, y, cx, cy, axis)
            k = float(zones.get(zn, k_tr) or 0.0)
            if k > 0:
                s["k_trans"] = k
            if k_ro > 0:
                s["k_rot"] = k_ro
            s["spring_group"] = name
            s["zone"] = zn
            tally[zn] = tally.get(zn, 0) + 1
        ks = (" ".join(f"{z}={zones.get(z, k_tr):.3g}" for z in sorted(tally))
              if zones else f"{k_tr:.3g}")
        print(f"[fea_basic] support_springs '{name}': {len(sel)} supports "
              f"{dict(sorted(tally.items()))}  k_trans[N/m]: {ks}"
              + (f"  k_rot={k_ro:.3g}" if k_ro > 0 else ""))


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — Constraint table (supports + diaphragms)
# ─────────────────────────────────────────────────────────────────────────────
def _build_constraints(elements: list, geo_map: dict,
                       nodes: dict, fea_elements: list,
                       connections: dict = None,
                       loads_cfg: dict = None) -> tuple:
    """
    Returns (supports, diaphragms).

    supports   : [{"node_id", "fix", "type", [k_trans, k_rot, spring_group, zone]}]
    diaphragms : [{"name", "level", "label", "master", "slaves", "coupled_dofs",
                   "mode", "mode_source", "all"}]
    """
    conn      = connections or _DEFAULT_CONNECTIONS
    rules     = conn.get("default_rules", _DEFAULT_CONNECTIONS["default_rules"])
    sdofs_map = conn.get("support_dofs",  _DEFAULT_CONNECTIONS["support_dofs"])
    base_type = rules.get("column_base", "pinned")
    global_mode = (conn.get("diaphragm") or {}).get("mode", "rigid")
    if global_mode not in ("rigid", "flexible"):
        print(f"[fea_basic] WARNING: unknown diaphragm mode {global_mode!r} "
              f"— falling back to 'rigid'")
        global_mode = "rigid"
    base_dofs = sdofs_map.get(base_type, [1,1,1,1,1,1])

    # ── supports ─────────────────────────────────────────────────────────────
    col_elem_ids = {eid for eid, g in geo_map.items()
                    if g.get("inferred_type") == "column_candidate"}
    col_node_ids = set()
    for e in elements:
        if e["element_id"] in col_elem_ids:
            col_node_ids.update([e["node_i"], e["node_j"]])
    col_node_ids &= set(nodes)   # restrict to clean node table

    BASE_TOL = 0.05
    if col_node_ids:
        min_z    = min(nodes[n][2] for n in col_node_ids)
        supports = [
            {"node_id": nid, "fix": list(base_dofs), "type": base_type}
            for nid in col_node_ids
            if abs(nodes[nid][2] - min_z) < BASE_TOL
        ]
    else:
        supports = []
        print("[fea_basic] WARNING: no column nodes found — no supports generated")

    # ── per-node support overrides from boundary_conditions panel ─────────────
    node_supports = conn.get("node_supports", [])
    if node_supports:
        ns_map       = {ns["node_id"]: ns for ns in node_supports}
        existing_ids = {s["node_id"] for s in supports}
        for sup in supports:
            nid = sup["node_id"]
            if nid in ns_map:
                stype = ns_map[nid].get("type", base_type)
                sup["fix"]  = list(ns_map[nid].get("dofs")
                                   or sdofs_map.get(stype, base_dofs))
                sup["type"] = stype
        for ns in node_supports:
            nid = ns["node_id"]
            if nid not in existing_ids and nid in nodes:
                stype = ns.get("type", "fixed")
                dofs  = ns.get("dofs") or sdofs_map.get(stype, [1,1,1,1,1,1])
                if any(dofs):
                    supports.append({"node_id": nid, "fix": list(dofs),
                                     "type": stype})
        print(f"[fea_basic] node_supports applied: {len(node_supports)} overrides")

    # ── support springs (authored in loads.json) ─────────────────────────────
    _apply_support_springs(supports, nodes, loads_cfg)

    support_ids = {s["node_id"] for s in supports}

    # ── eligible nodes for diaphragms ────────────────────────────────────────
    frame_node_ids = set()
    for e in elements:
        frame_node_ids.update([e["node_i"], e["node_j"]])
    frame_node_ids &= set(nodes)
    diap_eligible = frame_node_ids - support_ids

    # ── floor levels: authored storeys (preferred) → beam-Z clustering ────────
    meta_path = os.path.join(paths.AO_IR_DIR, "model_meta.json")
    floor_levels = []
    if os.path.exists(meta_path):
        try:
            with open(meta_path) as f:
                _meta = json.load(f)
            floor_levels = sorted(
                s["elevation"] for s in _meta.get("storeys", [])
                if s.get("elevation") is not None
                and s["elevation"] > BASE_TOL + 0.5
            )
            if floor_levels:
                print(f"[fea_basic] floor levels from model_meta storeys: "
                      f"{[round(f,3) for f in floor_levels]}")
        except Exception as ex:
            print(f"[fea_basic] WARNING: model_meta unreadable ({ex}) — clustering")

    if not floor_levels:
        beam_elem_ids = {eid for eid, g in geo_map.items()
                         if g.get("inferred_type") == "beam_candidate"}
        beam_node_ids = set()
        for e in elements:
            if e["element_id"] in beam_elem_ids:
                beam_node_ids.update([e["node_i"], e["node_j"]])
        beam_node_ids &= set(nodes)
        beam_node_ids -= support_ids

        GAP_THR = 0.8
        raw_z = sorted(nodes[n][2] for n in beam_node_ids)
        if not raw_z:
            raw_z = sorted(nodes[n][2] for n in diap_eligible if nodes[n][2] > BASE_TOL)

        clusters = []
        if raw_z:
            cluster = [raw_z[0]]
            for z in raw_z[1:]:
                if z - cluster[-1] > GAP_THR:
                    clusters.append(cluster)
                    cluster = [z]
                else:
                    cluster.append(z)
            clusters.append(cluster)
        MIN_NODES = 6
        floor_levels = sorted(
            sum(c) / len(c) for c in clusters
            if len(c) >= MIN_NODES and sum(c) / len(c) > BASE_TOL + 0.5
        )
        print(f"[fea_basic] floor levels detected (clustered): "
              f"{[round(f,3) for f in floor_levels]}")

    if not floor_levels:
        print("[fea_basic] WARNING: no floor levels — check column detection")
        return supports, []

    # ── assign nodes to nearest floor level, within a Z-band ──────────────────
    DIAPH_BAND = 0.45   # m
    levels: dict = {z: [] for z in floor_levels}
    skipped_band = 0
    for nid in diap_eligible:
        z       = nodes[nid][2]
        nearest = min(floor_levels, key=lambda fz: abs(fz - z))
        if abs(nearest - z) <= DIAPH_BAND:
            levels[nearest].append(nid)
        else:
            skipped_band += 1
    print(f"[fea_basic] diaphragm band ±{DIAPH_BAND} m: "
          f"{skipped_band} mid-height nodes left unconstrained")

    level_modes = _resolve_level_modes(floor_levels, global_mode)

    # ── build diaphragm dicts ─────────────────────────────────────────────────
    print("[fea_basic] floor groups:")
    diaphragms = []
    for i, (lvl_z, nids) in enumerate(sorted(levels.items())):
        mode, label, src = level_modes[lvl_z]
        print(f"  z={lvl_z:.3f} m  {label or '-':>4s}  {len(nids):4d} nodes  "
              f"→ {mode:8s} [{src}]")
        if len(nids) < 2:
            print(f"[fea_basic] WARNING: floor z={lvl_z} has only {len(nids)} "
                  f"node(s) — skipping diaphragm")
            continue
        cx = sum(nodes[n][0] for n in nids) / len(nids)
        cy = sum(nodes[n][1] for n in nids) / len(nids)
        master = min(nids, key=lambda n: (nodes[n][0]-cx)**2 + (nodes[n][1]-cy)**2)
        slaves = [n for n in nids if n != master]
        rigid  = (mode == "rigid")

        # Flexible: the group is still detected — level, node list and the
        # floor-mass bookkeeping remain — but no slave is coupled, so the plan
        # stiffness comes from the floor members alone and mass.py spreads the
        # floor mass over the real nodes.
        diaphragms.append({
            "name":         f"D{i+1}",
            "level":        round(lvl_z, 4),
            "label":        label,
            "master":       master,
            "slaves":       slaves if rigid else [],
            "coupled_dofs": [1, 2, 6] if rigid else [],
            "mode":         mode,
            "mode_source":  src,
            "all":          nids,
        })

    return supports, diaphragms
