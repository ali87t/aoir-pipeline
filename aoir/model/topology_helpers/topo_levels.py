"""
topo_levels — storey level resolution and endpoint Z snapping.

Level source priority:
  1. config["levels"]["manual"]          — explicit per-case override
  2. model_meta.json storeys             — authored Revit levels (preferred)
  3. auto-cluster from column endpoints  — fallback for meta-less models

Replaces the old hardcoded USE_KNOWN_STELLA_LEVELS / KNOWN_LEVELS_Z.
"""

import json
import os

from .shared import is_linear, is_column, cluster_1d, nearest_value, update_linear_geometry


def resolve_levels(geometry_data, cfg, meta_path=None):
    lv_cfg = cfg.get("levels", {})

    # 1. manual override
    manual = lv_cfg.get("manual") or []
    if manual:
        print(f"[topology] Levels: manual override {manual}")
        return [float(z) for z in manual]

    # 2. model_meta.json storeys
    if meta_path and os.path.exists(meta_path):
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            levels = [s["elevation"] for s in meta.get("storeys", [])
                      if s.get("elevation") is not None]
            if levels:
                print(f"[topology] Levels: from model_meta storeys {levels}")
                return sorted(levels)
        except Exception as ex:
            print(f"[topology][WARN] meta levels unreadable ({ex}) — falling back")

    # 3. auto-cluster from column ends (then any linear element)
    tol = cfg["tolerances"]["level_snap"]
    z_values = []
    for g in geometry_data:
        if is_linear(g) and is_column(g):
            z_values.extend([g["geometry"]["start"][2], g["geometry"]["end"][2]])
    if not z_values:
        for g in geometry_data:
            if is_linear(g):
                z_values.extend([g["geometry"]["start"][2], g["geometry"]["end"][2]])

    levels = cluster_1d(z_values, tol)
    print(f"[topology] Levels: auto-detected {levels}")
    return levels


def snap_z_to_levels(z, levels, tol):
    if not levels:
        return float(z), False
    d, target = nearest_value(z, levels)
    if d <= tol:
        return target, True
    return float(z), False


def snap_all_endpoints_to_levels(geometry_data, levels, cfg):
    tol = cfg["tolerances"]["level_snap"]
    count = 0
    for g in geometry_data:
        if not is_linear(g):
            continue
        s = list(g["geometry"]["start"])
        e = list(g["geometry"]["end"])

        s[2], ok1 = snap_z_to_levels(s[2], levels, tol)
        e[2], ok2 = snap_z_to_levels(e[2], levels, tol)

        if ok1 or ok2:
            count += 1
            update_linear_geometry(g, s, e)

    print(f"[topology] Level snapping: {count} linear elements updated")
    return geometry_data
