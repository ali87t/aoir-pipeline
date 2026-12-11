"""
build_topology.py — AO-IR topology orchestrator.

Converts imperfect BIM-derived line geometry into an analysis-oriented
connected topology for FEA. All logic lives in topology_helpers/ (one
file per step, mirroring control_helpers/). Case-specific behavior comes
from topology_config.json — this file contains NO structure-specific
constants.

Pipeline:
  1. repair_axes     — level snap, grid reconstruction, endpoint snap,
                       brace endpoint repair
  2. initial         — nodes + elements from repaired endpoints
  3. member_splits   — split beams/columns at intermediate nodes
  4. brace_crosses   — OPTIONAL crossing node at brace/brace intersections
                       (off for continuous corner-to-corner X-braces)
  5. cleanup         — degenerate removal + geometry/topology sync

Config resolution:
  data/boundary_conditions/<case>/topology_config.json  (if present)
  else DEFAULT_CONFIG below.

Levels resolution (topo_levels.resolve_levels):
  config levels.manual  >  model_meta.json storeys  >  auto-cluster
"""

import json
import os

from aoir.model.topology_helpers import (
    resolve_levels, snap_all_endpoints_to_levels,
    build_xy_grid, make_joint_candidates, snap_beam_column_endpoints,
    repair_brace_endpoints,
    build_initial_topology,
    refine_primary_member_splits,
    refine_brace_crosses,
    remove_degenerate_elements, sync_geometry_from_topology,
)


# --------------------------------------------------
# DEFAULT CONFIG
# (written to topology_config.json on first run if missing)
# --------------------------------------------------

DEFAULT_CONFIG = {
    "steps": {
        "repair_axes":   True,
        "member_splits": True,
        "brace_crosses": False,   # continuous X-braces: no crossing node
        "cleanup":       True,
    },
    "tolerances": {
        "node_merge":   0.05,   # general node merge [m]
        "split":        0.12,   # point-on-segment for member splitting [m]
        "brace_cross":  0.18,   # brace/brace crossing detection [m]
        "min_seg":      0.20,   # minimum element length after split [m]
        "level_snap":   0.45,   # endpoint Z → level [m]
        "grid_cluster": 0.45,   # XY grid clustering [m]
        "xy_snap":      0.45,   # beam/column endpoint XY snap [m]
        "brace_joint":  1.20,   # brace endpoint → joint search radius [m]
        "brace_line":   0.45,   # perpendicular tol along brace axis [m]
    },
    "levels": {
        "manual": [],           # explicit override; empty = meta/auto
    },
}


def load_config(config_path):
    if config_path and os.path.exists(config_path):
        with open(config_path) as f:
            user_cfg = json.load(f)
        cfg = json.loads(json.dumps(DEFAULT_CONFIG))  # deep copy
        for section in ("steps", "tolerances", "levels"):
            cfg[section].update(user_cfg.get(section, {}))
        print(f"[topology] Config loaded: {config_path}")
        return cfg

    # first run — write defaults so the case has an editable config
    if config_path:
        os.makedirs(os.path.dirname(config_path), exist_ok=True)
        with open(config_path, "w") as f:
            json.dump(DEFAULT_CONFIG, f, indent=2)
        print(f"[topology] Default config written: {config_path}")
    return json.loads(json.dumps(DEFAULT_CONFIG))


# --------------------------------------------------
# MAIN ENTRY POINT
# --------------------------------------------------

def build_topology(geometry_data, cfg, meta_path=None):
    steps = cfg["steps"]

    # -- 1. structural axis repair --
    if steps.get("repair_axes", True):
        print("[topology] Structural axis repair started")
        levels = resolve_levels(geometry_data, cfg, meta_path)

        geometry_data = snap_all_endpoints_to_levels(geometry_data, levels, cfg)
        x_grid, y_grid = build_xy_grid(geometry_data, cfg)

        if x_grid and y_grid:
            geometry_data = snap_beam_column_endpoints(
                geometry_data, x_grid, y_grid, levels, cfg)
            joints = make_joint_candidates(x_grid, y_grid, levels)
            geometry_data = repair_brace_endpoints(geometry_data, joints, cfg)
        else:
            print("[topology] WARNING: XY grid could not be reconstructed. "
                  "Skipping endpoint repair.")
        print("[topology] Structural axis repair completed")
    else:
        print("[topology] Step skipped: repair_axes")

    # -- 2. initial topology --
    topology = build_initial_topology(geometry_data, cfg)

    # -- 3. member splits --
    if steps.get("member_splits", True):
        geometry_data, topology = refine_primary_member_splits(
            geometry_data, topology, cfg)
    else:
        print("[topology] Step skipped: member_splits")

    # -- 4. brace crossings (optional) --
    if steps.get("brace_crosses", False):
        geometry_data, topology = refine_brace_crosses(
            geometry_data, topology, cfg)
    else:
        print("[topology] Step skipped: brace_crosses "
              "(continuous X-braces — no crossing node)")

    # -- 5. cleanup + sync --
    if steps.get("cleanup", True):
        geometry_data, topology = remove_degenerate_elements(
            geometry_data, topology, cfg)
    geometry_data = sync_geometry_from_topology(geometry_data, topology)

    return topology, geometry_data


# --------------------------------------------------
# EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    from aoir import paths
    geometry_path = os.path.join(paths.AO_IR_DIR, "geometry.json")
    topology_path = os.path.join(paths.AO_IR_DIR, "topology.json")
    geometry_out  = os.path.join(paths.AO_IR_DIR, "geometry.json")
    meta_path     = os.path.join(paths.AO_IR_DIR, "model_meta.json")
    config_path   = paths.TOPOLOGY_CONFIG

    cfg = load_config(config_path)

    with open(geometry_path, "r") as f:
        geometry_data = json.load(f)

    topology, geometry_data = build_topology(geometry_data, cfg, meta_path)

    os.makedirs(os.path.dirname(topology_path), exist_ok=True)
    with open(topology_path, "w") as f:
        json.dump(topology, f, indent=2)
    with open(geometry_out, "w") as f:
        json.dump(geometry_data, f, indent=2)

    print(f"Nodes:    {len(topology['nodes'])}")
    print(f"Elements: {len(topology['elements'])}")
    print(f"Saved topology → {topology_path}")
    print(f"Saved geometry → {geometry_out}")
