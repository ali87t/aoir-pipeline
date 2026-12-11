"""
fea_helpers/defaults.py — EIL fallback configuration and its loader.

_DEFAULT_CONNECTIONS / _DEFAULT_LOADS are used when connections.json or
loads.json are absent, and as the source of per-key defaults elsewhere.

Defaults are structure-neutral: every case-specific value (floor masses, wall
lines, per-section brace rules) lives in <case>/config/loads.json.
"""

import json
import os


# EIL defaults — used when connections.json / loads.json are missing
# ─────────────────────────────────────────────────────────────────────────────
_DEFAULT_CONNECTIONS = {
    "diaphragm": {
        # rigid    — synthetic master at the floor mass centre + rigidDiaphragm.
        #            The deck (steel plate over grating, see the construction
        #            detail) ties the floor in plan; this is the standard
        #            idealisation and the upper bound on in-plane stiffness.
        # flexible — no plan constraint. In-plane stiffness comes only from the
        #            modelled floor beams, including their in-plane diagonals.
        #            Floor mass is spread over the real floor nodes. Lower bound.
        "mode": "rigid",
    },
    "default_rules": {
        "column_base":    "fixed",
        "beam_to_column": "pinned",
        "beam_to_beam":   "pinned",
        "brace_to_frame": "truss",
    },
    "release_dofs": {
        "moment": {"i": [0,0,0,0,0,0], "j": [0,0,0,0,0,0]},
        "pinned": {"i": [0,0,0,0,1,1], "j": [0,0,0,0,1,1]},
        "truss":  {"i": [0,0,0,1,1,1], "j": [0,0,0,1,1,1]},
    },
    "support_dofs": {
        "fixed":  [1,1,1,1,1,1],
        "pinned": [1,1,1,0,0,0],
        "roller": [0,1,1,0,0,0],
        "free":   [0,0,0,0,0,0],
    },
    "overrides": [],
}

_DEFAULT_LOADS = {
    "wall":             {"equivalent_density": 200, "thickness": 0.20},
    "slab":             {"equivalent_density": 200, "thickness": 0.20},
    # Per-level non-structural mass from the deck build-up survey. Matched to
    # detected diaphragm levels by z (±0.45 m). Overrides the uniform slab
    # default above wherever an entry matches.
    #   deck_kg_m2 — areal mass of the floor/roof package
    #   wall_kg    — total wall mass on that level (inner + external)
    # wall_lines: spatially-placed wall mass along a plan grid line, used to
    #   compute the floor mass centre (eccentricity) and rotational inertia Izz.
    #   Each entry: {"axis":"x"|"y", "value": <grid coord>, "kg": <mass>,
    #                "span":[lo,hi] optional (defaults to floor bbox extent),
    #                "note": ...}. axis="y",value=3.98 → wall runs along y=3.98
    #   (varies in x). kg is the whole wall's mass on that level.
    # point_masses: {"coord":[x,y], "kg":..., "note":...} single lumped mass.
    # wall_kg (legacy): uniform wall mass with no plan position → contributes to
    #   M but places its mass at the floor centroid (no eccentricity, plate Izz).
    #   Kept for backward compatibility; prefer wall_lines.
    # Case-specific per-level masses live in <case>/config/loads.json; the
    # built-in default has none (uniform slab default applies).
    "floor_mass": [],
    "floor_sdl_kpa":    0.0,
    "live_kpa":         2.0,
    "live_psi2":        0.3,
    "g":                9.81,
    "brace_section_override": None,
    # Brace effective-area factors (axial-stiffness reduction) keyed by section
    # name; "_default" applies to any brace section not listed. 1.0 = gross
    # section. Per-section values (e.g. single angles) belong in the case
    # loads.json and are natural PSO parameters (EA_scale).
    "brace_eff_area": {
        "_default":       1.0,
    },
    # Brace end connection per section ("moment" | "pinned" | {type, i_factor}),
    # a physical modelling input (connection photos/drawings), set per case.
    "brace_connection": {
        "_default":    "moment",
    },
}


def load_eil(bc_dir: str, loads_path: str) -> tuple:
    """
    Load connections.json (generated, bc_dir) and loads.json (authored, config).
    Falls back to built-in defaults if files are missing.
    Returns (connections_dict, loads_dict).
    """
    conn_path  = os.path.join(bc_dir, "connections.json")

    if os.path.exists(conn_path):
        with open(conn_path) as f:
            connections = json.load(f)
        print(f"[fea_basic] connections: {conn_path}")
    else:
        connections = _DEFAULT_CONNECTIONS
        print("[fea_basic] connections.json not found — using built-in defaults")

    if os.path.exists(loads_path):
        with open(loads_path) as f:
            loads_cfg = json.load(f)
        print(f"[fea_basic] loads config: {loads_path}")
    else:
        loads_cfg = _DEFAULT_LOADS
        print("[fea_basic] loads.json not found — using built-in defaults")

    return connections, loads_cfg
