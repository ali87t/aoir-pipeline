"""
fea_basic.py — BIM-FEA Pipeline Stage 3

Inputs  : <case>/data/ao_ir_refined/{geometry,topology,attributes}.json
          <case>/data/boundary_conditions/connections.json
          <case>/config/loads.json
Outputs : <case>/data/fea/fea_basic.json   (canonical model — single source of truth)

Solver exports (SAP2000 .s2k, MIDAS .mgt) are built from the OpenSees model
by aoir.export (python -m aoir --case <name> export).

This module is an ORCHESTRATOR ONLY. It calls the stages in order and assembles
the canonical JSON. Every piece of structural logic lives in fea_helpers:

  fea_helpers.defaults     EIL fallback config + load_eil()
  fea_helpers.sections     material + section resolution
  fea_helpers.elements     Stage 1 — frame element table
  fea_helpers.constraints  Stage 2 — supports + rigid diaphragms
  fea_helpers.mass         Stages 3b/4/5 — floor mass, gravity loads, nodal mass
                           (the single owner of everything mass-related)
  fea_helpers.audit        Stage 6 — audit block + console summary

Design rules
------------
  * The AO-IR JSON is the single source of truth. Exports are derived and are
    never read back.
  * Core modules do not change per structure; only the case config files vary.
  * Nothing outside fea_helpers.mass may write nodal_mass.
"""

import json
import os

from aoir import paths
from aoir.fea.fea_helpers.defaults import load_eil
from aoir.fea.fea_helpers import mass
from aoir.fea.fea_helpers.elements import _build_elements
from aoir.fea.fea_helpers.constraints import _build_constraints
from aoir.fea.fea_helpers.audit import _build_audit, _print_summary

AOIR_DIR = paths.REFINED_DIR
OUT_DIR = paths.FEA_DIR

os.makedirs(OUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Orchestrator
# ─────────────────────────────────────────────────────────────────────────────
def build_fea_model(G: list, T: dict, A: dict,
                    connections: dict = None,
                    loads_cfg:   dict = None) -> tuple:
    """
    Compile IFC data into solver-agnostic FEA model.

    Parameters
    ----------
    G : list  — geometry.json contents
    T : dict  — topology.json contents
    A : dict  — attributes.json contents

    Returns
    -------
    model     : dict  — JSON-serialisable canonical model (fea_basic.json)
    internals : dict  — richer Python objects for exporters (section props, "all" lists)
    """
    geo_map   = {g_["element_id"]: g_ for g_ in G}
    attr_map  = {e["element_id"]: e   for e in A["elements"]}
    angle_map = {e["element_id"]: e.get("section", {}).get("local_axis_angle", 0.0)
                 for e in A["elements"]}

    # Stage 1: raw node table from topology
    raw_nodes = {n["node_id"]: n["coord"] for n in T["nodes"]}

    # Stage 2: frame elements — section resolution + typing
    fea_elements = _build_elements(T["elements"], geo_map, attr_map,
                                   angle_map, raw_nodes, connections, loads_cfg)

    # Filter: keep only nodes referenced by at least one frame element
    used_ids = {fe["node_i"] for fe in fea_elements} | {fe["node_j"] for fe in fea_elements}
    nodes    = {nid: c for nid, c in raw_nodes.items() if nid in used_ids}
    orphans_removed = len(raw_nodes) - len(nodes)
    if orphans_removed:
        print(f"[fea_basic] removed {orphans_removed} orphan node(s)")

    # Stage 3: structural constraints
    supports, diaphragms = _build_constraints(T["elements"], geo_map,
                                              nodes, fea_elements, connections,
                                              loads_cfg)

    # Stage 3b: floor mass distribution → synthetic masters at mass centre
    # (computes M, CM/eccentricity, Izz per floor from deck + wall_lines +
    #  point_masses + legacy wall_kg + lumped beam self-weight). Mutates
    # `diaphragms` (master → synthetic node at CM; old frame master demoted).
    floor_mass_nodes, synthetic_masters = mass.build_floor_mass_distribution(
        nodes, fea_elements, diaphragms, loads_cfg)

    # register synthetic master nodes in the node table (rigid mode only —
    # in flexible mode the keys are existing floor nodes and already present)
    for nid, mm in floor_mass_nodes.items():
        nodes.setdefault(nid, mm["coord"])

    # Stage 4: gravity loads (structural self-weight of cols/braces to endpoints;
    #          floor/deck/wall mass now handled by Stage 3b, so _build_loads no
    #          longer double-adds it — see guard inside).
    loads = mass.build_loads(nodes, fea_elements, G, diaphragms, loads_cfg,
                         skip_floor_mass=True)

    # Stage 5: nodal mass from gravity loads (cols/braces + live), then overlay
    # the synthetic-master floor masses (mx,my,mz,mrz).
    nodal_mass = mass.build_nodal_mass(loads, loads_cfg)
    for nid, mm in floor_mass_nodes.items():
        cur = nodal_mass.get(nid)
        if cur is None:
            nodal_mass[nid] = {"mx": mm["mx"], "my": mm["my"],
                               "mz": mm["mz"], "mrz": mm["mrz"]}
        else:
            # flexible mode: the node may already carry column/brace
            # self-weight, so floor mass ADDS rather than replaces
            for k in ("mx", "my", "mz", "mrz"):
                cur[k] = cur.get(k, 0.0) + mm[k]

    # Stage 5a (NOT invoked): mass.distribute_floor_vertical_mass() would place
    # the deck mass on the diaphragm slaves as mz. It is left out deliberately —
    # the model has deck MASS but no deck STIFFNESS (bare beam grid, no slab
    # plate or composite action), so those vertical floor modes come out
    # artificially soft and would reorder the eigenvalue list. Enable it only
    # together with real floor stiffness.

    # Stage 5b: suppress spurious local modes from off-diaphragm nodes.
    nodal_mass = mass.suppress_offdiaphragm_mass(
        nodal_mass, nodes, diaphragms,
        synthetic_ids=set(floor_mass_nodes.keys()),
        support_ids={s["node_id"] for s in supports})

    # Stage 6: audit + diagnostics
    audit = _build_audit(nodes, fea_elements, supports, diaphragms, nodal_mass)
    _print_summary(audit)

    # ── canonical JSON model ──────────────────────────────────────────────────
    model = {
        "meta": {
            "version": "1.2",
            "units":   {"length": "m", "force": "N", "mass": "kg"},
        },
        "nodes": [
            {"node_id": nid, "coord": coord}
            for nid, coord in nodes.items()
        ],
        "elements": [
            {
                # identity
                "id":             fe["id"],
                "itype":          fe["itype"],
                "element_type":   fe["element_type"],   # "frame" | "truss"
                "node_i":         fe["node_i"],
                "node_j":         fe["node_j"],
                "length":         fe["length"],
                "angle":          fe["angle"],
                # end releases: 1=released, 0=fixed  [UX,UY,UZ,RX,RY,RZ]
                # beam_candidate → pinned both ends (RY,RZ released)
                # column/brace   → no releases
                "releases":       fe.get("releases", {"i": [0]*6, "j": [0]*6}),
                # material
                "E":              fe["section"]["mat_props"]["E"],
                "rho":            fe["section"]["mat_props"]["rho"],
                "material":       fe["section"]["mat_props"]["db_name"],
                # section — full props for any consumer
                "section":        fe["section"]["name"],
                "section_source": fe["section"]["source"],
                "Area":           fe["section"]["Area"],
                "I33":            fe["section"]["I33"],
                "I22":            fe["section"]["I22"],
                "J":              fe["section"]["J"],
                "AS2":            fe["section"]["AS2"],
                "AS3":            fe["section"]["AS3"],
                "S33":            fe["section"]["S33"],
                "S22":            fe["section"]["S22"],
                "Z33":            fe["section"]["Z33"],
                "Z22":            fe["section"]["Z22"],
                "R33":            fe["section"]["R33"],
                "R22":            fe["section"]["R22"],
                "t3":             fe["section"]["t3"],
                "t2":             fe["section"]["t2"],
                # per-section partial fixity (beam/brace_connection i_factor);
                # absent → ops_builder uses the model-wide release_i_factor
                **({"release_i_factor": fe["release_i_factor"]}
                   if fe.get("release_i_factor") is not None else {}),
                # per-section end-release model (absent -> model-wide setting)
                **{k: fe[k] for k in ("release_model", "fixity", "k_rot")
                   if fe.get(k) is not None},
            }
            for fe in fea_elements
        ],
        "areas": [],   # slab areas disabled — mass-only approach
        "supports": supports,
        "diaphragms": [
            {
                "name":         d["name"],
                "level":        d["level"],
                "label":        d.get("label"),
                "mode":         d.get("mode", "rigid"),      # rigid | flexible
                "mode_source":  d.get("mode_source"),
                "master":       d["master"],
                "slaves":       d["slaves"],
                "coupled_dofs": d["coupled_dofs"],   # [1,2,6] = UX,UY,RZ
                # synthetic mass-centre master (eccentricity model)
                "synthetic":    d.get("synthetic", False),
                "frame_master": d.get("frame_master"),
                "cm":           d.get("cm"),
                "ecc":          d.get("ecc"),
                "M":            d.get("M"),
                "Izz":          d.get("Izz"),
            }
            for d in diaphragms
        ],
        "loads": {
            lc: [
                {"node_id": nid, "Fz": -round(W, 2)}
                for nid, W in sorted(case.items())
            ]
            for lc, case in loads.items()
            if case   # skip empty load cases (e.g. LIVE when no live loads defined)
        },
        "nodal_mass": {
            # string keys so JSON roundtrip is safe
            # schema: {mx, my, mz, mrz}  (mrz = rotational inertia about Z, kg·m²)
            str(nid): {"mx": m["mx"], "my": m["my"], "mz": m["mz"],
                       "mrz": m.get("mrz", 0.0)}
            for nid, m in sorted(nodal_mass.items())
        },
        "audit": audit,
        # authored idealisation, copied verbatim so every result file states
        # the assumptions it was computed with (reproducibility)
        "idealisation": {
            "diaphragms": {str(d["level"]): d.get("mode", "rigid")
                           for d in diaphragms},
            "beam_connection":  (loads_cfg or {}).get("beam_connection"),
            "brace_connection": (loads_cfg or {}).get("brace_connection"),
            "brace_eff_area":   (loads_cfg or {}).get("brace_eff_area"),
            "support_springs":  (loads_cfg or {}).get("support_springs"),
        },
    }
    # model-wide end-release model (loads.json "end_release"). Written only when
    # authored, so a case without it keeps the published reduced_I behaviour and
    # a byte-identical fea_basic.json.
    # Same for the automatic-constraint rules (loads.json "auto_constraints").
    if (loads_cfg or {}).get("free_end_candidates"):
        model["idealisation"]["free_end_candidates"] = loads_cfg["free_end_candidates"]
    for _key in ("end_release", "auto_constraints"):
        if (loads_cfg or {}).get(_key):
            _v = {k: v for k, v in loads_cfg[_key].items() if not str(k).startswith("_")}
            model.setdefault("analysis", {})[_key] = _v
            model["idealisation"][_key] = _v

    # ── internals for exporters (need full section objects + "all" lists) ─────
    internals = {
        "nodes":        nodes,
        "fea_elements": fea_elements,
        "fea_areas":    [],
        "supports":     supports,
        "diaphragms":   diaphragms,   # includes "all" key for SAP2000 diaphragm table
    }

    return model, internals


# ─────────────────────────────────────────────────────────────────────────────
def main():
    with open(os.path.join(AOIR_DIR, "geometry.json"))   as f: G = json.load(f)
    with open(os.path.join(AOIR_DIR, "topology.json"))   as f: T = json.load(f)
    with open(os.path.join(AOIR_DIR, "attributes.json")) as f: A = json.load(f)

    connections, loads_cfg = load_eil(paths.BC_DIR, paths.LOADS_FILE)
    model, internals = build_fea_model(G, T, A, connections, loads_cfg)

    # ── save canonical JSON ───────────────────────────────────────────────────
    out_json = os.path.join(OUT_DIR, "fea_basic.json")
    with open(out_json, "w") as f:
        json.dump(model, f, indent=2)
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    main()
