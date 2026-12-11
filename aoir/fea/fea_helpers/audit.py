"""
fea_helpers/audit.py — Stage 6: model audit and console summary.

Produces the audit block embedded in fea_basic.json and prints the run summary.
Read-only with respect to the model.

Extracted verbatim from fea_basic.py.
"""

# ─────────────────────────────────────────────────────────────────────────────
# Stage 5 — Audit + diagnostics
# ─────────────────────────────────────────────────────────────────────────────
def _build_audit(nodes: dict, fea_elements: list, supports: list,
                 diaphragms: list, nodal_mass: dict) -> dict:
    """
    Produces the audit block written into fea_basic.json.
    Every consumer can read this to validate preconditions before running.

    Checks
    ------
    • diaphragm master node has non-zero mass
    • total model mass > 0
    • no diaphragms defined
    • nodes with zero mass (printed for modal debug)
    """
    # counts
    elem_counts: dict = {}
    sec_sources: dict = {}
    for fe in fea_elements:
        elem_counts[fe["itype"]] = elem_counts.get(fe["itype"], 0) + 1
        src = fe["section"]["source"]
        sec_sources[src] = sec_sources.get(src, 0) + 1

    # mass stats
    total_mass      = sum(m["mx"] for m in nodal_mass.values())
    zero_mass_nodes = [nid for nid, m in nodal_mass.items() if m["mx"] == 0.0]

    # nodes with no element connectivity at all (truly orphaned — real problem)
    element_node_ids = set()
    for fe in fea_elements:
        element_node_ids.add(fe["node_i"])
        element_node_ids.add(fe["node_j"])
    # synthetic diaphragm masters intentionally attach to no element (they carry
    # floor mass/Izz at the mass centre and are slaved via equalDOF), so they are
    # not orphans.
    synthetic_ids = {d["master"] for d in diaphragms if d.get("synthetic")}
    truly_orphaned = [nid for nid in nodes
                      if nid not in element_node_ids and nid not in synthetic_ids]

    # nodes with element connectivity but no mass (expected: secondary beam nodes
    # whose mass is lumped to floor master — NOT a problem)
    no_mass_nodes = [nid for nid in nodes
                     if nid in element_node_ids and nid not in nodal_mass]

    # diaphragm groups: {floor_z: node_count}
    diap_groups = {str(d["level"]): len(d["all"]) for d in diaphragms}

    warnings = []
    errors   = []

    for d in diaphragms:
        mn = d["master"]
        if nodal_mass.get(mn, {}).get("mx", 0.0) == 0.0:
            warnings.append(
                f"diaphragm floor z={d['level']}: master node {mn} has zero mass"
            )

    if total_mass <= 0.0:
        errors.append("total model mass is zero — modal analysis will fail")

    if not diaphragms:
        warnings.append("no diaphragms defined — check floor level detection")

    if zero_mass_nodes:
        warnings.append(
            f"{len(zero_mass_nodes)} nodes have zero mass: {zero_mass_nodes[:10]}"
            f"{'…' if len(zero_mass_nodes) > 10 else ''}"
        )

    if truly_orphaned:
        errors.append(
            f"{len(truly_orphaned)} nodes have NO element connectivity: {truly_orphaned[:10]}"
            f"{'…' if len(truly_orphaned) > 10 else ''}"
        )

    # no_mass_nodes (secondary beam nodes with mass at floor master) — info only, not a warning
    return {
        "node_count":             len(nodes),
        "element_count":          len(fea_elements),
        "element_counts_by_type": elem_counts,
        "section_sources":        sec_sources,
        "support_count":          len(supports),
        "floor_levels":           sorted({d["level"] for d in diaphragms}),
        "diaphragm_count":        len(diaphragms),
        "diaphragm_groups":       diap_groups,
        "total_mass_kg":          round(total_mass, 2),
        "zero_mass_node_count":   len(zero_mass_nodes),
        "zero_mass_nodes":        zero_mass_nodes,
        "no_mass_nodes":          no_mass_nodes,    # secondary beam nodes — mass at master
        "no_mass_node_count":     len(no_mass_nodes),
        "orphaned_nodes":         truly_orphaned,   # renamed: truly no connectivity
        "warnings":               warnings,
        "errors":                 errors,
    }


def _print_summary(audit: dict) -> None:
    a  = audit
    w  = len(a["warnings"])
    e_ = len(a["errors"])
    ok = "✓" if e_ == 0 else "✗"
    print(f"\n── fea_basic model summary {ok} ──────────────────────────────────────")
    print(f"  nodes          : {a['node_count']}")
    print(f"  elements       : {a['element_count']}   {a['element_counts_by_type']}")
    print(f"  supports       : {a['support_count']}")
    print(f"  floor levels   : {a['floor_levels']}")
    print(f"  diaphragms     : {a['diaphragm_count']}")
    for lvl_str, cnt in a["diaphragm_groups"].items():
        print(f"    z={lvl_str} m  →  {cnt} nodes")
    print(f"  total mass     : {a['total_mass_kg']:.0f} kg")
    zm = a["zero_mass_nodes"]
    if zm:
        print(f"  zero-mass nodes: {len(zm)}   {zm[:10]}{'…' if len(zm)>10 else ''}")
    nm = a.get("no_mass_nodes", [])
    if nm:
        print(f"  mass-at-master : {len(nm)}  (secondary beam nodes — mass at floor master)")
    print(f"  section sources: {a['section_sources']}")
    if w:
        print(f"\n  ⚠  {w} warning(s):")
        for msg in a["warnings"]:
            print(f"     {msg}")
    if e_:
        print(f"\n  ✗  {e_} error(s):")
        for msg in a["errors"]:
            print(f"     {msg}")
    print("─────────────────────────────────────────────────────────────────────\n")
