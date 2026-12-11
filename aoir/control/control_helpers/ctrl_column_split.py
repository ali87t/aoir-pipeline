"""
ctrl_column_split.py — Control Helper 3b (runs BEFORE beam connectivity)
Splits each column at intermediate floor levels so that beams and braces can
connect to a real column node at every storey.

Problem addressed
-----------------
IFC columns are often modelled as a single element spanning the full height
(e.g. z=0 → z=9.82). Intermediate floors (z=3.57, 6.54) then have no column
node, so ctrl_beam_connectivity reports "no column at level" and the beams
remain unconnected → mechanism → singular stiffness matrix in modal analysis.

Solution
--------
1. Detect floor levels from beam node Z values (horizontal members lie in the
   floor planes). Ground level is excluded.
2. For each column, find floor levels strictly between its bottom and top Z.
3. Insert a new node at each such level (interpolated XY along the column axis)
   and split the single column element into consecutive segments.
4. New element IDs are derived from the original (id*100 + k) to stay unique.
5. Attributes (A) and geometry (G) entries are duplicated for each new segment
   so downstream stages (section resolution, mass) see complete data.

Returns: G, T, A, split_count
"""

from .shared import node_refs, sync_geometry, rebuild_connectivity


def _floor_levels_from_beams(G, T, gap_thr=0.8, base_tol=0.05):
    """Cluster beam node Z values into floor levels (ground excluded)."""
    beam_ids = {g["element_id"] for g in G
                if g["inferred_type"] == "beam_candidate"}
    coords = node_refs(T)

    beam_z = []
    for e in T["elements"]:
        if e["element_id"] in beam_ids:
            beam_z.append(coords[e["node_i"]][2])
            beam_z.append(coords[e["node_j"]][2])
    beam_z = sorted(beam_z)
    if not beam_z:
        return []

    clusters = []
    cluster = [beam_z[0]]
    for z in beam_z[1:]:
        if z - cluster[-1] > gap_thr:
            clusters.append(cluster)
            cluster = [z]
        else:
            cluster.append(z)
    clusters.append(cluster)

    # A genuine floor level is defined by many beam endpoints. Spurious levels
    # (e.g. a single short connector at z=1.86) contain only a handful of nodes
    # and must be rejected — otherwise a false diaphragm/column split appears.
    MIN_NODES = 6
    levels = sorted(sum(c) / len(c) for c in clusters
                    if len(c) >= MIN_NODES and sum(c) / len(c) > base_tol + 0.5)
    return levels


def ctrl_column_split(G, T, A, tol=0.05, z_snap=0.5):
    """
    Split columns at intermediate floor levels.

    z_snap: if a floor level is within z_snap of an existing column endpoint,
            no split is made there (endpoint already serves the floor).

    Returns: G, T, A, split_count
    """
    col_ids = {g["element_id"] for g in G
               if g["inferred_type"] == "column_candidate"}
    if not col_ids:
        print("[3b] Column split — no columns found")
        return G, T, A, 0

    levels = _floor_levels_from_beams(G, T)
    if not levels:
        print("[3b] Column split — no floor levels detected")
        return G, T, A, 0

    coords = {n["node_id"]: n["coord"][:] for n in T["nodes"]}
    node_by_id = {n["node_id"]: n for n in T["nodes"]}
    g_by_id = {g["element_id"]: g for g in G}
    a_by_id = {a["element_id"]: a for a in A["elements"]}

    next_node_id = max(n["node_id"] for n in T["nodes"]) + 1

    new_elements = []          # replacement element list for T
    new_G = []                 # replacement geometry entries
    new_A = []                 # replacement attribute entries
    processed_col_ids = set()
    split_count = 0

    # keep non-column elements untouched
    for e in T["elements"]:
        eid = e["element_id"]
        if eid not in col_ids:
            new_elements.append(e)
            continue

        ni, nj = e["node_i"], e["node_j"]
        pi, pj = coords[ni], coords[nj]

        # order bottom → top
        if pi[2] <= pj[2]:
            bot_id, top_id = ni, nj
            zbot, ztop = pi[2], pj[2]
        else:
            bot_id, top_id = nj, ni
            zbot, ztop = pj[2], pi[2]

        pbot, ptop = coords[bot_id], coords[top_id]

        # floor levels strictly inside this column, not near either endpoint
        cut_levels = [z for z in levels
                      if zbot + z_snap < z < ztop - z_snap]

        if not cut_levels:
            new_elements.append(e)
            continue

        # build ordered chain of node ids: bottom, [new nodes], top
        chain = [(zbot, bot_id)]
        for z in sorted(cut_levels):
            frac = (z - zbot) / (ztop - zbot)
            x = pbot[0] + frac * (ptop[0] - pbot[0])
            y = pbot[1] + frac * (ptop[1] - pbot[1])
            new_node = {"node_id": next_node_id,
                        "coord": [x, y, z],
                        "connected_elements": []}
            T["nodes"].append(new_node)
            coords[next_node_id] = [x, y, z]
            chain.append((z, next_node_id))
            next_node_id += 1
        chain.append((ztop, top_id))

        # create consecutive column segments
        base_geo = g_by_id.get(eid)
        base_attr = a_by_id.get(eid)
        for k in range(len(chain) - 1):
            seg_id = eid * 100 + k          # unique derived id
            n_a = chain[k][1]
            n_b = chain[k + 1][1]
            new_elements.append({"element_id": seg_id,
                                 "node_i": n_a,
                                 "node_j": n_b})
            # geometry entry
            if base_geo is not None:
                g_seg = json_copy(base_geo)
                g_seg["element_id"] = seg_id
                g_seg["geometry"]["start"] = coords[n_a][:]
                g_seg["geometry"]["end"]   = coords[n_b][:]
                new_G.append(g_seg)
            # attribute entry
            if base_attr is not None:
                a_seg = json_copy(base_attr)
                a_seg["element_id"] = seg_id
                new_A.append(a_seg)

        processed_col_ids.add(eid)
        split_count += 1

    # rebuild G: keep everything except the original columns we split,
    # then add the new column segments
    G = [g for g in G if g["element_id"] not in processed_col_ids] + new_G
    A["elements"] = [a for a in A["elements"]
                     if a["element_id"] not in processed_col_ids] + new_A
    T["elements"] = new_elements

    rebuild_connectivity(T)
    G = sync_geometry(G, T)

    print(f"[3b] Column split — {split_count} columns split at "
          f"levels {[round(z, 2) for z in levels]}, "
          f"{len(T['nodes'])} nodes now")
    return G, T, A, split_count


def json_copy(obj):
    """Deep copy via json round-trip (obj is plain dict/list/scalars)."""
    import json
    return json.loads(json.dumps(obj))
