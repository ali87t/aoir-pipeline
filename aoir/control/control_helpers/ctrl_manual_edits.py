"""
ctrl_manual_edits.py — Control Helper 10 (runs LAST)            [P0 rewrite]

Applies engineer-authored edits (manual_edits.json, the EIL) to the refined
model on EVERY control run. Control rebuilds from scratch, so this file is the
only place manual intent lives — nothing may patch ao_ir_refined afterwards.

What changed in P0
------------------
* Resolver fallback chain. Elements resolve  uid -> global_id -> geometry.
    - uid        : exact. A uid whose element no longer exists is a DEAD op
                   (its add was deleted) — reported, never guessed.
    - global_id  : if missing/unstable (split ids "<GUID>_s<eid>" change every
                   run) it falls back to the parent GUID, then to coordinates.
    - coords     : endpoint pair, either orientation, per-op "tol" allowed.
                   Ambiguous hits are narrowed by role/section, then by a clear
                   distance margin; still ambiguous -> skipped, reported.
* Moved/welded nodes remember their old positions (aliases). An op recorded on
  the geometry before a move or weld still finds its node.
* New op `move_nodes` (replaces align_columns.py):
      {"from": [x,y,z], "to": [x,y,z], "tol": 0.20, "note": "..."}
  Idempotent: if nothing is at `from` but a node is already at `to`, it is OK.
  A node moved onto another node is welded to it (no coincident duplicates).
* `remove_elements` entries may carry "all": true (remove every match) and
  "tol" (replaces force_remove.py).
* Support conflicts (two entries on one node) are reported; last entry wins,
  exactly as boundary_conditions applied them before.
* manual_supports.json is ALWAYS rewritten (an empty list clears stale ones).
* Every op gets a status in manual_edits_report.json next to the EIL; the log
  prints a summary plus every skipped op. Nothing is dropped silently.

Order of application
--------------------
  1 weld (merge_nodes)      2 move_nodes pass 1     3 add_nodes
  4 add_elements            5 move_nodes pass 2 (targets created by adds)
  6 remove_elements         7 remove_sections       8 set_orientation
  9 remove_nodes           10 supports -> manual_supports.json
 11 purge free nodes, sync geometry

Reference forms (never node_id / synthetic element_id — they are regenerated):
  node    : {"coord": [x,y,z]} | {"tag": "name"}
  element : {"uid": ...} | {"global_id": ...} | {"i": {"coord"}, "j": {"coord"}}
            (+ optional "role", "section", "tol", "all")

Returns: G, T, A, report
"""

import json
import os
import re

from .shared import dist3D, rebuild_connectivity, sync_geometry


# synthetic ID ranges — kept far from IFC ids and split-element counters
MANUAL_ELEM_ID_BASE = 900000
COINCIDENT_TOL = 1e-3
_SPLIT_GID = re.compile(r"^(.{22})_s\d+$")      # IFC GUID is 22 chars


# ─────────────────────────────────────────────────────────────────────────────
# Context: live maps + node aliases
# ─────────────────────────────────────────────────────────────────────────────
class _Ctx:
    def __init__(self, G, T, A, coord_tol):
        self.G, self.T, self.A = G, T, A
        self.tol = coord_tol
        self.alias = {}          # node_id -> [old coords]
        self.tags = {}

    # nodes ------------------------------------------------------------------
    def nodes(self):
        return {n["node_id"]: n for n in self.T["nodes"]}

    def positions(self, nid, node=None):
        node = node or self.nodes().get(nid)
        out = [node["coord"]] if node else []
        return out + self.alias.get(nid, [])

    def node_dist(self, node, target):
        return min(dist3D(p, target) for p in self.positions(node["node_id"], node))

    def nearest_node(self, target, tol=None):
        tol = self.tol if tol is None else tol
        best, bd = None, 1e18
        for n in self.T["nodes"]:
            d = self.node_dist(n, target)
            if d < bd:
                best, bd = n, d
        if best is not None and bd <= tol:
            return best["node_id"], bd
        return None, bd

    def add_alias(self, nid, coord):
        lst = self.alias.setdefault(nid, [])
        c = [float(v) for v in coord]
        if all(dist3D(c, p) > COINCIDENT_TOL for p in lst):
            lst.append(c)

    # elements ---------------------------------------------------------------
    def attr_map(self):
        return {a.get("element_id"): a for a in self.A.get("elements", [])}

    def geom_map(self):
        return {g.get("element_id"): g for g in self.G}

    def original_ids(self):
        """Element ids that come from the IFC (not added by an edit)."""
        man = {e["element_id"] for e in self.T.get("elements", []) if e.get("_manual")}
        man |= {a["element_id"] for a in self.A.get("elements", [])
                if a.get("_manual") or str(a.get("global_id") or "").startswith("MANUAL_")}
        return {e["element_id"] for e in self.T.get("elements", [])} - man

    def connected_node_ids(self):
        used = set()
        for e in self.T.get("elements", []):
            used.add(e.get("node_i")); used.add(e.get("node_j"))
        return used

    def drop_elements(self, eids):
        eids = set(eids)
        if not eids:
            return
        self.G[:] = [g for g in self.G if g["element_id"] not in eids]
        self.T["elements"] = [e for e in self.T["elements"]
                              if e["element_id"] not in eids]
        self.A["elements"] = [a for a in self.A["elements"]
                              if a["element_id"] not in eids]
        rebuild_connectivity(self.T)


# ─────────────────────────────────────────────────────────────────────────────
# Reference resolution
# ─────────────────────────────────────────────────────────────────────────────
def _resolve_node_ref(ref, ctx, tol=None):
    """Returns (node_id, description) or (None, reason)."""
    if not isinstance(ref, dict):
        return None, f"bad reference {ref!r}"
    if "tag" in ref:
        tag = ref["tag"]
        if tag in ctx.tags:
            return ctx.tags[tag], f"tag '{tag}' → node {ctx.tags[tag]}"
        if "coord" not in ref:
            return None, f"tag '{tag}' not defined in add_nodes"
    if "coord" in ref:
        tol = ref.get("tol", tol)
        nid, d = ctx.nearest_node(ref["coord"], tol)
        if nid is not None:
            return nid, f"coord → node {nid} (d={d:.3f} m)"
        return None, f"coord {ref['coord']} → nearest node is {d:.3f} m away (> tol)"
    return None, f"reference has no 'tag' or 'coord': {ref!r}"


def _pair_hits(ctx, ci, cj, tol, pool=None):
    """[(score, eid)] for elements whose endpoints match ci/cj (any orientation),
    using current node positions AND remembered old positions."""
    nodes = ctx.nodes()
    hits = []
    for e in ctx.T.get("elements", []):
        if pool is not None and e["element_id"] not in pool:
            continue
        a, b = nodes.get(e.get("node_i")), nodes.get(e.get("node_j"))
        if a is None or b is None:
            continue
        ai, aj = ctx.node_dist(a, ci), ctx.node_dist(a, cj)
        bi, bj = ctx.node_dist(b, ci), ctx.node_dist(b, cj)
        fwd = ai + bj if (ai <= tol and bj <= tol) else None
        rev = aj + bi if (aj <= tol and bi <= tol) else None
        cands = [s for s in (fwd, rev) if s is not None]
        if cands:
            hits.append((min(cands), e["element_id"]))
    hits.sort()
    return hits


def _narrow(ctx, hits, ref, tol):
    """Pick one of several coord hits: role/section filter, then clear margin."""
    if len(hits) > 1 and ("role" in ref or "section" in ref):
        am, gm = ctx.attr_map(), ctx.geom_map()

        def keep(eid):
            a_, g_ = am.get(eid, {}) or {}, gm.get(eid, {}) or {}
            if "role" in ref:
                role = (g_.get("role") or a_.get("role") or "").lower()
                if role != str(ref["role"]).lower():
                    return False
            if "section" in ref:
                sec = str((a_.get("section") or {}).get("reference") or "")
                nam = str(a_.get("name") or g_.get("name") or "")
                if str(ref["section"]) not in sec and str(ref["section"]) not in nam:
                    return False
            return True
        narrowed = [h for h in hits if keep(h[1])]
        if narrowed:
            hits = narrowed
    if len(hits) == 1:
        return hits[0][1], ""
    if len(hits) > 1 and hits[1][0] - hits[0][0] >= 0.5 * tol:
        return hits[0][1], f" (nearest of {len(hits)})"
    return None, f"ambiguous, {len(hits)} elements {[h[1] for h in hits]}"


def _by_coords(ctx, ref, tol, pool=None):
    ci = (ref.get("i") or {}).get("coord")
    cj = (ref.get("j") or {}).get("coord")
    if not ci or not cj:
        return None, "no i/j coords"
    hits = _pair_hits(ctx, ci, cj, tol, pool)
    if not hits:
        return None, f"no element within {tol} m of {ci} / {cj}"
    if ref.get("all"):
        return [h[1] for h in hits], f"{len(hits)} match(es)"
    eid, why = _narrow(ctx, hits, ref, tol)
    return eid, why


def _resolve_element_ref(ref, ctx, tol=None):
    """Returns (element_id | [ids] | None, how_or_reason, resolved_via)."""
    tol = float(ref.get("tol", ctx.tol if tol is None else tol))
    # coordinates never land on a manual element unless the op says so:
    # manual elements are addressed by uid, and "remove IFC element + add a
    # replacement in the same place" must not delete the replacement.
    base_pool = None if ref.get("include_manual") else ctx.original_ids()
    has_coords = bool((ref.get("i") or {}).get("coord") and
                      (ref.get("j") or {}).get("coord"))

    # 1. uid — exact, never guessed
    if ref.get("uid"):
        uid = ref["uid"]
        for a in ctx.A.get("elements", []):
            if a.get("manual_uid") == uid:
                return a["element_id"], f"uid {uid} → element {a['element_id']}", "uid"
        for g in ctx.G:
            if g.get("manual_uid") == uid:
                return g["element_id"], f"uid {uid} → element {g['element_id']}", "uid"
        return None, f"dead uid {uid} (its manual element is no longer added)", "uid"

    # 2. global_id — unique, else parent GUID, else coordinates
    if ref.get("global_id"):
        gid = str(ref["global_id"])
        am = ctx.A.get("elements", [])
        exact = {a["element_id"] for a in am if a.get("global_id") == gid}
        if len(exact) == 1:
            eid = next(iter(exact))
            return eid, f"global_id → element {eid}", "global_id"
        if len(exact) > 1 and has_coords:
            eid, why = _by_coords(ctx, ref, tol, pool=exact)
            if eid is not None:
                return eid, f"global_id ({len(exact)} segments) + coords → {eid}{why}", "global_id+coords"
        m = _SPLIT_GID.match(gid)
        parent = m.group(1) if m else gid
        family = {a["element_id"] for a in am
                  if str(a.get("global_id") or "") == parent
                  or str(a.get("global_id") or "").startswith(parent + "_s")}
        if family and family != exact:
            if has_coords:
                eid, why = _by_coords(ctx, ref, tol, pool=family)
                if eid is not None:
                    return eid, f"parent GUID + coords → {eid}{why}", "parent_gid+coords"
            elif len(family) == 1:
                eid = next(iter(family))
                return eid, f"parent GUID → element {eid}", "parent_gid"
        if has_coords:
            eid, why = _by_coords(ctx, ref, tol, pool=base_pool)
            if eid is not None:
                return eid, f"global_id not found → coords → {eid}{why}", "coords_fallback"
            return None, f"global_id {gid} not found; coords: {why}", "global_id"
        return None, f"global_id {gid} not found (no coords to fall back on)", "global_id"

    # 3. coordinates only
    if has_coords:
        eid, why = _by_coords(ctx, ref, tol, pool=base_pool)
        if eid is not None:
            return eid, f"coords → {eid}{why}", "coords"
        if base_pool is not None:
            # old coord-only entries (pre-uid) may target manual elements
            eid, why2 = _by_coords(ctx, ref, tol)
            if eid is not None:
                return eid, f"coords → manual element {eid}{why2}", "coords_manual"
        return None, f"coords: {why}", "coords"

    return None, f"entry needs uid, global_id or i/j coords: {ref!r}", "none"


# ─────────────────────────────────────────────────────────────────────────────
# Record builders — match build_geometry / build_attributes schemas
# ─────────────────────────────────────────────────────────────────────────────
def _make_geometry_record(eid, role, start, end):
    v = [end[k] - start[k] for k in range(3)]
    L = (v[0] ** 2 + v[1] ** 2 + v[2] ** 2) ** 0.5
    d = [x / L for x in v] if L > 1e-9 else [1.0, 0.0, 0.0]

    ref = [1.0, 0.0, 0.0] if abs(d[2]) > 0.9 else [0.0, 0.0, 1.0]
    ey = [ref[1] * d[2] - ref[2] * d[1],
          ref[2] * d[0] - ref[0] * d[2],
          ref[0] * d[1] - ref[1] * d[0]]
    ny = (ey[0] ** 2 + ey[1] ** 2 + ey[2] ** 2) ** 0.5
    ey = [x / ny for x in ey] if ny > 1e-9 else [0.0, 1.0, 0.0]
    ez = [d[1] * ey[2] - d[2] * ey[1],
          d[2] * ey[0] - d[0] * ey[2],
          d[0] * ey[1] - d[1] * ey[0]]

    return {
        "element_id":    eid,
        "global_id":     f"MANUAL_{eid}",
        "name":          None,
        "ifc_class":     "IfcBeam" if role == "beam" else "IfcMember",
        "role":          role,
        "inferred_type": f"{role}_candidate",
        "geometry_type": "linear",
        "geometry": {
            "start":     [round(x, 4) for x in start],
            "end":       [round(x, 4) for x in end],
            "length":    round(L, 4),
            "direction": [round(x, 6) for x in d],
            "source":    "manual_edit",
            "local_axes": {
                "ex": [round(x, 6) for x in d],
                "ey": [round(x, 6) for x in ey],
                "ez": [round(x, 6) for x in ez],
            },
        },
        "_manual": True,
    }


def _make_attribute_record(eid, role, spec, direction):
    section  = spec.get("section")
    material = spec.get("material", "Acciaio strutturale - S235")
    return {
        "element_id":      eid,
        "global_id":       f"MANUAL_{eid}",
        "name":            spec.get("note") or f"manual_{role}_{eid}",
        "ifc_class":       "IfcBeam" if role == "beam" else "IfcMember",
        "predefined_type": None,
        "role":            role,
        "placement": {"origin": None, "x_axis": None, "y_axis": None, "z_axis": None},
        "section": {
            "reference":        section,
            "profile_type":     None,
            "profile_params":   {},
            "width":            None,
            "depth":            None,
            "elem_direction":   [round(x, 6) for x in direction],
            "local_axis_angle": float(spec.get("local_axis_angle", 0.0)),
            "roll_ifc":         None,
        },
        "material": {
            "name":        material,
            "source_type": "manual_edit",
            "details":     {},
            "properties":  spec.get("material_properties"),
            "hint":        spec.get("material_hint", "STEEL"),
        },
        "storey": None,
        "structural": {"load_bearing": True, "is_external": None,
                       "slope": None, "roll": None},
        "property_sets": {},
        "_manual": True,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node operations: weld / move
# ─────────────────────────────────────────────────────────────────────────────
def _weld(ctx, ids, mode="average"):
    """Merge node ids into min(ids). Returns (keep, absorbed, collapsed_eids)."""
    nb = ctx.nodes()
    ids = [i for i in dict.fromkeys(ids) if i in nb]
    keep = min(ids)
    old = {i: list(nb[i]["coord"]) for i in ids}
    if mode == "average":
        nb[keep]["coord"] = [round(sum(old[i][k] for i in ids) / len(ids), 6)
                             for k in range(3)]
    for i in ids:                                   # every old spot → keep
        if dist3D(old[i], nb[keep]["coord"]) > COINCIDENT_TOL:
            ctx.add_alias(keep, old[i])
        if i != keep:
            for p in ctx.alias.pop(i, []):
                ctx.add_alias(keep, p)
    remap = {i: keep for i in ids if i != keep}
    for e in ctx.T["elements"]:
        if e.get("node_i") in remap:
            e["node_i"] = remap[e["node_i"]]
        if e.get("node_j") in remap:
            e["node_j"] = remap[e["node_j"]]
    dead = {e["element_id"] for e in ctx.T["elements"]
            if e.get("node_i") == e.get("node_j")}
    ctx.T["nodes"] = [n for n in ctx.T["nodes"] if n["node_id"] not in remap]
    ctx.drop_elements(dead)
    rebuild_connectivity(ctx.T)
    return keep, sorted(remap), sorted(dead)


def _try_move(ctx, spec):
    """Returns (status, msg): status in ok | done | defer | skip."""
    src, dst = spec.get("from"), spec.get("to")
    if not (isinstance(src, list) and isinstance(dst, list)
            and len(src) == 3 and len(dst) == 3):
        return "skip", f"move_nodes needs from/to [x,y,z]: {spec!r}"
    tol = float(spec.get("tol", ctx.tol))
    dst = [float(v) for v in dst]
    hits = [n for n in ctx.T["nodes"] if dist3D(n["coord"], src) <= tol]
    if len(hits) > 1:                       # prefer nodes that carry elements
        used = ctx.connected_node_ids()
        hits = [n for n in hits if n["node_id"] in used] or hits
    if len(hits) > 1:                       # then a clearly nearest one
        hits.sort(key=lambda n: dist3D(n["coord"], src))
        if dist3D(hits[1]["coord"], src) - dist3D(hits[0]["coord"], src) >= 0.5 * tol:
            hits = hits[:1]
    if len(hits) > 1:
        return "skip", f"from {src}: {len(hits)} nodes within {tol} m (ambiguous)"
    if not hits:
        at = [n for n in ctx.T["nodes"] if dist3D(n["coord"], dst) <= COINCIDENT_TOL]
        if at:
            return "done", f"already at target → node {at[0]['node_id']}"
        return "defer", f"no node within {tol} m of {src}"
    n = hits[0]
    old = list(n["coord"])
    if dist3D(old, dst) > COINCIDENT_TOL:
        ctx.add_alias(n["node_id"], old)
    n["coord"] = dst
    for k, key in enumerate(("x", "y", "z")):
        if key in n:
            n[key] = dst[k]
    msg = f"node {n['node_id']} {[round(v, 3) for v in old]} → {dst}"
    others = [m["node_id"] for m in ctx.T["nodes"]
              if m["node_id"] != n["node_id"]
              and dist3D(m["coord"], dst) <= COINCIDENT_TOL]
    if others:
        keep, absorbed, dead = _weld(ctx, [n["node_id"]] + others, mode="keep")
        msg += f"; coincident with {others} → welded into {keep}"
        if dead:
            msg += f", collapsed {len(dead)} elem"
    return "ok", msg


# ─────────────────────────────────────────────────────────────────────────────
# Main helper
# ─────────────────────────────────────────────────────────────────────────────
def ctrl_manual_edits(G, T, A, edits_path, out_dir=None, report_path=None):
    report = {
        "added_nodes": [], "added_elements": [], "removed_elements": [],
        "removed_nodes": [], "merged_nodes": [], "moved_nodes": [],
        "supports": [], "oriented_elements": [], "skipped": [], "ops": [],
    }
    ops = report["ops"]

    def log(kind, i, status, msg, spec=None, via=None):
        rec = {"op": kind, "index": i, "status": status, "msg": msg}
        if via:
            rec["via"] = via
        if spec is not None and spec.get("note"):
            rec["note"] = spec.get("note")
        ops.append(rec)
        if status == "skip":
            report["skipped"].append({kind: spec, "reason": msg})
            print(f"  [manual][SKIP] {kind}[{i}]: {msg}"
                  + (f"   ({spec.get('note')})" if spec and spec.get("note") else ""))
        elif verbose:
            print(f"  [manual] {kind}[{i}]: {msg}")

    verbose = False
    if not edits_path or not os.path.exists(edits_path):
        print(f"[10] Manual edits — no file at {edits_path} (skipped)")
        _write_supports(out_dir, [])
        return G, T, A, report

    with open(edits_path, encoding="utf-8") as f:
        edits = json.load(f)
    if not edits.get("enabled", True):
        print("[10] Manual edits — disabled in manual_edits.json")
        _write_supports(out_dir, [])
        return G, T, A, report

    verbose = bool(edits.get("verbose", False))
    coord_tol = float(edits.get("coord_tol", 0.30))
    ctx = _Ctx(G, T, A, coord_tol)
    print(f"\n[10] Manual edits — {edits_path}  (coord_tol={coord_tol} m)")

    # ── 1. weld ─────────────────────────────────────────────────────────────
    for i, spec in enumerate(edits.get("merge_nodes", [])):
        ids = []
        for c in spec.get("coords", []):
            nid, _ = _resolve_node_ref({"coord": c}, ctx)
            if nid is not None and nid not in ids:
                ids.append(nid)
        if len(ids) < 2:
            log("merge_nodes", i, "skip", f"<2 nodes resolved from {spec.get('coords')}", spec)
            continue
        keep, absorbed, dead = _weld(ctx, ids)
        report["merged_nodes"].append({"keep": keep, "absorbed": absorbed, "collapsed": dead})
        log("merge_nodes", i, "ok", f"weld {ids} → {keep} (collapsed {len(dead)} elem)", spec)

    # ── 2. move_nodes pass 1 ────────────────────────────────────────────────
    moves = edits.get("move_nodes", [])
    deferred = []
    for i, spec in enumerate(moves):
        st, msg = _try_move(ctx, spec)
        if st == "defer":
            deferred.append(i)
            continue
        if st in ("ok", "done"):
            report["moved_nodes"].append({"index": i, "msg": msg})
        log("move_nodes", i, "ok" if st != "skip" else "skip", msg, spec)

    # ── 3. add nodes ────────────────────────────────────────────────────────
    next_nid = max((n["node_id"] for n in T["nodes"]), default=0) + 1
    for i, spec in enumerate(edits.get("add_nodes", [])):
        coord, tag = spec.get("coord"), spec.get("tag")
        if not coord or len(coord) != 3:
            log("add_nodes", i, "skip", f"bad coord {coord!r}", spec)
            continue
        existing, d = ctx.nearest_node(coord)
        if existing is not None:
            if tag:
                ctx.tags[tag] = existing
            log("add_nodes", i, "ok", f"reused node {existing} (d={d:.3f})", spec)
            continue
        node = {"node_id": next_nid, "coord": [round(float(c), 6) for c in coord],
                "connected_elements": [], "_manual": True}
        T["nodes"].append(node)
        if tag:
            ctx.tags[tag] = next_nid
        report["added_nodes"].append({"node_id": next_nid, "coord": node["coord"], "tag": tag})
        log("add_nodes", i, "ok", f"new node {next_nid}", spec)
        next_nid += 1

    # ── 4. add elements ─────────────────────────────────────────────────────
    existing_ids = {e["element_id"] for e in T["elements"]
                    if isinstance(e["element_id"], int)}
    next_eid = max([x for x in existing_ids if x >= MANUAL_ELEM_ID_BASE],
                   default=MANUAL_ELEM_ID_BASE - 1) + 1
    for i, spec in enumerate(edits.get("add_elements", [])):
        ni, why_i = _resolve_node_ref(spec.get("i", {}), ctx)
        nj, why_j = _resolve_node_ref(spec.get("j", {}), ctx)
        if ni is None or nj is None:
            log("add_elements", i, "skip", why_i if ni is None else why_j, spec)
            continue
        if ni == nj:
            log("add_elements", i, "skip", f"i and j resolve to node {ni}", spec)
            continue
        coord_of = {n["node_id"]: n["coord"] for n in T["nodes"]}
        role = spec.get("role", "beam")
        eid, next_eid = next_eid, next_eid + 1
        elem = {"element_id": eid, "node_i": ni, "node_j": nj, "_manual": True}
        if spec.get("release"):
            elem["_manual_release"] = spec["release"]
        uid = spec.get("uid")
        if uid:
            elem["manual_uid"] = uid
        T["elements"].append(elem)
        g = _make_geometry_record(eid, role, coord_of[ni], coord_of[nj])
        a_rec = _make_attribute_record(eid, role, spec, g["geometry"]["direction"])
        if uid:
            g["manual_uid"] = uid
            a_rec["manual_uid"] = uid
        G.append(g)
        A["elements"].append(a_rec)
        report["added_elements"].append({"element_id": eid, "node_i": ni, "node_j": nj,
                                         "role": role, "section": spec.get("section"),
                                         "note": spec.get("note")})
        log("add_elements", i, "ok", f"element {eid} {role} {spec.get('section')} {ni}→{nj}", spec)
    rebuild_connectivity(T)

    # ── 5. move_nodes pass 2 (targets that only exist after adds) ───────────
    for i in deferred:
        spec = moves[i]
        st, msg = _try_move(ctx, spec)
        if st == "defer":
            log("move_nodes", i, "skip", msg, spec)
            continue
        if st in ("ok", "done"):
            report["moved_nodes"].append({"index": i, "msg": msg})
        log("move_nodes", i, "ok" if st != "skip" else "skip", msg, spec)

    # ── 6. remove elements ──────────────────────────────────────────────────
    remove_eids = set()
    for i, spec in enumerate(edits.get("remove_elements", [])):
        eid, why, via = _resolve_element_ref(spec, ctx)
        if eid is None:
            log("remove_elements", i, "skip", why, spec, via)
            continue
        remove_eids.update(eid if isinstance(eid, list) else [eid])
        log("remove_elements", i, "ok", why, spec, via)
    if remove_eids:
        ctx.drop_elements(remove_eids)
        report["removed_elements"] = sorted(remove_eids)

    # ── 7. remove by section reference ──────────────────────────────────────
    patterns = edits.get("remove_sections") or []
    pats = [str(p).strip().lower() for p in patterns if str(p).strip()]
    if pats:
        def _sec_match(ref):
            ref = (ref or "").strip().lower()
            return bool(ref) and any(
                ref.startswith(p[:-1]) if p.endswith("*") else ref == p for p in pats)
        drop = {a.get("element_id") for a in A.get("elements", [])
                if _sec_match(str((a.get("section") or {}).get("reference") or ""))}
        ctx.drop_elements(drop)
        report["removed_by_section"] = sorted(drop)
        log("remove_sections", 0, "ok", f"{patterns}: dropped {len(drop)} elements")

    # ── 8. orientation (absolute local_axis_angle) ──────────────────────────
    am_by_eid = ctx.attr_map()
    for i, spec in enumerate(edits.get("set_orientation", [])):
        if "angle_deg" not in spec:
            log("set_orientation", i, "skip", "no angle_deg", spec)
            continue
        eid, why, via = _resolve_element_ref(spec, ctx)
        if isinstance(eid, list):
            eid = eid[0] if len(eid) == 1 else None
        if eid is None:
            log("set_orientation", i, "skip", why, spec, via)
            continue
        a_rec = am_by_eid.get(eid)
        if a_rec is None:
            log("set_orientation", i, "skip", f"element {eid} has no attribute record", spec)
            continue
        ang = float(spec["angle_deg"])
        sec = a_rec.setdefault("section", {})
        sec["local_axis_angle"] = ang
        sec["_orientation_manual"] = True
        report["oriented_elements"].append({"element_id": eid, "angle_deg": ang})
        log("set_orientation", i, "ok", f"{why}  angle={ang:+.2f}", spec, via)

    # ── 9. remove nodes ─────────────────────────────────────────────────────
    for i, spec in enumerate(edits.get("remove_nodes", [])):
        nid, why = _resolve_node_ref(spec, ctx)
        if nid is None:
            log("remove_nodes", i, "skip", why, spec)
            continue
        used = [e["element_id"] for e in T["elements"]
                if e["node_i"] == nid or e["node_j"] == nid]
        if used:
            log("remove_nodes", i, "skip", f"node {nid} still used by {used}", spec)
            continue
        T["nodes"] = [n for n in T["nodes"] if n["node_id"] != nid]
        report["removed_nodes"].append(nid)
        log("remove_nodes", i, "ok", why, spec)

    # ── 9b. level snap: nodes a few mm/cm off a floor plane → onto the plane ─
    _level_snap(ctx, edits.get("level_snap", {}), report, log)

    # ── 10. supports → manual_supports.json (last entry per node wins) ──────
    per_node = {}
    for i, spec in enumerate(edits.get("add_supports", [])):
        nid, why = _resolve_node_ref(spec, ctx)
        if nid is None:
            log("add_supports", i, "skip", why, spec)
            continue
        stype = spec.get("type", "pinned")
        if nid in per_node and per_node[nid]["type"] != stype:
            prev = per_node[nid]
            log("add_supports", i, "ok",
                f"CONFLICT node {nid}: '{prev['type']}' (entry {prev['_i']}) "
                f"overridden by '{stype}'", spec)
        else:
            log("add_supports", i, "ok", f"{stype} — {why}", spec)
        entry = {"node_id": nid, "type": stype, "source": "manual_edit", "_i": i}
        if spec.get("dofs"):
            entry["dofs"] = [int(b) for b in spec["dofs"]]
        per_node[nid] = entry
    coord_of = {n["node_id"]: n["coord"] for n in T["nodes"]}
    supports = []
    for nid, s in per_node.items():
        s.pop("_i", None)
        s["coord"] = [round(float(v), 4) for v in coord_of[nid]]
        supports.append(s)
    _write_supports(out_dir, supports)
    report["supports"] = supports

    # ── 11. finalise ────────────────────────────────────────────────────────
    rebuild_connectivity(T)
    used = set()
    for e in T["elements"]:
        used.add(e["node_i"]); used.add(e["node_j"])
    orphans = [n["node_id"] for n in T["nodes"] if n["node_id"] not in used]
    if orphans:
        T["nodes"] = [n for n in T["nodes"] if n["node_id"] in used]
        rebuild_connectivity(T)
        report["removed_nodes"].extend(orphans)
    G = sync_geometry(G, T)

    _summarise(ops, orphans)
    if report_path:
        try:
            os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump({"coord_tol": coord_tol, "ops": ops,
                           "supports": supports}, f, indent=1)
            print(f"  [manual] report → {report_path}")
        except OSError as exc:
            print(f"  [manual][WARN] report not written: {exc}")
    return G, T, A, report


def _level_snap(ctx, cfg, report, log):
    """
    Snap nodes lying just off a floor plane onto it, so rigid diaphragms bind them.

    Levels are detected from the model itself (no case data): node z values are
    binned to 1 mm; a level is a z value carried by >= min_nodes nodes. Every
    node within `tol` of a level (and not on another level) is moved onto it.
    Old positions become aliases. Config (manual_edits.json):
        "level_snap": {"enabled": true, "tol": 0.035, "min_nodes": 20}
    """
    if not cfg.get("enabled", True):
        return
    tol = float(cfg.get("tol", 0.035))
    min_nodes = int(cfg.get("min_nodes", 20))
    bins = {}
    for n in ctx.T["nodes"]:
        k = round(float(n["coord"][2]), 3)
        bins[k] = bins.get(k, 0) + 1
    levels = sorted(z for z, c in bins.items() if c >= min_nodes)
    # merge levels closer than tol (keep the more populated one)
    merged = []
    for z in levels:
        if merged and z - merged[-1] <= tol:
            if bins[z] > bins[merged[-1]]:
                merged[-1] = z
        else:
            merged.append(z)
    moved = []
    for n in ctx.T["nodes"]:
        z = float(n["coord"][2])
        near = [L for L in merged if 0 < abs(z - L) <= tol]
        if len(near) != 1 or any(abs(z - L) < 1e-6 for L in merged):
            continue
        L = near[0]
        ctx.add_alias(n["node_id"], list(n["coord"]))
        n["coord"] = [n["coord"][0], n["coord"][1], L]
        if "z" in n:
            n["z"] = L
        moved.append((n["node_id"], round(z - L, 4), L))
    # a snapped node landing on an existing node is welded to it
    welded = 0
    for nid, _, _ in moved:
        nb = ctx.nodes()
        if nid not in nb:
            continue
        others = [m["node_id"] for m in ctx.T["nodes"] if m["node_id"] != nid
                  and dist3D(m["coord"], nb[nid]["coord"]) <= COINCIDENT_TOL]
        if others:
            _weld(ctx, [nid] + others, mode="keep")
            welded += 1
    report["level_snapped"] = moved
    by_level = {}
    for _, dz, L in moved:
        by_level.setdefault(L, []).append(dz)
    msg = (f"levels {merged}; snapped {len(moved)} node(s)" +
           "".join(f"; z={L}: {len(v)} (max |dz|={max(abs(d) for d in v):.3f} m)"
                   for L, v in by_level.items()) +
           (f"; {welded} welded onto coincident nodes" if welded else ""))
    log("level_snap", 0, "ok", msg)
    print(f"  [manual] level snap: {msg}")


def _write_supports(out_dir, supports):
    if not out_dir:
        return
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "manual_supports.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"node_supports": supports}, f, indent=2)
    print(f"  [manual] {len(supports)} supports → {path}")


_CATEGORIES = [
    ("dead uid", "dead uid (manual element no longer added)"),
    ("only manual", "coords hit only a manual element"),
    ("ambiguous", "ambiguous match"),
    ("global_id", "global_id gone, coords did not match"),
    ("no element within", "no element at those coords"),
    ("nearest node is", "no node at that coord"),
    ("no node within", "move source not found"),
    ("not defined", "tag not defined"),
    ("still used", "node still used"),
    ("resolve to node", "degenerate (i == j)"),
]


def _category(msg):
    for key, label in _CATEGORIES:
        if key in msg:
            return label
    return msg.split(":")[0][:40]


def _summarise(ops, orphans):
    table = {}
    for r in ops:
        t = table.setdefault(r["op"], {"ok": 0, "skip": 0})
        t[r["status"]] += 1
    print("  [manual] ── summary ─────────────────────────────")
    for op, t in table.items():
        flag = "   <-- check" if t["skip"] else ""
        print(f"  [manual]   {op:<16} ok={t['ok']:<5} skipped={t['skip']}{flag}")
    conflicts = sum(1 for r in ops if "CONFLICT" in r["msg"])
    if conflicts:
        print(f"  [manual]   support conflicts: {conflicts}   <-- check")
    reasons = {}
    for r in ops:
        if r["status"] == "skip":
            key = _category(r["msg"])
            reasons[(r["op"], key)] = reasons.get((r["op"], key), 0) + 1
    for (op, key), n in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  [manual]   skip {op}: {key} ×{n}")
    if orphans:
        print(f"  [manual]   purged {len(orphans)} free node(s)")
