"""
fea_helpers/elements.py — Stage 1: the frame element table.

End connections are authored per section in loads.json:
  brace_connection {section: rule, "_default": rule}   (brace-type members)
  beam_connection  {section: rule, "_default": rule}   (beam_candidate members)
  rule = "moment" | "pinned" | any release_dofs key
         | {"type", "i_factor", "model", "fixity", "k_rot"}
         (model/fixity/k_rot: per-section end-release model, see ops_builder)
Element-level overrides in connections.json and free_ends still win.

free_ends (connections.json) are the free-end CANDIDATES detected by the BC
stage (beam ends touching no column / other beam). loads.json
"free_end_candidates" decides what they do:
  "legacy" (default, published results): each candidate end gets the
      release_dofs["free"] template — {"i": [0]*6, "j": [1]*6} by default, so
      a candidate marked 'i' gets nothing and one marked 'j' gets all six DOFs
      released at the FE j end (the BC end label is not re-mapped after the FE
      node re-ordering);
  "ignore": candidates are information only — a candidate end on a support is
      governed by that support, a dangling end needs no release.

Resolves a section for every topology element, classifies it as frame or truss,
and orders node pairs consistently (vertical members i at the lower end).

Extracted verbatim from fea_basic.py.
"""

import math

from .defaults import _DEFAULT_CONNECTIONS, _DEFAULT_LOADS
from .sections import (
    FEA_FRAME_TYPES, TRUSS_ITYPES, VERT_ITYPES, resolve_section,
)


def vec3(a, b):
    return math.sqrt(sum((x-y)**2 for x, y in zip(a, b)))


def _conn_lookup(table, secname, fallback):
    """
    Per-section connection rule → (connection_type, i_factor | None, source).

    table maps section name → rule; "_default" applies to unlisted sections.
    A rule is either a release_dofs key ("moment" | "pinned" | ...) or
    {"type": "pinned", "i_factor": 0.3}. i_factor is the flexural-stiffness
    factor ops_builder applies to a member with RY/RZ releases (partial
    fixity); it overrides the model-wide release_i_factor for that section.
    Section match is exact (keys that match no section are reported).
    """
    if not table:
        return fallback, None, "rule"
    v = table.get(secname)
    src = "section"
    if v is None:
        v, src = table.get("_default"), "_default"
    if v is None:
        return fallback, None, "rule"
    if isinstance(v, dict):
        f = v.get("i_factor")
        return v.get("type", fallback), (float(f) if f is not None else None), src
    return v, None, src


_RELEASE_KEYS = (("model", "release_model"), ("fixity", "fixity"), ("k_rot", "k_rot"))


def _conn_release_extras(table, secname) -> dict:
    """Per-section end-release keys of a dict rule -> element fields
    {release_model, fixity, k_rot}; empty for string rules (the model-wide
    loads.json "end_release" then applies)."""
    if not table:
        return {}
    v = table.get(secname)
    if v is None:
        v = table.get("_default")
    if not isinstance(v, dict):
        return {}
    out = {}
    for key, field in _RELEASE_KEYS:
        if v.get(key) is not None:
            out[field] = v[key] if key == "model" else float(v[key])
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — Element table
# ─────────────────────────────────────────────────────────────────────────────
def _build_elements(elements: list, geo_map: dict, attr_map: dict,
                    angle_map: dict, nodes: dict,
                    connections: dict = None,
                    loads_cfg: dict = None) -> list:
    """
    Resolve sections, classify element_type, order nodes consistently.

    Returns list of element dicts with full section properties attached.
    element_type: "truss" for braces/cables/struts/ties, "frame" for columns/beams.
    Node ordering: bottom→top for vertical/truss elements; left→right for beams.
    """
    fea_elements = []
    _tally = {}   # (kind, section, conn, i_factor) -> count, for the log
    _fec = str((loads_cfg or {}).get("free_end_candidates", "legacy"))
    if _fec not in ("legacy", "ignore"):
        raise ValueError(f"loads.json free_end_candidates {_fec!r}: use 'legacy' or 'ignore'")
    if _fec == "ignore" and (connections or {}).get("free_ends"):
        print(f"[elements] free_end_candidates=ignore: "
              f"{len(connections['free_ends'])} BC free-end candidates not applied")
    for e in elements:
        geo_e = geo_map.get(e["element_id"])
        if geo_e is None:
            continue
        itype = geo_e.get("inferred_type")
        if itype not in FEA_FRAME_TYPES:
            continue

        sec   = resolve_section(e["element_id"], itype, attr_map, loads_cfg)

        # Reclassify VERTICAL brace_candidates as columns. Some tube posts share
        # the brace section (e.g. RO120x5 verticals standing between V-braces)
        # and were mis-inferred as braces upstream. A vertical member is a
        # column: it must keep full moment continuity and must NOT receive brace
        # pinned-releases or the brace effective-area reduction — otherwise it is
        # hinged top/bottom and contributes no lateral/bending stiffness.
        _ni_c = nodes[e["node_i"]]; _nj_c = nodes[e["node_j"]]
        _dx = abs(_nj_c[0] - _ni_c[0]); _dy = abs(_nj_c[1] - _ni_c[1])
        _dz = abs(_nj_c[2] - _ni_c[2])
        if itype in TRUSS_ITYPES and _dz > 0.5 and _dx < 0.05 and _dy < 0.05:
            itype = "column_candidate"

        # Brace effective-area factor: real steel braces develop less than their
        # gross axial stiffness (single-angle eccentric connection + compression
        # buckling → tension-dominated; slender X/V diagonals). A per-section
        # factor scales Area (hence axial EA) for brace-type members only. This
        # is the primary calibration handle for the braced-direction frequencies
        # and is exposed to PSO. 1.0 = gross section (no reduction).
        if itype in TRUSS_ITYPES:
            _cfg = loads_cfg or _DEFAULT_LOADS
            _bef = _cfg.get("brace_eff_area")
            if not _bef:   # loads.json may omit it → use built-in defaults
                _bef = _DEFAULT_LOADS.get("brace_eff_area", {})
            _secname = sec.get("name", "")
            _factor = float(_bef.get(_secname, _bef.get("_default", 1.0)))
            if _factor != 1.0 and sec.get("Area"):
                sec = dict(sec)
                # Area_gross is preserved so that SELF-WEIGHT stays physical.
                # brace_eff_area represents connection slip, eccentricity and
                # partial axial engagement — all of which reduce the effective
                # axial STIFFNESS (EA/L). None of them removes steel, so the
                # brace mass must keep using the gross section. fea_helpers.mass
                # reads Area_gross for exactly this reason.
                sec["Area_gross"] = sec["Area"]
                sec["Area"] = sec["Area"] * _factor
                sec["_eff_area_factor"] = _factor

        nid_i = e["node_i"];  nid_j = e["node_j"]
        ni    = nodes[nid_i]; nj    = nodes[nid_j]

        # consistent node ordering
        if itype in VERT_ITYPES:
            if ni[2] > nj[2]:
                nid_i, nid_j, ni, nj = nid_j, nid_i, nj, ni
        else:
            if ni[0] > nj[0] or (ni[0] == nj[0] and ni[1] > nj[1]):
                nid_i, nid_j, ni, nj = nid_j, nid_i, nj, ni

        length = vec3(ni, nj)
        # end releases from connections config
        conn  = connections or _DEFAULT_CONNECTIONS
        rules = conn.get("default_rules", _DEFAULT_CONNECTIONS["default_rules"])
        rdofs = conn.get("release_dofs",  _DEFAULT_CONNECTIONS["release_dofs"])

        # check element-level overrides first
        override_conn = next(
            (o.get("connection") for o in conn.get("overrides", [])
             if o.get("element_id") == e["element_id"]), None)

        i_factor = None
        rel_extra = {}
        if override_conn and override_conn in rdofs:
            releases = rdofs[override_conn]
        elif itype in TRUSS_ITYPES:
            # Brace end connection is set PER SECTION (loads.json
            # "brace_connection") from connection drawings/photos, not by
            # frequency matching — e.g. a multi-bolt gusset → "moment", a
            # few-bolt single-angle tab → "pinned". Unlisted sections take
            # "_default" ("moment": conservative, stiffer). Residual connection
            # flexibility is left to PSO.
            _cfg = loads_cfg or _DEFAULT_LOADS
            _bc = _cfg.get("brace_connection")
            if not _bc:
                _bc = _DEFAULT_LOADS.get("brace_connection", {})
            _secname = sec.get("name", "")
            _conn_type, i_factor, _ = _conn_lookup(_bc, _secname, "moment")
            rel_extra = _conn_release_extras(_bc, _secname)
            releases = rdofs.get(_conn_type, rdofs["moment"])
            _k = ("brace", _secname, _conn_type, i_factor)
            _tally[_k] = _tally.get(_k, 0) + 1
        elif itype == "beam_candidate":
            # Beam end connection PER SECTION (loads.json "beam_connection"),
            # mirroring brace_connection. Unlisted sections → "_default" →
            # connections default_rules.beam_to_column (legacy behaviour).
            # Physical input from connection details/photos; partial fixity
            # (i_factor) is a model-updating parameter.
            _rule = rules.get("beam_to_column", "pinned")
            _bm = (loads_cfg or {}).get("beam_connection") or {}
            _secname = sec.get("name", "")
            _conn_type, i_factor, _src = _conn_lookup(_bm, _secname, _rule)
            rel_extra = _conn_release_extras(_bm, _secname)
            if _conn_type not in rdofs:
                print(f"[elements] WARNING: beam_connection {_conn_type!r} for "
                      f"{_secname} is not a release_dofs key — using {_rule!r}")
                _conn_type = _rule
            releases = rdofs[_conn_type]
            _k = ("beam", _secname, _conn_type, i_factor)
            _tally[_k] = _tally.get(_k, 0) + 1
        else:
            releases = rdofs["moment"]   # columns: no releases

        # free end overrides from boundary_conditions panel
        free_ends = conn.get("free_ends", [])
        if free_ends and _fec == "ignore":
            free_ends = []
        if free_ends:
            free_map = {(fe["element_id"], fe["end"]): fe.get("release", "free")
                        for fe in free_ends}
            rel_i = list(releases.get("i", [0]*6))
            rel_j = list(releases.get("j", [0]*6))
            if (e["element_id"], "i") in free_map:
                rtype = free_map[(e["element_id"], "i")]
                rel_i = rdofs.get(rtype, {}).get("i", [1,1,1,1,1,1])
            if (e["element_id"], "j") in free_map:
                rtype = free_map[(e["element_id"], "j")]
                rel_j = rdofs.get(rtype, {}).get("j", [1,1,1,1,1,1])
            releases = {"i": rel_i, "j": rel_j}

        fe_extra = {}
        if i_factor is not None:
            fe_extra["release_i_factor"] = i_factor
        fe_extra.update(rel_extra)

        fea_elements.append({
            "id":           e["element_id"],
            "itype":        itype,
            "element_type": "frame",   # braces modelled as frame (elasticBeamColumn) — physical steel braces carry moment; pure-truss idealisation left too many free rotational DOFs → singular stiffness matrix
            "node_i":       nid_i,
            "node_j":       nid_j,
            "releases":     releases,
            "section":      sec,   # full section object (for exporters)
            "angle":        angle_map.get(e["element_id"], 0.0),
            "length":       round(length, 6),
            "cx":           (ni[0]+nj[0])/2,
            "cy":           (ni[1]+nj[1])/2,
            "cz":           (ni[2]+nj[2])/2,
            **fe_extra,
        })

    # authored keys that matched no section → almost always a naming slip
    # (e.g. TCAR… in the BIM vs BOX… in the section table)
    _seen = {(k[0], k[1]) for k in _tally}
    for _kind, _key in (("brace", "brace_connection"), ("beam", "beam_connection")):
        _tab = (loads_cfg or {}).get(_key) or {}
        for _s in _tab:
            if _s.startswith("_"):
                continue
            if (_kind, _s) not in _seen:
                print(f"[elements] WARNING: {_key}[{_s!r}] matched no {_kind} "
                      f"member — check the section name")

    if _tally:
        print("[elements] end connections by section:")
        for (kind, secn, ct, f), n in sorted(_tally.items()):
            print(f"    {kind:5s} {secn:22s} {ct:8s}"
                  + (f" i_factor={f:g}" if f is not None else "")
                  + f"  ({n})")
    return fea_elements
