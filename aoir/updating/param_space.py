"""
param_space.py — uncertainty parameter discovery and theta encoding.

Kinds (framework menu — the per-structure config chooses which to enable):

  Element kinds — selector matches elements by any of:
      material / section / itype / element_id, each "*" or a value.
      Multiple keys are AND-ed.
    E_scale     multiplier on element E        (axial + bending)
    EA_scale    multiplier on element Area     (axial stiffness only, since
                modal mass comes from nodal_mass, not rho*A*L)
    I_scale     multiplier on element I33+I22  (bending only)

  Support kinds — selector: {"node_id": <id> | "*"}  or  {"group": <name>}
                optional "dofs": ["UX"] / ["UY"] / ["RX"] ... (directional)
    K_rot       rotational spring [N*m/rad] on rotational DOFs fix leaves free
    K_trans     translational spring [N/m]  on translational DOFs fix leaves free
                (e.g. a bearing-only stair base: free <-> pinned continuum)

  Support groups (pso_config "support_groups") — named sets of supports,
  defined by a RULE (never by node ids, which change on every Control run):
      {"name": "N1",
       "match": {"type": "vertical_only", "z": 5.57, "z_tol": 0.15},
       "polygon": [[x, y], ...],          # plan polygon, model frame   — or —
       "points":  [[x, y], ...], "tol": 0.30}   # explicit support positions
  bind_groups() resolves them against the current fea_basic.json and writes
  select["node_ids"] on a COPY of the parameter list (the config keeps the
  rule). A directional group spring overrides the authored scalar k_trans of
  loads.json on that DOF only; inactive groups keep the authored value.

  Global kinds
    rho_scale   multiplier on all nodal_mass (and element rho, for exporters)

A parameter is a dict:
    {name, kind, select, min, max, scale ("lin"|"log"), init, enabled}

Bounds in the config are ALWAYS real values; log-space handling is internal.
Disabled parameters with init=None are no-ops (model stays nominal).
Disabled parameters with a numeric init are applied as fixed values.
"""

import numpy as np

ELEMENT_KINDS = ("E_scale", "EA_scale", "I_scale")
SUPPORT_KINDS = ("K_rot", "K_trans", "K_rot_eta")
GLOBAL_KINDS = ("rho_scale",)
MASS_KINDS = ("add_mass", "add_ecc_x", "add_ecc_y")
KINDS = ELEMENT_KINDS + SUPPORT_KINDS + GLOBAL_KINDS + MASS_KINDS


# Value meaning "nominal / leave alone" per kind.
KIND_DEFAULT = {
    "E_scale": 1.0, "EA_scale": 1.0, "I_scale": 1.0,
    "rho_scale": 1.0,
    "K_rot": 0.0, "K_trans": 0.0,
    "K_rot_eta": 0.0,   # eta = 0 -> pinned
    "add_mass": 0.0, "add_ecc_x": 0.0, "add_ecc_y": 0.0,
}

DEFAULT_BOUNDS = {
    "E_scale": (0.70, 1.30, "lin"),
    "EA_scale": (0.10, 3.00, "lin"),
    "I_scale": (0.10, 3.00, "lin"),
    "rho_scale": (0.80, 1.30, "lin"),
    "K_rot": (1e3, 1e12, "log"),
    "K_trans": (1e3, 1e12, "log"),
    "K_rot_eta": (0.0, 0.90, "lin"),   # dimensionless base fixity
    "add_mass": (0.0, 5000.0, "lin"),    # defensible equipment weight
    "add_ecc_x": (-2.0, 2.0, "lin"),     # offset from current CM [m]
    "add_ecc_y": (-2.0, 2.0, "lin"),
}

GROUP_LABEL = "Support groups (translational)"

# Physical grouping for the GUI. kind -> section label.
KIND_GROUP = {
    "E_scale": "Stiffness (E)",
    "EA_scale": "Braces / axial (EA)",
    "I_scale": "Bending (I)",
    "K_rot": "Base fixity (rotational)",
    "K_rot_eta": "Base fixity (rotational)",
    "K_trans": "Base fixity (translational)",
    "rho_scale": "Mass",
    "add_mass": "Mass", "add_ecc_x": "Mass", "add_ecc_y": "Mass",
}


# ---------------------------------------------------------------------------
# Element selector
# ---------------------------------------------------------------------------
def element_match(el: dict, select: dict) -> bool:
    """AND over provided keys; '*' matches anything. Unknown keys -> False."""
    for key, want in select.items():
        if want == "*":
            continue
        if key == "element_id":
            if int(el.get("id", -1)) != int(want):
                return False
        elif key in ("material", "section", "itype"):
            if str(el.get(key, "")) != str(want):
                return False
        else:
            return False
    return True


def count_matches(fea: dict, select: dict) -> int:
    return sum(1 for el in fea.get("elements", []) if element_match(el, select))


# ---------------------------------------------------------------------------
# Support groups
# ---------------------------------------------------------------------------
def _in_poly(x, y, poly):
    """Ray casting; boundary counts as inside within float noise."""
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xc = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < xc:
                inside = not inside
    return inside


def group_candidates(fea: dict, match: dict) -> list:
    """Supports passing a group's type/z filter → [(node_id, x, y)]."""
    match = match or {}
    nmap = {int(n["node_id"]): n["coord"] for n in fea.get("nodes", [])}
    mtype = match.get("type")
    mz = match.get("z")
    ztol = float(match.get("z_tol", 0.15))
    out = []
    for s in fea.get("supports", []):
        c = nmap.get(int(s["node_id"]))
        if c is None:
            continue
        if mtype and s.get("type") != mtype:
            continue
        if mz is not None and abs(float(c[2]) - float(mz)) > ztol:
            continue
        out.append((int(s["node_id"]), float(c[0]), float(c[1])))
    return out


def resolve_group(g: dict, fea: dict) -> list:
    """Group rule → sorted node ids of the current model."""
    cand = group_candidates(fea, g.get("match"))
    ids = set()
    poly = g.get("polygon")
    if poly and len(poly) >= 3:
        ids |= {nid for nid, x, y in cand if _in_poly(x, y, poly)}
    pts = g.get("points") or []
    if pts:
        tol = float(g.get("tol", 0.30))
        for px, py in pts:
            best = min(cand, key=lambda c: (c[1] - px) ** 2 + (c[2] - py) ** 2,
                       default=None)
            if best and ((best[1] - px) ** 2 + (best[2] - py) ** 2) ** 0.5 <= tol:
                ids.add(best[0])
    return sorted(ids)


def resolve_groups(groups: list, fea: dict) -> dict:
    return {g["name"]: resolve_group(g, fea) for g in (groups or [])}


def bind_groups(params: list, groups: list, fea: dict, log=None) -> list:
    """Copy of params with select['node_ids'] filled for group selectors.
    Warns (log) when a group's count differs from the count saved with it."""
    import copy as _copy
    res = resolve_groups(groups, fea)
    gmap = {g["name"]: g for g in (groups or [])}
    out = _copy.deepcopy(params)
    for p in out:
        gname = p.get("select", {}).get("group")
        if gname is None:
            continue
        ids = res.get(gname)
        p["select"]["node_ids"] = list(ids) if ids is not None else []
        if log is not None:
            g = gmap.get(gname)
            if g is None:
                log(f"[groups] WARNING: '{p['name']}' uses undefined group '{gname}'")
            elif g.get("n") is not None and int(g["n"]) != len(ids):
                log(f"[groups] WARNING: group '{gname}' now resolves to "
                    f"{len(ids)} supports (saved with {g['n']})")
    if log is not None:
        for name, ids in res.items():
            log(f"[groups] {name:<12s} {len(ids):3d} supports")
    return out


def current_k_trans(fea: dict, ids: list, dof: str = None) -> float:
    """Median authored translational k of a set of supports (for init)."""
    idset = set(ids)
    vals = []
    for s in fea.get("supports", []):
        if int(s["node_id"]) in idset:
            k = float(s.get("k_trans", 0.0) or 0.0)
            if dof:
                k = float((s.get("k_trans_map") or {}).get(dof, k) or 0.0)
            vals.append(k)
    vals = sorted(v for v in vals if v > 0)
    return vals[len(vals) // 2] if vals else 0.0


def group_params(fea: dict, groups: list, dofs=("UX", "UY")) -> list:
    """Candidate K_trans rows, one per group × DOF. Disabled; init = authored k."""
    out = []
    lo, hi = 1e5, 1e8
    for g in groups or []:
        ids = resolve_group(g, fea)
        for d in dofs:
            k0 = current_k_trans(fea, ids, d)
            out.append({
                "name": f"K_{_slug(g['name'])}_{d}", "kind": "K_trans",
                "select": {"group": g["name"], "dofs": [d]},
                "min": lo, "max": hi, "scale": "log",
                "init": None,     # disabled + init → applied as FIXED value
                "enabled": False,
                "_info": f"{len(ids)} supports, {d}, authored k={k0:.3g}",
            })
    return out


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------
def discover(fea: dict, groups: list = None) -> list:
    """Propose candidates from an AO-IR model. All disabled by default.
    With support groups, per-node support rows are suppressed for supports
    covered by a group (they are reached through the group instead)."""
    out = []
    grouped = set()
    for ids in resolve_groups(groups, fea).values():
        grouped |= set(ids)

    def add(name, kind, select, info):
        lo, hi, sc = DEFAULT_BOUNDS[kind]
        out.append({
            "name": name, "kind": kind, "select": select,
            "min": lo, "max": hi, "scale": sc,
            "init": None,
            "enabled": False, "_info": info,
        })

    els = fea.get("elements", [])

    for m in sorted({str(e["material"]) for e in els if e.get("material")}):
        n = count_matches(fea, {"material": m})
        add(f"E_{_slug(m)}", "E_scale", {"material": m}, f"{n} elements")

    for s in sorted({str(e["section"]) for e in els if e.get("section")}):
        n = count_matches(fea, {"section": s})
        add(f"EA_{_slug(s)}", "EA_scale", {"section": s}, f"{n} elements")
        add(f"I_{_slug(s)}", "I_scale", {"section": s}, f"{n} elements")

    for it in sorted({str(e["itype"]) for e in els if e.get("itype")}):
        n = count_matches(fea, {"itype": it})
        add(f"EA_{_slug(it)}", "EA_scale", {"itype": it}, f"{n} elements")

    sups = fea.get("supports", [])
    free_rot = [s for s in sups if any(int(f) == 0 for f in s["fix"][3:6])]
    free_tra = [s for s in sups if any(int(f) == 0 for f in s["fix"][0:3])]

    # Base rotational fixity. Three DOF scopes:
    #   both  -> RX+RY together (legacy K_rot_all behaviour)
    #   RX    -> resists Y-direction column bending -> short/Y mode
    #   RY    -> resists X-direction column bending -> long/X  mode
    # Emitted as raw springs (K_rot, log) AND as dimensionless fixity
    # (K_rot_eta, lin [0,0.9]). eta needs EI/L of the base columns, estimated
    # from the elements touching the support nodes; stored on the param as
    # select["EIL"] so patcher can convert eta -> k_rot without the model.
    if free_rot:
        eil = _base_EIL(fea)
        for scope, dofs in (("all", None), ("RX", ["RX"]), ("RY", ["RY"])):
            sel = {"node_id": "*"}
            if dofs:
                sel = {"node_id": "*", "dofs": dofs}
            add(f"K_rot_{scope}", "K_rot", dict(sel),
                f"{len(free_rot)} supports, {scope} rotational DOF")
            sel_e = dict(sel)
            sel_e["EIL"] = eil
            add(f"eta_base_{scope}", "K_rot_eta", sel_e,
                f"dimensionless base fixity, {scope}, EI/L={eil:.3g}")
        for s in free_rot:
            if int(s["node_id"]) in grouped:
                continue
            add(f"K_rot_{s['node_id']}", "K_rot",
                {"node_id": int(s["node_id"])}, f"fix={s['fix']}")
    if free_tra:
        add("K_trans_all", "K_trans", {"node_id": "*"},
            f"{len(free_tra)} supports with free translation")
        for s in free_tra:
            if int(s["node_id"]) in grouped:
                continue
            add(f"K_trans_{s['node_id']}", "K_trans",
                {"node_id": int(s["node_id"])}, f"fix={s['fix']}")

    if fea.get("nodal_mass"):
        add("rho_global", "rho_scale", {"material": "*"},
            f"{len(fea['nodal_mass'])} mass nodes")
    
    # Per-floor ADDITIONAL equipment mass + eccentricity (loop-2 B).
    # Added mass sits at (cx0+ex, cy0+ey); Δm=0 => exact no-op (ecc inert).
    # Nominal M/CM/Izz stored on the selector so patcher recomputes the master
    # from nominal each call (order-independent staging).
    for d in fea.get("diaphragms", []):
        if not d.get("synthetic"):
            continue
        cm, M0, Izz0 = d.get("cm"), d.get("M"), d.get("Izz")
        if cm is None or M0 is None or Izz0 is None:
            continue
        name = d.get("name", f"D{d.get('master')}")
        sel = {"floor": name, "master": int(d["master"]),
               "level": float(d.get("level", 0.0)), "M0": float(M0),
               "cx0": float(cm[0]), "cy0": float(cm[1]), "Izz0": float(Izz0)}
        add(f"add_mass_{name}", "add_mass", dict(sel),
            f"added equip mass, nominal M={M0:.0f} kg")
        add(f"add_ecc_x_{name}", "add_ecc_x", dict(sel),
            f"equip ecc x from CM={cm[0]:.3f} m")
        add(f"add_ecc_y_{name}", "add_ecc_y", dict(sel),
            f"equip ecc y from CM={cm[1]:.3f} m")

    # Support-group springs (one row per group x UX/UY)
    for gp in group_params(fea, groups):
        gp["_group"] = GROUP_LABEL
        out.append(gp)
    return out


def _base_EIL(fea: dict) -> float:
    """Estimate EI/L of the base storey from the vertical elements touching a
    support node. Used to convert dimensionless fixity eta into a rotational
    spring. Uses the median over base columns so one odd member (or a brace)
    does not skew it. Falls back to a benign value if nothing is found."""
    sup = {int(s["node_id"]) for s in fea.get("supports", [])}
    nmap = {n["node_id"]: n["coord"] for n in fea.get("nodes", [])}
    vals = []
    for e in fea.get("elements", []):
        ni, nj = e.get("node_i"), e.get("node_j")
        if ni not in sup and nj not in sup:
            continue
        if ni not in nmap or nj not in nmap:
            continue
        ci, cj = nmap[ni], nmap[nj]
        dz = abs(cj[2] - ci[2])
        dx = abs(cj[0] - ci[0]); dy = abs(cj[1] - ci[1])
        if dz <= dx or dz <= dy or dz <= 1e-6:
            continue  # not a vertical column
        L = ((cj[0]-ci[0])**2 + (cj[1]-ci[1])**2 + (cj[2]-ci[2])**2) ** 0.5
        E = float(e.get("E", 2.1e11))
        I = float(e.get("I33", 0.0))
        if I > 0 and L > 0:
            vals.append(E * I / L)
    if not vals:
        return 1.0e7
    vals.sort()
    return float(vals[len(vals) // 2])


def _slug(s: str) -> str:
    keep = [c if (c.isalnum() or c == "_") else "_" for c in str(s)]
    out = "".join(keep)
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")[:28]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate(params: list, fea: dict = None) -> list:
    errs = []
    names = [p["name"] for p in params]
    for n in set(names):
        if names.count(n) > 1:
            errs.append(f"duplicate parameter name: {n}")

    for p in params:
        if p["kind"] not in KINDS:
            errs.append(f"{p['name']}: unknown kind '{p['kind']}'")
            continue
        if float(p["min"]) >= float(p["max"]):
            errs.append(f"{p['name']}: min >= max")
        if p["scale"] == "log" and float(p["min"]) <= 0:
            errs.append(f"{p['name']}: log scale requires min > 0")

    # wildcard + specific on the same support kind AND dof-scope. Two params
    # that both hit node "*" but on different DOFs (RX vs RY) do not conflict.
    def _scope(p):
        d = p["select"].get("dofs")
        return tuple(sorted(d)) if d else ("ALL",)

    for kind in SUPPORT_KINDS:
        act = [p for p in params if p["kind"] == kind and p.get("enabled")]
        by_scope = {}
        for p in act:
            by_scope.setdefault(_scope(p), []).append(p)
        for scope, grp in by_scope.items():
            if any(p["select"].get("node_id") == "*" for p in grp) and len(grp) > 1:
                errs.append(f"{kind} {scope}: wildcard '*' enabled together "
                            f"with node-specific entries")
            seen = {}
            for p in grp:
                sel = p["select"]
                if sel.get("group") is not None:
                    if "node_ids" not in sel:
                        errs.append(f"{p['name']}: group '{sel['group']}' "
                                    f"not bound (define it in Support groups)")
                        continue
                    if not sel["node_ids"]:
                        errs.append(f"{p['name']}: group '{sel['group']}' "
                                    f"matches no support")
                    nids = [str(i) for i in sel["node_ids"]]
                else:
                    nids = [str(sel.get("node_id"))]
                for nid in nids:
                    if nid in seen and seen[nid] != p["name"]:
                        errs.append(f"{kind} {scope}: node {nid} selected by "
                                    f"both '{seen[nid]}' and '{p['name']}' "
                                    f"(overlapping groups active together)")
                        break
                    seen[nid] = p["name"]

    # element-kind overlap: two enabled params of the same kind hitting the
    # same element is order-dependent -> reject. Needs fea to evaluate.
    if fea is not None:
        for kind in ELEMENT_KINDS:
            act = [p for p in params if p["kind"] == kind and p.get("enabled")]
            if len(act) < 2:
                continue
            owner = {}
            for p in act:
                for el in fea.get("elements", []):
                    if element_match(el, p["select"]):
                        eid = int(el["id"])
                        if eid in owner:
                            errs.append(
                                f"{kind}: element {eid} matched by both "
                                f"'{owner[eid]}' and '{p['name']}'")
                            break
                        owner[eid] = p["name"]
                else:
                    continue
                break

        for p in params:
            if p.get("enabled") and p["kind"] in ELEMENT_KINDS:
                if count_matches(fea, p["select"]) == 0:
                    errs.append(f"{p['name']}: selector matches no elements")

    return errs


# ---------------------------------------------------------------------------
# Encoding / decoding
# ---------------------------------------------------------------------------
class ParamSpace:
    """Maps the enabled parameter subset to/from a PSO search vector."""

    def __init__(self, params: list):
        self.all = params
        self.active = [p for p in params if p.get("enabled")]
        self.fixed = [p for p in params if not p.get("enabled")]

    @property
    def ndim(self) -> int:
        return len(self.active)

    @property
    def names(self) -> list:
        return [p["name"] for p in self.active]

    def bounds(self) -> list:
        b = []
        for p in self.active:
            lo, hi = float(p["min"]), float(p["max"])
            if p["scale"] == "log":
                lo, hi = np.log10(lo), np.log10(hi)
            b.append((lo, hi))
        return b

    def decode(self, x) -> dict:
        """Search vector -> {name: real value}. Fixed params included only if
        they carry an explicit init (otherwise they are no-ops)."""
        vals = {}
        for p, xi in zip(self.active, np.asarray(x, dtype=float)):
            vals[p["name"]] = 10.0 ** float(xi) if p["scale"] == "log" else float(xi)
        for p in self.fixed:
            if p.get("init") is not None:
                vals[p["name"]] = float(p["init"])
        return vals

    def encode_init(self):
        x = []
        for p in self.active:
            v = p.get("init")
            if v is None:
                return None
            v = float(v)
            x.append(np.log10(max(v, float(p["min"]))) if p["scale"] == "log" else v)
        return np.asarray(x, dtype=float)

    def baseline(self) -> dict:
        return {p["name"]: KIND_DEFAULT[p["kind"]] for p in self.all}
