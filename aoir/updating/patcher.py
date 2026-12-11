"""
patcher.py — applies a parameter vector to an AO-IR model dict.

apply(fea_nominal, params, values) -> new dict (deep copy; input untouched)

Kind dispatch (see param_space.py for selector semantics):

  E_scale    element["E"]              *= alpha
  EA_scale   element["Area"]           *= alpha   (stiffness-only: modal mass
                                                   comes from nodal_mass)
  I_scale    element["I33"], ["I22"]   *= alpha
  rho_scale  nodal_mass[*][mx,my,mz]   *= alpha   (and element rho, so exporters
                                                   that derive self-weight stay
                                                   consistent)
  K_rot      supports[i]["k_rot"]      = k  [N*m/rad]
  K_trans    supports[i]["k_trans"]    = k  [N/m]

k_rot / k_trans semantics (solver-agnostic AO-IR fields):
    absent or 0  -> DOFs released exactly as fix says
    k > 0        -> spring of stiffness k on every DOF of that group
                    (rotational for k_rot, translational for k_trans)
                    that fix leaves free
Exporters map them as they see fit:
    OpenSees -> zeroLength + Elastic uniaxialMaterial on the free dirs
    SAP2000  -> joint spring
    Midas    -> point spring support

Disabled parameters with init=None are skipped entirely (no-op).
"""

import copy

from aoir.updating.param_space import element_match


def apply(fea: dict, params: list, values: dict) -> dict:
    out = copy.deepcopy(fea)
    for p in params:
        if not p.get("enabled") and p.get("init") is None:
            continue
        v = values.get(p["name"])
        if v is None:
            continue
        _DISPATCH[p["kind"]](out, p["select"], float(v))
    out.pop("_mass_stage", None)
    return out


# ---------------------------------------------------------------------------
def _scale_field(fea, select, alpha, fields):
    for el in fea.get("elements", []):
        if element_match(el, select):
            for f in fields:
                if f in el:
                    el[f] = float(el[f]) * alpha


def _e_scale(fea, select, a):
    _scale_field(fea, select, a, ("E",))


def _ea_scale(fea, select, a):
    _scale_field(fea, select, a, ("Area",))


def _i_scale(fea, select, a):
    _scale_field(fea, select, a, ("I33", "I22"))


def _rho_scale(fea, select, a):
    for m in fea.get("nodal_mass", {}).values():
        for k in ("mx", "my", "mz"):
            if k in m:
                m[k] = float(m[k]) * a
    for el in fea.get("elements", []):
        if "rho" in el:
            el["rho"] = float(el["rho"]) * a


def _support_spring(fea, select, k, field):
    # Target: support group (node_ids bound by param_space.bind_groups),
    # else a single node_id or "*".
    ids = select.get("node_ids")
    if ids is not None:
        idset = {int(i) for i in ids}
        hit = lambda nid: int(nid) in idset
    else:
        target = select.get("node_id", "*")
        hit = lambda nid: target == "*" or int(nid) == int(target)
    if select.get("group") is not None and ids is None:
        raise ValueError(f"support group '{select['group']}' not bound — "
                         "call param_space.bind_groups() first")
    dofs = select.get("dofs")
    mkey = "k_trans_map" if field == "k_trans" else "k_rot_map"
    for s in fea.get("supports", []):
        if hit(s["node_id"]):
            if dofs:
                # directional: write into per-DOF map, leave scalar field alone
                m = s.get(mkey) or {}
                for d in dofs:
                    dn = str(d).upper()
                    if k > 0.0:
                        m[dn] = k
                    else:
                        m.pop(dn, None)
                if m:
                    s[mkey] = m
                elif mkey in s:
                    del s[mkey]
            else:
                if k > 0.0:
                    s[field] = k
                else:
                    s.pop(field, None)


def _k_rot(fea, select, k):
    _support_spring(fea, select, k, "k_rot")


def _k_trans(fea, select, k):
    _support_spring(fea, select, k, "k_trans")


def _k_rot_eta(fea, select, eta):
    """Dimensionless base fixity. k_rot = (EI/L) * eta/(1-eta), EI/L stored on
    the selector at discovery. eta in [0, 0.9); eta=0 -> pinned (spring removed).
    Writes directionally if select carries dofs, else as scalar k_rot."""
    eta = float(eta)
    eta = max(0.0, min(eta, 0.98))          # guard the 1/(1-eta) singularity
    eil = float(select.get("EIL", 1.0e7))
    k = eil * eta / (1.0 - eta) if eta > 0.0 else 0.0
    _support_spring(fea, select, k, "k_rot")


# ---------------------------------------------------------------------------
# Per-floor added equipment mass + eccentricity (loop-2 B).
# The three components (dm, ex, ey) are coupled but arrive as separate scalar
# params. Each stages its value on the copied fea, then recomputes the master
# from stored nominal + the full staged triple — order-independent, last write
# wins. _mass_stage is stripped in apply().
def _mass_stage_get(fea, select):
    floor = select["floor"]
    stg = fea.setdefault("_mass_stage", {})
    ent = stg.get(floor)
    if ent is None:
        ent = {"master": int(select["master"]),
               "level": float(select["level"]),
               "M0": float(select["M0"]),
               "cx0": float(select["cx0"]), "cy0": float(select["cy0"]),
               "Izz0": float(select["Izz0"]),
               "dm": 0.0, "ex": 0.0, "ey": 0.0}
        stg[floor] = ent
    return ent


def _apply_added_mass(fea, ent):
    M0, cx0, cy0, Izz0 = ent["M0"], ent["cx0"], ent["cy0"], ent["Izz0"]
    dm, ex, ey = ent["dm"], ent["ex"], ent["ey"]
    Mp = M0 + dm
    if Mp <= 0.0:
        return
    px, py = cx0 + ex, cy0 + ey
    cxp = (M0 * cx0 + dm * px) / Mp
    cyp = (M0 * cy0 + dm * py) / Mp
    Izzp = (Izz0
            + M0 * ((cx0 - cxp) ** 2 + (cy0 - cyp) ** 2)
            + dm * ((px - cxp) ** 2 + (py - cyp) ** 2))
    master = ent["master"]

    # master node coord = new CM (drives ops.mass placement + rigidDiaphragm)
    for n in fea.get("nodes", []):
        if int(n["node_id"]) == master:
            z = n["coord"][2] if len(n["coord"]) > 2 else ent["level"]
            n["coord"] = [cxp, cyp, z]
            break

    # master nodal mass (mx=my=M', mrz=Izz' about new CM; mz stays 0)
    nm = fea.setdefault("nodal_mass", {})
    key = str(master) if str(master) in nm else (
        master if master in nm else str(master))
    m = nm.get(key) or {"mx": 0.0, "my": 0.0, "mz": 0.0, "mrz": 0.0}
    m["mx"] = Mp; m["my"] = Mp; m["mrz"] = Izzp
    nm[key] = m

    # mirror onto the diaphragm dict — audit/exporters only, not read by solver
    for d in fea.get("diaphragms", []):
        if int(d.get("master", -1)) == master:
            d["M"], d["Izz"] = Mp, Izzp
            if d.get("ecc") is not None:
                gx, gy = cx0 - d["ecc"][0], cy0 - d["ecc"][1]
                d["ecc"] = [cxp - gx, cyp - gy]
            d["cm"] = [cxp, cyp]
            break


def _add_mass(fea, select, value):
    ent = _mass_stage_get(fea, select); ent["dm"] = float(value)
    _apply_added_mass(fea, ent)


def _add_ecc_x(fea, select, value):
    ent = _mass_stage_get(fea, select); ent["ex"] = float(value)
    _apply_added_mass(fea, ent)


def _add_ecc_y(fea, select, value):
    ent = _mass_stage_get(fea, select); ent["ey"] = float(value)
    _apply_added_mass(fea, ent)

_DISPATCH = {
    "E_scale": _e_scale,
    "EA_scale": _ea_scale,
    "I_scale": _i_scale,
    "rho_scale": _rho_scale,
    "K_rot": _k_rot,
    "K_trans": _k_trans,
    "K_rot_eta": _k_rot_eta,
    "add_mass": _add_mass,
    "add_ecc_x": _add_ecc_x,
    "add_ecc_y": _add_ecc_y,
}


# ---------------------------------------------------------------------------
def summarize(params: list, values: dict) -> list:
    """Rows (name, kind, select, value) for enabled/applied params — for the
    Results tab and pso_log.json."""
    rows = []
    for p in params:
        if not p.get("enabled") and p.get("init") is None:
            continue
        v = values.get(p["name"])
        if v is not None:
            sel = dict(p["select"])
            if "node_ids" in sel:            # bound group: log count, not ids
                sel["n"] = len(sel.pop("node_ids"))
            rows.append({"name": p["name"], "kind": p["kind"],
                         "select": sel, "value": v,
                         "fixed": not p.get("enabled")})
    return rows
