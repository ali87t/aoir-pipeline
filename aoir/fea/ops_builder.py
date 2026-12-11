"""
ops_builder.py — AO-IR dict -> OpenSees model. SINGLE SOURCE OF TRUTH.

Imported by:
    aoir/fea/modal_basic.py          (file-writing CLI stage)
    aoir/fea/static_basic.py         (gravity)
    aoir/updating/modal.py           (in-memory PSO inner loop)

Nothing here reads or writes files, prints by default, or makes a decision
that isn't in the AO-IR. It is a pure function of the model dict.

Behaviour is a faithful port of modal_basic.py as frozen in the
pipeline-hardening session, plus the two new AO-IR support fields
(k_rot / k_trans) that model updating introduces.

Idealisation decisions carried over verbatim (see MODEL_UPDATING_HANDOVER.md):
  * element_type drives instantiation: "truss" -> Truss, else elasticBeamColumn.
  * release_i_factor scales I33/I22 of elements carrying a moment release.
    The frozen baseline uses 0.05 (bolted pin retains ~5% of gross flexural
    stiffness). It is NOT a constant here: it is read from the AO-IR
    model["analysis"]["release_i_factor"], so the value travels with the model
    and cannot drift between the file-writing path and the PSO inner loop.
    An explicit argument still wins, so PSO can patch it.
  * End-release model (loads.json "end_release", copied to
    model["analysis"]["end_release"]; per-section override via the
    beam/brace_connection rule keys "model" / "fixity" / "k_rot"):
      reduced_I (default, published results): the released member keeps both
          ends connected and its I33/I22 are scaled by release_i_factor;
      release: exact moment release per end and axis (elasticBeamColumn
          -releasey / -releasez, static condensation);
      spring:  rotational spring per released end and axis, fixity factor
          gamma in [0,1):  k = 3*gamma*E*I / ((1-gamma)*L)   (gamma=0 pinned,
          gamma->1 rigid), or an absolute k_rot [N m/rad].
    Only the bending releases (RY, RZ) are honoured; translational/torsional
    release flags are not (same as before) and are counted in the log.
    With release/spring, a frame node that no member restrains in rotation
    gets tiny rotational springs to ground (1e-6 x the smallest 4EI/L at the
    node) so K stays non-singular; these nodes are returned and logged.
  * Automatic constraints (loads.json "auto_constraints", copied to
    model["analysis"]["auto_constraints"]) — every one is listed in the
    returned "auto_constraints" audit (rule, node, dofs, reason):
      massless_floor_nodes: diaphragm nodes without nodal mass get
          pin (default, published): UZ (modal only) + RX + RY fixed
          pin_uz: UZ (modal only) | pin_rot: RX + RY | free: nothing fixed
      truss-only nodes and synthetic masters keep their fixes (required:
      no rotational stiffness / no element attached).
  * Diaphragms use rigidDiaphragm(perpDirn=3, master, *slaves).
    equalDOF(master, slave, 1,2,6) was used previously and is WRONG for a floor
    diaphragm: it sets ux_i=ux_m, uy_i=uy_m, rz_i=rz_m (equal nodal twist with
    no lever arm), so rigid-body plan rotation is never formed. Braces and
    columns then cannot resist floor rotation and each floor develops a
    spurious soft rotational mode insensitive to any stiffness parameter.
    rigidDiaphragm enforces ux_i = ux_m - (y_i-y_m)*th, uy_i = uy_m + (x_i-x_m)*th.
    It requires slaves coplanar with the master. Off-plane slaves are excluded
    and logged rather than reverting to equalDOF.
  * Nodes reached only by truss elements get UZ/RX/RY/RZ pinned and their mass
    zeroed.
  * Diaphragm nodes with no entry in nodal_mass get UZ/RX/RY pinned
    (default; see auto_constraints).
  * Master nodes carry floor rotational inertia Iz = M*(Lx^2+Ly^2)/12.
  * Mass on support nodes is skipped.
"""

import math

import openseespy.opensees as ops

TOL = 1e-6

# Fallback only. The authoritative value lives in the AO-IR
# model["analysis"]["release_i_factor"] written by fea_basic.py. This constant
# exists so an older fea_basic.json without an "analysis" block still builds
# the frozen baseline rather than silently switching idealisation.
DEFAULT_RELEASE_I_FACTOR = 0.05


def _rotate_about(k, v, deg):
    """Rotate vector v by `deg` degrees about unit axis k (Rodrigues).
    Used to spin the geomTransf vecxz by the element's section
    local_axis_angle, so each element gets its true orientation instead of one
    fixed transform for all verticals / all horizontals. deg=0 → v unchanged."""
    if not deg:
        return v
    th = math.radians(deg)
    kx, ky, kz = k
    vx, vy, vz = v
    c, s = math.cos(th), math.sin(th)
    cx = ky * vz - kz * vy
    cy = kz * vx - kx * vz
    cz = kx * vy - ky * vx
    kv = kx * vx + ky * vy + kz * vz
    return (vx * c + cx * s + kx * kv * (1 - c),
            vy * c + cy * s + ky * kv * (1 - c),
            vz * c + cz * s + kz * kv * (1 - c))

_SPRING_NODE_BASE = 900_000
_SPRING_MAT_BASE = 910_000
_SPRING_ELE_BASE = 920_000
# end-release springs / rotational stabilisers (release & spring models only)
_END_NODE_BASE = 930_000
_END_MAT_BASE = 950_000
_END_ELE_BASE = 970_000

END_RELEASE_MODELS = ("reduced_I", "release", "spring")
PENALTY = 1.0e3          # rigid links of the end springs: PENALTY x member stiffness
STAB_FACTOR = 1.0e-6     # rotational stabiliser: STAB_FACTOR x smallest 4EI/L at node


def _unit(v):
    n = math.sqrt(sum(c * c for c in v)) or 1.0
    return tuple(c / n for c in v)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def resolve_end_release(model: dict, end_release: dict = None,
                        release_i_factor: float = None) -> dict:
    """Model-wide end-release settings: explicit argument > model["analysis"]
    ["end_release"] > reduced_I with the legacy release_i_factor. Returns
    {"model", "i_factor", "fixity", "k_rot", "forced"}; forced=True (explicit
    argument) makes the setting win over per-element choices too (used by the
    release comparison)."""
    analysis = model.get("analysis", {}) or {}
    cfg = dict(analysis.get("end_release") or {})
    forced = end_release is not None
    if forced:
        cfg.update(end_release)
    mdl = str(cfg.get("model") or "reduced_I")
    if mdl not in END_RELEASE_MODELS:
        raise ValueError(f"end_release.model {mdl!r} not in {END_RELEASE_MODELS}")
    if release_i_factor is not None:
        f = float(release_i_factor)
    elif cfg.get("i_factor") is not None:
        f = float(cfg["i_factor"])
    else:
        f = float(analysis.get("release_i_factor", DEFAULT_RELEASE_I_FACTOR))
    fx = cfg.get("fixity")
    kr = cfg.get("k_rot")
    return {"model": mdl, "i_factor": f,
            "fixity": None if fx is None else float(fx),
            "k_rot": None if kr is None else float(kr),
            "forced": forced}


FLOOR_NODE_RULES = {            # massless_floor_nodes -> (UZ, RX, RY) fixed
    "pin":     (1, 1, 1),
    "pin_uz":  (1, 0, 0),
    "pin_rot": (0, 1, 1),
    "free":    (0, 0, 0),
}


def resolve_auto_constraints(model: dict, auto_constraints: dict = None) -> dict:
    """explicit argument > model["analysis"]["auto_constraints"] > defaults."""
    cfg = {"massless_floor_nodes": "pin"}
    cfg.update((model.get("analysis", {}) or {}).get("auto_constraints") or {})
    if auto_constraints:
        cfg.update(auto_constraints)
    rule = str(cfg["massless_floor_nodes"])
    if rule not in FLOOR_NODE_RULES:
        raise ValueError(f"auto_constraints.massless_floor_nodes {rule!r} not in "
                         f"{tuple(FLOOR_NODE_RULES)}")
    return {"massless_floor_nodes": rule}


def fixity_to_k(gamma: float, E: float, I: float, L: float) -> float:
    """Rotational end-spring stiffness from the fixity factor gamma in [0,1):
    k = 3 gamma E I / ((1 - gamma) L). gamma <= 0 -> 0 (pinned);
    gamma >= 1 -> inf (rigid)."""
    g = float(gamma)
    if g <= 0.0:
        return 0.0
    if g >= 1.0:
        return float("inf")
    return 3.0 * g * E * I / ((1.0 - g) * L)
_TRUSS_MAT_BASE = 100


def _eid(raw_id) -> int:
    if isinstance(raw_id, int):
        return raw_id
    return abs(hash(str(raw_id))) % 900_000 + 100


def _poisson(material: str) -> float:
    return 0.2 if "concrete" in str(material).lower() else 0.3


# ---------------------------------------------------------------------------
def build(model: dict, release_i_factor: float = None, verbose: bool = False,
          gravity: bool = False, end_release: dict = None,
          auto_constraints: dict = None):
    """
    Wipe and build the OpenSees model from an AO-IR dict.

    Parameters
    ----------
    model            : fea_basic / fea_updated dict. Not modified.
    release_i_factor : multiplier on I33/I22 for elements with a moment
                       release. None (default) -> read from
                       model["analysis"]["release_i_factor"], falling back to
                       DEFAULT_RELEASE_I_FACTOR. Pass a number only to override
                       the model (PSO patching).
    verbose          : print the same diagnostics modal_basic.py did.
    end_release      : optional {"model", "i_factor", "fixity", "k_rot"}; when
                       given it overrides model["analysis"]["end_release"] AND
                       every per-element choice (release comparison). None ->
                       the model's own settings (reduced_I if absent).
    auto_constraints : optional {"massless_floor_nodes": pin|pin_uz|pin_rot|free};
                       overrides model["analysis"]["auto_constraints"].

    Returns
    -------
    dict with keys:
        nodes, node_map, node_remap, elements, supports, diaphragms,
        support_ids, truss_only_nodes, pinned_zero_mass, mass_applied,
        total_mass, spring_nodes, end_release, end_springs, stabilised_nodes,
        auto_constraints (audit list), constraint_settings
    """
    log = print if verbose else (lambda *a, **k: None)

    # -- resolve analysis settings from the AO-IR ----------------------------
    # Explicit argument > model["analysis"] > module default. This is what
    # keeps modal_basic.py and updating/modal.py on the same idealisation.
    er = resolve_end_release(model, end_release, release_i_factor)
    release_i_factor = er["i_factor"]
    ac = resolve_auto_constraints(model, auto_constraints)
    audit = []              # every automatic constraint: rule, node, dofs, reason
    rot_fixed_dofs = {}     # node -> set of rotational DOFs (4,5,6) fixed by rules

    def _audit(rule, nid, fix, reason):
        dofs = [n for n, f in zip(("UX", "UY", "UZ", "RX", "RY", "RZ"), fix) if f]
        if not dofs:
            return
        audit.append({"rule": rule, "node": nid,
                      "coord": [round(c, 4) for c in node_map.get(nid, [0, 0, 0])],
                      "dofs": dofs, "reason": reason})
        rot_fixed_dofs.setdefault(nid, set()).update(d + 1 for d in range(3, 6) if fix[d])

    # -- local copies so the caller's dict is never touched -------------------
    nodes = [dict(n) for n in model["nodes"]]
    elements = [dict(e) for e in model["elements"]]
    supports = [dict(s) for s in model["supports"]]
    areas = [dict(a) for a in model.get("areas", [])]
    diaphragms = [dict(d) for d in model.get("diaphragms", [])]
    nodal_mass_json = model.get("nodal_mass", {})

    # -- node dedup ----------------------------------------------------------
    coord_to_nid, node_remap = {}, {}
    for n in nodes:
        x, y, z = n["coord"]
        key = (round(x / TOL) * TOL, round(y / TOL) * TOL, round(z / TOL) * TOL)
        coord_to_nid.setdefault(key, n["node_id"])
        node_remap[n["node_id"]] = coord_to_nid[key]

    dedup = set(node_remap.values())
    nodes = [n for n in nodes if n["node_id"] in dedup]

    for e in elements:
        e["node_i"] = node_remap[e["node_i"]]
        e["node_j"] = node_remap[e["node_j"]]
    for s in supports:
        s["node_id"] = node_remap[s["node_id"]]
    for a in areas:
        a["corners"] = [node_remap.get(c, c) for c in a["corners"]]
    for d in diaphragms:
        d["master"] = node_remap.get(d["master"], d["master"])
        d["slaves"] = [node_remap.get(n, n) for n in d["slaves"]]

    node_map = {n["node_id"]: n["coord"] for n in nodes}
    elements = [e for e in elements if e["node_i"] != e["node_j"]]

    # -- snap synthetic diaphragm masters onto the slave plane ----------------
    # A synthetic master sits at the floor MASS CENTRE; its z comes from the
    # storey elevation, which can differ from the actual framed-node plane by a
    # beam-axis offset (e.g. master z=5.5745 vs slaves z=5.72). rigidDiaphragm
    # needs coplanarity or it excludes every slave and the massive master floats
    # → rigid-body ~0 Hz modes. The master carries only mass and connects to no
    # element, so moving it in z is harmless. Do it before the node is created.
    _mmap = {n["node_id"]: n for n in nodes}
    for d in diaphragms:
        if not d.get("synthetic"):
            continue
        m = d["master"]
        szs = [node_map[x][2] for x in d["slaves"] if x in node_map]
        if m in node_map and szs:
            z_plane = max(set(szs), key=szs.count)
            if abs(node_map[m][2] - z_plane) > 1e-4:
                x, y, z0 = node_map[m]
                _mmap[m]["coord"] = [x, y, z_plane]
                node_map[m] = [x, y, z_plane]
                log(f"[ops_builder] {d.get('name','?')}: synthetic master {m} "
                    f"z {z0:.4f} → {z_plane:.4f} (snapped to slave plane)")

    # -- init ----------------------------------------------------------------
    ops.wipe()
    ops.model("BasicBuilder", "-ndm", 3, "-ndf", 6)

    for n in nodes:
        ops.node(n["node_id"], *n["coord"])

    # -- supports (+ optional springs from k_rot / k_trans) ------------------
    support_ids = {s["node_id"] for s in supports}
    spring_nodes = []
    sn, sm, se = _SPRING_NODE_BASE, _SPRING_MAT_BASE, _SPRING_ELE_BASE

    for s in supports:
        nid = s["node_id"]
        fix = [int(f) for f in s["fix"]]
        ops.fix(nid, *fix)

        specs = []
        k_tr = float(s.get("k_trans", 0.0) or 0.0)
        k_ro = float(s.get("k_rot", 0.0) or 0.0)
        # Per-DOF translational springs {"UX":k,"UY":k,"UZ":k} (support groups
        # in model updating). A map entry OVERRIDES the scalar k_trans on that
        # DOF; DOFs not in the map keep the scalar. Without a map: unchanged.
        kt_map = {str(a).upper(): float(b or 0.0)
                  for a, b in (s.get("k_trans_map") or {}).items()}
        if kt_map:
            by_k = {}
            for d, dn in enumerate(("UX", "UY", "UZ")):
                if fix[d] != 0:
                    continue
                kd = kt_map.get(dn, k_tr)
                if kd > 0:
                    by_k.setdefault(kd, []).append(d + 1)
            for kd, dirs in by_k.items():
                specs.append((kd, dirs))
        elif k_tr > 0:
            specs.append((k_tr, [d + 1 for d in range(0, 3) if fix[d] == 0]))
        if k_ro > 0:
            specs.append((k_ro, [d + 1 for d in range(3, 6) if fix[d] == 0]))
        # Per-DOF rotational springs {"RX":k,"RY":k,"RZ":k} for directional base
        # fixity (RX resists Y-bending, RY resists X-bending). Only DOFs the fix
        # leaves free get a spring; scalar k_rot above still applies to all free
        # rotational DOFs, so models without a map are unaffected.
        k_map = s.get("k_rot_map") or {}
        _ROT_DIR = {"RX": 4, "RY": 5, "RZ": 6}
        for dof_name, kd in k_map.items():
            kd = float(kd or 0.0)
            d = _ROT_DIR.get(str(dof_name).upper())
            if kd > 0 and d is not None and fix[d - 1] == 0:
                specs.append((kd, [d]))

        for k, dirs in specs:
            if not dirs:
                continue
            ops.node(sn, *node_map[nid])
            ops.fix(sn, 1, 1, 1, 1, 1, 1)
            ops.uniaxialMaterial("Elastic", sm, k)
            ops.element("zeroLength", se, sn, nid,
                        "-mat", *([sm] * len(dirs)), "-dir", *dirs)
            spring_nodes.append(sn)
            sn += 1
            sm += 1
            se += 1

    log(f"[ops_builder] {len(supports)} supports, {len(spring_nodes)} springs")

    # -- diaphragms ----------------------------------------------------------
    # rigidDiaphragm(perpDirn=3): the plane normal is Z. This forms true
    # rigid-body plan motion (translation + rotation about the master), unlike
    # equalDOF(1,2,6) which only equated nodal twist and never engaged the
    # bracing in torsion. Slaves must be coplanar with the master; any that are
    # not are excluded and logged rather than silently distorting the model.
    dia_ok = dia_err = 0
    for d in diaphragms:
        master = d["master"]
        zt = node_map[master][2] if master in node_map else None
        slaves = []
        for x in d["slaves"]:
            if x in support_ids or x == master or x not in node_map:
                continue
            if zt is not None and abs(node_map[x][2] - zt) > 1e-4:
                log(f"[ops_builder][WARN] {d.get('name','?')}: slave {x} off the "
                    f"master plane (dz={node_map[x][2]-zt:+.4f} m) — excluded")
                dia_err += 1
                continue
            slaves.append(x)
        if not slaves:
            continue
        try:
            ops.rigidDiaphragm(3, master, *slaves)
            dia_ok += len(slaves)
        except Exception as exc:
            dia_err += len(slaves)
            log(f"[ops_builder][ERROR] rigidDiaphragm failed for "
                f"{d.get('name','?')}: {exc}")
    log(f"[ops_builder] rigidDiaphragm(perpDirn=3): {dia_ok} slaves ok  "
        f"{dia_err} excluded/failed")

    diaphragm_node_ids = set()
    for d in diaphragms:
        diaphragm_node_ids.update(d["slaves"])
        diaphragm_node_ids.add(d["master"])

    # -- transforms ----------------------------------------------------------
    # One geomTransf per frame element, built in the element loop below: the
    # base vecxz (X for verticals, Z for the rest) rotated by the element's
    # section angle. No global TRANSF_* — orientation is per element, general.

    # -- truss materials -----------------------------------------------------
    truss_mat, mt = {}, _TRUSS_MAT_BASE
    for e in elements:
        if e.get("element_type") == "truss":
            E = e["E"]
            if E not in truss_mat:
                ops.uniaxialMaterial("Elastic", mt, E)
                truss_mat[E] = mt
                mt += 1

    # -- elements ------------------------------------------------------------
    n_truss = n_frame = n_rel = n_rel_other = 0
    n_by_model = {"reduced_I": 0, "release": 0, "spring": 0}
    rot_ok = set()          # nodes restrained in rotation by at least one member end
    end_springs = []
    en, em, ee = _END_NODE_BASE, _END_MAT_BASE, _END_ELE_BASE
    tt = 0   # running geomTransf tag (unique per frame element)
    for e in elements:
        ni, nj = e["node_i"], e["node_j"]
        eid = _eid(e["id"])

        if e.get("element_type") == "truss":
            ops.element("Truss", eid, ni, nj, e["Area"], truss_mat[e["E"]])
            n_truss += 1
            continue

        xi, yi, zi = node_map[ni]
        xj, yj, zj = node_map[nj]
        dz, dx, dy = abs(zj - zi), abs(xj - xi), abs(yj - yi)

        # per-element geomTransf: base vecxz rotated by the section angle
        ax = (xj - xi, yj - yi, zj - zi)
        L = math.sqrt(ax[0] ** 2 + ax[1] ** 2 + ax[2] ** 2) or 1.0
        k = (ax[0] / L, ax[1] / L, ax[2] / L)
        base = (1.0, 0.0, 0.0) if (dz > dx and dz > dy) else (0.0, 0.0, 1.0)
        vx, vy, vz = _rotate_about(k, base, float(e.get("angle", 0.0) or 0.0))
        tt += 1
        ops.geomTransf("Linear", tt, vx, vy, vz)
        transf = tt

        G = e["E"] / (2 * (1 + _poisson(e["material"])))

        rel = e.get("releases", {"i": [0] * 6, "j": [0] * 6})
        released = bool(rel["i"][4] or rel["i"][5] or rel["j"][4] or rel["j"][5])
        if any(rel["i"][:4]) or any(rel["j"][:4]):
            n_rel_other += 1
        mdl = er["model"] if er["forced"] else str(e.get("release_model") or er["model"])
        if mdl not in END_RELEASE_MODELS:
            raise ValueError(f"element {e['id']}: release_model {mdl!r}")

        if not released or mdl == "reduced_I":
            # per-element partial fixity (beam/brace_connection i_factor)
            # wins over the model-wide factor for released members
            f_el = None if er["forced"] else e.get("release_i_factor")
            f = ((float(f_el) if f_el is not None else release_i_factor)
                 if released else 1.0)
            if released:
                n_rel += 1
                n_by_model["reduced_I"] += 1
            ops.element("elasticBeamColumn", eid, ni, nj,
                        e["Area"], e["E"], G, e["J"],
                        e["I33"] * f, e["I22"] * f, transf)
            for nd in (ni, nj):
                rot_ok.add(nd)
            n_frame += 1
            continue

        # ---- release / spring: per end, per axis ----------------------------
        # local axes (OpenSees convention): x = i->j, y = vecxz x x, z = x x y
        xl = k
        yl = _unit(_cross((vx, vy, vz), xl))
        zl = _cross(xl, yl)
        E, I33, I22 = e["E"], e["I33"], e["I22"]     # Iy = I33, Iz = I22
        n_rel += 1
        n_by_model[mdl] += 1
        if mdl == "release":
            code_y = (1 if rel["i"][4] else 0) + (2 if rel["j"][4] else 0)
            code_z = (1 if rel["i"][5] else 0) + (2 if rel["j"][5] else 0)
            extra = []
            if code_y:
                extra += ["-releasey", code_y]
            if code_z:
                extra += ["-releasez", code_z]
            ops.element("elasticBeamColumn", eid, ni, nj,
                        e["Area"], E, G, e["J"], I33, I22, transf, *extra)
            for nd, r in ((ni, rel["i"]), (nj, rel["j"])):
                if not (r[4] and r[5]):
                    rot_ok.add(nd)
            n_frame += 1
            continue

        # spring: released end -> internal node + zeroLength (local axes)
        gamma = er["fixity"] if er["forced"] else e.get("fixity", er["fixity"])
        k_abs = er["k_rot"] if er["forced"] else e.get("k_rot", er["k_rot"])
        if gamma is None and k_abs is None:
            raise ValueError(f"element {e['id']}: end_release model 'spring' needs "
                             f"'fixity' (gamma) or 'k_rot'")
        ends = {}
        for end, nd, r in (("i", ni, rel["i"]), ("j", nj, rel["j"])):
            if not (r[4] or r[5]):
                ends[end] = nd
                rot_ok.add(nd)
                continue
            # spring stiffness per axis; unreleased axis -> rigid (penalty)
            kr_pen = PENALTY * 4.0 * E * max(I33, I22) / L
            kt_pen = PENALTY * E * e["Area"] / L
            ktor_pen = PENALTY * max(G * e["J"] / L, 4.0 * E * min(I33, I22) / L)
            ks = []
            for released_ax, I in ((r[4], I33), (r[5], I22)):
                if not released_ax:
                    ks.append(kr_pen)
                elif gamma is not None:
                    kk = fixity_to_k(gamma, E, I, L)
                    ks.append(kr_pen if math.isinf(kk) else kk)
                else:
                    ks.append(float(k_abs))
            if any(kk > 0 for kk in ks):
                rot_ok.add(nd)
            ops.node(en, *node_map[nd])
            mats = []
            for kk in (kt_pen, kt_pen, kt_pen, ktor_pen, ks[0], ks[1]):
                ops.uniaxialMaterial("Elastic", em, max(kk, 0.0))
                mats.append(em)
                em += 1
            ops.element("zeroLength", ee, nd, en, "-mat", *mats,
                        "-dir", 1, 2, 3, 4, 5, 6, "-orient", *xl, *yl)
            end_springs.append({"element": e["id"], "end": end, "node": nd,
                                "internal": en, "k_y": ks[0], "k_z": ks[1]})
            ends[end] = en
            en += 1
            ee += 1
        ops.element("elasticBeamColumn", eid, ends["i"], ends["j"],
                    e["Area"], E, G, e["J"], I33, I22, transf)
        n_frame += 1

    log(f"[ops_builder] {n_frame} frame  {n_truss} truss  ({n_rel} released, "
        f"factor={release_i_factor})"
        + (f"  end_release={er['model']}" + (" (forced)" if er["forced"] else "")
           + f" by model {dict(n_by_model)}"
           if er["model"] != "reduced_I" or n_by_model["release"] or n_by_model["spring"]
           else ""))
    if n_rel_other and (n_by_model["release"] or n_by_model["spring"]):
        log(f"[ops_builder] NOTE: {n_rel_other} elements carry translational/torsional "
            f"release flags — not honoured (bending RY/RZ only)")

    # -- truss-only nodes ----------------------------------------------------
    frame_nodes = {e["node_i"] for e in elements if e.get("element_type") == "frame"} | \
                  {e["node_j"] for e in elements if e.get("element_type") == "frame"}

    truss_only = []
    for n in nodes:
        nid = n["node_id"]
        if nid in support_ids or nid in diaphragm_node_ids or nid in frame_nodes:
            continue
        # UZ: pinned for modal (suppresses spurious vertical modes), FREE for
        # gravity (vertical load must reach ground). RX/RY/RZ always pinned —
        # a truss-only node has no rotational stiffness in any analysis.
        uz_fix = 0 if gravity else 1
        ops.fix(nid, 0, 0, uz_fix, 1, 1, 1)
        _audit("truss_only_node", nid, (0, 0, uz_fix, 1, 1, 1),
               "reached only by truss elements: no rotational stiffness"
               + ("" if gravity else "; UZ pinned for modal"))
        truss_only.append(nid)
    truss_only_set = set(truss_only)
    log(f"[ops_builder] truss-only nodes (UZ/RX/RY/RZ pinned): {len(truss_only)}")

    # -- synthetic diaphragm masters ----------------------------------------
    # A synthetic master (fea_basic Stage 3b) sits at the floor MASS CENTRE and
    # is attached to no element. It must exist as a node, be free in the floor
    # plane (UX,UY,RZ) and pinned out of plane (UZ,RX,RY). Its mass (incl. mrz)
    # is applied in the mass loop below.
    synthetic_masters = set()
    for d in diaphragms:
        if d.get("synthetic"):
            synthetic_masters.add(d["master"])
    for nid in synthetic_masters:
        if nid not in node_map:
            continue
        ops.fix(nid, 0, 0, 1, 1, 1, 0)
        _audit("synthetic_master", nid, (0, 0, 1, 1, 1, 0),
               "synthetic diaphragm master at the mass centre: attached to no "
               "element, free only in the floor plane")

    # -- mass ----------------------------------------------------------------
    # nodal_mass schema: {mx, my, mz, mrz}. mrz = rotational inertia about Z.
    # When mrz is present (synthetic masters), it is applied directly and the
    # legacy bounding-box Iz estimate below is skipped for that master.
    mass_applied = 0
    mrz_from_json = {}   # master_nid -> True if mrz supplied
    # In gravity mode the modal lumped mass is NOT applied: static_basic builds
    # its own physical gravity loads (element self-weight + floor area loads on
    # real nodes) and does not want mass concentrated at the massless synthetic
    # masters. Skipping it here leaves a pure stiffness model for the static
    # load path.
    for nid_str, m in ({} if gravity else nodal_mass_json).items():
        nid = node_remap.get(int(nid_str), int(nid_str))
        if nid in support_ids or nid in truss_only_set:
            continue
        mx, my, mz = m["mx"], m["my"], m["mz"]
        mrz = float(m.get("mrz", 0.0) or 0.0)
        if mx > 0 or my > 0 or mz > 0 or mrz > 0:
            ops.mass(nid, mx, my, mz, 0.0, 0.0, mrz)
            mass_applied += 1
            if mrz > 0:
                mrz_from_json[nid] = True

    for nid in truss_only_set:
        try:
            ops.mass(nid, 1e-12, 1e-12, 1e-12, 0.0, 0.0, 0.0)
        except Exception:
            pass

    # -- pin zero-mass diaphragm nodes ---------------------------------------
    mass_node_ids = {node_remap.get(int(k), int(k)) for k in nodal_mass_json}
    pinned_zero_mass = 0
    for n in nodes:
        nid = n["node_id"]
        if nid in support_ids or nid in synthetic_masters:
            continue
        if nid in diaphragm_node_ids and nid not in mass_node_ids:
            fuz, frx, fry = FLOOR_NODE_RULES[ac["massless_floor_nodes"]]
            fuz = 0 if gravity else fuz
            if fuz or frx or fry:
                ops.fix(nid, 0, 0, fuz, frx, fry, 0)
                _audit("massless_floor_node", nid, (0, 0, fuz, frx, fry, 0),
                       f"diaphragm node without nodal mass "
                       f"(auto_constraints.massless_floor_nodes={ac['massless_floor_nodes']})")
                pinned_zero_mass += 1
    _fl = {"pin": "UZ/RX/RY", "pin_uz": "UZ", "pin_rot": "RX/RY", "free": "none"}
    log(f"[ops_builder] zero-mass floor nodes ({_fl[ac['massless_floor_nodes']]} pinned"
        + ("" if ac["massless_floor_nodes"] == "pin" else
           f", massless_floor_nodes={ac['massless_floor_nodes']}")
        + f"): {pinned_zero_mass}")

    # -- rotational stabilisers (release / spring only) ----------------------
    # A frame node that no member restrains in rotation (all its member ends
    # released in bending) has a singular rotational stiffness. Give it tiny
    # springs to ground; physically negligible, logged.
    stabilised = []
    if n_by_model["release"] or n_by_model["spring"]:
        kmin = {}
        for e in elements:
            if e.get("element_type") == "truss":
                continue
            Lr = math.dist(node_map[e["node_i"]], node_map[e["node_j"]]) or 1.0
            kk = 4.0 * e["E"] * min(e["I33"], e["I22"]) / Lr
            for nd in (e["node_i"], e["node_j"]):
                kmin[nd] = min(kmin.get(nd, kk), kk)
        sup_fix = {s["node_id"]: {d + 1 for d in range(3, 6) if int(s["fix"][d])}
                   for s in supports}
        slave_ids = set()
        for d in diaphragms:
            slave_ids.update(d["slaves"])
        for nd in sorted(kmin):
            if nd in rot_ok:
                continue
            done = sup_fix.get(nd, set()) | rot_fixed_dofs.get(nd, set())
            if nd in slave_ids:
                done = done | {6}                  # RZ tied to the diaphragm master
            dirs = [d for d in (4, 5, 6) if d not in done]
            if not dirs:
                continue
            ops.node(en, *node_map[nd])
            ops.fix(en, 1, 1, 1, 1, 1, 1)
            ops.uniaxialMaterial("Elastic", em, STAB_FACTOR * kmin[nd])
            ops.element("zeroLength", ee, en, nd, "-mat", *([em] * len(dirs)), "-dir", *dirs)
            stabilised.append(nd)
            audit.append({"rule": "rotational_stabiliser", "node": nd,
                          "coord": [round(c, 4) for c in node_map[nd]],
                          "dofs": [("RX", "RY", "RZ")[d - 4] for d in dirs],
                          "reason": f"no member restrains rotation (end_release "
                                    f"{er['model']}); spring {STAB_FACTOR:g} x min 4EI/L"})
            en += 1
            em += 1
            ee += 1
        log(f"[ops_builder] rotational stabilisers (no member restrains rotation): "
            f"{len(stabilised)} nodes" + (f" {stabilised[:10]}" if stabilised else ""))


    # -- floor rotational inertia -------------------------------------------
    # For synthetic masters, mrz was already applied from nodal_mass above —
    # skip the bounding-box estimate so we neither overwrite Izz nor re-apply
    # the master's translational mass.
    for d in diaphragms:
        master = d["master"]
        if master in mrz_from_json:
            log(f"[ops_builder]   {d.get('name','?')} master={master} "
                f"Izz from fea_basic (mrz), bbox estimate skipped")
            continue
        all_nids = [master] + d["slaves"]

        M_floor = 0.0
        for nid_orig, m in nodal_mass_json.items():
            if node_remap.get(int(nid_orig), int(nid_orig)) in all_nids:
                M_floor += m.get("mx", 0.0)

        xs = [node_map[n][0] for n in all_nids if n in node_map]
        ys = [node_map[n][1] for n in all_nids if n in node_map]
        Lx = (max(xs) - min(xs)) if xs else 1.0
        Ly = (max(ys) - min(ys)) if ys else 1.0
        Iz = M_floor * (Lx ** 2 + Ly ** 2) / 12.0

        mm = {}
        for nid_orig, m in nodal_mass_json.items():
            if node_remap.get(int(nid_orig), int(nid_orig)) == master:
                mm = m
                break
        ops.mass(master, mm.get("mx", 0.0), mm.get("my", 0.0), mm.get("mz", 0.0),
                 0.0, 0.0, Iz)
        log(f"[ops_builder]   {d.get('name','?')} master={master} "
            f"M={M_floor:.0f} kg Iz={Iz:.0f} kg·m²")

    total_mass = sum(m["mx"] for m in nodal_mass_json.values())

    return {
        "nodes": nodes,
        "node_map": node_map,
        "node_remap": node_remap,
        "elements": elements,
        "supports": supports,
        "diaphragms": diaphragms,
        "support_ids": support_ids,
        "truss_only_nodes": truss_only,
        "pinned_zero_mass": pinned_zero_mass,
        "mass_applied": mass_applied,
        "total_mass": total_mass,
        "spring_nodes": spring_nodes,
        "end_release": {k: v for k, v in er.items()},
        "end_springs": end_springs,
        "stabilised_nodes": stabilised,
        "auto_constraints": audit,
        "constraint_settings": ac,
    }


# ---------------------------------------------------------------------------
def eigen(num_modes: int, verbose: bool = False):
    """
    Run eigen with the frozen solver fallback. Returns (freqs_hz, solver_name).
    Non-positive eigenvalues are reported as 0.0 Hz, as in modal_basic.py.
    """
    log = print if verbose else (lambda *a, **k: None)

    # -- analysis setup ------------------------------------------------------
    # MUST be here, not in the caller. Diaphragms are rigidDiaphragm multipoint
    # constraints and the OpenSees default (Plain) handler does NOT enforce
    # them: the model still solves, silently, without any rigid diaphragm.
    # Keeping this inside eigen() makes it impossible for a caller to forget.
    ops.constraints("Transformation")
    ops.numberer("RCM")
    ops.system("BandGeneral")
    ops.algorithm("Linear")
    ops.integrator("LoadControl", 0.0)
    ops.analysis("Static")

    last = None
    for solver in ("-genBandArpack", "-fullGenLapack"):
        try:
            vals = ops.eigen(solver, num_modes)
            if vals is None:
                raise RuntimeError(f"{solver} returned None")
            vals = list(vals)
            freqs = [0.0 if v <= 0 else math.sqrt(v) / (2 * math.pi) for v in vals]
            log(f"[ops_builder] eigen solver used: {solver}")
            return freqs, solver
        except Exception as exc:
            last = exc
            log(f"[ops_builder] eigen failed: {solver} — {exc}")
            try:
                ops.wipeAnalysis()
            except Exception:
                pass
    raise RuntimeError(f"all eigen solvers failed for {num_modes} modes: {last}")
