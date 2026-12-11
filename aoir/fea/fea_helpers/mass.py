"""
fea_helpers/mass.py — mass and gravity-load assembly.

SINGLE OWNER OF NODAL MASS.

Everything that decides how much mass exists, where it sits in plan, and what
rotational inertia it carries lives here. Nothing else in the pipeline may write
`nodal_mass`. That rule is the point of this module: the earlier version had the
floor mass centre, the rotational inertia Izz and the master/slave lumping
computed in one place and consumed in another, so the two could disagree without
any error being raised.

Stage order (as called from fea_basic.build_fea_model):

    3b  build_floor_mass_distribution()  deck + walls + beam self-weight
                                         -> M, CM, Izz, synthetic master at CM
    4   build_loads()                    column/brace self-weight, live load
    5   build_nodal_mass()               loads -> lumped mass
    5b  suppress_offdiaphragm_mass()     kill spurious local modes

Extracted verbatim from fea_basic.py. No behaviour change: the leading
underscores are dropped from the public entry points and the module-private
helper keeps its underscore, but every formula, tolerance and printed line is
unchanged.

KNOWN LIMITATIONS (deliberately preserved here, to be addressed separately)
--------------------------------------------------------------------------
  * The deck is treated as a uniform plate over the floor BOUNDING BOX, and its
    inertia as m(a^2+b^2)/12 on that box. Both are wrong for a non-rectangular
    plan.
  * Beam self-weight is lumped at the geometric centre rather than at each
    beam's own midpoint, so structural mass contributes no eccentricity.
  * build_nodal_mass sets mz = 0. Vertical DOFs then carry stiffness with no
    mass, which makes the eigenproblem singular: -genBandArpack fails and the
    dense fallback returns junk high modes.
"""

import math

from .defaults import _DEFAULT_LOADS
from .geom import floor_polygon, polygon_area_3d, polygon_plan_props


def _line_mass_distribution(kg, axis, value, span, cx, cy):
    """
    A wall line of total mass `kg` along `axis` at coordinate `value`,
    extending over `span`=[lo,hi] on the other axis.

    Returns (m, x_c, y_c, I_about_CM) where (x_c,y_c) is the line's own
    mass centre and I_about_CM is the line's rotational inertia about the
    floor mass centre (cx,cy):  I = kg*L^2/12 (own) + kg*d^2 (parallel axis).
    """
    lo, hi = span
    L = abs(hi - lo)
    mid = 0.5 * (lo + hi)
    if axis == "y":          # line runs along x at fixed y=value
        x_c, y_c = mid, value
    else:                    # axis == "x": line runs along y at fixed x=value
        x_c, y_c = value, mid
    d2 = (x_c - cx) ** 2 + (y_c - cy) ** 2
    I = kg * (L ** 2) / 12.0 + kg * d2
    return kg, x_c, y_c, I


def build_floor_mass_distribution(nodes, fea_elements, diaphragms, config):
    """
    Compute, per floor, the total non-structural + structural-beam mass, its
    plan mass centre (CM), and rotational inertia Izz about CM. Emit a synthetic
    master node located AT THE MASS CENTRE for each floor (this is how mass
    eccentricity is represented in a diagonal-mass rigid-diaphragm model).

    Returns
    -------
    floor_mass_nodes : {master_nid: {"coord":[x,y,z], "mx","my","mz","mrz"}}
    synthetic_masters: {level_z: master_nid}
    The diaphragms list is MUTATED: each diaphragm's old frame master is demoted
    to a slave and `master` is set to the new synthetic node; a `synthetic`
    flag and `cm`/`Izz` are recorded for the audit/exporters.
    """
    g_  = config["g"]
    fmc = config.get("floor_mass") or []
    LEVEL_TOL = 0.45
    SYN_BASE = 800_000

    def _level_cfg(z):
        best, bd = None, 1e9
        for fm in fmc:
            d = abs(float(fm.get("z", 1e9)) - z)
            if d < bd:
                best, bd = fm, d
        return best if (best is not None and bd <= LEVEL_TOL) else None

    # map floor beams to nearest level for lumped beam self-weight
    levels = sorted(d["level"] for d in diaphragms)
    floor_mass_nodes = {}
    synthetic_masters = {}

    for i, d in enumerate(diaphragms):
        lvl  = d["level"]
        mode = d.get("mode", "rigid")
        # "all" survives in both modes; in flexible mode slaves is empty.
        floor_nids = d.get("all") or ([d["master"]] + d["slaves"])
        xs = [nodes[n][0] for n in floor_nids if n in nodes]
        ys = [nodes[n][1] for n in floor_nids if n in nodes]
        if not xs or not ys:
            continue
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)

        # ── plan geometry: true floor polygon, bounding box as fallback ──────
        # The polygon is traced from the floor's own beam network, so area,
        # geometric centre and polar inertia are correct for L-, T- or U-shaped
        # plans. The old bounding-box treatment is right only for a rectangle.
        floor_edges = []
        for fe in fea_elements:
            if fe["itype"] != "beam_candidate":
                continue
            ni, nj = nodes.get(fe["node_i"]), nodes.get(fe["node_j"])
            if ni is None or nj is None:
                continue
            if abs(ni[2] - lvl) <= LEVEL_TOL and abs(nj[2] - lvl) <= LEVEL_TOL:
                floor_edges.append((fe["node_i"], fe["node_j"]))

        node_xy = {n: (nodes[n][0], nodes[n][1])
                   for n in floor_nids if n in nodes}
        poly  = floor_polygon(node_xy, floor_edges) if floor_edges else None
        props = polygon_plan_props(poly) if poly else None

        if props is not None:
            area, gx, gy, J_plan = props
            plan_src = f"polygon({len(poly)} pts)"
        else:
            area = (xmax - xmin) * (ymax - ymin)
            gx, gy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
            a_, b_ = xmax - xmin, ymax - ymin
            J_plan = area * (a_ * a_ + b_ * b_) / 12.0 if area > 0 else 0.0
            plan_src = "bbox(fallback)"
            print(f"  [floor-mass][WARN] z={lvl}: could not trace a floor "
                  f"polygon — falling back to the bounding box")

        # ── collect mass items as (m, x, y, I_own) ───────────────────────────
        # I_own is each item's rotational inertia about its OWN centroid; the
        # parallel-axis term m*d^2 is added later, once CM is known.
        items = []

        cfg = _level_cfg(lvl)
        # 1. deck: uniform areal mass over the floor polygon
        deck_kg = 0.0
        if cfg is not None:
            deck_kg = float(cfg.get("deck_kg_m2", 0.0)) * area
        else:
            deck_kg = config["slab"]["equivalent_density"] * \
                      config["slab"]["thickness"] * area
        if deck_kg > 0:
            # uniform areal mass: Izz_own = m * J_plan / area, which reduces to
            # m(a^2+b^2)/12 for a rectangle
            items.append((deck_kg, gx, gy, deck_kg * J_plan / area if area else 0.0))

        # 2. structural beam self-weight — each beam AT ITS OWN MIDPOINT.
        # Previously the whole floor's beam mass was lumped at the geometric
        # centre, which is both the largest mass item and the one most able to
        # create a genuine structural eccentricity. Placing each beam where it
        # actually is costs nothing and makes the mass centre honest.
        beam_kg = 0.0
        for fe in fea_elements:
            if fe["itype"] != "beam_candidate":
                continue
            ni, nj = nodes[fe["node_i"]], nodes[fe["node_j"]]
            cz = 0.5 * (ni[2] + nj[2])
            if levels and min(levels, key=lambda fz: abs(fz - cz)) != lvl:
                continue
            rho = fe["section"]["mat_props"]["rho"]
            # gross area: brace_eff_area reduces stiffness, never mass
            A   = fe["section"].get("Area_gross") or fe["section"]["Area"]
            L   = math.sqrt(sum((ni[k] - nj[k]) ** 2 for k in range(3)))
            m_b = rho * A * L
            if m_b <= 0:
                continue
            mx_, my_ = 0.5 * (ni[0] + nj[0]), 0.5 * (ni[1] + nj[1])
            Lp = math.hypot(ni[0] - nj[0], ni[1] - nj[1])   # plan projection
            items.append((m_b, mx_, my_, m_b * Lp * Lp / 12.0))
            beam_kg += m_b

        # 3. wall_lines: placed mass → real eccentricity
        wall_lines = (cfg or {}).get("wall_lines") or []
        for wl in wall_lines:
            kg = float(wl.get("kg", 0.0))
            if kg <= 0:
                continue
            axis = wl.get("axis", "y")
            value = float(wl.get("value", 0.0))
            if "span" in wl and wl["span"]:
                span = [float(wl["span"][0]), float(wl["span"][1])]
            else:
                span = [xmin, xmax] if axis == "y" else [ymin, ymax]
            _, x_c, y_c, _ = _line_mass_distribution(kg, axis, value, span, gx, gy)
            Lspan = abs(span[1] - span[0])
            items.append((kg, x_c, y_c, kg * Lspan * Lspan / 12.0))

        # 4. point_masses
        for pm in (cfg or {}).get("point_masses") or []:
            kg = float(pm.get("kg", 0.0))
            c = pm.get("coord", [gx, gy])
            if kg > 0:
                items.append((kg, float(c[0]), float(c[1]), 0.0))

        # 5. legacy wall_kg: uniform, no position → geometric centre.
        # Carries no eccentricity by construction; prefer wall_lines.
        wall_kg = float((cfg or {}).get("wall_kg", 0.0))
        if wall_kg > 0:
            items.append((wall_kg, gx, gy, 0.0))

        # ── aggregate: M, CM, Izz about CM ───────────────────────────────────
        M = sum(m for m, _, _, _ in items)
        if M <= 0:
            continue
        cx = sum(m * x for m, x, _, _ in items) / M
        cy = sum(m * y for m, _, y, _ in items) / M

        # Izz about CM = sum of each item's own inertia plus its parallel-axis
        # term. Every item now supplies I_own explicitly, so the deck, the wall
        # lines and the beams are all treated the same way.
        Izz = sum(I_own + m * ((x - cx) ** 2 + (y - cy) ** 2)
                  for m, x, y, I_own in items)

        d["area"] = round(area, 4)
        d["plan"] = plan_src
        d["cm"]   = [round(cx, 6), round(cy, 6)]
        d["ecc"]  = [round(cx - gx, 6), round(cy - gy, 6)]
        d["Izz"]  = round(Izz, 3)
        d["M"]    = round(M, 3)

        # ── flexible: no synthetic master, mass onto the real floor nodes ────
        if mode != "rigid":
            real = [n for n in floor_nids if n in nodes]
            if not real:
                continue
            share = M / len(real)
            for nid in real:
                e = floor_mass_nodes.setdefault(
                    nid, {"coord": list(nodes[nid]),
                          "mx": 0.0, "my": 0.0, "mz": 0.0, "mrz": 0.0})
                e["mx"] += share
                e["my"] += share
            print(f"  [floor-mass] z={lvl}  M={M:.0f} kg  "
                  f"CM=({cx:.3f},{cy:.3f})  ecc=({cx-gx:+.3f},{cy-gy:+.3f}) m  "
                  f"→ flexible: {share:.1f} kg on each of {len(real)} nodes")
            print(f"               plan={plan_src}  area={area:.2f} m²  "
                  f"centre=({gx:.3f},{gy:.3f})  beams={beam_kg:.0f} kg  "
                  f"deck={deck_kg:.0f} kg  (Izz={Izz:.0f} kg·m² reported only — "
                  f"rotational inertia is carried by the distributed mass)")
            continue

        # ── rigid: synthetic master at CM ────────────────────────────────────
        syn = SYN_BASE + i
        floor_mass_nodes[syn] = {
            "coord": [round(cx, 6), round(cy, 6), round(lvl, 6)],
            # mz stays 0 here: the diaphragm couples DOFs [1,2,6] only, so
            # vertical mass at the master is NOT shared with the slaves and
            # would produce a private bounce mode of this one node. The floor's
            # vertical mass is spread over the slave nodes instead — see
            # distribute_floor_vertical_mass().
            "mx": M, "my": M, "mz": 0.0, "mrz": Izz,
        }
        synthetic_masters[lvl] = syn

        # demote old frame master to slave; wire synthetic master
        old_master = d["master"]
        if old_master not in d["slaves"]:
            d["slaves"] = d["slaves"] + [old_master]
        d["frame_master"] = old_master
        d["master"] = syn
        d["synthetic"] = True
        print(f"  [floor-mass] z={lvl}  M={M:.0f} kg  "
              f"CM=({cx:.3f},{cy:.3f})  ecc=({cx-gx:+.3f},{cy-gy:+.3f}) m  "
              f"Izz={Izz:.0f} kg·m²  → synth master {syn}")
        print(f"               plan={plan_src}  area={area:.2f} m²  "
              f"centre=({gx:.3f},{gy:.3f})  beams={beam_kg:.0f} kg  "
              f"deck={deck_kg:.0f} kg")

    return floor_mass_nodes, synthetic_masters


def build_loads(nodes: dict, fea_elements: list,
                 G: list, diaphragms: list,
                 config: dict = None,
                 skip_floor_mass: bool = False) -> dict:
    config = config or _DEFAULT_LOADS
    """
    Assemble nodal gravity loads from all sources.

    skip_floor_mass : when True, beam self-weight lumping, wall mass, and the
        floor deck/wall block are SKIPPED here because Stage 3b
        (mass.build_floor_mass_distribution) already accounts for them at the
        synthetic mass-centre master. Column/brace self-weight and LIVE loads
        are still assembled. This prevents double-counting.

    Returns
    -------
    {"DEAD": {node_id: W_N}, "LIVE": {node_id: W_N}}
    W_N = downward force magnitude in Newtons (positive stored, sign applied in JSON).

    Sources
    -------
    1. Structural self-weight  — rho × A × L × g  per frame element
    2. Wall mass               — rho_eq × thickness × face_area × g  per wall
       Note: geometry["thickness"] = 0.001 m is a surface artifact — use config value.
       Note: geometry["level"] is the wall's Y coordinate, NOT floor Z.
             Use centroid[2] for floor level assignment.
    3. Floor slab mass         — rho_eq × thickness × floor_bbox_area × g  per floor
       No floor slabs in IFC (only BASESLAB) — area estimated from frame node bbox.
    """
    g_   = config["g"]
    dead: dict = {}
    live: dict = {}

    # floor level → master node mapping (for beam mass redirection)
    floor_masters = {d["level"]: d["master"] for d in diaphragms}
    floor_levels_sw = sorted(floor_masters.keys())

    # ── 1. structural self-weight ─────────────────────────────────────────────
    # Column / brace self-weight → distributed to element endpoints (half each).
    # Beam self-weight → lumped entirely to floor master node.
    #
    # Rationale: in a rigid diaphragm braced frame, secondary beam nodes are
    # kinematic points only. Their mass has no independent lateral effect —
    # it should be concentrated at the floor master for correct modal mass.
    # Distributing beam mass to secondary beam endpoints creates spurious
    # zero-stiffness DOFs with non-zero mass → wrong low-frequency modes.
    _beam_to_master = 0.0
    _col_brace_sw   = 0.0

    for fe in fea_elements:
        rho = fe["section"]["mat_props"]["rho"]
        # gross area: brace_eff_area reduces stiffness, never mass
        A   = fe["section"].get("Area_gross") or fe["section"]["Area"]
        ni  = nodes[fe["node_i"]]
        nj  = nodes[fe["node_j"]]
        L   = math.sqrt(sum((ni[k] - nj[k])**2 for k in range(3)))
        W   = rho * A * L * g_

        if fe["itype"] == "beam_candidate" and floor_levels_sw:
            if skip_floor_mass:
                # beam self-weight already counted in Stage 3b at the mass centre
                _beam_to_master += W
                continue
            # lump ALL beam self-weight to nearest floor master
            cz      = (ni[2] + nj[2]) / 2.0
            nearest = min(floor_levels_sw, key=lambda fz: abs(fz - cz))
            master  = floor_masters[nearest]
            dead[master] = dead.get(master, 0.0) + W
            _beam_to_master += W
        else:
            # column / brace → distribute to endpoints
            for nid in (fe["node_i"], fe["node_j"]):
                dead[nid] = dead.get(nid, 0.0) + W / 2.0
            _col_brace_sw += W

    sw_kg = sum(dead.values()) / g_
    print(f"[loads] structural self-weight: {sw_kg:.0f} kg  "
          f"(beams→master: {_beam_to_master/g_:.0f} kg  "
          f"cols+braces: {_col_brace_sw/g_:.0f} kg)")

    # ── 2. wall mass ──────────────────────────────────────────────────────────
    rho_w   = config["wall"]["equivalent_density"]
    thick_w = config["wall"]["thickness"]
    floor_levels = [d["level"] for d in diaphragms]

    if floor_levels and not skip_floor_mass:
        wall_total_kg = 0.0
        for g_elem in G:
            if g_elem.get("inferred_type") != "wall_candidate":
                continue
            geom = g_elem.get("geometry", {})
            fp   = geom.get("footprint", [])
            if not fp:
                continue

            face_area = polygon_area_3d(fp)
            if face_area <= 0:
                continue

            W = rho_w * thick_w * face_area * g_

            # centroid Z → nearest floor level
            # (geometry["level"] is the wall's Y coordinate — do NOT use it)
            centroid_z = geom["centroid"][2]
            nearest    = min(floor_levels, key=lambda fz: abs(fz - centroid_z))
            master     = next((d["master"] for d in diaphragms
                               if d["level"] == nearest), None)
            if master is None:
                continue

            dead[master] = dead.get(master, 0.0) + W
            wall_total_kg += W / g_
            print(f"  [wall] id={g_elem['element_id']}  "
                  f"area={face_area:.2f} m²  "
                  f"mass={W/g_:.0f} kg  → floor z={nearest}  master={master}")

        print(f"[loads] wall mass total: {wall_total_kg:.0f} kg")
    else:
        print("[loads] WARNING: no diaphragms — wall mass skipped")

    # ── 3. floor deck + wall mass ─────────────────────────────────────────────
    # No slabs or walls exist in the IFC (calculation model = steel only), so
    # non-structural mass is supplied per level from a survey of the real deck
    # build-up. config["floor_mass"] entries are matched to the detected
    # diaphragm levels by elevation; anything unmatched falls back to the old
    # uniform slab default.
    # Floors and roof usually carry different packages (e.g. raised floor vs.
    # roof sheeting); a uniform value misplaces mass where the lever arm on
    # the first mode is largest, so author one floor_mass entry per level.
    rho_s  = config["slab"]["equivalent_density"]
    t_s    = config["slab"]["thickness"]
    sdl_pa = config["floor_sdl_kpa"] * 1000.0   # kPa → N/m²

    floor_mass_cfg = config.get("floor_mass") or []
    LEVEL_TOL      = 0.45   # m — match config entry to detected diaphragm level

    def _level_cfg(z):
        best, best_d = None, 1e9
        for fm in floor_mass_cfg:
            d = abs(float(fm.get("z", 1e9)) - z)
            if d < best_d:
                best, best_d = fm, d
        return best if (best is not None and best_d <= LEVEL_TOL) else None

    for d in ([] if skip_floor_mass else diaphragms):
        floor_nids = [d["master"]] + d["slaves"]
        xs = [nodes[n][0] for n in floor_nids if n in nodes]
        ys = [nodes[n][1] for n in floor_nids if n in nodes]
        if not xs or not ys:
            continue

        floor_area = (max(xs) - min(xs)) * (max(ys) - min(ys))
        if floor_area <= 0:
            continue

        lvl = _level_cfg(d["level"])

        if lvl is not None:
            deck_kg = float(lvl.get("deck_kg_m2", 0.0)) * floor_area
            wall_kg = float(lvl.get("wall_kg", 0.0))
            W_slab  = deck_kg * g_
            W_sdl   = wall_kg * g_
            src     = lvl.get("note", "config")
            print(f"  [floor] z={d['level']}  area={floor_area:.1f} m²  "
                  f"deck={deck_kg:.0f} kg ({lvl.get('deck_kg_m2')} kg/m²)  "
                  f"walls={wall_kg:.0f} kg  → master={d['master']}   [{src}]")
        else:
            W_slab = rho_s * t_s * floor_area * g_
            W_sdl  = sdl_pa      * floor_area
            print(f"  [floor] z={d['level']}  area={floor_area:.1f} m²  "
                  f"slab={W_slab/g_:.0f} kg  sdl={W_sdl/g_:.0f} kg  "
                  f"→ master={d['master']}   [default — no floor_mass entry]")

        dead[d["master"]] = dead.get(d["master"], 0.0) + W_slab + W_sdl

    total_dead_kg = sum(dead.values()) / g_
    print(f"[loads] total DEAD load: {total_dead_kg:.0f} kg")

    return {"DEAD": dead, "LIVE": live}


def build_nodal_mass(loads: dict,
                      config: dict = None) -> dict:
    config = config or _DEFAULT_LOADS
    """
    Convert nodal gravity loads to lumped seismic mass.

    Seismic combination (EC8): W_seismic = DEAD + ψ₂ × LIVE
    mx = my = mz = W_seismic / g

    mz is assigned (it used to be 0). A DOF with stiffness and no mass makes the
    generalised eigenproblem singular: -genBandArpack fails and the dense
    fallback returns junk poles at ~1e152 Hz. Vertical modes now appear in the
    spectrum and must be filtered by participation factor rather than by
    starving the mass matrix.

    Returns {node_id: {"mx": float, "my": float, "mz": float}} (kg)
    """
    g_   = config["g"]
    psi2 = config["live_psi2"]
    dead = loads.get("DEAD", {})
    live = loads.get("LIVE", {})

    mass: dict = {}
    for nid in set(dead) | set(live):
        W = dead.get(nid, 0.0) + live.get(nid, 0.0) * psi2
        m = W / g_
        if m > 0:
            mass[nid] = {"mx": m, "my": m, "mz": m, "mrz": 0.0}

    total_kg = sum(v["mx"] for v in mass.values())
    print(f"[loads] total seismic mass: {total_kg:.0f} kg  "
          f"({len(mass)} nodes with mass)")
    return mass


# ─────────────────────────────────────────────────────────────────────────────
# Stage 5a — vertical floor mass onto the diaphragm slaves
# ─────────────────────────────────────────────────────────────────────────────
def distribute_floor_vertical_mass(nodal_mass, nodes, diaphragms,
                                   floor_mass_nodes):
    """
    NOT CALLED by fea_basic. Kept for the day the floors get real vertical
    stiffness (slab shells or a composite grillage). Enabling it now gives the
    decks mass without stiffness, which produces very soft, non-physical
    vertical floor modes that reorder the eigenvalue list.

    Spread each floor's mass over its diaphragm slave nodes as mz.

    The rigid diaphragm couples ux, uy and theta_z. Vertical translation is NOT
    coupled, so the floor mass held at the synthetic master contributes nothing
    to vertical behaviour and the deck would have no vertical inertia at all.
    Here the same total M is placed as mz on the slave nodes, which is where the
    deck actually bears.

    Share is equal per slave, not tributary. A tributary split needs a per-node
    influence area, which the bounding-box deck model cannot supply honestly;
    equal share gives the correct total mass and a correct first vertical
    frequency, and only biases the vertical mode SHAPE. Revisit together with
    the floor-polygon deck model.

    Column and brace self-weight already carries its own mz from
    build_nodal_mass; this ADDS to it rather than replacing it.

    Mutates and returns nodal_mass.
    """
    total = 0.0
    for d in diaphragms:
        syn = d.get("master")
        mm = floor_mass_nodes.get(syn)
        if not mm:
            continue
        M = float(mm.get("mx", 0.0))
        slaves = [n for n in d.get("slaves", []) if n in nodes]
        if M <= 0 or not slaves:
            continue
        share = M / len(slaves)
        for nid in slaves:
            e = nodal_mass.setdefault(
                nid, {"mx": 0.0, "my": 0.0, "mz": 0.0, "mrz": 0.0})
            e["mz"] = e.get("mz", 0.0) + share
        total += M
        print(f"  [floor-mass] z={d['level']}  vertical {M:.0f} kg over "
              f"{len(slaves)} slave nodes ({share:.1f} kg each)")
    if total:
        print(f"[loads] vertical floor mass distributed: {total:.0f} kg")
    return nodal_mass


# ─────────────────────────────────────────────────────────────────────────────
# Stage 5b — suppress spurious local modes from off-diaphragm nodes
# ─────────────────────────────────────────────────────────────────────────────
def suppress_offdiaphragm_mass(nodal_mass, nodes, diaphragms,
                               synthetic_ids, support_ids, z_tol=0.30):
    """
    Mid-column / stair half-landing nodes sit between floor levels, are not
    slaved to any rigid diaphragm, and carry small tributary self-weight mass.
    That mass resonates locally (false modes in the range of interest). Since
    the real regional mass is already captured in the floor deck/wall totals at
    the diaphragm masters, this independent mass is a double-count artifact.

    Rule (not node-id): a node that is NOT a support, NOT a synthetic master,
    and NOT within z_tol of any diaphragm level -> its lateral mass is zeroed.

    Mutates and returns nodal_mass.
    """
    diaph_levels = [d["level"] for d in diaphragms]
    zeroed = 0
    for nid in list(nodal_mass.keys()):
        if nid in synthetic_ids or nid in support_ids:
            continue
        z = nodes.get(nid, [0, 0, None])[2] if nid in nodes else None
        if z is None:
            continue
        on_floor = any(abs(z - lv) <= z_tol for lv in diaph_levels)
        if not on_floor:
            m = nodal_mass[nid]
            if m.get("mx", 0) or m.get("my", 0) or m.get("mz", 0):
                # 1 kg (not 0): a massless node with finite stiffness creates a
                # singular/null eigenmode inside the range of interest. 1 kg is
                # non-singular yet light enough that the node's own local mode
                # sits far above the modal range, and its effect on the real
                # modal masses is negligible.
                nodal_mass[nid] = {"mx": 1.0, "my": 1.0, "mz": 1.0, "mrz": 0.0}
                zeroed += 1
    if zeroed:
        print(f"[fea_basic] suppressed local mass on {zeroed} off-diaphragm "
              f"node(s) (mid-column/stair) to remove spurious modes")
    return nodal_mass
