"""
view_fea.py — FEA Model Viewer (vedo)
Reads  : <case>/data/fea/fea_basic.json
         <case>/data/ao_ir_refined/attributes.json   (for section local_axis_angle)
         data/sections/*.json                      (for true profile outlines)
Shows  : interactive 3D FEA model

Colors by element type:
  blue   → beam
  green  → column
  orange → brace/truss

Symbols:
  triangles → fixed supports
  circles   → pinned supports
  yellow    → diaphragm master nodes
  cyan      → diaphragm slave nodes

Section overlay (key 'x' cycles: off → MODEL → INTENDED → off):
  True cross-section swept along each frame element. The profile is identified
  by matching the element's own Area / I33 / I22 against the section databases
  (the element's constants came FROM those tables, so the match is exact — it
  does not depend on names, references, or the resolve logic). I-shape for
  HEA/HEB/IPE, channel for UPN, L for angles, tube for CHS/HSS, and a
  stiffness-equivalent rectangle as a fallback for unmatched sections.

  Orientation uses the same base local frame ops_builder builds:
    MODEL    — angle forced to 0 = EXACTLY what ops_builder builds today
               (fixed TRANSF_VERTICAL / TRANSF_HORIZONTAL vecxz, angle ignored).
    INTENDED — section.local_axis_angle applied on top of that base frame
               = what a corrected ops_builder WOULD build.
  A bright tick marks the strong (major) axis. Compare MODEL vs INTENDED: if
  they differ, the pipeline computed an orientation the solver is discarding.

Keyboard:
  b beams  c columns  r braces  s supports  d diaphragms  m mass
  x section overlay cycle   a all   q quit
"""

import json
import os
import sys
import math
import numpy as np
from vedo import Line, Sphere, Cone, Plotter, Text2D, Mesh, Cylinder

# ─────────────────────────────────────────────────────────────────────────────
from aoir import paths

FEA_FILE  = paths.FEA_BASIC
ATTR_FILE = os.path.join(paths.REFINED_DIR, "attributes.json")
SEC_DIR   = paths.SEC_LIB_DIR

COLORS = {"beam": "#89b4fa", "column": "#a6e3a1", "truss": "#f9e2af"}
LW     = {"beam": 1.5, "column": 2.5, "truss": 1.2}

SUPPORT_FIXED_COLOR  = "#f38ba8"
SUPPORT_PINNED_COLOR = "#fab387"
DIAP_MASTER_COLOR    = "#f9e2af"
DIAP_SLAVE_COLOR     = "#89dceb"
MASS_COLOR           = "#cba6f7"

SEC_ALPHA         = 0.45
STRONG_AXIS_COLOR = "#f38ba8"
SEC_MIN_EXTENT    = 0.01
MATCH_TOL         = 0.05      # accept a DB profile if summed rel-error < this


# ── I/O ──────────────────────────────────────────────────────────────────────
def load_fea(fea_file):
    if not os.path.exists(fea_file):
        print(f"[ERROR] Not found: {fea_file}\nRun FEA Basic first.")
        sys.exit(1)
    with open(fea_file, encoding="utf-8") as f:
        return json.load(f)


def load_angle_map(attr_file):
    if not os.path.exists(attr_file):
        print(f"[view_fea] no refined attributes at {attr_file} — "
              f"section overlay assumes angle=0")
        return {}
    with open(attr_file, encoding="utf-8") as f:
        data = json.load(f)
    amap = {}
    for a in data.get("elements", []):
        eid = a.get("element_id")
        ang = a.get("section", {}).get("local_axis_angle")
        if eid is not None and ang is not None:
            amap[str(eid)] = float(ang)
    return amap


def load_section_index(sec_dir):
    """
    Flatten the steel DBs into a match list:
        [(shape, name, A, I33, I22, dims_dict), ...]
    shape ∈ {I, C, L, O, box}.  Matching is by (A, I33, I22), so names never
    matter. steel_w.json is skipped (duplicate of angle in this dataset).
    """
    files = {
        "steel_hea.json": "I", "steel_heb.json": "I", "steel_ipe.json": "I",
        "steel_upn.json": "C", "steel_angle.json": "L", "steel_hss.json": "O",
    }
    idx = []
    for fn, shape in files.items():
        p = os.path.join(sec_dir, fn)
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            db = json.load(f)
        for name, e in db.items():
            if name.startswith("_") or not isinstance(e, dict):
                continue
            if "A" not in e or "I33" not in e or "I22" not in e:
                continue
            idx.append((shape, name, e["A"], e["I33"], e["I22"], e))
    print(f"[view_fea] section index: {len(idx)} profiles from {sec_dir}")
    return idx


def match_profile(area, i33, i22, index):
    """Nearest DB profile by summed relative error on (A,I33,I22)."""
    if not area or area <= 0 or not index:
        return None
    best, best_s = None, 1e9
    for shape, name, A, I33, I22, dims in index:
        s = abs(area - A) / A
        if I33 > 0:
            s += abs(i33 - I33) / I33
        if I22 > 0:
            s += abs(i22 - I22) / I22
        if s < best_s:
            best_s, best = s, (shape, name, dims)
    return best if best_s < MATCH_TOL else None


# ── cross-section polygons in local (y, z), centred ──────────────────────────
# y = local-2 direction, z = local-3 (depth / strong) direction.
def _poly_I(d, bf, tf, tw):
    hz, hy, ht, hw = d / 2, bf / 2, tf, tw / 2
    return [
        ( hy,  hz), ( hy,  hz - ht), ( hw,  hz - ht), ( hw, -(hz - ht)),
        ( hy, -(hz - ht)), ( hy, -hz), (-hy, -hz), (-hy, -(hz - ht)),
        (-hw, -(hz - ht)), (-hw,  hz - ht), (-hy,  hz - ht), (-hy,  hz),
    ]

def _poly_channel(d, bf, tf, tw):
    hz = d / 2
    y0 = -bf / 2
    return [
        (y0,       hz), (y0 + bf,  hz), (y0 + bf,  hz - tf), (y0 + tw,  hz - tf),
        (y0 + tw, -(hz - tf)), (y0 + bf, -(hz - tf)), (y0 + bf, -hz), (y0, -hz),
    ]

def _poly_angle(b, d, t):
    # vertical leg d along +z, horizontal leg b along +y, thickness t
    pts = [(0, 0), (b, 0), (b, t), (t, t), (t, d), (0, d)]
    cy = (0 + b) / 2.0
    cz = (0 + d) / 2.0
    return [(y - cy, z - cz) for y, z in pts]

def _poly_box(a, b):
    return [(a / 2, b / 2), (a / 2, -b / 2), (-a / 2, -b / 2), (-a / 2, b / 2)]

def _poly_circle(D, n=24):
    r = D / 2
    return [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n))
            for k in range(n)]

def profile_poly(shape, dims, area, i22, i33):
    """Return a local (y,z) polygon for the matched profile, else equiv box."""
    try:
        if shape == "I":
            return _poly_I(dims["d"], dims["bf"], dims["tf"], dims["tw"])
        if shape == "C":
            return _poly_channel(dims["d"], dims["bf"], dims["tf"], dims["tw"])
        if shape == "L":
            return _poly_angle(dims["b"], dims["d"], dims["t"])
        if shape == "O":
            return _poly_circle(dims["D"])
        if shape == "box":
            return _poly_box(dims["a"], dims["b"])
    except KeyError:
        pass
    return equiv_box_poly(area, i22, i33)

def equiv_box_poly(area, i22, i33):
    if not area or area <= 0:
        return _poly_box(SEC_MIN_EXTENT, SEC_MIN_EXTENT)
    dy = max(math.sqrt(max(12.0 * (i22 or 0.0) / area, 0.0)), SEC_MIN_EXTENT)
    dz = max(math.sqrt(max(12.0 * (i33 or 0.0) / area, 0.0)), SEC_MIN_EXTENT)
    return _poly_box(dy, dz)


# ── geometry helpers ─────────────────────────────────────────────────────────
def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v

def _base_local_frame(axis):
    """ops_builder base frame BEFORE section rotation (matches OpenSees)."""
    x = _unit(np.asarray(axis, float))
    dx, dy, dz = abs(x[0]), abs(x[1]), abs(x[2])
    vecxz = np.array([1.0, 0.0, 0.0]) if (dz > dx and dz > dy) \
        else np.array([0.0, 0.0, 1.0])
    y = _unit(np.cross(vecxz, x))
    if np.linalg.norm(y) < 1e-9:
        y = _unit(np.cross(np.array([0.0, 1.0, 0.0]), x))
    z = _unit(np.cross(x, y))
    return x, y, z

def _sweep(ni, nj, ydir, zdir, poly, color, alpha):
    ni = np.asarray(ni, float); nj = np.asarray(nj, float)
    verts = []
    for base in (ni, nj):
        for py, pz in poly:
            verts.append((base + py * ydir + pz * zdir).tolist())
    N = len(poly)
    faces = [list(range(N)), list(range(N, 2 * N))]
    for i in range(N):
        j = (i + 1) % N
        faces.append([i, j, N + j, N + i])
    return Mesh([verts, faces]).color(color).alpha(alpha).lighting("plastic")

def _poly_half_extents(poly):
    ys = [p[0] for p in poly]; zs = [p[1] for p in poly]
    return max(abs(min(ys)), abs(max(ys))), max(abs(min(zs)), abs(max(zs)))


# ── actor assembly ───────────────────────────────────────────────────────────
def build_actors(model, angle_map, sec_index):
    nodes    = {n["node_id"]: n["coord"] for n in model["nodes"]}
    elements = model["elements"]
    supports = model.get("supports", [])
    diaphragms = model.get("diaphragms", [])
    nodal_mass = model.get("nodal_mass", {})

    actors = {"beams": [], "columns": [], "braces": [], "supports": [],
              "diaphragms": [], "mass": [], "sec_model": [], "sec_intended": []}
    report, n_matched, n_fallback = [], 0, 0

    for e in elements:
        ni = nodes.get(e["node_i"]); nj = nodes.get(e["node_j"])
        if not ni or not nj:
            continue
        itype = e.get("itype", "beam_candidate")
        etype = e.get("element_type", "frame")
        if etype == "truss":
            color, lw, group = COLORS["truss"], LW["truss"], "braces"
        elif itype == "column_candidate":
            color, lw, group = COLORS["column"], LW["column"], "columns"
        else:
            color, lw, group = COLORS["beam"], LW["beam"], "beams"

        actors[group].append(Line(ni, nj).color(color).lw(lw).alpha(0.9))

        pi, pj = np.asarray(ni, float), np.asarray(nj, float)
        axis = pj - pi
        if np.linalg.norm(axis) < 1e-9:
            continue

        area = e.get("Area", 0.0) or 0.0
        i22  = e.get("I22", 0.0) or 0.0
        i33  = e.get("I33", 0.0) or 0.0

        if etype == "truss":
            # circular axial member — orientation irrelevant; tube in both states
            m = match_profile(area, i33, i22, sec_index)
            rad = None
            if m and m[0] == "O":
                rad = m[2]["D"] / 2
            elif area > 0:
                rad = math.sqrt(area / math.pi)
            rad = max(rad or SEC_MIN_EXTENT, SEC_MIN_EXTENT)
            for grp in ("sec_model", "sec_intended"):
                actors[grp].append(Cylinder(pos=[pi.tolist(), pj.tolist()],
                                            r=rad, cap=False).color(color).alpha(SEC_ALPHA))
            continue

        x, y0, z0 = _base_local_frame(axis)
        m = match_profile(area, i33, i22, sec_index)
        if m:
            poly = profile_poly(m[0], m[2], area, i22, i33); n_matched += 1
        else:
            poly = equiv_box_poly(area, i22, i33); n_fallback += 1
        hy, hz = _poly_half_extents(poly)
        mid = (pi + pj) / 2.0
        ang = angle_map.get(str(e.get("id")), 0.0)

        for grp, th_deg in (("sec_model", 0.0), ("sec_intended", ang)):
            th = math.radians(th_deg)
            y = math.cos(th) * y0 + math.sin(th) * z0
            z = -math.sin(th) * y0 + math.cos(th) * z0
            actors[grp].append(_sweep(ni, nj, y, z, poly, color, SEC_ALPHA))
            sdir, half = (z, hz) if hz >= hy else (y, hy)   # strong = deeper dir
            actors[grp].append(Line((mid - sdir * half).tolist(),
                                    (mid + sdir * half).tolist())
                               .color(STRONG_AXIS_COLOR).lw(3))

        report.append((e.get("id"), group[:-1], ang, m[1] if m else "box"))

    for sup in supports:
        coord = nodes.get(sup["node_id"])
        if not coord:
            continue
        fix = sup.get("fix", [1, 1, 1, 1, 1, 1])
        if sum(fix) >= 6:
            tip = [coord[0], coord[1], coord[2] - 0.3]
            actors["supports"].append(Cone(pos=tip, r=0.15, height=0.3,
                                           axis=[0, 0, 1]).color(SUPPORT_FIXED_COLOR))
        else:
            actors["supports"].append(Sphere(pos=[coord[0], coord[1], coord[2] - 0.15],
                                             r=0.12).color(SUPPORT_PINNED_COLOR))

    for dph in diaphragms:
        master = dph.get("master"); slaves = dph.get("slaves", [])
        if master and master in nodes:
            actors["diaphragms"].append(Sphere(pos=nodes[master], r=0.18)
                                       .color(DIAP_MASTER_COLOR).alpha(0.9))
            mc = nodes[master]
            for sid in slaves[:20]:
                if sid in nodes:
                    actors["diaphragms"].append(Line(mc, nodes[sid])
                                               .color(DIAP_SLAVE_COLOR).lw(0.4).alpha(0.3))

    for nid_str, mass in nodal_mass.items():
        coord = nodes.get(int(nid_str))
        if not coord:
            continue
        mx = mass.get("mx", 0)
        if mx > 0:
            r = max(0.06, min(0.18, mx / 5000 * 0.18))
            actors["mass"].append(Sphere(pos=coord, r=r).color(MASS_COLOR).alpha(0.6))

    print(f"[view_fea] section overlay: {n_matched} matched to DB profile, "
          f"{n_fallback} fell back to equivalent box")
    return actors, nodes, report


def _print_orientation_report(report):
    if not report:
        return
    nonzero = [r for r in report if abs(r[2]) > 1e-6]
    print(f"\n[view_fea] frame elements: {len(report)}   "
          f"non-zero local_axis_angle: {len(nonzero)}")
    for eid, kind, ang, prof in sorted(nonzero, key=lambda r: -abs(r[2]))[:40]:
        print(f"    {kind:<7} id={eid!s:<10} {prof:<9} angle={ang:+8.3f}")
    if len(nonzero) > 40:
        print(f"    ... {len(nonzero) - 40} more")


# ── main ─────────────────────────────────────────────────────────────────────
def plot():
    model = load_fea(FEA_FILE)
    angle_map = load_angle_map(ATTR_FILE)
    sec_index = load_section_index(SEC_DIR)
    actors, nodes, report = build_actors(model, angle_map, sec_index)
    _print_orientation_report(report)

    n_elem  = len(model["elements"]); n_nodes = len(model["nodes"])
    n_sup   = len(model.get("supports", [])); n_diap = len(model.get("diaphragms", []))
    total_mass = sum(v.get("mx", 0) for v in model.get("nodal_mass", {}).values())
    print(f"\nFEA model: {n_nodes} nodes  {n_elem} elements  "
          f"{n_sup} supports  {n_diap} diaphragms  {total_mass:.0f} kg")

    SEC_GROUPS = ("sec_model", "sec_intended")
    orig_alpha = {id(a): a.alpha() for lst in actors.values() for a in lst}
    cat_visible = {g: (g not in SEC_GROUPS) for g in actors}
    sec_state = {"i": 0}
    SEC_LABEL = ["off", "MODEL (as-built — angle ignored)",
                 "INTENDED (local_axis_angle applied)"]

    info = (f"FEA Model\n  nodes:      {n_nodes}\n  elements:   {n_elem}\n"
            f"  supports:   {n_sup}\n  diaphragms: {n_diap}\n"
            f"  mass:       {total_mass:.0f} kg\n\nKeys:\n"
            f"  b=beams c=columns r=braces\n  s=supports d=diaphragms m=mass\n"
            f"  x=section overlay cycle  a=all  q=quit")
    txt = Text2D(info, pos="top-left", font="Courier", s=0.75, c="white", bg="k", alpha=0.6)
    sec_txt = Text2D("section overlay: off", pos="bottom-left", font="Courier",
                     s=0.8, c="black", bg=STRONG_AXIS_COLOR, alpha=0.85)

    plt = Plotter(title="FEA Model View", bg="black", size=(1280, 860))
    KEY_GROUP = {"b": "beams", "c": "columns", "r": "braces",
                 "s": "supports", "d": "diaphragms", "m": "mass"}

    def _apply(g):
        for a in actors[g]:
            a.alpha(orig_alpha[id(a)] if cat_visible[g] else 0)

    def toggle(g):
        cat_visible[g] = not cat_visible[g]; _apply(g); plt.render()

    def cycle_sections():
        sec_state["i"] = (sec_state["i"] + 1) % 3
        s = sec_state["i"]
        cat_visible["sec_model"] = (s == 1)
        cat_visible["sec_intended"] = (s == 2)
        _apply("sec_model"); _apply("sec_intended")
        sec_txt.text(f"section overlay: {SEC_LABEL[s]}"); plt.render()

    def show_all():
        for g in actors:
            cat_visible[g] = (g not in SEC_GROUPS); _apply(g)
        sec_state["i"] = 0; sec_txt.text("section overlay: off"); plt.render()

    def on_key(evt):
        k = evt.keypress
        if k in KEY_GROUP:
            toggle(KEY_GROUP[k])
        elif k == "x":
            cycle_sections()
        elif k == "a":
            show_all()

    plt.add_callback("key press", on_key)
    all_actors = [a for lst in actors.values() for a in lst]
    for g in SEC_GROUPS:
        for a in actors[g]:
            a.alpha(0)
    plt.show(*all_actors, txt, sec_txt, axes=1, viewup="z")


if __name__ == "__main__":
    plot()
