"""
fea_helpers/sections.py — section and material resolution.

Owns the whole path from an authored profile reference to a set of section
properties:

    element type sets  ->  material resolution  ->  steel section databases
    ->  property formulas  ->  nearest-match search  ->  resolve_section()

Resolution priority (unchanged): database lookup by authored name, then
dimension-string parsing, then a rectangular fallback.

Extracted verbatim from fea_basic.py.
"""

import json
import math
import os
import re

from aoir import paths

SEC_DIR = paths.SEC_LIB_DIR
from .defaults import _DEFAULT_LOADS


# ─────────────────────────────────────────────────────────────────────────────
# Element type constants
# ─────────────────────────────────────────────────────────────────────────────
# Truss types carry axial force only (no moment DOFs in solver)
TRUSS_ITYPES = {"brace_candidate", "cable_candidate", "strut_candidate", "tie_candidate"}
# Frame types carry full 6-DOF forces
FRAME_ITYPES = {"column_candidate", "beam_candidate"}
# Types ordered bottom→top by Z; all others ordered by X then Y
VERT_ITYPES  = {"column_candidate"} | TRUSS_ITYPES

FEA_FRAME_TYPES = TRUSS_ITYPES | FRAME_ITYPES   # replaces old set(FALLBACK.keys())


# ─────────────────────────────────────────────────────────────────────────────
# Material database
# ─────────────────────────────────────────────────────────────────────────────
def load_materials(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return {k: v for k, v in data.items() if not k.startswith("_")}
    return {}

MAT_DB = load_materials(paths.MAT_FILE)

GENERIC_FALLBACK = {
    "STEEL":    {"E": 200e9, "v": 0.3, "rho": 7850, "fy": 250e6, "fu": 400e6, "type": "STEEL"},
    "CONCRETE": {"E": 30e9,  "v": 0.2, "rho": 2500, "fc": 25e6,              "type": "CONCRETE"},
}

def resolve_material(ifc_material_name, hint=None, authored=None):
    """
    Resolve mechanical properties for an element.

    Priority:
      1. `authored` — properties the extractor obtained from the IFC itself,
         either from IfcMaterialProperties or from a grade parsed out of the
         material name (attributes.json -> material.properties).
      2. materials.json by exact, then substring, name match.
      3. First entry in materials.json of the right type (hint).
      4. Generic fallback.

    Why (1) has to come first
    -------------------------
    The IFC material name here is "Acciaio strutturale - S235", which matches
    no key in materials.json. The lookup therefore fell through to (3) and
    returned whichever steel happened to be first in the file — "Steel ASTM
    A992", E = 200 GPa. The real grade is S235, E = 210 GPa: a silent 5% error
    on every element, in a property that is supposed to be *known* rather than
    calibrated. Step (3) is kept only as a last resort and now says so in the
    db_name so it is visible in the output.
    """
    if authored and authored.get("E"):
        out = {
            "db_name": authored.get("grade") or "authored",
            "E":       float(authored["E"]),
            "type":    hint or "STEEL",
        }
        if authored.get("rho"):
            out["rho"] = float(authored["rho"])
        if authored.get("nu"):
            out["nu"] = float(authored["nu"])
        # fill any remaining keys the exporters expect from the DB entry of the
        # same type, without overriding the authored values
        if hint:
            for key, props in MAT_DB.items():
                if props.get("type") == hint:
                    for k, v in props.items():
                        out.setdefault(k, v)
                    break
        return out

    if ifc_material_name:
        name_lower = ifc_material_name.lower()
        for key, props in MAT_DB.items():
            if key.lower() == name_lower:
                return {"db_name": key, **props}
        for key, props in MAT_DB.items():
            if key.lower() in name_lower:
                return {"db_name": key, **props}
    if hint:
        for key, props in MAT_DB.items():
            if props.get("type") == hint:
                return {"db_name": f"{key} (GUESSED from hint)", **props}
    if hint in GENERIC_FALLBACK:
        return {"db_name": f"fallback_{hint}", **GENERIC_FALLBACK[hint]}
    return {"db_name": "fallback_CONCRETE", **GENERIC_FALLBACK["CONCRETE"]}


# ─────────────────────────────────────────────────────────────────────────────
# Section databases
# ─────────────────────────────────────────────────────────────────────────────
def _load_sections_extra():
    """<case>/config/sections_extra.json — case-only sections appended to the
    shared library tables, keyed by table name:
        {"steel_upn": {"C1000x300x20": {"d": 1.0, "bf": 0.3, ...}}, ...}"""
    if os.path.exists(paths.SECTIONS_EXTRA):
        with open(paths.SECTIONS_EXTRA, encoding="utf-8") as f:
            return {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    return {}

_SECTIONS_EXTRA = _load_sections_extra()


def load_db(filename):
    path = os.path.join(SEC_DIR, filename)
    db = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        db = {k: v for k, v in data.items() if not k.startswith("_")}
    extra = _SECTIONS_EXTRA.get(os.path.splitext(filename)[0], {})
    if extra:
        db.update({k: v for k, v in extra.items() if not k.startswith("_")})
        print(f"[section] {filename}: +{len(extra)} case section(s) from sections_extra.json")
    return db

DB_STEEL_W   = load_db("steel_w.json")
DB_STEEL_HSS = load_db("steel_hss.json")
DB_IPE       = load_db("steel_ipe.json")
DB_HEA       = load_db("steel_hea.json")
DB_HEB       = load_db("steel_heb.json")
DB_ANGLE     = load_db("steel_angle.json")
DB_UPN       = load_db("steel_upn.json")


def _norm_sec_name(s):
    """
    Normalise a section name for tolerant matching.
    IFC/Revit writes the same profile many ways: "IPEa500", "IPE A 500",
    "IPEA500", "HEB 360", "L 60x8". Strip spaces/dashes/dots and fold case so
    all of these hit the same database key.
    """
    return re.sub(r"[\s\-_.]", "", str(s)).upper()


_DB_NORM_CACHE = {}


def _db_lookup(db, ref):
    """
    Look up a section by authored name. Returns (db_key, entry) or None.
    Exact match first, then normalised match.
    """
    if not ref or not db:
        return None
    if ref in db:
        return ref, db[ref]

    key = id(db)
    if key not in _DB_NORM_CACHE:
        _DB_NORM_CACHE[key] = {_norm_sec_name(k): k for k in db}
    norm_map = _DB_NORM_CACHE[key]

    hit = norm_map.get(_norm_sec_name(ref))
    if hit:
        return hit, db[hit]
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Fallback sections + material hints (unchanged)
# ─────────────────────────────────────────────────────────────────────────────
FALLBACK = {
    "column_candidate": {"name": "COL400x400",  "b": 0.40, "h": 0.40, "mat": "CONCRETE"},
    "beam_candidate":   {"name": "BM300x500",   "b": 0.30, "h": 0.50, "mat": "CONCRETE"},
    "brace_candidate":  {"name": "BR100x100x6", "b": 0.10, "h": 0.10, "mat": "STEEL"},
    "cable_candidate":  {"name": "CAB50x50",    "b": 0.05, "h": 0.05, "mat": "STEEL"},
    "strut_candidate":  {"name": "STR100x100",  "b": 0.10, "h": 0.10, "mat": "STEEL"},
    "tie_candidate":    {"name": "TIE50x50",    "b": 0.05, "h": 0.05, "mat": "STEEL"},
}

ROLE_MAT_HINT = {
    "column_candidate": "STEEL",
    "beam_candidate":   "STEEL",
    "brace_candidate":  "STEEL",
    "cable_candidate":  "STEEL",
    "strut_candidate":  "STEEL",
    "tie_candidate":    "STEEL",
}


# ─────────────────────────────────────────────────────────────────────────────
# Section property helpers  (unchanged)
# ─────────────────────────────────────────────────────────────────────────────
def rect_props(bw, hw):
    A    = bw * hw
    I33  = bw * hw**3 / 12
    I22  = hw * bw**3 / 12
    a, c = min(bw, hw), max(bw, hw)
    J    = a**3 * c / 3 * (1 - 0.63*(a/c)*(1 - a**4/(12*c**4)))
    AS2  = 5/6 * A
    AS3  = 5/6 * A
    S33  = I33 / (hw/2)
    S22  = I22 / (bw/2)
    Z33  = bw * hw**2 / 4
    Z22  = hw * bw**2 / 4
    R33  = math.sqrt(I33/A)
    R22  = math.sqrt(I22/A)
    return dict(shape="Rectangular", Area=A, I33=I33, I22=I22, J=J, Cw=0,
                AS2=AS2, AS3=AS3, S33=S33, S22=S22, Z33=Z33, Z22=Z22,
                R33=R33, R22=R22, t3=hw, t2=bw, tf=None, tw=None)


def i_props_from_db(db_entry):
    p = dict(db_entry)
    p["shape"] = "I/Wide Flange"
    p["t3"]    = p["d"]
    p["t2"]    = p["bf"]
    p["Area"]  = p["A"]
    return p


def channel_props_from_db(db_entry):
    """
    Convert a steel_upn.json entry to the section property dict used by
    resolve_section and the exporters. Mirrors i_props_from_db.

    A channel's shear centre is offset from its centroid, so weak-axis bending
    couples with torsion. A standard 3D frame element has no warping DOF and
    cannot represent that; for global modal analysis the effect is negligible
    (channels here are secondary members), but it makes these properties
    unsuitable for local design checks.
    """
    p = dict(db_entry)
    p["shape"] = "Channel"
    p["t3"]    = p["d"]
    p["t2"]    = p["bf"]
    p["Area"]  = p["A"]
    return p


def angle_props_from_db(db_entry):
    """
    Convert steel_angle.json entry to the section property dict expected by
    resolve_section and the exporters. Mirrors i_props_from_db pattern.
    Uses actual computed angle properties (not rect_props approximation).
    """
    p        = dict(db_entry)
    p["shape"] = "L"
    p["t3"]    = p["d"]    # leg depth (vertical)
    p["t2"]    = p["b"]    # leg width (horizontal)
    p["tf"]    = p["t"]    # leg thickness (used as flange thickness in exporters)
    p["tw"]    = p["t"]    # same (used as web thickness in exporters)
    p["Area"]  = p["A"]    # ensure "Area" key present alongside "A"
    return p


def polygon_props(pts):
    """
    Exact section properties from closed 2D polygon via shoelace + moment of area.
    pts: [[x,y], ...] in local section coordinates (metres).
    """
    n    = len(pts)
    poly = pts + [pts[0]]

    A_signed = Cx = Cy = Ixx = Iyy = 0.0
    for i in range(n):
        xi, yi   = poly[i]
        xi1, yi1 = poly[i+1]
        cross     = xi * yi1 - xi1 * yi
        A_signed += cross
        Cx       += (xi + xi1) * cross
        Cy       += (yi + yi1) * cross
        Ixx      += (yi**2 + yi*yi1 + yi1**2) * cross
        Iyy      += (xi**2 + xi*xi1 + xi1**2) * cross

    A_signed /= 2.0
    A         = abs(A_signed)
    if A < 1e-12:
        return None

    sign = 1.0 if A_signed > 0 else -1.0
    Cx   = sign * Cx / (6.0 * A_signed)
    Cy   = sign * Cy / (6.0 * A_signed)
    Ixx  = abs(sign * Ixx / 12.0) - A * Cy**2
    Iyy  = abs(sign * Iyy / 12.0) - A * Cx**2

    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    d  = max(ys) - min(ys);   bf = max(xs) - min(xs)

    J   = (Ixx + Iyy) * 0.02
    AS2 = 0.5 * A;  AS3 = 0.5 * A
    S33 = Ixx / (d/2)  if d  > 0 else 0
    S22 = Iyy / (bf/2) if bf > 0 else 0
    Z33 = S33 * 1.12;  Z22 = S22 * 1.12
    R33 = math.sqrt(Ixx/A);  R22 = math.sqrt(Iyy/A)

    return dict(
        shape="General", Area=A, I33=Ixx, I22=Iyy, J=J, Cw=0,
        AS2=AS2, AS3=AS3, S33=S33, S22=S22, Z33=Z33, Z22=Z22,
        R33=R33, R22=R22, t3=d, t2=bf, tf=None, tw=None,
        _d=d, _bf=bf,
    )


def classify_polygon_shape(pts):
    """
    Count concave (reflex) vertices to identify cross-section shape.
      0 → Rectangle   1 → L-shape   2 → T-shape   4 → I / H shape
    """
    n = len(pts); reflex = 0
    for i in range(n):
        a = pts[(i-1) % n]; b = pts[i]; c = pts[(i+1) % n]
        cross = (b[0]-a[0])*(c[1]-b[1]) - (b[1]-a[1])*(c[0]-b[0])
        if cross < -1e-9:
            reflex += 1
    if reflex >= 4: return "I"
    elif reflex == 1: return "L"
    elif reflex == 2: return "T"
    else: return "rect"


# ─────────────────────────────────────────────────────────────────────────────
# DB matching  (unchanged)
# ─────────────────────────────────────────────────────────────────────────────
def _i_score(entry, d, bf, A):
    return (abs(entry.get("d",  0) - d)  / max(d,  1e-6) +
            abs(entry.get("bf", 0) - bf) / max(bf, 1e-6) +
            abs(entry.get("A",  0) - A)  / max(A,  1e-9))


def match_i_section(d, bf, A, itype):
    """Nearest I-section. Columns → HEA/HEB first. Beams → IPE first."""
    if itype == "column_candidate":
        order = [(DB_HEA,"db_hea"),(DB_HEB,"db_heb"),(DB_IPE,"db_ipe"),(DB_STEEL_W,"db_steel_w")]
    else:
        order = [(DB_IPE,"db_ipe"),(DB_HEA,"db_hea"),(DB_HEB,"db_heb"),(DB_STEEL_W,"db_steel_w")]
    best = None
    for db, label in order:
        for name, entry in db.items():
            s = _i_score(entry, d, bf, A)
            if best is None or s < best[0]:
                best = (s, name, entry, label)
    return (best[1], best[2], best[3]) if best else None


def match_i_by_dims(d, bf, itype):
    """
    Nearest I-section matched by outer dimensions only — no area required.
    Used when section_bbox provides width/depth but no polygon points exist in IFC.
    Scores by relative d and bf error only.

    Examples:
      column d=0.30 bf=0.30 → HEB300  (d=0.300 bf=0.300) ✓
      beam   d=0.30 bf=0.15 → IPE300  (d=0.300 bf=0.150) ✓
      beam   d=0.24 bf=0.12 → IPE240  (d=0.240 bf=0.120) ✓
    """
    if itype == "column_candidate":
        order = [(DB_HEB,"db_heb"),(DB_HEA,"db_hea"),(DB_IPE,"db_ipe"),(DB_STEEL_W,"db_steel_w")]
    else:
        order = [(DB_IPE,"db_ipe"),(DB_HEA,"db_hea"),(DB_HEB,"db_heb"),(DB_STEEL_W,"db_steel_w")]
    best = None
    for db, label in order:
        for name, entry in db.items():
            score = (abs(entry.get("d",  0) - d)  / max(d,  1e-6) +
                     abs(entry.get("bf", 0) - bf) / max(bf, 1e-6))
            if best is None or score < best[0]:
                best = (score, name, entry, label)
    return (best[1], best[2], best[3]) if best else None


def match_angle_section(leg1, leg2, A):
    if not DB_ANGLE:
        return None
    best = min(
        DB_ANGLE.items(),
        key=lambda kv: (abs(kv[1].get("b", 0) - leg1) +
                        abs(kv[1].get("d", 0) - leg2) +
                        abs(kv[1].get("A", 0) - A))
    )
    return best[0], best[1], "db_angle"


def match_angle_by_leg(leg: float):
    """
    Find nearest equal-leg angle section by leg dimension only.
    Used when section.depth gives leg size but thickness is unknown.
    Returns the lightest standard section for that leg size.
    """
    if not DB_ANGLE:
        return None
    # find all sections with matching leg size (b ≈ leg)
    candidates = [(name, entry) for name, entry in DB_ANGLE.items()
                  if abs(entry.get("b", 0) - leg) < 0.005]   # within 5mm
    if candidates:
        # return lightest (smallest A) for that leg
        best = min(candidates, key=lambda kv: kv[1].get("A", 999))
        return best[0], best[1], "db_angle"
    # no exact match — find nearest by leg dimension
    best = min(DB_ANGLE.items(),
               key=lambda kv: abs(kv[1].get("b", 0) - leg))
    return best[0], best[1], "db_angle"


# ─────────────────────────────────────────────────────────────────────────────
# Section resolution  (unchanged)
# ─────────────────────────────────────────────────────────────────────────────
_ANGLE_RE = re.compile(
    r"^L\s*(\d+(?:[.,]\d+)?)\s*[xX×*]\s*(\d+(?:[.,]\d+)?)"
    r"(?:\s*[xX×*]\s*(\d+(?:[.,]\d+)?))?\s*$",
    re.IGNORECASE
)


def parse_angle_ref(ref):
    """
    Parse an angle profile reference into (leg1_m, leg2_m, t_m), else None.

    Two conventions appear in the same IFC:
      "L100X100X10" — full EN 10056 designation (leg x leg x thickness)
      "L100x10"     — equal-leg shorthand (leg x thickness). Italian Revit
                      families write this: ObjectType "Pilastro a L ali
                      uguali:L100x10" (ali uguali = equal legs).
      "L100x75x8"   — unequal-leg

    Without this, parse_dim_string() reads "L100x10" as a 100 x 10 mm solid
    rectangle: A = 1.0e-3 m² against 1.92e-3 m² for a real L100x100x10 — a 48%
    area error on a brace, plus a meaningless I. Two-part strings are therefore
    interpreted as leg x thickness, never as a rectangle.
    """
    if not ref:
        return None
    m = _ANGLE_RE.match(str(ref).strip())
    if not m:
        return None

    def _mm(s):
        v = float(str(s).replace(",", "."))
        return v / 1000.0 if v > 2 else v     # mm → m (values <= 2 assumed metres)

    a, b, c = m.group(1), m.group(2), m.group(3)

    if c is not None:                          # L<leg1>x<leg2>x<t>
        return _mm(a), _mm(b), _mm(c)

    # L<leg>x<t> — equal legs, second number is the thickness
    leg, t = _mm(a), _mm(b)
    if t >= leg:                               # implausible: not an angle
        return None
    return leg, leg, t


def match_angle_by_leg_thickness(leg1, leg2, t):
    """
    Find the angle DB entry matching leg and thickness.
    Returns (name, entry, "db_angle") or None.
    Keys are EN 10056-1 style: L<leg>X<leg>X<t>, e.g. "L100X100X10".
    """
    if not DB_ANGLE:
        return None
    best, best_score = None, 1e9
    for name, e in DB_ANGLE.items():
        db_b, db_d, db_t = e.get("b", 0), e.get("d", 0), e.get("t", 0)
        # allow either leg ordering for unequal-leg sections
        s1 = abs(db_b - leg1) + abs(db_d - leg2)
        s2 = abs(db_b - leg2) + abs(db_d - leg1)
        score = min(s1, s2) + abs(db_t - t) * 2.0     # thickness weighted
        if score < best_score:
            best, best_score = (name, e), score
    if best is None:
        return None
    name, e = best
    # accept only a close match — legs within 3 mm, thickness within 1 mm
    if (abs(e.get("b", 0) - leg1) > 0.003 and abs(e.get("b", 0) - leg2) > 0.003) \
       or abs(e.get("t", 0) - t) > 0.001:
        return None
    return name, e, "db_angle"


def box_props(a, b, t):
    """Rectangular hollow section: outer a(width) x b(height), wall thickness t."""
    ai, bi = a - 2*t, b - 2*t
    if ai <= 0 or bi <= 0:
        return rect_props(a, b)
    A   = a*b - ai*bi
    I33 = (a*b**3 - ai*bi**3) / 12.0
    I22 = (b*a**3 - bi*ai**3) / 12.0
    # Bredt thin-wall torsion (approx, adequate for global modal)
    J   = 2.0 * t * (a - t)**2 * (b - t)**2 / ((a - t) + (b - t))
    AS2 = AS3 = A * 0.5
    S33 = I33 / (b/2);  S22 = I22 / (a/2)
    Z33 = (a*b**2 - ai*bi**2) / 4.0
    Z22 = (b*a**2 - bi*ai**2) / 4.0
    R33 = math.sqrt(I33/A);  R22 = math.sqrt(I22/A)
    return dict(shape="Box", Area=A, I33=I33, I22=I22, J=J, Cw=0,
                AS2=AS2, AS3=AS3, S33=S33, S22=S22, Z33=Z33, Z22=Z22,
                R33=R33, R22=R22, t3=b, t2=a, tf=t, tw=t)


def chs_props(D, t):
    """Circular hollow section (round tube): outer diameter D, wall t."""
    di = D - 2*t
    if di <= 0:
        di = 0.0
    A   = math.pi/4.0 * (D**2 - di**2)
    I   = math.pi/64.0 * (D**4 - di**4)
    J   = 2.0 * I
    AS2 = AS3 = A * 0.5
    S   = I / (D/2)
    Z   = (D**3 - di**3) / 6.0
    R   = math.sqrt(I/A)
    return dict(shape="Pipe", Area=A, I33=I, I22=I, J=J, Cw=0,
                AS2=AS2, AS3=AS3, S33=S, S22=S, Z33=Z, Z22=Z,
                R33=R, R22=R, t3=D, t2=D, tf=t, tw=t)


# ─────────────────────────────────────────────────────────────────────────────
# Per-case section aliases  (data/sections/aliases.json)
# ─────────────────────────────────────────────────────────────────────────────
# Maps messy authored profile names to a real section, consulted BEFORE any DB
# or dim-string parse. Keeps core resolution generic — case-specific naming
# lives in the config file, not in code. Entry forms:
#   "HE120B":           {"db":  "HEB120"}          -> steel DB lookup
#   "TCAR1000x300x 20": {"box": [1.0, 0.3, 0.02]}  -> rectangular hollow a,b,t (m)
#   "TRON406x8":        {"chs": [0.406, 0.008]}    -> round tube D,t (m)
#   "Lama*":            {"rect":[0.02, 1.5]}       -> solid rectangle b,h (m); "*" = prefix
def load_section_aliases():
    path = paths.ALIASES_FILE
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                return {k: v for k, v in json.load(f).items() if not k.startswith("_")}
        except Exception as exc:
            print(f"[section] aliases.json unreadable ({exc}) — ignoring")
    return {}

SECTION_ALIASES = load_section_aliases()


def _alias_lookup(ref):
    if not ref or not SECTION_ALIASES:
        return None
    if ref in SECTION_ALIASES:
        return SECTION_ALIASES[ref]
    nref = _norm_sec_name(ref)
    for k, v in SECTION_ALIASES.items():
        if k.endswith("*"):
            if nref.startswith(_norm_sec_name(k[:-1])):
                return v
        elif _norm_sec_name(k) == nref:
            return v
    return None


def _section_from_alias(ref, spec, itype, ifc_mat_name, mat_authored, mat_hint):
    mat = resolve_material(ifc_mat_name, hint=spec.get("mat", mat_hint or "STEEL"),
                           authored=mat_authored)
    if "db" in spec:
        name = spec["db"]
        for db, label, conv in (
                (DB_IPE, "db_ipe", i_props_from_db), (DB_HEA, "db_hea", i_props_from_db),
                (DB_HEB, "db_heb", i_props_from_db), (DB_STEEL_W, "db_steel_w", i_props_from_db),
                (DB_UPN, "db_upn", channel_props_from_db),
                (DB_ANGLE, "db_angle", angle_props_from_db)):
            hit = _db_lookup(db, name)
            if hit:
                nm, entry = hit
                print(f"  [section][alias] {ref} → {nm} ({label})")
                return {"name": nm, "mat_props": mat, "source": "alias_"+label, **conv(entry)}
        print(f"  [section][alias][WARN] {ref}: db '{name}' not found — fallback")
        return None
    if "box" in spec:
        a, b, t = spec["box"]
        print(f"  [section][alias] {ref} → box {a}x{b}x{t}")
        return {"name": f"BOX{int(a*1000)}x{int(b*1000)}x{int(t*1000)}",
                "mat_props": mat, "source": "alias_box", **box_props(a, b, t)}
    if "chs" in spec:
        D, t = spec["chs"]
        print(f"  [section][alias] {ref} → CHS {D}x{t}")
        return {"name": f"CHS{int(D*1000)}x{int(t*1000)}",
                "mat_props": mat, "source": "alias_chs", **chs_props(D, t)}
    if "rect" in spec:
        bw, hw = spec["rect"]
        print(f"  [section][alias] {ref} → rect {bw}x{hw}")
        return {"name": f"PL{int(bw*1000)}x{int(hw*1000)}",
                "mat_props": mat, "source": "alias_rect", **rect_props(bw, hw)}
    return None


def parse_dim_string(ref):
    # Read the FIRST number in each side of the "AxB" string. Revit appends a
    # type-instance suffix ("20X500 2"); the old code stripped the space and
    # glued "500"+"2" → 5002 mm (a 5 m deep section). Taking the leading number
    # of each part gives 20 × 500 = 0.02 × 0.5 m.
    parts = re.split(r'[xX×]', ref.strip())
    if len(parts) == 2:
        try:
            ma = re.search(r'\d+(?:[.,]\d+)?', parts[0])
            mb = re.search(r'\d+(?:[.,]\d+)?', parts[1])
            if not ma or not mb:
                return None
            a = float(ma.group().replace(",", "."))
            b = float(mb.group().replace(",", "."))
            if a > 2: a /= 1000
            if b > 2: b /= 1000
            return (round(a, 6), round(b, 6))
        except Exception:
            pass
    return None


def resolve_section(elem_id, itype, attr_map, loads_cfg=None):
    config = loads_cfg or _DEFAULT_LOADS
    """
    Priority:
      1. Reference in steel W / HSS DB
      2. Reference parseable as dims
      3. outer_curve_points → polygon_props → shape classify → DB match
      4. outer_curve bbox → rect_props
      5. section width/depth → rect_props
      6. FALLBACK
    """
    attr           = attr_map.get(elem_id, {})
    ref            = attr.get("section", {}).get("reference")
    ifc_mat_name   = attr.get("material", {}).get("name")
    mat_hint       = attr.get("material", {}).get("hint") or ROLE_MAT_HINT.get(itype, "STEEL")
    profile_params = attr.get("section", {}).get("profile_params", {})
    mat_authored   = attr.get("material", {}).get("properties")   # E/rho/nu from IFC

    # highest priority: explicit per-case alias for a messy authored name
    _al = _alias_lookup(ref)
    if _al:
        _sec = _section_from_alias(ref, _al, itype, ifc_mat_name, mat_authored, mat_hint)
        if _sec:
            return _sec

    if ref and ref in DB_STEEL_W:
        p   = i_props_from_db(DB_STEEL_W[ref])
        mat = resolve_material(ifc_mat_name, hint="STEEL", authored=mat_authored)
        return {"name": ref, "mat_props": mat, "source": "db_steel_w", **p}

    if ref and ref in DB_STEEL_HSS:
        # HSS database stores full precomputed section properties for
        # circular/rectangular hollow sections. Map them to the key structure
        # produced by rect_props (Area, I33, I22, J, ...) rather than calling
        # rect_props (which expects b/h keys that CHS sections lack).
        hss = DB_STEEL_HSS[ref]
        p = {
            "shape": "Hollow",
            "Area":  hss["A"],
            "I33":   hss["I33"],
            "I22":   hss["I22"],
            "J":     hss.get("J", hss["I33"] + hss["I22"]),
            "Cw":    hss.get("Cw", 0.0),
            "AS2":   hss.get("AS2", 5/6 * hss["A"]),
            "AS3":   hss.get("AS3", 5/6 * hss["A"]),
            "S33":   hss.get("S33", 0.0),
            "S22":   hss.get("S22", 0.0),
            "Z33":   hss.get("Z33", 0.0),
            "Z22":   hss.get("Z22", 0.0),
            "R33":   hss.get("R33", 0.0),
            "R22":   hss.get("R22", 0.0),
            "t3":    hss.get("D", 0.0),
            "t2":    hss.get("D", 0.0),
            "tf":    None,
            "tw":    None,
        }
        mat = resolve_material(ifc_mat_name, hint="STEEL", authored=mat_authored)
        return {"name": ref, "mat_props": mat, "source": "db_steel_hss", **p}

    # ── Authored profile name — highest confidence ───────────────────────────
    # IFC ProfileName / Pset Reference is the section as the engineer authored it
    # ("IPEa500", "HEB360", "L60x8"). An exact database name match beats every
    # geometric inference below, because a bounding box cannot distinguish
    # sections that share an envelope: IPE500 and IPEa500 are both 500x200 but
    # differ ~15% in mass and I33. Geometry is only a fallback for unnamed
    # profiles.
    if ref:
        for db, label in ((DB_IPE, "db_ipe"), (DB_HEA, "db_hea"), (DB_HEB, "db_heb")):
            hit = _db_lookup(db, ref)
            if hit:
                name, entry = hit
                mat = resolve_material(ifc_mat_name, hint="STEEL", authored=mat_authored)
                print(f"  [section] {elem_id} name '{ref}' → {name} ({label})")
                return {"name": name, "mat_props": mat, "source": label,
                        **i_props_from_db(entry)}

        hit = _db_lookup(DB_UPN, ref)
        if hit:
            name, entry = hit
            mat = resolve_material(ifc_mat_name, hint="STEEL", authored=mat_authored)
            print(f"  [section] {elem_id} name '{ref}' → {name} (db_upn)")
            return {"name": name, "mat_props": mat, "source": "db_upn",
                    **channel_props_from_db(entry)}

        hit = _db_lookup(DB_ANGLE, ref)
        if hit:
            name, entry = hit
            mat = resolve_material(ifc_mat_name, hint="STEEL", authored=mat_authored)
            print(f"  [section] {elem_id} name '{ref}' → {name} (db_angle)")
            return {"name": name, "mat_props": mat, "source": "db_angle",
                    **angle_props_from_db(entry)}

    # An angle reference must be tried before parse_dim_string, which would
    # otherwise read "L100x10" as a solid 100x10 mm bar.
    if ref:
        ang = parse_angle_ref(ref)
        if ang:
            leg1, leg2, t_ang = ang
            hit = match_angle_by_leg_thickness(leg1, leg2, t_ang)
            if hit:
                name, entry, label = hit
                mat = resolve_material(ifc_mat_name, hint="STEEL", authored=mat_authored)
                print(f"  [section] {elem_id} name '{ref}' → {name} ({label})")
                return {"name": name, "mat_props": mat, "source": label,
                        **angle_props_from_db(entry)}
            print(f"  [section][WARN] {elem_id} ref='{ref}' parsed as angle "
                  f"leg {leg1*1000:.0f}/{leg2*1000:.0f} t={t_ang*1000:.0f}mm "
                  f"but no matching entry in steel_angle.json")

    if ref:
        dims = parse_dim_string(ref)
        if dims:
            bw, hw = dims
            p      = rect_props(bw, hw)
            name   = f"RC{int(bw*1000)}x{int(hw*1000)}"
            mat    = resolve_material(ifc_mat_name, hint=mat_hint, authored=mat_authored)
            # WARNING: this is a solid-rectangle approximation of a named
            # profile that was NOT found in any database. For an angle or a
            # channel it overestimates area and grossly misstates I — e.g.
            # "L60x8" becomes a solid 60x8 mm bar (A=4.8e-4) instead of an
            # L60x60x8 angle (A=9.0e-4). Every element reaching here should be
            # investigated: either the profile belongs in a database, or the
            # reference string needs a parser.
            print(f"  [section][APPROX] {elem_id} ref='{ref}' not in any DB "
                  f"→ solid rectangle {name}  A={p['Area']:.3e} m² "
                  f"({itype})")
            return {"name": name, "mat_props": mat, "source": "parsed", **p}

    pts = profile_params.get("outer_curve_points")
    if pts and len(pts) >= 3:
        props = polygon_props(pts)
        if props:
            shape = classify_polygon_shape(pts)
            d = props["_d"]; bf = props["_bf"]; A = props["Area"]
            mat = resolve_material(ifc_mat_name, hint=mat_hint, authored=mat_authored)
            if shape == "I":
                match = match_i_section(d, bf, A, itype)
                if match:
                    name, entry, label = match
                    return {"name": name, "mat_props": mat, "source": label, **i_props_from_db(entry)}
                return {"name": f"I{int(d*1000)}x{int(bf*1000)}", "mat_props": mat, "source": "polygon_I", **props}
            elif shape == "L":
                xs = [pt[0] for pt in pts]; ys = [pt[1] for pt in pts]
                leg1 = max(ys)-min(ys); leg2 = max(xs)-min(xs)
                match = match_angle_section(leg1, leg2, A)
                if match:
                    name, entry, label = match
                    # use actual angle DB properties — not rect_props approximation
                    return {"name": name, "mat_props": mat, "source": label,
                            **angle_props_from_db(entry)}
                return {"name": f"L{int(leg1*1000)}x{int(leg2*1000)}", "mat_props": mat,
                        "source": "polygon_L", **props}
            else:
                name = f"{'ST' if mat_hint=='STEEL' else 'RC'}{int(bf*1000)}x{int(d*1000)}"
                return {"name": name, "mat_props": mat, "source": "polygon_bbox", **rect_props(bf, d)}

    pw = profile_params.get("outer_curve_width")
    ph = profile_params.get("outer_curve_height")
    if pw and ph and pw > 0 and ph > 0:
        name = f"{'ST' if mat_hint=='STEEL' else 'RC'}{int(pw*1000)}x{int(ph*1000)}"
        return {"name": name, "mat_props": resolve_material(ifc_mat_name, hint=mat_hint, authored=mat_authored),
                "source": "profile_bbox", **rect_props(pw, ph)}

    bw = attr.get("section", {}).get("width")
    bh = attr.get("section", {}).get("depth")
    if bw and bh and bw > 0 and bh > 0:
        # Sanity check: reject if aspect ratio > 10 or depth exceeds type-specific max.
        # For diagonal braces, section.depth often captures element length — not section depth.
        MAX_SECTION_DEPTH = {
            "brace_candidate":  0.30,
            "cable_candidate":  0.20,
            "strut_candidate":  0.30,
            "tie_candidate":    0.30,
            "beam_candidate":   0.80,
            "column_candidate": 0.60,
        }
        max_d  = MAX_SECTION_DEPTH.get(itype, 0.60)
        aspect = max(bw, bh) / min(bw, bh) if min(bw, bh) > 0 else 999.0

        if max(bw, bh) <= max_d and aspect <= 10.0:
            mat = resolve_material(ifc_mat_name, hint=mat_hint, authored=mat_authored)

            # Try DB match by outer dimensions (d=bh, bf=bw) before rect_props.
            # This correctly handles HEB300 (bw=bh=0.30) and IPE300 (bw=0.15, bh=0.30)
            # when no polygon points are available in the IFC export.
            if itype in FRAME_ITYPES:
                db_match = match_i_by_dims(bh, bw, itype)
                if db_match:
                    name, entry, label = db_match
                    print(f"  [section] {elem_id} bbox({bw*1000:.0f}×{bh*1000:.0f}mm)"
                          f" → {name} ({label})")
                    return {"name": name, "mat_props": mat,
                            "source": label, **i_props_from_db(entry)}

            # No DB match or non-frame type — use rect_props approximation
            name = f"{'ST' if mat_hint=='STEEL' else 'RC'}{int(bw*1000)}x{int(bh*1000)}"
            return {"name": name, "mat_props": mat,
                    "source": "section_bbox", **rect_props(bw, bh)}

        # else: fall through to fallback — element length was captured as section depth

    # ── Truss element leg recovery ────────────────────────────────────────────
    # For brace/cable/strut elements, section.width often captures the element's
    # diagonal LENGTH while section.depth holds the actual section leg dimension.
    # Example: width=1.87m (diagonal), depth=0.10m (L100 leg) → use depth as leg.
    if itype in TRUSS_ITYPES and bw and bh:
        leg = min(bw, bh)   # smaller value is the section dimension
        if 0.03 <= leg <= 0.30:
            mat = resolve_material(ifc_mat_name, hint=mat_hint, authored=mat_authored)

            # 1. explicit override from loads config (highest priority)
            override = (config or _DEFAULT_LOADS).get("brace_section_override")
            if override and override in DB_ANGLE:
                return {"name": override, "mat_props": mat,
                        "source": "config_override",
                        **angle_props_from_db(DB_ANGLE[override])}

            # 2. automatic match by leg dimension
            match = match_angle_by_leg(leg)
            if match:
                name, entry, label = match
                print(f"  [section] {elem_id} brace leg recovered: "
                      f"{leg*1000:.0f}mm → {name} ({label})")
                return {"name": name, "mat_props": mat,
                        "source": label, **angle_props_from_db(entry)}

    # Last resort: a generic rectangle by element type. Nothing about this
    # element's real section is known — it is a placeholder, not a model input.
    fb  = FALLBACK.get(itype, FALLBACK["beam_candidate"])
    mat = resolve_material(ifc_mat_name, hint=mat_hint, authored=mat_authored)
    print(f"  [section][FALLBACK] {elem_id} ref='{ref}' ({itype}) — "
          f"no DB match, no usable geometry → generic {fb['name']}")
    return {"name": fb["name"], "mat_props": mat, "source": "fallback", **rect_props(fb["b"], fb["h"])}
