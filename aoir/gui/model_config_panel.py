"""
model_config_panel.py — Model Abstraction Configuration Panel
4-tab GUI matching model_abstraction.py pipeline steps.

Tabs:
  1. Role Correction   — angle thresholds, cable keywords, slenderness
  2. Simplification    — level detection, snap tolerances, level Z overrides
  3. Classification    — scale, depth thresholds, fea_type defaults per role
  4. Overrides         — name patterns, group rules, element rules

Reads  : <case>/data/ao_ir/attributes.json + geometry.json  (for live preview)
         <case>/data/ao_ir_abstracted/abstraction_report.json (if available)
Writes : <case>/config/model_config.json
"""

import json
import math
import os
import tkinter as tk
from tkinter import ttk
from collections import defaultdict

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────
from aoir import paths

ATTR_FILE   = os.path.join(paths.AO_IR_DIR,    "attributes.json")
GEOM_FILE   = os.path.join(paths.AO_IR_DIR,    "geometry.json")
REPORT_FILE = os.path.join(paths.ABSTRACT_DIR, "abstraction_report.json")
CONFIG_FILE = paths.MODEL_CONFIG

# ─────────────────────────────────────────────────────────────────────────────
# Theme
# ─────────────────────────────────────────────────────────────────────────────
BG       = "#1e1e2e"
BG2      = "#313244"
BG3      = "#181825"
BG4      = "#27273d"
FG       = "#cdd6f4"
ACCENT   = "#89b4fa"
GREEN    = "#a6e3a1"
RED      = "#f38ba8"
YELLOW   = "#f9e2af"
ORANGE   = "#fab387"
PURPLE   = "#cba6f7"
TEAL     = "#89dceb"
MUTED    = "#6c7086"

ROLE_COLORS = {
    "beam":    ACCENT,  "column":  GREEN,  "brace":  ORANGE,
    "cable":   TEAL,    "strut":   TEAL,   "tie":    TEAL,
    "wall":    PURPLE,  "slab":    PURPLE, "member": YELLOW,
    "plate":   YELLOW,  "review":  MUTED,  "glass_panel": FG,
}

# ─────────────────────────────────────────────────────────────────────────────
# Defaults
# ─────────────────────────────────────────────────────────────────────────────
DEFAULTS = {
    "role_correction": {
        "brace_angle_threshold": 20.0,
        "beam_angle_threshold":  70.0,
        "cable_keywords":        ["cable", "cavo", "tirante", "rod", "strand"],
        "min_cable_slenderness": 30.0,
        "role_disposition": {
            "beam":             "fea_model",
            "column":           "fea_model",
            "brace":            "fea_model",
            "strut":            "fea_model",
            "tie":              "fea_model",
            "cable":            "fea_model",
            "wall":             "fea_model",
            "slab":             "fea_model",
            "member_structural":"fea_model",
            "member":           "auto",
            "plate":            "auto",
            "plate_structural": "auto",
            "glass_panel":      "load_geometry",
            "curtain_wall":     "load_geometry",
            "footing":          "load_geometry",
            "review":           "auto",
            "non_structural":   "excluded",
            "railing":          "excluded",
            "stair":            "excluded",
            "furniture":        "excluded",
        },
    },
    "simplification": {
        "level_gap":          0.5,
        "level_snap_tol":     0.3,
        "brace_gap_tol":      0.2,
        "min_element_length": 0.05,
        "level_roles":        ["column", "beam"],
        "extra_levels":       [],
        "diaphragms":         {},
        "level_overrides":    {},
        "remap_levels":       [],
        "gather_bands":       {},
        "remap_tol":          0.05,
    },
    "classification": {
        "scale": "global",
        "region": {
            "enabled":    False,
            "type":       "level_range",
            "level_min":  "",
            "level_max":  "",
            "x_min": None, "x_max": None,
            "y_min": None, "y_max": None,
            "z_min": None, "z_max": None,
            "outside_tag": "load_geometry",
        },
        "depth_thresholds": {
            "member_min_depth":             0.3,
            "plate_min_depth":              0.2,
            "review_min_depth":             0.3,
            "review_load_bearing_required": True,
        },
        "fea_type_defaults": {
            "beam":             "1D beam",
            "column":           "1D beam",
            "brace":            "1D truss",
            "strut":            "1D truss",
            "tie":              "1D truss",
            "cable":            "1D cable",
            "wall":             "2D shell",
            "slab":             "2D shell",
            "plate":            "1D beam",
            "member":           "1D beam",
            "glass_panel":      "load only",
            "curtain_wall":     "load only",
        },
    },
    "overrides": {
        "group_rules":   [],
        "element_rules": [],
    },
    "exclude_name_patterns": [],
    "excluded_element_ids":  [],
    "fea_types_by_id":       {},
}

FEA_TYPE_OPTIONS = ["1D beam", "1D truss", "1D cable", "2D shell",
                    "rigid diaphragm", "load only"]
SCALE_OPTIONS    = ["global", "detailed"]

# elevation-strip element colors by role
ROLE_COLORS = {
    "column": "#89b4fa",   # blue
    "beam":   "#a6e3a1",   # green
    "brace":  "#fab387",   # orange
    "slab":   "#f9e2af",   # yellow
    "plate":  "#f5c2e7",   # pink
    "member": "#94e2d5",   # teal
    "other":  "#6c7086",   # muted
}


# ─────────────────────────────────────────────────────────────────────────────
# Geometry helpers (local copy — no dependency on model_abstraction)
# ─────────────────────────────────────────────────────────────────────────────
def _vec(geom):
    geo = (geom or {}).get("geometry") or {}
    s, e = geo.get("start"), geo.get("end")
    if not s or not e: return None
    return (e[0]-s[0], e[1]-s[1], e[2]-s[2])

def _angle_from_vertical(geom):
    v = _vec(geom)
    if not v: return None
    dx, dy, dz = v
    L = math.sqrt(dx**2 + dy**2 + dz**2)
    if L < 1e-6: return None
    return math.degrees(math.acos(abs(dz) / L))

def _length(geom):
    v = _vec(geom)
    return math.sqrt(sum(c**2 for c in v)) if v else None

def _topz(geom):
    geo = (geom or {}).get("geometry") or {}
    s, e = geo.get("start"), geo.get("end")
    if not s or not e: return None
    return max(s[2], e[2])

def _botz(geom):
    geo = (geom or {}).get("geometry") or {}
    s, e = geo.get("start"), geo.get("end")
    if not s or not e: return None
    return min(s[2], e[2])


# ─────────────────────────────────────────────────────────────────────────────
# Data loader
# ─────────────────────────────────────────────────────────────────────────────
def load_elements():
    if not os.path.exists(ATTR_FILE) or not os.path.exists(GEOM_FILE):
        return None
    with open(ATTR_FILE) as f: attrs = json.load(f)
    with open(GEOM_FILE)  as f: geoms = json.load(f)
    geom_map = {g["element_id"]: g for g in geoms}

    elements = []
    for elem in attrs.get("elements", []):
        eid     = elem["element_id"]
        geom    = geom_map.get(eid, {})
        section = elem.get("section") or {}
        geo     = geom.get("geometry") or {}
        s, e    = geo.get("start"), geo.get("end")
        depth   = section.get("depth", 0.0) or 0.0
        length  = _length(geom)
        angle   = _angle_from_vertical(geom)
        topz    = _topz(geom)
        botz    = _botz(geom)
        midz    = ((s[2]+e[2])/2.0) if s and e else None
        elements.append({
            "element_id": eid,
            "role":       elem.get("role", "unknown"),
            "name":       elem.get("name") or "",
            "profile":    section.get("reference") or "—",
            "depth":      round(depth, 3),
            "material":   (elem.get("material") or {}).get("name") or "—",
            "length":     round(length, 3) if length is not None else None,
            "angle":      round(angle, 1)  if angle  is not None else None,
            "topz":       round(topz,  3)  if topz   is not None else None,
            "botz":       round(botz,  3)  if botz   is not None else None,
            "midz":       round(midz,  3)  if midz   is not None else None,
        })
    return elements


def load_report():
    if os.path.exists(REPORT_FILE):
        with open(REPORT_FILE) as f:
            return json.load(f)
    return None


def load_config():
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE) as f:
            saved = json.load(f)
        # deep merge with defaults
        cfg = json.loads(json.dumps(DEFAULTS))
        for k, v in saved.items():
            if isinstance(v, dict) and k in cfg and isinstance(cfg[k], dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
        return cfg
    return json.loads(json.dumps(DEFAULTS))


# ─────────────────────────────────────────────────────────────────────────────
# Reusable widgets
# ─────────────────────────────────────────────────────────────────────────────
def label(parent, text, fg=FG, font=("Consolas", 9), **kw):
    return tk.Label(parent, text=text, bg=BG, fg=fg, font=font, **kw)

def section_header(parent, text):
    tk.Label(parent, text=text, bg=BG, fg=MUTED,
             font=("Consolas", 8, "bold")).pack(anchor="w", padx=14, pady=(10, 2))

def separator(parent):
    ttk.Separator(parent, orient="horizontal").pack(fill="x", padx=10, pady=4)

def param_row(parent, text, var, unit="", width=8):
    row = tk.Frame(parent, bg=BG)
    row.pack(fill="x", padx=14, pady=2)
    tk.Label(row, text=text, bg=BG, fg=FG,
             font=("Consolas", 9), width=30, anchor="w").pack(side="left")
    tk.Entry(row, textvariable=var, bg=BG3, fg=FG,
             font=("Consolas", 9), width=width, relief="flat",
             insertbackground=FG).pack(side="left", padx=4)
    if unit:
        tk.Label(row, text=unit, bg=BG, fg=MUTED,
                 font=("Consolas", 8)).pack(side="left")
    return row

def scrollable_frame(parent):
    """Returns (outer_frame, inner_frame) with vertical scrollbar."""
    outer = tk.Frame(parent, bg=BG)
    canvas = tk.Canvas(outer, bg=BG, highlightthickness=0)
    sb = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=sb.set)
    sb.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)
    inner = tk.Frame(canvas, bg=BG)
    win   = canvas.create_window((0, 0), window=inner, anchor="nw")

    def _resize(e):
        canvas.configure(scrollregion=canvas.bbox("all"))
        canvas.itemconfig(win, width=canvas.winfo_width())
    inner.bind("<Configure>", _resize)
    canvas.bind("<Configure>", lambda e: canvas.itemconfig(win, width=e.width))

    def _scroll(e):
        canvas.yview_scroll(int(-1*(e.delta/120)), "units")
    canvas.bind_all("<MouseWheel>", _scroll)

    return outer, inner, canvas


# ─────────────────────────────────────────────────────────────────────────────
# Main panel
# ─────────────────────────────────────────────────────────────────────────────
class ConfigPanel(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Model Abstraction — Configuration")
        self.configure(bg=BG)
        self.minsize(860, 640)
        self.geometry("1000x760")
        self.resizable(True, True)

        self.cfg      = load_config()
        self.elements = load_elements()
        self.report   = load_report()

        self._init_vars()
        self._build_ui()

    # ── Variable init ─────────────────────────────────────────────────────────
    def _init_vars(self):
        rc = self.cfg["role_correction"]
        sc = self.cfg["simplification"]
        cl = self.cfg["classification"]

        # Tab 1
        self.v_brace_angle  = tk.StringVar(value=str(rc["brace_angle_threshold"]))
        self.v_beam_angle   = tk.StringVar(value=str(rc["beam_angle_threshold"]))
        self.v_slenderness  = tk.StringVar(value=str(rc["min_cable_slenderness"]))
        self.cable_kw_vars  = []  # filled in build
        # per-role disposition
        default_disp = DEFAULTS["role_correction"]["role_disposition"]
        saved_disp   = rc.get("role_disposition", {})
        self.role_disp_vars = {
            role: tk.StringVar(value=saved_disp.get(role, default_disp.get(role, "auto")))
            for role in default_disp
        }

        # Tab 2
        self.v_level_gap    = tk.StringVar(value=str(sc["level_gap"]))
        self.v_snap_tol     = tk.StringVar(value=str(sc["level_snap_tol"]))
        self.v_brace_gap    = tk.StringVar(value=str(sc["brace_gap_tol"]))
        self.v_min_len      = tk.StringVar(value=str(sc["min_element_length"]))
        self.v_remap_tol    = tk.StringVar(value=str(sc.get("remap_tol", 0.05)))
        self.level_override_vars = {}  # label → StringVar
        self.level_remap_vars    = {}  # label → StringVar (target label or "")
        self.level_diaph_vars    = {}  # label → StringVar (rigid|semi_rigid|none)
        self._extra_levels = list(sc.get("extra_levels", []))  # user-added Z list
        self._saved_diaph  = dict(sc.get("diaphragms", {}))
        self.v_preview_gather = tk.BooleanVar(value=False)
        self._saved_remaps = {r["from"]: r["to"]
                              for r in sc.get("remap_levels", [])
                              if r.get("from") and r.get("to")}

        # Tab 3
        self.v_scale        = tk.StringVar(value=cl["scale"])
        reg = cl.get("region", DEFAULTS["classification"]["region"])
        self.v_region_enabled  = tk.BooleanVar(value=reg.get("enabled", False))
        self.v_region_type     = tk.StringVar(value=reg.get("type", "level_range"))
        self.v_region_lmin     = tk.StringVar(value=reg.get("level_min", ""))
        self.v_region_lmax     = tk.StringVar(value=reg.get("level_max", ""))
        self.v_region_xmin     = tk.StringVar(value=str(reg["x_min"]) if reg.get("x_min") is not None else "")
        self.v_region_xmax     = tk.StringVar(value=str(reg["x_max"]) if reg.get("x_max") is not None else "")
        self.v_region_ymin     = tk.StringVar(value=str(reg["y_min"]) if reg.get("y_min") is not None else "")
        self.v_region_ymax     = tk.StringVar(value=str(reg["y_max"]) if reg.get("y_max") is not None else "")
        self.v_region_zmin     = tk.StringVar(value=str(reg["z_min"]) if reg.get("z_min") is not None else "")
        self.v_region_zmax     = tk.StringVar(value=str(reg["z_max"]) if reg.get("z_max") is not None else "")
        self.v_region_outside  = tk.StringVar(value=reg.get("outside_tag", "load_geometry"))
        dt = cl["depth_thresholds"]
        self.v_member_depth = tk.StringVar(value=str(dt["member_min_depth"]))
        self.v_plate_depth  = tk.StringVar(value=str(dt["plate_min_depth"]))
        self.v_review_depth = tk.StringVar(value=str(dt["review_min_depth"]))
        self.v_review_lb    = tk.BooleanVar(value=dt["review_load_bearing_required"])
        self.fea_type_vars  = {}  # role → StringVar

        # Tab 4
        self.pattern_vars   = []
        self.group_rules    = list(self.cfg["overrides"]["group_rules"])
        self.element_rules  = list(self.cfg["overrides"]["element_rules"])
        self.fea_types_by_id= dict(self.cfg.get("fea_types_by_id", {}))

    # ── UI skeleton ───────────────────────────────────────────────────────────
    def _build_ui(self):
        # header
        hdr = tk.Frame(self, bg=BG2)
        hdr.pack(fill="x")
        tk.Label(hdr, text="Model Abstraction  —  Configuration",
                 bg=BG2, fg=ACCENT, font=("Consolas", 11, "bold")
                 ).pack(side="left", padx=14, pady=8)

        if self.elements:
            tk.Label(hdr, text=f"{len(self.elements)} elements loaded",
                     bg=BG2, fg=MUTED, font=("Consolas", 8)
                     ).pack(side="right", padx=14)

        # notebook
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TNotebook",           background=BG,  borderwidth=0)
        style.configure("TNotebook.Tab",       background=BG2, foreground=MUTED,
                        font=("Consolas", 9),  padding=(12, 5))
        style.map("TNotebook.Tab",
                  background=[("selected", BG3)],
                  foreground=[("selected", ACCENT)])

        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=0, pady=0)

        self._build_tab1()
        self._build_tab2()
        self._build_tab3()
        self._build_tab4()

        # footer
        foot = tk.Frame(self, bg=BG2)
        foot.pack(fill="x", side="bottom")
        tk.Button(foot, text="✔  Save & Close", bg=GREEN, fg=BG,
                  font=("Consolas", 10, "bold"), relief="flat", cursor="hand2",
                  command=self._save).pack(side="left", padx=10, pady=6)
        tk.Button(foot, text="✖  Cancel", bg=BG2, fg=MUTED,
                  font=("Consolas", 9), relief="flat", cursor="hand2",
                  command=self.destroy).pack(side="left")
        self.status = tk.Label(foot, text="", bg=BG2, fg=GREEN, font=("Consolas", 8))
        self.status.pack(side="right", padx=14)

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 1 — Role Correction
    # ─────────────────────────────────────────────────────────────────────────
    def _build_tab1(self):
        tab = tk.Frame(self.nb, bg=BG)
        self.nb.add(tab, text="1 · Role Correction")

        outer, inner, _ = scrollable_frame(tab)
        outer.pack(fill="both", expand=True)

        section_header(inner, "ANGLE-BASED RECLASSIFICATION")
        tk.Label(inner,
                 text="Columns are reclassified by their angle from vertical.",
                 bg=BG, fg=MUTED, font=("Consolas", 8)).pack(anchor="w", padx=14)

        param_row(inner, "Brace angle threshold",  self.v_brace_angle, "°  (column→brace if angle >)")
        param_row(inner, "Beam  angle threshold",  self.v_beam_angle,  "°  (column→beam  if angle >)")

        # live preview
        if self.elements:
            self._role_correction_preview(inner)

        separator(inner)
        section_header(inner, "CABLE DETECTION")
        tk.Label(inner,
                 text="Members matching keywords or slenderness ratio → cable.",
                 bg=BG, fg=MUTED, font=("Consolas", 8)).pack(anchor="w", padx=14)

        param_row(inner, "Min slenderness L/d → brace", self.v_slenderness, "")

        # cable keywords
        kw_frame = tk.Frame(inner, bg=BG)
        kw_frame.pack(fill="x", padx=14, pady=6)
        tk.Label(kw_frame, text="Cable keywords:", bg=BG, fg=FG,
                 font=("Consolas", 9)).pack(anchor="w")

        self.kw_list = tk.Frame(kw_frame, bg=BG)
        self.kw_list.pack(fill="x", pady=4)
        for kw in self.cfg["role_correction"]["cable_keywords"]:
            self._add_kw_chip(kw)

        add_row = tk.Frame(kw_frame, bg=BG)
        add_row.pack(anchor="w")
        self.kw_entry = tk.Entry(add_row, bg=BG3, fg=FG, font=("Consolas", 9),
                                 width=16, relief="flat", insertbackground=FG)
        self.kw_entry.pack(side="left", padx=(0, 6))
        tk.Button(add_row, text="+ Add", bg=BG2, fg=ACCENT,
                  font=("Consolas", 8), relief="flat", cursor="hand2",
                  command=self._add_kw).pack(side="left")

        separator(inner)
        section_header(inner, "ROLE DISPOSITION")
        tk.Label(inner,
                 text="Set default pipeline destination per role.\n"
                      "auto = use depth/criteria logic (Tab 3).",
                 bg=BG, fg=MUTED, font=("Consolas", 8), justify="left"
                 ).pack(anchor="w", padx=14)

        DISP_OPTIONS = ["fea_model", "load_geometry", "excluded", "auto"]
        DISP_COLORS  = {
            "fea_model":     GREEN,
            "load_geometry": YELLOW,
            "excluded":      RED,
            "auto":          MUTED,
        }

        grid = tk.Frame(inner, bg=BG)
        grid.pack(fill="x", padx=14, pady=6)

        # header
        hdr = tk.Frame(grid, bg=BG3)
        hdr.pack(fill="x", pady=(0, 2))
        for txt, w in [("Role", 18), ("Disposition", 16), ("Count", 6)]:
            tk.Label(hdr, text=txt, bg=BG3, fg=MUTED,
                     font=("Consolas", 7, "bold"), width=w,
                     anchor="w").pack(side="left", padx=4, pady=2)

        # count elements per role from loaded data
        role_counts = {}
        if self.elements:
            for e in self.elements:
                role_counts[e["role"]] = role_counts.get(e["role"], 0) + 1

        for i, (role, var) in enumerate(self.role_disp_vars.items()):
            row = tk.Frame(grid, bg=BG if i % 2 == 0 else BG4)
            row.pack(fill="x", pady=1)
            bg = row["bg"]
            color = ROLE_COLORS.get(role, FG)
            tk.Label(row, text=role, bg=bg, fg=color,
                     font=("Consolas", 9), width=18,
                     anchor="w").pack(side="left", padx=4, pady=2)

            def _make_disp_row(r, v, opts, colors, bg_):
                for opt in opts:
                    col = colors.get(opt, FG)
                    rb = tk.Radiobutton(r, text=opt, variable=v, value=opt,
                                        bg=bg_, fg=col, selectcolor=BG2,
                                        activebackground=bg_,
                                        font=("Consolas", 8))
                    rb.pack(side="left", padx=3)

            _make_disp_row(row, var, DISP_OPTIONS, DISP_COLORS, bg)
            count = role_counts.get(role, 0)
            tk.Label(row, text=str(count) if count else "—", bg=bg, fg=MUTED,
                     font=("Consolas", 8), width=6,
                     anchor="w").pack(side="left", padx=4)

    def _role_correction_preview(self, parent):
        """Show how many columns would be reclassified at current thresholds."""
        sep = tk.Frame(parent, bg=BG4, height=1)
        sep.pack(fill="x", padx=14, pady=6)

        preview_frame = tk.Frame(parent, bg=BG4)
        preview_frame.pack(fill="x", padx=14, pady=(0, 8))
        tk.Label(preview_frame, text="LIVE PREVIEW", bg=BG4, fg=MUTED,
                 font=("Consolas", 7, "bold")).pack(anchor="w", padx=8, pady=(4, 0))

        self._rc_preview_inner = tk.Frame(preview_frame, bg=BG4)
        self._rc_preview_inner.pack(fill="x", padx=8, pady=4)

        tk.Button(preview_frame, text="↺ Refresh preview", bg=BG2, fg=ACCENT,
                  font=("Consolas", 8), relief="flat", cursor="hand2",
                  command=self._refresh_rc_preview).pack(anchor="w", padx=8, pady=(0, 6))
        self._refresh_rc_preview()

    def _refresh_rc_preview(self):
        for w in self._rc_preview_inner.winfo_children():
            w.destroy()
        if not self.elements:
            return
        try:
            bt = float(self.v_brace_angle.get())
            bm = float(self.v_beam_angle.get())
        except ValueError:
            return

        cols    = [e for e in self.elements if e["role"] == "column"]
        to_brace= [e for e in cols if e["angle"] is not None and bt < e["angle"] <= bm]
        to_beam = [e for e in cols if e["angle"] is not None and e["angle"] > bm]
        ok      = [e for e in cols if e["angle"] is None or e["angle"] <= bt]

        for text, count, color in [
            (f"column → stays column", len(ok),       GREEN),
            (f"column → brace",        len(to_brace), ORANGE),
            (f"column → beam",         len(to_beam),  ACCENT),
        ]:
            row = tk.Frame(self._rc_preview_inner, bg=BG4)
            row.pack(anchor="w")
            tk.Label(row, text=f"  {count:>4}  {text}", bg=BG4, fg=color,
                     font=("Consolas", 8)).pack(side="left")

    def _add_kw_chip(self, kw):
        var = tk.StringVar(value=kw)
        self.cable_kw_vars.append(var)
        chip = tk.Frame(self.kw_list, bg=BG2)
        chip.pack(side="left", padx=2, pady=2)
        tk.Label(chip, text=kw, bg=BG2, fg=TEAL,
                 font=("Consolas", 8), padx=6).pack(side="left")
        tk.Button(chip, text="✖", bg=BG2, fg=MUTED,
                  font=("Consolas", 7), relief="flat", cursor="hand2",
                  command=lambda c=chip, v=var: self._remove_kw(c, v)
                  ).pack(side="left")

    def _add_kw(self):
        val = self.kw_entry.get().strip().lower()
        if val:
            self._add_kw_chip(val)
            self.kw_entry.delete(0, "end")

    def _remove_kw(self, chip, var):
        if var in self.cable_kw_vars:
            self.cable_kw_vars.remove(var)
        chip.destroy()

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 2 — Simplification
    # ─────────────────────────────────────────────────────────────────────────
    def _build_tab2(self):
        tab = tk.Frame(self.nb, bg=BG)
        self.nb.add(tab, text="2 · Levels & Geometry")

        outer, inner, _ = scrollable_frame(tab)
        outer.pack(fill="both", expand=True)

        section_header(inner, "LEVEL DETECTION")
        tk.Label(inner,
                 text="Levels detected from column end nodes (top + bottom), clustered by gap tolerance.",
                 bg=BG, fg=MUTED, font=("Consolas", 8)).pack(anchor="w", padx=14)

        param_row(inner, "Level gap (cluster tolerance)", self.v_level_gap,  "m")
        param_row(inner, "Node snap tolerance",           self.v_snap_tol,   "m")

        section_header(inner, "ELEVATION (Z) — levels & elements by role")
        legend = tk.Frame(inner, bg=BG)
        legend.pack(anchor="w", padx=14, pady=(0, 2))
        for role, col in ROLE_COLORS.items():
            tk.Label(legend, text="●", bg=BG, fg=col,
                     font=("Consolas", 9)).pack(side="left", padx=(6, 1))
            tk.Label(legend, text=role, bg=BG, fg=MUTED,
                     font=("Consolas", 8)).pack(side="left")
        tk.Checkbutton(legend, text="preview gathered", variable=self.v_preview_gather,
                       bg=BG, fg=ACCENT, selectcolor=BG2, activebackground=BG,
                       font=("Consolas", 8),
                       command=lambda: self._detect_levels_preview()
                       ).pack(side="left", padx=(16, 0))
        self._elev_canvas = tk.Canvas(inner, bg=BG3, height=260,
                                      highlightthickness=1,
                                      highlightbackground=BG2)
        self._elev_canvas.pack(fill="x", padx=14, pady=(2, 6))

        separator(inner)
        section_header(inner, "NEAR-LEVEL ELEMENTS")
        param_row(inner, "Gap flag tolerance",  self.v_brace_gap,  "m")
        tk.Label(inner,
                 text="End nodes within this gap of a level but not auto-snapped. Any role: brace, beam, slab, etc.",
                 bg=BG, fg=MUTED, font=("Consolas", 8)).pack(anchor="w", padx=14)

        self._gap_flag_frame = tk.Frame(inner, bg=BG)
        self._gap_flag_frame.pack(fill="x", padx=14, pady=4)
        self._render_gap_flags()

        separator(inner)
        section_header(inner, "SHORT ELEMENTS")
        param_row(inner, "Min element length (flag)",     self.v_min_len,    "m")

        separator(inner)
        section_header(inner, "LEVEL Z OVERRIDES  /  MERGE")
        tk.Label(inner,
                 text="Override Z: set a level's Z manually (blank = auto).  "
                      "Merge →: merge this level into the chosen one (columns ending here extend up).",
                 bg=BG, fg=MUTED, font=("Consolas", 8), justify="left").pack(anchor="w", padx=14)
        param_row(inner, "Merge Z-band tolerance", self.v_remap_tol, "m  (padding around source envelope)")

        self._level_table_frame = tk.Frame(inner, bg=BG)
        self._level_table_frame.pack(fill="x", padx=14, pady=6)

        tk.Button(inner, text="↺ Detect levels now", bg=BG2, fg=ACCENT,
                  font=("Consolas", 8), relief="flat", cursor="hand2",
                  command=self._detect_levels_preview).pack(anchor="w", padx=14, pady=(0, 8))

        self._detect_levels_preview()

    def _level_population(self):
        """Z values fed into clustering: top + bottom of every element whose
        role is in level_roles (default column+beam). Beams pin floor levels
        even where no element is tagged 'column'."""
        if not self.elements:
            return []
        roles = self.cfg["simplification"].get("level_roles", ["column", "beam"])
        sel = [e for e in self.elements if e["role"] in roles]
        pop  = [e["topz"] for e in sel if e["topz"] is not None]
        pop += [e["botz"] for e in sel if e.get("botz") is not None]
        return pop

    def _detect_levels_preview(self):
        for w in self._level_table_frame.winfo_children():
            w.destroy()
        if not self.elements:
            tk.Label(self._level_table_frame, text="No elements loaded.",
                     bg=BG, fg=MUTED, font=("Consolas", 8)).pack()
            return

        try:
            gap = float(self.v_level_gap.get())
        except ValueError:
            gap = 0.5

        col_tops = sorted(self._level_population())
        if not col_tops:
            tk.Label(self._level_table_frame, text="No level-defining elements found.",
                     bg=BG, fg=MUTED, font=("Consolas", 8)).pack()
            return

        levels = self._cluster_levels(sorted(col_tops), gap)
        # inject user-added levels (labeled A1,A2… so detected labels don't renumber)
        existing_z = [lvl["z"] for lvl in levels]
        for i, z in enumerate(sorted(set(self._extra_levels))):
            if any(abs(z - ez) <= 1e-6 for ez in existing_z):
                continue
            levels.append({"label": f"A{i+1}", "z": round(float(z), 4),
                           "z_min": round(float(z), 4), "z_max": round(float(z), 4),
                           "col_count": 0, "user_added": True})
        saved_overrides = self.cfg["simplification"].get("level_overrides", {})

        # header
        hdr = tk.Frame(self._level_table_frame, bg=BG3)
        hdr.pack(fill="x", pady=(0, 2))
        for txt, w in [("Level", 6), ("Auto Z (m)", 10), ("Z min", 8),
                       ("Z max", 8), ("Cols", 5), ("Override Z", 10),
                       ("Merge →", 8), ("Diaph.", 10), ("Gather ±", 8)]:
            tk.Label(hdr, text=txt, bg=BG3, fg=MUTED,
                     font=("Consolas", 8, "bold"), width=w,
                     anchor="w").pack(side="left", padx=4, pady=3)

        report_levels = {}
        if self.report:
            for rl in self.report.get("simplification", {}).get("levels", []):
                report_levels[rl["label"]] = rl

        self.level_override_vars = {}
        self.level_remap_vars    = {}
        self.level_diaph_vars    = {}
        self.level_gather_vars   = {}
        saved_gather = self.cfg["simplification"].get("gather_bands", {})
        all_labels = [lvl["label"] for lvl in levels]
        for lvl in levels:
            row = tk.Frame(self._level_table_frame, bg=BG)
            row.pack(fill="x", pady=1)
            lbl_fg = ORANGE if lvl.get("user_added") else FG
            for txt, w in [
                (lvl["label"],          6),
                (f"{lvl['z']:.3f}",    10),
                (f"{lvl['z_min']:.3f}", 8),
                (f"{lvl['z_max']:.3f}", 8),
                (str(lvl["col_count"]), 5),
            ]:
                tk.Label(row, text=txt, bg=BG, fg=lbl_fg,
                         font=("Consolas", 8), width=w,
                         anchor="w").pack(side="left", padx=4)
            saved = saved_overrides.get(lvl["label"], "")
            var = tk.StringVar(value=str(saved) if saved else "")
            self.level_override_vars[lvl["label"]] = var
            tk.Entry(row, textvariable=var, bg=BG3, fg=YELLOW,
                     font=("Consolas", 8), width=8, relief="flat",
                     insertbackground=FG).pack(side="left", padx=4)

            # merge-into dropdown: pick another level to merge THIS one into
            rvar = tk.StringVar(value=self._saved_remaps.get(lvl["label"], ""))
            self.level_remap_vars[lvl["label"]] = rvar
            targets = [""] + [l for l in all_labels if l != lvl["label"]]
            ttk.Combobox(row, textvariable=rvar, values=targets, width=6,
                         state="readonly", font=("Consolas", 8)).pack(side="left", padx=4)

            # diaphragm decision for this level (default none)
            dvar = tk.StringVar(value=self._saved_diaph.get(lvl["label"], "none"))
            self.level_diaph_vars[lvl["label"]] = dvar
            dcb = ttk.Combobox(row, textvariable=dvar,
                               values=["none", "rigid", "semi_rigid"],
                               width=9, state="readonly", font=("Consolas", 8))
            dcb.pack(side="left", padx=4)
            dcb.bind("<<ComboboxSelected>>",
                     lambda e, L=levels: self._draw_elevation(L))

            # gather band: pull all nodes within ±band onto this level (blank = off)
            gsaved = saved_gather.get(lvl["label"], "")
            gvar = tk.StringVar(value=str(gsaved) if gsaved else "")
            self.level_gather_vars[lvl["label"]] = gvar
            ge = tk.Entry(row, textvariable=gvar, bg=BG3, fg=ACCENT,
                          font=("Consolas", 8), width=7, relief="flat",
                          insertbackground=FG)
            ge.pack(side="left", padx=4)
            ge.bind("<KeyRelease>", lambda e, L=levels: self._draw_elevation(L))

            # candidate Z values from other roles near this level (last run only)
            rl = report_levels.get(lvl["label"])
            candidates = [c for c in (rl.get("candidates", []) if rl else []) if c["role"] != "column"]
            if candidates:
                crow = tk.Frame(self._level_table_frame, bg=BG)
                crow.pack(fill="x", pady=(0, 3), padx=(20, 0))
                tk.Label(crow, text="candidates:", bg=BG, fg=MUTED,
                         font=("Consolas", 7)).pack(side="left", padx=(0, 4))
                for c in candidates:
                    tk.Label(crow, text=f"{c['role']}={c['z']:.3f}({c['count']})",
                             bg=BG, fg=YELLOW, font=("Consolas", 7)).pack(side="left", padx=(0, 4))
                    tk.Button(crow, text="use", bg=BG2, fg=GREEN, font=("Consolas", 7),
                              relief="flat", cursor="hand2",
                              command=lambda v=var, z=c["z"]: v.set(str(z))
                              ).pack(side="left", padx=(0, 8))

        # ── add-level control ──────────────────────────────────────────────────
        addrow = tk.Frame(self._level_table_frame, bg=BG)
        addrow.pack(fill="x", pady=(6, 2))
        tk.Label(addrow, text="+ Add level at Z =", bg=BG, fg=GREEN,
                 font=("Consolas", 8)).pack(side="left", padx=(4, 4))
        add_var = tk.StringVar()
        tk.Entry(addrow, textvariable=add_var, bg=BG3, fg=GREEN,
                 font=("Consolas", 8), width=8, relief="flat",
                 insertbackground=FG).pack(side="left")
        tk.Label(addrow, text="m", bg=BG, fg=MUTED,
                 font=("Consolas", 8)).pack(side="left", padx=(2, 8))
        tk.Button(addrow, text="add", bg=BG2, fg=GREEN, font=("Consolas", 8),
                  relief="flat", cursor="hand2",
                  command=lambda: self._add_extra_level(add_var)
                  ).pack(side="left")
        if self._extra_levels:
            rmrow = tk.Frame(self._level_table_frame, bg=BG)
            rmrow.pack(fill="x", pady=(0, 2))
            tk.Label(rmrow, text="added:", bg=BG, fg=MUTED,
                     font=("Consolas", 7)).pack(side="left", padx=(4, 4))
            for z in sorted(set(self._extra_levels)):
                chip = tk.Frame(rmrow, bg=BG4)
                chip.pack(side="left", padx=3)
                tk.Label(chip, text=f"{z:.3f}", bg=BG4, fg=ORANGE,
                         font=("Consolas", 7)).pack(side="left", padx=(4, 2))
                tk.Button(chip, text="✕", bg=BG4, fg=RED, font=("Consolas", 7),
                          relief="flat", cursor="hand2",
                          command=lambda zz=z: self._remove_extra_level(zz)
                          ).pack(side="left")

        # redraw the elevation strip with the freshly detected levels
        self._draw_elevation(levels)

    def _add_extra_level(self, var):
        try:
            z = float(var.get())
        except (ValueError, TypeError):
            return
        if not any(abs(z - e) <= 1e-6 for e in self._extra_levels):
            self._extra_levels.append(z)
        var.set("")
        self._detect_levels_preview()

    def _remove_extra_level(self, z):
        self._extra_levels = [e for e in self._extra_levels if abs(e - z) > 1e-6]
        self._detect_levels_preview()

    def _draw_elevation(self, levels):
        cv = getattr(self, "_elev_canvas", None)
        if cv is None:
            return
        cv.delete("all")
        cv.update_idletasks()
        W = cv.winfo_width() or 700
        H = int(cv["height"])
        pad_t, pad_b, pad_l, pad_r = 14, 22, 60, 14
        plot_h = H - pad_t - pad_b
        plot_w = W - pad_l - pad_r

        if not self.elements:
            cv.create_text(W//2, H//2, text="No elements loaded.",
                           fill=MUTED, font=("Consolas", 9))
            return

        # gather (role, z) points from element end Z (top + bottom)
        pts = []
        for e in self.elements:
            role = e.get("role", "other")
            for zk in ("topz", "botz"):
                z = e.get(zk)
                if z is not None:
                    pts.append((role, z))
        if not pts:
            cv.create_text(W//2, H//2, text="No Z data.", fill=MUTED,
                           font=("Consolas", 9))
            return

        # optional preview: move each point to the level it would snap/gather to
        preview = getattr(self, "v_preview_gather", None)
        if preview is not None and preview.get():
            try:
                snap_tol = float(self.v_snap_tol.get())
            except (ValueError, AttributeError):
                snap_tol = 0.3
            gather_vars = getattr(self, "level_gather_vars", {})
            lvl_z = {lvl["label"]: lvl["z"] for lvl in levels}
            bands = {}
            for lbl, lz in lvl_z.items():
                gv = gather_vars.get(lbl)
                try:
                    b = float(gv.get()) if gv and gv.get().strip() else 0.0
                except ValueError:
                    b = 0.0
                bands[lbl] = max(b, snap_tol)  # gather band OR global snap, whichever wider

            def _preview_z(z):
                best, bestd = z, 1e9
                for lbl, lz in lvl_z.items():
                    d = abs(z - lz)
                    if d <= bands[lbl] and d < bestd:
                        best, bestd = lz, d
                return best
            pts = [(role, _preview_z(z)) for role, z in pts]

        zs = [z for _, z in pts]
        zmin, zmax = min(zs), max(zs)
        if zmax - zmin < 1e-6:
            zmax = zmin + 1.0
        span = zmax - zmin

        def y_of(z):  # high Z at top
            return pad_t + (zmax - z) / span * plot_h

        # role lanes across the width
        roles_present = [r for r in ROLE_COLORS if any(p[0] == r for p in pts)]
        if not roles_present:
            roles_present = ["other"]
        lane_w = plot_w / len(roles_present)
        lane_x = {r: pad_l + i * lane_w + lane_w / 2
                  for i, r in enumerate(roles_present)}

        # axis line + Z ticks
        cv.create_line(pad_l, pad_t, pad_l, pad_t + plot_h, fill=BG2)
        nticks = 6
        for i in range(nticks + 1):
            z = zmin + span * i / nticks
            y = y_of(z)
            cv.create_line(pad_l - 4, y, pad_l, y, fill=MUTED)
            cv.create_text(pad_l - 6, y, text=f"{z:.1f}", fill=MUTED,
                           font=("Consolas", 7), anchor="e")

        # element dots, jittered within lane
        import random as _r
        _r.seed(0)
        for role, z in pts:
            col = ROLE_COLORS.get(role, ROLE_COLORS["other"])
            cx = lane_x.get(role, pad_l + plot_w / 2)
            jx = cx + _r.uniform(-lane_w * 0.32, lane_w * 0.32)
            y = y_of(z)
            cv.create_oval(jx - 1.6, y - 1.6, jx + 1.6, y + 1.6,
                           fill=col, outline="")

        if preview is not None and preview.get():
            cv.create_text(W - pad_r, pad_t + 2, text="PREVIEW: gathered",
                           fill=ACCENT, font=("Consolas", 8, "bold"), anchor="ne")

        # detected level lines + labels + merge arrows
        remap_vars = getattr(self, "level_remap_vars", {})
        z_by_label = {lvl["label"]: lvl["z"] for lvl in levels}
        diaph_vars = getattr(self, "level_diaph_vars", {})
        gather_vars = getattr(self, "level_gather_vars", {})
        # gather bands first (behind lines)
        for lvl in levels:
            gv = gather_vars.get(lvl["label"])
            try:
                band = float(gv.get()) if gv and gv.get().strip() else 0.0
            except ValueError:
                band = 0.0
            if band > 0:
                y1 = y_of(min(zmax, lvl["z"] + band))
                y2 = y_of(max(zmin, lvl["z"] - band))
                cv.create_rectangle(pad_l, y1, W - pad_r, y2,
                                    fill=BG4, outline="", stipple="gray25")
        for lvl in levels:
            y = y_of(lvl["z"])
            dv = diaph_vars.get(lvl["label"])
            diaph = dv.get() if dv else lvl.get("diaphragm", "none")
            # line style by diaphragm: rigid=thick green, semi=dashed green, none=thin
            if diaph == "rigid":
                cv.create_line(pad_l, y, W - pad_r, y, fill=GREEN, width=3)
            elif diaph == "semi_rigid":
                cv.create_line(pad_l, y, W - pad_r, y, fill=GREEN, width=2, dash=(6, 3))
            else:
                cv.create_line(pad_l, y, W - pad_r, y, fill=FG, width=1)
            tag = {"rigid": " ◼rigid", "semi_rigid": " ◫semi"}.get(diaph, "")
            lbl_col = ORANGE if lvl.get("user_added") else YELLOW
            cv.create_text(pad_l + 3, y - 7,
                           text=f"{lvl['label']}  z={lvl['z']:.3f}  ({lvl['col_count']}){tag}",
                           fill=lbl_col, font=("Consolas", 8, "bold"), anchor="w")
            # merge arrow if this level targets another
            tgt = remap_vars.get(lvl["label"]).get() if remap_vars.get(lvl["label"]) else ""
            if tgt and tgt in z_by_label:
                y2 = y_of(z_by_label[tgt])
                ax = W - pad_r - 30
                cv.create_line(ax, y, ax, y2, fill=RED, width=2,
                               arrow="last", dash=(3, 2))
                cv.create_text(ax + 4, (y + y2) / 2, text=f"→{tgt}",
                               fill=RED, font=("Consolas", 7), anchor="w")

    def _render_gap_flags(self):
        for w in self._gap_flag_frame.winfo_children():
            w.destroy()
        flags = []
        if self.report:
            flags = self.report.get("simplification", {}).get("near_level_gaps", [])
        if not flags:
            tk.Label(self._gap_flag_frame, text="  None flagged (or no report yet — run the pipeline first).",
                     bg=BG, fg=MUTED, font=("Consolas", 8)).pack(anchor="w")
            return

        # group by (role, target level)
        groups = {}
        for f in flags:
            key = (f.get("role", "?"), f.get("level", "?"))
            g = groups.setdefault(key, {"role": key[0], "level": key[1],
                                        "eids": set(), "zs": [], "gaps": []})
            g["eids"].add(f["element_id"])
            g["zs"].append(f["node_z"])
            g["gaps"].append(f["gap"])

        tk.Label(self._gap_flag_frame,
                 text=f"  {len(flags)} unsnapped near-level nodes in {len(groups)} group(s). "
                      f"Bulk-fix with Gather band (recommended) or queue per-element moves.",
                 bg=BG, fg=MUTED, font=("Consolas", 8)).pack(anchor="w", pady=(0, 4))

        hdr = tk.Frame(self._gap_flag_frame, bg=BG3)
        hdr.pack(fill="x", pady=(0, 2))
        for txt, w in [("Role", 10), ("→ Level", 8), ("Count", 7),
                       ("Z range", 16), ("Max gap", 9), ("Actions", 24)]:
            tk.Label(hdr, text=txt, bg=BG3, fg=MUTED,
                     font=("Consolas", 7, "bold"), width=w, anchor="w").pack(side="left", padx=3, pady=2)

        e_rule_map = {r["element_id"]: r for r in self.element_rules}
        for i, (key, g) in enumerate(sorted(groups.items())):
            row = tk.Frame(self._gap_flag_frame, bg=BG if i % 2 == 0 else BG4)
            row.pack(fill="x", pady=1)
            bg = row["bg"]
            zmin, zmax = min(g["zs"]), max(g["zs"])
            maxgap = max(g["gaps"])
            n = len(g["eids"])
            vals = [g["role"], g["level"], str(n),
                    f"{zmin:.3f}–{zmax:.3f}", f"{maxgap:.4f}"]
            for val, w in zip(vals, [10, 8, 7, 16, 9]):
                tk.Label(row, text=val, bg=bg, fg=FG,
                         font=("Consolas", 8), width=w, anchor="w").pack(side="left", padx=3)

            # action 1: set gather band on the target level to cover this group
            tk.Button(row, text=f"Gather ±{maxgap+0.01:.2f}", bg=bg, fg=ACCENT,
                      font=("Consolas", 8), relief="flat", cursor="hand2",
                      command=lambda lbl=g["level"], b=maxgap+0.01:
                          self._set_gather_from_group(lbl, b)
                      ).pack(side="left", padx=2)
            # action 2: queue per-element move rules for the whole group
            all_queued = all(
                eid in e_rule_map and
                e_rule_map[eid].get("action", {}).get("move_to_level") == g["level"]
                for eid in g["eids"])
            tk.Button(row, text="✔ queued" if all_queued else "Queue all",
                      bg=bg, fg=MUTED if all_queued else GREEN,
                      font=("Consolas", 8), relief="flat",
                      cursor="hand2",
                      state="disabled" if all_queued else "normal",
                      command=lambda g=g: self._queue_group_move(g)
                      ).pack(side="left", padx=2)

    def _set_gather_from_group(self, level_label, band):
        """Set the target level's Gather ± to cover this near-level group."""
        gv = getattr(self, "level_gather_vars", {}).get(level_label)
        if gv is None:
            self.status.config(
                text=f"Level {level_label} not in current table — run Detect levels first.")
            return
        # only widen, never shrink an existing larger band
        try:
            cur = float(gv.get()) if gv.get().strip() else 0.0
        except ValueError:
            cur = 0.0
        gv.set(f"{max(cur, band):.3f}")
        self._detect_levels_preview()  # redraws table + strip with the band shaded
        self.status.config(text=f"Gather band on {level_label} set to ±{max(cur, band):.3f} m")

    def _queue_group_move(self, group):
        for eid in group["eids"]:
            existing = next((r for r in self.element_rules if r["element_id"] == eid), None)
            if existing:
                existing.setdefault("action", {})["move_to_level"] = group["level"]
            else:
                self.element_rules.append({"element_id": eid,
                                            "action": {"move_to_level": group["level"]}})
        self._rebuild_element_rules()
        self._render_gap_flags()

    def _cluster_levels(self, zvals, gap):
        if not zvals: return []
        clusters, current = [], [zvals[0]]
        for z in zvals[1:]:
            if z - current[-1] <= gap: current.append(z)
            else: clusters.append(current); current = [z]
        clusters.append(current)
        return [{"label": f"L{i+1}",
                 "z":     round(sum(c)/len(c), 4),
                 "z_min": round(min(c), 4),
                 "z_max": round(max(c), 4),
                 "col_count": len(c)}
                for i, c in enumerate(clusters)]

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 3 — Classification
    # ─────────────────────────────────────────────────────────────────────────
    def _build_tab3(self):
        tab = tk.Frame(self.nb, bg=BG)
        self.nb.add(tab, text="3 · Disposition")

        outer, inner, _ = scrollable_frame(tab)
        outer.pack(fill="both", expand=True)

        section_header(inner, "ANALYSIS SCALE")
        row = tk.Frame(inner, bg=BG)
        row.pack(anchor="w", padx=14, pady=4)
        for s in SCALE_OPTIONS:
            tk.Radiobutton(row, text=s.capitalize(), variable=self.v_scale, value=s,
                           bg=BG, fg=FG, selectcolor=BG2, activebackground=BG,
                           font=("Consolas", 9)).pack(side="left", padx=8)

        separator(inner)
        section_header(inner, "REGION OF INTEREST")
        tk.Label(inner,
                 text="Limit FEA to a spatial subset. Elements outside → outside_tag.",
                 bg=BG, fg=MUTED, font=("Consolas", 8)).pack(anchor="w", padx=14)

        en_row = tk.Frame(inner, bg=BG)
        en_row.pack(anchor="w", padx=14, pady=4)
        tk.Checkbutton(en_row, text="Enable region filter",
                       variable=self.v_region_enabled,
                       bg=BG, fg=FG, selectcolor=BG2, activebackground=BG,
                       font=("Consolas", 9),
                       command=self._toggle_region_ui).pack(side="left")

        self._region_frame = tk.Frame(inner, bg=BG)
        self._region_frame.pack(fill="x", padx=14, pady=(0, 6))
        self._build_region_ui()

        separator(inner)
        section_header(inner, "DEPTH THRESHOLDS")
        tk.Label(inner,
                 text="Elements below these thresholds are excluded or downgraded.",
                 bg=BG, fg=MUTED, font=("Consolas", 8)).pack(anchor="w", padx=14)

        param_row(inner, "Member min depth",  self.v_member_depth, "m")
        param_row(inner, "Plate min depth",   self.v_plate_depth,  "m")
        param_row(inner, "Review min depth",  self.v_review_depth, "m")

        row = tk.Frame(inner, bg=BG)
        row.pack(fill="x", padx=14, pady=4)
        tk.Checkbutton(row, text="Review: require load_bearing=True",
                       variable=self.v_review_lb, bg=BG, fg=FG,
                       selectcolor=BG2, activebackground=BG,
                       font=("Consolas", 9)).pack(side="left")

        separator(inner)
        section_header(inner, "DEFAULT FEA TYPE PER ROLE")
        tk.Label(inner,
                 text="Default FEA element type assigned to each role.",
                 bg=BG, fg=MUTED, font=("Consolas", 8)).pack(anchor="w", padx=14)

        ft_defaults = self.cfg["classification"]["fea_type_defaults"]
        grid = tk.Frame(inner, bg=BG)
        grid.pack(fill="x", padx=14, pady=6)
        for role, default_type in ft_defaults.items():
            rrow = tk.Frame(grid, bg=BG)
            rrow.pack(fill="x", pady=1)
            color = ROLE_COLORS.get(role, FG)
            tk.Label(rrow, text=role, bg=BG, fg=color,
                     font=("Consolas", 9), width=18, anchor="w").pack(side="left")
            var = tk.StringVar(value=default_type)
            self.fea_type_vars[role] = var
            cb = ttk.Combobox(rrow, textvariable=var, values=FEA_TYPE_OPTIONS,
                              state="readonly", width=16, font=("Consolas", 8))
            cb.pack(side="left", padx=4)

        # summary from report
        if self.report:
            separator(inner)
            section_header(inner, "LAST RUN SUMMARY")
            s = self.report.get("summary", {})
            for tag, count in s.items():
                color = {"fea_model": GREEN, "load_geometry": YELLOW,
                         "excluded": RED}.get(tag, FG)
                tk.Label(inner, text=f"  {tag:<20} {count:>5}",
                         bg=BG, fg=color, font=("Consolas", 9)
                         ).pack(anchor="w", padx=14)

    def _build_region_ui(self):
        for w in self._region_frame.winfo_children():
            w.destroy()
        enabled = self.v_region_enabled.get()
        fg_col  = FG if enabled else MUTED

        # type selector
        type_row = tk.Frame(self._region_frame, bg=BG)
        type_row.pack(anchor="w", pady=2)
        tk.Label(type_row, text="Type:", bg=BG, fg=fg_col,
                 font=("Consolas", 9), width=14, anchor="w").pack(side="left")
        for t in ("level_range", "bbox"):
            tk.Radiobutton(type_row, text=t, variable=self.v_region_type, value=t,
                           bg=BG, fg=fg_col, selectcolor=BG2, activebackground=BG,
                           font=("Consolas", 8),
                           state="normal" if enabled else "disabled",
                           command=self._build_region_ui).pack(side="left", padx=6)

        if self.v_region_type.get() == "level_range":
            # get available level labels from report or detect now
            level_labels = self._get_level_labels()
            opts = [""] + level_labels

            lr = tk.Frame(self._region_frame, bg=BG)
            lr.pack(anchor="w", pady=2)
            tk.Label(lr, text="Level min:", bg=BG, fg=fg_col,
                     font=("Consolas", 9), width=14, anchor="w").pack(side="left")
            ttk.Combobox(lr, textvariable=self.v_region_lmin, values=opts,
                         width=8, font=("Consolas", 8),
                         state="readonly" if enabled else "disabled"
                         ).pack(side="left", padx=4)
            tk.Label(lr, text="Level max:", bg=BG, fg=fg_col,
                     font=("Consolas", 9), width=12, anchor="w").pack(side="left")
            ttk.Combobox(lr, textvariable=self.v_region_lmax, values=opts,
                         width=8, font=("Consolas", 8),
                         state="readonly" if enabled else "disabled"
                         ).pack(side="left", padx=4)
        else:
            for axis, vmin, vmax in [
                ("X", self.v_region_xmin, self.v_region_xmax),
                ("Y", self.v_region_ymin, self.v_region_ymax),
                ("Z", self.v_region_zmin, self.v_region_zmax),
            ]:
                r = tk.Frame(self._region_frame, bg=BG)
                r.pack(anchor="w", pady=1)
                tk.Label(r, text=f"{axis} min:", bg=BG, fg=fg_col,
                         font=("Consolas", 9), width=8, anchor="w").pack(side="left")
                tk.Entry(r, textvariable=vmin, bg=BG3, fg=FG, font=("Consolas", 9),
                         width=8, relief="flat", insertbackground=FG,
                         state="normal" if enabled else "disabled").pack(side="left", padx=2)
                tk.Label(r, text=f"{axis} max:", bg=BG, fg=fg_col,
                         font=("Consolas", 9), width=8, anchor="w").pack(side="left", padx=(6,0))
                tk.Entry(r, textvariable=vmax, bg=BG3, fg=FG, font=("Consolas", 9),
                         width=8, relief="flat", insertbackground=FG,
                         state="normal" if enabled else "disabled").pack(side="left", padx=2)

        # outside tag
        out_row = tk.Frame(self._region_frame, bg=BG)
        out_row.pack(anchor="w", pady=4)
        tk.Label(out_row, text="Outside →", bg=BG, fg=fg_col,
                 font=("Consolas", 9), width=14, anchor="w").pack(side="left")
        for opt, col in [("load_geometry", YELLOW), ("excluded", RED)]:
            tk.Radiobutton(out_row, text=opt, variable=self.v_region_outside, value=opt,
                           bg=BG, fg=col, selectcolor=BG2, activebackground=BG,
                           font=("Consolas", 8),
                           state="normal" if enabled else "disabled").pack(side="left", padx=6)

    def _toggle_region_ui(self):
        self._build_region_ui()

    def _get_level_labels(self):
        """Get level labels from report or detect from elements."""
        if self.report:
            simp = self.report.get("simplification", {})
            levels = simp.get("levels", [])
            if levels:
                return [l["label"] for l in levels]
        if self.elements:
            try:
                gap = float(self.v_level_gap.get())
            except (ValueError, AttributeError):
                gap = 0.5
            pop = sorted(self._level_population())
            if pop:
                levels = self._cluster_levels(pop, gap)
                return [l["label"] for l in levels]
        return []

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 4 — Overrides
    # ─────────────────────────────────────────────────────────────────────────
    def _build_tab4(self):
        tab = tk.Frame(self.nb, bg=BG)
        self.nb.add(tab, text="4 · FEA Model")

        outer, inner, self._ov_canvas = scrollable_frame(tab)
        outer.pack(fill="both", expand=True)

        # ── name patterns ─────────────────────────────────────────────────────
        section_header(inner, "NAME PATTERN EXCLUSIONS")
        tk.Label(inner, text="Elements whose name contains any pattern → excluded.",
                 bg=BG, fg=MUTED, font=("Consolas", 8)).pack(anchor="w", padx=14)

        self.pat_list = tk.Frame(inner, bg=BG)
        self.pat_list.pack(fill="x", padx=14, pady=4)
        for p in self.cfg.get("exclude_name_patterns", []):
            self._add_pattern_chip(p)

        pat_add = tk.Frame(inner, bg=BG)
        pat_add.pack(anchor="w", padx=14, pady=(0, 6))
        self.pat_entry = tk.Entry(pat_add, bg=BG3, fg=FG, font=("Consolas", 9),
                                  width=20, relief="flat", insertbackground=FG)
        self.pat_entry.pack(side="left", padx=(0, 6))
        tk.Button(pat_add, text="+ Add", bg=BG2, fg=ACCENT,
                  font=("Consolas", 8), relief="flat", cursor="hand2",
                  command=self._add_pattern).pack(side="left")

        separator(inner)

        # ── group rules ───────────────────────────────────────────────────────
        section_header(inner, "GROUP RULES")
        tk.Label(inner,
                 text="Match by role + depth range + material → apply tag / role / fea_type.\n"
                      "Rules apply in order. Element rules below win last.",
                 bg=BG, fg=MUTED, font=("Consolas", 8), justify="left"
                 ).pack(anchor="w", padx=14)

        self._grp_frame = tk.Frame(inner, bg=BG)
        self._grp_frame.pack(fill="x", padx=14, pady=4)
        self._rebuild_group_rules()

        tk.Button(inner, text="+ Add group rule", bg=BG2, fg=GREEN,
                  font=("Consolas", 8), relief="flat", cursor="hand2",
                  command=self._add_group_rule).pack(anchor="w", padx=14, pady=(0, 8))

        separator(inner)

        # ── element rules ─────────────────────────────────────────────────────
        section_header(inner, "ELEMENT RULES  (highest priority)")
        tk.Label(inner,
                 text="Per-element ID override. Wins over all group rules.",
                 bg=BG, fg=MUTED, font=("Consolas", 8)).pack(anchor="w", padx=14)

        self._elem_frame = tk.Frame(inner, bg=BG)
        self._elem_frame.pack(fill="x", padx=14, pady=4)
        self._rebuild_element_rules()

        add_e = tk.Frame(inner, bg=BG)
        add_e.pack(anchor="w", padx=14, pady=(0, 8))
        tk.Label(add_e, text="Element ID:", bg=BG, fg=FG,
                 font=("Consolas", 9)).pack(side="left")
        self.e_id_entry = tk.Entry(add_e, bg=BG3, fg=FG, font=("Consolas", 9),
                                   width=8, relief="flat", insertbackground=FG)
        self.e_id_entry.pack(side="left", padx=4)
        tk.Button(add_e, text="+ Add", bg=BG2, fg=GREEN,
                  font=("Consolas", 8), relief="flat", cursor="hand2",
                  command=self._add_element_rule).pack(side="left")

    # ── Pattern helpers ───────────────────────────────────────────────────────
    def _add_pattern_chip(self, text=""):
        var = tk.StringVar(value=text)
        self.pattern_vars.append(var)
        chip = tk.Frame(self.pat_list, bg=BG2)
        chip.pack(side="left", padx=2, pady=2)
        tk.Label(chip, text=text, bg=BG2, fg=RED,
                 font=("Consolas", 8), padx=6).pack(side="left")
        tk.Button(chip, text="✖", bg=BG2, fg=MUTED,
                  font=("Consolas", 7), relief="flat", cursor="hand2",
                  command=lambda c=chip, v=var: self._rm_pattern(c, v)
                  ).pack(side="left")

    def _add_pattern(self):
        val = self.pat_entry.get().strip().lower()
        if val:
            self._add_pattern_chip(val)
            self.pat_entry.delete(0, "end")

    def _rm_pattern(self, chip, var):
        if var in self.pattern_vars: self.pattern_vars.remove(var)
        chip.destroy()

    # ── Group rule helpers ────────────────────────────────────────────────────
    def _rebuild_group_rules(self):
        for w in self._grp_frame.winfo_children():
            w.destroy()
        if not self.group_rules:
            tk.Label(self._grp_frame, text="  No group rules defined.",
                     bg=BG, fg=MUTED, font=("Consolas", 8)).pack(anchor="w")
            return
        # header
        hdr = tk.Frame(self._grp_frame, bg=BG3)
        hdr.pack(fill="x", pady=(0, 2))
        for txt, w in [("Role", 12), ("Depth min", 9), ("Depth max", 9),
                       ("Material", 14), ("Profile", 12), ("→ Tag", 12), ("→ FEA type", 14),
                       ("→ Role", 12), ("→ Move", 10), ("", 4)]:
            tk.Label(hdr, text=txt, bg=BG3, fg=MUTED,
                     font=("Consolas", 7, "bold"), width=w,
                     anchor="w").pack(side="left", padx=3, pady=2)

        for i, rule in enumerate(self.group_rules):
            self._group_rule_row(i, rule)

    def _group_rule_row(self, i, rule):
        action = rule.get("action", {})
        row    = tk.Frame(self._grp_frame, bg=BG if i%2==0 else BG4)
        row.pack(fill="x", pady=1)
        bg = row["bg"]

        vals = [
            rule.get("role",      ""),
            str(rule.get("depth_min", "")),
            str(rule.get("depth_max", "")),
            rule.get("material",  ""),
            rule.get("profile",   ""),
            action.get("tag",     ""),
            action.get("fea_type",""),
            action.get("role",    ""),
            action.get("move_to_level", ""),
        ]
        widths = [12, 9, 9, 14, 12, 12, 14, 12, 10]
        for val, w in zip(vals, widths):
            color = RED if val in ("excluded",) else (GREEN if val == "fea_model" else FG)
            tk.Label(row, text=val or "—", bg=bg, fg=color,
                     font=("Consolas", 8), width=w,
                     anchor="w").pack(side="left", padx=3, pady=2)
        tk.Button(row, text="✖", bg=bg, fg=MUTED,
                  font=("Consolas", 7), relief="flat", cursor="hand2",
                  command=lambda idx=i: self._rm_group_rule(idx)
                  ).pack(side="left")

    def _add_group_rule(self):
        """Open a small dialog to define a group rule."""
        dlg = tk.Toplevel(self)
        dlg.title("Add Group Rule")
        dlg.configure(bg=BG)
        dlg.resizable(False, False)

        fields = {}
        level_opts = [""] + self._get_level_labels()
        rows = [
            ("role",      "Role (blank=any)",       ""),
            ("depth_min", "Depth min (m)",           ""),
            ("depth_max", "Depth max (m)",           ""),
            ("material",  "Material (blank=any)",    ""),
            ("profile",   "Profile (blank=any)",     ""),
            ("tag",       "Action → tag",            "excluded"),
            ("fea_type",  "Action → fea_type",       ""),
            ("new_role",  "Action → new role",       ""),
            ("move_to_level", "Action → move to level", ""),
        ]
        for key, label_txt, default in rows:
            r = tk.Frame(dlg, bg=BG)
            r.pack(fill="x", padx=12, pady=3)
            tk.Label(r, text=label_txt, bg=BG, fg=FG,
                     font=("Consolas", 9), width=24, anchor="w").pack(side="left")
            v = tk.StringVar(value=default)
            fields[key] = v
            if key == "tag":
                cb = ttk.Combobox(r, textvariable=v,
                                  values=["", "fea_model", "load_geometry", "excluded"],
                                  state="readonly", width=14, font=("Consolas", 8))
                cb.pack(side="left")
            elif key == "fea_type":
                cb = ttk.Combobox(r, textvariable=v,
                                  values=[""] + FEA_TYPE_OPTIONS,
                                  state="readonly", width=14, font=("Consolas", 8))
                cb.pack(side="left")
            elif key == "move_to_level":
                cb = ttk.Combobox(r, textvariable=v,
                                  values=level_opts,
                                  state="readonly", width=14, font=("Consolas", 8))
                cb.pack(side="left")
            else:
                tk.Entry(r, textvariable=v, bg=BG3, fg=FG, font=("Consolas", 9),
                         width=16, relief="flat", insertbackground=FG).pack(side="left")

        def _ok():
            rule = {}
            for key in ("role", "material", "profile"):
                val = fields[key].get().strip()
                if val: rule[key] = val
            for key in ("depth_min", "depth_max"):
                val = fields[key].get().strip()
                if val:
                    try: rule[key] = float(val)
                    except ValueError: pass
            action = {}
            for key, akey in [("tag", "tag"), ("fea_type", "fea_type"), ("new_role", "role"),
                               ("move_to_level", "move_to_level")]:
                val = fields[key].get().strip()
                if val: action[akey] = val
            if action:
                rule["action"] = action
                self.group_rules.append(rule)
                self._rebuild_group_rules()
            dlg.destroy()

        tk.Button(dlg, text="✔ Add", bg=GREEN, fg=BG,
                  font=("Consolas", 9, "bold"), relief="flat",
                  command=_ok).pack(pady=8)

    def _rm_group_rule(self, idx):
        if 0 <= idx < len(self.group_rules):
            self.group_rules.pop(idx)
            self._rebuild_group_rules()

    # ── Element rule helpers ──────────────────────────────────────────────────
    def _rebuild_element_rules(self):
        for w in self._elem_frame.winfo_children():
            w.destroy()
        if not self.element_rules:
            tk.Label(self._elem_frame, text="  No element rules defined.",
                     bg=BG, fg=MUTED, font=("Consolas", 8)).pack(anchor="w")
            return
        for i, rule in enumerate(self.element_rules):
            self._elem_rule_row(i, rule)

    def _elem_rule_row(self, i, rule):
        action = rule.get("action", {})
        bg = BG if i%2==0 else BG4
        row = tk.Frame(self._elem_frame, bg=bg)
        row.pack(fill="x", pady=1)
        tk.Label(row, text=f"id={rule.get('element_id','')}",
                 bg=bg, fg=ACCENT, font=("Consolas", 8), width=10,
                 anchor="w").pack(side="left", padx=4)
        for key, w in [("tag", 14), ("fea_type", 14), ("role", 12), ("move_to_level", 10)]:
            val = action.get(key, "")
            tk.Label(row, text=val or "—", bg=bg, fg=FG,
                     font=("Consolas", 8), width=w,
                     anchor="w").pack(side="left", padx=3)
        tk.Button(row, text="✖", bg=bg, fg=MUTED,
                  font=("Consolas", 7), relief="flat", cursor="hand2",
                  command=lambda idx=i: self._rm_element_rule(idx)
                  ).pack(side="left")

    def _add_element_rule(self):
        raw = self.e_id_entry.get().strip()
        if not raw: return
        try: eid = int(raw)
        except ValueError: return

        dlg = tk.Toplevel(self)
        dlg.title(f"Override element {eid}")
        dlg.configure(bg=BG)
        dlg.resizable(False, False)

        fields = {}
        level_opts = [""] + self._get_level_labels()
        for key, label_txt, opts in [
            ("tag",      "Tag",      ["", "fea_model", "load_geometry", "excluded"]),
            ("fea_type", "FEA type", [""] + FEA_TYPE_OPTIONS),
            ("role",     "New role", None),
            ("move_to_level", "Move to level", level_opts),
        ]:
            r = tk.Frame(dlg, bg=BG)
            r.pack(fill="x", padx=12, pady=4)
            tk.Label(r, text=label_txt, bg=BG, fg=FG,
                     font=("Consolas", 9), width=14, anchor="w").pack(side="left")
            v = tk.StringVar(value="")
            fields[key] = v
            if opts:
                ttk.Combobox(r, textvariable=v, values=opts,
                             state="readonly", width=16,
                             font=("Consolas", 8)).pack(side="left")
            else:
                tk.Entry(r, textvariable=v, bg=BG3, fg=FG,
                         font=("Consolas", 9), width=16, relief="flat",
                         insertbackground=FG).pack(side="left")

        def _ok():
            action = {k: v.get().strip() for k, v in fields.items() if v.get().strip()}
            if action:
                self.element_rules.append({"element_id": eid, "action": action})
                self._rebuild_element_rules()
                self.e_id_entry.delete(0, "end")
            dlg.destroy()

        tk.Button(dlg, text="✔ Add override", bg=GREEN, fg=BG,
                  font=("Consolas", 9, "bold"), relief="flat",
                  command=_ok).pack(pady=8)

    def _rm_element_rule(self, idx):
        if 0 <= idx < len(self.element_rules):
            self.element_rules.pop(idx)
            self._rebuild_element_rules()

    # ─────────────────────────────────────────────────────────────────────────
    # Save
    # ─────────────────────────────────────────────────────────────────────────
    def _save(self):
        def _f(var, default):
            try: return float(var.get())
            except ValueError: return default

        rc_defaults = DEFAULTS["role_correction"]
        cl_defaults = DEFAULTS["classification"]["depth_thresholds"]

        # level overrides
        level_overrides = {}
        for lbl, var in self.level_override_vars.items():
            val = var.get().strip()
            if val:
                try: level_overrides[lbl] = float(val)
                except ValueError: pass

        # level remaps (merge source → target). Guard against a level being both
        # a remap source and a target (chains) and against A→B, B→A cycles: a
        # source may not itself be a target.
        remap_pairs = {}
        for lbl, var in getattr(self, "level_remap_vars", {}).items():
            tgt = var.get().strip()
            if tgt and tgt != lbl:
                remap_pairs[lbl] = tgt
        sources = set(remap_pairs.keys())
        remap_levels = []
        for src, tgt in remap_pairs.items():
            if tgt in sources:
                # target is itself being merged elsewhere → skip to avoid chains
                continue
            remap_levels.append({"from": src, "to": tgt})

        # diaphragm decisions per level (skip 'none' to keep config lean)
        diaphragms = {}
        for lbl, var in getattr(self, "level_diaph_vars", {}).items():
            val = var.get().strip()
            if val and val != "none":
                diaphragms[lbl] = val
        # gather bands per level (pull surrounding nodes onto level)
        gather_bands = {}
        for lbl, var in getattr(self, "level_gather_vars", {}).items():
            val = var.get().strip()
            if val:
                try:
                    b = float(val)
                    if b > 0:
                        gather_bands[lbl] = b
                except ValueError:
                    pass

        def _fopt(var):
            val = var.get().strip()
            try: return float(val)
            except (ValueError, AttributeError): return None

        region = {
            "enabled":    self.v_region_enabled.get(),
            "type":       self.v_region_type.get(),
            "level_min":  self.v_region_lmin.get(),
            "level_max":  self.v_region_lmax.get(),
            "x_min": _fopt(self.v_region_xmin), "x_max": _fopt(self.v_region_xmax),
            "y_min": _fopt(self.v_region_ymin), "y_max": _fopt(self.v_region_ymax),
            "z_min": _fopt(self.v_region_zmin), "z_max": _fopt(self.v_region_zmax),
            "outside_tag": self.v_region_outside.get(),
        }

        config = {
            "role_correction": {
                "brace_angle_threshold": _f(self.v_brace_angle, rc_defaults["brace_angle_threshold"]),
                "beam_angle_threshold":  _f(self.v_beam_angle,  rc_defaults["beam_angle_threshold"]),
                "min_cable_slenderness": _f(self.v_slenderness, rc_defaults["min_cable_slenderness"]),
                "cable_keywords":        [v.get() for v in self.cable_kw_vars if v.get().strip()],
                "role_disposition":      {role: var.get() for role, var in self.role_disp_vars.items()},
            },
            "simplification": {
                "level_gap":          _f(self.v_level_gap,  0.5),
                "level_snap_tol":     _f(self.v_snap_tol,   0.3),
                "brace_gap_tol":      _f(self.v_brace_gap,  0.2),
                "min_element_length": _f(self.v_min_len,    0.05),
                "level_roles":        self.cfg["simplification"].get("level_roles", ["column", "beam"]),
                "extra_levels":       sorted(set(self._extra_levels)),
                "diaphragms":         diaphragms,
                "level_overrides":    level_overrides,
                "remap_levels":       remap_levels,
                "remap_tol":          _f(self.v_remap_tol,  0.05),
                "gather_bands":       gather_bands,
            },
            "classification": {
                "scale":  self.v_scale.get(),
                "region": region,
                "depth_thresholds": {
                    "member_min_depth":             _f(self.v_member_depth, cl_defaults["member_min_depth"]),
                    "plate_min_depth":              _f(self.v_plate_depth,  cl_defaults["plate_min_depth"]),
                    "review_min_depth":             _f(self.v_review_depth, cl_defaults["review_min_depth"]),
                    "review_load_bearing_required": self.v_review_lb.get(),
                },
                "fea_type_defaults": {
                    role: var.get() for role, var in self.fea_type_vars.items()
                },
            },
            "overrides": {
                "group_rules":   self.group_rules,
                "element_rules": self.element_rules,
            },
            "exclude_name_patterns": [
                v.get().strip().lower()
                for v in self.pattern_vars if v.get().strip()
            ],
            "excluded_element_ids": [
                r["element_id"] for r in self.element_rules
                if r.get("action", {}).get("tag") == "excluded"
            ],
            "fea_types_by_id": self.fea_types_by_id,
        }

        os.makedirs(os.path.dirname(CONFIG_FILE), exist_ok=True)
        with open(CONFIG_FILE, "w") as f:
            json.dump(config, f, indent=2)

        self.status.config(text=f"✔ Saved → {os.path.basename(CONFIG_FILE)}")
        self.after(1500, self.destroy)


if __name__ == "__main__":
    app = ConfigPanel()
    app.mainloop()
